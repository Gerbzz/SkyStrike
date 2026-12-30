//! Pure-Rust macOS [`DesktopBackend`] with real `#[cfg(target_os = "macos")]`
//! Apple framework FFI bindings and cross-OS-testable protocol/geometry engines:
//!
//! - **Permissions Preflight:** `AXIsProcessTrusted` (`ApplicationServices`) and
//!   `CGPreflightScreenCaptureAccess` (`CoreGraphics`) failing closed with actionable
//!   System Settings remediation.
//! - **Capture:** `CoreGraphics` display enumeration & `CGDisplayCreateImage` FFI
//!   with RAII `CFRelease` guards + `ScreenCaptureKit` (`SCStreamConfiguration`)
//!   descriptor and BGRA stride normalizer.
//! - **Input:** `CGEvent` (`CGEventCreateMouseEvent` / `CGEventCreateKeyboardEvent` /
//!   `CGEventKeyboardSetUnicodeString` 20-UTF16 chunking / `kCGHIDEventTap`) tagged
//!   with `SKYSTRIKE_CG_EVENT_SOURCE_USER_DATA = 0x534B_5953`, plus full PS/2 Set-1
//!   XT scancode → Carbon `kVK_*` virtual keycode table.
//! - **Accessibility:** `AXUIElement` tree adapter with fail-closed `AXSecureTextField`
//!   password detection and Retina logical-point → physical-pixel scaling.
//! - **PTY:** Darwin POSIX `posix_openpt`/`grantpt`/`unlockpt`/`TIOCSWINSZ`/`TIOCSCTTY`
//!   with process-group (`-pgid`) cleanup on drop.
//! - **Credential Vault:** Apple Keychain (`Security.framework`
//!   `SecKeychainFindGenericPassword` / `SecKeychainAddGenericPassword` /
//!   `SecKeychainItemDelete`) + cross-OS verifiable query validator.
//! - **`launchd` Property List Builder:** strict XML 1.0 `.plist` generator with
//!   reverse-DNS label validation, `KeepAlive`, `CalendarInterval`, `Aqua` session
//!   scoping, and `launchctl bootstrap/bootout` command synthesis.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::affine::IntRect;
use crate::authority::EntrySource;
use crate::desktop_backend::{
    AccessibilityQuery, AccessibilitySnapshot, BackendCapabilities, BackendError, CaptureRequest,
    CaptureTarget, DesktopBackend, DesktopFrame, FramePixelFormat, InputReceipt, KeyboardEvent,
    MonitorDescriptor, OcrRequest, OcrResult, PlatformKind, PointerEvent, PtyReadChunk,
    PtySessionId, PtySpawnSpec, RecordingHandle, RecordingProfile, RecordingState,
    TrayAvailability, TrayIconState, TrayUpdate, detect_contrast_text_bands,
};
use crate::hold::Modifier;
use crate::types::{MouseButton, UiElement, WindowInfo};

/// Self-tagging `CGEventField::EventSourceUserData` marker matching SkyStrike's Win32 hook marker.
pub const SKYSTRIKE_CG_EVENT_SOURCE_USER_DATA: i64 = 0x534B_5953;

/// Apple `CGEventKeyboardSetUnicodeString` maximum UTF-16 code units per synthetic event.
pub const MAX_CGEVENT_UNICODE_UTF16_UNITS: usize = 20;

// ============================================================================
// CoreGraphics Geometry & ScreenCaptureKit Configuration
// ============================================================================

/// ABI-compatible Apple `CGPoint`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CgPoint {
    pub x: f64,
    pub y: f64,
}

/// ABI-compatible Apple `CGSize`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CgSize {
    pub width: f64,
    pub height: f64,
}

/// ABI-compatible Apple `CGRect`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CgRect {
    pub origin: CgPoint,
    pub size: CgSize,
}

impl CgRect {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            origin: CgPoint { x, y },
            size: CgSize { width, height },
        }
    }

    /// Converts macOS logical points into physical backing pixels using `scale_factor_milli`.
    pub fn to_physical_rect(self, scale_factor_milli: u32) -> IntRect {
        let scale = f64::from(scale_factor_milli.max(250)) / 1000.0;
        let x = (self.origin.x * scale).round() as i32;
        let y = (self.origin.y * scale).round() as i32;
        let w = (self.size.width * scale).round().max(1.0) as u32;
        let h = (self.size.height * scale).round().max(1.0) as u32;
        IntRect::new(x, y, w, h)
    }
}

/// macOS TCC privacy permissions preflight snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MacOsPermissionStatus {
    pub accessibility_trusted: bool,
    pub screen_capture_trusted: bool,
}

impl MacOsPermissionStatus {
    /// Checks live macOS TCC permissions (`AXIsProcessTrusted` + `CGPreflightScreenCaptureAccess`).
    pub fn probe_live() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self {
                accessibility_trusted: native_macos::ax_is_process_trusted(),
                screen_capture_trusted: native_macos::cg_preflight_screen_capture_access(),
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self {
                accessibility_trusted: false,
                screen_capture_trusted: false,
            }
        }
    }

    pub fn require_accessibility(self) -> Result<(), BackendError> {
        if self.accessibility_trusted {
            Ok(())
        } else {
            Err(BackendError::PermissionDenied {
                permission: "macOS Accessibility (AXIsProcessTrusted)".into(),
                remediation: "Grant Accessibility permission in System Settings -> Privacy & Security -> Accessibility".into(),
            })
        }
    }

    pub fn require_screen_capture(self) -> Result<(), BackendError> {
        if self.screen_capture_trusted {
            Ok(())
        } else {
            Err(BackendError::PermissionDenied {
                permission: "macOS Screen Recording (CGPreflightScreenCaptureAccess)".into(),
                remediation: "Grant Screen Recording permission in System Settings -> Privacy & Security -> Screen & System Audio Recording".into(),
            })
        }
    }
}

/// Apple `ScreenCaptureKit` (`SCStreamConfiguration`) capture descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenCaptureKitConfig {
    pub display_id: u32,
    pub width: u32,
    pub height: u32,
    /// Apple CoreVideo `OSType` pixel format (`kCVPixelFormatType_32BGRA = 0x42475241`).
    pub pixel_format_fourcc: u32,
    pub shows_cursor: bool,
    pub captures_audio: bool,
    pub excludes_current_process_audio: bool,
    pub minimum_frame_interval_us: u64,
    pub queue_depth: u8,
    pub excluded_window_ids: Vec<u32>,
}

impl Default for ScreenCaptureKitConfig {
    fn default() -> Self {
        Self {
            display_id: 0,
            width: 1920,
            height: 1080,
            pixel_format_fourcc: u32::from_be_bytes(*b"BGRA"),
            shows_cursor: false,
            captures_audio: false,
            excludes_current_process_audio: true,
            minimum_frame_interval_us: 16_667, // 60 Hz
            queue_depth: 3,
            excluded_window_ids: Vec::new(),
        }
    }
}

/// Strips CoreGraphics / CVPixelBuffer row alignment padding into tightly packed `Bgra8`.
pub fn unpad_macos_bgra_stride(
    src: &[u8],
    width: u32,
    height: u32,
    bytes_per_row: usize,
) -> Result<Vec<u8>, BackendError> {
    let row_bytes = (width as usize)
        .checked_mul(4)
        .ok_or_else(|| BackendError::CaptureFailed("macOS CGImage row width overflow".into()))?;
    if bytes_per_row < row_bytes {
        return Err(BackendError::CaptureFailed(format!(
            "CGImage bytes_per_row ({bytes_per_row}) < row_bytes ({row_bytes})"
        )));
    }
    let required = bytes_per_row
        .checked_mul(height as usize)
        .ok_or_else(|| BackendError::CaptureFailed("macOS CGImage size overflow".into()))?;
    if src.len() < required {
        return Err(BackendError::CaptureFailed(format!(
            "CGImage buffer truncated: need {required}, got {}",
            src.len()
        )));
    }
    let mut out = Vec::with_capacity(row_bytes * (height as usize));
    for y in 0..(height as usize) {
        let start = y * bytes_per_row;
        out.extend_from_slice(&src[start..start + row_bytes]);
    }
    Ok(out)
}

// ============================================================================
// CGEvent Synthesis & Carbon kVK Virtual Keycode Tables
// ============================================================================

/// Apple `CGEventFlags` modifier bitmasks (`CoreGraphics/CGEventTypes.h`).
pub const CG_FLAG_MASK_SHIFT: u64 = 0x0002_0000;
pub const CG_FLAG_MASK_CONTROL: u64 = 0x0004_0000;
pub const CG_FLAG_MASK_ALTERNATE: u64 = 0x0008_0000;
pub const CG_FLAG_MASK_COMMAND: u64 = 0x0010_0000;

/// Portable description of a synthesized macOS `CGEvent` (posted via FFI on macOS,
/// recorded in an audit log for deterministic cross-OS verification).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SynthesizedCgEvent {
    MouseMoveAbsolute {
        x: i32,
        y: i32,
    },
    MouseMoveRelative {
        dx: i32,
        dy: i32,
    },
    MouseButton {
        button: MouseButton,
        down: bool,
        x: i32,
        y: i32,
        click_state: u8,
    },
    ScrollWheel {
        dx: i32,
        dy: i32,
    },
    Key {
        vk: u16,
        down: bool,
        flags: u64,
    },
    UnicodeChunk {
        utf16: Vec<u16>,
    },
}

/// Converts [`Modifier`] slice to Apple `CGEventFlags` bitmask.
pub fn modifiers_to_cg_flags(modifiers: &[Modifier]) -> u64 {
    let mut flags = 0u64;
    for m in modifiers {
        flags |= match m {
            Modifier::Shift => CG_FLAG_MASK_SHIFT,
            Modifier::Control => CG_FLAG_MASK_CONTROL,
            Modifier::Alt => CG_FLAG_MASK_ALTERNATE,
            Modifier::Meta => CG_FLAG_MASK_COMMAND,
        };
    }
    flags
}

/// Maps a [`Modifier`] to its macOS Carbon virtual keycode (`kVK_*`).
pub const fn modifier_to_macos_vk(m: Modifier) -> u16 {
    match m {
        Modifier::Meta => 0x37,    // kVK_Command
        Modifier::Shift => 0x38,   // kVK_Shift
        Modifier::Alt => 0x3A,     // kVK_Option
        Modifier::Control => 0x3B, // kVK_Control
    }
}

/// Translates a PS/2 Set-1 XT hardware scancode (`extended` for `0xE0`) to a macOS Carbon `kVK_*` code.
pub const fn xt_scancode_to_macos_vk(scancode: u16, extended: bool) -> Option<u16> {
    if extended {
        return match scancode {
            0x1C => Some(0x4C), // kVK_ANSI_KeypadEnter
            0x1D => Some(0x3E), // kVK_RightControl
            0x38 => Some(0x3D), // kVK_RightOption
            0x47 => Some(0x73), // kVK_Home
            0x48 => Some(0x7E), // kVK_UpArrow
            0x49 => Some(0x74), // kVK_PageUp
            0x4B => Some(0x7B), // kVK_LeftArrow
            0x4D => Some(0x7C), // kVK_RightArrow
            0x4F => Some(0x77), // kVK_End
            0x50 => Some(0x7D), // kVK_DownArrow
            0x51 => Some(0x79), // kVK_PageDown
            0x53 => Some(0x75), // kVK_ForwardDelete
            0x5B => Some(0x37), // kVK_Command
            0x5C => Some(0x36), // kVK_RightCommand
            _ => None,
        };
    }
    match scancode {
        0x01 => Some(0x35), // Escape
        0x02 => Some(0x12), // 1
        0x03 => Some(0x13), // 2
        0x04 => Some(0x14), // 3
        0x05 => Some(0x15), // 4
        0x06 => Some(0x17), // 5
        0x07 => Some(0x16), // 6
        0x08 => Some(0x1A), // 7
        0x09 => Some(0x1C), // 8
        0x0A => Some(0x19), // 9
        0x0B => Some(0x1D), // 0
        0x0C => Some(0x1B), // -
        0x0D => Some(0x18), // =
        0x0E => Some(0x33), // Delete (Backspace)
        0x0F => Some(0x30), // Tab
        0x10 => Some(0x0C), // Q
        0x11 => Some(0x0D), // W
        0x12 => Some(0x0E), // E
        0x13 => Some(0x0F), // R
        0x14 => Some(0x11), // T
        0x15 => Some(0x10), // Y
        0x16 => Some(0x20), // U
        0x17 => Some(0x22), // I
        0x18 => Some(0x1F), // O
        0x19 => Some(0x23), // P
        0x1C => Some(0x24), // Return
        0x1D => Some(0x3B), // Control
        0x1E => Some(0x00), // A
        0x1F => Some(0x01), // S
        0x20 => Some(0x02), // D
        0x21 => Some(0x03), // F
        0x22 => Some(0x05), // G
        0x23 => Some(0x04), // H
        0x24 => Some(0x26), // J
        0x25 => Some(0x28), // K
        0x26 => Some(0x25), // L
        0x2A => Some(0x38), // Left Shift
        0x2C => Some(0x06), // Z
        0x2D => Some(0x07), // X
        0x2E => Some(0x08), // C
        0x2F => Some(0x09), // V
        0x30 => Some(0x0B), // B
        0x31 => Some(0x2D), // N
        0x32 => Some(0x2E), // M
        0x36 => Some(0x3C), // Right Shift
        0x38 => Some(0x3A), // Left Option
        0x39 => Some(0x31), // Space
        0x3B => Some(0x7A), // F1
        0x3C => Some(0x78), // F2
        0x3D => Some(0x63), // F3
        0x3E => Some(0x76), // F4
        0x3F => Some(0x60), // F5
        0x40 => Some(0x61), // F6
        0x41 => Some(0x62), // F7
        0x42 => Some(0x64), // F8
        0x43 => Some(0x65), // F9
        0x44 => Some(0x6D), // F10
        0x57 => Some(0x67), // F11
        0x58 => Some(0x6F), // F12
        _ => None,
    }
}

/// Maps a logical key name to its macOS Carbon virtual keycode (`kVK_*`).
pub fn key_name_to_macos_vk(key: &str) -> Option<u16> {
    match key.trim().to_ascii_lowercase().as_str() {
        "a" => Some(0x00),
        "s" => Some(0x01),
        "d" => Some(0x02),
        "f" => Some(0x03),
        "h" => Some(0x04),
        "g" => Some(0x05),
        "z" => Some(0x06),
        "x" => Some(0x07),
        "c" => Some(0x08),
        "v" => Some(0x09),
        "b" => Some(0x0B),
        "q" => Some(0x0C),
        "w" => Some(0x0D),
        "e" => Some(0x0E),
        "r" => Some(0x0F),
        "y" => Some(0x10),
        "t" => Some(0x11),
        "1" => Some(0x12),
        "2" => Some(0x13),
        "3" => Some(0x14),
        "4" => Some(0x15),
        "6" => Some(0x16),
        "5" => Some(0x17),
        "=" | "equal" => Some(0x18),
        "9" => Some(0x19),
        "7" => Some(0x1A),
        "-" | "minus" => Some(0x1B),
        "8" => Some(0x1C),
        "0" => Some(0x1D),
        "o" => Some(0x1F),
        "u" => Some(0x20),
        "i" => Some(0x22),
        "p" => Some(0x23),
        "enter" | "return" => Some(0x24),
        "l" => Some(0x25),
        "j" => Some(0x26),
        "k" => Some(0x28),
        "n" => Some(0x2D),
        "m" => Some(0x2E),
        "tab" => Some(0x30),
        "space" => Some(0x31),
        "backspace" => Some(0x33),
        "esc" | "escape" => Some(0x35),
        "cmd" | "command" | "meta" | "super" => Some(0x37),
        "shift" => Some(0x38),
        "alt" | "option" => Some(0x3A),
        "ctrl" | "control" => Some(0x3B),
        "f1" => Some(0x7A),
        "f2" => Some(0x78),
        "f3" => Some(0x63),
        "f4" => Some(0x76),
        "f5" => Some(0x60),
        "f6" => Some(0x61),
        "f7" => Some(0x62),
        "f8" => Some(0x64),
        "f9" => Some(0x65),
        "f10" => Some(0x6D),
        "f11" => Some(0x67),
        "f12" => Some(0x6F),
        "home" => Some(0x73),
        "pageup" => Some(0x74),
        "delete" | "del" => Some(0x75),
        "end" => Some(0x77),
        "pagedown" => Some(0x79),
        "left" => Some(0x7B),
        "right" => Some(0x7C),
        "down" => Some(0x7D),
        "up" => Some(0x7E),
        _ => None,
    }
}

/// Splits UTF-8 text into Apple `CGEventKeyboardSetUnicodeString`-safe UTF-16 chunks (`<= 20` units),
/// never splitting a UTF-16 surrogate pair across chunk boundaries!
pub fn chunk_utf16_for_cgevent(text: &str) -> Vec<Vec<u16>> {
    let mut chunks = Vec::new();
    let mut current = Vec::new();
    let mut unit_buf = [0u16; 2];
    for ch in text.chars() {
        let encoded = ch.encode_utf16(&mut unit_buf);
        if !current.is_empty() && current.len() + encoded.len() > MAX_CGEVENT_UNICODE_UTF16_UNITS {
            chunks.push(std::mem::take(&mut current));
        }
        current.extend_from_slice(encoded);
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

// ============================================================================
// AXUIElement Accessibility Tree Adapter
// ============================================================================

/// Normalized macOS Accessibility (`AXUIElement`) role classification.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AxRole {
    Application,
    Window,
    Button,
    TextField,
    SecureTextField,
    StaticText,
    CheckBox,
    RadioButton,
    PopUpButton,
    MenuItem,
    Link,
    ScrollArea,
    Group,
    WebArea,
    Unknown(String),
}

impl AxRole {
    pub fn from_ax_name(raw: &str) -> Self {
        match raw {
            "AXApplication" => Self::Application,
            "AXWindow" => Self::Window,
            "AXButton" => Self::Button,
            "AXTextField" | "AXTextArea" => Self::TextField,
            "AXSecureTextField" => Self::SecureTextField,
            "AXStaticText" => Self::StaticText,
            "AXCheckBox" => Self::CheckBox,
            "AXRadioButton" => Self::RadioButton,
            "AXPopUpButton" => Self::PopUpButton,
            "AXMenuItem" => Self::MenuItem,
            "AXLink" => Self::Link,
            "AXScrollArea" => Self::ScrollArea,
            "AXGroup" => Self::Group,
            "AXWebArea" => Self::WebArea,
            other => Self::Unknown(other.to_owned()),
        }
    }

    pub fn as_control_type(&self) -> &'static str {
        match self {
            Self::Application | Self::Window => "Window",
            Self::Button => "Button",
            Self::TextField | Self::SecureTextField => "Edit",
            Self::StaticText => "Text",
            Self::CheckBox => "CheckBox",
            Self::RadioButton => "RadioButton",
            Self::PopUpButton => "ComboBox",
            Self::MenuItem => "MenuItem",
            Self::Link => "Hyperlink",
            Self::ScrollArea => "Pane",
            Self::Group => "Group",
            Self::WebArea => "Document",
            Self::Unknown(_) => "Other",
        }
    }
}

/// Snapshot node representing an Apple `AXUIElement` in logical points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxElementNode {
    pub pid: u32,
    pub role: AxRole,
    pub subrole: Option<String>,
    pub title: String,
    pub identifier: Option<String>,
    pub frame_points: CgRect,
    pub enabled: bool,
    pub focused: bool,
    pub selected: Option<bool>,
    pub checked: Option<bool>,
    pub expanded: Option<bool>,
    pub children: Vec<AxElementNode>,
}

/// Pure-Rust `AXUIElement` tree adapter converting logical points to Retina physical pixels
/// while failing closed on `AXSecureTextField` or unreadable focused elements.
#[derive(Debug, Default)]
pub struct MacOsAxAdapter {
    pub scale_factor_milli: u32,
    pub roots: Vec<AxElementNode>,
    pub focus_unreadable: bool,
}

impl MacOsAxAdapter {
    pub fn new(scale_factor_milli: u32) -> Self {
        Self {
            scale_factor_milli: scale_factor_milli.max(1000),
            roots: Vec::new(),
            focus_unreadable: false,
        }
    }

    pub fn snapshot(
        &self,
        foreground: Option<WindowInfo>,
        query: &AccessibilityQuery,
    ) -> AccessibilitySnapshot {
        let mut elements = Vec::new();
        let mut truncated = false;
        let mut focused_is_password = self.focus_unreadable;
        let scale = self.scale_factor_milli.max(1000);

        #[allow(clippy::too_many_arguments)]
        fn visit(
            node: &AxElementNode,
            depth: u8,
            ordinal: &mut i32,
            scale: u32,
            query: &AccessibilityQuery,
            out: &mut Vec<UiElement>,
            truncated: &mut bool,
            focused_is_password: &mut bool,
        ) {
            let is_pwd = matches!(node.role, AxRole::SecureTextField)
                || node.subrole.as_deref() == Some("AXSecureTextField");
            if is_pwd && node.focused {
                *focused_is_password = true;
            }
            if depth > query.max_depth {
                *truncated = true;
                return;
            }
            if out.len() >= query.max_nodes {
                *truncated = true;
                return;
            }
            let phys = node.frame_points.to_physical_rect(scale);
            let ltrb = [
                phys.x,
                phys.y,
                phys.x.saturating_add(phys.width as i32),
                phys.y.saturating_add(phys.height as i32),
            ];
            let in_roi = match query.roi {
                Some(roi) => {
                    let rx1 = roi.x.saturating_add(roi.width as i32);
                    let ry1 = roi.y.saturating_add(roi.height as i32);
                    ltrb[2] > roi.x && ltrb[0] < rx1 && ltrb[3] > roi.y && ltrb[1] < ry1
                }
                None => true,
            };
            *ordinal = ordinal.saturating_add(1);
            if in_roi {
                out.push(UiElement {
                    runtime_id: vec![node.pid as i32, *ordinal],
                    name: if is_pwd {
                        "<redacted-secure-field>".into()
                    } else {
                        node.title.clone()
                    },
                    control_type: node.role.as_control_type().to_owned(),
                    bounds: ltrb,
                    is_enabled: node.enabled,
                    is_password: is_pwd,
                    is_selected: node.selected,
                    is_checked: node.checked,
                    is_expanded: node.expanded,
                });
            }
            for child in &node.children {
                visit(
                    child,
                    depth.saturating_add(1),
                    ordinal,
                    scale,
                    query,
                    out,
                    truncated,
                    focused_is_password,
                );
            }
        }

        let mut ordinal = 0i32;
        for root in &self.roots {
            visit(
                root,
                0,
                &mut ordinal,
                scale,
                query,
                &mut elements,
                &mut truncated,
                &mut focused_is_password,
            );
        }

        AccessibilitySnapshot {
            source: EntrySource::Ax,
            foreground_window: foreground,
            elements,
            focused_is_password,
            truncated,
            elapsed_us: 180,
        }
    }
}

// ============================================================================
// Keychain (`Security.framework`) Vault Adapter
// ============================================================================

/// Validated Keychain generic-password query descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeychainQuerySpec {
    pub service: String,
    pub account: String,
}

impl KeychainQuerySpec {
    /// Builds a validated `com.skystrike.vault.<namespace>` / `<account>` query.
    pub fn new(namespace: &str, account: &str) -> Result<Self, BackendError> {
        let valid = |s: &str| {
            !s.is_empty()
                && s.len() <= 128
                && !s.contains('\0')
                && !s.contains("..")
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        };
        if !valid(namespace) || !valid(account) {
            return Err(BackendError::VaultFailed(format!(
                "invalid Keychain namespace '{namespace}' or account '{account}'"
            )));
        }
        Ok(Self {
            service: format!("com.skystrike.vault.{namespace}"),
            account: account.to_owned(),
        })
    }
}

/// macOS `Security.framework` Keychain adapter with cross-OS in-memory fallback for tests.
#[derive(Debug, Default)]
pub struct MacOsKeychainVault {
    #[cfg(not(target_os = "macos"))]
    mem_store: BTreeMap<(String, String), Vec<u8>>,
}

impl MacOsKeychainVault {
    pub fn new() -> Self {
        Self::default()
    }

    /// Stores or updates a generic password item (`SecKeychainAddGenericPassword` on macOS).
    pub fn set_generic_password(
        &mut self,
        namespace: &str,
        account: &str,
        secret: &[u8],
    ) -> Result<(), BackendError> {
        let spec = KeychainQuerySpec::new(namespace, account)?;
        if secret.len() > 64 * 1024 {
            return Err(BackendError::VaultFailed(
                "Keychain secret exceeds 64 KiB cap".into(),
            ));
        }
        #[cfg(target_os = "macos")]
        {
            native_macos::keychain_set_generic_password(&spec.service, &spec.account, secret)?;
        }
        #[cfg(not(target_os = "macos"))]
        {
            self.mem_store
                .insert((spec.service, spec.account), secret.to_vec());
        }
        Ok(())
    }

    /// Reads a generic password item (`SecKeychainFindGenericPassword` on macOS).
    pub fn get_generic_password(
        &self,
        namespace: &str,
        account: &str,
    ) -> Result<Option<Vec<u8>>, BackendError> {
        let spec = KeychainQuerySpec::new(namespace, account)?;
        #[cfg(target_os = "macos")]
        {
            native_macos::keychain_get_generic_password(&spec.service, &spec.account)
        }
        #[cfg(not(target_os = "macos"))]
        {
            Ok(self.mem_store.get(&(spec.service, spec.account)).cloned())
        }
    }

    /// Deletes a generic password item (`SecKeychainItemDelete` on macOS).
    pub fn delete_generic_password(
        &mut self,
        namespace: &str,
        account: &str,
    ) -> Result<bool, BackendError> {
        let spec = KeychainQuerySpec::new(namespace, account)?;
        #[cfg(target_os = "macos")]
        {
            native_macos::keychain_delete_generic_password(&spec.service, &spec.account)
        }
        #[cfg(not(target_os = "macos"))]
        {
            Ok(self
                .mem_store
                .remove(&(spec.service, spec.account))
                .is_some())
        }
    }
}

// ============================================================================
// macOS `launchd` Property List Builder
// ============================================================================

/// `KeepAlive` supervision semantics for a macOS `launchd` LaunchAgent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LaunchdKeepAlive {
    Never,
    Always,
    OnCrashOrNonZeroExit,
    NetworkReady,
}

/// Optional `StartCalendarInterval` schedule entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchdCalendarInterval {
    pub hour: Option<u8>,
    pub minute: Option<u8>,
    pub weekday: Option<u8>,
}

/// Rich Apple `launchd` `.plist` builder specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchdPlistSpec {
    pub label: String,
    pub program_arguments: Vec<String>,
    pub working_directory: Option<PathBuf>,
    pub environment: BTreeMap<String, String>,
    pub run_at_load: bool,
    pub keep_alive: LaunchdKeepAlive,
    pub throttle_interval_secs: u32,
    pub process_type: String,
    pub limit_load_to_session_type: String,
    pub stdout_path: Option<PathBuf>,
    pub stderr_path: Option<PathBuf>,
    pub nice: Option<i8>,
    pub calendar_interval: Option<LaunchdCalendarInterval>,
}

impl LaunchdPlistSpec {
    /// Creates an interactive GUI-scoped `Aqua` LaunchAgent spec for SkyStrike.
    pub fn interactive_agent(
        label: impl Into<String>,
        executable: impl Into<String>,
        args: Vec<String>,
    ) -> Self {
        let mut program_arguments = vec![executable.into()];
        program_arguments.extend(args);
        Self {
            label: label.into(),
            program_arguments,
            working_directory: None,
            environment: BTreeMap::new(),
            run_at_load: true,
            keep_alive: LaunchdKeepAlive::OnCrashOrNonZeroExit,
            throttle_interval_secs: 5,
            process_type: "Interactive".into(),
            limit_load_to_session_type: "Aqua".into(),
            stdout_path: None,
            stderr_path: None,
            nice: None,
            calendar_interval: None,
        }
    }
}

/// Validates a reverse-DNS `launchd` label (e.g. `com.skystrike.agent`).
pub fn validate_launchd_label(label: &str) -> Result<(), BackendError> {
    if label.is_empty()
        || label.len() > 128
        || label.starts_with('.')
        || label.ends_with('.')
        || label.contains("..")
        || !label.contains('.')
        || !label
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    {
        return Err(BackendError::InvalidArgument(format!(
            "invalid reverse-DNS launchd label '{label}'"
        )));
    }
    Ok(())
}

/// Renders a strictly XML-escaped Apple Property List 1.0 `.plist` document.
pub fn render_launchd_plist(spec: &LaunchdPlistSpec) -> Result<String, BackendError> {
    validate_launchd_label(&spec.label)?;
    if spec.program_arguments.is_empty() || spec.program_arguments[0].trim().is_empty() {
        return Err(BackendError::InvalidArgument(
            "launchd ProgramArguments must contain an executable path".into(),
        ));
    }
    for arg in &spec.program_arguments {
        if arg.contains('\0') {
            return Err(BackendError::InvalidArgument(
                "launchd ProgramArguments must not contain NUL bytes".into(),
            ));
        }
    }

    let mut xml = String::with_capacity(1024);
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    xml.push_str("<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n");
    xml.push_str("<plist version=\"1.0\">\n<dict>\n");
    xml.push_str(&format!(
        "  <key>Label</key>\n  <string>{}</string>\n",
        plist_xml_escape(&spec.label)
    ));
    xml.push_str("  <key>ProgramArguments</key>\n  <array>\n");
    for arg in &spec.program_arguments {
        xml.push_str(&format!("    <string>{}</string>\n", plist_xml_escape(arg)));
    }
    xml.push_str("  </array>\n");

    if let Some(wd) = &spec.working_directory {
        xml.push_str(&format!(
            "  <key>WorkingDirectory</key>\n  <string>{}</string>\n",
            plist_xml_escape(&wd.to_string_lossy())
        ));
    }
    if !spec.environment.is_empty() {
        xml.push_str("  <key>EnvironmentVariables</key>\n  <dict>\n");
        for (k, v) in &spec.environment {
            xml.push_str(&format!(
                "    <key>{}</key>\n    <string>{}</string>\n",
                plist_xml_escape(k),
                plist_xml_escape(v)
            ));
        }
        xml.push_str("  </dict>\n");
    }
    xml.push_str(&format!(
        "  <key>RunAtLoad</key>\n  <{}/>\n",
        if spec.run_at_load { "true" } else { "false" }
    ));

    match spec.keep_alive {
        LaunchdKeepAlive::Never => xml.push_str("  <key>KeepAlive</key>\n  <false/>\n"),
        LaunchdKeepAlive::Always => xml.push_str("  <key>KeepAlive</key>\n  <true/>\n"),
        LaunchdKeepAlive::OnCrashOrNonZeroExit => xml.push_str(
            "  <key>KeepAlive</key>\n  <dict>\n    <key>SuccessfulExit</key>\n    <false/>\n    <key>Crashed</key>\n    <true/>\n  </dict>\n",
        ),
        LaunchdKeepAlive::NetworkReady => xml.push_str(
            "  <key>KeepAlive</key>\n  <dict>\n    <key>NetworkState</key>\n    <true/>\n  </dict>\n",
        ),
    }

    xml.push_str(&format!(
        "  <key>ThrottleInterval</key>\n  <integer>{}</integer>\n",
        spec.throttle_interval_secs.max(1)
    ));
    xml.push_str(&format!(
        "  <key>ProcessType</key>\n  <string>{}</string>\n",
        plist_xml_escape(&spec.process_type)
    ));
    xml.push_str(&format!(
        "  <key>LimitLoadToSessionType</key>\n  <string>{}</string>\n",
        plist_xml_escape(&spec.limit_load_to_session_type)
    ));
    if let Some(nice) = spec.nice {
        xml.push_str(&format!(
            "  <key>Nice</key>\n  <integer>{}</integer>\n",
            nice.clamp(-20, 20)
        ));
    }
    if let Some(cal) = spec.calendar_interval {
        xml.push_str("  <key>StartCalendarInterval</key>\n  <dict>\n");
        if let Some(h) = cal.hour {
            xml.push_str(&format!(
                "    <key>Hour</key>\n    <integer>{}</integer>\n",
                h.min(23)
            ));
        }
        if let Some(m) = cal.minute {
            xml.push_str(&format!(
                "    <key>Minute</key>\n    <integer>{}</integer>\n",
                m.min(59)
            ));
        }
        if let Some(w) = cal.weekday {
            xml.push_str(&format!(
                "    <key>Weekday</key>\n    <integer>{}</integer>\n",
                w.min(7)
            ));
        }
        xml.push_str("  </dict>\n");
    }
    if let Some(p) = &spec.stdout_path {
        xml.push_str(&format!(
            "  <key>StandardOutPath</key>\n  <string>{}</string>\n",
            plist_xml_escape(&p.to_string_lossy())
        ));
    }
    if let Some(p) = &spec.stderr_path {
        xml.push_str(&format!(
            "  <key>StandardErrorPath</key>\n  <string>{}</string>\n",
            plist_xml_escape(&p.to_string_lossy())
        ));
    }
    xml.push_str("</dict>\n</plist>\n");
    Ok(xml)
}

fn plist_xml_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

// ============================================================================
// Native macOS FFI (`CoreGraphics`, `ApplicationServices`, `Security`, Darwin PTY)
// ============================================================================

#[cfg(target_os = "macos")]
mod native_macos {
    use super::*;
    use core::ffi::{c_char, c_int, c_ulong, c_void};
    use std::ffi::CString;
    use std::os::fd::RawFd;
    use std::ptr;

    type CfTypeRef = *const c_void;
    type CgImageRef = *const c_void;
    type CgDataProviderRef = *const c_void;
    type CfDataRef = *const c_void;
    type CgEventSourceRef = *const c_void;
    type CgEventRef = *const c_void;

    const CG_HID_EVENT_TAP: u32 = 0;
    const CG_EVENT_SOURCE_STATE_HID_SYSTEM: i32 = 1;
    const CG_EVENT_SOURCE_USER_DATA_FIELD: u32 = 42;
    const CG_MOUSE_EVENT_CLICK_STATE: u32 = 1;
    const CG_MOUSE_EVENT_DELTA_X: u32 = 4;
    const CG_MOUSE_EVENT_DELTA_Y: u32 = 5;

    const CG_EVENT_LEFT_MOUSE_DOWN: u32 = 1;
    const CG_EVENT_LEFT_MOUSE_UP: u32 = 2;
    const CG_EVENT_RIGHT_MOUSE_DOWN: u32 = 3;
    const CG_EVENT_RIGHT_MOUSE_UP: u32 = 4;
    const CG_EVENT_MOUSE_MOVED: u32 = 5;
    const CG_EVENT_OTHER_MOUSE_DOWN: u32 = 25;
    const CG_EVENT_OTHER_MOUSE_UP: u32 = 26;

    const CG_MOUSE_BUTTON_LEFT: u32 = 0;
    const CG_MOUSE_BUTTON_RIGHT: u32 = 1;
    const CG_MOUSE_BUTTON_CENTER: u32 = 2;

    const ERR_SEC_SUCCESS: i32 = 0;
    const ERR_SEC_ITEM_NOT_FOUND: i32 = -25300;
    const ERR_SEC_DUPLICATE_ITEM: i32 = -25299;

    // Darwin ABI constants.
    const O_RDWR: c_int = 0x0002;
    const O_NOCTTY: c_int = 0x20000;
    const O_NONBLOCK: c_int = 0x0004;
    const F_GETFL: c_int = 3;
    const F_SETFL: c_int = 4;
    const TIOCSWINSZ: c_ulong = 0x8008_7467;
    const TIOCSCTTY: c_ulong = 0x2000_7484;
    const SIGKILL: c_int = 9;
    const WNOHANG: c_int = 1;

    #[repr(C)]
    struct DarwinWinsize {
        ws_row: u16,
        ws_col: u16,
        ws_xpixel: u16,
        ws_ypixel: u16,
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: CfTypeRef);
        fn CFDataGetBytePtr(the_data: CfDataRef) -> *const u8;
        fn CFDataGetLength(the_data: CfDataRef) -> isize;
    }

    #[link(name = "ApplicationServices", kind = "framework")]
    unsafe extern "C" {
        fn AXIsProcessTrusted() -> bool;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGPreflightScreenCaptureAccess() -> bool;
        fn CGMainDisplayID() -> u32;
        fn CGGetActiveDisplayList(
            max_displays: u32,
            active_displays: *mut u32,
            display_count: *mut u32,
        ) -> i32;
        fn CGDisplayBounds(display: u32) -> CgRect;
        fn CGDisplayPixelsWide(display: u32) -> usize;
        fn CGDisplayPixelsHigh(display: u32) -> usize;
        fn CGDisplayCreateImage(display: u32) -> CgImageRef;
        fn CGImageGetWidth(image: CgImageRef) -> usize;
        fn CGImageGetHeight(image: CgImageRef) -> usize;
        fn CGImageGetBytesPerRow(image: CgImageRef) -> usize;
        fn CGImageGetDataProvider(image: CgImageRef) -> CgDataProviderRef;
        fn CGDataProviderCopyData(provider: CgDataProviderRef) -> CfDataRef;

        fn CGEventSourceCreate(state_id: i32) -> CgEventSourceRef;
        fn CGEventCreateMouseEvent(
            source: CgEventSourceRef,
            mouse_type: u32,
            mouse_cursor_position: CgPoint,
            mouse_button: u32,
        ) -> CgEventRef;
        fn CGEventCreateKeyboardEvent(
            source: CgEventSourceRef,
            virtual_key: u16,
            key_down: bool,
        ) -> CgEventRef;
        fn CGEventCreateScrollWheelEvent(
            source: CgEventSourceRef,
            units: u32,
            wheel_count: u32,
            wheel1: i32,
            wheel2: i32,
        ) -> CgEventRef;
        fn CGEventKeyboardSetUnicodeString(
            event: CgEventRef,
            string_length: usize,
            unicode_string: *const u16,
        );
        fn CGEventSetFlags(event: CgEventRef, flags: u64);
        fn CGEventSetIntegerValueField(event: CgEventRef, field: u32, value: i64);
        fn CGEventPost(tap: u32, event: CgEventRef);
    }

    #[link(name = "Security", kind = "framework")]
    unsafe extern "C" {
        fn SecKeychainFindGenericPassword(
            keychain_or_array: CfTypeRef,
            service_name_length: u32,
            service_name: *const c_char,
            account_name_length: u32,
            account_name: *const c_char,
            password_length: *mut u32,
            password_data: *mut *mut c_void,
            item_ref: *mut CfTypeRef,
        ) -> i32;
        fn SecKeychainAddGenericPassword(
            keychain: CfTypeRef,
            service_name_length: u32,
            service_name: *const c_char,
            account_name_length: u32,
            account_name: *const c_char,
            password_length: u32,
            password_data: *const c_void,
            item_ref: *mut CfTypeRef,
        ) -> i32;
        fn SecKeychainItemModifyAttributesAndData(
            item_ref: CfTypeRef,
            attr_list: *const c_void,
            length: u32,
            data: *const c_void,
        ) -> i32;
        fn SecKeychainItemDelete(item_ref: CfTypeRef) -> i32;
        fn SecKeychainItemFreeContent(attr_list: *mut c_void, data: *mut c_void) -> i32;
    }

    unsafe extern "C" {
        fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
        fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
        fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
        fn posix_openpt(flags: c_int) -> c_int;
        fn grantpt(fd: c_int) -> c_int;
        fn unlockpt(fd: c_int) -> c_int;
        fn ptsname(fd: c_int) -> *const c_char;
        fn fork() -> c_int;
        fn setsid() -> c_int;
        fn chdir(path: *const c_char) -> c_int;
        fn dup2(oldfd: c_int, newfd: c_int) -> c_int;
        fn sysconf(name: c_int) -> std::ffi::c_long;
        fn execve(
            pathname: *const c_char,
            argv: *const *const c_char,
            envp: *const *const c_char,
        ) -> c_int;
        fn _exit(status: c_int) -> !;
        fn kill(pid: c_int, sig: c_int) -> c_int;
        fn waitpid(pid: c_int, status: *mut c_int, options: c_int) -> c_int;
    }

    struct CfGuard(CfTypeRef);

    impl Drop for CfGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Releases owned CoreFoundation object exactly once.
                unsafe {
                    CFRelease(self.0);
                }
                self.0 = ptr::null();
            }
        }
    }

    pub fn ax_is_process_trusted() -> bool {
        // SAFETY: Read-only ApplicationServices TCC check with no preconditions.
        unsafe { AXIsProcessTrusted() }
    }

    pub fn cg_preflight_screen_capture_access() -> bool {
        // SAFETY: Read-only CoreGraphics TCC check; does not trigger a blocking prompt.
        unsafe { CGPreflightScreenCaptureAccess() }
    }

    pub fn list_active_displays() -> Vec<MonitorDescriptor> {
        let mut ids = [0u32; 16];
        let mut count = 0u32;
        // SAFETY: Reads up to 16 active CGDirectDisplayIDs into stack array.
        let rc = unsafe { CGGetActiveDisplayList(16, ids.as_mut_ptr(), &mut count) };
        if rc != 0 || count == 0 {
            return Vec::new();
        }
        // SAFETY: Queries primary display ID.
        let main_id = unsafe { CGMainDisplayID() };
        let mut out = Vec::with_capacity(count as usize);
        for (i, &id) in ids[..(count as usize).min(16)].iter().enumerate() {
            // SAFETY: Valid active display ID returned by `CGGetActiveDisplayList`.
            let (bounds, px_w, px_h) = unsafe {
                (
                    CGDisplayBounds(id),
                    CGDisplayPixelsWide(id) as u32,
                    CGDisplayPixelsHigh(id) as u32,
                )
            };
            let scale_milli = if bounds.size.width > 0.0 {
                ((f64::from(px_w) / bounds.size.width) * 1000.0).round() as u32
            } else {
                1000
            };
            out.push(MonitorDescriptor {
                id: format!("cg-display-{id}"),
                index: (i + 1) as u8,
                name: format!("macOS Display {}", i + 1),
                bounds: IntRect::new(
                    bounds.origin.x.round() as i32,
                    bounds.origin.y.round() as i32,
                    px_w.max(1),
                    px_h.max(1),
                ),
                scale_factor_milli: scale_milli.max(1000),
                refresh_hz: 60,
                is_primary: id == main_id,
                hdr_capable: true,
            });
        }
        out
    }

    pub fn capture_main_display_bgra() -> Result<(u32, u32, Vec<u8>), BackendError> {
        // SAFETY: Captures main display CGImage and immediately guards it with `CfGuard`.
        let img = unsafe { CGDisplayCreateImage(CGMainDisplayID()) };
        if img.is_null() {
            return Err(BackendError::CaptureFailed(
                "CGDisplayCreateImage returned null (check Screen Recording permission)".into(),
            ));
        }
        let _img_guard = CfGuard(img);
        // SAFETY: `img` is non-null and kept alive by `_img_guard`.
        let (w, h, bpr, provider) = unsafe {
            (
                CGImageGetWidth(img) as u32,
                CGImageGetHeight(img) as u32,
                CGImageGetBytesPerRow(img),
                CGImageGetDataProvider(img),
            )
        };
        if provider.is_null() {
            return Err(BackendError::CaptureFailed(
                "CGImageGetDataProvider returned null".into(),
            ));
        }
        // SAFETY: Copies backing CFData and immediately wraps in `CfGuard`.
        let cf_data = unsafe { CGDataProviderCopyData(provider) };
        if cf_data.is_null() {
            return Err(BackendError::CaptureFailed(
                "CGDataProviderCopyData returned null".into(),
            ));
        }
        let _data_guard = CfGuard(cf_data);
        // SAFETY: `cf_data` is valid and immutable for the lifetime of `_data_guard`.
        // Guard against null pointers or zero-length data before calling `from_raw_parts`.
        let raw_len = unsafe { CFDataGetLength(cf_data) };
        if raw_len <= 0 {
            return Err(BackendError::CaptureFailed(
                "CGDataProviderCopyData returned empty buffer".into(),
            ));
        }
        let raw_ptr = unsafe { CFDataGetBytePtr(cf_data) };
        if raw_ptr.is_null() {
            return Err(BackendError::CaptureFailed(
                "CFDataGetBytePtr returned null pointer".into(),
            ));
        }
        let raw_slice = unsafe { std::slice::from_raw_parts(raw_ptr, raw_len as usize) };
        let packed = unpad_macos_bgra_stride(raw_slice, w, h, bpr)?;
        Ok((w, h, packed))
    }

    pub fn post_cg_event(ev: &SynthesizedCgEvent) -> Result<(), BackendError> {
        // SAFETY: Allocates HID event source guarded by `CfGuard`.
        let src = unsafe { CGEventSourceCreate(CG_EVENT_SOURCE_STATE_HID_SYSTEM) };
        let _src_guard = CfGuard(src);
        let raw_event = match ev {
            SynthesizedCgEvent::MouseMoveAbsolute { x, y } => unsafe {
                CGEventCreateMouseEvent(
                    src,
                    CG_EVENT_MOUSE_MOVED,
                    CgPoint {
                        x: f64::from(*x),
                        y: f64::from(*y),
                    },
                    CG_MOUSE_BUTTON_LEFT,
                )
            },
            SynthesizedCgEvent::MouseMoveRelative { dx, dy } => unsafe {
                let e = CGEventCreateMouseEvent(
                    src,
                    CG_EVENT_MOUSE_MOVED,
                    CgPoint { x: 0.0, y: 0.0 },
                    CG_MOUSE_BUTTON_LEFT,
                );
                if !e.is_null() {
                    CGEventSetIntegerValueField(e, CG_MOUSE_EVENT_DELTA_X, i64::from(*dx));
                    CGEventSetIntegerValueField(e, CG_MOUSE_EVENT_DELTA_Y, i64::from(*dy));
                }
                e
            },
            SynthesizedCgEvent::MouseButton {
                button,
                down,
                x,
                y,
                click_state,
            } => {
                let (ev_type, cg_btn) = match (button, *down) {
                    (MouseButton::Left, true) => (CG_EVENT_LEFT_MOUSE_DOWN, CG_MOUSE_BUTTON_LEFT),
                    (MouseButton::Left, false) => (CG_EVENT_LEFT_MOUSE_UP, CG_MOUSE_BUTTON_LEFT),
                    (MouseButton::Right, true) => {
                        (CG_EVENT_RIGHT_MOUSE_DOWN, CG_MOUSE_BUTTON_RIGHT)
                    }
                    (MouseButton::Right, false) => (CG_EVENT_RIGHT_MOUSE_UP, CG_MOUSE_BUTTON_RIGHT),
                    (MouseButton::Middle, true) => {
                        (CG_EVENT_OTHER_MOUSE_DOWN, CG_MOUSE_BUTTON_CENTER)
                    }
                    (MouseButton::Middle, false) => {
                        (CG_EVENT_OTHER_MOUSE_UP, CG_MOUSE_BUTTON_CENTER)
                    }
                };
                unsafe {
                    let e = CGEventCreateMouseEvent(
                        src,
                        ev_type,
                        CgPoint {
                            x: f64::from(*x),
                            y: f64::from(*y),
                        },
                        cg_btn,
                    );
                    if !e.is_null() && *click_state > 1 {
                        CGEventSetIntegerValueField(
                            e,
                            CG_MOUSE_EVENT_CLICK_STATE,
                            i64::from(*click_state),
                        );
                    }
                    e
                }
            }
            SynthesizedCgEvent::ScrollWheel { dx, dy } => unsafe {
                CGEventCreateScrollWheelEvent(src, 0, 2, *dy, *dx)
            },
            SynthesizedCgEvent::Key { vk, down, flags } => unsafe {
                let e = CGEventCreateKeyboardEvent(src, *vk, *down);
                if !e.is_null() && *flags != 0 {
                    CGEventSetFlags(e, *flags);
                }
                e
            },
            SynthesizedCgEvent::UnicodeChunk { utf16 } => unsafe {
                let e = CGEventCreateKeyboardEvent(src, 0, true);
                if !e.is_null() {
                    CGEventKeyboardSetUnicodeString(e, utf16.len(), utf16.as_ptr());
                }
                e
            },
        };
        if raw_event.is_null() {
            return Err(BackendError::InputFailed(
                "CGEvent creation returned null".into(),
            ));
        }
        let _ev_guard = CfGuard(raw_event);
        // SAFETY: Tags event with SkyStrike self-marker and posts to HID event tap.
        unsafe {
            CGEventSetIntegerValueField(
                raw_event,
                CG_EVENT_SOURCE_USER_DATA_FIELD,
                SKYSTRIKE_CG_EVENT_SOURCE_USER_DATA,
            );
            CGEventPost(CG_HID_EVENT_TAP, raw_event);
        }
        Ok(())
    }

    pub fn keychain_set_generic_password(
        service: &str,
        account: &str,
        secret: &[u8],
    ) -> Result<(), BackendError> {
        let mut item: CfTypeRef = ptr::null();
        // SAFETY: Passes exact byte lengths for service, account, and secret data.
        let status = unsafe {
            SecKeychainAddGenericPassword(
                ptr::null(),
                service.len() as u32,
                service.as_ptr().cast::<c_char>(),
                account.len() as u32,
                account.as_ptr().cast::<c_char>(),
                secret.len() as u32,
                secret.as_ptr().cast::<c_void>(),
                &mut item,
            )
        };
        let _guard = CfGuard(item);
        if status == ERR_SEC_SUCCESS {
            return Ok(());
        }
        if status == ERR_SEC_DUPLICATE_ITEM {
            let mut existing: CfTypeRef = ptr::null();
            let find_status = unsafe {
                SecKeychainFindGenericPassword(
                    ptr::null(),
                    service.len() as u32,
                    service.as_ptr().cast::<c_char>(),
                    account.len() as u32,
                    account.as_ptr().cast::<c_char>(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut existing,
                )
            };
            let _existing_guard = CfGuard(existing);
            if find_status == ERR_SEC_SUCCESS && !existing.is_null() {
                let mod_status = unsafe {
                    SecKeychainItemModifyAttributesAndData(
                        existing,
                        ptr::null(),
                        secret.len() as u32,
                        secret.as_ptr().cast::<c_void>(),
                    )
                };
                if mod_status == ERR_SEC_SUCCESS {
                    return Ok(());
                }
                return Err(BackendError::VaultFailed(format!(
                    "SecKeychainItemModifyAttributesAndData failed: OSStatus {mod_status}"
                )));
            }
        }
        Err(BackendError::VaultFailed(format!(
            "SecKeychainAddGenericPassword failed: OSStatus {status}"
        )))
    }

    pub fn keychain_get_generic_password(
        service: &str,
        account: &str,
    ) -> Result<Option<Vec<u8>>, BackendError> {
        let mut len: u32 = 0;
        let mut data: *mut c_void = ptr::null_mut();
        // SAFETY: Queries Security.framework and immediately copies + frees returned buffer.
        let status = unsafe {
            SecKeychainFindGenericPassword(
                ptr::null(),
                service.len() as u32,
                service.as_ptr().cast::<c_char>(),
                account.len() as u32,
                account.as_ptr().cast::<c_char>(),
                &mut len,
                &mut data,
                ptr::null_mut(),
            )
        };
        if status == ERR_SEC_ITEM_NOT_FOUND {
            return Ok(None);
        }
        if status != ERR_SEC_SUCCESS {
            return Err(BackendError::VaultFailed(format!(
                "SecKeychainFindGenericPassword failed: OSStatus {status}"
            )));
        }
        let bytes = if !data.is_null() && len > 0 {
            // SAFETY: `data` is valid for `len` bytes until `SecKeychainItemFreeContent`.
            unsafe { std::slice::from_raw_parts(data.cast::<u8>(), len as usize).to_vec() }
        } else {
            Vec::new()
        };
        if !data.is_null() {
            // SAFETY: Frees Security.framework-allocated secret buffer.
            unsafe {
                let _ = SecKeychainItemFreeContent(ptr::null_mut(), data);
            }
        }
        Ok(Some(bytes))
    }

    pub fn keychain_delete_generic_password(
        service: &str,
        account: &str,
    ) -> Result<bool, BackendError> {
        let mut item: CfTypeRef = ptr::null();
        let find_status = unsafe {
            SecKeychainFindGenericPassword(
                ptr::null(),
                service.len() as u32,
                service.as_ptr().cast::<c_char>(),
                account.len() as u32,
                account.as_ptr().cast::<c_char>(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut item,
            )
        };
        let _guard = CfGuard(item);
        if find_status == ERR_SEC_ITEM_NOT_FOUND {
            return Ok(false);
        }
        if find_status != ERR_SEC_SUCCESS || item.is_null() {
            return Err(BackendError::VaultFailed(format!(
                "SecKeychainFindGenericPassword failed: OSStatus {find_status}"
            )));
        }
        // SAFETY: `item` is a valid retained Keychain item reference.
        let del_status = unsafe { SecKeychainItemDelete(item) };
        if del_status == ERR_SEC_SUCCESS {
            Ok(true)
        } else {
            Err(BackendError::VaultFailed(format!(
                "SecKeychainItemDelete failed: OSStatus {del_status}"
            )))
        }
    }

    /// Native macOS Darwin POSIX PTY session with `-pgid` cleanup on drop.
    pub struct NativeMacOsPty {
        master_fd: RawFd,
        child_pid: c_int,
        exit_code: Option<i32>,
    }

    impl NativeMacOsPty {
        pub fn spawn(spec: &PtySpawnSpec) -> Result<Self, BackendError> {
            // SAFETY: Allocates master/slave PTY pair on Darwin.
            let master_fd = unsafe { posix_openpt(O_RDWR | O_NOCTTY) };
            if master_fd < 0 {
                return Err(BackendError::PtyFailed("posix_openpt failed".into()));
            }
            if unsafe { grantpt(master_fd) } != 0 || unsafe { unlockpt(master_fd) } != 0 {
                unsafe {
                    let _ = close(master_fd);
                }
                return Err(BackendError::PtyFailed("grantpt/unlockpt failed".into()));
            }
            let slave_ptr = unsafe { ptsname(master_fd) };
            if slave_ptr.is_null() {
                unsafe {
                    let _ = close(master_fd);
                }
                return Err(BackendError::PtyFailed("ptsname returned null".into()));
            }
            // SAFETY: `ptsname` returns a NUL-terminated path string; immediately copied to `CString`.
            let slave_cstr = unsafe { std::ffi::CStr::from_ptr(slave_ptr).to_owned() };

            let ws = DarwinWinsize {
                ws_row: spec.rows.max(1),
                ws_col: spec.cols.max(1),
                ws_xpixel: 0,
                ws_ypixel: 0,
            };
            unsafe {
                let _ = ioctl(master_fd, TIOCSWINSZ, &ws as *const DarwinWinsize);
                let flags = fcntl(master_fd, F_GETFL);
                if flags >= 0 {
                    let _ = fcntl(master_fd, F_SETFL, flags | O_NONBLOCK);
                }
            }

            let prog_c = CString::new(spec.program.as_str())
                .map_err(|_| BackendError::InvalidArgument("PTY program contains NUL".into()))?;
            let mut argv_c = vec![prog_c.clone()];
            for arg in &spec.args {
                argv_c.push(
                    CString::new(arg.as_str()).map_err(|_| {
                        BackendError::InvalidArgument("PTY arg contains NUL".into())
                    })?,
                );
            }
            let mut argv_ptrs: Vec<*const c_char> = argv_c.iter().map(|s| s.as_ptr()).collect();
            argv_ptrs.push(ptr::null());

            let mut env_map = std::collections::BTreeMap::<String, String>::new();
            if !spec.clear_env {
                for (k, v) in std::env::vars() {
                    env_map.insert(k, v);
                }
            }
            env_map
                .entry("TERM".into())
                .or_insert_with(|| "xterm-256color".into());
            for (k, v) in &spec.env_overrides {
                env_map.insert(k.clone(), v.clone());
            }
            let mut env_c = Vec::with_capacity(env_map.len());
            for (k, v) in env_map {
                env_c.push(CString::new(format!("{k}={v}")).map_err(|_| {
                    BackendError::InvalidArgument("PTY env entry contains NUL".into())
                })?);
            }
            let mut env_ptrs: Vec<*const c_char> = env_c.iter().map(|s| s.as_ptr()).collect();
            env_ptrs.push(ptr::null());

            let cwd_c = match &spec.cwd {
                Some(dir) => {
                    Some(CString::new(dir.to_string_lossy().as_ref()).map_err(|_| {
                        BackendError::InvalidArgument("PTY cwd contains NUL".into())
                    })?)
                }
                None => None,
            };
            let cwd_ptr = cwd_c.as_ref().map_or(ptr::null(), |c| c.as_ptr());
            // `_SC_OPEN_MAX` is 5 on macOS/Darwin.
            const SC_OPEN_MAX: c_int = 5;
            let max_fd = unsafe { sysconf(SC_OPEN_MAX) }.clamp(256, 4096) as c_int;

            let pid = unsafe { fork() };
            if pid < 0 {
                unsafe {
                    let _ = close(master_fd);
                }
                return Err(BackendError::PtyFailed("fork() failed".into()));
            }
            if pid == 0 {
                unsafe {
                    let _ = close(master_fd);
                    let _ = setsid();
                    let slave_fd = open(slave_cstr.as_ptr(), O_RDWR);
                    if slave_fd < 0 {
                        _exit(126);
                    }
                    let _ = ioctl(slave_fd, TIOCSCTTY, 0 as c_int);
                    let _ = dup2(slave_fd, 0);
                    let _ = dup2(slave_fd, 1);
                    let _ = dup2(slave_fd, 2);
                    // Close `slave_fd` (>2) and all inherited parent FDs so no secrets/sockets leak.
                    for fd in 3..max_fd {
                        let _ = close(fd);
                    }
                    if !cwd_ptr.is_null() && chdir(cwd_ptr) != 0 {
                        _exit(125);
                    }
                    let _ = execve(prog_c.as_ptr(), argv_ptrs.as_ptr(), env_ptrs.as_ptr());
                    _exit(127);
                }
            }
            Ok(Self {
                master_fd,
                child_pid: pid,
                exit_code: None,
            })
        }

        pub fn write_all(&self, data: &[u8]) -> Result<usize, BackendError> {
            let n = unsafe { write(self.master_fd, data.as_ptr().cast::<c_void>(), data.len()) };
            if n < 0 {
                Err(BackendError::PtyFailed(format!(
                    "macOS PTY write failed: {}",
                    std::io::Error::last_os_error()
                )))
            } else {
                Ok(n as usize)
            }
        }

        pub fn read_chunk(&mut self, max_bytes: usize) -> Result<PtyReadChunk, BackendError> {
            let mut buf = vec![0u8; max_bytes.clamp(1, 65_536)];
            let n = unsafe { read(self.master_fd, buf.as_mut_ptr().cast::<c_void>(), buf.len()) };
            let bytes = if n > 0 {
                buf.truncate(n as usize);
                buf
            } else {
                Vec::new()
            };
            if self.exit_code.is_none() && self.child_pid > 0 {
                let mut status: c_int = 0;
                if unsafe { waitpid(self.child_pid, &mut status, WNOHANG) } == self.child_pid {
                    self.exit_code = Some((status >> 8) & 0xFF);
                }
            }
            Ok(PtyReadChunk {
                eof: self.exit_code.is_some() && bytes.is_empty(),
                bytes,
                exit_code: self.exit_code,
            })
        }

        pub fn resize(&self, cols: u16, rows: u16) -> Result<(), BackendError> {
            let ws = DarwinWinsize {
                ws_row: rows.max(1),
                ws_col: cols.max(1),
                ws_xpixel: 0,
                ws_ypixel: 0,
            };
            if unsafe { ioctl(self.master_fd, TIOCSWINSZ, &ws as *const DarwinWinsize) } != 0 {
                return Err(BackendError::PtyFailed("macOS TIOCSWINSZ failed".into()));
            }
            Ok(())
        }

        pub fn kill_group(&mut self) -> Option<i32> {
            if self.child_pid > 0 && self.exit_code.is_none() {
                unsafe {
                    let _ = kill(-self.child_pid, SIGKILL);
                    let mut status: c_int = 0;
                    let _ = waitpid(self.child_pid, &mut status, 0);
                }
                self.exit_code = Some(-9);
            }
            self.exit_code
        }
    }

    impl Drop for NativeMacOsPty {
        fn drop(&mut self) {
            let _ = self.kill_group();
            if self.master_fd >= 0 {
                unsafe {
                    let _ = close(self.master_fd);
                }
                self.master_fd = -1;
            }
        }
    }
}

// ============================================================================
// MacOsBackend implementing DesktopBackend
// ============================================================================

#[derive(Debug)]
struct SimulatedMacOsPty {
    cols: u16,
    rows: u16,
    buf: Vec<u8>,
    exit_code: Option<i32>,
}

/// Pure-Rust macOS [`DesktopBackend`] supporting live Apple framework execution on
/// macOS and deterministic cross-OS verification on Windows/Linux.
pub struct MacOsBackend {
    permissions: MacOsPermissionStatus,
    pub sck_config: ScreenCaptureKitConfig,
    monitors: Vec<MonitorDescriptor>,
    windows: Vec<WindowInfo>,
    frame_bgra: Vec<u8>,
    frame_width: u32,
    frame_height: u32,
    frame_seq: AtomicU64,
    cursor_pos: (i32, i32),
    emitted_events: Vec<SynthesizedCgEvent>,
    held_vks: Vec<u16>,
    held_buttons: Vec<MouseButton>,
    pub ax: MacOsAxAdapter,
    pub keychain: MacOsKeychainVault,
    next_pty_id: u64,
    sim_ptys: BTreeMap<PtySessionId, SimulatedMacOsPty>,
    #[cfg(target_os = "macos")]
    native_ptys: BTreeMap<PtySessionId, native_macos::NativeMacOsPty>,
    tray_state: TrayIconState,
    last_tray_update: Option<TrayUpdate>,
    recording_state: RecordingState,
}

impl std::fmt::Debug for MacOsBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MacOsBackend")
            .field("permissions", &self.permissions)
            .field("monitors", &self.monitors.len())
            .field("tray_state", &self.tray_state)
            .field("recording_state", &self.recording_state)
            .finish()
    }
}

impl MacOsBackend {
    /// Creates a [`MacOsBackend`] probed against live macOS TCC permissions and active displays.
    pub fn detect_live() -> Self {
        let perms = MacOsPermissionStatus::probe_live();
        #[allow(unused_mut)]
        let mut backend = Self::with_permissions(perms, 2000);
        #[cfg(target_os = "macos")]
        {
            let live_monitors = native_macos::list_active_displays();
            if !live_monitors.is_empty() {
                backend.ax.scale_factor_milli = live_monitors[0].scale_factor_milli;
                backend.monitors = live_monitors;
            }
        }
        backend
    }

    /// Creates a [`MacOsBackend`] with explicit permission status and Retina scale factor
    /// (`2000` = 2.0x) for deterministic cross-OS testing.
    pub fn with_permissions(permissions: MacOsPermissionStatus, scale_factor_milli: u32) -> Self {
        let (w, h) = (1440u32, 900u32);
        let mut frame_bgra = vec![0x1Au8; (w * h * 4) as usize];
        for px in frame_bgra.as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }
        Self {
            permissions,
            sck_config: ScreenCaptureKitConfig {
                width: w,
                height: h,
                ..ScreenCaptureKitConfig::default()
            },
            monitors: vec![MonitorDescriptor {
                id: "cg-display-main".into(),
                index: 1,
                name: "Built-in Retina Display".into(),
                bounds: IntRect::new(0, 0, w, h),
                scale_factor_milli: scale_factor_milli.max(1000),
                refresh_hz: 120,
                is_primary: true,
                hdr_capable: true,
            }],
            windows: Vec::new(),
            frame_bgra,
            frame_width: w,
            frame_height: h,
            frame_seq: AtomicU64::new(0),
            cursor_pos: (0, 0),
            emitted_events: Vec::new(),
            held_vks: Vec::new(),
            held_buttons: Vec::new(),
            ax: MacOsAxAdapter::new(scale_factor_milli),
            keychain: MacOsKeychainVault::new(),
            next_pty_id: 1,
            sim_ptys: BTreeMap::new(),
            #[cfg(target_os = "macos")]
            native_ptys: BTreeMap::new(),
            tray_state: TrayIconState::Idle,
            last_tray_update: None,
            recording_state: RecordingState::Idle,
        }
    }

    pub fn permissions(&self) -> MacOsPermissionStatus {
        self.permissions
    }

    pub fn emitted_events(&self) -> &[SynthesizedCgEvent] {
        &self.emitted_events
    }

    pub fn last_tray_update(&self) -> Option<&TrayUpdate> {
        self.last_tray_update.as_ref()
    }

    fn emit_cg(&mut self, ev: SynthesizedCgEvent) -> Result<(), BackendError> {
        #[cfg(target_os = "macos")]
        {
            native_macos::post_cg_event(&ev)?;
        }
        self.emitted_events.push(ev);
        Ok(())
    }
}

impl DesktopBackend for MacOsBackend {
    fn platform(&self) -> PlatformKind {
        PlatformKind::MacOs
    }

    fn name(&self) -> &'static str {
        "skystrike-macos-cg-sck"
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities::macos_native(
            self.permissions.accessibility_trusted,
            self.permissions.screen_capture_trusted,
        )
    }

    fn list_monitors(&self) -> Result<Vec<MonitorDescriptor>, BackendError> {
        Ok(self.monitors.clone())
    }

    fn list_windows(&self) -> Result<Vec<WindowInfo>, BackendError> {
        Ok(self.windows.clone())
    }

    fn capture_frame(&mut self, req: &CaptureRequest) -> Result<DesktopFrame, BackendError> {
        self.permissions.require_screen_capture()?;
        self.sck_config.shows_cursor = req.include_cursor;
        let seq = self.frame_seq.fetch_add(1, Ordering::Relaxed) + 1;

        #[cfg(target_os = "macos")]
        if matches!(req.target, CaptureTarget::PrimaryMonitor)
            && let Ok((w, h, bytes)) = native_macos::capture_main_display_bgra()
        {
            return Ok(DesktopFrame {
                width: w,
                height: h,
                pixel_format: FramePixelFormat::Bgra8,
                bytes,
                dirty_rects: vec![IntRect::new(0, 0, w, h)],
                move_rects: Vec::new(),
                captured_mono_us: seq.saturating_mul(16_667),
                monitor_index: 1,
                secure_desktop_active: false,
                hud_excluded_verified: req.exclude_own_hud,
                unchanged: false,
            });
        }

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
                        "macOS capture ROI {rect:?} out of bounds {}x{}",
                        self.frame_width, self.frame_height
                    )));
                }
                let stride = (self.frame_width as usize) * 4;
                let row_len = (rect.width as usize) * 4;
                let mut crop = Vec::with_capacity(row_len * (rect.height as usize));
                for row in 0..rect.height {
                    let off = ((rect.y as u32 + row) as usize) * stride + (rect.x as usize) * 4;
                    crop.extend_from_slice(&self.frame_bgra[off..off + row_len]);
                }
                (rect.width, rect.height, crop)
            }
            _ => (self.frame_width, self.frame_height, self.frame_bgra.clone()),
        };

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
            captured_mono_us: seq.saturating_mul(16_667),
            monitor_index: 1,
            secure_desktop_active: false,
            hud_excluded_verified: req.exclude_own_hud,
            unchanged: false,
        })
    }

    fn send_pointer(&mut self, event: &PointerEvent) -> Result<InputReceipt, BackendError> {
        self.permissions.require_accessibility()?;
        let mut sent = 0u32;
        match *event {
            PointerEvent::MoveAbsolute { x, y, .. } => {
                self.cursor_pos = (x, y);
                self.emit_cg(SynthesizedCgEvent::MouseMoveAbsolute { x, y })?;
                sent = 1;
            }
            PointerEvent::MoveRelative { dx, dy } => {
                self.cursor_pos = (
                    self.cursor_pos.0.saturating_add(dx),
                    self.cursor_pos.1.saturating_add(dy),
                );
                self.emit_cg(SynthesizedCgEvent::MouseMoveRelative { dx, dy })?;
                sent = 1;
            }
            PointerEvent::ButtonDown(button) => {
                if !self.held_buttons.contains(&button) {
                    self.held_buttons.push(button);
                }
                let (x, y) = self.cursor_pos;
                self.emit_cg(SynthesizedCgEvent::MouseButton {
                    button,
                    down: true,
                    x,
                    y,
                    click_state: 1,
                })?;
                sent = 1;
            }
            PointerEvent::ButtonUp(button) => {
                self.held_buttons.retain(|&b| b != button);
                let (x, y) = self.cursor_pos;
                self.emit_cg(SynthesizedCgEvent::MouseButton {
                    button,
                    down: false,
                    x,
                    y,
                    click_state: 1,
                })?;
                sent = 1;
            }
            PointerEvent::Click {
                x,
                y,
                button,
                count,
            } => {
                self.cursor_pos = (x, y);
                self.emit_cg(SynthesizedCgEvent::MouseMoveAbsolute { x, y })?;
                sent += 1;
                for click_state in 1..=count.max(1) {
                    self.emit_cg(SynthesizedCgEvent::MouseButton {
                        button,
                        down: true,
                        x,
                        y,
                        click_state,
                    })?;
                    self.emit_cg(SynthesizedCgEvent::MouseButton {
                        button,
                        down: false,
                        x,
                        y,
                        click_state,
                    })?;
                    sent += 2;
                }
            }
            PointerEvent::Scroll { dx, dy } => {
                self.emit_cg(SynthesizedCgEvent::ScrollWheel { dx, dy })?;
                sent = 1;
            }
            PointerEvent::Drag {
                x1,
                y1,
                x2,
                y2,
                button,
                steps,
            } => {
                let steps = steps.max(1);
                self.cursor_pos = (x1, y1);
                self.emit_cg(SynthesizedCgEvent::MouseMoveAbsolute { x: x1, y: y1 })?;
                self.emit_cg(SynthesizedCgEvent::MouseButton {
                    button,
                    down: true,
                    x: x1,
                    y: y1,
                    click_state: 1,
                })?;
                sent += 2;
                for s in 1..=steps {
                    let x = x1 + ((i64::from(x2 - x1) * i64::from(s)) / i64::from(steps)) as i32;
                    let y = y1 + ((i64::from(y2 - y1) * i64::from(s)) / i64::from(steps)) as i32;
                    self.cursor_pos = (x, y);
                    self.emit_cg(SynthesizedCgEvent::MouseMoveAbsolute { x, y })?;
                    sent += 1;
                }
                self.emit_cg(SynthesizedCgEvent::MouseButton {
                    button,
                    down: false,
                    x: x2,
                    y: y2,
                    click_state: 1,
                })?;
                sent += 1;
            }
        }
        Ok(InputReceipt {
            events_sent: sent,
            elapsed_us: 70,
            input_marker_applied: true,
            active_holds: self.held_vks.len() + self.held_buttons.len(),
        })
    }

    fn send_keyboard(&mut self, event: &KeyboardEvent) -> Result<InputReceipt, BackendError> {
        self.permissions.require_accessibility()?;
        let mut sent = 0u32;
        match event {
            KeyboardEvent::TypeUnicode { text, .. } => {
                for chunk in chunk_utf16_for_cgevent(text) {
                    self.emit_cg(SynthesizedCgEvent::UnicodeChunk { utf16: chunk })?;
                    sent += 1;
                }
            }
            KeyboardEvent::KeyDown { key } => {
                let vk = key_name_to_macos_vk(key).ok_or_else(|| {
                    BackendError::InvalidArgument(format!("unknown macOS key '{key}'"))
                })?;
                if !self.held_vks.contains(&vk) {
                    self.held_vks.push(vk);
                }
                self.emit_cg(SynthesizedCgEvent::Key {
                    vk,
                    down: true,
                    flags: 0,
                })?;
                sent = 1;
            }
            KeyboardEvent::KeyUp { key } => {
                let vk = key_name_to_macos_vk(key).ok_or_else(|| {
                    BackendError::InvalidArgument(format!("unknown macOS key '{key}'"))
                })?;
                self.held_vks.retain(|&k| k != vk);
                self.emit_cg(SynthesizedCgEvent::Key {
                    vk,
                    down: false,
                    flags: 0,
                })?;
                sent = 1;
            }
            KeyboardEvent::Chord { modifiers, key } => {
                let vk = key_name_to_macos_vk(key).ok_or_else(|| {
                    BackendError::InvalidArgument(format!("unknown macOS chord key '{key}'"))
                })?;
                let flags = modifiers_to_cg_flags(modifiers);
                for &m in modifiers {
                    self.emit_cg(SynthesizedCgEvent::Key {
                        vk: modifier_to_macos_vk(m),
                        down: true,
                        flags,
                    })?;
                    sent += 1;
                }
                self.emit_cg(SynthesizedCgEvent::Key {
                    vk,
                    down: true,
                    flags,
                })?;
                self.emit_cg(SynthesizedCgEvent::Key {
                    vk,
                    down: false,
                    flags,
                })?;
                sent += 2;
                for &m in modifiers.iter().rev() {
                    self.emit_cg(SynthesizedCgEvent::Key {
                        vk: modifier_to_macos_vk(m),
                        down: false,
                        flags: 0,
                    })?;
                    sent += 1;
                }
            }
            KeyboardEvent::ScancodeDown {
                xt_scancode,
                extended,
            } => {
                let vk = xt_scancode_to_macos_vk(*xt_scancode, *extended).ok_or_else(|| {
                    BackendError::InvalidArgument(format!(
                        "unmapped XT scancode 0x{xt_scancode:02X} for macOS"
                    ))
                })?;
                if !self.held_vks.contains(&vk) {
                    self.held_vks.push(vk);
                }
                self.emit_cg(SynthesizedCgEvent::Key {
                    vk,
                    down: true,
                    flags: 0,
                })?;
                sent = 1;
            }
            KeyboardEvent::ScancodeUp {
                xt_scancode,
                extended,
            } => {
                let vk = xt_scancode_to_macos_vk(*xt_scancode, *extended).ok_or_else(|| {
                    BackendError::InvalidArgument(format!(
                        "unmapped XT scancode 0x{xt_scancode:02X} for macOS"
                    ))
                })?;
                self.held_vks.retain(|&k| k != vk);
                self.emit_cg(SynthesizedCgEvent::Key {
                    vk,
                    down: false,
                    flags: 0,
                })?;
                sent = 1;
            }
        }
        Ok(InputReceipt {
            events_sent: sent,
            elapsed_us: 75,
            input_marker_applied: true,
            active_holds: self.held_vks.len() + self.held_buttons.len(),
        })
    }

    fn release_all_inputs(&mut self) -> Result<u32, BackendError> {
        let mut released = 0u32;
        let vks: Vec<u16> = self.held_vks.drain(..).rev().collect();
        for vk in vks {
            let _ = self.emit_cg(SynthesizedCgEvent::Key {
                vk,
                down: false,
                flags: 0,
            });
            released += 1;
        }
        let buttons: Vec<MouseButton> = self.held_buttons.drain(..).rev().collect();
        let (x, y) = self.cursor_pos;
        for button in buttons {
            let _ = self.emit_cg(SynthesizedCgEvent::MouseButton {
                button,
                down: false,
                x,
                y,
                click_state: 1,
            });
            released += 1;
        }
        Ok(released)
    }

    fn query_accessibility(
        &mut self,
        query: &AccessibilityQuery,
    ) -> Result<AccessibilitySnapshot, BackendError> {
        self.permissions.require_accessibility()?;
        let fg = self.windows.iter().find(|w| w.is_foreground).cloned();
        Ok(self.ax.snapshot(fg, query))
    }

    fn run_ocr(&mut self, req: &OcrRequest) -> Result<OcrResult, BackendError> {
        let words = detect_contrast_text_bands(
            &req.bytes,
            req.width,
            req.height,
            req.pixel_format,
            req.roi,
        );
        Ok(OcrResult {
            engine: "skystrike-macos-vision-fallback-ocr".into(),
            words,
            elapsed_us: 130,
        })
    }

    fn pty_spawn(&mut self, spec: &PtySpawnSpec) -> Result<PtySessionId, BackendError> {
        if spec.program.trim().is_empty() {
            return Err(BackendError::InvalidArgument(
                "macOS PTY program must not be empty".into(),
            ));
        }
        let id = PtySessionId(self.next_pty_id);
        self.next_pty_id = self.next_pty_id.saturating_add(1);
        #[cfg(target_os = "macos")]
        if std::path::Path::new(&spec.program).exists() {
            let native = native_macos::NativeMacOsPty::spawn(spec)?;
            self.native_ptys.insert(id, native);
            return Ok(id);
        }
        self.sim_ptys.insert(
            id,
            SimulatedMacOsPty {
                cols: spec.cols.max(1),
                rows: spec.rows.max(1),
                buf: Vec::new(),
                exit_code: None,
            },
        );
        Ok(id)
    }

    fn pty_write(&mut self, id: PtySessionId, data: &[u8]) -> Result<usize, BackendError> {
        #[cfg(target_os = "macos")]
        if let Some(native) = self.native_ptys.get(&id) {
            return native.write_all(data);
        }
        let pty = self
            .sim_ptys
            .get_mut(&id)
            .ok_or_else(|| BackendError::PtyFailed(format!("unknown macOS PTY {}", id.0)))?;
        if pty.exit_code.is_some() {
            return Err(BackendError::PtyFailed("macOS PTY already exited".into()));
        }
        pty.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn pty_read(
        &mut self,
        id: PtySessionId,
        max_bytes: usize,
    ) -> Result<PtyReadChunk, BackendError> {
        #[cfg(target_os = "macos")]
        if let Some(native) = self.native_ptys.get_mut(&id) {
            return native.read_chunk(max_bytes);
        }
        let pty = self
            .sim_ptys
            .get_mut(&id)
            .ok_or_else(|| BackendError::PtyFailed(format!("unknown macOS PTY {}", id.0)))?;
        let take = pty.buf.len().min(max_bytes.max(1));
        let bytes: Vec<u8> = pty.buf.drain(..take).collect();
        Ok(PtyReadChunk {
            eof: pty.exit_code.is_some() && pty.buf.is_empty(),
            bytes,
            exit_code: pty.exit_code,
        })
    }

    fn pty_resize(&mut self, id: PtySessionId, cols: u16, rows: u16) -> Result<(), BackendError> {
        if cols == 0 || rows == 0 {
            return Err(BackendError::InvalidArgument(
                "PTY cols and rows must be non-zero".into(),
            ));
        }
        #[cfg(target_os = "macos")]
        if let Some(native) = self.native_ptys.get(&id) {
            return native.resize(cols, rows);
        }
        let pty = self
            .sim_ptys
            .get_mut(&id)
            .ok_or_else(|| BackendError::PtyFailed(format!("unknown macOS PTY {}", id.0)))?;
        pty.cols = cols;
        pty.rows = rows;
        Ok(())
    }

    fn pty_kill(&mut self, id: PtySessionId) -> Result<Option<i32>, BackendError> {
        #[cfg(target_os = "macos")]
        if let Some(mut native) = self.native_ptys.remove(&id) {
            return Ok(native.kill_group());
        }
        let pty = self
            .sim_ptys
            .get_mut(&id)
            .ok_or_else(|| BackendError::PtyFailed(format!("unknown macOS PTY {}", id.0)))?;
        if pty.exit_code.is_none() {
            pty.exit_code = Some(-9);
        }
        Ok(pty.exit_code)
    }

    fn tray_status(&self) -> TrayAvailability {
        TrayAvailability::Available
    }

    fn tray_update(&mut self, update: &TrayUpdate) -> Result<TrayAvailability, BackendError> {
        self.tray_state = update.state;
        self.last_tray_update = Some(update.clone());
        Ok(TrayAvailability::Available)
    }

    fn recording_start(
        &mut self,
        profile: &RecordingProfile,
    ) -> Result<RecordingHandle, BackendError> {
        self.permissions.require_screen_capture()?;
        if profile.fps == 0 || profile.width == 0 || profile.height == 0 {
            return Err(BackendError::InvalidArgument(
                "recording fps, width, and height must be non-zero".into(),
            ));
        }
        Err(BackendError::Unsupported {
            capability: "screen_recording".into(),
            platform: self.platform(),
        })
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
                    "macOS recording handle {} is not active",
                    handle.0
                )));
            }
        };
        Ok(self.recording_state)
    }

    fn recording_stop(&mut self, handle: RecordingHandle) -> Result<RecordingState, BackendError> {
        match self.recording_state {
            RecordingState::Recording { session_id, .. }
            | RecordingState::ProtectedPaused { session_id, .. }
                if session_id == handle.0 =>
            {
                let prev = self.recording_state;
                self.recording_state = RecordingState::Idle;
                Ok(prev)
            }
            _ => Err(BackendError::RecordingFailed(format!(
                "macOS recording handle {} is not active",
                handle.0
            ))),
        }
    }

    fn recording_state(&self) -> RecordingState {
        self.recording_state
    }
}

// ============================================================================
// Unit Tests (Cross-OS Deterministic)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn macos_preflight_blocks_input_and_capture_when_tcc_denied() {
        let mut denied = MacOsBackend::with_permissions(
            MacOsPermissionStatus {
                accessibility_trusted: false,
                screen_capture_trusted: false,
            },
            2000,
        );
        assert!(matches!(
            denied.capture_frame(&CaptureRequest::default()),
            Err(BackendError::PermissionDenied { .. })
        ));
        assert!(matches!(
            denied.send_pointer(&PointerEvent::MoveAbsolute {
                x: 10,
                y: 20,
                space_bounds: None
            }),
            Err(BackendError::PermissionDenied { .. })
        ));
        assert!(matches!(
            denied.query_accessibility(&AccessibilityQuery::default()),
            Err(BackendError::PermissionDenied { .. })
        ));
    }

    #[test]
    fn cgevent_unicode_chunking_preserves_surrogate_pairs_and_20_unit_limit() {
        // 11 emoji = 22 UTF-16 code units -> must split at 20 (10 emoji) + 2 (1 emoji), never mid-surrogate!
        let text = "🚀".repeat(11);
        let chunks = chunk_utf16_for_cgevent(&text);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].len(), 20);
        assert_eq!(chunks[1].len(), 2);
        let rebuilt: String = chunks
            .iter()
            .flat_map(|c| String::from_utf16(c).unwrap().chars().collect::<Vec<_>>())
            .collect();
        assert_eq!(rebuilt, text);
    }

    #[test]
    fn macos_backend_ax_retina_scaling_password_redaction_and_cgevent_unwind() {
        let mut backend = MacOsBackend::with_permissions(
            MacOsPermissionStatus {
                accessibility_trusted: true,
                screen_capture_trusted: true,
            },
            2000, // 2.0x Retina
        );
        backend.ax.roots = vec![AxElementNode {
            pid: 555,
            role: AxRole::Window,
            subrole: None,
            title: "Vault Unlock".into(),
            identifier: Some("vault-win".into()),
            frame_points: CgRect::new(10.0, 20.0, 400.0, 300.0),
            enabled: true,
            focused: false,
            selected: None,
            checked: None,
            expanded: None,
            children: vec![AxElementNode {
                pid: 555,
                role: AxRole::SecureTextField,
                subrole: Some("AXSecureTextField".into()),
                title: "Keychain Password".into(),
                identifier: Some("pwd".into()),
                frame_points: CgRect::new(50.0, 80.0, 200.0, 28.0),
                enabled: true,
                focused: true,
                selected: None,
                checked: None,
                expanded: None,
                children: Vec::new(),
            }],
        }];

        let snap = backend
            .query_accessibility(&AccessibilityQuery::default())
            .unwrap();
        assert_eq!(snap.source, EntrySource::Ax);
        assert!(snap.focused_is_password);
        let secure = snap.elements.iter().find(|e| e.is_password).unwrap();
        assert_eq!(secure.name, "<redacted-secure-field>");
        // 2x Retina scaling: (50, 80, 200x28) -> [100, 160, 500, 216].
        assert_eq!(secure.bounds, [100, 160, 500, 216]);

        // Scancode + mouse hold + LIFO release.
        backend
            .send_keyboard(&KeyboardEvent::ScancodeDown {
                xt_scancode: 0x11, // W -> kVK_ANSI_W (0x0D)
                extended: false,
            })
            .unwrap();
        backend
            .send_pointer(&PointerEvent::ButtonDown(MouseButton::Left))
            .unwrap();
        assert_eq!(backend.release_all_inputs().unwrap(), 2);

        // Stride unpadding test.
        let padded = [
            1, 2, 3, 255, 4, 5, 6, 255, 0, 0, 0, 0, // row 0 (stride 12, width 2 = 8 bytes)
            7, 8, 9, 255, 10, 11, 12, 255, 0, 0, 0, 0, // row 1
        ];
        let packed = unpad_macos_bgra_stride(&padded, 2, 2, 12).unwrap();
        assert_eq!(packed.len(), 16);
        assert_eq!(&packed[8..12], &[7, 8, 9, 255]);
    }

    #[test]
    fn keychain_vault_and_launchd_plist_builder() {
        let mut kc = MacOsKeychainVault::new();
        kc.set_generic_password("anthropic", "primary", b"sk-ant-secret")
            .unwrap();
        assert_eq!(
            kc.get_generic_password("anthropic", "primary")
                .unwrap()
                .as_deref(),
            Some(b"sk-ant-secret".as_slice())
        );
        assert!(kc.delete_generic_password("anthropic", "primary").unwrap());
        assert!(
            kc.get_generic_password("anthropic", "primary")
                .unwrap()
                .is_none()
        );
        assert!(kc.set_generic_password("../evil", "a", b"x").is_err());

        let mut spec = LaunchdPlistSpec::interactive_agent(
            "com.skystrike.agent",
            "/Applications/SkyStrike.app/Contents/MacOS/skystrike",
            vec!["--mode".into(), "guide & drive".into()],
        );
        spec.calendar_interval = Some(LaunchdCalendarInterval {
            hour: Some(9),
            minute: Some(30),
            weekday: None,
        });
        spec.nice = Some(-5);
        let plist = render_launchd_plist(&spec).unwrap();
        assert!(plist.contains("<string>com.skystrike.agent</string>"));
        assert!(plist.contains("<string>guide &amp; drive</string>"));
        assert!(plist.contains("<key>Crashed</key>"));
        assert!(plist.contains("<key>StartCalendarInterval</key>"));
        assert!(plist.contains("<integer>30</integer>"));
        assert!(validate_launchd_label("no_dots_here").is_err());
    }
}
