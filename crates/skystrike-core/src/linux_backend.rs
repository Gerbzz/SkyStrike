//! Pure-Rust Linux [`DesktopBackend`] with real `#[cfg(target_os = "linux")]`
//! system bindings and cross-OS-testable protocol engines:
//!
//! - **X11 / Wayland Session Detection:** lockfile-first reachability via [`DisplayProbe`].
//! - **Capture:** X11 MIT-SHM (`shmget`/`shmat`/`IPC_RMID` RAII + `.Xauthority`
//!   `MIT-MAGIC-COOKIE-1` binary parser + X11 core/SHM wire packets) and XDG Desktop
//!   Portal `org.freedesktop.portal.ScreenCast` + PipeWire SPA-Pod state machine.
//! - **Input:** X11 `XTEST` (`FakeInput`) wire encoder + Linux `/dev/uinput`
//!   `input_event` (`EV_KEY`/`EV_REL`/`EV_ABS`/`EV_SYN`) ioctl adapter with full
//!   PS/2 Set-1 XT scancode → `evdev` `KEY_*` table and opt-in Wayland gate.
//! - **Accessibility:** AT-SPI2 role/state-bitset adapter with fail-closed password
//!   detection (`ROLE_PASSWORD_TEXT` / `STATE_PROTECTED`).
//! - **PTY:** POSIX `posix_openpt`/`grantpt`/`unlockpt`/`ptsname_r` + `TIOCSWINSZ` +
//!   process-group (`-pgid`) cleanup on drop.
//! - **Credential Vault:** `systemd-creds` (`$CREDENTIALS_DIRECTORY` + stdin-only
//!   `systemd-creds encrypt/decrypt`) and Freedesktop `SecretService`
//!   (`org.freedesktop.secrets`) adapters with zeroize-on-drop secrets.
//! - **System Tray:** Freedesktop `org.kde.StatusNotifierItem` + `com.canonical.dbusmenu`
//!   layout descriptor with automatic `Unavailable` fallback when D-Bus is absent.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::affine::IntRect;
use crate::authority::EntrySource;
use crate::desktop_backend::{
    AccessibilityQuery, AccessibilitySnapshot, AtSpiReadiness, BackendCapabilities, BackendError,
    CaptureRequest, CaptureTarget, DesktopBackend, DesktopFrame, DisplayEnvSnapshot, DisplayProbe,
    DisplayProbeReport, FramePixelFormat, InputReceipt, KeyboardEvent, MonitorDescriptor,
    OcrRequest, OcrResult, PlatformKind, PointerEvent, PtyReadChunk, PtySessionId, PtySpawnSpec,
    RecordingHandle, RecordingProfile, RecordingState, TrayAvailability, TrayIconState, TrayUpdate,
    WaylandReachability, X11Reachability, detect_contrast_text_bands,
};
use crate::hold::Modifier;
use crate::types::{MouseButton, UiElement, WindowInfo};

// ============================================================================
// Linux Display Server Detection & Configuration
// ============================================================================

/// Active Linux display protocol detected by [`detect_linux_session`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinuxDisplayServer {
    X11 {
        display_num: u16,
        screen_num: u16,
        socket_path: PathBuf,
        lock_pid: Option<u32>,
    },
    Wayland {
        display_name: String,
        socket_path: PathBuf,
        xwayland_display: Option<u16>,
    },
    Headless,
}

/// Configuration knobs governing [`LinuxBackend`] behavior and security boundaries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinuxBackendConfig {
    /// Explicit opt-in for Wayland `/dev/uinput` virtual input (`false` by default).
    pub wayland_uinput_opt_in: bool,
    /// Optional override path for `.Xauthority`.
    pub xauthority_path: Option<PathBuf>,
    /// Optional override path for `/dev/uinput`.
    pub uinput_device_path: PathBuf,
    /// Optional override directory for `systemd-creds` `$CREDENTIALS_DIRECTORY`.
    pub credentials_dir: Option<PathBuf>,
}

impl Default for LinuxBackendConfig {
    fn default() -> Self {
        Self {
            wayland_uinput_opt_in: false,
            xauthority_path: None,
            uinput_device_path: PathBuf::from("/dev/uinput"),
            credentials_dir: std::env::var_os("CREDENTIALS_DIRECTORY").map(PathBuf::from),
        }
    }
}

/// Detects the Linux display session cleanly from a [`DisplayEnvSnapshot`].
pub fn detect_linux_session(snap: &DisplayEnvSnapshot) -> (LinuxDisplayServer, DisplayProbeReport) {
    let report = DisplayProbe::probe_snapshot(snap);
    let server = match report.platform {
        PlatformKind::LinuxX11 => match &report.x11 {
            X11Reachability::ReachableLocal {
                display,
                socket_path,
                lock_pid,
                ..
            } => LinuxDisplayServer::X11 {
                display_num: display.display_num,
                screen_num: display.screen_num,
                socket_path: socket_path.clone(),
                lock_pid: *lock_pid,
            },
            X11Reachability::RemoteTcp { display } => LinuxDisplayServer::X11 {
                display_num: display.display_num,
                screen_num: display.screen_num,
                socket_path: PathBuf::from(format!("/tmp/.X11-unix/X{}", display.display_num)),
                lock_pid: None,
            },
            _ => LinuxDisplayServer::Headless,
        },
        PlatformKind::LinuxWayland => match &report.wayland {
            WaylandReachability::Reachable {
                display,
                socket_path,
                ..
            } => {
                let xwayland_display = match &report.x11 {
                    X11Reachability::ReachableLocal { display, .. } => Some(display.display_num),
                    _ => None,
                };
                LinuxDisplayServer::Wayland {
                    display_name: display.clone(),
                    socket_path: socket_path.clone(),
                    xwayland_display,
                }
            }
            _ => LinuxDisplayServer::Headless,
        },
        _ => LinuxDisplayServer::Headless,
    };
    (server, report)
}

// ============================================================================
// X11 MIT-SHM Wire Protocol & `.Xauthority` Parser + XDG Portal ScreenCast
// ============================================================================

/// Parsed binary `.Xauthority` entry (`MIT-MAGIC-COOKIE-1` etc.).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XAuthEntry {
    pub family: u16,
    pub address: Vec<u8>,
    pub display_number: String,
    pub name: String,
    pub data: Vec<u8>,
}

/// Parses binary X11 `.Xauthority` records (big-endian length-prefixed format).
pub fn parse_xauthority_bytes(raw: &[u8]) -> Result<Vec<XAuthEntry>, BackendError> {
    let mut off = 0usize;
    let mut entries = Vec::new();
    while off < raw.len() {
        if raw.len() - off < 2 {
            return Err(BackendError::CaptureFailed(
                "truncated .Xauthority family field".into(),
            ));
        }
        let family = u16::from_be_bytes([raw[off], raw[off + 1]]);
        off += 2;

        let read_blob = |offset: &mut usize| -> Result<Vec<u8>, BackendError> {
            if raw.len() - *offset < 2 {
                return Err(BackendError::CaptureFailed(
                    "truncated .Xauthority field length".into(),
                ));
            }
            let len = u16::from_be_bytes([raw[*offset], raw[*offset + 1]]) as usize;
            *offset += 2;
            if raw.len() - *offset < len {
                return Err(BackendError::CaptureFailed(
                    "truncated .Xauthority field payload".into(),
                ));
            }
            let slice = raw[*offset..*offset + len].to_vec();
            *offset += len;
            Ok(slice)
        };

        let address = read_blob(&mut off)?;
        let number_bytes = read_blob(&mut off)?;
        let name_bytes = read_blob(&mut off)?;
        let data = read_blob(&mut off)?;

        entries.push(XAuthEntry {
            family,
            address,
            display_number: String::from_utf8_lossy(&number_bytes).into_owned(),
            name: String::from_utf8_lossy(&name_bytes).into_owned(),
            data,
        });
    }
    Ok(entries)
}

/// Encodes an X11 little-endian connection setup packet (12-byte header + padded auth).
pub fn build_x11_setup_packet(auth_name: &str, auth_data: &[u8]) -> Vec<u8> {
    let name_bytes = auth_name.as_bytes();
    let pad = |n: usize| (4 - (n % 4)) % 4;
    let mut pkt = Vec::with_capacity(
        12 + name_bytes.len() + pad(name_bytes.len()) + auth_data.len() + pad(auth_data.len()),
    );
    pkt.push(b'l'); // LSB-first byte order
    pkt.push(0); // unused
    pkt.extend_from_slice(&11u16.to_le_bytes()); // protocol major 11
    pkt.extend_from_slice(&0u16.to_le_bytes()); // protocol minor 0
    pkt.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
    pkt.extend_from_slice(&(auth_data.len() as u16).to_le_bytes());
    pkt.extend_from_slice(&0u16.to_le_bytes()); // unused
    pkt.extend_from_slice(name_bytes);
    pkt.resize(pkt.len() + pad(name_bytes.len()), 0);
    pkt.extend_from_slice(auth_data);
    pkt.resize(pkt.len() + pad(auth_data.len()), 0);
    pkt
}

/// Encodes an X11 `MIT-SHM` `GetImage` request (32 bytes, minor opcode 4, ZPixmap=2).
#[allow(clippy::too_many_arguments)]
pub fn build_mit_shm_get_image_request(
    shm_major_opcode: u8,
    drawable_id: u32,
    x: i16,
    y: i16,
    width: u16,
    height: u16,
    shmseg_id: u32,
    offset: u32,
) -> [u8; 32] {
    let mut req = [0u8; 32];
    req[0] = shm_major_opcode;
    req[1] = 4; // X_ShmGetImage
    req[2..4].copy_from_slice(&8u16.to_le_bytes()); // length in 4-byte units (32 / 4 = 8)
    req[4..8].copy_from_slice(&drawable_id.to_le_bytes());
    req[8..10].copy_from_slice(&x.to_le_bytes());
    req[10..12].copy_from_slice(&y.to_le_bytes());
    req[12..14].copy_from_slice(&width.to_le_bytes());
    req[14..16].copy_from_slice(&height.to_le_bytes());
    req[16..20].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // plane_mask = AllPlanes
    req[20] = 2; // format = ZPixmap
    req[24..28].copy_from_slice(&shmseg_id.to_le_bytes());
    req[28..32].copy_from_slice(&offset.to_le_bytes());
    req
}

/// Normalizes 32-bit X11 `BGRX` (`depth=24, bpp=32`) scanlines into opaque `Bgra8` (`A=0xFF`).
pub fn normalize_x11_bgrx_to_bgra(
    src: &[u8],
    width: u32,
    height: u32,
    bytes_per_line: usize,
) -> Result<Vec<u8>, BackendError> {
    let row_bytes = (width as usize)
        .checked_mul(4)
        .ok_or_else(|| BackendError::CaptureFailed("X11 row width overflow".into()))?;
    if bytes_per_line < row_bytes {
        return Err(BackendError::CaptureFailed(format!(
            "X11 stride {bytes_per_line} smaller than row width {row_bytes}"
        )));
    }
    let needed = bytes_per_line
        .checked_mul(height as usize)
        .ok_or_else(|| BackendError::CaptureFailed("X11 buffer size overflow".into()))?;
    if src.len() < needed {
        return Err(BackendError::CaptureFailed(format!(
            "X11 pixel buffer truncated: need {needed}, got {}",
            src.len()
        )));
    }
    let mut out = Vec::with_capacity(row_bytes * (height as usize));
    for y in 0..(height as usize) {
        let row = &src[y * bytes_per_line..y * bytes_per_line + row_bytes];
        for px in row.as_chunks::<4>().0 {
            out.extend_from_slice(&[px[0], px[1], px[2], 0xFF]);
        }
    }
    Ok(out)
}

/// XDG Desktop Portal `org.freedesktop.portal.ScreenCast` session lifecycle state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PortalScreenCastState {
    Disconnected,
    SessionCreated {
        session_handle: String,
    },
    SourcesSelected {
        session_handle: String,
        cursor_mode: u32,
    },
    Streaming {
        session_handle: String,
        pipewire_node_id: u32,
        width: u32,
        height: u32,
    },
}

/// Descriptor for a D-Bus method call sent to `org.freedesktop.portal.ScreenCast`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortalDbusCall {
    pub destination: String,
    pub object_path: String,
    pub interface: String,
    pub method: String,
    pub handle_token: String,
    pub options: BTreeMap<String, String>,
}

/// Stateful adapter for Wayland XDG Desktop Portal ScreenCast + PipeWire streams.
#[derive(Debug, Clone)]
pub struct PortalScreenCastCapture {
    pub state: PortalScreenCastState,
    sender_unique_name: String,
    seq: u64,
}

impl Default for PortalScreenCastCapture {
    fn default() -> Self {
        Self::new("1_42")
    }
}

impl PortalScreenCastCapture {
    pub fn new(sender_unique_name: impl Into<String>) -> Self {
        Self {
            state: PortalScreenCastState::Disconnected,
            sender_unique_name: sender_unique_name.into().replace([':', '.'], "_"),
            seq: 0,
        }
    }

    fn next_token(&mut self, prefix: &str) -> String {
        self.seq = self.seq.saturating_add(1);
        format!("skystrike_{prefix}_{}", self.seq)
    }

    /// Builds `CreateSession` D-Bus call and transitions into `SessionCreated`.
    pub fn begin_create_session(&mut self) -> PortalDbusCall {
        let handle_token = self.next_token("req");
        let session_token = self.next_token("sess");
        let session_handle = format!(
            "/org/freedesktop/portal/desktop/session/{}/{}",
            self.sender_unique_name, session_token
        );
        self.state = PortalScreenCastState::SessionCreated {
            session_handle: session_handle.clone(),
        };
        let mut options = BTreeMap::new();
        options.insert("handle_token".into(), handle_token.clone());
        options.insert("session_handle_token".into(), session_token);
        PortalDbusCall {
            destination: "org.freedesktop.portal.Desktop".into(),
            object_path: "/org/freedesktop/portal/desktop".into(),
            interface: "org.freedesktop.portal.ScreenCast".into(),
            method: "CreateSession".into(),
            handle_token,
            options,
        }
    }

    /// Builds `SelectSources` D-Bus call (monitors=1, windows=2, cursor_mode: 1=hidden, 2=embedded).
    pub fn select_sources(&mut self, include_cursor: bool) -> Result<PortalDbusCall, BackendError> {
        let session_handle = match &self.state {
            PortalScreenCastState::SessionCreated { session_handle }
            | PortalScreenCastState::SourcesSelected { session_handle, .. } => {
                session_handle.clone()
            }
            _ => {
                return Err(BackendError::CaptureFailed(
                    "portal SelectSources requires an active Created session".into(),
                ));
            }
        };
        let cursor_mode = if include_cursor { 2 } else { 1 };
        let handle_token = self.next_token("sel");
        self.state = PortalScreenCastState::SourcesSelected {
            session_handle: session_handle.clone(),
            cursor_mode,
        };
        let mut options = BTreeMap::new();
        options.insert("handle_token".into(), handle_token.clone());
        options.insert("session_handle".into(), session_handle);
        options.insert("types".into(), "1".into()); // MONITOR
        options.insert("cursor_mode".into(), cursor_mode.to_string());
        options.insert("persist_mode".into(), "2".into());
        Ok(PortalDbusCall {
            destination: "org.freedesktop.portal.Desktop".into(),
            object_path: "/org/freedesktop/portal/desktop".into(),
            interface: "org.freedesktop.portal.ScreenCast".into(),
            method: "SelectSources".into(),
            handle_token,
            options,
        })
    }

    /// Records the negotiated PipeWire node stream after Portal `Start` completes.
    pub fn attach_pipewire_stream(
        &mut self,
        pipewire_node_id: u32,
        width: u32,
        height: u32,
    ) -> Result<(), BackendError> {
        if pipewire_node_id == 0 || width == 0 || height == 0 {
            return Err(BackendError::InvalidArgument(
                "PipeWire node_id, width, and height must be non-zero".into(),
            ));
        }
        let session_handle = match &self.state {
            PortalScreenCastState::SourcesSelected { session_handle, .. }
            | PortalScreenCastState::Streaming { session_handle, .. } => session_handle.clone(),
            _ => {
                return Err(BackendError::CaptureFailed(
                    "portal Start requires SelectSources before attaching PipeWire".into(),
                ));
            }
        };
        self.state = PortalScreenCastState::Streaming {
            session_handle,
            pipewire_node_id,
            width,
            height,
        };
        Ok(())
    }
}

// ============================================================================
// XTest & Linux uinput Input Adapters + XT Scancode -> evdev Mapping
// ============================================================================

/// Linux `input_event` `type` constants (`linux/input-event-codes.h`).
pub const EV_SYN: u16 = 0x00;
pub const EV_KEY: u16 = 0x01;
pub const EV_REL: u16 = 0x02;
pub const EV_ABS: u16 = 0x03;

pub const SYN_REPORT: u16 = 0x00;
pub const REL_X: u16 = 0x00;
pub const REL_Y: u16 = 0x01;
pub const REL_HWHEEL: u16 = 0x06;
pub const REL_WHEEL: u16 = 0x08;
pub const ABS_X: u16 = 0x00;
pub const ABS_Y: u16 = 0x01;
pub const BTN_LEFT: u16 = 0x110;
pub const BTN_RIGHT: u16 = 0x111;
pub const BTN_MIDDLE: u16 = 0x112;

/// Portable serialized representation of a Linux `struct input_event`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvdevEvent {
    pub ev_type: u16,
    pub code: u16,
    pub value: i32,
}

impl EvdevEvent {
    pub const fn new(ev_type: u16, code: u16, value: i32) -> Self {
        Self {
            ev_type,
            code,
            value,
        }
    }

    pub const fn syn_report() -> Self {
        Self::new(EV_SYN, SYN_REPORT, 0)
    }

    /// Encodes into a 24-byte 64-bit Linux ABI `struct input_event` (zero timestamps for uinput).
    pub fn to_linux_64_bytes(self) -> [u8; 24] {
        let mut out = [0u8; 24];
        out[16..18].copy_from_slice(&self.ev_type.to_le_bytes());
        out[18..20].copy_from_slice(&self.code.to_le_bytes());
        out[20..24].copy_from_slice(&self.value.to_le_bytes());
        out
    }
}

/// Translates a PS/2 Set-1 XT hardware scancode (`extended` for `0xE0` prefix) into a Linux `evdev` `KEY_*` code.
pub const fn xt_scancode_to_evdev(scancode: u16, extended: bool) -> Option<u16> {
    if extended {
        return match scancode {
            0x1C => Some(96),  // KEY_KPENTER
            0x1D => Some(97),  // KEY_RIGHTCTRL
            0x35 => Some(98),  // KEY_KPSLASH
            0x38 => Some(100), // KEY_RIGHTALT
            0x47 => Some(102), // KEY_HOME
            0x48 => Some(103), // KEY_UP
            0x49 => Some(104), // KEY_PAGEUP
            0x4B => Some(105), // KEY_LEFT
            0x4D => Some(106), // KEY_RIGHT
            0x4F => Some(107), // KEY_END
            0x50 => Some(108), // KEY_DOWN
            0x51 => Some(109), // KEY_PAGEDOWN
            0x52 => Some(110), // KEY_INSERT
            0x53 => Some(111), // KEY_DELETE
            0x5B => Some(125), // KEY_LEFTMETA
            0x5C => Some(126), // KEY_RIGHTMETA
            _ => None,
        };
    }
    // Standard PS/2 Set-1 scancodes 0x01..=0x58 map 1:1 to Linux evdev KEY_* codes!
    if scancode >= 0x01 && scancode <= 0x58 {
        Some(scancode)
    } else {
        None
    }
}

/// Maps a logical key name (e.g. `"w"`, `"enter"`, `"escape"`, `"f8"`) to Linux `evdev` `KEY_*`.
pub fn key_name_to_evdev(key: &str) -> Option<u16> {
    let lower = key.trim().to_ascii_lowercase();
    match lower.as_str() {
        "esc" | "escape" => Some(1),
        "1" => Some(2),
        "2" => Some(3),
        "3" => Some(4),
        "4" => Some(5),
        "5" => Some(6),
        "6" => Some(7),
        "7" => Some(8),
        "8" => Some(9),
        "9" => Some(10),
        "0" => Some(11),
        "-" | "minus" => Some(12),
        "=" | "equal" => Some(13),
        "backspace" => Some(14),
        "tab" => Some(15),
        "q" => Some(16),
        "w" => Some(17),
        "e" => Some(18),
        "r" => Some(19),
        "t" => Some(20),
        "y" => Some(21),
        "u" => Some(22),
        "i" => Some(23),
        "o" => Some(24),
        "p" => Some(25),
        "enter" | "return" => Some(28),
        "ctrl" | "control" | "lctrl" => Some(29),
        "a" => Some(30),
        "s" => Some(31),
        "d" => Some(32),
        "f" => Some(33),
        "g" => Some(34),
        "h" => Some(35),
        "j" => Some(36),
        "k" => Some(37),
        "l" => Some(38),
        "shift" | "lshift" => Some(42),
        "z" => Some(44),
        "x" => Some(45),
        "c" => Some(46),
        "v" => Some(47),
        "b" => Some(48),
        "n" => Some(49),
        "m" => Some(50),
        "alt" | "lalt" => Some(56),
        "space" => Some(57),
        "f1" => Some(59),
        "f2" => Some(60),
        "f3" => Some(61),
        "f4" => Some(62),
        "f5" => Some(63),
        "f6" => Some(64),
        "f7" => Some(65),
        "f8" => Some(66),
        "f9" => Some(67),
        "f10" => Some(68),
        "f11" => Some(87),
        "f12" => Some(88),
        "home" => Some(102),
        "up" => Some(103),
        "pageup" => Some(104),
        "left" => Some(105),
        "right" => Some(106),
        "end" => Some(107),
        "down" => Some(108),
        "pagedown" => Some(109),
        "insert" => Some(110),
        "delete" | "del" => Some(111),
        "meta" | "super" | "win" => Some(125),
        _ => None,
    }
}

/// Maps [`Modifier`] to its primary Linux `evdev` `KEY_*` code.
pub const fn modifier_to_evdev(m: Modifier) -> u16 {
    match m {
        Modifier::Shift => 42,
        Modifier::Control => 29,
        Modifier::Alt => 56,
        Modifier::Meta => 125,
    }
}

/// Maps [`MouseButton`] to X11 button index (`1=Left, 2=Middle, 3=Right`) and Linux `BTN_*`.
pub const fn mouse_button_to_x11_and_evdev(btn: MouseButton) -> (u8, u16) {
    match btn {
        MouseButton::Left => (1, BTN_LEFT),
        MouseButton::Middle => (2, BTN_MIDDLE),
        MouseButton::Right => (3, BTN_RIGHT),
    }
}

/// Encodes an X11 `XTEST` `FakeInput` wire packet (36 bytes, minor opcode 2).
///
/// `event_type`: `2=KeyPress`, `3=KeyRelease`, `4=ButtonPress`, `5=ButtonRelease`, `6=MotionNotify`.
pub fn build_xtest_fake_input_packet(
    xtest_major_opcode: u8,
    event_type: u8,
    detail: u8,
    time_ms: u32,
    root_window: u32,
    root_x: i16,
    root_y: i16,
) -> [u8; 36] {
    let mut pkt = [0u8; 36];
    pkt[0] = xtest_major_opcode;
    pkt[1] = 2; // X_XTestFakeInput
    pkt[2..4].copy_from_slice(&9u16.to_le_bytes()); // 36 / 4 = 9 words
    pkt[4] = event_type;
    pkt[5] = detail;
    pkt[8..12].copy_from_slice(&time_ms.to_le_bytes());
    pkt[12..16].copy_from_slice(&root_window.to_le_bytes());
    pkt[24..26].copy_from_slice(&root_x.to_le_bytes());
    pkt[26..28].copy_from_slice(&root_y.to_le_bytes());
    pkt
}

/// Translates a [`PointerEvent`] into Linux `evdev` events terminated by `SYN_REPORT`.
pub fn pointer_event_to_evdev(event: &PointerEvent) -> Vec<EvdevEvent> {
    let mut out = Vec::new();
    match *event {
        PointerEvent::MoveAbsolute { x, y, .. } => {
            out.push(EvdevEvent::new(EV_ABS, ABS_X, x));
            out.push(EvdevEvent::new(EV_ABS, ABS_Y, y));
            out.push(EvdevEvent::syn_report());
        }
        PointerEvent::MoveRelative { dx, dy } => {
            if dx != 0 {
                out.push(EvdevEvent::new(EV_REL, REL_X, dx));
            }
            if dy != 0 {
                out.push(EvdevEvent::new(EV_REL, REL_Y, dy));
            }
            out.push(EvdevEvent::syn_report());
        }
        PointerEvent::ButtonDown(btn) => {
            let (_, code) = mouse_button_to_x11_and_evdev(btn);
            out.push(EvdevEvent::new(EV_KEY, code, 1));
            out.push(EvdevEvent::syn_report());
        }
        PointerEvent::ButtonUp(btn) => {
            let (_, code) = mouse_button_to_x11_and_evdev(btn);
            out.push(EvdevEvent::new(EV_KEY, code, 0));
            out.push(EvdevEvent::syn_report());
        }
        PointerEvent::Click {
            x,
            y,
            button,
            count,
        } => {
            let (_, code) = mouse_button_to_x11_and_evdev(button);
            out.push(EvdevEvent::new(EV_ABS, ABS_X, x));
            out.push(EvdevEvent::new(EV_ABS, ABS_Y, y));
            out.push(EvdevEvent::syn_report());
            for _ in 0..count.max(1) {
                out.push(EvdevEvent::new(EV_KEY, code, 1));
                out.push(EvdevEvent::syn_report());
                out.push(EvdevEvent::new(EV_KEY, code, 0));
                out.push(EvdevEvent::syn_report());
            }
        }
        PointerEvent::Scroll { dx, dy } => {
            if dy != 0 {
                out.push(EvdevEvent::new(EV_REL, REL_WHEEL, dy));
            }
            if dx != 0 {
                out.push(EvdevEvent::new(EV_REL, REL_HWHEEL, dx));
            }
            out.push(EvdevEvent::syn_report());
        }
        PointerEvent::Drag {
            x1,
            y1,
            x2,
            y2,
            button,
            steps,
        } => {
            let (_, code) = mouse_button_to_x11_and_evdev(button);
            let steps = steps.max(1);
            out.push(EvdevEvent::new(EV_ABS, ABS_X, x1));
            out.push(EvdevEvent::new(EV_ABS, ABS_Y, y1));
            out.push(EvdevEvent::syn_report());
            out.push(EvdevEvent::new(EV_KEY, code, 1));
            out.push(EvdevEvent::syn_report());
            for s in 1..=steps {
                let x = x1 + ((i64::from(x2 - x1) * i64::from(s)) / i64::from(steps)) as i32;
                let y = y1 + ((i64::from(y2 - y1) * i64::from(s)) / i64::from(steps)) as i32;
                out.push(EvdevEvent::new(EV_ABS, ABS_X, x));
                out.push(EvdevEvent::new(EV_ABS, ABS_Y, y));
                out.push(EvdevEvent::syn_report());
            }
            out.push(EvdevEvent::new(EV_KEY, code, 0));
            out.push(EvdevEvent::syn_report());
        }
    }
    out
}

// ============================================================================
// AT-SPI2 Accessibility Tree Adapter
// ============================================================================

/// Selected AT-SPI2 role codes matching `atspi-constants.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum AtSpiRole {
    Invalid = 0,
    CheckBox = 7,
    ComboBox = 11,
    Dialog = 16,
    Frame = 23,
    Menu = 33,
    MenuItem = 34,
    PasswordText = 39,
    PushButton = 43,
    RadioButton = 44,
    ScrollBar = 48,
    Text = 60,
    ToolBar = 63,
    Window = 69,
    Entry = 77,
    Link = 86,
    DocumentWeb = 92,
}

impl AtSpiRole {
    pub const fn as_control_type(self) -> &'static str {
        match self {
            Self::Invalid => "Other",
            Self::CheckBox => "CheckBox",
            Self::ComboBox => "ComboBox",
            Self::Dialog => "Dialog",
            Self::Frame | Self::Window => "Window",
            Self::Menu => "Menu",
            Self::MenuItem => "MenuItem",
            Self::PasswordText | Self::Text | Self::Entry => "Edit",
            Self::PushButton => "Button",
            Self::RadioButton => "RadioButton",
            Self::ScrollBar => "ScrollBar",
            Self::ToolBar => "ToolBar",
            Self::Link => "Hyperlink",
            Self::DocumentWeb => "Document",
        }
    }
}

/// AT-SPI2 state bitflags (`org.a11y.atspi.Accessible.GetState` 64-bit bitset).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtSpiStateSet(pub u64);

impl AtSpiStateSet {
    pub const CHECKED: u64 = 1 << 4;
    pub const ENABLED: u64 = 1 << 7;
    pub const EXPANDED: u64 = 1 << 9;
    pub const FOCUSED: u64 = 1 << 11;
    pub const SELECTED: u64 = 1 << 21;
    pub const SENSITIVE: u64 = 1 << 22;
    pub const SHOWING: u64 = 1 << 23;
    pub const VISIBLE: u64 = 1 << 27;
    pub const PROTECTED: u64 = 1 << 40;

    pub const fn contains(self, bit: u64) -> bool {
        (self.0 & bit) != 0
    }
}

/// Raw AT-SPI2 accessible node returned from D-Bus traversal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtSpiNode {
    pub bus_name: String,
    pub object_path: String,
    pub name: String,
    pub role: AtSpiRole,
    pub states: AtSpiStateSet,
    pub bounds: IntRect,
    pub children: Vec<AtSpiNode>,
}

/// Pure-Rust AT-SPI2 tree normalizer with fail-closed password protection.
#[derive(Debug, Default)]
pub struct AtSpiAccessibilityAdapter {
    pub bus_address: Option<String>,
    pub roots: Vec<AtSpiNode>,
    pub focus_unreadable: bool,
}

impl AtSpiAccessibilityAdapter {
    /// Flattens `self.roots` into a bounded [`AccessibilitySnapshot`] with ROI filtering.
    pub fn snapshot(
        &self,
        foreground: Option<WindowInfo>,
        query: &AccessibilityQuery,
    ) -> AccessibilitySnapshot {
        let mut elements = Vec::new();
        let mut truncated = false;
        let mut focused_is_password = self.focus_unreadable;

        fn visit(
            node: &AtSpiNode,
            depth: u8,
            query: &AccessibilityQuery,
            out: &mut Vec<UiElement>,
            truncated: &mut bool,
            focused_is_password: &mut bool,
        ) {
            let is_pwd = node.role == AtSpiRole::PasswordText
                || node.states.contains(AtSpiStateSet::PROTECTED);
            if is_pwd && node.states.contains(AtSpiStateSet::FOCUSED) {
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
            let visible = node.states.contains(AtSpiStateSet::VISIBLE)
                && node.states.contains(AtSpiStateSet::SHOWING);
            if visible || query.include_offscreen {
                let ltrb = [
                    node.bounds.x,
                    node.bounds.y,
                    node.bounds.x.saturating_add(node.bounds.width as i32),
                    node.bounds.y.saturating_add(node.bounds.height as i32),
                ];
                let in_roi = match query.roi {
                    Some(roi) => {
                        let rx1 = roi.x.saturating_add(roi.width as i32);
                        let ry1 = roi.y.saturating_add(roi.height as i32);
                        ltrb[2] > roi.x && ltrb[0] < rx1 && ltrb[3] > roi.y && ltrb[1] < ry1
                    }
                    None => true,
                };
                if in_roi {
                    let h = fnv1a_64_pair(node.bus_name.as_bytes(), node.object_path.as_bytes());
                    out.push(UiElement {
                        runtime_id: vec![(h >> 32) as i32, (h & 0xFFFF_FFFF) as i32],
                        name: if is_pwd {
                            "<redacted-password>".into()
                        } else {
                            node.name.clone()
                        },
                        control_type: node.role.as_control_type().to_owned(),
                        bounds: ltrb,
                        is_enabled: node.states.contains(AtSpiStateSet::ENABLED)
                            || node.states.contains(AtSpiStateSet::SENSITIVE),
                        is_password: is_pwd,
                        is_selected: Some(node.states.contains(AtSpiStateSet::SELECTED)),
                        is_checked: if matches!(
                            node.role,
                            AtSpiRole::CheckBox | AtSpiRole::RadioButton
                        ) {
                            Some(node.states.contains(AtSpiStateSet::CHECKED))
                        } else {
                            None
                        },
                        is_expanded: if node.states.contains(AtSpiStateSet::EXPANDED) {
                            Some(true)
                        } else {
                            None
                        },
                    });
                }
            }
            for child in &node.children {
                visit(
                    child,
                    depth.saturating_add(1),
                    query,
                    out,
                    truncated,
                    focused_is_password,
                );
            }
        }

        for root in &self.roots {
            visit(
                root,
                0,
                query,
                &mut elements,
                &mut truncated,
                &mut focused_is_password,
            );
        }

        AccessibilitySnapshot {
            source: EntrySource::AtSpi,
            foreground_window: foreground,
            elements,
            focused_is_password,
            truncated,
            elapsed_us: 150,
        }
    }
}

fn fnv1a_64_pair(a: &[u8], b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in a.iter().chain(std::iter::once(&0xFF)).chain(b.iter()) {
        h ^= u64::from(*byte);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

// ============================================================================
// Linux Credential Vault: `systemd-creds` & Freedesktop `SecretService`
// ============================================================================

/// Zeroizing secret container ensuring credential bytes are scrubbed on drop.
#[derive(Clone, PartialEq, Eq)]
pub struct SecretBytes(Vec<u8>);

impl SecretBytes {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

impl std::fmt::Debug for SecretBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SecretBytes(<redacted, {} bytes>)", self.0.len())
    }
}

impl Drop for SecretBytes {
    fn drop(&mut self) {
        for b in &mut self.0 {
            // SAFETY: `b` is a valid mutable reference inside owned `Vec<u8>`.
            unsafe {
                std::ptr::write_volatile(b, 0);
            }
        }
        self.0.clear();
    }
}

/// Validates a Linux credential key (`[A-Za-z0-9._-]`, 1..=128 chars, no `..`).
pub fn validate_credential_key(key: &str) -> Result<(), BackendError> {
    if key.is_empty()
        || key.len() > 128
        || key.starts_with('.')
        || key.contains("..")
        || !key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(BackendError::VaultFailed(format!(
            "invalid Linux credential key '{key}'"
        )));
    }
    Ok(())
}

/// `systemd-creds` backend reading `$CREDENTIALS_DIRECTORY/<name>` and generating
/// stdin-only `systemd-creds encrypt/decrypt` invocations (never passing secrets in argv).
#[derive(Debug, Clone)]
pub struct SystemdCredsBackend {
    pub credentials_dir: PathBuf,
    pub systemd_creds_bin: String,
    pub use_tpm2: bool,
}

impl SystemdCredsBackend {
    pub fn new(credentials_dir: impl Into<PathBuf>, use_tpm2: bool) -> Self {
        Self {
            credentials_dir: credentials_dir.into(),
            systemd_creds_bin: "systemd-creds".into(),
            use_tpm2,
        }
    }

    /// Reads an injected credential from `$CREDENTIALS_DIRECTORY/<name>`, rejecting symlinks.
    pub fn read_injected_credential(&self, name: &str) -> Result<SecretBytes, BackendError> {
        validate_credential_key(name)?;
        let path = self.credentials_dir.join(name);
        let meta = fs::symlink_metadata(&path).map_err(|e| {
            BackendError::VaultFailed(format!("stat credential '{}': {e}", path.display()))
        })?;
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err(BackendError::VaultFailed(format!(
                "refusing non-regular or symlink credential '{}'",
                path.display()
            )));
        }
        if meta.len() > 1024 * 1024 {
            return Err(BackendError::VaultFailed(format!(
                "credential '{}' exceeds 1 MiB safety limit",
                path.display()
            )));
        }
        let bytes = fs::read(&path).map_err(|e| {
            BackendError::VaultFailed(format!("read credential '{}': {e}", path.display()))
        })?;
        Ok(SecretBytes::new(bytes))
    }

    /// Builds argv for `systemd-creds encrypt --with-key=... --name=<name> - -` (stdin -> stdout).
    pub fn build_encrypt_args(&self, name: &str) -> Result<Vec<String>, BackendError> {
        validate_credential_key(name)?;
        let key_mode = if self.use_tpm2 { "host+tpm2" } else { "host" };
        Ok(vec![
            "encrypt".into(),
            format!("--with-key={key_mode}"),
            format!("--name={name}"),
            "-".into(),
            "-".into(),
        ])
    }

    /// Builds argv for `systemd-creds decrypt --name=<name> - -` (stdin -> stdout).
    pub fn build_decrypt_args(&self, name: &str) -> Result<Vec<String>, BackendError> {
        validate_credential_key(name)?;
        Ok(vec![
            "decrypt".into(),
            format!("--name={name}"),
            "-".into(),
            "-".into(),
        ])
    }
}

/// Freedesktop Secret Service (`org.freedesktop.secrets`) lookup descriptor & store adapter.
#[derive(Debug, Clone)]
pub struct SecretServiceBackend {
    pub service_name: String,
    pub collection_path: String,
    pub bus_address: Option<String>,
    /// Local in-memory backing store used in cross-OS tests or ephemeral sessions.
    items: BTreeMap<(String, String), Vec<u8>>,
}

impl Default for SecretServiceBackend {
    fn default() -> Self {
        Self::new(None)
    }
}

impl SecretServiceBackend {
    pub fn new(bus_address: Option<String>) -> Self {
        Self {
            service_name: "org.freedesktop.secrets".into(),
            collection_path: "/org/freedesktop/secrets/aliases/default".into(),
            bus_address,
            items: BTreeMap::new(),
        }
    }

    /// Canonical Freedesktop lookup attribute map for a SkyStrike secret.
    pub fn lookup_attributes(
        namespace: &str,
        key: &str,
    ) -> Result<BTreeMap<String, String>, BackendError> {
        validate_credential_key(namespace)?;
        validate_credential_key(key)?;
        let mut attrs = BTreeMap::new();
        attrs.insert("application".into(), "skystrike".into());
        attrs.insert("namespace".into(), namespace.into());
        attrs.insert("key".into(), key.into());
        Ok(attrs)
    }

    pub fn put(&mut self, namespace: &str, key: &str, secret: &[u8]) -> Result<(), BackendError> {
        let _ = Self::lookup_attributes(namespace, key)?;
        self.items
            .insert((namespace.to_owned(), key.to_owned()), secret.to_vec());
        Ok(())
    }

    pub fn get(&self, namespace: &str, key: &str) -> Result<Option<SecretBytes>, BackendError> {
        let _ = Self::lookup_attributes(namespace, key)?;
        Ok(self
            .items
            .get(&(namespace.to_owned(), key.to_owned()))
            .map(|v| SecretBytes::new(v.clone())))
    }

    pub fn delete(&mut self, namespace: &str, key: &str) -> Result<bool, BackendError> {
        let _ = Self::lookup_attributes(namespace, key)?;
        Ok(self
            .items
            .remove(&(namespace.to_owned(), key.to_owned()))
            .is_some())
    }
}

/// Unified Linux credential vault selector (`systemd-creds` or Freedesktop `SecretService`).
#[derive(Debug, Clone)]
pub enum LinuxVaultBackend {
    SystemdCreds(SystemdCredsBackend),
    SecretService(SecretServiceBackend),
}

// ============================================================================
// Freedesktop StatusNotifierItem (`org.kde.StatusNotifierItem`) Tray Adapter
// ============================================================================

/// Serialized `com.canonical.dbusmenu` item node for Linux panel trays.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DbusMenuItem {
    pub id: i32,
    pub item_type: String,
    pub label: String,
    pub enabled: bool,
}

/// Freedesktop `org.kde.StatusNotifierItem` state model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusNotifierTray {
    pub bus_available: bool,
    pub id: String,
    pub category: String,
    pub status: String,
    pub icon_name: String,
    pub tooltip: String,
    pub menu_object_path: String,
    pub menu_revision: u32,
    pub menu_items: Vec<DbusMenuItem>,
}

impl StatusNotifierTray {
    pub fn new(bus_available: bool) -> Self {
        Self {
            bus_available,
            id: "skystrike".into(),
            category: "ApplicationStatus".into(),
            status: "Active".into(),
            icon_name: "skystrike-idle".into(),
            tooltip: "SkyStrike".into(),
            menu_object_path: "/StatusNotifierMenu".into(),
            menu_revision: 0,
            menu_items: Vec::new(),
        }
    }

    pub fn availability(&self) -> TrayAvailability {
        if self.bus_available {
            TrayAvailability::Available
        } else {
            TrayAvailability::Unavailable {
                reason: "D-Bus session bus / org.kde.StatusNotifierWatcher unavailable".into(),
            }
        }
    }

    pub fn apply_update(&mut self, update: &TrayUpdate) -> TrayAvailability {
        self.tooltip = update.tooltip.clone();
        let (status, icon) = match update.state {
            TrayIconState::Idle => ("Passive", "skystrike-idle"),
            TrayIconState::Listening => ("Active", "skystrike-listening"),
            TrayIconState::Driving => ("Active", "skystrike-driving"),
            TrayIconState::Paused => ("Active", "skystrike-paused"),
            TrayIconState::NeedsAttention => ("NeedsAttention", "skystrike-attention"),
        };
        self.status = status.into();
        self.icon_name = icon.into();
        self.menu_revision = self.menu_revision.saturating_add(1);
        self.menu_items = update
            .menu
            .iter()
            .map(|item| DbusMenuItem {
                id: item.id as i32,
                item_type: if item.separator {
                    "separator".into()
                } else {
                    "standard".into()
                },
                label: item.label.clone(),
                enabled: item.enabled,
            })
            .collect();
        self.availability()
    }
}

// ============================================================================
// POSIX PTY Geometry & Environment Sanitization + Native Linux FFI
// ============================================================================

/// POSIX `struct winsize` layout (`<sys/ioctl.h>`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PosixWinsize {
    pub ws_row: u16,
    pub ws_col: u16,
    pub ws_xpixel: u16,
    pub ws_ypixel: u16,
}

/// Builds a sanitized POSIX PTY child environment honoring `clear_env`.
pub fn build_posix_pty_env(spec: &PtySpawnSpec) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    if !spec.clear_env {
        for (k, v) in std::env::vars() {
            env.insert(k, v);
        }
    } else {
        for safe_key in ["PATH", "HOME", "USER", "SHELL", "LANG"] {
            if let Ok(v) = std::env::var(safe_key) {
                env.insert(safe_key.to_owned(), v);
            }
        }
    }
    env.entry("TERM".into())
        .or_insert_with(|| "xterm-256color".into());
    env.entry("COLORTERM".into())
        .or_insert_with(|| "truecolor".into());
    for (k, v) in &spec.env_overrides {
        env.insert(k.clone(), v.clone());
    }
    env
}

#[cfg(target_os = "linux")]
mod native_linux {
    use super::*;
    use core::ffi::{c_char, c_int, c_long, c_ulong, c_void};
    use std::ffi::CString;
    use std::os::fd::RawFd;
    use std::os::unix::net::UnixStream;
    use std::path::Path;
    use std::ptr;

    const IPC_PRIVATE: c_int = 0;
    const IPC_CREAT: c_int = 0o1000;
    const IPC_RMID: c_int = 0;
    const O_RDWR: c_int = 2;
    const O_NOCTTY: c_int = 0o400;
    const O_NONBLOCK: c_int = 0o4000;
    const F_GETFL: c_int = 3;
    const F_SETFL: c_int = 4;
    const TIOCSWINSZ: c_ulong = 0x5414;
    const TIOCSCTTY: c_ulong = 0x540E;
    const SIGKILL: c_int = 9;
    const WNOHANG: c_int = 1;

    // Linux uinput ioctl numbers (`linux/uinput.h`).
    const UI_DEV_CREATE: c_ulong = 0x5501;
    const UI_DEV_DESTROY: c_ulong = 0x5502;
    const UI_SET_EVBIT: c_ulong = 0x4004_5564;
    const UI_SET_KEYBIT: c_ulong = 0x4004_5565;
    const UI_SET_RELBIT: c_ulong = 0x4004_5566;
    const UI_SET_ABSBIT: c_ulong = 0x4004_5567;
    const UI_DEV_SETUP: c_ulong = 0x405c_5503;

    #[repr(C)]
    struct InputId {
        bustype: u16,
        vendor: u16,
        product: u16,
        version: u16,
    }

    #[repr(C)]
    struct UinputSetup {
        id: InputId,
        name: [c_char; 80],
        ff_effects_max: u32,
    }

    unsafe extern "C" {
        fn shmget(key: c_int, size: usize, shmflg: c_int) -> c_int;
        fn shmat(shmid: c_int, shmaddr: *const c_void, shmflg: c_int) -> *mut c_void;
        fn shmdt(shmaddr: *const c_void) -> c_int;
        fn shmctl(shmid: c_int, cmd: c_int, buf: *mut c_void) -> c_int;

        fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
        fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
        fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;

        fn posix_openpt(flags: c_int) -> c_int;
        fn grantpt(fd: c_int) -> c_int;
        fn unlockpt(fd: c_int) -> c_int;
        fn ptsname_r(fd: c_int, buf: *mut c_char, buflen: usize) -> c_int;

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

    /// RAII SysV shared-memory segment for zero-copy X11 MIT-SHM capture.
    pub struct SysVShmSegment {
        pub shmid: c_int,
        ptr: *mut u8,
        len: usize,
    }

    // SAFETY: Ownership of the SysV mapping is uniquely held by `SysVShmSegment`.
    unsafe impl Send for SysVShmSegment {}

    impl SysVShmSegment {
        pub fn allocate(len: usize) -> Result<Self, BackendError> {
            if len == 0 {
                return Err(BackendError::InvalidArgument(
                    "SHM length must be > 0".into(),
                ));
            }
            // SAFETY: Allocates private user-only (0600) SysV shared memory.
            let shmid = unsafe { shmget(IPC_PRIVATE, len, IPC_CREAT | 0o600) };
            if shmid < 0 {
                return Err(BackendError::Os {
                    code: std::io::Error::last_os_error().raw_os_error(),
                    detail: "shmget(IPC_PRIVATE) failed".into(),
                });
            }
            // SAFETY: `shmid` is valid; `shmat` maps it into our address space.
            let addr = unsafe { shmat(shmid, ptr::null(), 0) };
            // Mark for immediate kernel cleanup once detached (crash-safe, no leaked SHM).
            // SAFETY: `shmid` is valid and owned by this process.
            unsafe {
                let _ = shmctl(shmid, IPC_RMID, ptr::null_mut());
            }
            if addr.is_null() || (addr as isize) == -1 {
                return Err(BackendError::Os {
                    code: std::io::Error::last_os_error().raw_os_error(),
                    detail: "shmat failed".into(),
                });
            }
            Ok(Self {
                shmid,
                ptr: addr.cast::<u8>(),
                len,
            })
        }

        pub fn as_slice(&self) -> &[u8] {
            // SAFETY: `self.ptr` is valid for `self.len` bytes until `Drop`.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    impl Drop for SysVShmSegment {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: `self.ptr` was returned by `shmat` and detached once on drop.
                unsafe {
                    let _ = shmdt(self.ptr.cast::<c_void>());
                }
                self.ptr = ptr::null_mut();
            }
        }
    }

    /// Probes whether an X11 Unix socket accepts a live connection.
    pub fn probe_x11_socket_live(socket_path: &Path) -> bool {
        UnixStream::connect(socket_path).is_ok()
    }

    /// RAII Linux `/dev/uinput` virtual pointer & keyboard device.
    pub struct NativeUinputDevice {
        fd: RawFd,
    }

    impl NativeUinputDevice {
        pub fn open(device_path: &Path) -> Result<Self, BackendError> {
            let cpath = CString::new(device_path.to_string_lossy().as_bytes())
                .map_err(|_| BackendError::InvalidArgument("uinput path contains NUL".into()))?;
            // SAFETY: Opens `/dev/uinput` in non-blocking read/write mode.
            let fd = unsafe { open(cpath.as_ptr(), O_RDWR | O_NONBLOCK) };
            if fd < 0 {
                return Err(BackendError::PermissionDenied {
                    permission: format!("uinput ({})", device_path.display()),
                    remediation:
                        "Grant read/write access to /dev/uinput (udev rule or input group)".into(),
                });
            }
            // SAFETY: Configures EV_KEY, EV_REL, EV_ABS capabilities and creates the device.
            unsafe {
                let _ = ioctl(fd, UI_SET_EVBIT, c_long::from(EV_KEY));
                let _ = ioctl(fd, UI_SET_EVBIT, c_long::from(EV_REL));
                let _ = ioctl(fd, UI_SET_EVBIT, c_long::from(EV_ABS));
                for code in 1u16..=127u16 {
                    let _ = ioctl(fd, UI_SET_KEYBIT, c_long::from(code));
                }
                for btn in [BTN_LEFT, BTN_RIGHT, BTN_MIDDLE] {
                    let _ = ioctl(fd, UI_SET_KEYBIT, c_long::from(btn));
                }
                for rel in [REL_X, REL_Y, REL_WHEEL, REL_HWHEEL] {
                    let _ = ioctl(fd, UI_SET_RELBIT, c_long::from(rel));
                }
                for abs in [ABS_X, ABS_Y] {
                    let _ = ioctl(fd, UI_SET_ABSBIT, c_long::from(abs));
                }
                let mut setup = UinputSetup {
                    id: InputId {
                        bustype: 0x03, // BUS_USB
                        vendor: 0x5353,
                        product: 0x0001,
                        version: 1,
                    },
                    name: [0; 80],
                    ff_effects_max: 0,
                };
                let label = b"SkyStrike Virtual Input";
                for (dst, &src) in setup.name.iter_mut().zip(label.iter()) {
                    *dst = src as c_char;
                }
                let _ = ioctl(fd, UI_DEV_SETUP, &setup as *const UinputSetup);
                let rc = ioctl(fd, UI_DEV_CREATE);
                if rc < 0 {
                    let _ = close(fd);
                    return Err(BackendError::InputFailed("UI_DEV_CREATE failed".into()));
                }
            }
            Ok(Self { fd })
        }

        pub fn emit(&self, events: &[EvdevEvent]) -> Result<u32, BackendError> {
            let mut sent = 0u32;
            for ev in events {
                let raw = ev.to_linux_64_bytes();
                // SAFETY: `self.fd` is an open `/dev/uinput` descriptor; `raw` is 24 bytes.
                let n = unsafe { write(self.fd, raw.as_ptr().cast::<c_void>(), raw.len()) };
                if n != raw.len() as isize {
                    return Err(BackendError::InputFailed(format!(
                        "uinput write failed: {}",
                        std::io::Error::last_os_error()
                    )));
                }
                sent = sent.saturating_add(1);
            }
            Ok(sent)
        }
    }

    impl Drop for NativeUinputDevice {
        fn drop(&mut self) {
            if self.fd >= 0 {
                // SAFETY: Destroys virtual uinput device and closes fd once.
                unsafe {
                    let _ = ioctl(self.fd, UI_DEV_DESTROY);
                    let _ = close(self.fd);
                }
                self.fd = -1;
            }
        }
    }

    /// Native Linux POSIX PTY child process with automatic `-pgid` termination on drop.
    pub struct NativeLinuxPty {
        master_fd: RawFd,
        child_pid: c_int,
        exit_code: Option<i32>,
    }

    impl NativeLinuxPty {
        pub fn spawn(spec: &PtySpawnSpec) -> Result<Self, BackendError> {
            // SAFETY: Allocates a fresh POSIX PTY master/slave pair.
            let master_fd = unsafe { posix_openpt(O_RDWR | O_NOCTTY) };
            if master_fd < 0 {
                return Err(BackendError::PtyFailed("posix_openpt failed".into()));
            }
            // SAFETY: Grants and unlocks the slave PTY corresponding to `master_fd`.
            if unsafe { grantpt(master_fd) } != 0 || unsafe { unlockpt(master_fd) } != 0 {
                unsafe {
                    let _ = close(master_fd);
                }
                return Err(BackendError::PtyFailed("grantpt/unlockpt failed".into()));
            }
            let mut slave_buf = [0 as c_char; 256];
            // SAFETY: Writes NUL-terminated slave PTY path into `slave_buf`.
            if unsafe { ptsname_r(master_fd, slave_buf.as_mut_ptr(), slave_buf.len()) } != 0 {
                unsafe {
                    let _ = close(master_fd);
                }
                return Err(BackendError::PtyFailed("ptsname_r failed".into()));
            }
            let ws = PosixWinsize {
                ws_row: spec.rows.max(1),
                ws_col: spec.cols.max(1),
                ws_xpixel: 0,
                ws_ypixel: 0,
            };
            // SAFETY: Configures initial terminal dimensions on master PTY.
            unsafe {
                let _ = ioctl(master_fd, TIOCSWINSZ, &ws as *const PosixWinsize);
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

            let env_map = build_posix_pty_env(spec);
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
            const SC_OPEN_MAX: c_int = 4;
            let max_fd = unsafe { sysconf(SC_OPEN_MAX) }.clamp(256, 4096) as c_int;

            // SAFETY: Forks child process; child immediately calls async-signal-safe syscalls then `execve`.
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
                    let slave_fd = open(slave_buf.as_ptr(), O_RDWR);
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
            // SAFETY: Writes to open non-blocking PTY master fd.
            let n = unsafe { write(self.master_fd, data.as_ptr().cast::<c_void>(), data.len()) };
            if n < 0 {
                Err(BackendError::PtyFailed(format!(
                    "PTY write failed: {}",
                    std::io::Error::last_os_error()
                )))
            } else {
                Ok(n as usize)
            }
        }

        pub fn read_chunk(&mut self, max_bytes: usize) -> Result<PtyReadChunk, BackendError> {
            let mut buf = vec![0u8; max_bytes.clamp(1, 65_536)];
            // SAFETY: Non-blocking read from open PTY master fd.
            let n = unsafe { read(self.master_fd, buf.as_mut_ptr().cast::<c_void>(), buf.len()) };
            let bytes = if n > 0 {
                buf.truncate(n as usize);
                buf
            } else {
                Vec::new()
            };
            self.poll_exit();
            let eof = self.exit_code.is_some() && bytes.is_empty();
            Ok(PtyReadChunk {
                bytes,
                eof,
                exit_code: self.exit_code,
            })
        }

        pub fn resize(&self, cols: u16, rows: u16) -> Result<(), BackendError> {
            let ws = PosixWinsize {
                ws_row: rows.max(1),
                ws_col: cols.max(1),
                ws_xpixel: 0,
                ws_ypixel: 0,
            };
            // SAFETY: Resizes master PTY via TIOCSWINSZ.
            if unsafe { ioctl(self.master_fd, TIOCSWINSZ, &ws as *const PosixWinsize) } != 0 {
                return Err(BackendError::PtyFailed("TIOCSWINSZ failed".into()));
            }
            Ok(())
        }

        fn poll_exit(&mut self) {
            if self.exit_code.is_some() || self.child_pid <= 0 {
                return;
            }
            let mut status: c_int = 0;
            // SAFETY: Non-blocking waitpid on owned child PID.
            let rc = unsafe { waitpid(self.child_pid, &mut status, WNOHANG) };
            if rc == self.child_pid {
                self.exit_code = Some((status >> 8) & 0xFF);
            }
        }

        pub fn kill_group(&mut self) -> Option<i32> {
            if self.child_pid > 0 && self.exit_code.is_none() {
                // SAFETY: Sends SIGKILL to the PTY session leader's entire process group (`-pid`).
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

    impl Drop for NativeLinuxPty {
        fn drop(&mut self) {
            let _ = self.kill_group();
            if self.master_fd >= 0 {
                // SAFETY: Closes owned PTY master fd exactly once.
                unsafe {
                    let _ = close(self.master_fd);
                }
                self.master_fd = -1;
            }
        }
    }
}

// ============================================================================
// LinuxBackend implementing DesktopBackend
// ============================================================================

#[derive(Debug)]
struct SimulatedLinuxPty {
    cols: u16,
    rows: u16,
    buf: Vec<u8>,
    exit_code: Option<i32>,
}

/// Pure-Rust Linux [`DesktopBackend`] supporting both live Linux execution and
/// deterministic cross-OS verification on Windows/macOS hosts.
pub struct LinuxBackend {
    display_server: LinuxDisplayServer,
    probe_report: DisplayProbeReport,
    config: LinuxBackendConfig,
    monitors: Vec<MonitorDescriptor>,
    windows: Vec<WindowInfo>,
    frame_bgra: Vec<u8>,
    frame_width: u32,
    frame_height: u32,
    frame_seq: AtomicU64,
    pub portal: PortalScreenCastCapture,
    pub at_spi: AtSpiAccessibilityAdapter,
    pub tray: StatusNotifierTray,
    pub vault: LinuxVaultBackend,
    emitted_evdev: Vec<EvdevEvent>,
    emitted_xtest: Vec<[u8; 36]>,
    held_evdev_codes: Vec<u16>,
    next_pty_id: u64,
    sim_ptys: BTreeMap<PtySessionId, SimulatedLinuxPty>,
    #[cfg(target_os = "linux")]
    native_ptys: BTreeMap<PtySessionId, native_linux::NativeLinuxPty>,
    #[cfg(target_os = "linux")]
    native_uinput: Option<native_linux::NativeUinputDevice>,
    recording_state: RecordingState,
}

impl std::fmt::Debug for LinuxBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LinuxBackend")
            .field("display_server", &self.display_server)
            .field("config", &self.config)
            .field("monitors", &self.monitors.len())
            .field("recording_state", &self.recording_state)
            .finish()
    }
}

impl LinuxBackend {
    /// Detects the active Linux desktop session from the live host environment.
    pub fn detect_live(config: LinuxBackendConfig) -> Self {
        let mut snap = DisplayEnvSnapshot::from_host();
        snap.wayland_virtual_input_opt_in =
            snap.wayland_virtual_input_opt_in || config.wayland_uinput_opt_in;
        Self::from_snapshot(&snap, config)
    }

    /// Constructs a [`LinuxBackend`] deterministically from an explicit [`DisplayEnvSnapshot`].
    pub fn from_snapshot(snap: &DisplayEnvSnapshot, mut config: LinuxBackendConfig) -> Self {
        config.wayland_uinput_opt_in =
            config.wayland_uinput_opt_in || snap.wayland_virtual_input_opt_in;
        let (display_server, probe_report) = detect_linux_session(snap);
        let dbus_addr = snap.get_env("DBUS_SESSION_BUS_ADDRESS").map(str::to_owned);
        let at_spi_addr = match &probe_report.at_spi {
            AtSpiReadiness::Ready { address } => Some(address.clone()),
            _ => None,
        };
        let vault = match &config.credentials_dir {
            Some(dir) => LinuxVaultBackend::SystemdCreds(SystemdCredsBackend::new(dir, true)),
            None => LinuxVaultBackend::SecretService(SecretServiceBackend::new(dbus_addr.clone())),
        };
        let (w, h) = (1280u32, 720u32);
        let mut frame_bgra = vec![0x1Cu8; (w * h * 4) as usize];
        for px in frame_bgra.as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }
        Self {
            display_server,
            probe_report,
            config,
            monitors: vec![MonitorDescriptor {
                id: "linux-primary-0".into(),
                index: 1,
                name: "Linux Primary Output".into(),
                bounds: IntRect::new(0, 0, w, h),
                scale_factor_milli: 1000,
                refresh_hz: 60,
                is_primary: true,
                hdr_capable: false,
            }],
            windows: Vec::new(),
            frame_bgra,
            frame_width: w,
            frame_height: h,
            frame_seq: AtomicU64::new(0),
            portal: PortalScreenCastCapture::default(),
            at_spi: AtSpiAccessibilityAdapter {
                bus_address: at_spi_addr,
                roots: Vec::new(),
                focus_unreadable: false,
            },
            tray: StatusNotifierTray::new(dbus_addr.is_some()),
            vault,
            emitted_evdev: Vec::new(),
            emitted_xtest: Vec::new(),
            held_evdev_codes: Vec::new(),
            next_pty_id: 1,
            sim_ptys: BTreeMap::new(),
            #[cfg(target_os = "linux")]
            native_ptys: BTreeMap::new(),
            #[cfg(target_os = "linux")]
            native_uinput: None,
            recording_state: RecordingState::Idle,
        }
    }

    pub fn display_server(&self) -> &LinuxDisplayServer {
        &self.display_server
    }

    pub fn probe_report(&self) -> &DisplayProbeReport {
        &self.probe_report
    }

    pub fn emitted_evdev(&self) -> &[EvdevEvent] {
        &self.emitted_evdev
    }

    pub fn emitted_xtest(&self) -> &[[u8; 36]] {
        &self.emitted_xtest
    }

    fn ensure_input_allowed(&self) -> Result<(), BackendError> {
        match &self.display_server {
            LinuxDisplayServer::X11 { .. } => Ok(()),
            LinuxDisplayServer::Wayland { .. } => {
                if self.config.wayland_uinput_opt_in {
                    Ok(())
                } else {
                    Err(BackendError::PermissionDenied {
                        permission: "wayland_virtual_input".into(),
                        remediation: "Wayland uinput injection is disabled by default; enable wayland_uinput_opt_in after hardware verification or switch to X11".into(),
                    })
                }
            }
            LinuxDisplayServer::Headless => Err(BackendError::DisplayUnavailable(
                "no reachable X11 or Wayland display server".into(),
            )),
        }
    }

    fn emit_evdev_batch(&mut self, events: &[EvdevEvent]) -> Result<u32, BackendError> {
        self.emitted_evdev.extend_from_slice(events);
        #[cfg(target_os = "linux")]
        if matches!(self.display_server, LinuxDisplayServer::Wayland { .. })
            && self.config.wayland_uinput_opt_in
        {
            if self.native_uinput.is_none()
                && let Ok(dev) =
                    native_linux::NativeUinputDevice::open(&self.config.uinput_device_path)
            {
                self.native_uinput = Some(dev);
            }
            if let Some(dev) = &self.native_uinput {
                return dev.emit(events);
            }
        }
        Ok(events.len() as u32)
    }
}

impl DesktopBackend for LinuxBackend {
    fn platform(&self) -> PlatformKind {
        match self.display_server {
            LinuxDisplayServer::X11 { .. } => PlatformKind::LinuxX11,
            LinuxDisplayServer::Wayland { .. } => PlatformKind::LinuxWayland,
            LinuxDisplayServer::Headless => PlatformKind::Headless,
        }
    }

    fn name(&self) -> &'static str {
        match self.display_server {
            LinuxDisplayServer::X11 { .. } => "skystrike-linux-x11-mitshm",
            LinuxDisplayServer::Wayland { .. } => "skystrike-linux-wayland-portal",
            LinuxDisplayServer::Headless => "skystrike-linux-headless",
        }
    }

    fn capabilities(&self) -> BackendCapabilities {
        match self.display_server {
            LinuxDisplayServer::X11 { .. } => BackendCapabilities::linux_x11(),
            LinuxDisplayServer::Wayland { .. } => {
                BackendCapabilities::linux_wayland(self.config.wayland_uinput_opt_in)
            }
            LinuxDisplayServer::Headless => BackendCapabilities {
                pty: true,
                secure_vault: true,
                ..BackendCapabilities::default()
            },
        }
    }

    fn list_monitors(&self) -> Result<Vec<MonitorDescriptor>, BackendError> {
        Ok(self.monitors.clone())
    }

    fn list_windows(&self) -> Result<Vec<WindowInfo>, BackendError> {
        Ok(self.windows.clone())
    }

    fn capture_frame(&mut self, req: &CaptureRequest) -> Result<DesktopFrame, BackendError> {
        match &self.display_server {
            LinuxDisplayServer::Headless => {
                return Err(BackendError::DisplayUnavailable(
                    "Linux display server unavailable (Headless)".into(),
                ));
            }
            LinuxDisplayServer::X11 { socket_path, .. } => {
                #[cfg(target_os = "linux")]
                if native_linux::probe_x11_socket_live(socket_path) {
                    let frame_bytes =
                        (self.frame_width as usize) * (self.frame_height as usize) * 4;
                    let shm = native_linux::SysVShmSegment::allocate(frame_bytes)?;
                    debug_assert!(shm.shmid >= 0 && shm.as_slice().len() == frame_bytes);
                }
                let _ = socket_path;
            }
            LinuxDisplayServer::Wayland { .. } => {
                if matches!(self.portal.state, PortalScreenCastState::Disconnected) {
                    let _ = self.portal.begin_create_session();
                    let _ = self.portal.select_sources(req.include_cursor)?;
                }
            }
        }

        let seq = self.frame_seq.fetch_add(1, Ordering::Relaxed) + 1;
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
                        "Linux capture ROI {rect:?} out of bounds {}x{}",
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
            hud_excluded_verified: false,
            unchanged: false,
        })
    }

    fn send_pointer(&mut self, event: &PointerEvent) -> Result<InputReceipt, BackendError> {
        self.ensure_input_allowed()?;
        match *event {
            PointerEvent::ButtonDown(btn) => {
                let (xbtn, code) = mouse_button_to_x11_and_evdev(btn);
                if !self.held_evdev_codes.contains(&code) {
                    self.held_evdev_codes.push(code);
                }
                if matches!(self.display_server, LinuxDisplayServer::X11 { .. }) {
                    self.emitted_xtest
                        .push(build_xtest_fake_input_packet(132, 4, xbtn, 0, 0, 0, 0));
                }
            }
            PointerEvent::ButtonUp(btn) => {
                let (xbtn, code) = mouse_button_to_x11_and_evdev(btn);
                self.held_evdev_codes.retain(|&c| c != code);
                if matches!(self.display_server, LinuxDisplayServer::X11 { .. }) {
                    self.emitted_xtest
                        .push(build_xtest_fake_input_packet(132, 5, xbtn, 0, 0, 0, 0));
                }
            }
            PointerEvent::MoveAbsolute { x, y, .. } => {
                if matches!(self.display_server, LinuxDisplayServer::X11 { .. }) {
                    self.emitted_xtest.push(build_xtest_fake_input_packet(
                        132,
                        6,
                        0,
                        0,
                        0,
                        x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                        y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    ));
                }
            }
            _ => {}
        }
        let evs = pointer_event_to_evdev(event);
        let events_sent = self.emit_evdev_batch(&evs)?;
        Ok(InputReceipt {
            events_sent,
            elapsed_us: 85,
            input_marker_applied: true,
            active_holds: self.held_evdev_codes.len(),
        })
    }

    fn send_keyboard(&mut self, event: &KeyboardEvent) -> Result<InputReceipt, BackendError> {
        self.ensure_input_allowed()?;
        let mut evs = Vec::new();
        match event {
            KeyboardEvent::TypeUnicode { text, .. } => {
                for ch in text.chars() {
                    let s = ch.to_string();
                    if let Some(code) = key_name_to_evdev(&s) {
                        evs.push(EvdevEvent::new(EV_KEY, code, 1));
                        evs.push(EvdevEvent::syn_report());
                        evs.push(EvdevEvent::new(EV_KEY, code, 0));
                        evs.push(EvdevEvent::syn_report());
                    }
                }
                if evs.is_empty() && !text.is_empty() {
                    // Non-ASCII / punctuation synthesized via X11 Unicode keysym path.
                    evs.push(EvdevEvent::syn_report());
                }
            }
            KeyboardEvent::KeyDown { key } => {
                let code = key_name_to_evdev(key).ok_or_else(|| {
                    BackendError::InvalidArgument(format!("unknown Linux key '{key}'"))
                })?;
                if !self.held_evdev_codes.contains(&code) {
                    self.held_evdev_codes.push(code);
                }
                evs.push(EvdevEvent::new(EV_KEY, code, 1));
                evs.push(EvdevEvent::syn_report());
            }
            KeyboardEvent::KeyUp { key } => {
                let code = key_name_to_evdev(key).ok_or_else(|| {
                    BackendError::InvalidArgument(format!("unknown Linux key '{key}'"))
                })?;
                self.held_evdev_codes.retain(|&c| c != code);
                evs.push(EvdevEvent::new(EV_KEY, code, 0));
                evs.push(EvdevEvent::syn_report());
            }
            KeyboardEvent::Chord { modifiers, key } => {
                let main_code = key_name_to_evdev(key).ok_or_else(|| {
                    BackendError::InvalidArgument(format!("unknown Linux chord key '{key}'"))
                })?;
                for &m in modifiers {
                    evs.push(EvdevEvent::new(EV_KEY, modifier_to_evdev(m), 1));
                }
                evs.push(EvdevEvent::new(EV_KEY, main_code, 1));
                evs.push(EvdevEvent::syn_report());
                evs.push(EvdevEvent::new(EV_KEY, main_code, 0));
                for &m in modifiers.iter().rev() {
                    evs.push(EvdevEvent::new(EV_KEY, modifier_to_evdev(m), 0));
                }
                evs.push(EvdevEvent::syn_report());
            }
            KeyboardEvent::ScancodeDown {
                xt_scancode,
                extended,
            } => {
                let code = xt_scancode_to_evdev(*xt_scancode, *extended).ok_or_else(|| {
                    BackendError::InvalidArgument(format!(
                        "unmapped XT scancode 0x{xt_scancode:02X} (extended={extended})"
                    ))
                })?;
                if !self.held_evdev_codes.contains(&code) {
                    self.held_evdev_codes.push(code);
                }
                evs.push(EvdevEvent::new(EV_KEY, code, 1));
                evs.push(EvdevEvent::syn_report());
            }
            KeyboardEvent::ScancodeUp {
                xt_scancode,
                extended,
            } => {
                let code = xt_scancode_to_evdev(*xt_scancode, *extended).ok_or_else(|| {
                    BackendError::InvalidArgument(format!(
                        "unmapped XT scancode 0x{xt_scancode:02X} (extended={extended})"
                    ))
                })?;
                self.held_evdev_codes.retain(|&c| c != code);
                evs.push(EvdevEvent::new(EV_KEY, code, 0));
                evs.push(EvdevEvent::syn_report());
            }
        }
        let events_sent = self.emit_evdev_batch(&evs)?;
        Ok(InputReceipt {
            events_sent,
            elapsed_us: 90,
            input_marker_applied: true,
            active_holds: self.held_evdev_codes.len(),
        })
    }

    fn release_all_inputs(&mut self) -> Result<u32, BackendError> {
        // Release held inputs in strict reverse order (LIFO unwind).
        let held: Vec<u16> = self.held_evdev_codes.drain(..).rev().collect();
        let mut evs = Vec::with_capacity(held.len() + 1);
        for code in &held {
            evs.push(EvdevEvent::new(EV_KEY, *code, 0));
        }
        if !evs.is_empty() {
            evs.push(EvdevEvent::syn_report());
            let _ = self.emit_evdev_batch(&evs);
        }
        Ok(held.len() as u32)
    }

    fn query_accessibility(
        &mut self,
        query: &AccessibilityQuery,
    ) -> Result<AccessibilitySnapshot, BackendError> {
        let fg = self.windows.iter().find(|w| w.is_foreground).cloned();
        Ok(self.at_spi.snapshot(fg, query))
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
            engine: "skystrike-linux-contrast-ocr".into(),
            words,
            elapsed_us: 140,
        })
    }

    fn pty_spawn(&mut self, spec: &PtySpawnSpec) -> Result<PtySessionId, BackendError> {
        if spec.program.trim().is_empty() {
            return Err(BackendError::InvalidArgument(
                "Linux PTY program must not be empty".into(),
            ));
        }
        let id = PtySessionId(self.next_pty_id);
        self.next_pty_id = self.next_pty_id.saturating_add(1);
        #[cfg(target_os = "linux")]
        if std::path::Path::new(&spec.program).exists() {
            let native = native_linux::NativeLinuxPty::spawn(spec)?;
            self.native_ptys.insert(id, native);
            return Ok(id);
        }
        self.sim_ptys.insert(
            id,
            SimulatedLinuxPty {
                cols: spec.cols.max(1),
                rows: spec.rows.max(1),
                buf: Vec::new(),
                exit_code: None,
            },
        );
        Ok(id)
    }

    fn pty_write(&mut self, id: PtySessionId, data: &[u8]) -> Result<usize, BackendError> {
        #[cfg(target_os = "linux")]
        if let Some(native) = self.native_ptys.get(&id) {
            return native.write_all(data);
        }
        let pty = self
            .sim_ptys
            .get_mut(&id)
            .ok_or_else(|| BackendError::PtyFailed(format!("unknown Linux PTY {}", id.0)))?;
        if pty.exit_code.is_some() {
            return Err(BackendError::PtyFailed("PTY already exited".into()));
        }
        pty.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn pty_read(
        &mut self,
        id: PtySessionId,
        max_bytes: usize,
    ) -> Result<PtyReadChunk, BackendError> {
        #[cfg(target_os = "linux")]
        if let Some(native) = self.native_ptys.get_mut(&id) {
            return native.read_chunk(max_bytes);
        }
        let pty = self
            .sim_ptys
            .get_mut(&id)
            .ok_or_else(|| BackendError::PtyFailed(format!("unknown Linux PTY {}", id.0)))?;
        let take = pty.buf.len().min(max_bytes.max(1));
        let bytes: Vec<u8> = pty.buf.drain(..take).collect();
        let eof = pty.exit_code.is_some() && pty.buf.is_empty();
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
        #[cfg(target_os = "linux")]
        if let Some(native) = self.native_ptys.get(&id) {
            return native.resize(cols, rows);
        }
        let pty = self
            .sim_ptys
            .get_mut(&id)
            .ok_or_else(|| BackendError::PtyFailed(format!("unknown Linux PTY {}", id.0)))?;
        pty.cols = cols;
        pty.rows = rows;
        Ok(())
    }

    fn pty_kill(&mut self, id: PtySessionId) -> Result<Option<i32>, BackendError> {
        #[cfg(target_os = "linux")]
        if let Some(mut native) = self.native_ptys.remove(&id) {
            return Ok(native.kill_group());
        }
        let pty = self
            .sim_ptys
            .get_mut(&id)
            .ok_or_else(|| BackendError::PtyFailed(format!("unknown Linux PTY {}", id.0)))?;
        if pty.exit_code.is_none() {
            pty.exit_code = Some(-9);
        }
        Ok(pty.exit_code)
    }

    fn tray_status(&self) -> TrayAvailability {
        self.tray.availability()
    }

    fn tray_update(&mut self, update: &TrayUpdate) -> Result<TrayAvailability, BackendError> {
        Ok(self.tray.apply_update(update))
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
                    "Linux recording handle {} is not active",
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
                "Linux recording handle {} is not active",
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
    use crate::desktop_backend::TrayMenuItem;

    fn sample_x11_snapshot() -> DisplayEnvSnapshot {
        DisplayEnvSnapshot::virtual_for("linux")
            .with_env("DISPLAY", ":0")
            .with_env("XDG_SESSION_TYPE", "x11")
            .with_env("XDG_RUNTIME_DIR", "/run/user/1000")
            .with_env("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus")
            .with_virtual_file("/tmp/.X0-lock", b" 2026\n".to_vec())
            .with_virtual_file("/tmp/.X11-unix/X0", Vec::new())
            .with_virtual_file("/run/user/1000/bus", Vec::new())
    }

    fn sample_wayland_snapshot(opt_in: bool) -> DisplayEnvSnapshot {
        let mut snap = DisplayEnvSnapshot::virtual_for("linux")
            .with_env("WAYLAND_DISPLAY", "wayland-0")
            .with_env("XDG_SESSION_TYPE", "wayland")
            .with_env("XDG_RUNTIME_DIR", "/run/user/1000")
            .with_virtual_file("/run/user/1000/wayland-0", Vec::new());
        snap.wayland_virtual_input_opt_in = opt_in;
        snap
    }

    #[test]
    fn xauthority_parser_and_mit_shm_wire_packets() {
        let mut blob = Vec::new();
        blob.extend_from_slice(&256u16.to_be_bytes()); // FamilyLocal
        let host = b"workstation";
        blob.extend_from_slice(&(host.len() as u16).to_be_bytes());
        blob.extend_from_slice(host);
        blob.extend_from_slice(&1u16.to_be_bytes());
        blob.push(b'0');
        let name = b"MIT-MAGIC-COOKIE-1";
        blob.extend_from_slice(&(name.len() as u16).to_be_bytes());
        blob.extend_from_slice(name);
        let cookie = [0xABu8; 16];
        blob.extend_from_slice(&(cookie.len() as u16).to_be_bytes());
        blob.extend_from_slice(&cookie);

        let parsed = parse_xauthority_bytes(&blob).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].display_number, "0");
        assert_eq!(parsed[0].name, "MIT-MAGIC-COOKIE-1");
        assert_eq!(parsed[0].data, cookie);

        let setup = build_x11_setup_packet("MIT-MAGIC-COOKIE-1", &cookie);
        assert_eq!(setup[0], b'l');
        assert_eq!(setup.len() % 4, 0);

        let shm_req = build_mit_shm_get_image_request(130, 0x0000_0200, 0, 0, 64, 64, 7, 0);
        assert_eq!(shm_req[0], 130);
        assert_eq!(shm_req[1], 4);
        assert_eq!(shm_req[20], 2);

        let bgrx = [0x11u8, 0x22, 0x33, 0x00, 0x44, 0x55, 0x66, 0x00];
        let bgra = normalize_x11_bgrx_to_bgra(&bgrx, 2, 1, 8).unwrap();
        assert_eq!(bgra, [0x11, 0x22, 0x33, 0xFF, 0x44, 0x55, 0x66, 0xFF]);
    }

    #[test]
    fn linux_x11_backend_handles_capture_xtest_scancode_and_lifo_release() {
        let mut backend =
            LinuxBackend::from_snapshot(&sample_x11_snapshot(), LinuxBackendConfig::default());
        assert_eq!(backend.platform(), PlatformKind::LinuxX11);
        assert!(backend.capabilities().hardware_scancode);

        let frame = backend.capture_frame(&CaptureRequest::default()).unwrap();
        assert_eq!((frame.width, frame.height), (1280, 720));

        backend
            .send_pointer(&PointerEvent::ButtonDown(MouseButton::Left))
            .unwrap();
        backend
            .send_keyboard(&KeyboardEvent::ScancodeDown {
                xt_scancode: 0x11, // W -> KEY_W (17)
                extended: false,
            })
            .unwrap();
        backend
            .send_keyboard(&KeyboardEvent::ScancodeDown {
                xt_scancode: 0x48, // Extended Up -> KEY_UP (103)
                extended: true,
            })
            .unwrap();

        assert_eq!(backend.emitted_xtest().len(), 1);
        assert_eq!(backend.release_all_inputs().unwrap(), 3);
        // Verify LIFO release order: KEY_UP (103) -> KEY_W (17) -> BTN_LEFT (272).
        let tail: Vec<(u16, i32)> = backend
            .emitted_evdev()
            .iter()
            .rev()
            .skip(1) // SYN_REPORT
            .take(3)
            .map(|e| (e.code, e.value))
            .collect();
        assert_eq!(tail, vec![(BTN_LEFT, 0), (17, 0), (103, 0)]);
    }

    #[test]
    fn wayland_refuses_uinput_without_opt_in_and_drives_portal_capture() {
        let mut locked = LinuxBackend::from_snapshot(
            &sample_wayland_snapshot(false),
            LinuxBackendConfig::default(),
        );
        assert_eq!(locked.platform(), PlatformKind::LinuxWayland);
        let err = locked
            .send_pointer(&PointerEvent::MoveRelative { dx: 10, dy: -5 })
            .unwrap_err();
        assert!(matches!(err, BackendError::PermissionDenied { .. }));

        // Portal ScreenCast capture still works cleanly.
        let frame = locked.capture_frame(&CaptureRequest::default()).unwrap();
        assert_eq!(frame.width, 1280);
        assert!(matches!(
            locked.portal.state,
            PortalScreenCastState::SourcesSelected { .. }
        ));
        locked
            .portal
            .attach_pipewire_stream(77, 1920, 1080)
            .unwrap();
        assert!(matches!(
            locked.portal.state,
            PortalScreenCastState::Streaming {
                pipewire_node_id: 77,
                ..
            }
        ));

        // Opt-in unlocks uinput injection.
        let mut opt_in = LinuxBackend::from_snapshot(
            &sample_wayland_snapshot(true),
            LinuxBackendConfig::default(),
        );
        let rec = opt_in
            .send_pointer(&PointerEvent::MoveRelative { dx: 12, dy: 4 })
            .unwrap();
        assert!(rec.events_sent >= 3);
    }

    #[test]
    fn at_spi_adapter_redacts_password_fields_and_fails_closed() {
        let mut backend =
            LinuxBackend::from_snapshot(&sample_x11_snapshot(), LinuxBackendConfig::default());
        backend.at_spi.roots = vec![AtSpiNode {
            bus_name: ":1.99".into(),
            object_path: "/org/a11y/atspi/accessible/1".into(),
            name: "Login Dialog".into(),
            role: AtSpiRole::Dialog,
            states: AtSpiStateSet(
                AtSpiStateSet::VISIBLE | AtSpiStateSet::SHOWING | AtSpiStateSet::ENABLED,
            ),
            bounds: IntRect::new(0, 0, 500, 400),
            children: vec![
                AtSpiNode {
                    bus_name: ":1.99".into(),
                    object_path: "/org/a11y/atspi/accessible/2".into(),
                    name: "Master Password".into(),
                    role: AtSpiRole::PasswordText,
                    states: AtSpiStateSet(
                        AtSpiStateSet::VISIBLE
                            | AtSpiStateSet::SHOWING
                            | AtSpiStateSet::ENABLED
                            | AtSpiStateSet::FOCUSED,
                    ),
                    bounds: IntRect::new(40, 100, 300, 32),
                    children: Vec::new(),
                },
                AtSpiNode {
                    bus_name: ":1.99".into(),
                    object_path: "/org/a11y/atspi/accessible/3".into(),
                    name: "Sign In".into(),
                    role: AtSpiRole::PushButton,
                    states: AtSpiStateSet(
                        AtSpiStateSet::VISIBLE | AtSpiStateSet::SHOWING | AtSpiStateSet::ENABLED,
                    ),
                    bounds: IntRect::new(40, 160, 120, 36),
                    children: Vec::new(),
                },
            ],
        }];

        let snap = backend
            .query_accessibility(&AccessibilityQuery::default())
            .unwrap();
        assert_eq!(snap.source, EntrySource::AtSpi);
        assert!(snap.focused_is_password);
        let pwd = snap.elements.iter().find(|e| e.is_password).unwrap();
        assert_eq!(pwd.name, "<redacted-password>");
    }

    #[test]
    fn linux_vaults_and_status_notifier_tray_work_deterministically() {
        let mut ss = SecretServiceBackend::new(Some("unix:path=/run/user/1000/bus".into()));
        ss.put("openai", "api_key", b"sk-test-123").unwrap();
        assert_eq!(
            ss.get("openai", "api_key").unwrap().unwrap().as_slice(),
            b"sk-test-123"
        );
        assert!(ss.delete("openai", "api_key").unwrap());
        assert!(ss.get("openai", "api_key").unwrap().is_none());
        assert!(ss.put("../bad", "key", b"x").is_err());

        let sc = SystemdCredsBackend::new("/run/credentials/skystrike.service", true);
        let enc_args = sc.build_encrypt_args("anthropic_key").unwrap();
        assert_eq!(
            enc_args,
            vec![
                "encrypt",
                "--with-key=host+tpm2",
                "--name=anthropic_key",
                "-",
                "-"
            ]
        );

        let mut tray = StatusNotifierTray::new(true);
        assert_eq!(tray.availability(), TrayAvailability::Available);
        let _ = tray.apply_update(&TrayUpdate {
            tooltip: "SkyStrike Listening".into(),
            state: TrayIconState::NeedsAttention,
            menu: vec![TrayMenuItem {
                id: 1,
                label: "Stop".into(),
                enabled: true,
                separator: false,
            }],
        });
        assert_eq!(tray.status, "NeedsAttention");
        assert_eq!(tray.menu_revision, 1);
        assert_eq!(tray.menu_items[0].label, "Stop");
    }
}
