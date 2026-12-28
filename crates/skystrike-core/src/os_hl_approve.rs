//! Headless terminal approval and cross-platform screen capture
//! (clean-room Rust 2024 port of `opensky/app/headless/approve.js` and
//! `opensky/app/headless/capture.js`).
//!
//! Covers:
//! - Controlling-terminal approval flow (`TerminalApprover`, `open_terminal`,
//!   `describe_step`, `printable`, `quote`, `format_approval_prompt`) with
//!   fresh per-prompt verification codes, 24-second timeout, sleep-safe elapsed
//!   checking, and control/format character escaping.
//! - Cross-platform headless screen capture (`X11Screen`, `HyprlandScreen`,
//!   `MacScreen`, `WindowsScreen`, `create_screen`), 0–1000 grid region mapping
//!   (`region`), 1440 px longest-side scaling (`fit`), PNG header parsing
//!   (`png_size`), PowerShell AMSI error detection, and data-URL encoding.

use std::collections::hash_map::RandomState;
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::{self, BufRead, BufReader, ErrorKind, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

// ---------------------------------------------------------------------------
// Shared Cancellation Primitive
// ---------------------------------------------------------------------------

/// Cooperative cancellation signal shared across headless approval and capture.
#[derive(Debug, Clone, Default)]
pub struct CancelSignal {
    aborted: Arc<AtomicBool>,
}

impl CancelSignal {
    /// Creates an active (non-cancelled) signal.
    #[must_use]
    pub fn new() -> Self {
        Self {
            aborted: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Marks the signal as cancelled.
    pub fn cancel(&self) {
        self.aborted.store(true, Ordering::SeqCst);
    }

    /// Returns `true` if cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.aborted.load(Ordering::SeqCst)
    }

    fn check_approve(&self) -> Result<(), ApproveError> {
        if self.is_cancelled() {
            Err(ApproveError::Cancelled)
        } else {
            Ok(())
        }
    }

    fn check_capture(&self) -> Result<(), CaptureError> {
        if self.is_cancelled() {
            Err(CaptureError::Cancelled)
        } else {
            Ok(())
        }
    }
}

// ===========================================================================
// PART 1: Headless Terminal Approval (opensky/app/headless/approve.js)
// ===========================================================================

/// Default controlling terminal device path on Unix systems.
pub const DEFAULT_TTY_PATH: &str = "/dev/tty";

/// Maximum duration to wait for an approval response before cancelling.
pub const APPROVAL_WAIT: Duration = Duration::from_millis(24_000);

/// Errors returned by the headless terminal approval workflow.
#[derive(Debug, Error)]
pub enum ApproveError {
    #[error("Cancelled")]
    Cancelled,
    #[error("Paused · Clicks and typing need approval in a terminal. Nothing was sent.")]
    NoTerminal,
    #[error("Action cancelled. Nobody answered within 24 seconds.")]
    TimedOut,
    #[error("Action cancelled")]
    Refused,
    #[error("Terminal I/O error: {0}")]
    Io(#[from] io::Error),
}

/// Validated action step displayed to the user for terminal approval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApprovalStep {
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dy: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

/// Formats a UTF-16 code unit as `\uXXXX` (lowercase hex).
#[must_use]
pub fn escape_code_unit(unit: u16) -> String {
    format!("\\u{unit:04x}")
}

/// Returns `true` if `ch` belongs to Unicode General Category `C` (Other:
/// control `Cc`, format `Cf`, private use `Co`, and noncharacters/unassigned
/// ranges commonly emitted in adversarial text).
#[must_use]
fn is_unicode_other(ch: char) -> bool {
    if ch.is_control() {
        return true;
    }
    let cp = ch as u32;
    matches!(
        cp,
        // Cf (Format)
        0x00AD
            | 0x0600..=0x0605
            | 0x061C
            | 0x06DD
            | 0x070F
            | 0x0890..=0x0891
            | 0x08E2
            | 0x180E
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x2064
            | 0x2066..=0x206F
            | 0xFEFF
            | 0xFFF9..=0xFFFB
            | 0x110BD
            | 0x110CD
            | 0x13430..=0x1343F
            | 0x1BCA0..=0x1BCA3
            | 0x1D173..=0x1D17A
            | 0xE0001
            | 0xE0020..=0xE007F
            // Co (Private Use)
            | 0xE000..=0xF8FF
            | 0xF0000..=0xFFFFD
            | 0x100000..=0x10FFFD
            // Noncharacters (Cn)
            | 0xFDD0..=0xFDEF
            | 0xFFFE..=0xFFFF
            | 0x1FFFE..=0x1FFFF
            | 0x2FFFE..=0x2FFFF
            | 0x3FFFE..=0x3FFFF
            | 0x4FFFE..=0x4FFFF
            | 0x5FFFE..=0x5FFFF
            | 0x6FFFE..=0x6FFFF
            | 0x7FFFE..=0x7FFFF
            | 0x8FFFE..=0x8FFFF
            | 0x9FFFE..=0x9FFFF
            | 0xAFFFE..=0xAFFFF
            | 0xBFFFE..=0xBFFFF
            | 0xCFFFE..=0xCFFFF
            | 0xDFFFE..=0xDFFFF
            | 0xEFFFE..=0xEFFFF
            | 0xFFFFE..=0xFFFFF
            | 0x10FFFE..=0x10FFFF
    )
}

fn push_escaped_unit(out: &mut String, unit: u16) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push('\\');
    out.push('u');
    out.push(HEX[((unit >> 12) & 0xF) as usize] as char);
    out.push(HEX[((unit >> 8) & 0xF) as usize] as char);
    out.push(HEX[((unit >> 4) & 0xF) as usize] as char);
    out.push(HEX[(unit & 0xF) as usize] as char);
}

fn push_escaped_char(out: &mut String, ch: char) {
    let mut buf = [0u16; 2];
    for &mut unit in ch.encode_utf16(&mut buf) {
        push_escaped_unit(out, unit);
    }
}

/// Escapes Unicode control and format characters so untrusted model text
/// cannot move the cursor, clear lines, or reorder terminal output.
/// Newlines (`\n`) and tabs (`\t`) are preserved.
#[must_use]
pub fn printable(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch != '\n' && ch != '\t' && is_unicode_other(ch) {
            push_escaped_char(&mut out, ch);
        } else {
            out.push(ch);
        }
    }
    out
}

fn push_quoted(out: &mut String, text: &str) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => push_escaped_unit(out, c as u16),
            c if is_unicode_other(c)
                || matches!(
                    c,
                    // \p{Zl} (U+2028), \p{Zp} (U+2029), Hangul fillers
                    '\u{2028}' | '\u{2029}' | '\u{115F}' | '\u{1160}' | '\u{3164}' | '\u{FFA0}'
                ) =>
            {
                push_escaped_char(out, c);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// JSON-quotes `text` and escapes control, format, line/paragraph separators,
/// and Hangul filler characters so the rendered value is reversible and safe.
#[must_use]
pub fn quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    push_quoted(&mut out, text);
    out
}

/// Returns `true` if `action` targets pointer coordinates.
#[must_use]
pub fn is_pointer_action(action: &str) -> bool {
    action == "move" || action.contains("click") || action == "scroll"
}

fn normalize_js_number(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}

fn format_js_number(value: f64) -> String {
    format!("{}", normalize_js_number(value))
}

fn write_step_description(out: &mut String, step: &ApprovalStep) {
    let start_len = out.len();
    if !step.action.is_empty() {
        if step.action.contains('_') {
            for ch in step.action.chars() {
                out.push(if ch == '_' { ' ' } else { ch });
            }
        } else {
            out.push_str(&step.action);
        }
    }

    if is_pointer_action(&step.action)
        && let Some(x) = step.x
    {
        if out.len() > start_len {
            out.push(' ');
        }
        let _ = write!(out, "at {}% across, ", normalize_js_number(x / 10.0));
        match step.y {
            Some(y) => {
                let _ = write!(out, "{}% down", normalize_js_number(y / 10.0));
            }
            None => out.push_str("NaN% down"),
        }
    }

    if step.action == "scroll"
        && let Some(dy) = step.dy
    {
        if out.len() > start_len {
            out.push(' ');
        }
        let _ = write!(out, "by {}", normalize_js_number(dy));
    }

    if matches!(step.action.as_str(), "type" | "press" | "open" | "label") {
        if out.len() > start_len {
            out.push(' ');
        }
        push_quoted(out, step.text.as_deref().unwrap_or(""));
    }
}

/// Formats a single validated [`ApprovalStep`] for terminal display.
#[must_use]
pub fn describe_step(step: &ApprovalStep) -> String {
    let mut out = String::with_capacity(step.action.len() + 32);
    write_step_description(&mut out, step);
    out
}

/// Renders the full terminal prompt presented for a batch of steps.
#[must_use]
pub fn format_approval_prompt(steps: &[ApprovalStep], expected_code: &str) -> String {
    let mut out = String::with_capacity(96 + steps.len() * 48);
    out.push_str("\nOpensky wants to:\n");
    for step in steps {
        out.push_str("  ");
        write_step_description(&mut out, step);
        out.push('\n');
    }
    out.push_str("Type ");
    out.push_str(expected_code);
    out.push_str(" and press Enter to allow, anything else to refuse: ");
    out
}

/// Generates a 4-digit decimal approval code in `1000..=9999`.
#[must_use]
pub fn generate_approval_code() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut hasher = RandomState::new().build_hasher();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    hasher.write_u64(nanos);
    hasher.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    let n = 1000 + (hasher.finish() % 9000);
    format!("{n}")
}

/// Terminal I/O abstraction used by [`TerminalApprover`].
pub trait ApprovalTerminal {
    /// Writes prompt text directly to the controlling terminal.
    fn write_prompt(&mut self, text: &str) -> io::Result<()>;

    /// Reads one line from the terminal within `timeout`, honoring `signal`.
    ///
    /// Returns:
    /// - `Ok(Some(line))` when a line is read before `timeout` (or `Ok(Some(""))` on EOF).
    /// - `Ok(None)` when the wait expires without an answer.
    /// - `Err(ApproveError::Cancelled)` if `signal` is cancelled.
    fn read_line_with_timeout(
        &mut self,
        timeout: Duration,
        signal: Option<&CancelSignal>,
    ) -> Result<Option<String>, ApproveError>;
}

/// Real controlling-terminal handle backed by an open TTY file (e.g. `/dev/tty`).
#[derive(Debug)]
pub struct TtyTerminal {
    file: File,
}

/// Opens the controlling terminal (`path`, defaulting to `/dev/tty`) for read/write
/// and verifies that it is a real TTY. Returns `None` if unavailable.
#[must_use]
pub fn open_terminal(path: Option<&Path>) -> Option<TtyTerminal> {
    let target = path.unwrap_or_else(|| Path::new(DEFAULT_TTY_PATH));
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(target)
        .ok()?;
    if !file.is_terminal() {
        return None;
    }
    Some(TtyTerminal { file })
}

impl ApprovalTerminal for TtyTerminal {
    fn write_prompt(&mut self, text: &str) -> io::Result<()> {
        self.file.write_all(text.as_bytes())?;
        self.file.flush()
    }

    fn read_line_with_timeout(
        &mut self,
        timeout: Duration,
        signal: Option<&CancelSignal>,
    ) -> Result<Option<String>, ApproveError> {
        if let Some(sig) = signal {
            sig.check_approve()?;
        }
        let reader_file = self.file.try_clone()?;
        let (tx, rx) = std::sync::mpsc::channel::<io::Result<Option<String>>>();
        thread::spawn(move || {
            let mut reader = BufReader::new(reader_file);
            let mut line = String::new();
            let result = match reader.read_line(&mut line) {
                Ok(0) => Ok(Some(String::new())),
                Ok(_) => Ok(Some(line)),
                Err(err) => Err(err),
            };
            let _ = tx.send(result);
        });

        let asked = Instant::now();
        let poll_slice = Duration::from_millis(25);
        loop {
            if let Some(sig) = signal {
                sig.check_approve()?;
            }
            let elapsed = asked.elapsed();
            if elapsed >= timeout {
                return Ok(None);
            }
            let wait_for = (timeout - elapsed).min(poll_slice);
            match rx.recv_timeout(wait_for) {
                Ok(Ok(Some(line))) => {
                    // After the computer slept, an answer can arrive before a timer fires.
                    if asked.elapsed() < timeout {
                        return Ok(Some(line));
                    }
                    return Ok(None);
                }
                Ok(Ok(None)) => return Ok(None),
                Ok(Err(err)) => return Err(ApproveError::Io(err)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return Ok(Some(String::new()));
                }
            }
        }
    }
}

/// Headless terminal approver requiring a fresh per-prompt confirmation code.
pub struct TerminalApprover<O, C> {
    open: O,
    code: C,
    wait: Duration,
}

impl TerminalApprover<fn() -> Option<TtyTerminal>, fn() -> String> {
    /// Creates an approver backed by `/dev/tty` and random 4-digit codes.
    #[must_use]
    pub fn new_default() -> Self {
        fn open_default() -> Option<TtyTerminal> {
            open_terminal(None)
        }
        Self {
            open: open_default,
            code: generate_approval_code,
            wait: APPROVAL_WAIT,
        }
    }
}

impl<O, C> TerminalApprover<O, C> {
    /// Creates an approver with custom terminal opener and code generator.
    #[must_use]
    pub fn with_custom(open: O, code: C) -> Self {
        Self {
            open,
            code,
            wait: APPROVAL_WAIT,
        }
    }

    /// Overrides the maximum wait duration (defaults to [`APPROVAL_WAIT`]).
    #[must_use]
    pub const fn with_wait(mut self, wait: Duration) -> Self {
        self.wait = wait;
        self
    }

    /// Prompts the controlling terminal to approve `steps`.
    pub fn approve<T: ApprovalTerminal>(
        &self,
        steps: &[ApprovalStep],
        signal: Option<&CancelSignal>,
    ) -> Result<(), ApproveError>
    where
        O: Fn() -> Option<T>,
        C: Fn() -> String,
    {
        // A cancelled batch must not show its prompt over the next request's.
        if let Some(sig) = signal {
            sig.check_approve()?;
        }
        let mut terminal = (self.open)().ok_or(ApproveError::NoTerminal)?;
        let expected = (self.code)();
        let prompt = format_approval_prompt(steps, &expected);
        terminal.write_prompt(&prompt)?;
        let reply = terminal.read_line_with_timeout(self.wait, signal)?;
        let Some(reply) = reply else {
            return Err(ApproveError::TimedOut);
        };
        if reply.trim() != expected {
            return Err(ApproveError::Refused);
        }
        Ok(())
    }
}

// ===========================================================================
// PART 2: Headless Screen Capture (opensky/app/headless/capture.js)
// ===========================================================================

/// Maximum longest-side pixel dimension for full-frame captures.
pub const MAX_LONG_SIDE: u32 = 1440;

/// Default timeout for external capture helper processes (15 seconds).
pub const CAPTURE_TIMEOUT: Duration = Duration::from_secs(15);

/// Maximum stdout buffer size accepted from capture helper processes (64 MiB).
pub const CAPTURE_MAX_BUFFER: usize = 64 * 1024 * 1024;

/// Errors returned by headless screen capture helpers and backends.
#[derive(Debug, Error)]
pub enum CaptureError {
    #[error("Cancelled")]
    Cancelled,
    #[error("Install {tool} to use screen capture.")]
    MissingTool { tool: String },
    #[error("Windows security software blocked screen capture.")]
    WindowsSecurityBlocked,
    #[error("{tool} failed. Check your desktop session and permissions.")]
    CommandFailed { tool: String },
    #[error("Screen capture requires Hyprland or an X11 session.")]
    UnsupportedWaylandSession,
    #[error("No X11 display. Set DISPLAY to capture.")]
    MissingX11Display,
    #[error("Cannot read the X11 screen.")]
    X11ScreenReadFailed,
    #[error("Cannot read the X11 pointer.")]
    X11PointerReadFailed,
    #[error("Cannot read the Wayland session.")]
    WaylandSessionReadFailed,
    #[error("Hyprland control currently requires a single active output.")]
    HyprlandSingleOutputRequired,
    #[error("Cannot read the Hyprland pointer.")]
    HyprlandPointerReadFailed,
    #[error("Cannot read the pointer.")]
    PointerReadFailed,
    #[error("Windows could not read the pointer.")]
    WindowsPointerReadFailed,
    #[error("No screen image from PowerShell.")]
    InvalidPowerShellImage,
    #[error("Invalid crop region.")]
    InvalidCropRegion,
    #[error("Invalid PNG header.")]
    InvalidPngHeader,
    #[error("Screen capture is not supported on {platform}.")]
    UnsupportedPlatform { platform: String },
    #[error("Screen capture I/O error: {0}")]
    Io(String),
}

/// Target platform identifier matching Node.js `process.platform`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapturePlatform {
    Darwin,
    Win32,
    Linux,
    Other(String),
}

impl CapturePlatform {
    /// Returns the compile-time host platform.
    #[must_use]
    pub fn current() -> Self {
        if cfg!(target_os = "macos") {
            Self::Darwin
        } else if cfg!(target_os = "windows") {
            Self::Win32
        } else if cfg!(target_os = "linux") {
            Self::Linux
        } else {
            Self::Other(std::env::consts::OS.to_string())
        }
    }

    /// Parses a Node.js `process.platform` string.
    #[must_use]
    pub fn from_node_platform(platform: &str) -> Self {
        match platform {
            "darwin" => Self::Darwin,
            "win32" => Self::Win32,
            "linux" => Self::Linux,
            other => Self::Other(other.to_string()),
        }
    }
}

/// Environment snapshot controlling Linux backend selection (`x11` vs `hyprland`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureEnv {
    pub display: Option<String>,
    pub wayland_display: Option<String>,
    pub hyprland_instance_signature: Option<String>,
}

impl CaptureEnv {
    /// Reads display/session variables from the current process environment.
    #[must_use]
    pub fn from_process() -> Self {
        Self {
            display: non_empty_env("DISPLAY"),
            wayland_display: non_empty_env("WAYLAND_DISPLAY"),
            hyprland_instance_signature: non_empty_env("HYPRLAND_INSTANCE_SIGNATURE"),
        }
    }
}

fn non_empty_env(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.is_empty())
}

/// Pixel dimensions of an image or display.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScreenSize {
    pub width: u32,
    pub height: u32,
}

/// 2D point in display coordinate space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScreenPoint {
    pub x: i32,
    pub y: i32,
}

/// Display bounds in platform logical/physical coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScreenBounds {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Normalized 0–1000 grid rectangle used for crop requests.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GridRegion {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl GridRegion {
    /// Returns `true` when all four fields are finite numbers.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.w.is_finite() && self.h.is_finite()
    }
}

/// Clamped pixel rectangle inside a display area.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PixelRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Logical monitor description parsed from `hyprctl -j monitors`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HyprlandMonitor {
    pub name: String,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Scales `(width, height)` so the longest side is at most [`MAX_LONG_SIDE`] (1440 px).
#[must_use]
pub fn fit(width: u32, height: u32) -> ScreenSize {
    let longest = width.max(height);
    if longest == 0 {
        return ScreenSize {
            width: 1,
            height: 1,
        };
    }
    let scale = (f64::from(MAX_LONG_SIDE) / f64::from(longest)).min(1.0);
    ScreenSize {
        width: ((f64::from(width) * scale).round().max(1.0)) as u32,
        height: ((f64::from(height) * scale).round().max(1.0)) as u32,
    }
}

/// Maps a 0–1000 grid rectangle onto a `width × height` pixel area, clamped inside it.
#[must_use]
pub fn region(grid: GridRegion, width: u32, height: u32) -> PixelRect {
    let max_x = f64::from(width.saturating_sub(1));
    let max_y = f64::from(height.saturating_sub(1));
    let left = ((f64::from(width) * grid.x) / 1000.0)
        .floor()
        .clamp(0.0, max_x) as u32;
    let top = ((f64::from(height) * grid.y) / 1000.0)
        .floor()
        .clamp(0.0, max_y) as u32;
    let rem_w = f64::from(width.saturating_sub(left));
    let rem_h = f64::from(height.saturating_sub(top));
    let rect_w = ((f64::from(width) * grid.w) / 1000.0)
        .floor()
        .min(rem_w)
        .max(1.0) as u32;
    let rect_h = ((f64::from(height) * grid.h) / 1000.0)
        .floor()
        .min(rem_h)
        .max(1.0) as u32;
    PixelRect {
        x: left,
        y: top,
        width: rect_w,
        height: rect_h,
    }
}

/// Reads pixel `(width, height)` from a PNG IHDR header (bytes 16..24).
pub fn png_size(bytes: &[u8]) -> Result<ScreenSize, CaptureError> {
    if bytes.len() < 24 {
        return Err(CaptureError::InvalidPngHeader);
    }
    let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    Ok(ScreenSize { width, height })
}

/// Validates a backend window ID string (decimal for X11, `0x...` hex for Hyprland),
/// rejecting empty or all-zero IDs.
#[must_use]
pub fn parse_window_id(value: &str, hex: bool) -> Option<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return None;
    }
    if hex {
        let rest = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))?;
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        if rest.bytes().all(|b| b == b'0') {
            return None;
        }
        Some(trimmed.to_string())
    } else {
        if !trimmed.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        if trimmed.bytes().all(|b| b == b'0') {
            return None;
        }
        Some(trimmed.to_string())
    }
}

/// Detects PowerShell's AMSI `ScriptContainedMaliciousContent` error ID in stderr
/// without inspecting or leaking script text.
#[must_use]
pub fn is_amsi_blocked_stderr(stderr: &str) -> bool {
    stderr.lines().any(|line| {
        let line = line.strip_suffix('\r').unwrap_or(line);
        let trimmed = line.trim_matches(|c| c == ' ' || c == '\t');
        let Some(rest) = trimmed.strip_prefix('+') else {
            return false;
        };
        let rest = rest.trim_start_matches([' ', '\t']);
        let Some(rest) = rest.strip_prefix("FullyQualifiedErrorId") else {
            return false;
        };
        let rest = rest.trim_start_matches([' ', '\t']);
        let Some(rest) = rest.strip_prefix(':') else {
            return false;
        };
        rest.trim_matches(|c| c == ' ' || c == '\t') == "ScriptContainedMaliciousContent"
    })
}

fn encode_base64_with_prefix(prefix: &str, input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = Vec::with_capacity(prefix.len() + input.len().div_ceil(3) * 4);
    out.extend_from_slice(prefix.as_bytes());
    let (chunks, rem) = input.as_chunks::<3>();
    for &[b0, b1, b2] in chunks {
        let triple = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        out.extend_from_slice(&[
            TABLE[((triple >> 18) & 0x3F) as usize],
            TABLE[((triple >> 12) & 0x3F) as usize],
            TABLE[((triple >> 6) & 0x3F) as usize],
            TABLE[(triple & 0x3F) as usize],
        ]);
    }
    match rem {
        [] => {}
        [b0] => {
            let triple = u32::from(*b0) << 16;
            out.extend_from_slice(&[
                TABLE[((triple >> 18) & 0x3F) as usize],
                TABLE[((triple >> 12) & 0x3F) as usize],
                b'=',
                b'=',
            ]);
        }
        [b0, b1] => {
            let triple = (u32::from(*b0) << 16) | (u32::from(*b1) << 8);
            out.extend_from_slice(&[
                TABLE[((triple >> 18) & 0x3F) as usize],
                TABLE[((triple >> 12) & 0x3F) as usize],
                TABLE[((triple >> 6) & 0x3F) as usize],
                b'=',
            ]);
        }
        _ => unreachable!(),
    }
    String::from_utf8(out).unwrap_or_default()
}

/// Encodes raw bytes as standard RFC 4648 base64.
#[must_use]
pub fn encode_base64(input: &[u8]) -> String {
    encode_base64_with_prefix("", input)
}

/// Validates and decodes strict base64 (`^[A-Za-z0-9+/]+=*$`).
#[must_use]
pub fn decode_base64(input: &str) -> Option<Vec<u8>> {
    const INVALID: u8 = 0xFF;
    const TABLE: [u8; 256] = {
        let mut t = [INVALID; 256];
        let mut i = 0u8;
        while i < 26 {
            t[(b'A' + i) as usize] = i;
            t[(b'a' + i) as usize] = i + 26;
            i += 1;
        }
        let mut d = 0u8;
        while d < 10 {
            t[(b'0' + d) as usize] = d + 52;
            d += 1;
        }
        t[b'+' as usize] = 62;
        t[b'/' as usize] = 63;
        t
    };

    if input.is_empty() {
        return None;
    }
    let bytes = input.as_bytes();
    let pad_start = bytes.iter().position(|&b| b == b'=').unwrap_or(bytes.len());
    if pad_start == 0 {
        return None;
    }
    if !bytes[pad_start..].iter().all(|&b| b == b'=') {
        return None;
    }
    let data = &bytes[..pad_start];
    let mut out = Vec::with_capacity((data.len() * 3) / 4);
    let (chunks, rem) = data.as_chunks::<4>();
    for &[b0, b1, b2, b3] in chunks {
        let v0 = TABLE[b0 as usize];
        let v1 = TABLE[b1 as usize];
        let v2 = TABLE[b2 as usize];
        let v3 = TABLE[b3 as usize];
        if (v0 | v1 | v2 | v3) == INVALID {
            return None;
        }
        out.push((v0 << 2) | (v1 >> 4));
        out.push((v1 << 4) | (v2 >> 2));
        out.push((v2 << 6) | v3);
    }
    match rem {
        [] => {}
        [b0] => {
            if TABLE[*b0 as usize] == INVALID {
                return None;
            }
        }
        [b0, b1] => {
            let v0 = TABLE[*b0 as usize];
            let v1 = TABLE[*b1 as usize];
            if (v0 | v1) == INVALID {
                return None;
            }
            out.push((v0 << 2) | (v1 >> 4));
        }
        [b0, b1, b2] => {
            let v0 = TABLE[*b0 as usize];
            let v1 = TABLE[*b1 as usize];
            let v2 = TABLE[*b2 as usize];
            if (v0 | v1 | v2) == INVALID {
                return None;
            }
            out.push((v0 << 2) | (v1 >> 4));
            out.push((v1 << 4) | (v2 >> 2));
        }
        _ => unreachable!(),
    }
    Some(out)
}

/// Wraps JPEG bytes in a `data:image/jpeg;base64,...` data URL.
#[must_use]
pub fn jpeg_data_url(bytes: &[u8]) -> String {
    encode_base64_with_prefix("data:image/jpeg;base64,", bytes)
}

/// Wraps PNG bytes in a `data:image/png;base64,...` data URL.
#[must_use]
pub fn png_data_url(bytes: &[u8]) -> String {
    encode_base64_with_prefix("data:image/png;base64,", bytes)
}

/// Builds the PowerShell screen-capture script for a full frame (`crop == None`)
/// or a normalized crop region (`crop == Some(r)`). Only finite numbers are
/// ever interpolated into the script, never model text.
pub fn powershell_capture_script(crop: Option<GridRegion>) -> Result<String, CaptureError> {
    const HEAD: &str = "\
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Windows.Forms,System.Drawing
Add-Type -Namespace Sky -Name Dpi -MemberDefinition '[DllImport(\"user32.dll\")] public static extern bool SetProcessDPIAware();'
[void][Sky.Dpi]::SetProcessDPIAware()
$s=[System.Windows.Forms.Screen]::PrimaryScreen.Bounds
$o=New-Object System.IO.MemoryStream
";

    if let Some(r) = crop {
        if !r.is_finite() {
            return Err(CaptureError::InvalidCropRegion);
        }
        let rx = format_js_number(r.x);
        let ry = format_js_number(r.y);
        let rw = format_js_number(r.w);
        let rh = format_js_number(r.h);
        Ok(format!(
            "{HEAD}\
$x=[math]::Min($s.Width-1,[math]::Floor($s.Width*{rx}/1000))
$y=[math]::Min($s.Height-1,[math]::Floor($s.Height*{ry}/1000))
$w=[math]::Max(1,[math]::Min($s.Width-$x,[math]::Floor($s.Width*{rw}/1000)))
$h=[math]::Max(1,[math]::Min($s.Height-$y,[math]::Floor($s.Height*{rh}/1000)))
$b=New-Object System.Drawing.Bitmap($w,$h)
$g=[System.Drawing.Graphics]::FromImage($b)
$g.CopyFromScreen($s.X+$x,$s.Y+$y,0,0,$b.Size)
$b.Save($o,[System.Drawing.Imaging.ImageFormat]::Png)
[Convert]::ToBase64String($o.ToArray())"
        ))
    } else {
        Ok(format!(
            "{HEAD}\
$b=New-Object System.Drawing.Bitmap($s.Width,$s.Height)
$g=[System.Drawing.Graphics]::FromImage($b)
$g.CopyFromScreen($s.X,$s.Y,0,0,$b.Size)
$k=[math]::Min(1,1440/[math]::Max($s.Width,$s.Height))
$w=[math]::Max(1,[math]::Round($s.Width*$k))
$h=[math]::Max(1,[math]::Round($s.Height*$k))
$t=New-Object System.Drawing.Bitmap($w,$h)
$q=[System.Drawing.Graphics]::FromImage($t)
$q.InterpolationMode='HighQualityBilinear'
$q.DrawImage($b,0,0,$w,$h)
$c=[System.Drawing.Imaging.ImageCodecInfo]::GetImageEncoders()|Where-Object{{$_.MimeType -eq 'image/jpeg'}}
$p=New-Object System.Drawing.Imaging.EncoderParameters(1)
$p.Param[0]=New-Object System.Drawing.Imaging.EncoderParameter([System.Drawing.Imaging.Encoder]::Quality,[long]78)
$t.Save($o,$c,$p)
[Convert]::ToBase64String($o.ToArray())"
        ))
    }
}

/// Process runner abstraction for capture helpers (`xdotool`, `ffmpeg`, `hyprctl`,
/// `grim`, `screencapture`, `sips`, `powershell.exe`).
pub trait CommandRunner {
    fn run(
        &self,
        program: &str,
        args: &[String],
        signal: Option<&CancelSignal>,
    ) -> Result<Vec<u8>, CaptureError>;
}

/// Default OS process runner enforcing timeout, cancellation, and buffer caps.
#[derive(Debug, Clone, Copy)]
pub struct SystemCommandRunner {
    pub timeout: Duration,
    pub max_buffer: usize,
}

impl Default for SystemCommandRunner {
    fn default() -> Self {
        Self {
            timeout: CAPTURE_TIMEOUT,
            max_buffer: CAPTURE_MAX_BUFFER,
        }
    }
}

/// Executes an external helper with timeout, cancellation, and PowerShell AMSI detection.
pub fn run_capture_command(
    program: &str,
    args: &[String],
    signal: Option<&CancelSignal>,
) -> Result<Vec<u8>, CaptureError> {
    SystemCommandRunner::default().run(program, args, signal)
}

impl CommandRunner for SystemCommandRunner {
    fn run(
        &self,
        program: &str,
        args: &[String],
        signal: Option<&CancelSignal>,
    ) -> Result<Vec<u8>, CaptureError> {
        if let Some(sig) = signal {
            sig.check_capture()?;
        }

        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| {
                if signal.is_some_and(CancelSignal::is_cancelled) {
                    CaptureError::Cancelled
                } else if err.kind() == ErrorKind::NotFound {
                    CaptureError::MissingTool {
                        tool: program.to_string(),
                    }
                } else {
                    CaptureError::CommandFailed {
                        tool: program.to_string(),
                    }
                }
            })?;

        let max_buf = self.max_buffer;
        let stdout_handle = child
            .stdout
            .take()
            .map(|mut pipe| thread::spawn(move || read_capped(&mut pipe, max_buf)));
        let stderr_handle = child
            .stderr
            .take()
            .map(|mut pipe| thread::spawn(move || read_capped(&mut pipe, 1024 * 1024)));

        let started = Instant::now();
        let status = loop {
            if signal.is_some_and(CancelSignal::is_cancelled) {
                let _ = child.kill();
                let _ = child.wait();
                return Err(CaptureError::Cancelled);
            }
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) => {
                    if started.elapsed() >= self.timeout {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err(CaptureError::CommandFailed {
                            tool: program.to_string(),
                        });
                    }
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(CaptureError::CommandFailed {
                        tool: program.to_string(),
                    });
                }
            }
        };

        let stdout = stdout_handle
            .and_then(|h| h.join().ok())
            .transpose()
            .map_err(|_| CaptureError::CommandFailed {
                tool: program.to_string(),
            })?
            .unwrap_or_default();
        let stderr_bytes = stderr_handle
            .and_then(|h| h.join().ok())
            .and_then(Result::ok)
            .unwrap_or_default();

        if status.success() {
            return Ok(stdout);
        }
        if signal.is_some_and(CancelSignal::is_cancelled) {
            return Err(CaptureError::Cancelled);
        }
        if program == "powershell.exe" {
            let stderr_text = String::from_utf8_lossy(&stderr_bytes);
            if is_amsi_blocked_stderr(&stderr_text) {
                return Err(CaptureError::WindowsSecurityBlocked);
            }
        }
        Err(CaptureError::CommandFailed {
            tool: program.to_string(),
        })
    }
}

fn read_capped<R: Read>(reader: &mut R, max_bytes: usize) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let n = reader.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        if out.len() + n > max_bytes {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "capture output exceeded max buffer",
            ));
        }
        out.extend_from_slice(&chunk[..n]);
    }
    Ok(out)
}

fn guarded_run<R: CommandRunner>(
    runner: &R,
    program: &str,
    args: &[String],
    signal: Option<&CancelSignal>,
) -> Result<Vec<u8>, CaptureError> {
    if let Some(sig) = signal {
        sig.check_capture()?;
    }
    runner.run(program, args, signal)
}

/// Platform-native display bounds and cursor provider (injected in place of
/// CoreGraphics / Win32 FFI).
pub trait NativeDisplayProvider {
    fn bounds(&self) -> Result<ScreenBounds, CaptureError>;
    fn cursor(&self) -> Result<ScreenPoint, CaptureError>;
}

/// Unified headless screen capture backend interface.
pub trait ScreenCapture {
    fn bounds(&self) -> Result<ScreenBounds, CaptureError>;
    fn cursor(&self) -> Result<ScreenPoint, CaptureError>;
    fn frame(&self, signal: Option<&CancelSignal>) -> Result<String, CaptureError>;
    fn crop(
        &self,
        region: GridRegion,
        signal: Option<&CancelSignal>,
    ) -> Result<String, CaptureError>;

    /// Focused window ID in backend format, if supported.
    fn focus(&self) -> Result<Option<String>, CaptureError> {
        Ok(None)
    }

    /// Owning PID of `window_id`, if supported.
    fn owner(&self, _window_id: &str) -> Result<Option<u32>, CaptureError> {
        Ok(None)
    }
}

// ---------------------------------------------------------------------------
// X11 Backend
// ---------------------------------------------------------------------------

/// X11 screen capture backend backed by `xdotool` and `ffmpeg` (`x11grab`).
#[derive(Debug, Clone)]
pub struct X11Screen<R> {
    runner: R,
    display: String,
}

impl<R: CommandRunner> X11Screen<R> {
    /// Creates an X11 capture backend after validating the session environment.
    pub fn new(runner: R, env: &CaptureEnv) -> Result<Self, CaptureError> {
        if env
            .wayland_display
            .as_deref()
            .is_some_and(|v| !v.is_empty())
        {
            return Err(CaptureError::UnsupportedWaylandSession);
        }
        let display = env
            .display
            .as_deref()
            .filter(|v| !v.is_empty())
            .ok_or(CaptureError::MissingX11Display)?
            .to_string();
        Ok(Self { runner, display })
    }

    fn grab_args(&self, x: u32, y: u32, width: u32, height: u32) -> Vec<String> {
        vec![
            "-loglevel".to_string(),
            "error".to_string(),
            "-f".to_string(),
            "x11grab".to_string(),
            "-draw_mouse".to_string(),
            "0".to_string(),
            "-video_size".to_string(),
            format!("{width}x{height}"),
            "-i".to_string(),
            format!("{}+{x},{y}", self.display),
            "-frames:v".to_string(),
            "1".to_string(),
        ]
    }
}

impl<R: CommandRunner> ScreenCapture for X11Screen<R> {
    fn bounds(&self) -> Result<ScreenBounds, CaptureError> {
        let out = self
            .runner
            .run("xdotool", &["getdisplaygeometry".to_string()], None)?;
        let text = String::from_utf8_lossy(&out);
        let mut parts = text.split_whitespace();
        let width: u32 = parts
            .next()
            .and_then(|s| s.parse().ok())
            .filter(|&w| w > 0)
            .ok_or(CaptureError::X11ScreenReadFailed)?;
        let height: u32 = parts
            .next()
            .and_then(|s| s.parse().ok())
            .filter(|&h| h > 0)
            .ok_or(CaptureError::X11ScreenReadFailed)?;
        Ok(ScreenBounds {
            x: 0,
            y: 0,
            width,
            height,
        })
    }

    fn focus(&self) -> Result<Option<String>, CaptureError> {
        let out = self
            .runner
            .run("xdotool", &["getactivewindow".to_string()], None)?;
        let text = String::from_utf8_lossy(&out);
        Ok(parse_window_id(&text, false))
    }

    fn owner(&self, window_id: &str) -> Result<Option<u32>, CaptureError> {
        let out = self.runner.run(
            "xdotool",
            &["getwindowpid".to_string(), window_id.to_string()],
            None,
        )?;
        let text = String::from_utf8_lossy(&out);
        Ok(text.trim().parse::<u32>().ok().filter(|&pid| pid > 0))
    }

    fn cursor(&self) -> Result<ScreenPoint, CaptureError> {
        let out = self.runner.run(
            "xdotool",
            &["getmouselocation".to_string(), "--shell".to_string()],
            None,
        )?;
        let text = String::from_utf8_lossy(&out);
        let mut x: Option<i32> = None;
        let mut y: Option<i32> = None;
        for line in text.lines() {
            let line = line.trim_end_matches('\r');
            if let Some(val) = line.strip_prefix("X=") {
                x = val.parse::<i32>().ok();
            } else if let Some(val) = line.strip_prefix("Y=") {
                y = val.parse::<i32>().ok();
            }
        }
        match (x, y) {
            (Some(x), Some(y)) => Ok(ScreenPoint { x, y }),
            _ => Err(CaptureError::X11PointerReadFailed),
        }
    }

    fn frame(&self, signal: Option<&CancelSignal>) -> Result<String, CaptureError> {
        let b = self.bounds()?;
        let size = fit(b.width, b.height);
        let mut args = self.grab_args(0, 0, b.width, b.height);
        args.extend([
            "-vf".to_string(),
            format!("scale={}:{}", size.width, size.height),
            "-q:v".to_string(),
            "5".to_string(),
            "-f".to_string(),
            "mjpeg".to_string(),
            "-".to_string(),
        ]);
        let bytes = guarded_run(&self.runner, "ffmpeg", &args, signal)?;
        Ok(jpeg_data_url(&bytes))
    }

    fn crop(&self, arg: GridRegion, signal: Option<&CancelSignal>) -> Result<String, CaptureError> {
        let b = self.bounds()?;
        let r = region(arg, b.width, b.height);
        let mut args = self.grab_args(r.x, r.y, r.width, r.height);
        args.extend([
            "-c:v".to_string(),
            "png".to_string(),
            "-f".to_string(),
            "image2pipe".to_string(),
            "-".to_string(),
        ]);
        let bytes = guarded_run(&self.runner, "ffmpeg", &args, signal)?;
        Ok(png_data_url(&bytes))
    }
}

// ---------------------------------------------------------------------------
// Hyprland Backend
// ---------------------------------------------------------------------------

/// Hyprland Wayland capture backend backed by `hyprctl` and `grim`.
#[derive(Debug, Clone)]
pub struct HyprlandScreen<R> {
    runner: R,
}

impl<R: CommandRunner> HyprlandScreen<R> {
    /// Creates a Hyprland capture backend.
    #[must_use]
    pub fn new(runner: R) -> Self {
        Self { runner }
    }

    /// Queries the single active Hyprland output and returns logical geometry.
    pub fn monitor(&self) -> Result<HyprlandMonitor, CaptureError> {
        let out = self
            .runner
            .run("hyprctl", &["-j".to_string(), "monitors".to_string()], None)?;
        let text = String::from_utf8_lossy(&out);
        let val = parse_json(&text).ok_or(CaptureError::WaylandSessionReadFailed)?;
        let JsonValue::Array(items) = val else {
            return Err(CaptureError::HyprlandSingleOutputRequired);
        };
        if items.len() != 1 {
            return Err(CaptureError::HyprlandSingleOutputRequired);
        }
        let m = &items[0];
        let name = m
            .get_str("name")
            .filter(|s| !s.is_empty())
            .ok_or(CaptureError::HyprlandSingleOutputRequired)?
            .to_string();
        let x = m
            .get_f64("x")
            .ok_or(CaptureError::WaylandSessionReadFailed)?
            .round() as i32;
        let y = m
            .get_f64("y")
            .ok_or(CaptureError::WaylandSessionReadFailed)?
            .round() as i32;
        let raw_w = m
            .get_f64("width")
            .ok_or(CaptureError::WaylandSessionReadFailed)?;
        let raw_h = m
            .get_f64("height")
            .ok_or(CaptureError::WaylandSessionReadFailed)?;
        let scale = m
            .get_f64("scale")
            .filter(|&s| s > 0.0)
            .ok_or(CaptureError::WaylandSessionReadFailed)?;
        let transform = m.get_f64("transform").unwrap_or(0.0).round() as i64;
        let rotated = transform.rem_euclid(2) == 1;
        let logical_w = ((if rotated { raw_h } else { raw_w }) / scale)
            .round()
            .max(1.0) as u32;
        let logical_h = ((if rotated { raw_w } else { raw_h }) / scale)
            .round()
            .max(1.0) as u32;
        Ok(HyprlandMonitor {
            name,
            x,
            y,
            width: logical_w,
            height: logical_h,
        })
    }
}

impl<R: CommandRunner> ScreenCapture for HyprlandScreen<R> {
    fn bounds(&self) -> Result<ScreenBounds, CaptureError> {
        let m = self.monitor()?;
        Ok(ScreenBounds {
            x: m.x,
            y: m.y,
            width: m.width,
            height: m.height,
        })
    }

    fn cursor(&self) -> Result<ScreenPoint, CaptureError> {
        let out = self.runner.run(
            "hyprctl",
            &["-j".to_string(), "cursorpos".to_string()],
            None,
        )?;
        let text = String::from_utf8_lossy(&out);
        let val = parse_json(&text).ok_or(CaptureError::HyprlandPointerReadFailed)?;
        let x = val
            .get_f64("x")
            .filter(|v| v.is_finite())
            .ok_or(CaptureError::HyprlandPointerReadFailed)?;
        let y = val
            .get_f64("y")
            .filter(|v| v.is_finite())
            .ok_or(CaptureError::HyprlandPointerReadFailed)?;
        Ok(ScreenPoint {
            x: x.round() as i32,
            y: y.round() as i32,
        })
    }

    fn focus(&self) -> Result<Option<String>, CaptureError> {
        let out = self.runner.run(
            "hyprctl",
            &["-j".to_string(), "activewindow".to_string()],
            None,
        )?;
        let text = String::from_utf8_lossy(&out);
        let Some(val) = parse_json(&text) else {
            return Ok(None);
        };
        Ok(val
            .get_str("address")
            .and_then(|a| parse_window_id(a, true)))
    }

    fn owner(&self, window_id: &str) -> Result<Option<u32>, CaptureError> {
        let out = self.runner.run(
            "hyprctl",
            &["-j".to_string(), "activewindow".to_string()],
            None,
        )?;
        let text = String::from_utf8_lossy(&out);
        let Some(val) = parse_json(&text) else {
            return Ok(None);
        };
        let address_matches = val.get_str("address") == Some(window_id);
        let pid = val
            .get_f64("pid")
            .filter(|&p| p > 0.0 && p.fract() == 0.0)
            .map(|p| p as u32);
        if address_matches { Ok(pid) } else { Ok(None) }
    }

    fn frame(&self, signal: Option<&CancelSignal>) -> Result<String, CaptureError> {
        let m = self.monitor()?;
        let longest = m.width.max(m.height).max(1);
        let scale = (f64::from(MAX_LONG_SIDE) / f64::from(longest)).min(1.0);
        let args = vec![
            "-o".to_string(),
            m.name,
            "-s".to_string(),
            format_js_number(scale),
            "-t".to_string(),
            "jpeg".to_string(),
            "-q".to_string(),
            "78".to_string(),
            "-".to_string(),
        ];
        let bytes = guarded_run(&self.runner, "grim", &args, signal)?;
        Ok(jpeg_data_url(&bytes))
    }

    fn crop(&self, arg: GridRegion, signal: Option<&CancelSignal>) -> Result<String, CaptureError> {
        let m = self.monitor()?;
        let r = region(arg, m.width, m.height);
        let geometry = format!(
            "{},{} {}x{}",
            m.x + r.x as i32,
            m.y + r.y as i32,
            r.width,
            r.height
        );
        let args = vec![
            "-g".to_string(),
            geometry,
            "-t".to_string(),
            "png".to_string(),
            "-l".to_string(),
            "1".to_string(),
            "-".to_string(),
        ];
        let bytes = guarded_run(&self.runner, "grim", &args, signal)?;
        Ok(png_data_url(&bytes))
    }
}

// ---------------------------------------------------------------------------
// macOS Backend
// ---------------------------------------------------------------------------

struct ScratchDir {
    path: PathBuf,
}

impl ScratchDir {
    fn new() -> Result<Self, CaptureError> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let base = std::env::temp_dir();
        let pid = std::process::id();
        for _ in 0..32 {
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let candidate = base.join(format!("opensky-capture-{pid}-{nanos}-{n}"));
            match fs::create_dir(&candidate) {
                Ok(()) => return Ok(Self { path: candidate }),
                Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(CaptureError::Io(err.to_string())),
            }
        }
        Err(CaptureError::Io(
            "failed to create scratch directory".to_string(),
        ))
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// macOS screen capture backend backed by `/usr/sbin/screencapture` and `/usr/bin/sips`.
#[derive(Debug, Clone)]
pub struct MacScreen<R, N> {
    runner: R,
    native: N,
}

impl<R: CommandRunner, N: NativeDisplayProvider> MacScreen<R, N> {
    /// Creates a macOS capture backend.
    #[must_use]
    pub fn new(runner: R, native: N) -> Self {
        Self { runner, native }
    }
}

impl<R: CommandRunner, N: NativeDisplayProvider> ScreenCapture for MacScreen<R, N> {
    fn bounds(&self) -> Result<ScreenBounds, CaptureError> {
        self.native.bounds()
    }

    fn cursor(&self) -> Result<ScreenPoint, CaptureError> {
        self.native.cursor()
    }

    fn frame(&self, signal: Option<&CancelSignal>) -> Result<String, CaptureError> {
        let dir = ScratchDir::new()?;
        let png_path = dir.file("s.png");
        let jpg_path = dir.file("s.jpg");
        let png_str = png_path.to_string_lossy().into_owned();
        let jpg_str = jpg_path.to_string_lossy().into_owned();

        guarded_run(
            &self.runner,
            "/usr/sbin/screencapture",
            &[
                "-x".to_string(),
                "-m".to_string(),
                "-t".to_string(),
                "png".to_string(),
                png_str.clone(),
            ],
            signal,
        )?;
        let mut header = [0u8; 24];
        let mut png_file = File::open(&png_path).map_err(|e| CaptureError::Io(e.to_string()))?;
        let mut read = 0;
        while read < header.len() {
            let n = png_file
                .read(&mut header[read..])
                .map_err(|e| CaptureError::Io(e.to_string()))?;
            if n == 0 {
                break;
            }
            read += n;
        }
        let dims = png_size(&header[..read])?;

        let mut sips_args = vec![
            "-s".to_string(),
            "format".to_string(),
            "jpeg".to_string(),
            "-s".to_string(),
            "formatOptions".to_string(),
            "78".to_string(),
        ];
        if dims.width.max(dims.height) > MAX_LONG_SIDE {
            sips_args.push("-Z".to_string());
            sips_args.push(MAX_LONG_SIDE.to_string());
        }
        sips_args.push(png_str);
        sips_args.push("--out".to_string());
        sips_args.push(jpg_str);

        guarded_run(&self.runner, "/usr/bin/sips", &sips_args, signal)?;
        let jpg_bytes = fs::read(&jpg_path).map_err(|e| CaptureError::Io(e.to_string()))?;
        Ok(jpeg_data_url(&jpg_bytes))
    }

    fn crop(&self, arg: GridRegion, signal: Option<&CancelSignal>) -> Result<String, CaptureError> {
        let dir = ScratchDir::new()?;
        let b = self.bounds()?;
        let r = region(arg, b.width, b.height);
        let rect = format!(
            "{},{},{},{}",
            b.x + r.x as i32,
            b.y + r.y as i32,
            r.width,
            r.height
        );
        let crop_path = dir.file("c.png");
        let crop_str = crop_path.to_string_lossy().into_owned();
        guarded_run(
            &self.runner,
            "/usr/sbin/screencapture",
            &[
                "-x".to_string(),
                "-R".to_string(),
                rect,
                "-t".to_string(),
                "png".to_string(),
                crop_str,
            ],
            signal,
        )?;
        let bytes = fs::read(&crop_path).map_err(|e| CaptureError::Io(e.to_string()))?;
        Ok(png_data_url(&bytes))
    }
}

// ---------------------------------------------------------------------------
// Windows Backend
// ---------------------------------------------------------------------------

/// Windows screen capture backend backed by `powershell.exe` (`System.Drawing`).
#[derive(Debug, Clone)]
pub struct WindowsScreen<R, N> {
    runner: R,
    native: N,
}

impl<R: CommandRunner, N: NativeDisplayProvider> WindowsScreen<R, N> {
    /// Creates a Windows capture backend.
    #[must_use]
    pub fn new(runner: R, native: N) -> Self {
        Self { runner, native }
    }

    fn run_powershell(
        &self,
        script: &str,
        signal: Option<&CancelSignal>,
    ) -> Result<Vec<u8>, CaptureError> {
        let out = guarded_run(
            &self.runner,
            "powershell.exe",
            &[
                "-NoProfile".to_string(),
                "-NonInteractive".to_string(),
                "-Command".to_string(),
                script.to_string(),
            ],
            signal,
        )?;
        let text = String::from_utf8_lossy(&out);
        decode_base64(text.trim()).ok_or(CaptureError::InvalidPowerShellImage)
    }
}

impl<R: CommandRunner, N: NativeDisplayProvider> ScreenCapture for WindowsScreen<R, N> {
    fn bounds(&self) -> Result<ScreenBounds, CaptureError> {
        self.native.bounds()
    }

    fn cursor(&self) -> Result<ScreenPoint, CaptureError> {
        self.native.cursor()
    }

    fn frame(&self, signal: Option<&CancelSignal>) -> Result<String, CaptureError> {
        let script = powershell_capture_script(None)?;
        let bytes = self.run_powershell(&script, signal)?;
        Ok(jpeg_data_url(&bytes))
    }

    fn crop(&self, arg: GridRegion, signal: Option<&CancelSignal>) -> Result<String, CaptureError> {
        let script = powershell_capture_script(Some(arg))?;
        let bytes = self.run_powershell(&script, signal)?;
        Ok(png_data_url(&bytes))
    }
}

// ---------------------------------------------------------------------------
// Platform Factory
// ---------------------------------------------------------------------------

/// Constructs the appropriate headless [`ScreenCapture`] backend for `platform`
/// and `env`. macOS and Windows require a [`NativeDisplayProvider`].
pub fn create_screen<R, N>(
    platform: &CapturePlatform,
    env: &CaptureEnv,
    runner: R,
    native: Option<N>,
) -> Result<Box<dyn ScreenCapture>, CaptureError>
where
    R: CommandRunner + 'static,
    N: NativeDisplayProvider + 'static,
{
    match platform {
        CapturePlatform::Darwin => {
            let provider = native.ok_or(CaptureError::PointerReadFailed)?;
            Ok(Box::new(MacScreen::new(runner, provider)))
        }
        CapturePlatform::Win32 => {
            let provider = native.ok_or(CaptureError::WindowsPointerReadFailed)?;
            Ok(Box::new(WindowsScreen::new(runner, provider)))
        }
        CapturePlatform::Linux => {
            if env
                .hyprland_instance_signature
                .as_deref()
                .is_some_and(|v| !v.is_empty())
            {
                Ok(Box::new(HyprlandScreen::new(runner)))
            } else {
                Ok(Box::new(X11Screen::new(runner, env)?))
            }
        }
        CapturePlatform::Other(name) => Err(CaptureError::UnsupportedPlatform {
            platform: name.clone(),
        }),
    }
}

// ---------------------------------------------------------------------------
// Minimal Dependency-Free JSON Parser (for hyprctl -j responses)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    fn get(&self, key: &str) -> Option<&JsonValue> {
        let JsonValue::Object(entries) = self else {
            return None;
        };
        entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    fn get_str(&self, key: &str) -> Option<&str> {
        match self.get(key)? {
            JsonValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn get_f64(&self, key: &str) -> Option<f64> {
        match self.get(key)? {
            JsonValue::Number(n) => Some(*n),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Option<JsonValue> {
        self.skip_ws();
        match self.peek()? {
            b'n' => self.parse_literal(b"null").map(|()| JsonValue::Null),
            b't' => self.parse_literal(b"true").map(|()| JsonValue::Bool(true)),
            b'f' => self
                .parse_literal(b"false")
                .map(|()| JsonValue::Bool(false)),
            b'"' => self.parse_string().map(JsonValue::String),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number().map(JsonValue::Number),
            _ => None,
        }
    }

    fn parse_literal(&mut self, lit: &[u8]) -> Option<()> {
        if self.bytes.get(self.pos..)?.starts_with(lit) {
            self.pos += lit.len();
            Some(())
        } else {
            None
        }
    }

    fn parse_string(&mut self) -> Option<String> {
        if self.peek()? != b'"' {
            return None;
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let chunk_start = self.pos;
            while let Some(&b) = self.bytes.get(self.pos) {
                if b == b'"' || b == b'\\' {
                    break;
                }
                self.pos += 1;
            }
            if self.pos > chunk_start {
                let slice = std::str::from_utf8(&self.bytes[chunk_start..self.pos]).ok()?;
                out.push_str(slice);
            }
            let b = *self.bytes.get(self.pos)?;
            self.pos += 1;
            if b == b'"' {
                return Some(out);
            }
            let esc = *self.bytes.get(self.pos)?;
            self.pos += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000C}'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    let hex = self.bytes.get(self.pos..self.pos + 4)?;
                    let hex_str = std::str::from_utf8(hex).ok()?;
                    let code = u16::from_str_radix(hex_str, 16).ok()?;
                    self.pos += 4;
                    if let Some(ch) = char::from_u32(u32::from(code)) {
                        out.push(ch);
                    }
                }
                _ => return None,
            }
        }
        None
    }

    fn parse_number(&mut self) -> Option<f64> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        let num = slice.parse::<f64>().ok()?;
        if num.is_finite() { Some(num) } else { None }
    }

    fn parse_array(&mut self) -> Option<JsonValue> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Some(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Some(JsonValue::Array(items));
                }
                _ => return None,
            }
        }
    }

    fn parse_object(&mut self) -> Option<JsonValue> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Some(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek()? != b':' {
                return None;
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Some(JsonValue::Object(entries));
                }
                _ => return None,
            }
        }
    }
}

fn parse_json(input: &str) -> Option<JsonValue> {
    let mut parser = JsonParser::new(input);
    let value = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos == parser.bytes.len() {
        Some(value)
    } else {
        None
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    // -- Approval tests --

    #[test]
    fn printable_preserves_newline_and_tab_and_escapes_controls() {
        let input = "hello\n\tworld\x1b[31m\u{202E}rtl\u{0000}";
        let out = printable(input);
        assert_eq!(out, "hello\n\tworld\\u001b[31m\\u202ertl\\u0000");
    }

    #[test]
    fn printable_escapes_non_bmp_format_as_surrogate_pair() {
        // U+E0001 LANGUAGE TAG -> \udb40\udc01
        assert_eq!(printable("\u{E0001}"), "\\udb40\\udc01");
    }

    #[test]
    fn quote_escapes_json_and_hidden_separators() {
        let input = "a\\b\"c\n\u{2028}\u{2029}\u{3164}\u{FFA0}";
        assert_eq!(
            quote(input),
            "\"a\\\\b\\\"c\\n\\u2028\\u2029\\u3164\\uffa0\""
        );
    }

    #[test]
    fn describe_step_formats_pointer_scroll_and_text_actions() {
        let click = ApprovalStep {
            action: "double_click".to_string(),
            x: Some(500.0),
            y: Some(125.0),
            dy: None,
            text: None,
        };
        assert_eq!(
            describe_step(&click),
            "double click at 50% across, 12.5% down"
        );

        let scroll = ApprovalStep {
            action: "scroll".to_string(),
            x: Some(250.0),
            y: Some(750.0),
            dy: Some(-3.0),
            text: None,
        };
        assert_eq!(
            describe_step(&scroll),
            "scroll at 25% across, 75% down by -3"
        );

        let typing = ApprovalStep {
            action: "type".to_string(),
            x: None,
            y: None,
            dy: None,
            text: Some("hi\x1bthere".to_string()),
        };
        assert_eq!(describe_step(&typing), "type \"hi\\u001bthere\"");
    }

    struct MockTerminal {
        written: Rc<RefCell<String>>,
        reply: Result<Option<String>, ApproveError>,
    }

    impl ApprovalTerminal for MockTerminal {
        fn write_prompt(&mut self, text: &str) -> io::Result<()> {
            self.written.borrow_mut().push_str(text);
            Ok(())
        }

        fn read_line_with_timeout(
            &mut self,
            _timeout: Duration,
            signal: Option<&CancelSignal>,
        ) -> Result<Option<String>, ApproveError> {
            if let Some(sig) = signal {
                sig.check_approve()?;
            }
            match &self.reply {
                Ok(v) => Ok(v.clone()),
                Err(ApproveError::Cancelled) => Err(ApproveError::Cancelled),
                Err(ApproveError::TimedOut) => Err(ApproveError::TimedOut),
                Err(ApproveError::Refused) => Err(ApproveError::Refused),
                Err(ApproveError::NoTerminal) => Err(ApproveError::NoTerminal),
                Err(ApproveError::Io(e)) => {
                    Err(ApproveError::Io(io::Error::new(e.kind(), e.to_string())))
                }
            }
        }
    }

    #[test]
    fn approver_accepts_matching_code_and_rejects_mismatch_or_timeout() {
        let step = ApprovalStep {
            action: "click".to_string(),
            x: Some(100.0),
            y: Some(200.0),
            dy: None,
            text: None,
        };
        let written = Rc::new(RefCell::new(String::new()));
        let w_clone = Rc::clone(&written);
        let approver = TerminalApprover::with_custom(
            move || {
                Some(MockTerminal {
                    written: Rc::clone(&w_clone),
                    reply: Ok(Some(" 4242 \n".to_string())),
                })
            },
            || "4242".to_string(),
        );
        approver.approve(std::slice::from_ref(&step), None).unwrap();
        assert!(written.borrow().contains("Opensky wants to:"));
        assert!(written.borrow().contains("click at 10% across, 20% down"));
        assert!(written.borrow().contains("Type 4242 and press Enter"));

        // Mismatch -> Refused
        let wrong = TerminalApprover::with_custom(
            || {
                Some(MockTerminal {
                    written: Rc::new(RefCell::new(String::new())),
                    reply: Ok(Some("9999\n".to_string())),
                })
            },
            || "4242".to_string(),
        );
        assert!(matches!(
            wrong.approve(std::slice::from_ref(&step), None),
            Err(ApproveError::Refused)
        ));

        // Timeout -> TimedOut
        let timed_out = TerminalApprover::with_custom(
            || {
                Some(MockTerminal {
                    written: Rc::new(RefCell::new(String::new())),
                    reply: Ok(None),
                })
            },
            || "4242".to_string(),
        );
        assert!(matches!(
            timed_out.approve(std::slice::from_ref(&step), None),
            Err(ApproveError::TimedOut)
        ));

        // Pre-cancelled -> Cancelled without opening terminal
        let sig = CancelSignal::new();
        sig.cancel();
        let no_open = TerminalApprover::with_custom(
            || -> Option<MockTerminal> { None },
            || "1234".to_string(),
        );
        assert!(matches!(
            no_open.approve(std::slice::from_ref(&step), Some(&sig)),
            Err(ApproveError::Cancelled)
        ));

        // Missing terminal -> NoTerminal
        assert!(matches!(
            no_open.approve(&[step], None),
            Err(ApproveError::NoTerminal)
        ));
    }

    #[test]
    fn generate_approval_code_produces_four_digits() {
        for _ in 0..20 {
            let code = generate_approval_code();
            let n: u32 = code.parse().unwrap();
            assert!((1000..10000).contains(&n));
        }
    }

    // -- Capture geometry & utility tests --

    #[test]
    fn fit_scales_longest_side_to_1440_and_never_upscales() {
        assert_eq!(
            fit(2880, 1800),
            ScreenSize {
                width: 1440,
                height: 900
            }
        );
        assert_eq!(
            fit(1280, 720),
            ScreenSize {
                width: 1280,
                height: 720
            }
        );
        assert_eq!(
            fit(1000, 3000),
            ScreenSize {
                width: 480,
                height: 1440
            }
        );
    }

    #[test]
    fn region_maps_and_clamps_grid_coordinates() {
        let r = region(
            GridRegion {
                x: 250.0,
                y: 500.0,
                w: 500.0,
                h: 250.0,
            },
            1000,
            800,
        );
        assert_eq!(
            r,
            PixelRect {
                x: 250,
                y: 400,
                width: 500,
                height: 200
            }
        );

        let clamped = region(
            GridRegion {
                x: -50.0,
                y: 1200.0,
                w: 2000.0,
                h: 0.0,
            },
            100,
            100,
        );
        assert_eq!(
            clamped,
            PixelRect {
                x: 0,
                y: 99,
                width: 100,
                height: 1
            }
        );
    }

    #[test]
    fn parse_window_id_validates_decimal_and_hex_and_rejects_zero() {
        assert_eq!(parse_window_id("12345", false), Some("12345".to_string()));
        assert_eq!(parse_window_id("0", false), None);
        assert_eq!(parse_window_id("000", false), None);
        assert_eq!(parse_window_id("0x1a2b", true), Some("0x1a2b".to_string()));
        assert_eq!(parse_window_id("0x0000", true), None);
        assert_eq!(parse_window_id("not-hex", true), None);
    }

    #[test]
    fn amsi_stderr_detection_matches_exact_error_id_line() {
        let stderr =
            "At line:1 char:1\r\n    + FullyQualifiedErrorId : ScriptContainedMaliciousContent\r\n";
        assert!(is_amsi_blocked_stderr(stderr));
        assert!(!is_amsi_blocked_stderr("Some other error"));
    }

    #[test]
    fn base64_roundtrip_and_png_size() {
        let data = b"hello opensky capture!";
        let encoded = encode_base64(data);
        assert_eq!(decode_base64(&encoded).as_deref(), Some(data.as_slice()));
        assert_eq!(decode_base64("not base64!"), None);

        let mut header = [0u8; 24];
        header[16..20].copy_from_slice(&1920u32.to_be_bytes());
        header[20..24].copy_from_slice(&1080u32.to_be_bytes());
        assert_eq!(
            png_size(&header).unwrap(),
            ScreenSize {
                width: 1920,
                height: 1080
            }
        );
        assert!(matches!(
            png_size(&[0u8; 10]),
            Err(CaptureError::InvalidPngHeader)
        ));
    }

    // -- Backend mock tests --

    type MockRunHandler = Box<dyn Fn(&str, &[String]) -> Result<Vec<u8>, CaptureError>>;

    struct MockRunner {
        handler: MockRunHandler,
    }

    impl CommandRunner for MockRunner {
        fn run(
            &self,
            program: &str,
            args: &[String],
            signal: Option<&CancelSignal>,
        ) -> Result<Vec<u8>, CaptureError> {
            if let Some(sig) = signal {
                sig.check_capture()?;
            }
            (self.handler)(program, args)
        }
    }

    struct MockNative {
        bounds: ScreenBounds,
        cursor: ScreenPoint,
    }

    impl NativeDisplayProvider for MockNative {
        fn bounds(&self) -> Result<ScreenBounds, CaptureError> {
            Ok(self.bounds)
        }
        fn cursor(&self) -> Result<ScreenPoint, CaptureError> {
            Ok(self.cursor)
        }
    }

    #[test]
    fn x11_backend_bounds_focus_owner_cursor_frame_and_crop() {
        let env = CaptureEnv {
            display: Some(":0".to_string()),
            wayland_display: None,
            hyprland_instance_signature: None,
        };
        let runner = MockRunner {
            handler: Box::new(
                |prog, args| match (prog, args.first().map(String::as_str)) {
                    ("xdotool", Some("getdisplaygeometry")) => Ok(b"2560 1440\n".to_vec()),
                    ("xdotool", Some("getactivewindow")) => Ok(b"4194305\n".to_vec()),
                    ("xdotool", Some("getwindowpid")) => Ok(b"9876\n".to_vec()),
                    ("xdotool", Some("getmouselocation")) => {
                        Ok(b"X=120\nY=340\nSCREEN=0\nWINDOW=4194305\n".to_vec())
                    }
                    ("ffmpeg", _) => {
                        if args.iter().any(|a| a == "mjpeg") {
                            Ok(b"JPEG".to_vec())
                        } else {
                            Ok(b"PNG".to_vec())
                        }
                    }
                    _ => Err(CaptureError::CommandFailed {
                        tool: prog.to_string(),
                    }),
                },
            ),
        };
        let screen = X11Screen::new(runner, &env).unwrap();
        assert_eq!(
            screen.bounds().unwrap(),
            ScreenBounds {
                x: 0,
                y: 0,
                width: 2560,
                height: 1440
            }
        );
        assert_eq!(screen.focus().unwrap(), Some("4194305".to_string()));
        assert_eq!(screen.owner("4194305").unwrap(), Some(9876));
        assert_eq!(screen.cursor().unwrap(), ScreenPoint { x: 120, y: 340 });
        assert_eq!(screen.frame(None).unwrap(), jpeg_data_url(b"JPEG"));
        assert_eq!(
            screen
                .crop(
                    GridRegion {
                        x: 100.0,
                        y: 100.0,
                        w: 200.0,
                        h: 200.0
                    },
                    None
                )
                .unwrap(),
            png_data_url(b"PNG")
        );
    }

    #[test]
    fn hyprland_backend_handles_rotated_scaled_monitor_and_activewindow() {
        let runner = MockRunner {
            handler: Box::new(|prog, args| {
                match (prog, args.get(1).map(String::as_str)) {
                ("hyprctl", Some("monitors")) => Ok(
                    br#"[{"name":"DP-1","x":0,"y":0,"width":2160,"height":3840,"scale":2.0,"transform":1}]"#
                        .to_vec(),
                ),
                ("hyprctl", Some("cursorpos")) => Ok(br#"{"x":512,"y":256}"#.to_vec()),
                ("hyprctl", Some("activewindow")) => {
                    Ok(br#"{"address":"0x55a1b2c3","pid":4242}"#.to_vec())
                }
                ("grim", _) => {
                    if args.iter().any(|a| a == "jpeg") {
                        Ok(b"HYPR_JPG".to_vec())
                    } else {
                        Ok(b"HYPR_PNG".to_vec())
                    }
                }
                _ => Err(CaptureError::CommandFailed {
                    tool: prog.to_string(),
                }),
            }
            }),
        };
        let screen = HyprlandScreen::new(runner);
        assert_eq!(
            screen.bounds().unwrap(),
            ScreenBounds {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080
            }
        );
        assert_eq!(screen.cursor().unwrap(), ScreenPoint { x: 512, y: 256 });
        assert_eq!(screen.focus().unwrap(), Some("0x55a1b2c3".to_string()));
        assert_eq!(screen.owner("0x55a1b2c3").unwrap(), Some(4242));
        assert_eq!(screen.owner("0xdeadbeef").unwrap(), None);
        assert_eq!(screen.frame(None).unwrap(), jpeg_data_url(b"HYPR_JPG"));
        assert_eq!(
            screen
                .crop(
                    GridRegion {
                        x: 0.0,
                        y: 0.0,
                        w: 500.0,
                        h: 500.0
                    },
                    None
                )
                .unwrap(),
            png_data_url(b"HYPR_PNG")
        );
    }

    #[test]
    fn windows_backend_decodes_powershell_base64_and_rejects_nan_crop() {
        let runner = MockRunner {
            handler: Box::new(|prog, _args| {
                assert_eq!(prog, "powershell.exe");
                Ok(encode_base64(b"WIN_IMG").into_bytes())
            }),
        };
        let native = MockNative {
            bounds: ScreenBounds {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            },
            cursor: ScreenPoint { x: 10, y: 20 },
        };
        let screen = WindowsScreen::new(runner, native);
        assert_eq!(screen.frame(None).unwrap(), jpeg_data_url(b"WIN_IMG"));
        assert_eq!(
            screen
                .crop(
                    GridRegion {
                        x: 10.0,
                        y: 20.0,
                        w: 100.0,
                        h: 100.0
                    },
                    None
                )
                .unwrap(),
            png_data_url(b"WIN_IMG")
        );
        assert!(matches!(
            screen.crop(
                GridRegion {
                    x: f64::NAN,
                    y: 0.0,
                    w: 100.0,
                    h: 100.0
                },
                None
            ),
            Err(CaptureError::InvalidCropRegion)
        ));
    }
}
