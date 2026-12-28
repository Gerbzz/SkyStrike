//! Clean-room pure-Rust port of OpenSky's Windows UI Automation control adapter
//! and out-of-process helper (`opensky/app/controls/windows.js` +
//! `opensky/app/controls/windows-helper.cs`, plus `clean_name` and `focus_data`
//! invariants from `opensky/app/controls/map.js`).
//!
//! Architecture & safety guarantees:
//! - **Out-of-process isolation**: Windows UI Automation runs in a dedicated
//!   helper process (`opensky-controls.exe`) because a single hung app can
//!   block UIA indefinitely. The child spawns with `shell = false`,
//!   `windows_hide = true` (`CREATE_NO_WINDOW`), empty argv, and an environment
//!   restricted solely to `SystemRoot` and `WINDIR`.
//! - **Strict privacy & redaction**: Control names are never placed on the
//!   command line or cached across tree walks; secret prefixes, tokens,
//!   emails, URLs, long identifier runs, and 6+ digit codes are dropped by
//!   [`clean_name`]. Focus queries return only opaque SHA-256 IDs and bounds.
//! - **Exact pre-press verification**: Buttons are compared field-by-field
//!   (including `id`, `role`, `name`, bounds, and `state`) against the fresh
//!   live read before `"invoke"` is ever sent. Non-buttons, `pointerOnly`
//!   buttons without `InvokePattern`, stale/duplicate hits, and takeover
//!   aborts are rejected. Uncertain invocations are never retried.
//! - **Startup circuit breaker**: Shared [`StartupHealth`] stops respawning
//!   after [`MAX_STARTUP_FAILURES`] consecutive early failures across one-shot,
//!   focus, and named-search helpers, counting each failure once and excluding
//!   user cancellations and post-ready timeouts.
//! - **Testable transport**: [`HelperLauncher`] and [`HelperChild`] decouple
//!   the protocol state machines ([`WindowsControlAdapter`] and
//!   [`WindowsKeysReader`]) from live Win32 processes so every handshake,
//!   timeout, UTF-8 chunk split, and failure edge case is unit-tested cleanly.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio::sync::{Notify, mpsc, oneshot};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Basename of the standalone Windows UI Automation helper executable.
pub const HELPER_FILE: &str = "opensky-controls.exe";

/// Consecutive early helper startup failures before spawning is halted.
pub const MAX_STARTUP_FAILURES: u32 = 3;

/// Default total deadline (`1,850 ms`) for a one-shot helper operation.
pub const DEFAULT_TIMEOUT_MS: u64 = 1850;

/// Time (`400 ms`) given to an app to finish handling a press after `"pressing"`.
pub const PRESS_PATIENCE_MS: u64 = 400;

/// Grace window (`600 ms`) after `"ready"` before silence counts as a stuck app
/// rather than slow helper startup.
pub const STUCK_AFTER_READY_MS: u64 = 600;

/// Minimum remaining deadline (`400 ms`) required before sending `"invoke"`.
pub const MIN_PRESS_REMAINING_MS: u64 = 400;

/// Delay (`5,000 ms`) before killing a helper that returned [`PressOutcome::Sent`]
/// so a dialog-opening button handler can finish receiving the press.
pub const POST_SENT_KILL_DELAY_MS: u64 = 5000;

/// Default idle shutdown timeout (`600,000 ms` = 10 min) for persistent readers.
pub const DEFAULT_KEYS_IDLE_MS: u64 = 600_000;

/// Per-request timeout (`5,000 ms`) for an already-ready persistent helper.
pub const KEYS_READY_TIMEOUT_MS: u64 = 5000;

/// First-answer startup timeout (`30,000 ms`) for a cold persistent helper.
pub const KEYS_STARTUP_TIMEOUT_MS: u64 = 30_000;

/// Default deadline (`4,800 ms`) for [`WindowsKeysReader::warm`] when given a signal.
pub const WARM_TIMEOUT_MS: u64 = 4800;

/// Maximum controls accepted/walked for an ordinary snapshot (`96`).
pub const MAX_NORMAL_CONTROLS: usize = 96;

/// Maximum controls accepted for a full named-search snapshot (`512`).
pub const MAX_NAMED_CONTROLS: usize = 512;

/// Maximum UIA tree nodes inspected in a single walk (`512`).
pub const MAX_WALK_NODES: usize = 512;

/// Maximum UIA tree depth traversed (`32`).
pub const MAX_WALK_DEPTH: usize = 32;

/// Maximum parent climbs during point hit-testing (`4`).
pub const MAX_HIT_CLIMB: usize = 4;

/// UIA walk time budget (`600 ms`) for ordinary snapshots.
pub const WALK_TIME_BUDGET_NORMAL_MS: u64 = 600;

/// UIA walk time budget (`3,000 ms`) for named-search snapshots.
pub const WALK_TIME_BUDGET_NAMED_MS: u64 = 3000;

/// Maximum allowed absolute coordinate/dimension value (`1,000,000`).
pub const MAX_COORD_ABS: f64 = 1_000_000.0;

/// Maximum allowed absolute integer point coordinate (`1,000,000`).
pub const MAX_COORD_INT: i64 = 1_000_000;

/// Maximum control label length in UTF-16 code units (`96`, matching JS `.length`).
pub const MAX_CONTROL_NAME_LEN: usize = 96;

/// Maximum stdout buffer size (`96 KiB`) for ordinary one-shot replies.
pub const MAX_NORMAL_REPLY_BYTES: usize = 96 * 1024;

/// Maximum stdout buffer size (`512 KiB`) for named-search replies.
pub const MAX_NAMED_REPLY_BYTES: usize = 512 * 1024;

/// Maximum stdout line/buffer size (`4,096` bytes) for persistent focus/probe replies.
pub const MAX_KEYS_REPLY_BYTES: usize = 4096;

/// Maximum JSON payload length (`1 MiB`) mirroring `JavaScriptSerializer.MaxJsonLength`.
pub const MAX_HELPER_JSON_LEN: usize = 1 << 20;

/// `DWMWA_EXTENDED_FRAME_BOUNDS` attribute ID (`9`).
pub const DWMWA_EXTENDED_FRAME_BOUNDS_ATTR: u32 = 9;

/// `GA_ROOT` flag for `GetAncestor` (`2`).
pub const GA_ROOT_FLAG: u32 = 2;

/// `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2` sentinel (`-4`).
pub const DPI_AWARENESS_PER_MONITOR_AWARE_V2: isize = -4;

// ---------------------------------------------------------------------------
// Roles, Tokens & Name Sanitization
// ---------------------------------------------------------------------------

/// Supported control roles exposed by the Windows control helper.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ControlRole {
    Button,
    Link,
    Tab,
    Checkbox,
    Radio,
    Menuitem,
    Switch,
    Listitem,
}

impl ControlRole {
    /// Returns the exact lowercase protocol string for this role.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Button => "button",
            Self::Link => "link",
            Self::Tab => "tab",
            Self::Checkbox => "checkbox",
            Self::Radio => "radio",
            Self::Menuitem => "menuitem",
            Self::Switch => "switch",
            Self::Listitem => "listitem",
        }
    }

    /// Parses an exact lowercase protocol role string.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "button" => Some(Self::Button),
            "link" => Some(Self::Link),
            "tab" => Some(Self::Tab),
            "checkbox" => Some(Self::Checkbox),
            "radio" => Some(Self::Radio),
            "menuitem" => Some(Self::Menuitem),
            "switch" => Some(Self::Switch),
            "listitem" => Some(Self::Listitem),
            _ => None,
        }
    }
}

/// Validates a 64-character lowercase hexadecimal SHA-256 identity token.
pub fn is_hex_token(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_unicode_format_char(c: char) -> bool {
    matches!(
        c as u32,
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
    )
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn has_word_boundary_before(bytes: &[u8], start: usize) -> bool {
    start == 0 || !is_word_byte(bytes[start - 1])
}

fn has_word_boundary_after(bytes: &[u8], end: usize) -> bool {
    end >= bytes.len() || !is_word_byte(bytes[end])
}

fn starts_with_ignore_ascii_case(bytes: &[u8], start: usize, needle: &[u8]) -> bool {
    bytes
        .get(start..start + needle.len())
        .is_some_and(|slice| slice.eq_ignore_ascii_case(needle))
}

fn contains_secret_prefix(bytes: &[u8]) -> bool {
    // Mirrors: /\b(?:sk-|gh[pousr]_|xox[baprs]-|bearer\b|otp\b)/iu
    for i in 0..bytes.len() {
        if !has_word_boundary_before(bytes, i) {
            continue;
        }
        let matched = match bytes[i].to_ascii_lowercase() {
            b's' => starts_with_ignore_ascii_case(bytes, i, b"sk-"),
            b'g' => {
                bytes.len() >= i + 4
                    && bytes[i + 1].eq_ignore_ascii_case(&b'h')
                    && matches!(
                        bytes[i + 2].to_ascii_lowercase(),
                        b'p' | b'o' | b'u' | b's' | b'r'
                    )
                    && bytes[i + 3] == b'_'
            }
            b'x' => {
                bytes.len() >= i + 5
                    && starts_with_ignore_ascii_case(bytes, i, b"xox")
                    && matches!(
                        bytes[i + 3].to_ascii_lowercase(),
                        b'b' | b'a' | b'p' | b'r' | b's'
                    )
                    && bytes[i + 4] == b'-'
            }
            b'b' => {
                starts_with_ignore_ascii_case(bytes, i, b"bearer")
                    && has_word_boundary_after(bytes, i + 6)
            }
            b'o' => {
                starts_with_ignore_ascii_case(bytes, i, b"otp")
                    && has_word_boundary_after(bytes, i + 3)
            }
            _ => false,
        };
        if matched {
            return true;
        }
    }
    false
}

fn contains_sensitive_phrase(bytes: &[u8]) -> bool {
    // Mirrors:
    // /(?:@|:\/\/|www\.|\b(?:password|passcode|secret|token|api[ _-]?key|verification code)\b|[\w-]{26}|(?:\d[ -]?){6})/iu
    let mut id_run = 0usize;
    for i in 0..bytes.len() {
        let b = bytes[i];
        if b == b'@' {
            return true;
        }
        if (b == b':' && starts_with_ignore_ascii_case(bytes, i, b"://"))
            || (b.eq_ignore_ascii_case(&b'w') && starts_with_ignore_ascii_case(bytes, i, b"www."))
        {
            return true;
        }
        if is_word_byte(b) || b == b'-' {
            id_run += 1;
            if id_run >= 26 {
                return true;
            }
        } else {
            id_run = 0;
        }
        if has_word_boundary_before(bytes, i) {
            let matched = match b.to_ascii_lowercase() {
                b'p' => {
                    (starts_with_ignore_ascii_case(bytes, i, b"password")
                        || starts_with_ignore_ascii_case(bytes, i, b"passcode"))
                        && has_word_boundary_after(bytes, i + 8)
                }
                b's' => {
                    starts_with_ignore_ascii_case(bytes, i, b"secret")
                        && has_word_boundary_after(bytes, i + 6)
                }
                b't' => {
                    starts_with_ignore_ascii_case(bytes, i, b"token")
                        && has_word_boundary_after(bytes, i + 5)
                }
                b'v' => {
                    starts_with_ignore_ascii_case(bytes, i, b"verification code")
                        && has_word_boundary_after(bytes, i + 17)
                }
                b'a' if starts_with_ignore_ascii_case(bytes, i, b"api") => {
                    let mut pos = i + 3;
                    if bytes
                        .get(pos)
                        .is_some_and(|ch| matches!(ch, b' ' | b'_' | b'-'))
                    {
                        pos += 1;
                    }
                    starts_with_ignore_ascii_case(bytes, pos, b"key")
                        && has_word_boundary_after(bytes, pos + 3)
                }
                _ => false,
            };
            if matched {
                return true;
            }
        }
        // (?:\d[ -]?){6}
        if b.is_ascii_digit() {
            let mut pos = i;
            let mut digits = 0usize;
            while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                digits += 1;
                if digits == 6 {
                    return true;
                }
                pos += 1;
                if bytes.get(pos).is_some_and(|ch| matches!(ch, b' ' | b'-')) {
                    pos += 1;
                }
            }
        }
    }
    false
}

/// Sanitizes an untrusted UI Automation control label, returning an empty
/// string when the label is over length, contains control/format characters,
/// or appears to hold credentials, emails, URLs, long tokens, or 6+ digit codes.
///
/// Exact clean-room port of `cleanName` in `opensky/app/controls/map.js`.
pub fn clean_name(name: &str) -> String {
    let mut utf16_len = 0usize;
    for c in name.chars() {
        utf16_len += c.len_utf16();
        if utf16_len > MAX_CONTROL_NAME_LEN || c.is_control() || is_unicode_format_char(c) {
            return String::new();
        }
    }
    let bytes = name.as_bytes();
    if contains_secret_prefix(bytes) || contains_sensitive_phrase(bytes) {
        return String::new();
    }
    let mut out = String::with_capacity(name.len());
    for word in name.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

// ---------------------------------------------------------------------------
// Pure-Rust FIPS 180-4 SHA-256 Identity Tokens
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

fn sha256_compress(h: &mut [u32; 8], chunk: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, word) in w[..16].iter_mut().enumerate() {
        let off = i * 4;
        *word = u32::from_be_bytes([chunk[off], chunk[off + 1], chunk[off + 2], chunk[off + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = hh
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }
    h[0] = h[0].wrapping_add(a);
    h[1] = h[1].wrapping_add(b);
    h[2] = h[2].wrapping_add(c);
    h[3] = h[3].wrapping_add(d);
    h[4] = h[4].wrapping_add(e);
    h[5] = h[5].wrapping_add(f);
    h[6] = h[6].wrapping_add(g);
    h[7] = h[7].wrapping_add(hh);
}

/// Computes the lowercase 64-hex-digit SHA-256 digest of `data` (zero external crates).
pub fn sha256_hex(data: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let (full_chunks, rem) = data.as_chunks::<64>();
    for chunk in full_chunks {
        sha256_compress(&mut h, chunk);
    }
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let final_len = if rem.len() + 9 <= 64 { 64 } else { 128 };
    tail[final_len - 8..final_len].copy_from_slice(&bit_len.to_be_bytes());
    let (tail_chunks, _) = tail[..final_len].as_chunks::<64>();
    for chunk in tail_chunks {
        sha256_compress(&mut h, chunk);
    }

    let mut hex = String::with_capacity(64);
    for word in h {
        for byte in word.to_be_bytes() {
            hex.push(HEX[(byte >> 4) as usize] as char);
            hex.push(HEX[(byte & 0x0f) as usize] as char);
        }
    }
    hex
}

/// Computes an opaque control/element identity token matching
/// `ActiveWindow.Identity(element, prefix)` in `windows-helper.cs`.
pub fn control_identity(prefix: &str, runtime_id: &[i32]) -> Option<String> {
    if runtime_id.is_empty() {
        return None;
    }
    let mut material = String::with_capacity(prefix.len() + 1 + runtime_id.len() * 6);
    material.push_str(prefix);
    material.push(':');
    for (idx, part) in runtime_id.iter().enumerate() {
        if idx > 0 {
            material.push('.');
        }
        use std::fmt::Write;
        let _ = write!(&mut material, "{part}");
    }
    Some(sha256_hex(material.as_bytes()))
}

/// Computes an opaque window identity token matching
/// `owner + ":" + app.StartTime.Ticks + ":" + handle` in `windows-helper.cs`.
pub fn window_identity(
    owner_pid: u32,
    start_time_ticks: i64,
    hwnd: isize,
    runtime_id: &[i32],
) -> Option<String> {
    if runtime_id.is_empty() {
        return None;
    }
    use std::fmt::Write;
    let mut material = String::with_capacity(48 + runtime_id.len() * 6);
    let _ = write!(&mut material, "{owner_pid}:{start_time_ticks}:{hwnd}:");
    for (idx, part) in runtime_id.iter().enumerate() {
        if idx > 0 {
            material.push('.');
        }
        let _ = write!(&mut material, "{part}");
    }
    Some(sha256_hex(material.as_bytes()))
}

// ---------------------------------------------------------------------------
// Geometry, Controls, Snapshots & Focus Types
// ---------------------------------------------------------------------------

/// Integer screen coordinate used for point-bound background display lookups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScreenPoint {
    pub x: i64,
    pub y: i64,
}

impl ScreenPoint {
    /// Returns `true` when both coordinates are within `[-1_000_000, 1_000_000]`.
    pub const fn is_valid(self) -> bool {
        self.x.abs() <= MAX_COORD_INT && self.y.abs() <= MAX_COORD_INT
    }
}

/// Finite bounding box reported by UIA or DWM (mirrors `Place` in `windows-helper.cs`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ControlRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl ControlRect {
    /// Returns a validated box when all fields are finite, within
    /// `±1_000_000`, and at least `1 × 1` pixels (exact port of `Place.From`).
    pub fn from_bounds(x: f64, y: f64, width: f64, height: f64) -> Option<Self> {
        let ok = [x, y, width, height]
            .into_iter()
            .all(|v| v.is_finite() && v.abs() <= MAX_COORD_ABS)
            && width >= 1.0
            && height >= 1.0;
        ok.then_some(Self {
            x,
            y,
            width,
            height,
        })
    }

    /// Constructs a box from `(left, top, right, bottom)` integer window bounds.
    pub fn from_ltrb(left: i32, top: i32, right: i32, bottom: i32) -> Self {
        Self {
            x: f64::from(left),
            y: f64::from(top),
            width: f64::from(right.saturating_sub(left)),
            height: f64::from(bottom.saturating_sub(top)),
        }
    }

    /// Parses a focus rectangle requiring `width > 0` and `height > 0`
    /// (matching `focusData` in `opensky/app/controls/map.js`).
    pub fn from_positive_json(value: &Value) -> Option<Self> {
        let obj = value.as_object()?;
        let x = finite_json_number(obj.get("x")?)?;
        let y = finite_json_number(obj.get("y")?)?;
        let width = finite_json_number(obj.get("width")?)?;
        let height = finite_json_number(obj.get("height")?)?;
        if width <= 0.0 || height <= 0.0 {
            return None;
        }
        Some(Self {
            x,
            y,
            width,
            height,
        })
    }

    /// Returns `true` when `inner` lies completely inside `self`.
    pub fn contains(&self, inner: &ControlRect) -> bool {
        inner.x >= self.x
            && inner.y >= self.y
            && inner.x + inner.width <= self.x + self.width
            && inner.y + inner.height <= self.y + self.height
    }

    /// Exact equality of all four bounds (matching JS `frame[k] === outer[k]`).
    pub fn exact_eq(&self, other: &ControlRect) -> bool {
        self.x == other.x
            && self.y == other.y
            && self.width == other.width
            && self.height == other.height
    }
}

/// Opaque keyboard-focused control metadata (never includes name, role, or value).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FocusField {
    pub id: String,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl FocusField {
    /// Returns the bounding rectangle for this focused control.
    pub const fn rect(&self) -> ControlRect {
        ControlRect {
            x: self.x,
            y: self.y,
            width: self.width,
            height: self.height,
        }
    }
}

/// Validated foreground window and keyboard-focus target returned to callers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FocusInfo {
    pub window: String,
    pub frame: Option<ControlRect>,
    pub field: Option<FocusField>,
}

/// Raw focus payload produced by the helper, including DWM resize-border bounds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawFocusInfo {
    pub window: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame: Option<ControlRect>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub field: Option<FocusField>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outer: Option<ControlRect>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visible: Option<ControlRect>,
}

/// Public sanitized control record (exact port of `item()` / `ControlInfo`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlInfo {
    pub id: String,
    pub name: String,
    pub role: ControlRole,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<bool>,
}

impl ControlInfo {
    /// Validates this control record against all protocol invariants.
    pub fn validated(&self) -> Option<Self> {
        if !is_hex_token(&self.id) {
            return None;
        }
        let cleaned = clean_name(&self.name);
        if cleaned.is_empty() {
            return None;
        }
        let rect = ControlRect::from_bounds(self.x, self.y, self.width, self.height)?;
        Some(Self {
            id: self.id.clone(),
            name: cleaned,
            role: self.role,
            x: rect.x,
            y: rect.y,
            width: rect.width,
            height: rect.height,
            state: self.state,
        })
    }

    /// Computes the integer hit-test center `(floor(x + width/2), floor(y + height/2))`.
    pub fn press_center(&self) -> (i64, i64) {
        (
            (self.x + self.width / 2.0).floor() as i64,
            (self.y + self.height / 2.0).floor() as i64,
        )
    }

    /// Exact comparison across all fields including `state` (mirrors `ControlInfo.Same`).
    pub fn same(&self, other: &ControlInfo) -> bool {
        self.id == other.id
            && self.name == other.name
            && self.role == other.role
            && self.x == other.x
            && self.y == other.y
            && self.width == other.width
            && self.height == other.height
            && self.state == other.state
    }
}

/// Validated snapshot of visible controls in one window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlSnapshot {
    pub window: String,
    pub controls: Vec<ControlInfo>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
}

fn finite_json_number(value: &Value) -> Option<f64> {
    let n = value.as_f64()?;
    (n.is_finite() && n.abs() <= MAX_COORD_ABS).then_some(n)
}

fn safe_json_int(value: &Value) -> Option<i64> {
    // Mirrors JS Number.isSafeInteger(v) && Math.abs(v) <= 1_000_000
    if let Some(i) = value.as_i64() {
        return (i.abs() <= MAX_COORD_INT).then_some(i);
    }
    if let Some(u) = value.as_u64() {
        return (u <= MAX_COORD_INT as u64).then_some(u as i64);
    }
    if let Some(f) = value.as_f64()
        && f.is_finite()
        && f.fract() == 0.0
        && f.abs() <= MAX_COORD_INT as f64
    {
        return Some(f as i64);
    }
    None
}

fn parse_control_with_id(value: &Value) -> Option<(&str, ControlInfo)> {
    let obj = value.as_object()?;
    let id = obj.get("id")?.as_str()?;
    if !is_hex_token(id) {
        return None;
    }
    let role = ControlRole::parse(obj.get("role")?.as_str()?)?;
    let state = match obj.get("state") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(_) => return None,
    };
    let name_raw = obj.get("name")?.as_str()?;
    let name = clean_name(name_raw);
    if name.is_empty() {
        return None;
    }
    let x = finite_json_number(obj.get("x")?)?;
    let y = finite_json_number(obj.get("y")?)?;
    let width = finite_json_number(obj.get("width")?)?;
    let height = finite_json_number(obj.get("height")?)?;
    let rect = ControlRect::from_bounds(x, y, width, height)?;
    Some((
        id,
        ControlInfo {
            id: id.to_owned(),
            name,
            role,
            x: rect.x,
            y: rect.y,
            width: rect.width,
            height: rect.height,
            state,
        },
    ))
}

/// Parses and sanitizes a single untrusted JSON control entry (mirrors `item()`).
pub fn parse_control_value(value: &Value) -> Option<ControlInfo> {
    parse_control_with_id(value).map(|(_, control)| control)
}

/// Parses and validates an untrusted JSON snapshot reply (mirrors `snapshotData()`).
pub fn parse_snapshot_value(value: &Value, named: bool) -> Option<ControlSnapshot> {
    let obj = value.as_object()?;
    let window = obj.get("window")?.as_str()?;
    if !is_hex_token(window) {
        return None;
    }
    let raw_controls = obj.get("controls")?.as_array()?;
    let max_len = if named {
        MAX_NAMED_CONTROLS
    } else {
        MAX_NORMAL_CONTROLS
    };
    if raw_controls.len() > max_len {
        return None;
    }
    let truncated = match obj.get("truncated") {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return None,
    };
    let mut controls = Vec::with_capacity(raw_controls.len());
    let mut seen_ids = HashSet::with_capacity(raw_controls.len());
    for entry in raw_controls {
        if let Some((id, control)) = parse_control_with_id(entry) {
            if !seen_ids.insert(id) {
                return None;
            }
            controls.push(control);
        }
    }
    Some(ControlSnapshot {
        window: window.to_owned(),
        controls,
        truncated,
    })
}

/// Verifies that a helper reply uniquely matches the expected window and control
/// across every field including `state` (mirrors `sameTarget()`).
pub fn same_target(reply: &Value, window: &str, expected: &ControlInfo) -> bool {
    let Some(obj) = reply.as_object() else {
        return false;
    };
    if obj.get("window").and_then(Value::as_str) != Some(window) {
        return false;
    }
    let Some(controls) = obj.get("controls").and_then(Value::as_array) else {
        return false;
    };
    if controls.len() != 1 {
        return false;
    }
    parse_control_value(&controls[0]).is_some_and(|current| current.same(expected))
}

/// Validates opaque keyboard-focus metadata (mirrors `focusData()` in `map.js`).
pub fn focus_data(value: &Value) -> Option<FocusInfo> {
    let obj = value.as_object()?;
    let window = obj.get("window")?.as_str()?;
    if !is_hex_token(window) {
        return None;
    }
    let frame = obj.get("frame").and_then(ControlRect::from_positive_json);
    let field = obj.get("field").and_then(|f| {
        let fobj = f.as_object()?;
        let id = fobj.get("id")?.as_str()?;
        if !is_hex_token(id) {
            return None;
        }
        let rect = ControlRect::from_positive_json(f)?;
        Some(FocusField {
            id: id.to_owned(),
            x: rect.x,
            y: rect.y,
            width: rect.width,
            height: rect.height,
        })
    });
    Some(FocusInfo {
        window: window.to_owned(),
        frame,
        field,
    })
}

/// Validates a Windows focus reply and discards invisible DWM resize borders
/// only when Windows accounts for them on this exact window (mirrors `windowsFocus()`).
pub fn windows_focus(value: &Value) -> Option<FocusInfo> {
    let mut focus = focus_data(value)?;
    let obj = value.as_object()?;
    let (Some(frame), Some(outer_val), Some(visible_val)) =
        (focus.frame, obj.get("outer"), obj.get("visible"))
    else {
        return Some(focus);
    };
    if outer_val.is_null() || visible_val.is_null() {
        return Some(focus);
    }
    let Some(outer) = ControlRect::from_positive_json(outer_val) else {
        return Some(focus);
    };
    if !frame.exact_eq(&outer) {
        return Some(focus);
    }
    let visible = ControlRect::from_positive_json(visible_val);
    let has_raw_field = obj.get("field").is_some_and(|v| !v.is_null());
    if let Some(vis) = visible
        && frame.contains(&vis)
        && (!has_raw_field
            || focus
                .field
                .as_ref()
                .is_some_and(|fld| vis.contains(&fld.rect())))
    {
        focus.frame = Some(vis);
    }
    Some(focus)
}

// ---------------------------------------------------------------------------
// Helper Path & Isolated Spawn Configuration
// ---------------------------------------------------------------------------

/// Resolves the prebuilt `opensky-controls.exe` path using Windows path rules.
///
/// Mirrors `helperPath(arch, folder)` in `opensky/app/controls/windows.js`.
pub fn helper_path(arch: &str, folder: &str) -> String {
    let normalized = folder.replace('/', "\\");
    let parts: Vec<&str> = normalized.split('\\').filter(|p| !p.is_empty()).collect();
    let trimmed_len = parts.len().saturating_sub(2);
    let root_parts = &parts[..trimmed_len];
    let root_name = root_parts.last().copied().unwrap_or("");
    let prefix = if normalized.starts_with("\\\\") {
        "\\\\"
    } else {
        ""
    };
    if root_name.eq_ignore_ascii_case("app.asar") {
        let parent_len = root_parts.len().saturating_sub(1);
        let mut out = format!("{prefix}{}", root_parts[..parent_len].join("\\"));
        if !out.is_empty() && !out.ends_with('\\') {
            out.push('\\');
        }
        out.push_str("controls\\");
        out.push_str(HELPER_FILE);
        out
    } else {
        let mut out = format!("{prefix}{}", root_parts.join("\\"));
        if !out.is_empty() && !out.ends_with('\\') {
            out.push('\\');
        }
        out.push_str("vendor\\controls\\win-");
        out.push_str(arch);
        out.push('\\');
        out.push_str(HELPER_FILE);
        out
    }
}

/// Sanitized subprocess launch specification for `opensky-controls.exe`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HelperSpawnSpec {
    pub program: String,
    pub args: Vec<String>,
    pub cwd: String,
    pub env: Vec<(String, String)>,
    pub windows_hide: bool,
    pub shell: bool,
}

/// Builds an isolated spawn specification keeping provider keys and `PATH` out.
pub fn build_helper_spawn_spec(
    arch: &str,
    folder: &str,
    system_root: Option<&str>,
) -> HelperSpawnSpec {
    let root = system_root
        .filter(|s| !s.is_empty())
        .unwrap_or("C:\\Windows");
    let root_trimmed = root.trim_end_matches(['\\', '/']);
    let mut env = vec![
        ("SystemRoot".to_owned(), root.to_owned()),
        ("WINDIR".to_owned(), root.to_owned()),
    ];
    env.sort_by(|a, b| a.0.cmp(&b.0));
    HelperSpawnSpec {
        program: helper_path(arch, folder),
        args: Vec::new(),
        cwd: format!("{root_trimmed}\\System32"),
        env,
        windows_hide: true,
        shell: false,
    }
}

/// Returns `true` when an OS/Node error code indicates launch denial.
pub fn is_permission_denied_code(code: &str) -> bool {
    matches!(code, "EACCES" | "EPERM")
}

// ---------------------------------------------------------------------------
// Wire Protocol Types
// ---------------------------------------------------------------------------

/// JSON request line sent from the host to `opensky-controls.exe`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HelperRequest {
    #[serde(rename = "self", skip_serializing_if = "Option::is_none")]
    pub self_pid: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub named: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub at: Option<ScreenPoint>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub press: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub follow: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<u64>,
}

/// Reply emitted by a persistent (`follow: true`) helper session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HelperKeyReply {
    pub id: u64,
    pub focus: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view: Option<Value>,
}

/// Reply emitted by a one-shot helper after probing or walking a window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnceViewReply {
    pub window: String,
    pub controls: Vec<ControlInfo>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
    #[serde(
        rename = "pointerOnly",
        default,
        skip_serializing_if = "std::ops::Not::not"
    )]
    pub pointer_only: bool,
}

/// Outcome of a control match verification (`matches`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchOutcome {
    /// Target window, control metadata, and state matched identically.
    Matched,
    /// Target changed, disappeared, was denied, or was cancelled.
    Mismatch,
    /// Helper did not finish starting before the deadline; control state unknown.
    Late,
}

/// Outcome of a UIA button press (`press`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PressOutcome {
    /// App accepted `Invoke()` and returned `true` within the deadline.
    Pressed,
    /// `"pressing"` was emitted, so the app likely received the click even though
    /// its handler did not return before patience expired (e.g., opened a dialog).
    Sent,
    /// Matching button exposes no `InvokePattern` and requires pointer input.
    PointerOnly,
    /// Helper did not start or lacked enough remaining budget before `"invoke"`.
    Unsent,
    /// Verification failed, takeover check aborted, or invocation failed/uncertain.
    Failed,
}

// ---------------------------------------------------------------------------
// Cancellation Token & Shared Startup Circuit Breaker
// ---------------------------------------------------------------------------

#[derive(Default)]
struct AbortInner {
    aborted: AtomicBool,
    notify: Notify,
}

/// Cooperative cancellation signal analogous to JS `AbortSignal`.
#[derive(Clone, Default)]
pub struct AbortSignal {
    inner: Arc<AbortInner>,
}

impl AbortSignal {
    /// Creates an already-aborted signal.
    pub fn aborted() -> Self {
        let signal = Self::default();
        signal.inner.aborted.store(true, Ordering::Release);
        signal
    }

    /// Returns `true` if cancellation has been triggered.
    pub fn is_aborted(&self) -> bool {
        self.inner.aborted.load(Ordering::Acquire)
    }

    /// Waits asynchronously until cancellation occurs.
    pub async fn cancelled(&self) {
        loop {
            let notified = self.inner.notify.notified();
            if self.is_aborted() {
                return;
            }
            notified.await;
        }
    }
}

/// Controller paired with an [`AbortSignal`].
#[derive(Clone, Default)]
pub struct AbortController {
    signal: AbortSignal,
}

impl AbortController {
    /// Creates a new un-aborted controller.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a cloneable signal linked to this controller.
    pub fn signal(&self) -> AbortSignal {
        self.signal.clone()
    }

    /// Triggers cancellation and wakes all waiting tasks.
    pub fn abort(&self) {
        self.signal.inner.aborted.store(true, Ordering::Release);
        self.signal.inner.notify.notify_waiters();
    }
}

/// Shared early-failure counter across one-shot, focus, and named-search helpers.
#[derive(Debug, Clone, Default)]
pub struct StartupHealth {
    failures: Arc<Mutex<u32>>,
}

impl StartupHealth {
    /// Creates a healthy startup counter with `0` failures.
    pub fn new() -> Self {
        Self::default()
    }

    /// Current consecutive early failure count.
    pub fn failures(&self) -> u32 {
        *self.failures.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Returns `true` when the failure limit has been reached.
    pub fn is_exhausted(&self) -> bool {
        self.failures() >= MAX_STARTUP_FAILURES
    }

    /// Increments the consecutive early failure count by one.
    pub fn record_failure(&self) {
        let mut guard = self.failures.lock().unwrap_or_else(|e| e.into_inner());
        *guard = guard.saturating_add(1);
    }

    /// Resets the failure count after a helper successfully becomes ready.
    pub fn record_ready(&self) {
        let mut guard = self.failures.lock().unwrap_or_else(|e| e.into_inner());
        *guard = 0;
    }
}

// ---------------------------------------------------------------------------
// Helper Process Transport Abstraction
// ---------------------------------------------------------------------------

/// Error categories reported by a helper child process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HelperErrorKind {
    /// Launch was denied (`EACCES` / `EPERM`); must never fall back to pointer.
    PermissionDenied,
    /// Process failed to spawn for another reason.
    SpawnFailed(String),
    /// Stdin or stdout pipe broke.
    PipeClosed,
}

impl HelperErrorKind {
    /// Returns `true` for permission-denied errors.
    pub const fn is_permission_denied(&self) -> bool {
        matches!(self, Self::PermissionDenied)
    }
}

/// Events emitted from a helper child process back to the adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HelperEvent {
    /// Raw stdout bytes (may split multi-byte UTF-8 sequences across chunks).
    Stdout(Vec<u8>),
    /// Child process exited with an optional exit status code.
    Close(Option<i32>),
    /// Launch or pipe error occurred.
    Error(HelperErrorKind),
}

/// Handle to a running helper child process (real OS process or test fake).
pub trait HelperChild: Send + Sync + 'static {
    /// Writes a single UTF-8 line (already newline-terminated) to stdin.
    fn write_line(&self, line: &str) -> Result<(), HelperErrorKind>;
    /// Closes stdin after writing any final line.
    fn end_stdin(&self);
    /// Requests immediate termination of the child process.
    fn kill(&self);
}

/// Spawned child paired with its async event channel.
pub struct SpawnedHelper {
    pub child: Arc<dyn HelperChild>,
    pub events: mpsc::UnboundedReceiver<HelperEvent>,
}

/// Factory creating helper subprocesses from a sanitized [`HelperSpawnSpec`].
pub trait HelperLauncher: Send + Sync + 'static {
    fn launch(&self, spec: &HelperSpawnSpec) -> Result<SpawnedHelper, HelperErrorKind>;
}

/// Production launcher spawning `opensky-controls.exe` with strict env isolation.
#[cfg(windows)]
pub struct RealHelperLauncher;

#[cfg(windows)]
impl HelperLauncher for RealHelperLauncher {
    fn launch(&self, spec: &HelperSpawnSpec) -> Result<SpawnedHelper, HelperErrorKind> {
        use std::os::windows::process::CommandExt;
        use std::process::Stdio;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        const CREATE_NO_WINDOW: u32 = 0x0800_0000;

        let mut cmd = tokio::process::Command::new(&spec.program);
        cmd.args(&spec.args)
            .current_dir(&spec.cwd)
            .env_clear()
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        for (k, v) in &spec.env {
            cmd.env(k, v);
        }
        if spec.windows_hide {
            cmd.as_std_mut().creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd.spawn().map_err(|err| {
            if err.kind() == std::io::ErrorKind::PermissionDenied {
                HelperErrorKind::PermissionDenied
            } else {
                HelperErrorKind::SpawnFailed("helper spawn failed".to_owned())
            }
        })?;

        let (stdin_tx, mut stdin_rx) = mpsc::unbounded_channel::<Option<String>>();
        let (event_tx, event_rx) = mpsc::unbounded_channel::<HelperEvent>();
        let killed = Arc::new(AtomicBool::new(false));
        let (kill_tx, mut kill_rx) = oneshot::channel::<()>();

        if let Some(mut stdin) = child.stdin.take() {
            let err_tx = event_tx.clone();
            tokio::spawn(async move {
                while let Some(msg) = stdin_rx.recv().await {
                    match msg {
                        Some(line) => {
                            if stdin.write_all(line.as_bytes()).await.is_err()
                                || stdin.flush().await.is_err()
                            {
                                let _ =
                                    err_tx.send(HelperEvent::Error(HelperErrorKind::PipeClosed));
                                break;
                            }
                        }
                        None => {
                            let _ = stdin.shutdown().await;
                            break;
                        }
                    }
                }
            });
        }

        if let Some(mut stdout) = child.stdout.take() {
            let out_tx = event_tx.clone();
            tokio::spawn(async move {
                let mut buf = [0u8; 8192];
                loop {
                    match stdout.read(&mut buf).await {
                        Ok(0) => break,
                        Ok(n) => {
                            if out_tx.send(HelperEvent::Stdout(buf[..n].to_vec())).is_err() {
                                break;
                            }
                        }
                        Err(_) => {
                            let _ = out_tx.send(HelperEvent::Error(HelperErrorKind::PipeClosed));
                            break;
                        }
                    }
                }
            });
        }

        let killed_flag = killed.clone();
        tokio::spawn(async move {
            tokio::select! {
                status = child.wait() => {
                    let code = status.ok().and_then(|s| s.code());
                    let _ = event_tx.send(HelperEvent::Close(code));
                }
                _ = &mut kill_rx => {
                    killed_flag.store(true, Ordering::Release);
                    let _ = child.kill().await;
                    let code = child.wait().await.ok().and_then(|s| s.code());
                    let _ = event_tx.send(HelperEvent::Close(code));
                }
            }
        });

        struct RealChildHandle {
            stdin_tx: mpsc::UnboundedSender<Option<String>>,
            kill_tx: Mutex<Option<oneshot::Sender<()>>>,
        }

        impl HelperChild for RealChildHandle {
            fn write_line(&self, line: &str) -> Result<(), HelperErrorKind> {
                self.stdin_tx
                    .send(Some(line.to_owned()))
                    .map_err(|_| HelperErrorKind::PipeClosed)
            }

            fn end_stdin(&self) {
                let _ = self.stdin_tx.send(None);
            }

            fn kill(&self) {
                if let Some(tx) = self
                    .kill_tx
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                {
                    let _ = tx.send(());
                }
            }
        }

        Ok(SpawnedHelper {
            child: Arc::new(RealChildHandle {
                stdin_tx,
                kill_tx: Mutex::new(Some(kill_tx)),
            }),
            events: event_rx,
        })
    }
}

// ---------------------------------------------------------------------------
// Byte-Buffered Line Reader (handles mid-UTF-8 chunk splits)
// ---------------------------------------------------------------------------

fn strip_cr(line: &[u8]) -> &[u8] {
    line.strip_suffix(b"\r").unwrap_or(line)
}

fn is_marker_line(line: &[u8], expected: &str) -> bool {
    strip_cr(line) == expected.as_bytes()
}

// ---------------------------------------------------------------------------
// Persistent Read-Only Helper (`WindowsKeysReader`, port of `createKeys`)
// ---------------------------------------------------------------------------

/// Configuration for [`WindowsKeysReader`].
#[derive(Debug, Clone)]
pub struct KeysConfig {
    pub self_pid: u32,
    pub spawn_spec: HelperSpawnSpec,
    pub idle_timeout: Duration,
    pub ready_timeout: Duration,
    pub startup_timeout: Duration,
    pub warm_timeout: Duration,
    pub startup_health: StartupHealth,
}

impl KeysConfig {
    /// Creates a default configuration using OpenSky production timings.
    pub fn new(self_pid: u32, spawn_spec: HelperSpawnSpec) -> Self {
        Self {
            self_pid,
            spawn_spec,
            idle_timeout: Duration::from_millis(DEFAULT_KEYS_IDLE_MS),
            ready_timeout: Duration::from_millis(KEYS_READY_TIMEOUT_MS),
            startup_timeout: Duration::from_millis(KEYS_STARTUP_TIMEOUT_MS),
            warm_timeout: Duration::from_millis(WARM_TIMEOUT_MS),
            startup_health: StartupHealth::new(),
        }
    }
}

struct ActiveKeysSession {
    child: Arc<dyn HelperChild>,
    ready: AtomicBool,
    named: AtomicBool,
    closed: AtomicBool,
    idle_gen: AtomicU64,
    waiting: Mutex<HashMap<u64, oneshot::Sender<Option<Value>>>>,
    kill_on_close: AtomicBool,
}

impl ActiveKeysSession {
    fn resolve_waiter(&self, id: u64, value: Option<Value>) {
        if let Some(tx) = self
            .waiting
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&id)
        {
            let _ = tx.send(value);
        }
    }

    fn resolve_all_none(&self) {
        let mut map = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        for (_, tx) in map.drain() {
            let _ = tx.send(None);
        }
    }
}

struct KeysState {
    session: Option<Arc<ActiveKeysSession>>,
    next_id: u64,
}

/// Persistent read-only helper staying ready across focus checks, probes, and
/// named window walks (clean-room port of `createKeys`).
#[derive(Clone)]
pub struct WindowsKeysReader {
    launcher: Arc<dyn HelperLauncher>,
    config: Arc<KeysConfig>,
    state: Arc<Mutex<KeysState>>,
}

impl WindowsKeysReader {
    /// Creates a new persistent reader using the given launcher and config.
    pub fn new(launcher: Arc<dyn HelperLauncher>, config: KeysConfig) -> Self {
        Self {
            launcher,
            config: Arc::new(config),
            state: Arc::new(Mutex::new(KeysState {
                session: None,
                next_id: 0,
            })),
        }
    }

    /// Returns `true` when a helper session is currently alive and ready.
    pub fn is_ready(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .session
            .as_ref()
            .is_some_and(|s| s.ready.load(Ordering::Acquire) && !s.closed.load(Ordering::Acquire))
    }

    fn close_session(&self, target: Option<&Arc<ActiveKeysSession>>) {
        let evicted = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            match (guard.session.as_ref(), target) {
                (Some(cur), Some(tgt)) if Arc::ptr_eq(cur, tgt) => guard.session.take(),
                (Some(_), None) => guard.session.take(),
                _ => None,
            }
        };
        if let Some(session) = evicted
            && !session.closed.swap(true, Ordering::AcqRel)
        {
            session.resolve_all_none();
            if session.kill_on_close.load(Ordering::Acquire) {
                session.child.kill();
            }
        }
    }

    fn fail_and_close(&self, session: &Arc<ActiveKeysSession>) {
        let is_current = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .session
                .as_ref()
                .is_some_and(|cur| Arc::ptr_eq(cur, session))
        };
        if is_current && !session.ready.load(Ordering::Acquire) {
            self.config.startup_health.record_failure();
        }
        self.close_session(Some(session));
    }

    fn schedule_idle(&self, session: Arc<ActiveKeysSession>) {
        let idle_seq = session.idle_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let reader = self.clone();
        let delay = self.config.idle_timeout;
        tokio::spawn(async move {
            tokio::time::sleep(delay).await;
            if !session.closed.load(Ordering::Acquire)
                && session.idle_gen.load(Ordering::Acquire) == idle_seq
            {
                reader.close_session(Some(&session));
            }
        });
    }

    fn open_or_get(&self) -> Option<Arc<ActiveKeysSession>> {
        {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(session) = guard.session.as_ref()
                && !session.closed.load(Ordering::Acquire)
            {
                return Some(session.clone());
            }
        }
        if self.config.startup_health.is_exhausted() {
            return None;
        }
        let spawned = match self.launcher.launch(&self.config.spawn_spec) {
            Ok(s) => s,
            Err(_) => {
                self.config.startup_health.record_failure();
                return None;
            }
        };
        let session = Arc::new(ActiveKeysSession {
            child: spawned.child,
            ready: AtomicBool::new(false),
            named: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            idle_gen: AtomicU64::new(0),
            waiting: Mutex::new(HashMap::new()),
            kill_on_close: AtomicBool::new(true),
        });
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = guard.session.as_ref()
                && !existing.closed.load(Ordering::Acquire)
            {
                session.child.kill();
                return Some(existing.clone());
            }
            guard.session = Some(session.clone());
        }

        let reader = self.clone();
        let session_bg = session.clone();
        let mut events = spawned.events;
        tokio::spawn(async move {
            let mut buffer = Vec::<u8>::new();
            while let Some(event) = events.recv().await {
                if session_bg.closed.load(Ordering::Acquire) {
                    return;
                }
                match event {
                    HelperEvent::Stdout(chunk) => {
                        buffer.extend_from_slice(&chunk);
                        let limit = if session_bg.named.load(Ordering::Acquire) {
                            MAX_NAMED_REPLY_BYTES
                        } else {
                            MAX_KEYS_REPLY_BYTES
                        };
                        let mut consumed = 0usize;
                        while let Some(rel_pos) =
                            buffer[consumed..].iter().position(|&b| b == b'\n')
                        {
                            let line = strip_cr(&buffer[consumed..consumed + rel_pos]);
                            consumed += rel_pos + 1;
                            if line.len() > limit {
                                reader.fail_and_close(&session_bg);
                                return;
                            }
                            let Ok(text) = std::str::from_utf8(line) else {
                                reader.fail_and_close(&session_bg);
                                return;
                            };
                            let Ok(reply) = serde_json::from_str::<Value>(text) else {
                                reader.fail_and_close(&session_bg);
                                return;
                            };
                            let Some(id) = reply.get("id").and_then(Value::as_u64) else {
                                continue;
                            };
                            let waiter = session_bg
                                .waiting
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .remove(&id);
                            if let Some(tx) = waiter {
                                if !session_bg.ready.swap(true, Ordering::AcqRel) {
                                    reader.config.startup_health.record_ready();
                                }
                                let _ = tx.send(Some(reply));
                            }
                        }
                        if consumed > 0 {
                            if consumed == buffer.len() {
                                buffer.clear();
                            } else {
                                buffer.drain(..consumed);
                            }
                        }
                        if buffer.len() > limit {
                            reader.fail_and_close(&session_bg);
                            return;
                        }
                    }
                    HelperEvent::Error(_) => {
                        reader.fail_and_close(&session_bg);
                        return;
                    }
                    HelperEvent::Close(_) => {
                        session_bg.kill_on_close.store(false, Ordering::Release);
                        reader.fail_and_close(&session_bg);
                        return;
                    }
                }
            }
            reader.fail_and_close(&session_bg);
        });

        Some(session)
    }

    async fn ask(&self, mut request: HelperRequest, signal: Option<AbortSignal>) -> Option<Value> {
        if signal.as_ref().is_some_and(AbortSignal::is_aborted) {
            return None;
        }
        let has_session = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .session
            .is_some();
        if !has_session && self.config.startup_health.is_exhausted() {
            return None;
        }
        let session = self.open_or_get()?;
        let is_named = request.named == Some(true);
        session.named.store(is_named, Ordering::Release);

        let id = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.next_id = guard.next_id.saturating_add(1);
            guard.next_id
        };
        request.follow = Some(true);
        request.id = Some(id);

        let (tx, mut rx) = oneshot::channel();
        session
            .waiting
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, tx);

        self.schedule_idle(session.clone());

        let timeout = if session.ready.load(Ordering::Acquire) {
            self.config.ready_timeout
        } else {
            self.config.startup_timeout
        };

        let Ok(mut line) = serde_json::to_string(&request) else {
            session.resolve_waiter(id, None);
            return None;
        };
        line.push('\n');
        if session.child.write_line(&line).is_err() {
            self.fail_and_close(&session);
            return None;
        }

        let sleep = tokio::time::sleep(timeout);
        tokio::pin!(sleep);
        tokio::select! {
            res = &mut rx => res.ok().flatten(),
            _ = &mut sleep => {
                self.fail_and_close(&session);
                None
            }
            _ = async {
                if let Some(sig) = &signal {
                    sig.cancelled().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {
                if is_named {
                    // A partially read named map is unusable; stop the walk immediately.
                    self.close_session(Some(&session));
                } else {
                    session
                        .waiting
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&id);
                }
                None
            }
        }
    }

    /// Warms up the helper with an empty `{ follow: true, id }` handshake that
    /// never inspects any window.
    pub async fn warm(&self, signal: Option<AbortSignal>) -> bool {
        if self.is_ready() {
            return true;
        }
        let Some(sig) = signal else {
            return self.ask(HelperRequest::default(), None).await.is_some();
        };
        if sig.is_aborted() {
            return false;
        }
        tokio::select! {
            res = self.ask(HelperRequest::default(), Some(sig.clone())) => res.is_some(),
            _ = tokio::time::sleep(self.config.warm_timeout) => false,
        }
    }

    /// Reads the currently focused window/field if the reader is already ready.
    /// Otherwise triggers warmup asynchronously and returns `None` immediately.
    pub async fn focus(&self, signal: Option<AbortSignal>) -> Option<FocusInfo> {
        if self.is_ready() {
            let reply = self
                .ask(
                    HelperRequest {
                        self_pid: Some(self.config.self_pid),
                        ..Default::default()
                    },
                    signal,
                )
                .await?;
            return reply.get("focus").and_then(windows_focus);
        }
        let has_session = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .session
            .is_some();
        if !has_session && !signal.as_ref().is_some_and(AbortSignal::is_aborted) {
            let reader = self.clone();
            tokio::spawn(async move {
                let _ = reader.warm(None).await;
            });
        }
        None
    }

    /// Performs a fresh named-control walk (`named: true`) on the persistent helper.
    pub async fn snapshot(&self, signal: Option<AbortSignal>) -> Option<ControlSnapshot> {
        let reply = self
            .ask(
                HelperRequest {
                    self_pid: Some(self.config.self_pid),
                    named: Some(true),
                    ..Default::default()
                },
                signal.clone(),
            )
            .await?;
        if signal.as_ref().is_some_and(AbortSignal::is_aborted) {
            return None;
        }
        reply
            .get("view")
            .and_then(|v| parse_snapshot_value(v, true))
    }

    /// Probes a single control strictly through an already-ready reader.
    /// Returns `None` without spawning if the reader is not ready.
    pub async fn probe(
        &self,
        request: HelperRequest,
        signal: Option<AbortSignal>,
    ) -> Option<Value> {
        if !self.is_ready() {
            return None;
        }
        let mut reply = self.ask(request, signal).await?;
        reply.as_object_mut()?.remove("view")
    }

    /// Releases the helper unless `keep_warm` is `true`.
    pub fn close(&self, keep_warm: bool) {
        if !keep_warm {
            self.close_session(None);
        }
    }

    /// Forcefully shuts down the helper immediately.
    pub fn dispose(&self) {
        self.close_session(None);
    }
}

// ---------------------------------------------------------------------------
// One-Shot Control Adapter (`WindowsControlAdapter`, port of `createAdapter`)
// ---------------------------------------------------------------------------

/// Async pre-invoke takeover check callback.
pub type TakeoverCheck =
    Arc<dyn Fn() -> Pin<Box<dyn Future<Output = bool> + Send>> + Send + Sync + 'static>;

/// Configuration for [`WindowsControlAdapter`].
#[derive(Clone)]
pub struct AdapterConfig {
    pub self_pid: u32,
    pub spawn_spec: HelperSpawnSpec,
    pub timeout: Duration,
    pub patience: Duration,
    pub stuck_after_ready: Duration,
    pub min_press_remaining: Duration,
    pub post_sent_kill_delay: Duration,
    pub reader: Option<WindowsKeysReader>,
    pub names: Option<WindowsKeysReader>,
    pub startup_health: StartupHealth,
}

impl AdapterConfig {
    /// Creates a default configuration using OpenSky production timings.
    pub fn new(self_pid: u32, spawn_spec: HelperSpawnSpec) -> Self {
        Self {
            self_pid,
            spawn_spec,
            timeout: Duration::from_millis(DEFAULT_TIMEOUT_MS),
            patience: Duration::from_millis(PRESS_PATIENCE_MS),
            stuck_after_ready: Duration::from_millis(STUCK_AFTER_READY_MS),
            min_press_remaining: Duration::from_millis(MIN_PRESS_REMAINING_MS),
            post_sent_kill_delay: Duration::from_millis(POST_SENT_KILL_DELAY_MS),
            reader: None,
            names: None,
            startup_health: StartupHealth::new(),
        }
    }
}

/// Options for [`WindowsControlAdapter::snapshot`].
#[derive(Clone, Default)]
pub struct SnapshotOptions {
    pub named: bool,
    pub at: Option<ScreenPoint>,
    pub signal: Option<AbortSignal>,
}

/// Options for [`WindowsControlAdapter::matches`] and [`WindowsControlAdapter::press`].
#[derive(Clone)]
pub struct TargetOptions {
    pub window: String,
    pub control: ControlInfo,
    pub at: Option<ScreenPoint>,
    pub signal: Option<AbortSignal>,
    pub check: Option<TakeoverCheck>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OpKind {
    Snapshot,
    Matches,
    Press,
}

#[derive(Debug)]
enum OpResult {
    Snapshot(Option<ControlSnapshot>),
    Match(MatchOutcome),
    Press(PressOutcome),
}

impl OpResult {
    fn failure(kind: OpKind) -> Self {
        match kind {
            OpKind::Snapshot => Self::Snapshot(None),
            OpKind::Matches => Self::Match(MatchOutcome::Mismatch),
            OpKind::Press => Self::Press(PressOutcome::Failed),
        }
    }

    fn unknown(kind: OpKind) -> Self {
        match kind {
            OpKind::Snapshot => Self::Snapshot(None),
            OpKind::Matches => Self::Match(MatchOutcome::Late),
            OpKind::Press => Self::Press(PressOutcome::Unsent),
        }
    }
}

/// Out-of-process Windows UI Automation control adapter (clean-room port of
/// `createAdapter` in `opensky/app/controls/windows.js`).
#[derive(Clone)]
pub struct WindowsControlAdapter {
    launcher: Arc<dyn HelperLauncher>,
    config: Arc<AdapterConfig>,
}

impl WindowsControlAdapter {
    /// Creates a new one-shot adapter backed by the provided launcher and config.
    pub fn new(launcher: Arc<dyn HelperLauncher>, config: AdapterConfig) -> Self {
        Self {
            launcher,
            config: Arc::new(config),
        }
    }

    /// Disposes the optional persistent named-search helper.
    pub fn close(&self) {
        if let Some(names) = &self.config.names {
            names.dispose();
        }
    }

    /// Captures a sanitized snapshot of visible controls in the foreground window
    /// (or the window on the display containing `options.at`).
    pub async fn snapshot(&self, options: SnapshotOptions) -> Option<ControlSnapshot> {
        match self
            .run_op(
                OpKind::Snapshot,
                options.named,
                options.at,
                options.signal,
                None,
                None,
            )
            .await
        {
            OpResult::Snapshot(s) => s,
            _ => None,
        }
    }

    /// Verifies that the target control still matches every recorded field including `state`.
    pub async fn matches(&self, options: TargetOptions) -> MatchOutcome {
        match self
            .run_op(
                OpKind::Matches,
                false,
                options.at,
                options.signal,
                Some((options.window, options.control)),
                options.check,
            )
            .await
        {
            OpResult::Match(m) => m,
            _ => MatchOutcome::Mismatch,
        }
    }

    /// Verifies and invokes a button control via UIA `InvokePattern`, never
    /// pressing non-buttons, `pointerOnly` buttons, or retrying uncertain clicks.
    pub async fn press(&self, options: TargetOptions) -> PressOutcome {
        match self
            .run_op(
                OpKind::Press,
                false,
                options.at,
                options.signal,
                Some((options.window, options.control)),
                options.check,
            )
            .await
        {
            OpResult::Press(p) => p,
            _ => PressOutcome::Failed,
        }
    }

    async fn run_op(
        &self,
        kind: OpKind,
        named: bool,
        at: Option<ScreenPoint>,
        signal: Option<AbortSignal>,
        target: Option<(String, ControlInfo)>,
        check: Option<TakeoverCheck>,
    ) -> OpResult {
        if signal.as_ref().is_some_and(AbortSignal::is_aborted)
            || self.config.startup_health.is_exhausted()
        {
            return OpResult::failure(kind);
        }

        let mut request = HelperRequest {
            self_pid: Some(self.config.self_pid),
            ..Default::default()
        };

        if kind == OpKind::Snapshot && named {
            // Keep long local walks off the keyboard helper. A separate display
            // still requires its own point-bound one-shot lookup.
            if let Some(names) = &self.config.names
                && at.is_none()
            {
                return OpResult::Snapshot(names.snapshot(signal).await);
            }
            request.named = Some(true);
        }

        if let Some(point) = at {
            if !point.is_valid() {
                return OpResult::failure(kind);
            }
            request.at = Some(point);
        }

        let mut expected: Option<(String, ControlInfo)> = None;
        if kind != OpKind::Snapshot {
            let Some((window, control)) = target else {
                return OpResult::failure(kind);
            };
            let Some(valid_control) = control.validated() else {
                return OpResult::failure(kind);
            };
            if !is_hex_token(&window)
                || (kind == OpKind::Press && valid_control.role != ControlRole::Button)
            {
                return OpResult::failure(kind);
            }
            let (cx, cy) = valid_control.press_center();
            request.window = Some(window.clone());
            request.x = Some(cx);
            request.y = Some(cy);

            if kind == OpKind::Matches
                && at.is_none()
                && let Some(reader) = &self.config.reader
                && reader.is_ready()
            {
                let reply = reader.probe(request, signal.clone()).await;
                if signal.as_ref().is_some_and(AbortSignal::is_aborted) {
                    return OpResult::Match(MatchOutcome::Mismatch);
                }
                let matched = reply.is_some_and(|v| same_target(&v, &window, &valid_control));
                return OpResult::Match(if matched {
                    MatchOutcome::Matched
                } else {
                    MatchOutcome::Mismatch
                });
            }

            request.press = Some(kind == OpKind::Press);
            expected = Some((window, valid_control));
        }

        let deadline = Instant::now() + self.config.timeout;
        let spawned = match self.launcher.launch(&self.config.spawn_spec) {
            Ok(s) => s,
            Err(err) => {
                if !signal.as_ref().is_some_and(AbortSignal::is_aborted) {
                    self.config.startup_health.record_failure();
                }
                if err.is_permission_denied() {
                    return OpResult::failure(kind);
                }
                return OpResult::unknown(kind);
            }
        };

        let child = spawned.child;
        let mut events = spawned.events;

        let Ok(mut req_line) = serde_json::to_string(&request) else {
            child.kill();
            self.config.startup_health.record_failure();
            return OpResult::failure(kind);
        };
        req_line.push('\n');
        if child.write_line(&req_line).is_err() {
            child.kill();
            if !signal.as_ref().is_some_and(AbortSignal::is_aborted) {
                self.config.startup_health.record_failure();
            }
            return OpResult::failure(kind);
        }
        if kind != OpKind::Press {
            child.end_stdin();
        }

        let buffer_limit = if named {
            MAX_NAMED_REPLY_BYTES
        } else {
            MAX_NORMAL_REPLY_BYTES
        };

        let mut buffer = Vec::<u8>::new();
        let mut ready = false;
        let mut ready_deadline: Option<Instant> = None;
        let mut confirmed = false;
        let mut handed = false;
        let mut patience_deadline: Option<Instant> = None;
        let mut result: Option<OpResult> = None;

        let finish = |val: OpResult, failed: bool, is_ready: bool, child: &Arc<dyn HelperChild>| {
            if failed && !is_ready && !signal.as_ref().is_some_and(AbortSignal::is_aborted) {
                self.config.startup_health.record_failure();
            }
            if matches!(val, OpResult::Press(PressOutcome::Sent)) {
                let child_late = child.clone();
                let delay = self.config.post_sent_kill_delay;
                tokio::spawn(async move {
                    tokio::time::sleep(delay).await;
                    child_late.kill();
                });
            } else {
                child.kill();
            }
            val
        };

        loop {
            let now = Instant::now();
            let mut next_wake = deadline;
            if let Some(pd) = patience_deadline
                && pd < next_wake
            {
                next_wake = pd;
            }
            let wait_dur = next_wake.saturating_duration_since(now);

            tokio::select! {
                _ = async {
                    if let Some(sig) = &signal {
                        sig.cancelled().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => {
                    return finish(OpResult::failure(kind), false, ready, &child);
                }
                _ = tokio::time::sleep(wait_dur) => {
                    if let Some(pd) = patience_deadline && Instant::now() >= pd {
                        return finish(OpResult::Press(PressOutcome::Sent), false, ready, &child);
                    }
                    if handed {
                        return finish(OpResult::Press(PressOutcome::Sent), false, ready, &child);
                    }
                    let stuck = ready_deadline.is_some_and(|rd| Instant::now() >= rd);
                    let outcome = if confirmed || stuck {
                        OpResult::failure(kind)
                    } else {
                        OpResult::unknown(kind)
                    };
                    return finish(outcome, false, ready, &child);
                }
                maybe_event = events.recv() => {
                    let Some(event) = maybe_event else {
                        return finish(OpResult::failure(kind), true, ready, &child);
                    };
                    match event {
                        HelperEvent::Error(err) => {
                            if err.is_permission_denied() {
                                return finish(OpResult::failure(kind), true, ready, &child);
                            }
                            if handed {
                                return finish(OpResult::Press(PressOutcome::Sent), false, ready, &child);
                            }
                            let stuck = ready_deadline.is_some_and(|rd| Instant::now() >= rd);
                            let val = if err == HelperErrorKind::PipeClosed || confirmed || stuck {
                                OpResult::failure(kind)
                            } else {
                                OpResult::unknown(kind)
                            };
                            return finish(val, true, ready, &child);
                        }
                        HelperEvent::Close(code) => {
                            if code != Some(0) || result.is_none() || !buffer.is_empty() {
                                return finish(OpResult::failure(kind), true, ready, &child);
                            }
                            if signal.as_ref().is_some_and(AbortSignal::is_aborted) {
                                return finish(OpResult::failure(kind), false, ready, &child);
                            }
                            return finish(result.take().unwrap_or_else(|| OpResult::failure(kind)), false, ready, &child);
                        }
                        HelperEvent::Stdout(chunk) => {
                            buffer.extend_from_slice(&chunk);
                            if buffer.len() > buffer_limit || result.is_some() {
                                return finish(OpResult::failure(kind), false, ready, &child);
                            }

                            let mut consumed = 0usize;
                            while let Some(rel_pos) =
                                buffer[consumed..].iter().position(|&b| b == b'\n')
                            {
                                let raw_line = &buffer[consumed..consumed + rel_pos];
                                consumed += rel_pos + 1;
                                if !ready && is_marker_line(raw_line, "\"ready\"") {
                                    ready = true;
                                    ready_deadline =
                                        Some(Instant::now() + self.config.stuck_after_ready);
                                    self.config.startup_health.record_ready();
                                    continue;
                                }
                                if confirmed && !handed && is_marker_line(raw_line, "\"pressing\"")
                                {
                                    handed = true;
                                    patience_deadline = Some(Instant::now() + self.config.patience);
                                    continue;
                                }
                                let Ok(text) = std::str::from_utf8(strip_cr(raw_line)) else {
                                    return finish(OpResult::failure(kind), false, ready, &child);
                                };
                                let Ok(reply) = serde_json::from_str::<Value>(text) else {
                                    return finish(OpResult::failure(kind), false, ready, &child);
                                };

                                if kind == OpKind::Snapshot {
                                    result = Some(OpResult::Snapshot(parse_snapshot_value(&reply, named)));
                                    continue;
                                }
                                if confirmed {
                                    result = Some(OpResult::Press(if reply == Value::Bool(true) {
                                        PressOutcome::Pressed
                                    } else {
                                        PressOutcome::Failed
                                    }));
                                    continue;
                                }
                                let Some((ref window, ref exp)) = expected else {
                                    return finish(OpResult::failure(kind), false, ready, &child);
                                };
                                if signal.as_ref().is_some_and(AbortSignal::is_aborted)
                                    || !same_target(&reply, window, exp)
                                {
                                    return finish(OpResult::failure(kind), false, ready, &child);
                                }
                                if kind == OpKind::Matches {
                                    result = Some(OpResult::Match(MatchOutcome::Matched));
                                    continue;
                                }
                                // Press path: validate optional pointerOnly flag first.
                                let pointer_only = match reply.get("pointerOnly") {
                                    None => false,
                                    Some(Value::Bool(b)) => *b,
                                    Some(_) => {
                                        return finish(OpResult::failure(kind), false, ready, &child);
                                    }
                                };
                                // Run optional takeover check after match and before invoke.
                                if let Some(ref check_fn) = check {
                                    let fut = check_fn();
                                    let allowed = tokio::select! {
                                        ok = fut => ok,
                                        _ = async {
                                            if let Some(sig) = &signal {
                                                sig.cancelled().await;
                                            } else {
                                                std::future::pending::<()>().await;
                                            }
                                        } => false,
                                        _ = tokio::time::sleep(deadline.saturating_duration_since(Instant::now())) => false,
                                    };
                                    if !allowed || signal.as_ref().is_some_and(AbortSignal::is_aborted) {
                                        return finish(OpResult::failure(kind), false, ready, &child);
                                    }
                                }
                                if signal.as_ref().is_some_and(AbortSignal::is_aborted) {
                                    return finish(OpResult::failure(kind), false, ready, &child);
                                }
                                if pointer_only {
                                    return finish(OpResult::Press(PressOutcome::PointerOnly), false, ready, &child);
                                }
                                // Too little time left to hear how the press went.
                                if deadline.saturating_duration_since(Instant::now())
                                    <= self.config.min_press_remaining
                                {
                                    return finish(OpResult::unknown(kind), false, ready, &child);
                                }
                                confirmed = true;
                                if child.write_line("invoke\n").is_err() {
                                    return finish(OpResult::failure(kind), true, ready, &child);
                                }
                                child.end_stdin();
                            }
                            if consumed > 0 {
                                if consumed == buffer.len() {
                                    buffer.clear();
                                } else {
                                    buffer.drain(..consumed);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Parses a JSON line sent by the host to `opensky-controls.exe` into a request map.
pub fn parse_helper_request_line(line: &str) -> Option<Map<String, Value>> {
    if line.len() > MAX_HELPER_JSON_LEN {
        return None;
    }
    match serde_json::from_str::<Value>(line).ok()? {
        Value::Object(map) => Some(map),
        _ => None,
    }
}

/// Extracts a safe integer point from a request's `"at"` field.
pub fn parse_request_point(value: &Value) -> Option<ScreenPoint> {
    let obj = value.as_object()?;
    let x = safe_json_int(obj.get("x")?)?;
    let y = safe_json_int(obj.get("y")?)?;
    Some(ScreenPoint { x, y })
}

// ---------------------------------------------------------------------------
// Native Windows UI Automation Engine (port of `windows-helper.cs`)
// ---------------------------------------------------------------------------

#[cfg(windows)]
pub mod native_uia {
    use std::io::{BufRead, Write};
    use std::time::Instant;

    use serde_json::{Value, json};
    use windows::Win32::Foundation::{CloseHandle, FILETIME, HWND, POINT, RECT};
    use windows::Win32::Graphics::Dwm::{DWMWA_EXTENDED_FRAME_BOUNDS, DwmGetWindowAttribute};
    use windows::Win32::System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
        CoUninitialize,
    };
    use windows::Win32::System::Threading::{
        GetProcessTimes, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows::Win32::UI::Accessibility::{
        CUIAutomation, ExpandCollapseState_Collapsed, ExpandCollapseState_Expanded, IUIAutomation,
        IUIAutomationCacheRequest, IUIAutomationElement, IUIAutomationExpandCollapsePattern,
        IUIAutomationInvokePattern, IUIAutomationSelectionItemPattern, IUIAutomationTogglePattern,
        IUIAutomationTreeWalker, ToggleState_Off, ToggleState_On, UIA_BoundingRectanglePropertyId,
        UIA_ButtonControlTypeId, UIA_CONTROLTYPE_ID, UIA_CheckBoxControlTypeId,
        UIA_ComboBoxControlTypeId, UIA_ControlTypePropertyId, UIA_EditControlTypeId,
        UIA_ExpandCollapsePatternId, UIA_GroupControlTypeId, UIA_HyperlinkControlTypeId,
        UIA_ImageControlTypeId, UIA_InvokePatternId, UIA_IsEnabledPropertyId,
        UIA_IsInvokePatternAvailablePropertyId, UIA_IsOffscreenPropertyId,
        UIA_IsPasswordPropertyId, UIA_IsSelectionItemPatternAvailablePropertyId,
        UIA_IsTogglePatternAvailablePropertyId, UIA_ListItemControlTypeId,
        UIA_MenuItemControlTypeId, UIA_NativeWindowHandlePropertyId, UIA_ProcessIdPropertyId,
        UIA_RadioButtonControlTypeId, UIA_SelectionItemPatternId, UIA_SpinnerControlTypeId,
        UIA_TabItemControlTypeId, UIA_TextControlTypeId, UIA_TogglePatternId,
        UIA_TreeItemControlTypeId, UIA_WindowControlTypeId,
    };
    use windows::Win32::UI::HiDpi::{
        DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetThreadDpiAwarenessContext,
    };
    use windows::Win32::UI::Input::KeyboardAndMouse::IsWindowEnabled;
    use windows::Win32::UI::WindowsAndMessaging::{
        GA_ROOT, GetAncestor, GetForegroundWindow, GetWindowRect, GetWindowThreadProcessId,
        IsIconic, IsWindowVisible, WindowFromPoint,
    };

    use super::{
        ControlInfo, ControlRect, ControlRole, MAX_CONTROL_NAME_LEN, MAX_HIT_CLIMB,
        MAX_NORMAL_CONTROLS, MAX_WALK_DEPTH, MAX_WALK_NODES, OnceViewReply, RawFocusInfo,
        ScreenPoint, WALK_TIME_BUDGET_NAMED_MS, WALK_TIME_BUDGET_NORMAL_MS, control_identity,
        parse_helper_request_line, parse_request_point, window_identity,
    };

    /// .NET `DateTime.Ticks` epoch offset between 0001-01-01 and Windows FILETIME (1601-01-01).
    const FILETIME_TO_DOTNET_TICKS: i64 = 504_911_232_000_000_000;

    fn map_role(control_type: UIA_CONTROLTYPE_ID) -> Option<ControlRole> {
        if control_type == UIA_ButtonControlTypeId {
            Some(ControlRole::Button)
        } else if control_type == UIA_HyperlinkControlTypeId {
            Some(ControlRole::Link)
        } else if control_type == UIA_CheckBoxControlTypeId {
            Some(ControlRole::Checkbox)
        } else if control_type == UIA_TabItemControlTypeId {
            Some(ControlRole::Tab)
        } else if control_type == UIA_RadioButtonControlTypeId {
            Some(ControlRole::Radio)
        } else if control_type == UIA_MenuItemControlTypeId {
            Some(ControlRole::Menuitem)
        } else if control_type == UIA_ListItemControlTypeId
            || control_type == UIA_TreeItemControlTypeId
        {
            Some(ControlRole::Listitem)
        } else {
            None
        }
    }

    fn rect_to_control_rect(rect: RECT) -> Option<ControlRect> {
        ControlRect::from_bounds(
            f64::from(rect.left),
            f64::from(rect.top),
            f64::from(rect.right.saturating_sub(rect.left)),
            f64::from(rect.bottom.saturating_sub(rect.top)),
        )
    }

    fn process_start_ticks(pid: u32) -> Option<i64> {
        unsafe {
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
            let mut created = FILETIME::default();
            let ok = GetProcessTimes(
                handle,
                &mut created,
                &mut FILETIME::default(),
                &mut FILETIME::default(),
                &mut FILETIME::default(),
            )
            .is_ok();
            let _ = CloseHandle(handle);
            if !ok {
                return None;
            }
            let filetime =
                (u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime);
            Some((filetime as i64).saturating_add(FILETIME_TO_DOTNET_TICKS))
        }
    }

    fn cached_bool(
        el: &IUIAutomationElement,
        prop: windows::Win32::UI::Accessibility::UIA_PROPERTY_ID,
    ) -> bool {
        unsafe { el.GetCachedPropertyValue(prop) }
            .ok()
            .and_then(|v| bool::try_from(&v).ok())
            .unwrap_or(false)
    }

    /// Reads optional binary state without letting UIA defaults impersonate `"off"`.
    fn element_state(el: &IUIAutomationElement, role: ControlRole) -> Option<bool> {
        unsafe {
            match role {
                ControlRole::Checkbox | ControlRole::Switch => {
                    let pat = el
                        .GetCurrentPatternAs::<IUIAutomationTogglePattern>(UIA_TogglePatternId)
                        .ok()?;
                    let st = pat.CurrentToggleState().ok()?;
                    if st == ToggleState_On {
                        Some(true)
                    } else if st == ToggleState_Off {
                        Some(false)
                    } else {
                        None
                    }
                }
                ControlRole::Radio | ControlRole::Tab => {
                    let pat = el
                        .GetCurrentPatternAs::<IUIAutomationSelectionItemPattern>(
                            UIA_SelectionItemPatternId,
                        )
                        .ok()?;
                    Some(pat.CurrentIsSelected().ok()?.as_bool())
                }
                ControlRole::Menuitem => {
                    let pat = el
                        .GetCurrentPatternAs::<IUIAutomationExpandCollapsePattern>(
                            UIA_ExpandCollapsePatternId,
                        )
                        .ok()?;
                    let st = pat.CurrentExpandCollapseState().ok()?;
                    if st == ExpandCollapseState_Expanded {
                        Some(true)
                    } else if st == ExpandCollapseState_Collapsed {
                        Some(false)
                    } else {
                        None
                    }
                }
                ControlRole::Button | ControlRole::Link | ControlRole::Listitem => None,
            }
        }
    }

    /// Live Windows UI Automation inspector mirroring `ActiveWindow` in `windows-helper.cs`.
    pub struct ActiveWindow {
        pub window: String,
        pub controls: Vec<ControlInfo>,
        pub truncated: bool,
        pub pointer_only: bool,
        uia: IUIAutomation,
        walker: IUIAutomationTreeWalker,
        cache: IUIAutomationCacheRequest,
        root: IUIAutomationElement,
        handle: HWND,
        anchor: Option<ScreenPoint>,
        owner: u32,
        self_pid: u32,
        started: Instant,
        remaining: usize,
        target: Option<IUIAutomationElement>,
    }

    impl ActiveWindow {
        /// Opens the foreground window (or display-anchored window at `anchor`).
        pub fn new(self_pid: u32, anchor: Option<ScreenPoint>) -> Option<Self> {
            if self_pid == 0 {
                return None;
            }
            unsafe {
                // PER_MONITOR_AWARE_V2 keeps native hit tests in UIA physical pixels.
                if SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
                    .0
                    .is_null()
                {
                    return None;
                }
                let handle = match anchor {
                    Some(pt) => {
                        let raw = WindowFromPoint(POINT {
                            x: pt.x as i32,
                            y: pt.y as i32,
                        });
                        GetAncestor(raw, GA_ROOT)
                    }
                    None => GetForegroundWindow(),
                };
                if handle.0.is_null() {
                    return None;
                }
                let mut owner = 0u32;
                GetWindowThreadProcessId(handle, Some(&mut owner));
                if owner == 0 || owner == self_pid {
                    return None;
                }
                if !is_window_active(handle, owner, anchor) {
                    return None;
                }
                let uia: IUIAutomation =
                    CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).ok()?;
                let root = uia.ElementFromHandle(handle).ok()?;
                if root.CurrentProcessId().ok()? as u32 == self_pid
                    || root.CurrentIsPassword().ok()?.as_bool()
                    || root.CurrentIsOffscreen().ok()?.as_bool()
                {
                    return None;
                }
                let start_ticks = process_start_ticks(owner)?;
                let rid = crate::uia_worker::runtime_id(&root)?;
                let window = window_identity(owner, start_ticks, handle.0 as isize, &rid)?;

                let cache = uia.CreateCacheRequest().ok()?;
                for prop in [
                    UIA_ControlTypePropertyId,
                    UIA_ProcessIdPropertyId,
                    UIA_IsPasswordPropertyId,
                    UIA_IsOffscreenPropertyId,
                    UIA_IsEnabledPropertyId,
                    UIA_BoundingRectanglePropertyId,
                    UIA_IsTogglePatternAvailablePropertyId,
                    UIA_IsSelectionItemPatternAvailablePropertyId,
                    UIA_IsInvokePatternAvailablePropertyId,
                    UIA_NativeWindowHandlePropertyId,
                ] {
                    cache.AddProperty(prop).ok()?;
                }
                let walker = uia.ControlViewWalker().ok()?;

                Some(Self {
                    window,
                    controls: Vec::new(),
                    truncated: false,
                    pointer_only: false,
                    uia,
                    walker,
                    cache,
                    root,
                    handle,
                    anchor,
                    owner,
                    self_pid,
                    started: Instant::now(),
                    remaining: MAX_WALK_NODES,
                    target: None,
                })
            }
        }

        /// Returns `true` when the target window is still visible, enabled, un-minimized,
        /// owned by the same PID, and foreground (or still under `anchor`).
        pub fn active(&self) -> bool {
            is_window_active(self.handle, self.owner, self.anchor)
        }

        /// Captures opaque focus metadata and DWM visible frame bounds.
        pub fn focus(self_pid: u32) -> Option<RawFocusInfo> {
            let view = Self::new(self_pid, None)?;
            let frame = unsafe { view.root.CurrentBoundingRectangle() }
                .ok()
                .and_then(rect_to_control_rect);
            let field = unsafe {
                view.uia.GetFocusedElement().ok().and_then(|el| {
                    if el.CurrentProcessId().ok()? as u32 == self_pid
                        || !el.CurrentHasKeyboardFocus().ok()?.as_bool()
                        || view.uia.CompareElements(&el, &view.root).ok()?.as_bool()
                    {
                        return None;
                    }
                    let rect = rect_to_control_rect(el.CurrentBoundingRectangle().ok()?)?;
                    let rid = crate::uia_worker::runtime_id(&el)?;
                    let id = control_identity(&view.window, &rid)?;
                    Some(super::FocusField {
                        id,
                        x: rect.x,
                        y: rect.y,
                        width: rect.width,
                        height: rect.height,
                    })
                })
            };
            let mut outer = RECT::default();
            let mut visible = RECT::default();
            let (outer_box, visible_box) = unsafe {
                if GetWindowRect(view.handle, &mut outer).is_ok()
                    && DwmGetWindowAttribute(
                        view.handle,
                        DWMWA_EXTENDED_FRAME_BOUNDS,
                        (&mut visible as *mut RECT).cast(),
                        std::mem::size_of::<RECT>() as u32,
                    )
                    .is_ok()
                {
                    (
                        Some(ControlRect::from_ltrb(
                            outer.left,
                            outer.top,
                            outer.right,
                            outer.bottom,
                        )),
                        Some(ControlRect::from_ltrb(
                            visible.left,
                            visible.top,
                            visible.right,
                            visible.bottom,
                        )),
                    )
                } else {
                    (None, None)
                }
            };
            view.active().then_some(RawFocusInfo {
                window: view.window,
                frame,
                field,
                outer: outer_box,
                visible: visible_box,
            })
        }

        fn inner_window(&self, native: HWND) -> bool {
            if native.0.is_null() {
                return true;
            }
            unsafe { GetAncestor(native, GA_ROOT) == self.handle }
        }

        fn allowed(&self, el: &IUIAutomationElement) -> bool {
            unsafe {
                let Ok(pid) = el.CachedProcessId() else {
                    return false;
                };
                if pid <= 0 || pid as u32 == self.self_pid {
                    return false;
                }
                if !el.CachedIsEnabled().is_ok_and(|b| b.as_bool())
                    || el.CachedIsPassword().is_ok_and(|b| b.as_bool())
                    || el.CachedIsOffscreen().is_ok_and(|b| b.as_bool())
                {
                    return false;
                }
                let Ok(ctrl_type) = el.CachedControlType() else {
                    return false;
                };
                if ctrl_type == UIA_EditControlTypeId
                    || ctrl_type == UIA_ComboBoxControlTypeId
                    || ctrl_type == UIA_SpinnerControlTypeId
                {
                    return false;
                }
                ctrl_type != UIA_WindowControlTypeId
                    || el
                        .CachedNativeWindowHandle()
                        .is_ok_and(|h| self.inner_window(h))
            }
        }

        fn hit(
            &self,
            x: i32,
            y: i32,
            expected: Option<&IUIAutomationElement>,
        ) -> Option<IUIAutomationElement> {
            unsafe {
                let hwnd = WindowFromPoint(POINT { x, y });
                if hwnd.0.is_null() || GetAncestor(hwnd, GA_ROOT) != self.handle {
                    return None;
                }
                let mut current = self.uia.ElementFromPoint(POINT { x, y }).ok()?;
                for _ in 0..MAX_HIT_CLIMB {
                    if let Some(exp) = expected
                        && self
                            .uia
                            .CompareElements(&current, exp)
                            .is_ok_and(|b| b.as_bool())
                    {
                        return Some(current);
                    }
                    let ctrl_type = current.CurrentControlType().ok()?;
                    if ctrl_type != UIA_TextControlTypeId
                        && ctrl_type != UIA_ImageControlTypeId
                        && ctrl_type != UIA_GroupControlTypeId
                        && ctrl_type != UIA_EditControlTypeId
                    {
                        return Some(current);
                    }
                    current = self.walker.GetParentElement(&current).ok()?;
                }
                None
            }
        }

        fn read(&self, el: &IUIAutomationElement) -> Option<ControlInfo> {
            unsafe {
                let mut role = map_role(el.CachedControlType().ok()?)?;
                let rect = rect_to_control_rect(el.CachedBoundingRectangle().ok()?)?;
                if role == ControlRole::Listitem
                    && !cached_bool(el, UIA_IsSelectionItemPatternAvailablePropertyId)
                    && !cached_bool(el, UIA_IsInvokePatternAvailablePropertyId)
                {
                    return None;
                }
                let cx = (rect.x + rect.width / 2.0).floor() as i32;
                let cy = (rect.y + rect.height / 2.0).floor() as i32;
                let hit = self.hit(cx, cy, Some(el))?;
                if !self
                    .uia
                    .CompareElements(el, &hit)
                    .is_ok_and(|b| b.as_bool())
                {
                    return None;
                }
                if role == ControlRole::Button
                    && cached_bool(el, UIA_IsTogglePatternAvailablePropertyId)
                {
                    role = ControlRole::Switch;
                }
                // Never cache Name across the tree or inspect text/value patterns.
                let name = el.CurrentName().ok()?.to_string();
                if name.trim().is_empty() || name.encode_utf16().count() > MAX_CONTROL_NAME_LEN {
                    return None;
                }
                let pid = el.CachedProcessId().ok()?;
                let rid = crate::uia_worker::runtime_id(el)?;
                let id = control_identity(&pid.to_string(), &rid)?;
                Some(ControlInfo {
                    id,
                    role,
                    name,
                    state: element_state(el, role),
                    x: rect.x,
                    y: rect.y,
                    width: rect.width,
                    height: rect.height,
                })
            }
        }

        fn done(&mut self, named: bool) -> bool {
            let budget = if named {
                WALK_TIME_BUDGET_NAMED_MS
            } else {
                WALK_TIME_BUDGET_NORMAL_MS
            };
            if self.remaining == 0
                || self.started.elapsed().as_millis() as u64 >= budget
                || (!named && self.controls.len() >= MAX_NORMAL_CONTROLS)
            {
                self.truncated = true;
            }
            self.truncated
        }

        /// Walks the target window's control tree.
        pub fn walk(&mut self, named: bool) {
            let root = self.root.clone();
            self.visit(&root, 0, named);
        }

        fn visit(&mut self, parent: &IUIAutomationElement, depth: usize, named: bool) {
            if self.done(named) || (!named && depth >= MAX_WALK_DEPTH) {
                return;
            }
            let first = unsafe {
                self.walker
                    .GetFirstChildElementBuildCache(parent, &self.cache)
            };
            let mut node = match first {
                Ok(n) => Some(n),
                Err(_) => {
                    if named {
                        self.truncated = true;
                    }
                    None
                }
            };
            if depth >= MAX_WALK_DEPTH && node.is_some() {
                self.truncated = true;
                return;
            }
            while let Some(here) = node {
                if self.done(named) {
                    return;
                }
                self.remaining = self.remaining.saturating_sub(1);
                let allowed = self.allowed(&here);
                if allowed {
                    if let Some(row) = self.read(&here) {
                        self.controls.push(row);
                    }
                    self.visit(&here, depth + 1, named);
                }
                if self.done(named) {
                    return;
                }
                node = match unsafe {
                    self.walker
                        .GetNextSiblingElementBuildCache(&here, &self.cache)
                } {
                    Ok(n) => Some(n),
                    Err(_) => {
                        if named {
                            self.truncated = true;
                        }
                        None
                    }
                };
            }
        }

        /// Probes a single control at `(x, y)` and verifies its ancestor chain to `root`.
        pub fn probe(&mut self, x: i32, y: i32) {
            let Some(hit) = self.hit(x, y, None) else {
                return;
            };
            let Ok(node) = (unsafe { hit.BuildUpdatedCache(&self.cache) }) else {
                return;
            };
            let mut ancestor = Some(node.clone());
            for _ in 0..MAX_WALK_DEPTH {
                let Some(cur) = ancestor else {
                    return;
                };
                if !self.allowed(&cur) {
                    return;
                }
                ancestor = unsafe {
                    self.walker
                        .GetParentElementBuildCache(&cur, &self.cache)
                        .ok()
                };
                if let Some(ref parent) = ancestor
                    && unsafe { self.uia.CompareElements(parent, &self.root) }
                        .is_ok_and(|b| b.as_bool())
                {
                    let Some(row) = self.read(&node) else {
                        return;
                    };
                    let has_invoke = unsafe {
                        node.GetCurrentPatternAs::<IUIAutomationInvokePattern>(UIA_InvokePatternId)
                            .is_ok()
                    };
                    self.pointer_only = row.role == ControlRole::Button && !has_invoke;
                    if !self.pointer_only {
                        self.target = Some(node);
                    }
                    self.controls.push(row);
                    return;
                }
            }
        }

        /// Invokes the probed button after re-verifying every field and window state.
        pub fn press<F: FnOnce()>(&self, on_pressing: F) -> bool {
            let (Some(target), Some(expected)) = (self.target.as_ref(), self.controls.first())
            else {
                return false;
            };
            if self.controls.len() != 1 || expected.role != ControlRole::Button {
                return false;
            }
            unsafe {
                let Ok(pattern) =
                    target.GetCurrentPatternAs::<IUIAutomationInvokePattern>(UIA_InvokePatternId)
                else {
                    return false;
                };
                let Ok(current) = target.BuildUpdatedCache(&self.cache) else {
                    return false;
                };
                if !self.allowed(&current)
                    || !self.read(&current).is_some_and(|r| r.same(expected))
                    || !current.CurrentIsEnabled().is_ok_and(|b| b.as_bool())
                    || !self.active()
                {
                    return false;
                }
                on_pressing();
                pattern.Invoke().is_ok()
            }
        }

        /// Converts this view into its wire reply payload.
        pub fn to_reply(&self) -> OnceViewReply {
            OnceViewReply {
                window: self.window.clone(),
                controls: self.controls.clone(),
                truncated: self.truncated,
                pointer_only: self.pointer_only,
            }
        }

        fn into_reply(self) -> OnceViewReply {
            OnceViewReply {
                window: self.window,
                controls: self.controls,
                truncated: self.truncated,
                pointer_only: self.pointer_only,
            }
        }
    }

    fn is_window_active(handle: HWND, owner: u32, anchor: Option<ScreenPoint>) -> bool {
        unsafe {
            let front = GetForegroundWindow();
            let visible = match anchor {
                Some(pt) => {
                    !front.0.is_null()
                        && front != handle
                        && GetAncestor(
                            WindowFromPoint(POINT {
                                x: pt.x as i32,
                                y: pt.y as i32,
                            }),
                            GA_ROOT,
                        ) == handle
                }
                None => front == handle,
            };
            let mut pid = 0u32;
            !handle.0.is_null()
                && visible
                && GetWindowThreadProcessId(handle, Some(&mut pid)) != 0
                && pid == owner
                && IsWindowVisible(handle).as_bool()
                && IsWindowEnabled(handle).as_bool()
                && !IsIconic(handle).as_bool()
        }
    }

    fn req_u32(req: &serde_json::Map<String, Value>, key: &str) -> u32 {
        req.get(key)
            .and_then(Value::as_i64)
            .filter(|&v| v > 0 && v <= i64::from(u32::MAX))
            .map(|v| v as u32)
            .unwrap_or(0)
    }

    fn req_i32(req: &serde_json::Map<String, Value>, key: &str) -> i32 {
        req.get(key)
            .and_then(Value::as_i64)
            .and_then(|v| i32::try_from(v).ok())
            .unwrap_or(0)
    }

    fn req_bool(req: &serde_json::Map<String, Value>, key: &str) -> bool {
        req.get(key).and_then(Value::as_bool).unwrap_or(false)
    }

    fn send_json(stdout: &mut impl Write, value: &impl serde::Serialize) {
        if let Ok(line) = serde_json::to_string(value) {
            let _ = writeln!(stdout, "{line}");
            let _ = stdout.flush();
        }
    }

    /// Runs the standalone line-delimited JSON helper protocol over stdio
    /// (clean-room port of `Helper.Main` / `Follow` / `Once` in `windows-helper.cs`).
    pub fn run_helper_stdio() -> i32 {
        let stdin = std::io::stdin();
        let mut reader = stdin.lock();
        let mut stdout = std::io::stdout().lock();

        let com_ok = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.is_ok();
        let code = (|| -> i32 {
            let mut first = String::new();
            match reader.read_line(&mut first) {
                Ok(0) => return 0,
                Ok(_) => {}
                Err(_) => return 1,
            }
            let Some(request) = parse_helper_request_line(first.trim_end_matches(['\r', '\n']))
            else {
                return 1;
            };
            if req_bool(&request, "follow") {
                run_follow(&mut reader, &mut stdout, request)
            } else {
                run_once(&mut reader, &mut stdout, &request)
            }
        })();
        if com_ok {
            unsafe { CoUninitialize() };
        }
        code
    }

    fn run_follow(
        reader: &mut impl BufRead,
        stdout: &mut impl Write,
        first: serde_json::Map<String, Value>,
    ) -> i32 {
        let mut current = Some(first);
        let mut line = String::new();
        while let Some(mut request) = current.take() {
            let mut reply = serde_json::Map::new();
            reply.insert("id".to_owned(), request.remove("id").unwrap_or(Value::Null));
            reply.insert("focus".to_owned(), Value::Null);
            let self_pid = req_u32(&request, "self");
            let window = request.get("window").and_then(Value::as_str);

            if req_bool(&request, "named") && self_pid != 0 {
                if let Some(mut view) = ActiveWindow::new(self_pid, None) {
                    view.walk(true);
                    if view.active()
                        && let Ok(val) = serde_json::to_value(view.into_reply())
                    {
                        reply.insert("view".to_owned(), val);
                    }
                }
            } else if let Some(win) = window {
                if let Some(mut view) = ActiveWindow::new(self_pid, None)
                    && view.window == win
                {
                    view.probe(req_i32(&request, "x"), req_i32(&request, "y"));
                    if view.active()
                        && let Ok(val) = serde_json::to_value(view.into_reply())
                    {
                        reply.insert("view".to_owned(), val);
                    }
                }
            } else if self_pid != 0
                && let Some(focus) = ActiveWindow::focus(self_pid)
                && let Ok(val) = serde_json::to_value(focus)
            {
                reply.insert("focus".to_owned(), val);
            }

            send_json(stdout, &Value::Object(reply));

            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    let Some(next) = parse_helper_request_line(line.trim_end_matches(['\r', '\n']))
                    else {
                        return 1;
                    };
                    current = Some(next);
                }
                Err(_) => return 1,
            }
        }
        0
    }

    fn run_once(
        reader: &mut impl BufRead,
        stdout: &mut impl Write,
        request: &serde_json::Map<String, Value>,
    ) -> i32 {
        // Starting took until here. From now on the app is being asked.
        send_json(stdout, &json!("ready"));
        let self_pid = req_u32(request, "self");
        let at = request.get("at").and_then(parse_request_point);
        let window = request.get("window").and_then(Value::as_str);
        let Some(mut view) = ActiveWindow::new(self_pid, at) else {
            return 1;
        };
        match window {
            None => view.walk(req_bool(request, "named")),
            Some(win) if win != view.window => return 1,
            Some(_) => view.probe(req_i32(request, "x"), req_i32(request, "y")),
        }
        if !view.active() {
            return 1;
        }
        if req_bool(request, "press") {
            send_json(stdout, &view.to_reply());
            let mut cmd = String::new();
            if reader.read_line(&mut cmd).is_ok() && cmd.trim_end_matches(['\r', '\n']) == "invoke"
            {
                let invoked = view.press(|| send_json(stdout, &json!("pressing")));
                send_json(stdout, &json!(invoked));
            }
        } else {
            send_json(stdout, &view.into_reply());
        }
        0
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn win_token() -> String {
        "a".repeat(64)
    }

    fn sample_control() -> ControlInfo {
        ControlInfo {
            id: "b".repeat(64),
            role: ControlRole::Button,
            name: "Save '日本語' $(example)".to_owned(),
            x: -279.5,
            y: 50.0,
            width: 101.0,
            height: 37.0,
            state: None,
        }
    }

    fn sample_snapshot() -> Value {
        serde_json::json!({
            "window": win_token(),
            "controls": [sample_control()]
        })
    }

    fn sample_focus() -> Value {
        serde_json::json!({
            "window": win_token(),
            "frame": { "x": 0, "y": 0, "width": 900, "height": 700 },
            "field": { "id": "c".repeat(64), "x": 10, "y": 20, "width": 300, "height": 30 }
        })
    }

    fn fast_spawn_spec() -> HelperSpawnSpec {
        build_helper_spawn_spec("x64", "C:\\code\\opensky\\app\\controls", None)
    }

    type WriteCallback = Arc<dyn Fn(&str, &mpsc::UnboundedSender<HelperEvent>) + Send + Sync>;

    struct FakeChildState {
        lines: Vec<String>,
        killed: bool,
        ended: bool,
        tx: mpsc::UnboundedSender<HelperEvent>,
        on_write: Option<WriteCallback>,
    }

    struct FakeChild {
        inner: Arc<Mutex<FakeChildState>>,
    }

    impl FakeChild {
        fn lines(&self) -> Vec<String> {
            self.inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .lines
                .clone()
        }

        fn killed(&self) -> bool {
            self.inner.lock().unwrap_or_else(|e| e.into_inner()).killed
        }

        fn send_json_split(&self, value: &Value) {
            let mut bytes = serde_json::to_vec(value).unwrap();
            bytes.extend_from_slice(b"\r\n");
            // Split right in the middle of a multi-byte UTF-8 sequence when present.
            let split = bytes
                .iter()
                .position(|&b| b >= 0x80)
                .map(|i| (i + 1).min(bytes.len()))
                .unwrap_or(1.min(bytes.len()));
            let tx = self
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .tx
                .clone();
            let _ = tx.send(HelperEvent::Stdout(bytes[..split].to_vec()));
            let _ = tx.send(HelperEvent::Stdout(bytes[split..].to_vec()));
        }

        fn send_raw(&self, data: &str) {
            let tx = self
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .tx
                .clone();
            let _ = tx.send(HelperEvent::Stdout(data.as_bytes().to_vec()));
        }

        fn error(&self, kind: HelperErrorKind) {
            let tx = self
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .tx
                .clone();
            let _ = tx.send(HelperEvent::Error(kind));
        }

        fn close(&self, code: Option<i32>) {
            let tx = self
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .tx
                .clone();
            let _ = tx.send(HelperEvent::Close(code));
        }
    }

    impl HelperChild for FakeChild {
        fn write_line(&self, line: &str) -> Result<(), HelperErrorKind> {
            let (tx, cb) = {
                let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                g.lines.push(line.trim().to_owned());
                (g.tx.clone(), g.on_write.clone())
            };
            if let Some(f) = cb {
                f(line.trim(), &tx);
            }
            Ok(())
        }

        fn end_stdin(&self) {
            self.inner.lock().unwrap_or_else(|e| e.into_inner()).ended = true;
        }

        fn kill(&self) {
            self.inner.lock().unwrap_or_else(|e| e.into_inner()).killed = true;
        }
    }

    #[derive(Clone)]
    struct FakeLauncher {
        children: Arc<Mutex<Vec<Arc<FakeChild>>>>,
        specs: Arc<Mutex<Vec<HelperSpawnSpec>>>,
        launch_error: Arc<Mutex<Option<HelperErrorKind>>>,
        auto_reply_ready: Arc<AtomicBool>,
    }

    impl FakeLauncher {
        fn new() -> Self {
            Self {
                children: Arc::new(Mutex::new(Vec::new())),
                specs: Arc::new(Mutex::new(Vec::new())),
                launch_error: Arc::new(Mutex::new(None)),
                auto_reply_ready: Arc::new(AtomicBool::new(false)),
            }
        }

        fn count(&self) -> usize {
            self.specs.lock().unwrap().len()
        }

        fn last(&self) -> Arc<FakeChild> {
            self.children.lock().unwrap().last().unwrap().clone()
        }

        fn child(&self, idx: usize) -> Arc<FakeChild> {
            self.children.lock().unwrap()[idx].clone()
        }

        fn last_spec(&self) -> HelperSpawnSpec {
            self.specs.lock().unwrap().last().unwrap().clone()
        }
    }

    impl HelperLauncher for FakeLauncher {
        fn launch(&self, spec: &HelperSpawnSpec) -> Result<SpawnedHelper, HelperErrorKind> {
            self.specs.lock().unwrap().push(spec.clone());
            if let Some(err) = self.launch_error.lock().unwrap().clone() {
                return Err(err);
            }
            let (tx, rx) = mpsc::unbounded_channel();
            let auto = self.auto_reply_ready.load(Ordering::Acquire);
            let child = Arc::new(FakeChild {
                inner: Arc::new(Mutex::new(FakeChildState {
                    lines: Vec::new(),
                    killed: false,
                    ended: false,
                    tx,
                    on_write: if auto {
                        Some(Arc::new(|line, tx| {
                            if let Ok(v) = serde_json::from_str::<Value>(line)
                                && let Some(id) = v.get("id").and_then(Value::as_u64)
                            {
                                let reply = serde_json::json!({ "id": id, "focus": null });
                                let _ = tx
                                    .send(HelperEvent::Stdout(format!("{reply}\r\n").into_bytes()));
                            }
                        }))
                    } else {
                        None
                    },
                })),
            });
            self.children.lock().unwrap().push(child.clone());
            Ok(SpawnedHelper { child, events: rx })
        }
    }

    async fn wait_for_children(launcher: &FakeLauncher, count: usize) {
        for _ in 0..200 {
            if launcher.children.lock().unwrap().len() >= count {
                return;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        panic!("timed out waiting for {count} helper children");
    }

    async fn wait_for_lines(child: &FakeChild, count: usize) {
        for _ in 0..200 {
            if child.lines().len() >= count {
                return;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        panic!("timed out waiting for {count} stdin lines");
    }

    async fn wait_for_ready(reader: &WindowsKeysReader) {
        for _ in 0..200 {
            if reader.is_ready() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        panic!("timed out waiting for reader to become ready");
    }

    fn make_adapter(launcher: Arc<FakeLauncher>) -> WindowsControlAdapter {
        let mut cfg = AdapterConfig::new(4242, fast_spawn_spec());
        cfg.timeout = Duration::from_millis(200);
        cfg.patience = Duration::from_millis(45);
        cfg.stuck_after_ready = Duration::from_millis(35);
        cfg.min_press_remaining = Duration::from_millis(50);
        cfg.post_sent_kill_delay = Duration::from_millis(40);
        WindowsControlAdapter::new(launcher, cfg)
    }

    #[test]
    fn sha256_and_identity_tokens() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let id = control_identity("1234", &[42, 7]).unwrap();
        assert!(is_hex_token(&id));
        assert_eq!(id, sha256_hex(b"1234:42.7"));
        assert!(control_identity("1234", &[]).is_none());
        let win_id = window_identity(99, 1000, 55, &[1, 2]).unwrap();
        assert_eq!(win_id, sha256_hex(b"99:1000:55:1.2"));
    }

    #[test]
    fn clean_name_filters_sensitive_and_control_labels() {
        assert_eq!(
            clean_name("Save '日本語' $(example)"),
            "Save '日本語' $(example)"
        );
        assert_eq!(clean_name("  OK   now  "), "OK now");
        assert_eq!(clean_name("Password"), "");
        assert_eq!(clean_name("token: 123456"), "");
        assert_eq!(clean_name("person@example.com"), "");
        assert_eq!(clean_name("api_key"), "");
        assert_eq!(clean_name("sk-1234"), "");
        assert_eq!(clean_name("ghp_abcd"), "");
        assert_eq!(clean_name("bearer xyz"), "");
        assert_eq!(clean_name("https://example.com"), "");
        assert_eq!(clean_name("www.example.com"), "");
        assert_eq!(clean_name("A".repeat(80).as_str()), "");
        assert_eq!(clean_name("A".repeat(97).as_str()), "");
        assert_eq!(clean_name("Save\u{200B}now"), "");
        assert_eq!(clean_name("Save\nnow"), "");
        assert_eq!(clean_name("code 123 456"), "");
    }

    #[test]
    fn control_rect_refuses_impossible_places() {
        assert!(ControlRect::from_bounds(-279.5, 50.0, 101.0, 37.0).is_some());
        assert!(ControlRect::from_bounds(0.0, 0.0, 0.5, 9.0).is_none());
        assert!(ControlRect::from_bounds(f64::NAN, 0.0, 9.0, 9.0).is_none());
        assert!(ControlRect::from_bounds(0.0, 0.0, 9.0, f64::NAN).is_none());
        assert!(ControlRect::from_bounds(f64::NEG_INFINITY, 0.0, 9.0, 9.0).is_none());
        assert!(ControlRect::from_bounds(0.0, 1e15, 9.0, 9.0).is_none());
    }

    #[test]
    fn helper_path_and_isolated_spawn_spec() {
        assert_eq!(
            helper_path(
                "x64",
                "C:\\Programs\\Opensky\\resources\\app.asar\\app\\controls"
            ),
            "C:\\Programs\\Opensky\\resources\\controls\\opensky-controls.exe"
        );
        assert_eq!(
            helper_path("x64", "C:\\code\\opensky\\app\\controls"),
            "C:\\code\\opensky\\vendor\\controls\\win-x64\\opensky-controls.exe"
        );
        let spec = build_helper_spawn_spec("x64", "C:\\code\\opensky\\app\\controls", None);
        assert!(spec.args.is_empty());
        assert!(spec.windows_hide);
        assert!(!spec.shell);
        assert_eq!(spec.cwd, "C:\\Windows\\System32");
        let keys: Vec<&str> = spec.env.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, vec!["SystemRoot", "WINDIR"]);
    }

    #[test]
    fn windows_focus_trims_only_accounted_dwm_resize_borders() {
        let display = serde_json::json!({ "x": 0, "y": 0, "width": 3840, "height": 2160 });
        let outer = serde_json::json!({ "x": -18, "y": -18, "width": 3876, "height": 2096 });
        let visible = serde_json::json!({ "x": 0, "y": 0, "width": 3840, "height": 2060 });
        let field = serde_json::json!({ "id": "c".repeat(64), "x": 10, "y": 20, "width": 300, "height": 30 });

        let maximized = serde_json::json!({
            "window": win_token(),
            "frame": outer,
            "outer": outer,
            "visible": visible,
            "field": field
        });
        let trimmed = windows_focus(&maximized).unwrap();
        assert_eq!(trimmed.frame, ControlRect::from_positive_json(&visible));

        // Mismatched outer keeps original frame.
        let mut bad_outer = maximized.clone();
        bad_outer["outer"]["x"] = serde_json::json!(-19);
        assert_eq!(
            windows_focus(&bad_outer).unwrap().frame,
            ControlRect::from_positive_json(&outer)
        );

        // Field outside visible keeps original frame.
        let mut bad_field = maximized.clone();
        bad_field["field"]["x"] = serde_json::json!(-1);
        assert_eq!(
            windows_focus(&bad_field).unwrap().frame,
            ControlRect::from_positive_json(&outer)
        );

        // Odd focus field is dropped cleanly.
        let odd_field = serde_json::json!({
            "window": win_token(),
            "frame": display,
            "field": { "id": "", "x": 1, "y": 1, "width": 10, "height": 10 }
        });
        assert!(windows_focus(&odd_field).unwrap().field.is_none());
        assert!(windows_focus(&serde_json::json!({ "window": "bad" })).is_none());
    }

    #[tokio::test]
    async fn snapshot_filters_sensitive_labels_and_handles_split_utf8() {
        let launcher = Arc::new(FakeLauncher::new());
        let adapter = make_adapter(launcher.clone());
        let handle = tokio::spawn({
            let adapter = adapter.clone();
            async move { adapter.snapshot(SnapshotOptions::default()).await }
        });
        wait_for_children(&launcher, 1).await;
        let spec = launcher.last_spec();
        assert!(spec.args.is_empty());
        assert!(spec.windows_hide);
        assert!(!spec.shell);
        let child = launcher.last();
        assert_eq!(child.lines(), vec![r#"{"self":4242}"#]);

        let ctrl = sample_control();
        let mut entry = ctrl.clone();
        entry.id = "c".repeat(64);
        entry.role = ControlRole::Listitem;

        child.send_json_split(&serde_json::json!({
            "window": win_token(),
            "title": "Window title",
            "controls": [
                { "id": ctrl.id, "role": "button", "name": ctrl.name, "x": ctrl.x, "y": ctrl.y, "width": ctrl.width, "height": ctrl.height, "value": "private", "help": "unneeded" },
                { "id": entry.id, "role": "listitem", "name": entry.name, "x": entry.x, "y": entry.y, "width": entry.width, "height": entry.height, "selected": true },
                { "id": "d".repeat(64), "role": "edit", "name": "ok", "x": 0, "y": 0, "width": 10, "height": 10 },
                { "id": "e".repeat(64), "role": "button", "name": "Password", "x": 0, "y": 0, "width": 10, "height": 10 },
                { "id": "1".repeat(64), "role": "button", "name": "token: 123456", "x": 0, "y": 0, "width": 10, "height": 10 },
                { "id": "2".repeat(64), "role": "button", "name": "person@example.com", "x": 0, "y": 0, "width": 10, "height": 10 },
                { "id": "3".repeat(64), "role": "button", "name": "ok", "x": 0, "y": 0, "width": 0, "height": 10 },
                { "id": "", "role": "button", "name": "ok", "x": 0, "y": 0, "width": 10, "height": 10 }
            ]
        }));
        child.close(Some(0));

        let snap = handle.await.unwrap().unwrap();
        assert_eq!(snap.window, win_token());
        assert_eq!(snap.controls, vec![ctrl, entry]);
        assert!(!snap.truncated);
    }

    #[tokio::test]
    async fn matches_and_press_compare_entire_control_and_state() {
        let ctrl = sample_control();
        assert_eq!(ctrl.press_center(), (-229, 68));

        // Press happy path
        let launcher = Arc::new(FakeLauncher::new());
        let adapter = make_adapter(launcher.clone());
        let opts = TargetOptions {
            window: win_token(),
            control: ctrl.clone(),
            at: None,
            signal: None,
            check: Some(Arc::new(|| Box::pin(async { true }))),
        };
        let task = tokio::spawn({
            let adapter = adapter.clone();
            async move { adapter.press(opts).await }
        });
        wait_for_children(&launcher, 1).await;
        let child = launcher.last();
        child.send_json_split(&sample_snapshot());
        wait_for_lines(&child, 2).await;
        assert_eq!(child.lines()[1], "invoke");
        child.send_json_split(&Value::Bool(true));
        child.close(Some(0));
        assert_eq!(task.await.unwrap(), PressOutcome::Pressed);

        // State mismatch rejected
        let mut box_ctrl = ctrl;
        box_ctrl.role = ControlRole::Checkbox;
        box_ctrl.state = Some(true);
        let launcher = Arc::new(FakeLauncher::new());
        let adapter = make_adapter(launcher.clone());
        let m_opts = TargetOptions {
            window: win_token(),
            control: box_ctrl.clone(),
            at: None,
            signal: None,
            check: None,
        };
        let task = tokio::spawn(async move { adapter.matches(m_opts).await });
        wait_for_children(&launcher, 1).await;
        let child = launcher.last();
        let mut wrong = box_ctrl;
        wrong.state = Some(false);
        child.send_json_split(&serde_json::json!({ "window": win_token(), "controls": [wrong] }));
        child.close(Some(0));
        assert_eq!(task.await.unwrap(), MatchOutcome::Mismatch);
    }

    #[tokio::test]
    async fn named_search_exceeds_96_and_reports_truncated() {
        let more: Vec<Value> = (0..97)
            .map(|i| {
                let mut c = sample_control();
                c.id = format!("{i:064x}");
                c.name = format!("Item {i}");
                serde_json::to_value(c).unwrap()
            })
            .collect();
        for truncated in [false, true] {
            let launcher = Arc::new(FakeLauncher::new());
            let adapter = make_adapter(launcher.clone());
            let task = tokio::spawn(async move {
                adapter
                    .snapshot(SnapshotOptions {
                        named: true,
                        ..Default::default()
                    })
                    .await
            });
            wait_for_children(&launcher, 1).await;
            let child = launcher.last();
            child.send_json_split(&serde_json::json!({
                "window": win_token(),
                "controls": more,
                "truncated": truncated
            }));
            child.close(Some(0));
            let view = task.await.unwrap().unwrap();
            assert_eq!(view.controls.len(), 97);
            assert_eq!(view.truncated, truncated);
        }
    }

    #[tokio::test]
    async fn never_presses_non_buttons_or_pointer_only_buttons() {
        for role in [
            ControlRole::Link,
            ControlRole::Tab,
            ControlRole::Menuitem,
            ControlRole::Radio,
            ControlRole::Switch,
            ControlRole::Checkbox,
            ControlRole::Listitem,
        ] {
            let launcher = Arc::new(FakeLauncher::new());
            let adapter = make_adapter(launcher.clone());
            let mut ctrl = sample_control();
            ctrl.role = role;
            let out = adapter
                .press(TargetOptions {
                    window: win_token(),
                    control: ctrl,
                    at: None,
                    signal: None,
                    check: None,
                })
                .await;
            assert_eq!(out, PressOutcome::Failed);
            assert_eq!(launcher.count(), 0);
        }

        // pointerOnly: true returns PointerOnly without sending invoke
        let launcher = Arc::new(FakeLauncher::new());
        let adapter = make_adapter(launcher.clone());
        let task = tokio::spawn(async move {
            adapter
                .press(TargetOptions {
                    window: win_token(),
                    control: sample_control(),
                    at: None,
                    signal: None,
                    check: None,
                })
                .await
        });
        wait_for_children(&launcher, 1).await;
        let child = launcher.last();
        child.send_json_split(&serde_json::json!({
            "window": win_token(),
            "controls": [sample_control()],
            "pointerOnly": true
        }));
        child.close(Some(0));
        assert_eq!(task.await.unwrap(), PressOutcome::PointerOnly);
        assert_eq!(child.lines().len(), 1);
    }

    #[tokio::test]
    async fn dialog_button_counts_as_sent_after_pressing_patience() {
        let launcher = Arc::new(FakeLauncher::new());
        let adapter = make_adapter(launcher.clone());
        let task = tokio::spawn(async move {
            adapter
                .press(TargetOptions {
                    window: win_token(),
                    control: sample_control(),
                    at: None,
                    signal: None,
                    check: None,
                })
                .await
        });
        wait_for_children(&launcher, 1).await;
        let child = launcher.last();
        child.send_json_split(&sample_snapshot());
        wait_for_lines(&child, 2).await;
        child.send_raw("\"pressing\"\r\n");
        assert_eq!(task.await.unwrap(), PressOutcome::Sent);
        assert!(!child.killed());
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(child.killed());
    }

    #[tokio::test]
    async fn abort_during_takeover_check_and_unresponsive_timeouts() {
        // Abort during check never sends invoke
        let launcher = Arc::new(FakeLauncher::new());
        let adapter = make_adapter(launcher.clone());
        let controller = AbortController::new();
        let ctrl_clone = controller.clone();
        let task = tokio::spawn(async move {
            adapter
                .press(TargetOptions {
                    window: win_token(),
                    control: sample_control(),
                    at: None,
                    signal: Some(ctrl_clone.signal()),
                    check: Some(Arc::new(|| {
                        Box::pin(async {
                            tokio::time::sleep(Duration::from_millis(500)).await;
                            true
                        })
                    })),
                })
                .await
        });
        wait_for_children(&launcher, 1).await;
        let child = launcher.last();
        child.send_json_split(&sample_snapshot());
        tokio::time::sleep(Duration::from_millis(10)).await;
        controller.abort();
        assert_eq!(task.await.unwrap(), PressOutcome::Failed);
        assert_eq!(child.lines().len(), 1);
        assert!(child.killed());

        // Timeout before "ready" -> Late for matches
        let launcher = Arc::new(FakeLauncher::new());
        let adapter = make_adapter(launcher.clone());
        let out = adapter
            .matches(TargetOptions {
                window: win_token(),
                control: sample_control(),
                at: None,
                signal: None,
                check: None,
            })
            .await;
        assert_eq!(out, MatchOutcome::Late);
        assert!(launcher.last().killed());

        // Permission denied never returns Late/Unsent
        let launcher = Arc::new(FakeLauncher::new());
        let adapter = make_adapter(launcher.clone());
        let task = tokio::spawn(async move {
            adapter
                .matches(TargetOptions {
                    window: win_token(),
                    control: sample_control(),
                    at: None,
                    signal: None,
                    check: None,
                })
                .await
        });
        wait_for_children(&launcher, 1).await;
        launcher.last().error(HelperErrorKind::PermissionDenied);
        assert_eq!(task.await.unwrap(), MatchOutcome::Mismatch);

        // Stuck after "ready" counts as Mismatch (not Late)
        let launcher = Arc::new(FakeLauncher::new());
        let adapter = make_adapter(launcher.clone());
        let task = tokio::spawn(async move {
            adapter
                .matches(TargetOptions {
                    window: win_token(),
                    control: sample_control(),
                    at: None,
                    signal: None,
                    check: None,
                })
                .await
        });
        wait_for_children(&launcher, 1).await;
        launcher.last().send_raw("\"ready\"\r\n");
        assert_eq!(task.await.unwrap(), MatchOutcome::Mismatch);
    }

    #[tokio::test]
    async fn suppresses_malformed_oversized_and_duplicate_snapshots() {
        let oversized = "x".repeat(MAX_NORMAL_REPLY_BYTES + 10);
        let dup = serde_json::json!({
            "window": win_token(),
            "controls": [sample_control(), sample_control()]
        })
        .to_string();
        let nulls = serde_json::json!({
            "window": win_token(),
            "controls": vec![Value::Null; 97]
        })
        .to_string();
        for payload in ["no JSON".to_owned(), oversized, dup, nulls] {
            let launcher = Arc::new(FakeLauncher::new());
            let adapter = make_adapter(launcher.clone());
            let task =
                tokio::spawn(async move { adapter.snapshot(SnapshotOptions::default()).await });
            wait_for_children(&launcher, 1).await;
            let child = launcher.last();
            child.send_raw(&format!("{payload}\n"));
            child.close(Some(0));
            assert!(task.await.unwrap().is_none());
        }
    }

    #[tokio::test]
    async fn keys_reader_reuses_helper_ignores_late_ids_and_respects_failure_cap() {
        let launcher = Arc::new(FakeLauncher::new());
        let mut cfg = KeysConfig::new(4242, fast_spawn_spec());
        cfg.idle_timeout = Duration::from_millis(250);
        cfg.ready_timeout = Duration::from_millis(200);
        cfg.startup_timeout = Duration::from_millis(200);
        let reader = WindowsKeysReader::new(launcher.clone(), cfg);

        // Cold focus triggers background warmup and immediately returns None
        assert!(reader.focus(None).await.is_none());
        wait_for_children(&launcher, 1).await;
        let child = launcher.last();
        wait_for_lines(&child, 1).await;
        let warm_req: Value = serde_json::from_str(&child.lines()[0]).unwrap();
        assert_eq!(warm_req, serde_json::json!({ "follow": true, "id": 1 }));
        child.send_json_split(&serde_json::json!({ "id": 1, "focus": null }));
        wait_for_ready(&reader).await;

        // Second focus reuses the exact same helper
        let task = tokio::spawn({
            let reader = reader.clone();
            async move { reader.focus(None).await }
        });
        wait_for_lines(&child, 2).await;
        child.send_json_split(&serde_json::json!({ "id": 999, "focus": null })); // unrelated id ignored
        child.send_json_split(&serde_json::json!({ "id": 2, "focus": sample_focus() }));
        let got = task.await.unwrap().unwrap();
        assert_eq!(got.window, win_token());
        assert_eq!(launcher.count(), 1);

        // Ready reader handles state matches without spawning a cold helper
        let mut adapter_cfg = AdapterConfig::new(4242, fast_spawn_spec());
        adapter_cfg.reader = Some(reader.clone());
        let cold_launcher = Arc::new(FakeLauncher::new());
        let adapter = WindowsControlAdapter::new(cold_launcher.clone(), adapter_cfg);
        let match_task = tokio::spawn(async move {
            adapter
                .matches(TargetOptions {
                    window: win_token(),
                    control: sample_control(),
                    at: None,
                    signal: None,
                    check: None,
                })
                .await
        });
        wait_for_lines(&child, 3).await;
        child.send_json_split(&serde_json::json!({ "id": 3, "view": sample_snapshot() }));
        assert_eq!(match_task.await.unwrap(), MatchOutcome::Matched);
        assert_eq!(cold_launcher.count(), 0);

        // Dispose kills helper
        reader.dispose();
        assert!(child.killed());

        // Shared startup failure breaker halts after exactly 3 attempts
        let broken_launcher = Arc::new(FakeLauncher::new());
        *broken_launcher.launch_error.lock().unwrap() = Some(HelperErrorKind::PermissionDenied);
        let health = StartupHealth::new();
        let mut r_cfg = KeysConfig::new(4242, fast_spawn_spec());
        r_cfg.startup_health = health.clone();
        let broken_reader = WindowsKeysReader::new(broken_launcher.clone(), r_cfg);
        let mut a_cfg = AdapterConfig::new(4242, fast_spawn_spec());
        a_cfg.startup_health = health.clone();
        a_cfg.reader = Some(broken_reader.clone());
        let broken_adapter = WindowsControlAdapter::new(broken_launcher.clone(), a_cfg);

        assert!(!broken_reader.warm(None).await);
        assert!(
            broken_adapter
                .snapshot(SnapshotOptions::default())
                .await
                .is_none()
        );
        assert_eq!(
            broken_adapter
                .matches(TargetOptions {
                    window: win_token(),
                    control: sample_control(),
                    at: None,
                    signal: None,
                    check: None,
                })
                .await,
            MatchOutcome::Mismatch
        );
        assert_eq!(
            broken_adapter
                .press(TargetOptions {
                    window: win_token(),
                    control: sample_control(),
                    at: None,
                    signal: None,
                    check: None,
                })
                .await,
            PressOutcome::Failed
        );
        assert!(!broken_reader.warm(None).await);
        assert_eq!(broken_launcher.count(), MAX_STARTUP_FAILURES as usize);
    }

    #[tokio::test]
    async fn keys_reader_cancels_named_walk_and_closes_on_idle() {
        let launcher = Arc::new(FakeLauncher::new());
        let mut cfg = KeysConfig::new(4242, fast_spawn_spec());
        cfg.idle_timeout = Duration::from_millis(60);
        let names = WindowsKeysReader::new(launcher.clone(), cfg);

        let controller = AbortController::new();
        let task = tokio::spawn({
            let names = names.clone();
            let sig = controller.signal();
            async move { names.snapshot(Some(sig)).await }
        });
        wait_for_children(&launcher, 1).await;
        let child = launcher.child(0);
        controller.abort();
        assert!(task.await.unwrap().is_none());
        assert!(child.killed());

        // Background `at` lookup stays off the persistent names reader
        let at_pt = ScreenPoint { x: -800, y: 400 };
        let bg_launcher = Arc::new(FakeLauncher::new());
        let bg_adapter = make_adapter(bg_launcher.clone());
        let bg_task = tokio::spawn(async move {
            bg_adapter
                .snapshot(SnapshotOptions {
                    named: true,
                    at: Some(at_pt),
                    signal: None,
                })
                .await
        });
        wait_for_children(&bg_launcher, 1).await;
        let bg_child = bg_launcher.last();
        let bg_req: Value = serde_json::from_str(&bg_child.lines()[0]).unwrap();
        assert_eq!(bg_req["at"], serde_json::json!({ "x": -800, "y": 400 }));
        assert_eq!(bg_req["named"], Value::Bool(true));
        bg_child.send_json_split(&sample_snapshot());
        bg_child.close(Some(0));
        assert!(bg_task.await.unwrap().is_some());

        // Malformed JSON kills and replaces a persistent reader
        let idle_launcher = Arc::new(FakeLauncher::new());
        idle_launcher
            .auto_reply_ready
            .store(true, Ordering::Release);
        let mut idle_cfg = KeysConfig::new(4242, fast_spawn_spec());
        idle_cfg.idle_timeout = Duration::from_millis(50);
        let idle_reader = WindowsKeysReader::new(idle_launcher.clone(), idle_cfg);
        assert!(idle_reader.warm(None).await);
        assert!(!idle_launcher.last().killed());
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(idle_launcher.last().killed());

        // Malformed reply on a fresh reader kills it immediately
        let bad_launcher = Arc::new(FakeLauncher::new());
        let mut bad_cfg = KeysConfig::new(4242, fast_spawn_spec());
        bad_cfg.ready_timeout = Duration::from_millis(150);
        bad_cfg.startup_timeout = Duration::from_millis(150);
        let bad_reader = WindowsKeysReader::new(bad_launcher.clone(), bad_cfg);
        let bad_task = tokio::spawn({
            let bad_reader = bad_reader.clone();
            async move { bad_reader.warm(None).await }
        });
        wait_for_children(&bad_launcher, 1).await;
        bad_launcher.last().send_raw("no JSON\n");
        assert!(!bad_task.await.unwrap());
        assert!(bad_launcher.last().killed());
    }
}
