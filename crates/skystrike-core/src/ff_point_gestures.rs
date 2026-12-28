//! Dexter pointer lane: protocol-106 MessagePack wire codec, pure gesture
//! classification & command emission, URL/privacy validation, virtual cursor
//! rendering, request pacing, and session runner.
//!
//! Clean-room pure-Rust port of Freefall's `freefall/point/`:
//! - `wire.py` — strict MessagePack (protocol 106) encoder & decoder
//! - `gestures.py` — step-row gesture classifier, coordinate mapping, and
//!   stateful [`Lane`] turning gestures into Freefall DSL command lines
//! - `dexter.py` — [`check_url`], [`is_loopback`], [`cleartext_remote`],
//!   [`lit_bbox`], [`draw_cursor`], [`StepPacer`], [`probe`], and
//!   [`DexterPointer`] session state machine
//!
//! Zero new dependencies (uses only `std`, `serde`, and `thiserror`), zero
//! `unsafe`. All URL errors redact the input URL so credentials can never leak
//! into logs or error messages.

use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::net::IpAddr;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

// ---------------------------------------------------------------------------
// Protocol & gesture constants
// ---------------------------------------------------------------------------

/// dexter-server wire protocol version spoken by this client.
pub const PROTOCOL_VERSION: u32 = 106;

/// Number of numeric fields in a state vector (`x, y, left, right, scroll`).
pub const STATE_WIDTH: usize = 5;

/// Number of numeric fields in an action row (`x, y, left, right, scroll`).
pub const ROW_WIDTH: usize = 5;

/// Field names for each element of an [`ActionRow`].
pub const ROW_FIELDS: [&str; ROW_WIDTH] = ["x", "y", "left", "right", "scroll"];

/// Maximum number of action rows accepted in a single `actions` message.
pub const MAX_ROWS: usize = 64;

/// Maximum permitted `scroll_gain` in `server_config`.
pub const MAX_SCROLL_GAIN: f64 = 100.0;

/// Maximum length of a valid session identifier (`^[A-Za-z0-9_-]{1,64}$`).
pub const MAX_SESSION_ID_LEN: usize = 64;

/// Maximum absolute coordinate or dimension accepted in a wire [`Rect`].
pub const MAX_RECT_COORD: i64 = 1 << 20;

/// Maximum safe integer bound (`2^53`) enforced by strict wire decoding.
pub const MAX_SAFE_INT: i64 = 1i64 << 53;

/// Maximum characters kept from a `view_refused` reason string.
pub const MAX_VIEW_REFUSED_LEN: usize = 300;

/// Maximum nesting depth permitted by the MessagePack decoder.
const MAX_MSGPACK_DEPTH: usize = 16;

/// Maximum element/entry count allowed when decoding MessagePack containers.
const MAX_MSGPACK_CONTAINER_LEN: usize = 1024;

/// Moves smaller than this Manhattan distance (px) are suppressed.
pub const MOVE_MIN_PX: i32 = 3;

/// A hold released closer than this Manhattan distance (px) becomes a `click`.
pub const DRAG_MIN_PX: i32 = 4;

/// One wheel line in Freefall's scroll grammar (`EventPlan.scrollPxPerLine`).
pub const SCROLL_PX: i32 = 40;

/// Maximum scroll ticks emitted from one step (client posts `Int32` pixels).
pub const MAX_SCROLL_TICKS: i32 = 500;

/// JPEG quality sent to dexter-server (matches Dexter's own client).
pub const JPEG_QUALITY: u8 = 50;

/// Grayscale luminance threshold (`v > LIT`) used by [`lit_bbox`].
pub const LIT: u8 = 24;

/// Timeout for the initial `warmup_done` response (kernel compilation).
pub const WARMUP_TIMEOUT_S: f64 = 240.0;

/// Timeout waiting for final command acknowledgement at session teardown.
pub const STEP_TIMEOUT_S: f64 = 10.0;

/// Timeout for WebSocket open and handshake messages.
pub const OPEN_TIMEOUT_S: f64 = 10.0;

/// Timeout waiting for `session_ended` during teardown.
pub const SESSION_END_TIMEOUT_S: f64 = 2.0;

/// Default maximum wall-clock duration for a single `point` instruction.
pub const DEFAULT_MAX_SECONDS: f64 = 20.0;

/// Default maximum click-like commands (`click`, `double`, `drag`) per instruction.
pub const DEFAULT_MAX_PRESSES: usize = 2;

/// Default maximum `scroll` commands per instruction.
pub const DEFAULT_MAX_SCROLLS: usize = 10;

/// Default client package version sent in the `config` handshake.
pub const DEFAULT_PACKAGE_VERSION: &str = "freefall";

/// Virtual cursor arrow polygon relative to the cursor tip `(0, 0)`.
pub const CURSOR: [(i32, i32); 7] = [
    (0, 0),
    (0, 17),
    (4, 13),
    (7, 20),
    (10, 19),
    (7, 12),
    (12, 12),
];

/// Command verbs counted against the press limit and dry-run `stop_after_press`.
pub const PRESSES: [&str; 4] = ["click", "double", "drag", "scroll"];

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// The server sent a malformed, out-of-range, or unexpected wire message, or
/// the caller tried to encode an invalid client message.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{0}")]
pub struct WireError(pub String);

impl WireError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

/// Bad pointer configuration, URL validation failure, or unusable server.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{0}")]
pub struct PointerError(pub String);

impl PointerError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

impl From<WireError> for PointerError {
    fn from(err: WireError) -> Self {
        Self(err.0)
    }
}

// ---------------------------------------------------------------------------
// Wire data types (wire.py)
// ---------------------------------------------------------------------------

/// Five-element mouse state or action row: `[x, y, left, right, scroll]`.
///
/// - `x`, `y`: position in `0.0..=1.0` of the capture rectangle.
/// - `left`, `right`: button press levels in `0.0..=1.0`.
/// - `scroll`: signed scroll level in `-1.0..=1.0` (`+` up, `-` down).
pub type ActionRow = [f64; ROW_WIDTH];

/// Integer rectangle in frame pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl Rect {
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }

    /// Returns whether this rectangle fits completely inside `0..width x 0..height`.
    pub fn fits_within(&self, width: u32, height: u32) -> bool {
        if self.x < 0 || self.y < 0 || self.w < 1 || self.h < 1 {
            return false;
        }
        let right = i64::from(self.x) + i64::from(self.w);
        let bottom = i64::from(self.y) + i64::from(self.h);
        right <= i64::from(width) && bottom <= i64::from(height)
    }

    /// Converts this rectangle into a MessagePack map `{"x", "y", "w", "h"}`.
    #[cfg(test)]
    fn to_msgpack_map(self) -> Vec<(&'static str, MsgPack)> {
        vec![
            ("x", MsgPack::Int(i64::from(self.x))),
            ("y", MsgPack::Int(i64::from(self.y))),
            ("w", MsgPack::Int(i64::from(self.w))),
            ("h", MsgPack::Int(i64::from(self.h))),
        ]
    }
}

/// Optional status reported by a dexter-server `actions` message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StepStatus {
    None,
    Complete,
    Impossible,
}

impl StepStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Complete => "complete",
            Self::Impossible => "impossible",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "none" => Some(Self::None),
            "complete" => Some(Self::Complete),
            "impossible" => Some(Self::Impossible),
            _ => None,
        }
    }
}

/// Server configuration returned in response to `config`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServerConfig {
    pub control_hz: u32,
    pub request_stride: u32,
    pub images_per_request: u32,
    pub image_stride: u32,
    pub image_on_every_capture: bool,
    pub button_threshold: f64,
    pub cursor_deadzone: f64,
    pub scroll_threshold: f64,
    pub scroll_gain: f64,
    pub combine: String,
    pub model: Option<String>,
}

/// One action step returned by dexter-server.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Actions {
    pub session_id: String,
    pub rows: Vec<ActionRow>,
    pub first_frame_id: i64,
    pub read_frame_id: i64,
    pub inference_ms: f64,
    pub step_status: Option<StepStatus>,
}

/// Decoded server-to-client message (protocol 106).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ServerMessage {
    ServerConfig(ServerConfig),
    ViewSet(Rect),
    ViewRefused(String),
    WarmupDone,
    Keepalive,
    SessionReady(String),
    SessionEnded(String),
    ObsAck { session_id: String, frame_id: i64 },
    Actions(Actions),
}

impl ServerMessage {
    /// Returns the wire `type` tag for this message.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::ServerConfig(_) => "server_config",
            Self::ViewSet(_) => "view_set",
            Self::ViewRefused(_) => "view_refused",
            Self::WarmupDone => "warmup_done",
            Self::Keepalive => "keepalive",
            Self::SessionReady(_) => "session_ready",
            Self::SessionEnded(_) => "session_ended",
            Self::ObsAck { .. } => "obs_ack",
            Self::Actions(_) => "actions",
        }
    }
}

/// Returns whether `session_id` matches `^[A-Za-z0-9_-]{1,64}$`.
pub fn is_valid_session_id(session_id: &str) -> bool {
    !session_id.is_empty()
        && session_id.len() <= MAX_SESSION_ID_LEN
        && session_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

// ---------------------------------------------------------------------------
// Minimal strict MessagePack codec (zero external dependencies)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum MsgPack {
    Nil,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    Str(String),
    Bin(Vec<u8>),
    Array(Vec<MsgPack>),
    Map(BTreeMap<String, MsgPack>),
}

fn mp_write_uint(out: &mut Vec<u8>, v: u64) {
    if v <= 0x7f {
        out.push(v as u8);
    } else if v <= u8::MAX as u64 {
        out.push(0xcc);
        out.push(v as u8);
    } else if v <= u16::MAX as u64 {
        out.push(0xcd);
        out.extend_from_slice(&(v as u16).to_be_bytes());
    } else if v <= u32::MAX as u64 {
        out.push(0xce);
        out.extend_from_slice(&(v as u32).to_be_bytes());
    } else {
        out.push(0xcf);
        out.extend_from_slice(&v.to_be_bytes());
    }
}

fn mp_write_int(out: &mut Vec<u8>, v: i64) {
    if v >= 0 {
        mp_write_uint(out, v as u64);
    } else if v >= -32 {
        out.push(v as i8 as u8);
    } else if v >= i8::MIN as i64 {
        out.push(0xd0);
        out.push(v as i8 as u8);
    } else if v >= i16::MIN as i64 {
        out.push(0xd1);
        out.extend_from_slice(&(v as i16).to_be_bytes());
    } else if v >= i32::MIN as i64 {
        out.push(0xd2);
        out.extend_from_slice(&(v as i32).to_be_bytes());
    } else {
        out.push(0xd3);
        out.extend_from_slice(&v.to_be_bytes());
    }
}

fn mp_write_str(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len();
    if len <= 31 {
        out.push(0xa0 | len as u8);
    } else if len <= u8::MAX as usize {
        out.push(0xd9);
        out.push(len as u8);
    } else if len <= u16::MAX as usize {
        out.push(0xda);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0xdb);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    }
    out.extend_from_slice(bytes);
}

fn mp_write_bin(out: &mut Vec<u8>, bytes: &[u8]) {
    let len = bytes.len();
    if len <= u8::MAX as usize {
        out.push(0xc4);
        out.push(len as u8);
    } else if len <= u16::MAX as usize {
        out.push(0xc5);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0xc6);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    }
    out.extend_from_slice(bytes);
}

fn mp_write_array_header(out: &mut Vec<u8>, len: usize) {
    if len <= 15 {
        out.push(0x90 | len as u8);
    } else if len <= u16::MAX as usize {
        out.push(0xdc);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0xdd);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    }
}

fn mp_write_map_header(out: &mut Vec<u8>, len: usize) {
    if len <= 15 {
        out.push(0x80 | len as u8);
    } else if len <= u16::MAX as usize {
        out.push(0xde);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0xdf);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    }
}

fn mp_write_bool(out: &mut Vec<u8>, v: bool) {
    out.push(if v { 0xc3 } else { 0xc2 });
}

fn mp_write_float(out: &mut Vec<u8>, v: f64) {
    out.push(0xcb);
    out.extend_from_slice(&v.to_be_bytes());
}

fn mp_write_rect(out: &mut Vec<u8>, rect: Rect) {
    mp_write_map_header(out, 4);
    mp_write_str(out, "x");
    mp_write_int(out, i64::from(rect.x));
    mp_write_str(out, "y");
    mp_write_int(out, i64::from(rect.y));
    mp_write_str(out, "w");
    mp_write_int(out, i64::from(rect.w));
    mp_write_str(out, "h");
    mp_write_int(out, i64::from(rect.h));
}

#[cfg(test)]
fn mp_write_value(out: &mut Vec<u8>, value: &MsgPack) {
    match value {
        MsgPack::Nil => out.push(0xc0),
        MsgPack::Bool(v) => mp_write_bool(out, *v),
        MsgPack::Int(v) => mp_write_int(out, *v),
        MsgPack::UInt(v) => mp_write_uint(out, *v),
        MsgPack::Float(v) => mp_write_float(out, *v),
        MsgPack::Str(s) => mp_write_str(out, s),
        MsgPack::Bin(b) => mp_write_bin(out, b),
        MsgPack::Array(items) => {
            mp_write_array_header(out, items.len());
            for item in items {
                mp_write_value(out, item);
            }
        }
        MsgPack::Map(map) => {
            mp_write_map_header(out, map.len());
            for (k, v) in map {
                mp_write_str(out, k);
                mp_write_value(out, v);
            }
        }
    }
}

#[cfg(test)]
fn pack_map(kind: &str, fields: Vec<(&str, MsgPack)>) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 + fields.len() * 16);
    mp_write_map_header(&mut out, 1 + fields.len());
    mp_write_str(&mut out, "type");
    mp_write_str(&mut out, kind);
    for (k, v) in fields {
        mp_write_str(&mut out, k);
        mp_write_value(&mut out, &v);
    }
    out
}

struct MpReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> MpReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_byte(&mut self) -> Result<u8, WireError> {
        let b = *self
            .data
            .get(self.pos)
            .ok_or_else(|| WireError::new("not msgpack"))?;
        self.pos += 1;
        Ok(b)
    }

    fn read_slice(&mut self, n: usize) -> Result<&'a [u8], WireError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| WireError::new("not msgpack"))?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| WireError::new("not msgpack"))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, WireError> {
        self.read_byte()
    }

    fn read_u16(&mut self) -> Result<u16, WireError> {
        let b = self.read_slice(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, WireError> {
        let b = self.read_slice(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, WireError> {
        let b = self.read_slice(8)?;
        Ok(u64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i8(&mut self) -> Result<i8, WireError> {
        Ok(self.read_byte()? as i8)
    }

    fn read_i16(&mut self) -> Result<i16, WireError> {
        let b = self.read_slice(2)?;
        Ok(i16::from_be_bytes([b[0], b[1]]))
    }

    fn read_i32(&mut self) -> Result<i32, WireError> {
        let b = self.read_slice(4)?;
        Ok(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i64(&mut self) -> Result<i64, WireError> {
        let b = self.read_slice(8)?;
        Ok(i64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_str_len(&mut self, len: usize) -> Result<String, WireError> {
        let bytes = self.read_slice(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|_| WireError::new("not msgpack"))
    }

    fn read_bin_len(&mut self, len: usize) -> Result<Vec<u8>, WireError> {
        Ok(self.read_slice(len)?.to_vec())
    }

    fn read_array(&mut self, len: usize, depth: usize) -> Result<MsgPack, WireError> {
        if len > MAX_MSGPACK_CONTAINER_LEN || len > self.remaining() {
            return Err(WireError::new("not msgpack"));
        }
        let mut items = Vec::with_capacity(len);
        for _ in 0..len {
            items.push(self.read_value(depth + 1)?);
        }
        Ok(MsgPack::Array(items))
    }

    fn read_map(&mut self, len: usize, depth: usize) -> Result<MsgPack, WireError> {
        if len > MAX_MSGPACK_CONTAINER_LEN || len.saturating_mul(2) > self.remaining() {
            return Err(WireError::new("not msgpack"));
        }
        let mut map = BTreeMap::new();
        for _ in 0..len {
            let key = match self.read_value(depth + 1)? {
                MsgPack::Str(s) => s,
                _ => return Err(WireError::new("not msgpack")),
            };
            let val = self.read_value(depth + 1)?;
            if map.insert(key, val).is_some() {
                return Err(WireError::new("not msgpack"));
            }
        }
        Ok(MsgPack::Map(map))
    }

    fn read_value(&mut self, depth: usize) -> Result<MsgPack, WireError> {
        if depth > MAX_MSGPACK_DEPTH {
            return Err(WireError::new("not msgpack"));
        }
        let marker = self.read_byte()?;
        match marker {
            0x00..=0x7f => Ok(MsgPack::Int(i64::from(marker))),
            0x80..=0x8f => self.read_map((marker & 0x0f) as usize, depth),
            0x90..=0x9f => self.read_array((marker & 0x0f) as usize, depth),
            0xa0..=0xbf => Ok(MsgPack::Str(self.read_str_len((marker & 0x1f) as usize)?)),
            0xc0 => Ok(MsgPack::Nil),
            0xc1 => Err(WireError::new("not msgpack")), // never used
            0xc2 => Ok(MsgPack::Bool(false)),
            0xc3 => Ok(MsgPack::Bool(true)),
            0xc4 => {
                let n = self.read_u8()? as usize;
                Ok(MsgPack::Bin(self.read_bin_len(n)?))
            }
            0xc5 => {
                let n = self.read_u16()? as usize;
                Ok(MsgPack::Bin(self.read_bin_len(n)?))
            }
            0xc6 => {
                let n = self.read_u32()? as usize;
                Ok(MsgPack::Bin(self.read_bin_len(n)?))
            }
            0xca => {
                let bits = self.read_u32()?;
                Ok(MsgPack::Float(f64::from(f32::from_bits(bits))))
            }
            0xcb => {
                let bits = self.read_u64()?;
                Ok(MsgPack::Float(f64::from_bits(bits)))
            }
            0xcc => Ok(MsgPack::Int(i64::from(self.read_u8()?))),
            0xcd => Ok(MsgPack::Int(i64::from(self.read_u16()?))),
            0xce => Ok(MsgPack::Int(i64::from(self.read_u32()?))),
            0xcf => {
                let v = self.read_u64()?;
                if let Ok(i) = i64::try_from(v) {
                    Ok(MsgPack::Int(i))
                } else {
                    Ok(MsgPack::UInt(v))
                }
            }
            0xd0 => Ok(MsgPack::Int(i64::from(self.read_i8()?))),
            0xd1 => Ok(MsgPack::Int(i64::from(self.read_i16()?))),
            0xd2 => Ok(MsgPack::Int(i64::from(self.read_i32()?))),
            0xd3 => Ok(MsgPack::Int(self.read_i64()?)),
            0xd9 => {
                let n = self.read_u8()? as usize;
                Ok(MsgPack::Str(self.read_str_len(n)?))
            }
            0xda => {
                let n = self.read_u16()? as usize;
                Ok(MsgPack::Str(self.read_str_len(n)?))
            }
            0xdb => {
                let n = self.read_u32()? as usize;
                Ok(MsgPack::Str(self.read_str_len(n)?))
            }
            0xdc => {
                let n = self.read_u16()? as usize;
                self.read_array(n, depth)
            }
            0xdd => {
                let n = self.read_u32()? as usize;
                self.read_array(n, depth)
            }
            0xde => {
                let n = self.read_u16()? as usize;
                self.read_map(n, depth)
            }
            0xdf => {
                let n = self.read_u32()? as usize;
                self.read_map(n, depth)
            }
            0xe0..=0xff => Ok(MsgPack::Int(i64::from(marker as i8))),
            // Extension types (0xc7..=0xc9, 0xd4..=0xd8) are rejected.
            _ => Err(WireError::new("not msgpack")),
        }
    }
}

fn mp_decode(data: &[u8]) -> Result<MsgPack, WireError> {
    let mut reader = MpReader::new(data);
    let value = reader.read_value(0)?;
    if reader.remaining() != 0 {
        return Err(WireError::new("not msgpack"));
    }
    Ok(value)
}

// ---------------------------------------------------------------------------
// Wire encoding (wire.py)
// ---------------------------------------------------------------------------

/// Encodes the initial client `config` handshake message.
pub fn encode_config(package_version: &str) -> Vec<u8> {
    encode_config_with_platform(package_version, "macos")
}

/// Encodes the initial client `config` handshake message with an explicit platform tag.
pub fn encode_config_with_platform(package_version: &str, platform: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(96 + package_version.len() + platform.len());
    mp_write_map_header(&mut out, 5);
    mp_write_str(&mut out, "type");
    mp_write_str(&mut out, "config");
    mp_write_str(&mut out, "protocol_version");
    mp_write_int(&mut out, i64::from(PROTOCOL_VERSION));
    mp_write_str(&mut out, "package_version");
    mp_write_str(&mut out, package_version);
    mp_write_str(&mut out, "platform");
    mp_write_str(&mut out, platform);
    mp_write_str(&mut out, "features");
    mp_write_array_header(&mut out, 0);
    out
}

/// Encodes a `view` request specifying full display geometry and wanted crop.
pub fn encode_view(display: Rect, wanted: Rect) -> Vec<u8> {
    let mut out = Vec::with_capacity(96);
    mp_write_map_header(&mut out, 3);
    mp_write_str(&mut out, "type");
    mp_write_str(&mut out, "view");
    mp_write_str(&mut out, "display");
    mp_write_rect(&mut out, display);
    mp_write_str(&mut out, "wanted");
    mp_write_rect(&mut out, wanted);
    out
}

/// Encodes a `warmup` message carrying the initial JPEG frame.
pub fn encode_warmup(jpeg: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(28 + jpeg.len());
    mp_write_map_header(&mut out, 2);
    mp_write_str(&mut out, "type");
    mp_write_str(&mut out, "warmup");
    mp_write_str(&mut out, "frame");
    mp_write_bin(&mut out, jpeg);
    out
}

/// Encodes a `session_begin` or `session_end` message.
pub fn encode_session(kind: &str, session_id: &str) -> Result<Vec<u8>, WireError> {
    if (kind != "session_begin" && kind != "session_end") || !is_valid_session_id(session_id) {
        return Err(WireError::new("bad session message"));
    }
    let mut out = Vec::with_capacity(32 + kind.len() + session_id.len());
    mp_write_map_header(&mut out, 2);
    mp_write_str(&mut out, "type");
    mp_write_str(&mut out, kind);
    mp_write_str(&mut out, "session_id");
    mp_write_str(&mut out, session_id);
    Ok(out)
}

/// Encodes a `session_begin` message.
pub fn encode_session_begin(session_id: &str) -> Result<Vec<u8>, WireError> {
    encode_session("session_begin", session_id)
}

/// Encodes a `session_end` message.
pub fn encode_session_end(session_id: &str) -> Result<Vec<u8>, WireError> {
    encode_session("session_end", session_id)
}

/// Encodes an `instruction` message for a started session.
pub fn encode_instruction(
    session_id: &str,
    text: &str,
    frame_id: i64,
) -> Result<Vec<u8>, WireError> {
    if text.trim().is_empty() {
        return Err(WireError::new("blank instruction"));
    }
    let mut out = Vec::with_capacity(64 + session_id.len() + text.len());
    mp_write_map_header(&mut out, 4);
    mp_write_str(&mut out, "type");
    mp_write_str(&mut out, "instruction");
    mp_write_str(&mut out, "session_id");
    mp_write_str(&mut out, session_id);
    mp_write_str(&mut out, "text");
    mp_write_str(&mut out, text);
    mp_write_str(&mut out, "frame_id");
    mp_write_int(&mut out, frame_id);
    Ok(out)
}

/// Encodes an `obs` observation message with frame JPEG, 5-element state, and request flag.
pub fn encode_obs(
    session_id: &str,
    jpeg: &[u8],
    state: &[f64],
    frame_id: i64,
    t: f64,
    request: bool,
) -> Result<Vec<u8>, WireError> {
    if state.len() != STATE_WIDTH {
        return Err(WireError::new("state needs 5 values"));
    }
    let mut out = Vec::with_capacity(128 + session_id.len() + jpeg.len());
    mp_write_map_header(&mut out, 7);
    mp_write_str(&mut out, "type");
    mp_write_str(&mut out, "obs");
    mp_write_str(&mut out, "session_id");
    mp_write_str(&mut out, session_id);
    mp_write_str(&mut out, "frame");
    mp_write_bin(&mut out, jpeg);
    mp_write_str(&mut out, "state");
    mp_write_array_header(&mut out, state.len());
    for &v in state {
        mp_write_float(&mut out, v);
    }
    mp_write_str(&mut out, "frame_id");
    mp_write_int(&mut out, frame_id);
    mp_write_str(&mut out, "t");
    mp_write_float(&mut out, t);
    mp_write_str(&mut out, "request");
    mp_write_bool(&mut out, request);
    Ok(out)
}

/// Encodes a `keepalive` message.
pub fn encode_keepalive() -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    mp_write_map_header(&mut out, 1);
    mp_write_str(&mut out, "type");
    mp_write_str(&mut out, "keepalive");
    out
}

// ---------------------------------------------------------------------------
// Strict wire decoding (wire.py)
// ---------------------------------------------------------------------------

type MpMap = BTreeMap<String, MsgPack>;

fn field<'a>(map: &'a MpMap, name: &str) -> Result<&'a MsgPack, WireError> {
    map.get(name)
        .ok_or_else(|| WireError::new(format!("missing field '{name}'")))
}

fn field_str<'a>(map: &'a MpMap, name: &str) -> Result<&'a str, WireError> {
    match field(map, name)? {
        MsgPack::Str(s) => Ok(s.as_str()),
        _ => Err(WireError::new(format!("field '{name}' has the wrong type"))),
    }
}

fn field_bool(map: &MpMap, name: &str) -> Result<bool, WireError> {
    match field(map, name)? {
        MsgPack::Bool(b) => Ok(*b),
        _ => Err(WireError::new(format!("field '{name}' has the wrong type"))),
    }
}

fn field_map<'a>(map: &'a MpMap, name: &str) -> Result<&'a MpMap, WireError> {
    match field(map, name)? {
        MsgPack::Map(m) => Ok(m),
        _ => Err(WireError::new(format!("field '{name}' has the wrong type"))),
    }
}

fn field_array<'a>(map: &'a MpMap, name: &str) -> Result<&'a [MsgPack], WireError> {
    match field(map, name)? {
        MsgPack::Array(a) => Ok(a.as_slice()),
        _ => Err(WireError::new(format!("field '{name}' has the wrong type"))),
    }
}

fn field_int(map: &MpMap, name: &str, low: i64, high: i64) -> Result<i64, WireError> {
    let val = match field(map, name)? {
        MsgPack::Int(v) => *v,
        MsgPack::UInt(_) => return Err(WireError::new(format!("field '{name}' out of range"))),
        _ => return Err(WireError::new(format!("field '{name}' has the wrong type"))),
    };
    if val < low || val > high {
        return Err(WireError::new(format!("field '{name}' out of range")));
    }
    Ok(val)
}

fn field_num(map: &MpMap, name: &str) -> Result<f64, WireError> {
    let v = match field(map, name)? {
        MsgPack::Int(i) => *i as f64,
        MsgPack::UInt(u) => *u as f64,
        MsgPack::Float(f) => *f,
        _ => {
            return Err(WireError::new(format!(
                "field '{name}' must be a finite number"
            )));
        }
    };
    if !v.is_finite() {
        return Err(WireError::new(format!(
            "field '{name}' must be a finite number"
        )));
    }
    Ok(v)
}

fn check_level(value: &MsgPack, name: &str) -> Result<f64, WireError> {
    let v = match value {
        MsgPack::Int(i) => *i as f64,
        MsgPack::UInt(u) => *u as f64,
        MsgPack::Float(f) => *f,
        _ => {
            return Err(WireError::new(format!(
                "field '{name}' must be a finite number"
            )));
        }
    };
    if !v.is_finite() {
        return Err(WireError::new(format!(
            "field '{name}' must be a finite number"
        )));
    }
    let low = if name == "scroll" { -1.0 } else { 0.0 };
    if v < low || v > 1.0 {
        return Err(WireError::new(format!(
            "field '{name}' must be {low}..1, not {v}"
        )));
    }
    Ok(v)
}

fn field_unit(map: &MpMap, name: &str) -> Result<f64, WireError> {
    let v = field_num(map, name)?;
    if v < 0.0 || v > 1.0 {
        return Err(WireError::new(format!(
            "field '{name}' must be 0..1, not {v}"
        )));
    }
    Ok(v)
}

fn field_gain(map: &MpMap, name: &str) -> Result<f64, WireError> {
    let v = field_num(map, name)?;
    if v < 0.0 || v > MAX_SCROLL_GAIN {
        return Err(WireError::new(format!(
            "field '{name}' must be 0..{MAX_SCROLL_GAIN}, not {v}"
        )));
    }
    Ok(v)
}

fn decode_rect(map: &MpMap) -> Result<Rect, WireError> {
    let x = field_int(map, "x", -MAX_RECT_COORD, MAX_RECT_COORD)? as i32;
    let y = field_int(map, "y", -MAX_RECT_COORD, MAX_RECT_COORD)? as i32;
    let w = field_int(map, "w", -MAX_RECT_COORD, MAX_RECT_COORD)? as i32;
    let h = field_int(map, "h", -MAX_RECT_COORD, MAX_RECT_COORD)? as i32;
    if w < 1 || h < 1 {
        return Err(WireError::new("rect needs a positive size"));
    }
    Ok(Rect { x, y, w, h })
}

fn decode_session_id(map: &MpMap) -> Result<String, WireError> {
    let sid = field_str(map, "session_id")?;
    if !is_valid_session_id(sid) {
        return Err(WireError::new("bad session id"));
    }
    Ok(sid.to_owned())
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => s[..idx].to_owned(),
        None => s.to_owned(),
    }
}

/// Strictly decodes one binary MessagePack message from dexter-server.
pub fn decode_server_message(data: &[u8]) -> Result<ServerMessage, WireError> {
    let root = mp_decode(data)?;
    let map = match &root {
        MsgPack::Map(m) => m,
        _ => return Err(WireError::new("missing field 'type'")),
    };
    let kind = field_str(map, "type")?;
    match kind {
        "server_config" => {
            let proto = map.get("protocol_version");
            let valid_proto =
                matches!(proto, Some(MsgPack::Int(v)) if *v == i64::from(PROTOCOL_VERSION));
            if !valid_proto {
                return Err(WireError::new(format!(
                    "server speaks protocol {proto:?}, this client {PROTOCOL_VERSION}"
                )));
            }
            let sched = field_map(map, "image_schedule")?;
            let play = field_map(map, "play")?;
            let combine = field_map(map, "combine")?;
            let model = match map.get("model") {
                Some(MsgPack::Str(s)) => Some(s.clone()),
                _ => None,
            };
            Ok(ServerMessage::ServerConfig(ServerConfig {
                control_hz: field_int(map, "control_hz", 1, 240)? as u32,
                request_stride: field_int(sched, "request_stride", 1, 1000)? as u32,
                images_per_request: field_int(sched, "images_per_request", 1, 1000)? as u32,
                image_stride: field_int(sched, "image_stride", 1, 1000)? as u32,
                image_on_every_capture: field_bool(sched, "image_on_every_capture")?,
                button_threshold: field_unit(play, "button_threshold")?,
                cursor_deadzone: field_unit(play, "cursor_deadzone")?,
                scroll_threshold: field_unit(play, "scroll_threshold")?,
                scroll_gain: field_gain(play, "scroll_gain")?,
                combine: field_str(combine, "name")?.to_owned(),
                model,
            }))
        }
        "view_set" => Ok(ServerMessage::ViewSet(decode_rect(field_map(
            map, "capture",
        )?)?)),
        "view_refused" => Ok(ServerMessage::ViewRefused(truncate_chars(
            field_str(map, "reason")?,
            MAX_VIEW_REFUSED_LEN,
        ))),
        "warmup_done" => Ok(ServerMessage::WarmupDone),
        "keepalive" => Ok(ServerMessage::Keepalive),
        "session_ready" => Ok(ServerMessage::SessionReady(decode_session_id(map)?)),
        "session_ended" => Ok(ServerMessage::SessionEnded(decode_session_id(map)?)),
        "obs_ack" => Ok(ServerMessage::ObsAck {
            session_id: decode_session_id(map)?,
            frame_id: field_int(map, "frame_id", -MAX_SAFE_INT, MAX_SAFE_INT)?,
        }),
        "actions" => {
            let raw_rows = field_array(map, "rows")?;
            if raw_rows.is_empty() || raw_rows.len() > MAX_ROWS {
                return Err(WireError::new("actions need 1 to 64 rows"));
            }
            let mut parsed = Vec::with_capacity(raw_rows.len());
            for row in raw_rows {
                let elems = match row {
                    MsgPack::Array(a) if a.len() == ROW_WIDTH => a,
                    _ => return Err(WireError::new("an action row needs 5 values")),
                };
                let mut out_row = [0.0f64; ROW_WIDTH];
                for (i, name) in ROW_FIELDS.iter().enumerate() {
                    out_row[i] = check_level(&elems[i], name)?;
                }
                parsed.push(out_row);
            }
            let step_status = match map.get("step_status") {
                None | Some(MsgPack::Nil) => None,
                Some(MsgPack::Str(s)) => match StepStatus::parse(s) {
                    Some(status) => Some(status),
                    None => {
                        return Err(WireError::new(format!("unknown step_status '{s}'")));
                    }
                },
                Some(other) => {
                    return Err(WireError::new(format!("unknown step_status {other:?}")));
                }
            };
            let first_frame_id = field_int(map, "first_frame_id", -MAX_SAFE_INT, MAX_SAFE_INT)?;
            let read_frame_id = field_int(map, "read_frame_id", -MAX_SAFE_INT, MAX_SAFE_INT)?;
            let inference_ms = field_num(map, "inference_ms")?;
            let session_id = decode_session_id(map)?;
            if first_frame_id <= read_frame_id {
                return Err(WireError::new("first_frame_id must be after read_frame_id"));
            }
            Ok(ServerMessage::Actions(Actions {
                session_id,
                rows: parsed,
                first_frame_id,
                read_frame_id,
                inference_ms,
                step_status,
            }))
        }
        other => Err(WireError::new(format!("unexpected message '{other}'"))),
    }
}

// ---------------------------------------------------------------------------
// Gesture classification & Freefall command emission (gestures.py)
// ---------------------------------------------------------------------------

/// Gesture recognized from one dexter-server step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GestureKind {
    Move,
    Hold,
    Release,
    Click,
    Double,
    Right,
    Scroll,
}

impl GestureKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Move => "move",
            Self::Hold => "hold",
            Self::Release => "release",
            Self::Click => "click",
            Self::Double => "double",
            Self::Right => "right",
            Self::Scroll => "scroll",
        }
    }
}

/// One classified pointer gesture targeting normalized coordinates `0..=1`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gesture {
    pub kind: GestureKind,
    /// Target X coordinate in `0.0..=1.0` of the capture rectangle.
    pub x: f64,
    /// Target Y coordinate in `0.0..=1.0` of the capture rectangle.
    pub y: f64,
    /// Scroll wheel lines (`+` up, `-` down); `0` for non-scroll gestures.
    pub ticks: i32,
}

impl Gesture {
    pub const fn new(kind: GestureKind, x: f64, y: f64) -> Self {
        Self {
            kind,
            x,
            y,
            ticks: 0,
        }
    }

    pub const fn scroll(x: f64, y: f64, ticks: i32) -> Self {
        Self {
            kind: GestureKind::Scroll,
            x,
            y,
            ticks,
        }
    }
}

/// Classifies the gesture represented by one step's action rows, given whether
/// the left mouse button was already held before this step.
///
/// Returns `None` if `rows` is empty.
pub fn classify(
    rows: &[ActionRow],
    held: bool,
    button_threshold: f64,
    scroll_threshold: f64,
    scroll_gain: f64,
) -> Option<Gesture> {
    let last = rows.last()?;
    let (x, y) = (last[0], last[1]);
    if rows.iter().any(|r| r[3] > button_threshold) {
        return Some(Gesture::new(GestureKind::Right, x, y));
    }
    let scroll: f64 = rows
        .iter()
        .filter(|r| r[4].abs() >= scroll_threshold)
        .map(|r| r[4])
        .sum::<f64>()
        * scroll_gain;
    if scroll != 0.0 && scroll.is_finite() {
        let truncated = scroll.trunc();
        let raw_ticks = if truncated == 0.0 {
            if scroll > 0.0 { 1 } else { -1 }
        } else {
            truncated.clamp(-(MAX_SCROLL_TICKS as f64), MAX_SCROLL_TICKS as f64) as i32
        };
        let ticks = raw_ticks.clamp(-MAX_SCROLL_TICKS, MAX_SCROLL_TICKS);
        return Some(Gesture::scroll(x, y, ticks));
    }
    let mut presses = 0usize;
    let mut before = held;
    let mut all_left = true;
    let mut first_left = false;
    for (idx, r) in rows.iter().enumerate() {
        let now = r[2] > button_threshold;
        if idx == 0 {
            first_left = now;
        }
        if !now {
            all_left = false;
        }
        if now && !before {
            presses += 1;
        }
        before = now;
    }
    if presses >= 2 {
        return Some(Gesture::new(GestureKind::Double, x, y));
    }
    if all_left {
        return Some(Gesture::new(GestureKind::Hold, x, y));
    }
    if held {
        return Some(Gesture::new(GestureKind::Release, x, y));
    }
    if first_left || presses > 0 {
        return Some(Gesture::new(GestureKind::Click, x, y));
    }
    Some(Gesture::new(GestureKind::Move, x, y))
}

/// Convenience wrapper for [`classify`] using default thresholds (`0.5, 0.5, 1.0`).
pub fn classify_default(rows: &[ActionRow], held: bool) -> Option<Gesture> {
    classify(rows, held, 0.5, 0.5, 1.0)
}

/// Maps normalized `(x, y)` in `0.0..=1.0` of `capture` to frame pixel
/// coordinates, matching Python's round-half-to-even semantics and clamping to
/// the last pixel inside `capture`.
pub fn to_px(x: f64, y: f64, capture: Rect) -> (i32, i32) {
    let cx = x.clamp(0.0, 1.0);
    let cy = y.clamp(0.0, 1.0);
    let px = (f64::from(capture.x) + cx * f64::from(capture.w)).round_ties_even() as i32;
    let py = (f64::from(capture.y) + cy * f64::from(capture.h)).round_ties_even() as i32;
    let max_x = capture.x + capture.w.saturating_sub(1);
    let max_y = capture.y + capture.h.saturating_sub(1);
    (px.min(max_x), py.min(max_y))
}

/// Stateful gesture-to-command translator.
///
/// A `hold` never emits a raw button-down command. It is recorded until a
/// matching `release`, which emits either `drag X1 Y1 X2 Y2` or `click X1 Y1`
/// (if released within [`DRAG_MIN_PX`]). Any intervening non-hold/non-release
/// gesture cancels the pending hold so a stopped run never leaves a button down.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lane {
    pub capture: Rect,
    pub cursor: Option<(i32, i32)>,
    pub hold_from: Option<(i32, i32)>,
    pub sent: Vec<String>,
}

impl Lane {
    pub fn new(capture: Rect) -> Self {
        Self::with_cursor(capture, None)
    }

    pub fn with_cursor(capture: Rect, cursor: Option<(i32, i32)>) -> Self {
        Self {
            capture,
            cursor,
            hold_from: None,
            sent: Vec::new(),
        }
    }

    /// Returns whether a left-button hold is currently pending.
    pub fn held(&self) -> bool {
        self.hold_from.is_some()
    }

    /// Converts one [`Gesture`] into zero or more Freefall DSL command lines.
    pub fn lines(&mut self, g: &Gesture) -> Vec<String> {
        let (mut x, mut y) = to_px(g.x, g.y, self.capture);
        let mut out: Vec<String> = Vec::with_capacity(1);
        match g.kind {
            GestureKind::Hold => {
                if self.hold_from.is_none() {
                    self.hold_from = Some((x, y));
                }
            }
            GestureKind::Release => {
                let (sx, sy) = self.hold_from.take().unwrap_or((x, y));
                if (sx - x).abs() + (sy - y).abs() < DRAG_MIN_PX {
                    x = sx;
                    y = sy;
                    out.push(format!("click {x} {y}"));
                } else {
                    out.push(format!("drag {sx} {sy} {x} {y}"));
                }
            }
            _ => {
                // Any other gesture while a hold is pending: drop the hold
                // (nothing was pressed) and run the new gesture.
                self.hold_from = None;
            }
        }
        match g.kind {
            GestureKind::Click => out.push(format!("click {x} {y}")),
            GestureKind::Double => out.push(format!("double {x} {y}")),
            GestureKind::Right => out.push(format!("click {x} {y} right")),
            GestureKind::Scroll => {
                let dy = -i64::from(g.ticks) * i64::from(SCROLL_PX);
                out.push(format!("scroll {x} {y} 0 {dy}"));
            }
            GestureKind::Move => {
                let far_enough = match self.cursor {
                    None => true,
                    Some((lx, ly)) => (lx - x).abs() + (ly - y).abs() >= MOVE_MIN_PX,
                };
                if far_enough {
                    out.push(format!("move {x} {y}"));
                }
            }
            GestureKind::Hold | GestureKind::Release => {}
        }
        // Pending holds and suppressed jitter leave the last commanded point alone.
        if !out.is_empty() {
            self.cursor = Some((x, y));
        }
        self.sent.extend(out.iter().cloned());
        out
    }
}

/// Returns `true` if either mouse button rises (`>= threshold`) at least twice
/// across `rows`, meaning the pacer should wait for the whole step before
/// asking for another one.
pub fn presses_twice(rows: &[ActionRow], threshold: f64) -> bool {
    for column in [2usize, 3usize] {
        let mut before = false;
        let mut rises = 0usize;
        for r in rows {
            let now = r[column] >= threshold;
            if now && !before {
                rises += 1;
                if rises >= 2 {
                    return true;
                }
            }
            before = now;
        }
    }
    false
}

/// Convenience wrapper for [`presses_twice`] using the default `0.5` threshold.
pub fn presses_twice_default(rows: &[ActionRow]) -> bool {
    presses_twice(rows, 0.5)
}

// ---------------------------------------------------------------------------
// URL validation & privacy helpers (dexter.py)
// ---------------------------------------------------------------------------

struct SplitUrl<'a> {
    scheme: &'a str,
    host: Option<&'a str>,
    path: &'a str,
    query: Option<&'a str>,
    fragment: Option<&'a str>,
    has_userinfo: bool,
}

fn split_url(url: &str) -> Result<SplitUrl<'_>, PointerError> {
    if url.is_empty()
        || url
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return Err(PointerError::new("dexter url is not a valid URL"));
    }
    let (without_frag, fragment) = match url.split_once('#') {
        Some((before, frag)) => (before, Some(frag)),
        None => (url, None),
    };
    let (without_query, query) = match without_frag.split_once('?') {
        Some((before, q)) => (before, Some(q)),
        None => (without_frag, None),
    };
    let (scheme, after_scheme) = match without_query.split_once("://") {
        Some((s, rest)) => (s, rest),
        None => {
            return Ok(SplitUrl {
                scheme: "",
                host: None,
                path: without_query,
                query,
                fragment,
                has_userinfo: false,
            });
        }
    };
    let (authority, path) = match after_scheme.find('/') {
        Some(idx) => (&after_scheme[..idx], &after_scheme[idx..]),
        None => (after_scheme, ""),
    };
    let (has_userinfo, hostport) = match authority.rsplit_once('@') {
        Some((_, hp)) => (true, hp),
        None => (false, authority),
    };
    let host = if hostport.is_empty() {
        None
    } else if hostport.starts_with('[') {
        let end = hostport
            .find(']')
            .ok_or_else(|| PointerError::new("dexter url is not a valid URL"))?;
        let inner = &hostport[1..end];
        if inner.is_empty() {
            return Err(PointerError::new("dexter url is not a valid URL"));
        }
        let rest = &hostport[end + 1..];
        if !rest.is_empty() {
            let port_str = rest
                .strip_prefix(':')
                .ok_or_else(|| PointerError::new("dexter url is not a valid URL"))?;
            if !port_str.is_empty() && port_str.parse::<u16>().is_err() {
                return Err(PointerError::new("dexter url is not a valid URL"));
            }
        }
        Some(inner)
    } else {
        match hostport.split_once(':') {
            Some((h, port_str)) => {
                if !port_str.is_empty() && port_str.parse::<u16>().is_err() {
                    return Err(PointerError::new("dexter url is not a valid URL"));
                }
                if h.is_empty() { None } else { Some(h) }
            }
            None => Some(hostport),
        }
    };
    Ok(SplitUrl {
        scheme,
        host,
        path,
        query,
        fragment,
        has_userinfo,
    })
}

/// Validates a dexter-server URL.
///
/// Errors **never** echo the URL (or its host/userinfo) because it may hold a
/// secret.
pub fn check_url(url: &str) -> Result<&str, PointerError> {
    let prefix = url.split("/ws").next().unwrap_or(url);
    if prefix.contains('@') {
        return Err(PointerError::new(
            "dexter url must not carry a user or password; set FREEFALL_DEXTER_KEY instead",
        ));
    }
    let parts = split_url(url)?;
    if parts.has_userinfo {
        return Err(PointerError::new(
            "dexter url must not carry a user or password; set FREEFALL_DEXTER_KEY instead",
        ));
    }
    if (!parts.scheme.eq_ignore_ascii_case("ws") && !parts.scheme.eq_ignore_ascii_case("wss"))
        || parts.host.is_none()
    {
        let shown = if parts.scheme.is_empty() {
            "none".to_owned()
        } else {
            parts.scheme.to_ascii_lowercase()
        };
        return Err(PointerError::new(format!(
            "dexter url must be ws:// or wss://host:port/ws (got scheme '{shown}')"
        )));
    }
    if parts.path != "/ws" || parts.query.is_some() || parts.fragment.is_some() {
        return Err(PointerError::new(
            "dexter-server speaks on the /ws path only",
        ));
    }
    Ok(url)
}

/// Returns `true` for `localhost` or any IP loopback literal (`127.0.0.0/8`, `::1`).
/// Any other hostname returns `false` because DNS could resolve off this machine.
pub fn is_loopback(host: Option<&str>) -> bool {
    let Some(raw) = host else {
        return false;
    };
    if raw.is_empty() {
        return false;
    }
    let trimmed = raw
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(raw);
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    trimmed.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Returns `true` if `url` uses plain `ws://` to a host other than loopback.
pub fn cleartext_remote(url: &str) -> bool {
    match split_url(url) {
        Ok(parts) => parts.scheme.eq_ignore_ascii_case("ws") && !is_loopback(parts.host),
        Err(_) => false,
    }
}

// ---------------------------------------------------------------------------
// RGB image buffer, lit bounding box, and virtual cursor drawing (dexter.py)
// ---------------------------------------------------------------------------

/// Uncompressed row-major 8-bit RGB frame buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl RgbImage {
    /// Creates an RGB image filled with `rgb`.
    pub fn filled(width: u32, height: u32, rgb: [u8; 3]) -> Self {
        let pixels = (width as usize).saturating_mul(height as usize);
        let data = if rgb == [0, 0, 0] {
            vec![0u8; pixels * 3]
        } else {
            let mut buf = Vec::with_capacity(pixels * 3);
            for _ in 0..pixels {
                buf.extend_from_slice(&rgb);
            }
            buf
        };
        Self {
            width,
            height,
            data,
        }
    }

    /// Creates an RGB image from raw bytes, checking `data.len() == width * height * 3`.
    pub fn from_raw(width: u32, height: u32, data: Vec<u8>) -> Result<Self, PointerError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|p| p.checked_mul(3))
            .ok_or_else(|| PointerError::new("image dimensions overflow"))?;
        if data.len() != expected {
            return Err(PointerError::new(
                "image byte length does not match dimensions",
            ));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    pub fn pixel(&self, x: u32, y: u32) -> [u8; 3] {
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 3;
        [self.data[idx], self.data[idx + 1], self.data[idx + 2]]
    }

    pub fn set_pixel(&mut self, x: i32, y: i32, rgb: [u8; 3]) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 3;
        self.data[idx] = rgb[0];
        self.data[idx + 1] = rgb[1];
        self.data[idx + 2] = rgb[2];
    }

    /// Crops `rect` out of the image. Pixels outside the source image are zeroed (black).
    pub fn crop(&self, rect: Rect) -> Self {
        let cw = rect.w.max(0) as u32;
        let ch = rect.h.max(0) as u32;
        let mut out = Self::filled(cw, ch, [0, 0, 0]);
        let sw = self.width as i32;
        let sh = self.height as i32;
        let x0 = rect.x.clamp(0, sw);
        let x1 = rect.x.saturating_add(cw as i32).clamp(0, sw);
        if x0 >= x1 {
            return out;
        }
        let copy_bytes = ((x1 - x0) as usize) * 3;
        let dst_x = (x0 - rect.x) as usize * 3;
        let src_x = x0 as usize * 3;
        let dst_stride = cw as usize * 3;
        let src_stride = self.width as usize * 3;
        for dy in 0..ch as i32 {
            let sy = rect.y + dy;
            if sy < 0 || sy >= sh {
                continue;
            }
            let src_off = sy as usize * src_stride + src_x;
            let dst_off = dy as usize * dst_stride + dst_x;
            out.data[dst_off..dst_off + copy_bytes]
                .copy_from_slice(&self.data[src_off..src_off + copy_bytes]);
        }
        out
    }

    /// Paints a solid rectangle clamped to image bounds.
    pub fn fill_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, rgb: [u8; 3]) {
        let sx = x0.max(0);
        let sy = y0.max(0);
        let ex = x1.min(self.width as i32);
        let ey = y1.min(self.height as i32);
        for y in sy..ey {
            for x in sx..ex {
                self.set_pixel(x, y, rgb);
            }
        }
    }
}

/// Returns the tight bounding box `(x0, y0, x1, y1)` (exclusive `x1, y1`) of
/// all pixels whose ITU-R 601-2 luma exceeds [`LIT`], matching Pillow's
/// `img.convert("L").point(lambda v: 255 if v > LIT else 0).getbbox()`.
pub fn lit_bbox(img: &RgbImage) -> Option<(i32, i32, i32, i32)> {
    let row_stride = (img.width as usize) * 3;
    if row_stride == 0 {
        return None;
    }
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;
    let lit = u32::from(LIT);
    for (y, row) in img.data.chunks_exact(row_stride).enumerate() {
        let yi = y as i32;
        for (x, px) in row.as_chunks::<3>().0.iter().enumerate() {
            let luma = (u32::from(px[0]) * 19_595
                + u32::from(px[1]) * 38_470
                + u32::from(px[2]) * 7_471
                + 0x8000)
                >> 16;
            if luma > lit {
                let xi = x as i32;
                if xi < min_x {
                    min_x = xi;
                }
                if yi < min_y {
                    min_y = yi;
                }
                if xi > max_x {
                    max_x = xi;
                }
                if yi > max_y {
                    max_y = yi;
                }
            }
        }
    }
    if min_x <= max_x && min_y <= max_y {
        Some((min_x, min_y, max_x + 1, max_y + 1))
    } else {
        None
    }
}

fn draw_line_bresenham(img: &mut RgbImage, x0: i32, y0: i32, x1: i32, y1: i32, rgb: [u8; 3]) {
    let mut x = x0;
    let mut y = y0;
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        img.set_pixel(x, y, rgb);
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

/// Draws the virtual arrow cursor onto a cropped capture image at `cursor`
/// (in frame coordinates relative to `capture`), white fill with black outline.
pub fn draw_cursor(img: &mut RgbImage, capture: Rect, cursor: (i32, i32)) {
    let cx = cursor.0 - capture.x;
    let cy = cursor.1 - capture.y;
    let pts: [(i32, i32); CURSOR.len()] = CURSOR.map(|(dx, dy)| (cx + dx, cy + dy));

    let min_y = pts.iter().map(|p| p.1).min().unwrap_or(0).max(0);
    let max_y = pts
        .iter()
        .map(|p| p.1)
        .max()
        .unwrap_or(0)
        .min((img.height as i32).saturating_sub(1));

    // Scanline even-odd polygon fill (white).
    let mut intersections = [0.0f64; CURSOR.len()];
    for y in min_y..=max_y {
        let mut n = 0usize;
        let yf = f64::from(y) + 0.5;
        for i in 0..pts.len() {
            let (x0, y0) = pts[i];
            let (x1, y1) = pts[(i + 1) % pts.len()];
            let (y0f, y1f) = (f64::from(y0), f64::from(y1));
            if (y0f <= yf && y1f > yf) || (y1f <= yf && y0f > yf) {
                let t = (yf - y0f) / (y1f - y0f);
                let xi = f64::from(x0) + t * f64::from(x1 - x0);
                intersections[n] = xi;
                n += 1;
            }
        }
        let hits = &mut intersections[..n];
        hits.sort_by(|a, b| a.total_cmp(b));
        for pair in hits.as_chunks::<2>().0 {
            let x_start = pair[0].ceil() as i32;
            let x_end = pair[1].floor() as i32;
            for x in x_start..=x_end {
                img.set_pixel(x, y, [255, 255, 255]);
            }
        }
    }

    // Polygon outline (black).
    for i in 0..pts.len() {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[(i + 1) % pts.len()];
        draw_line_bresenham(img, x0, y0, x1, y1, [0, 0, 0]);
    }
}

/// Converts a state vector's `(x, y)` to frame pixel coordinates.
pub fn cursor_px(state: &ActionRow, capture: Rect) -> (i32, i32) {
    to_px(state[0], state[1], capture)
}

// ---------------------------------------------------------------------------
// Request pacing (_Steps in dexter.py)
// ---------------------------------------------------------------------------

/// Request pacing state machine ported from Dexter's step player.
#[derive(Debug, Clone, PartialEq)]
pub struct StepPacer {
    pub stride: u32,
    pub last_request: Option<i64>,
    pub awaiting: bool,
    pub request_after: i64,
    pub steps_end: i64,
    /// `(frame_id, row)` entries queued to report back as `state`.
    pub rows: VecDeque<(i64, ActionRow)>,
}

impl StepPacer {
    pub fn new(stride: u32) -> Self {
        Self {
            stride,
            last_request: None,
            awaiting: false,
            request_after: 0,
            steps_end: 0,
            rows: VecDeque::new(),
        }
    }

    /// Returns `true` when the client should request the next action step at `frame`.
    pub fn due(&self, frame: i64) -> bool {
        match self.last_request {
            None => true,
            Some(last) => {
                !self.awaiting
                    && frame >= self.request_after
                    && frame - last >= i64::from(self.stride)
            }
        }
    }

    /// Records that a step request was sent at `frame`.
    pub fn requested(&mut self, frame: i64) {
        self.last_request = Some(frame);
        self.awaiting = true;
    }

    /// Incorporates an incoming `actions` step received at `frame`.
    pub fn take(&mut self, actions: &Actions, frame: i64) {
        let start = frame.max(self.steps_end);
        let len = actions.rows.len() as i64;
        let end = start + len;
        self.steps_end = end;
        self.awaiting = false;
        let offset = actions.first_frame_id - actions.read_frame_id;
        self.request_after = if presses_twice_default(&actions.rows) {
            end
        } else {
            start + (len - offset).max(1)
        };
        for (i, &row) in actions.rows.iter().enumerate() {
            self.rows.push_back((start + i as i64, row));
        }
    }
}

// ---------------------------------------------------------------------------
// Point result (dexter.py)
// ---------------------------------------------------------------------------

/// Terminal status of a [`DexterPointer::point`] run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PointStatus {
    Done,
    Pressed,
    Impossible,
    Timeout,
    Stopped,
    Error,
}

impl PointStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Done => "done",
            Self::Pressed => "pressed",
            Self::Impossible => "impossible",
            Self::Timeout => "timeout",
            Self::Stopped => "stopped",
            Self::Error => "error",
        }
    }
}

/// Result and timing summary from one `point` instruction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PointResult {
    pub status: PointStatus,
    pub detail: String,
    pub steps: usize,
    pub step_ms: Vec<f64>,
    pub inference_ms: Vec<f64>,
    pub lines: Vec<String>,
    pub setup_ms: f64,
    pub first_press_ms: Option<f64>,
    pub capture: Option<Rect>,
}

impl PointResult {
    pub fn new(status: PointStatus) -> Self {
        Self {
            status,
            detail: String::new(),
            steps: 0,
            step_ms: Vec::new(),
            inference_ms: Vec::new(),
            lines: Vec::new(),
            setup_ms: 0.0,
            first_press_ms: None,
            capture: None,
        }
    }

    pub fn with_detail(status: PointStatus, detail: impl Into<String>) -> Self {
        let mut r = Self::new(status);
        r.detail = detail.into();
        r
    }

    /// Formats a single-line human-readable summary matching Freefall's `PointResult.summary()`.
    pub fn summary(&self) -> String {
        let mut s = String::with_capacity(96 + self.detail.len());
        let _ = write!(s, "pointer {}", self.status.as_str());
        if !self.detail.is_empty() {
            let _ = write!(s, " ({})", self.detail);
        }
        if !self.step_ms.is_empty() {
            let mut ordered = self.step_ms.clone();
            ordered.sort_by(|a, b| a.total_cmp(b));
            let median = ordered[ordered.len() / 2];
            let max = ordered[ordered.len() - 1];
            let _ = write!(
                s,
                ", {} steps, step median {median:.0} ms, max {max:.0} ms",
                self.steps
            );
        }
        if !self.inference_ms.is_empty() {
            let mut ordered = self.inference_ms.clone();
            ordered.sort_by(|a, b| a.total_cmp(b));
            let median = ordered[ordered.len() / 2];
            let _ = write!(s, ", inference median {median:.0} ms");
        }
        let _ = write!(s, ", setup {:.0} ms", self.setup_ms);
        if let Some(fp) = self.first_press_ms {
            let _ = write!(s, ", first press {fp:.0} ms");
        }
        s
    }
}

// ---------------------------------------------------------------------------
// Frame & socket traits + DexterPointer client (dexter.py)
// ---------------------------------------------------------------------------

/// One captured JPEG frame pulled from the session ring.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PointerFrame {
    pub jpeg: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub seq: u64,
}

/// Binary WebSocket abstraction used by [`probe`] and [`DexterPointer`].
pub trait PointerSocket {
    fn send(&mut self, payload: &[u8]) -> Result<(), PointerError>;
    /// Returns `Ok(None)` if no frame arrived within `timeout`.
    fn recv(&mut self, timeout: Duration) -> Result<Option<Vec<u8>>, PointerError>;
    fn close(&mut self);
}

/// JPEG decode/encode abstraction so `skystrike-core` stays free of image crates.
pub trait PointerImageCodec {
    fn decode_jpeg(&self, jpeg: &[u8]) -> Result<RgbImage, PointerError>;
    fn encode_jpeg(&self, img: &RgbImage, quality: u8) -> Result<Vec<u8>, PointerError>;
}

/// Generates a unique `ff_<20 hex chars>` session identifier using `std`.
pub fn generate_session_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mixed = nanos ^ seq.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut id = format!("ff_{nanos:010x}{mixed:010x}");
    id.truncate(23);
    id
}

/// One config handshake with no frames. Returns a status line describing the server.
pub fn probe<F, S>(
    url: &str,
    key: Option<&str>,
    timeout: Duration,
    package_version: &str,
    connect: F,
) -> Result<String, PointerError>
where
    F: FnOnce(&str, Option<&str>, Duration) -> Result<S, PointerError>,
    S: PointerSocket,
{
    let pointer = DexterPointer::new(url)?
        .with_key(key.map(str::to_owned))
        .with_package_version(package_version);
    let t0 = Instant::now();
    let mut ws = connect(&pointer.url, pointer.key.as_deref(), timeout)
        .map_err(|exc| PointerError::new(format!("cannot reach {url} ({exc})")))?;
    let outcome = (|| {
        ws.send(&encode_config(&pointer.package_version))?;
        let msg = DexterPointer::expect(
            &mut ws,
            |m| matches!(m, ServerMessage::ServerConfig(_)),
            "server_config",
            timeout,
        )?;
        match msg {
            ServerMessage::ServerConfig(cfg) => Ok(cfg),
            _ => Err(PointerError::new("unexpected response from dexter-server")),
        }
    })();
    ws.close();
    let cfg = outcome?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let model = cfg.model.as_deref().unwrap_or("unnamed");
    Ok(format!(
        "model {model}, {} Hz, handshake {ms:.0} ms",
        cfg.control_hz
    ))
}

/// Client for a dexter-server step model speaking wire protocol 106.
#[derive(Debug, Clone)]
pub struct DexterPointer {
    pub url: String,
    pub key: Option<String>,
    pub max_seconds: f64,
    pub max_presses: usize,
    pub max_scrolls: usize,
    pub draw_cursor: bool,
    pub package_version: String,
    pub open_timeout: Duration,
    pub warmup_timeout: Duration,
    pub step_timeout: Duration,
    pub session_end_timeout: Duration,
}

impl DexterPointer {
    pub const NAME: &'static str = "dexter";

    pub fn new(url: &str) -> Result<Self, PointerError> {
        let checked = check_url(url)?.to_owned();
        Ok(Self {
            url: checked,
            key: None,
            max_seconds: DEFAULT_MAX_SECONDS,
            max_presses: DEFAULT_MAX_PRESSES,
            max_scrolls: DEFAULT_MAX_SCROLLS,
            draw_cursor: true,
            package_version: DEFAULT_PACKAGE_VERSION.to_owned(),
            open_timeout: Duration::from_secs_f64(OPEN_TIMEOUT_S),
            warmup_timeout: Duration::from_secs_f64(WARMUP_TIMEOUT_S),
            step_timeout: Duration::from_secs_f64(STEP_TIMEOUT_S),
            session_end_timeout: Duration::from_secs_f64(SESSION_END_TIMEOUT_S),
        })
    }

    pub fn with_key(mut self, key: Option<String>) -> Self {
        self.key = key;
        self
    }

    pub fn with_max_seconds(mut self, max_seconds: f64) -> Self {
        self.max_seconds = max_seconds;
        self
    }

    pub fn with_max_presses(mut self, max_presses: usize) -> Self {
        self.max_presses = max_presses;
        self
    }

    pub fn with_max_scrolls(mut self, max_scrolls: usize) -> Self {
        self.max_scrolls = max_scrolls;
        self
    }

    pub fn with_draw_cursor(mut self, draw_cursor: bool) -> Self {
        self.draw_cursor = draw_cursor;
        self
    }

    pub fn with_package_version(mut self, version: impl Into<String>) -> Self {
        self.package_version = version.into();
        self
    }

    fn encode_frame<C: PointerImageCodec>(
        &self,
        codec: &C,
        img: &RgbImage,
        capture: Rect,
        cursor: Option<(i32, i32)>,
    ) -> Result<Vec<u8>, PointerError> {
        let mut crop = img.crop(capture);
        if self.draw_cursor
            && let Some(c) = cursor
        {
            draw_cursor(&mut crop, capture, c);
        }
        codec.encode_jpeg(&crop, JPEG_QUALITY)
    }

    fn decode_source<C: PointerImageCodec, G: FnMut(&[u8]) -> Result<(), String>>(
        codec: &C,
        guard: &mut Option<G>,
        frame: &PointerFrame,
    ) -> Result<RgbImage, PointerError> {
        if let Some(g) = guard.as_mut() {
            g(&frame.jpeg).map_err(PointerError::new)?;
        }
        codec.decode_jpeg(&frame.jpeg)
    }

    /// Reads messages until one satisfies `matches`, skipping `obs_ack`,
    /// `keepalive`, and `actions`.
    pub fn expect<S: PointerSocket>(
        ws: &mut S,
        matches: impl Fn(&ServerMessage) -> bool,
        expected_label: &str,
        timeout: Duration,
    ) -> Result<ServerMessage, PointerError> {
        let deadline = Instant::now() + timeout;
        loop {
            let now = Instant::now();
            if now >= deadline {
                return Err(PointerError::new(format!(
                    "no {expected_label} from dexter-server in {:.0} s",
                    timeout.as_secs_f64()
                )));
            }
            let left = deadline - now;
            let Some(raw) = ws.recv(left)? else {
                return Err(PointerError::new(format!(
                    "no {expected_label} from dexter-server in {:.0} s",
                    timeout.as_secs_f64()
                )));
            };
            let msg = decode_server_message(&raw)?;
            if matches(&msg) {
                return Ok(msg);
            }
            match msg {
                ServerMessage::ObsAck { .. }
                | ServerMessage::Keepalive
                | ServerMessage::Actions(_) => continue,
                other => {
                    return Err(PointerError::new(format!(
                        "unexpected {} from dexter-server",
                        other.kind()
                    )));
                }
            }
        }
    }

    /// Runs one instruction to completion, impossibility, timeout, stop, or error.
    ///
    /// When `stop_after_press` is `true` (dry-run mode), the run finishes with
    /// [`PointStatus::Pressed`] immediately after the first press or scroll line
    /// is dispatched successfully.
    #[allow(clippy::too_many_arguments)]
    pub fn point<Conn, S, C, Fr, G, D, St>(
        &self,
        instruction: &str,
        connect: Conn,
        codec: &C,
        mut newest_frame: Fr,
        mut guard: Option<G>,
        mut dispatch: D,
        mut should_stop: St,
        stop_after_press: bool,
    ) -> PointResult
    where
        Conn: FnOnce(&str, Option<&str>, Duration) -> Result<S, PointerError>,
        S: PointerSocket,
        C: PointerImageCodec,
        Fr: FnMut() -> Option<PointerFrame>,
        G: FnMut(&[u8]) -> Result<(), String>,
        D: FnMut(&str) -> Result<bool, String>,
        St: FnMut() -> bool,
    {
        if instruction.trim().is_empty() {
            return PointResult::with_detail(PointStatus::Error, "empty instruction");
        }
        let t_start = Instant::now();
        let Some(frame) = newest_frame() else {
            return PointResult::with_detail(PointStatus::Error, "no frame");
        };
        let img = match Self::decode_source(codec, &mut guard, &frame) {
            Ok(img) => img,
            Err(exc) => {
                return PointResult::with_detail(PointStatus::Error, format!("frame guard: {exc}"));
            }
        };
        let mut ws = match connect(&self.url, self.key.as_deref(), self.open_timeout) {
            Ok(ws) => ws,
            Err(exc) => {
                return PointResult::with_detail(
                    PointStatus::Error,
                    format!("cannot reach dexter-server at {}: {exc}", self.url),
                );
            }
        };
        let result = match self.run_session(
            &mut ws,
            instruction,
            codec,
            &mut newest_frame,
            &mut guard,
            &frame,
            img,
            &mut dispatch,
            &mut should_stop,
            stop_after_press,
            t_start,
        ) {
            Ok(res) => res,
            Err(exc) => PointResult::with_detail(PointStatus::Error, truncate_chars(&exc.0, 300)),
        };
        ws.close();
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn run_session<S, C, Fr, G, D, St>(
        &self,
        ws: &mut S,
        instruction: &str,
        codec: &C,
        newest_frame: &mut Fr,
        guard: &mut Option<G>,
        initial_frame: &PointerFrame,
        initial_img: RgbImage,
        dispatch: &mut D,
        should_stop: &mut St,
        stop_after_press: bool,
        t_start: Instant,
    ) -> Result<PointResult, PointerError>
    where
        S: PointerSocket,
        C: PointerImageCodec,
        Fr: FnMut() -> Option<PointerFrame>,
        G: FnMut(&[u8]) -> Result<(), String>,
        D: FnMut(&str) -> Result<bool, String>,
        St: FnMut() -> bool,
    {
        ws.send(&encode_config(&self.package_version))?;
        let cfg = match Self::expect(
            ws,
            |m| matches!(m, ServerMessage::ServerConfig(_)),
            "server_config",
            self.open_timeout,
        )? {
            ServerMessage::ServerConfig(cfg) => cfg,
            _ => unreachable!("matched server_config"),
        };
        if !cfg.image_on_every_capture || cfg.combine != "play_steps" {
            return Err(PointerError::new(
                "this dexter-server does not serve a step model",
            ));
        }

        let display = Rect::new(
            0,
            0,
            initial_frame.width as i32,
            initial_frame.height as i32,
        );
        let wanted = match lit_bbox(&initial_img) {
            Some((x0, y0, x1, y1)) => Rect::new(x0, y0, x1 - x0, y1 - y0),
            None => display,
        };
        ws.send(&encode_view(display, wanted))?;
        let mut msg = Self::expect(
            ws,
            |m| matches!(m, ServerMessage::ViewSet(_) | ServerMessage::ViewRefused(_)),
            "view_refused/view_set",
            self.open_timeout,
        )?;
        if matches!(msg, ServerMessage::ViewRefused(_)) && wanted != display {
            ws.send(&encode_view(display, display))?;
            msg = Self::expect(
                ws,
                |m| matches!(m, ServerMessage::ViewSet(_) | ServerMessage::ViewRefused(_)),
                "view_refused/view_set",
                self.open_timeout,
            )?;
        }
        let capture = match msg {
            ServerMessage::ViewSet(rect) => rect,
            ServerMessage::ViewRefused(reason) => {
                return Err(PointerError::new(format!(
                    "dexter-server refused the {}x{} frame: {reason}",
                    initial_frame.width, initial_frame.height
                )));
            }
            _ => unreachable!("matched view_set/view_refused"),
        };
        if !capture.fits_within(initial_frame.width, initial_frame.height) {
            return Err(PointerError::new(format!(
                "dexter-server set a view {capture:?} outside the {}x{} frame",
                initial_frame.width, initial_frame.height
            )));
        }

        let mut lane = Lane::with_cursor(
            capture,
            Some((capture.x + capture.w / 2, capture.y + capture.h / 2)),
        );
        let warmup_jpeg = self.encode_frame(codec, &initial_img, capture, lane.cursor)?;
        ws.send(&encode_warmup(&warmup_jpeg))?;
        Self::expect(
            ws,
            |m| matches!(m, ServerMessage::WarmupDone),
            "warmup_done",
            self.warmup_timeout,
        )?;

        let sid = generate_session_id();
        ws.send(&encode_session_begin(&sid)?)?;
        Self::expect(
            ws,
            |m| matches!(m, ServerMessage::SessionReady(_)),
            "session_ready",
            self.open_timeout,
        )?;

        let mut result = PointResult::new(PointStatus::Timeout);
        result.capture = Some(capture);
        result.setup_ms = t_start.elapsed().as_secs_f64() * 1000.0;

        let play_err = self.play(
            ws,
            &sid,
            &cfg,
            instruction,
            codec,
            newest_frame,
            guard,
            initial_frame,
            initial_img,
            &mut lane,
            dispatch,
            should_stop,
            stop_after_press,
            &mut result,
        );

        result.lines = lane.sent;
        if let Ok(end_msg) = encode_session_end(&sid) {
            let _ = ws.send(&end_msg);
            let _ = Self::expect(
                ws,
                |m| matches!(m, ServerMessage::SessionEnded(_)),
                "session_ended",
                self.session_end_timeout,
            );
        }

        play_err?;
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_play_message(
        &self,
        raw: &[u8],
        sid: &str,
        cfg: &ServerConfig,
        t0: Instant,
        hz: f64,
        lane: &mut Lane,
        pacer: &mut StepPacer,
        requested_at: &mut BTreeMap<i64, Instant>,
        queue: &mut VecDeque<String>,
        presses_used: &mut usize,
        scrolls_used: &mut usize,
        result: &mut PointResult,
    ) -> Result<Option<PointStatus>, PointerError> {
        let msg = decode_server_message(raw)?;
        match msg {
            ServerMessage::ObsAck { .. } | ServerMessage::Keepalive => Ok(None),
            ServerMessage::Actions(actions) => {
                if actions.session_id != sid {
                    return Err(PointerError::new("actions for another session"));
                }
                if let Some(sent) = requested_at.remove(&actions.read_frame_id) {
                    result.step_ms.push(sent.elapsed().as_secs_f64() * 1000.0);
                }
                result.inference_ms.push(actions.inference_ms);
                result.steps += 1;
                let fid_now = (t0.elapsed().as_secs_f64() * hz) as i64;
                pacer.take(&actions, fid_now);
                match actions.step_status {
                    Some(StepStatus::Complete) => return Ok(Some(PointStatus::Done)),
                    Some(StepStatus::Impossible) => return Ok(Some(PointStatus::Impossible)),
                    Some(StepStatus::None) | None => {}
                }
                if let Some(g) = classify(
                    &actions.rows,
                    lane.held(),
                    cfg.button_threshold,
                    cfg.scroll_threshold,
                    cfg.scroll_gain,
                ) {
                    for line in lane.lines(&g) {
                        let verb = line.split_whitespace().next().unwrap_or("");
                        if PRESSES.contains(&verb) {
                            if verb == "scroll" {
                                *scrolls_used += 1;
                            } else {
                                *presses_used += 1;
                            }
                        }
                        if *presses_used > self.max_presses || *scrolls_used > self.max_scrolls {
                            result.detail = format!(
                                "press limit ({} clicks, {} scrolls) reached",
                                self.max_presses, self.max_scrolls
                            );
                            return Ok(Some(PointStatus::Stopped));
                        }
                        queue.push_back(line);
                    }
                }
                Ok(None)
            }
            other => Err(PointerError::new(format!(
                "unexpected {} during a session",
                other.kind()
            ))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn play<S, C, Fr, G, D, St>(
        &self,
        ws: &mut S,
        sid: &str,
        cfg: &ServerConfig,
        instruction: &str,
        codec: &C,
        newest_frame: &mut Fr,
        guard: &mut Option<G>,
        initial_frame: &PointerFrame,
        mut img: RgbImage,
        lane: &mut Lane,
        dispatch: &mut D,
        should_stop: &mut St,
        stop_after_press: bool,
        result: &mut PointResult,
    ) -> Result<(), PointerError>
    where
        S: PointerSocket,
        C: PointerImageCodec,
        Fr: FnMut() -> Option<PointerFrame>,
        G: FnMut(&[u8]) -> Result<(), String>,
        D: FnMut(&str) -> Result<bool, String>,
        St: FnMut() -> bool,
    {
        let hz = f64::from(cfg.control_hz);
        let mut pacer = StepPacer::new(cfg.request_stride);
        let mut queue: VecDeque<String> = VecDeque::new();
        let mut requested_at: BTreeMap<i64, Instant> = BTreeMap::new();
        let start_cursor = lane.cursor.unwrap_or((
            lane.capture.x + lane.capture.w / 2,
            lane.capture.y + lane.capture.h / 2,
        ));
        let mut state: ActionRow = [
            f64::from(start_cursor.0 - lane.capture.x) / f64::from(lane.capture.w),
            f64::from(start_cursor.1 - lane.capture.y) / f64::from(lane.capture.h),
            0.0,
            0.0,
            0.0,
        ];
        let t0 = Instant::now();
        let mut presses_used = 0usize;
        let mut scrolls_used = 0usize;
        let mut seq = initial_frame.seq;
        type CachedCropKey = (u64, (i32, i32));
        let mut cached: Option<(CachedCropKey, Vec<u8>)> = None;
        let mut last_frame_id: i64 = -1;

        ws.send(&encode_instruction(sid, instruction, 0)?)?;

        loop {
            if should_stop() {
                result.status = PointStatus::Stopped;
                result.detail = "interrupted".to_owned();
                break;
            }
            if t0.elapsed().as_secs_f64() > self.max_seconds {
                result.status = PointStatus::Timeout;
                result.detail = format!("no done after {:.0} s", self.max_seconds);
                break;
            }

            // Drain any pending server messages without blocking the tick loop.
            let mut ending: Option<PointStatus> = None;
            while let Some(raw) = ws.recv(Duration::ZERO)? {
                ending = self.handle_play_message(
                    &raw,
                    sid,
                    cfg,
                    t0,
                    hz,
                    lane,
                    &mut pacer,
                    &mut requested_at,
                    &mut queue,
                    &mut presses_used,
                    &mut scrolls_used,
                    result,
                )?;
                if ending.is_some() {
                    break;
                }
            }

            // Refresh frame and run guard before dispatching any queued lines so
            // a mid-run guard failure drops queued actions before they fire.
            if let Some(newest) = newest_frame()
                && newest.seq != seq
            {
                if (newest.width, newest.height) != (initial_frame.width, initial_frame.height) {
                    queue.clear();
                    result.status = PointStatus::Error;
                    result.detail = "frame size changed".to_owned();
                    break;
                }
                match Self::decode_source(codec, guard, &newest) {
                    Ok(decoded) => {
                        img = decoded;
                        seq = newest.seq;
                    }
                    Err(exc) => {
                        queue.clear();
                        result.status = PointStatus::Error;
                        result.detail = format!(
                            "frame guard refused a frame mid-run: {}",
                            truncate_chars(&exc.0, 200)
                        );
                        break;
                    }
                }
            }

            // Dispatch queued lines in order.
            while let Some(line) = queue.pop_front() {
                let ok = match dispatch(&line) {
                    Ok(true) => true,
                    Ok(false) => {
                        result.status = PointStatus::Stopped;
                        result.detail = format!("command not run: {line}");
                        return Ok(());
                    }
                    Err(err) => {
                        result.status = PointStatus::Stopped;
                        result.detail = format!("command not run: {line}: {err}");
                        return Ok(());
                    }
                };
                if ok && result.first_press_ms.is_none() {
                    let verb = line.split_whitespace().next().unwrap_or("");
                    if PRESSES.contains(&verb) {
                        result.first_press_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                        if stop_after_press {
                            result.status = PointStatus::Pressed;
                            return Ok(());
                        }
                    }
                }
            }

            if let Some(status) = ending {
                result.status = status;
                break;
            }

            let fid = (t0.elapsed().as_secs_f64() * hz) as i64;
            if fid <= last_frame_id {
                let next_at = (last_frame_id + 1) as f64 / hz;
                let wait_s = (next_at - t0.elapsed().as_secs_f64()).max(0.0);
                // Sleep briefly while still checking for incoming server messages.
                let wait = Duration::from_secs_f64(wait_s.min(0.05));
                if let Some(raw) = ws.recv(wait)?
                    && let Some(status) = self.handle_play_message(
                        &raw,
                        sid,
                        cfg,
                        t0,
                        hz,
                        lane,
                        &mut pacer,
                        &mut requested_at,
                        &mut queue,
                        &mut presses_used,
                        &mut scrolls_used,
                        result,
                    )?
                {
                    result.status = status;
                    break;
                }
                continue;
            }
            last_frame_id = fid;

            while let Some(&(row_fid, _)) = pacer.rows.front() {
                if row_fid > fid {
                    break;
                }
                let (_, row) = pacer.rows.pop_front().expect("checked front");
                state = [
                    row[0],
                    row[1],
                    if row[2] > cfg.button_threshold {
                        1.0
                    } else {
                        0.0
                    },
                    if row[3] > cfg.button_threshold {
                        1.0
                    } else {
                        0.0
                    },
                    if row[4].abs() >= cfg.scroll_threshold {
                        row[4]
                    } else {
                        0.0
                    },
                ];
            }

            let request = pacer.due(fid);
            if request {
                pacer.requested(fid);
                requested_at.insert(fid, Instant::now());
            }
            let key = (seq, cursor_px(&state, lane.capture));
            let needs_encode = !matches!(&cached, Some((cached_key, _)) if *cached_key == key);
            if needs_encode {
                let encoded = self.encode_frame(codec, &img, lane.capture, Some(key.1))?;
                cached = Some((key, encoded));
            }
            let jpeg = cached.as_ref().expect("just populated").1.as_slice();
            ws.send(&encode_obs(
                sid,
                jpeg,
                &state,
                fid,
                fid as f64 / hz,
                request,
            )?)?;
            state[4] = 0.0; // a scroll is reported once
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(x: f64, y: f64, left: [f64; 4], right: f64, scroll: f64) -> Vec<ActionRow> {
        (0..4)
            .map(|i| {
                [
                    x,
                    y,
                    left[i],
                    if i == 0 { right } else { 0.0 },
                    if i == 0 { scroll } else { 0.0 },
                ]
            })
            .collect()
    }

    fn row(x: f64, y: f64, left: f64, right: f64, scroll: f64) -> ActionRow {
        [x, y, left, right, scroll]
    }

    fn server_config_msg(
        protocol_version: i64,
        button_threshold: f64,
        cursor_deadzone: f64,
        scroll_threshold: f64,
        scroll_gain: f64,
    ) -> Vec<u8> {
        let mut sched = BTreeMap::new();
        sched.insert("request_stride".to_owned(), MsgPack::Int(4));
        sched.insert("images_per_request".to_owned(), MsgPack::Int(1));
        sched.insert("image_stride".to_owned(), MsgPack::Int(1));
        sched.insert("image_on_every_capture".to_owned(), MsgPack::Bool(true));

        let mut play = BTreeMap::new();
        play.insert(
            "button_threshold".to_owned(),
            MsgPack::Float(button_threshold),
        );
        play.insert(
            "cursor_deadzone".to_owned(),
            MsgPack::Float(cursor_deadzone),
        );
        play.insert(
            "scroll_threshold".to_owned(),
            MsgPack::Float(scroll_threshold),
        );
        play.insert("scroll_gain".to_owned(), MsgPack::Float(scroll_gain));

        let mut combine = BTreeMap::new();
        combine.insert("name".to_owned(), MsgPack::Str("play_steps".to_owned()));
        combine.insert("numbers".to_owned(), MsgPack::Map(BTreeMap::new()));

        pack_map(
            "server_config",
            vec![
                ("protocol_version", MsgPack::Int(protocol_version)),
                ("control_hz", MsgPack::Int(30)),
                ("image_schedule", MsgPack::Map(sched)),
                ("play", MsgPack::Map(play)),
                ("combine", MsgPack::Map(combine)),
                ("model", MsgPack::Str("dexter-1-0.8b".to_owned())),
            ],
        )
    }

    fn actions_msg(
        session_id: &str,
        rows: Vec<MsgPack>,
        first_frame_id: i64,
        read_frame_id: i64,
        step_status: Option<MsgPack>,
    ) -> Vec<u8> {
        let mut fields = vec![
            ("session_id", MsgPack::Str(session_id.to_owned())),
            ("rows", MsgPack::Array(rows)),
            ("first_frame_id", MsgPack::Int(first_frame_id)),
            ("read_frame_id", MsgPack::Int(read_frame_id)),
            ("inference_ms", MsgPack::Float(9.0)),
        ];
        if let Some(status) = step_status {
            fields.push(("step_status", status));
        }
        pack_map("actions", fields)
    }

    fn mp_row(vals: [MsgPack; 5]) -> MsgPack {
        MsgPack::Array(vals.into())
    }

    fn mp_f_row(r: ActionRow) -> MsgPack {
        mp_row([
            MsgPack::Float(r[0]),
            MsgPack::Float(r[1]),
            MsgPack::Float(r[2]),
            MsgPack::Float(r[3]),
            MsgPack::Float(r[4]),
        ])
    }

    // ------------------------------------------------------------------ wire
    #[test]
    fn decode_accepts_good_config_and_actions() {
        let msg = decode_server_message(&server_config_msg(106, 0.5, 0.0, 0.5, 1.0)).unwrap();
        match msg {
            ServerMessage::ServerConfig(cfg) => {
                assert_eq!(cfg.control_hz, 30);
                assert_eq!(cfg.request_stride, 4);
                assert_eq!(cfg.scroll_gain, 1.0);
                assert_eq!(cfg.model.as_deref(), Some("dexter-1-0.8b"));
            }
            other => panic!("expected server_config, got {other:?}"),
        }

        let zero_gain = decode_server_message(&server_config_msg(106, 0.5, 0.0, 0.5, 0.0)).unwrap();
        match zero_gain {
            ServerMessage::ServerConfig(cfg) => assert_eq!(cfg.scroll_gain, 0.0),
            other => panic!("expected server_config, got {other:?}"),
        }

        let act = decode_server_message(&actions_msg(
            "s1",
            vec![
                mp_f_row(row(0.5, 0.5, 0.0, 0.0, 0.0)),
                mp_f_row(row(0.7, 0.2, 1.0, 0.0, -0.6)),
            ],
            3,
            1,
            None,
        ))
        .unwrap();
        match act {
            ServerMessage::Actions(a) => {
                assert_eq!(a.rows[0][0], 0.5);
                assert_eq!(a.rows[1][2], 1.0);
                assert_eq!(a.rows[1][4], -0.6);
            }
            other => panic!("expected actions, got {other:?}"),
        }
    }

    #[test]
    fn decode_rejects_malformed_server_messages() {
        assert!(decode_server_message(&server_config_msg(105, 0.5, 0.0, 0.5, 1.0)).is_err());

        let short_row = MsgPack::Array(vec![
            MsgPack::Float(0.5),
            MsgPack::Float(0.5),
            MsgPack::Float(0.0),
            MsgPack::Float(0.0),
        ]);
        assert!(decode_server_message(&actions_msg("s1", vec![short_row], 3, 1, None)).is_err());

        let nan_row = mp_f_row(row(f64::NAN, 0.5, 0.0, 0.0, 0.0));
        assert!(decode_server_message(&actions_msg("s1", vec![nan_row], 3, 1, None)).is_err());

        let bool_row = mp_row([
            MsgPack::Bool(true),
            MsgPack::Float(0.5),
            MsgPack::Float(0.0),
            MsgPack::Float(0.0),
            MsgPack::Float(0.0),
        ]);
        assert!(decode_server_message(&actions_msg("s1", vec![bool_row], 3, 1, None)).is_err());

        let good_row = mp_f_row(row(0.5, 0.5, 0.0, 0.0, 0.0));
        assert!(
            decode_server_message(&actions_msg("s1", vec![good_row.clone()], 1, 1, None)).is_err()
        );
        assert!(
            decode_server_message(&actions_msg(
                "s1",
                vec![good_row.clone()],
                3,
                1,
                Some(MsgPack::Str("maybe".to_owned()))
            ))
            .is_err()
        );
        assert!(
            decode_server_message(&actions_msg(
                "s1",
                vec![good_row.clone()],
                3,
                1,
                Some(MsgPack::Array(vec![MsgPack::Str("complete".to_owned())]))
            ))
            .is_err()
        );
        assert!(
            decode_server_message(&actions_msg(
                "s1",
                vec![good_row.clone()],
                3,
                1,
                Some(MsgPack::Map(BTreeMap::new()))
            ))
            .is_err()
        );
        assert!(decode_server_message(&actions_msg("../x", vec![good_row], 3, 1, None)).is_err());
        assert!(decode_server_message(b"\xc1not msgpack").is_err());
        assert!(
            decode_server_message(&pack_map(
                "shell",
                vec![("cmd", MsgPack::Str("rm".to_owned()))]
            ))
            .is_err()
        );
    }

    #[test]
    fn decode_rejects_out_of_range_rows_and_play_settings() {
        let bad_rows = [
            (row(5.0, 0.5, 0.0, 0.0, 0.0), "x"),
            (row(-0.1, 0.5, 0.0, 0.0, 0.0), "x"),
            (row(0.5, 1.5, 0.0, 0.0, 0.0), "y"),
            (row(0.5, 0.5, 2.0, 0.0, 0.0), "left"),
            (row(0.5, 0.5, 0.0, -1.0, 0.0), "right"),
            (row(0.5, 0.5, 0.0, 0.0, 3.0), "scroll"),
            (row(0.5, 0.5, 0.0, 0.0, -1.5), "scroll"),
        ];
        for (bad, field) in bad_rows {
            let err = decode_server_message(&actions_msg("s1", vec![mp_f_row(bad)], 3, 1, None))
                .unwrap_err()
                .to_string();
            assert!(err.contains(field) && err.contains("..1"), "got: {err}");
        }

        let bad_play = [
            (2.0, 0.0, 0.5, 1.0, "button_threshold"),
            (-0.5, 0.0, 0.5, 1.0, "button_threshold"),
            (0.5, 0.0, 5.0, 1.0, "scroll_threshold"),
            (0.5, -1.0, 0.5, 1.0, "cursor_deadzone"),
            (0.5, 0.0, 0.5, 1e9, "scroll_gain"),
            (0.5, 0.0, 0.5, -2.0, "scroll_gain"),
        ];
        for (bt, cd, st, sg, field) in bad_play {
            let err = decode_server_message(&server_config_msg(106, bt, cd, st, sg))
                .unwrap_err()
                .to_string();
            assert!(err.contains(field), "expected {field} in {err}");
        }
    }

    #[test]
    fn encode_roundtrip_and_validation() {
        assert!(encode_session_begin("../bad").is_err());
        assert!(encode_session("bad_kind", "s1").is_err());
        assert!(encode_instruction("s1", "   ", 0).is_err());
        assert!(encode_obs("s1", b"jpg", &[0.0; 4], 0, 0.0, false).is_err());
        assert!(!encode_config("freefall-1").is_empty());
        assert!(!encode_view(Rect::new(0, 0, 400, 300), Rect::new(10, 20, 100, 80)).is_empty());
        assert!(!encode_warmup(b"jpeg").is_empty());
        assert!(!encode_keepalive().is_empty());
        assert!(encode_session_begin("ff_abc123").is_ok());
        assert!(encode_instruction("ff_abc123", "Click OK", 0).is_ok());
        assert!(
            encode_obs(
                "ff_abc123",
                b"jpeg",
                &[0.5, 0.5, 0.0, 0.0, 0.0],
                1,
                0.033,
                true
            )
            .is_ok()
        );
    }

    // -------------------------------------------------------------- gestures
    #[test]
    fn classify_reads_each_dexter_gesture() {
        assert_eq!(
            classify_default(&rows(0.2, 0.3, [0.0; 4], 0.0, 0.0), false)
                .unwrap()
                .kind,
            GestureKind::Move
        );
        assert_eq!(
            classify_default(&rows(0.2, 0.3, [1.0, 0.0, 0.0, 0.0], 0.0, 0.0), false)
                .unwrap()
                .kind,
            GestureKind::Click
        );
        assert_eq!(
            classify_default(&rows(0.2, 0.3, [1.0, 0.0, 1.0, 0.0], 0.0, 0.0), false)
                .unwrap()
                .kind,
            GestureKind::Double
        );
        assert_eq!(
            classify_default(&rows(0.2, 0.3, [0.0; 4], 1.0, 0.0), false)
                .unwrap()
                .kind,
            GestureKind::Right
        );
        let up = classify_default(&rows(0.2, 0.3, [0.0; 4], 0.0, 1.0), false).unwrap();
        let down = classify_default(&rows(0.2, 0.3, [0.0; 4], 0.0, -1.0), false).unwrap();
        assert_eq!(
            (up.kind, up.ticks, down.ticks),
            (GestureKind::Scroll, 1, -1)
        );
        assert_eq!(
            classify_default(&rows(0.2, 0.3, [1.0; 4], 0.0, 0.0), false)
                .unwrap()
                .kind,
            GestureKind::Hold
        );
        assert_eq!(
            classify_default(&rows(0.2, 0.3, [1.0; 4], 0.0, 0.0), true)
                .unwrap()
                .kind,
            GestureKind::Hold
        );
        assert_eq!(
            classify_default(&rows(0.2, 0.3, [1.0, 0.0, 0.0, 0.0], 0.0, 0.0), true)
                .unwrap()
                .kind,
            GestureKind::Release
        );
        assert!(classify_default(&[], false).is_none());
    }

    #[test]
    fn scroll_ticks_are_capped_to_max_scroll_ticks() {
        let big_rows = vec![row(0.5, 0.5, 0.0, 0.0, 1.0); 64];
        let g = classify(&big_rows, false, 0.5, 0.5, 100.0).unwrap();
        assert_eq!(g.kind, GestureKind::Scroll);
        assert!(g.ticks.abs() <= MAX_SCROLL_TICKS);

        let mut lane = Lane::new(Rect::new(0, 0, 1280, 800));
        let lines = lane.lines(&g);
        assert_eq!(lines.len(), 1);
        let dy: i64 = lines[0].split_whitespace().nth(4).unwrap().parse().unwrap();
        assert!(dy.abs() <= i64::from(MAX_SCROLL_TICKS * SCROLL_PX));
    }

    #[test]
    fn lane_maps_gestures_to_freefall_lines() {
        let mut lane = Lane::new(Rect::new(50, 40, 300, 200));
        assert_eq!(
            lane.lines(&Gesture::new(GestureKind::Move, 0.5, 0.5)),
            vec!["move 200 140"]
        );
        assert!(
            lane.lines(&Gesture::new(GestureKind::Move, 0.501, 0.5))
                .is_empty()
        );
        assert_eq!(
            lane.lines(&Gesture::new(GestureKind::Click, 0.0, 0.0)),
            vec!["click 50 40"]
        );
        assert_eq!(
            lane.lines(&Gesture::new(GestureKind::Double, 1.0, 1.0)),
            vec!["double 349 239"]
        );
        assert_eq!(
            lane.lines(&Gesture::new(GestureKind::Right, 0.5, 0.5)),
            vec!["click 200 140 right"]
        );
        assert_eq!(
            lane.lines(&Gesture::scroll(0.5, 0.5, 2)),
            vec!["scroll 200 140 0 -80"]
        );
        assert_eq!(
            lane.lines(&Gesture::scroll(0.5, 0.5, -1)),
            vec!["scroll 200 140 0 40"]
        );
        assert!(
            lane.lines(&Gesture::new(GestureKind::Hold, 0.1, 0.1))
                .is_empty()
        );
        assert!(
            lane.lines(&Gesture::new(GestureKind::Hold, 0.5, 0.1))
                .is_empty()
        );
        assert_eq!(
            lane.lines(&Gesture::new(GestureKind::Release, 0.9, 0.1)),
            vec!["drag 80 60 320 60"]
        );
        assert!(
            lane.lines(&Gesture::new(GestureKind::Hold, 0.1, 0.1))
                .is_empty()
        );
        assert_eq!(
            lane.lines(&Gesture::new(GestureKind::Release, 0.1, 0.1)),
            vec!["click 80 60"]
        );
    }

    #[test]
    fn small_moves_accumulate_and_jitter_drops() {
        let mut lane = Lane::new(Rect::new(0, 0, 300, 200));
        let mut sent = Vec::new();
        for i in 0..11 {
            sent.extend(lane.lines(&Gesture::new(
                GestureKind::Move,
                (i * 2) as f64 / 300.0,
                0.5,
            )));
        }
        assert_eq!(
            sent,
            vec![
                "move 0 100",
                "move 4 100",
                "move 8 100",
                "move 12 100",
                "move 16 100",
                "move 20 100",
            ]
        );
        assert_eq!(lane.cursor, Some((20, 100)));

        let mut jitter = Lane::new(Rect::new(0, 0, 300, 200));
        assert_eq!(
            jitter.lines(&Gesture::new(GestureKind::Move, 0.5, 0.5)),
            vec!["move 150 100"]
        );
        assert!(
            jitter
                .lines(&Gesture::new(GestureKind::Move, 0.5033, 0.5))
                .is_empty()
        );
        assert!(
            jitter
                .lines(&Gesture::new(GestureKind::Move, 0.5, 0.5))
                .is_empty()
        );
        assert_eq!(jitter.cursor, Some((150, 100)));
    }

    #[test]
    fn move_back_after_press_and_hold_release_semantics() {
        for g in [
            Gesture::new(GestureKind::Click, 0.5, 0.5),
            Gesture::new(GestureKind::Double, 0.5, 0.5),
            Gesture::new(GestureKind::Right, 0.5, 0.5),
            Gesture::scroll(0.5, 0.5, 1),
        ] {
            let mut lane = Lane::new(Rect::new(0, 0, 300, 200));
            assert_eq!(
                lane.lines(&Gesture::new(GestureKind::Move, 0.0, 0.5)),
                vec!["move 0 100"]
            );
            assert!(!lane.lines(&g).is_empty());
            assert_eq!(lane.cursor, Some((150, 100)));
            assert_eq!(
                lane.lines(&Gesture::new(GestureKind::Move, 0.0, 0.5)),
                vec!["move 0 100"]
            );
        }

        let mut pending = Lane::with_cursor(Rect::new(0, 0, 300, 200), Some((0, 100)));
        assert!(
            pending
                .lines(&Gesture::new(GestureKind::Hold, 0.5, 0.5))
                .is_empty()
        );
        assert_eq!(
            pending.lines(&Gesture::new(GestureKind::Move, 0.5, 0.5)),
            vec!["move 150 100"]
        );
        assert!(!pending.held());

        let mut short_drag = Lane::new(Rect::new(0, 0, 300, 200));
        assert!(
            short_drag
                .lines(&Gesture::new(GestureKind::Hold, 0.5, 0.5))
                .is_empty()
        );
        assert_eq!(
            short_drag.lines(&Gesture::new(GestureKind::Release, 0.51, 0.5)),
            vec!["click 150 100"]
        );
        assert_eq!(
            short_drag.lines(&Gesture::new(GestureKind::Move, 0.51, 0.5)),
            vec!["move 153 100"]
        );
        assert!(
            short_drag
                .lines(&Gesture::new(GestureKind::Hold, 0.5, 0.5))
                .is_empty()
        );
        assert_eq!(
            short_drag.lines(&Gesture::new(GestureKind::Release, 0.6, 0.5)),
            vec!["drag 150 100 180 100"]
        );
        assert!(
            short_drag
                .lines(&Gesture::new(GestureKind::Move, 0.6, 0.5))
                .is_empty()
        );
    }

    #[test]
    fn presses_twice_uses_inclusive_threshold_and_both_buttons() {
        assert!(presses_twice_default(&rows(
            0.5,
            0.5,
            [0.5, 0.0, 0.5, 0.0],
            0.0,
            0.0
        )));
        assert!(!presses_twice_default(&rows(
            0.5,
            0.5,
            [0.5, 0.5, 0.0, 0.0],
            0.0,
            0.0
        )));
        let double_right = vec![
            row(0.5, 0.5, 0.0, 0.6, 0.0),
            row(0.5, 0.5, 0.0, 0.0, 0.0),
            row(0.5, 0.5, 0.0, 0.6, 0.0),
        ];
        assert!(presses_twice_default(&double_right));
    }

    // --------------------------------------------------------- url & privacy
    #[test]
    fn url_validation_and_secret_redaction() {
        assert!(check_url("ws://127.0.0.1:8770/ws").is_ok());
        assert!(check_url("wss://gpu.example:443/ws").is_ok());
        assert!(check_url("ws://[::1]:8770/ws").is_ok());
        assert!(check_url("ws://localhost:8770/ws").is_ok());

        for bad in [
            "http://x/ws",
            "ws://x/other",
            "ws://x/ws?a=1",
            "ws://x/ws#frag",
            "other",
        ] {
            assert!(check_url(bad).is_err(), "expected error for {bad}");
        }

        let secret_urls = [
            "http://user:hunter2@gpu.example/ws",
            "wss://user:hunter2@gpu.example/ws",
            "user:hunter2@gpu.example/ws",
            "ftp://hunter2@gpu.example",
            "ws://hunter2@gpu.example:99999/ws",
            "ws://[hunter2/ws",
            "http://hunter2.example/ws",
        ];
        for url in secret_urls {
            let err = check_url(url).unwrap_err().to_string();
            assert!(!err.contains("hunter2"), "leaked secret for {url}: {err}");
        }

        assert!(cleartext_remote("ws://10.0.0.5:8765/ws"));
        assert!(cleartext_remote("ws://gpu.local:8765/ws"));
        assert!(!cleartext_remote("ws://127.0.0.1:8770/ws"));
        assert!(!cleartext_remote("ws://127.0.0.2:8770/ws"));
        assert!(!cleartext_remote("ws://localhost:8770/ws"));
        assert!(!cleartext_remote("ws://[::1]:8770/ws"));
        assert!(!cleartext_remote("wss://gpu.example/ws"));
    }

    // --------------------------------------------------- image, bbox & pacer
    #[test]
    fn lit_bbox_and_draw_cursor_work_on_rgb_images() {
        let mut img = RgbImage::filled(400, 300, [0, 0, 0]);
        assert_eq!(lit_bbox(&img), None);
        img.fill_rect(100, 80, 300, 220, [200, 200, 200]);
        assert_eq!(lit_bbox(&img), Some((100, 80, 300, 220)));

        let mut crop = img.crop(Rect::new(100, 80, 200, 140));
        draw_cursor(&mut crop, Rect::new(100, 80, 200, 140), (150, 120));
        assert_eq!(crop.pixel(50, 40), [0, 0, 0]); // outline at arrow tip
        assert_eq!(crop.pixel(53, 49), [255, 255, 255]); // interior white fill
    }

    #[test]
    fn step_pacer_waits_for_double_click_step() {
        let mut pacer = StepPacer::new(4);
        assert!(pacer.due(0));
        pacer.requested(0);
        assert!(!pacer.due(1));
        let dbl = Actions {
            session_id: "s1".to_owned(),
            rows: rows(0.5, 0.5, [1.0, 0.0, 1.0, 0.0], 0.0, 0.0),
            first_frame_id: 2,
            read_frame_id: 0,
            inference_ms: 10.0,
            step_status: None,
        };
        pacer.take(&dbl, 1);
        assert!(!pacer.due(4));
        assert!(pacer.due(5));
    }

    // --------------------------------------------------- probe & end-to-end
    struct FakeCodec;

    impl PointerImageCodec for FakeCodec {
        fn decode_jpeg(&self, jpeg: &[u8]) -> Result<RgbImage, PointerError> {
            let mut img = RgbImage::filled(400, 300, [0, 0, 0]);
            if jpeg == b"empty" {
                return Ok(img);
            }
            img.fill_rect(100, 80, 300, 220, [200, 200, 200]);
            Ok(img)
        }

        fn encode_jpeg(&self, img: &RgbImage, _quality: u8) -> Result<Vec<u8>, PointerError> {
            Ok(format!("{}x{}", img.width, img.height).into_bytes())
        }
    }

    struct FakeSocket {
        steps: VecDeque<(Vec<ActionRow>, Option<StepStatus>)>,
        inbox: VecDeque<Vec<u8>>,
        seen_types: Vec<String>,
        obs_sizes: Vec<Vec<u8>>,
        capture: Rect,
        closed: bool,
    }

    impl FakeSocket {
        fn new(steps: Vec<(Vec<ActionRow>, Option<StepStatus>)>) -> Self {
            Self {
                steps: steps.into(),
                inbox: VecDeque::new(),
                seen_types: Vec::new(),
                obs_sizes: Vec::new(),
                capture: Rect::new(50, 40, 300, 220),
                closed: false,
            }
        }
    }

    impl PointerSocket for FakeSocket {
        fn send(&mut self, payload: &[u8]) -> Result<(), PointerError> {
            let root = mp_decode(payload)?;
            let map = match root {
                MsgPack::Map(m) => m,
                _ => panic!("client sent non-map"),
            };
            let kind = field_str(&map, "type")?.to_owned();
            self.seen_types.push(kind.clone());
            match kind.as_str() {
                "config" => self
                    .inbox
                    .push_back(server_config_msg(106, 0.5, 0.0, 0.5, 1.0)),
                "view" => self.inbox.push_back(pack_map(
                    "view_set",
                    vec![(
                        "capture",
                        MsgPack::Map(
                            self.capture
                                .to_msgpack_map()
                                .into_iter()
                                .map(|(k, v)| (k.to_owned(), v))
                                .collect(),
                        ),
                    )],
                )),
                "warmup" => {
                    if let Some(MsgPack::Bin(b)) = map.get("frame") {
                        self.obs_sizes.push(b.clone());
                    }
                    self.inbox.push_back(pack_map("warmup_done", Vec::new()));
                }
                "session_begin" => {
                    let sid = field_str(&map, "session_id")?.to_owned();
                    self.inbox.push_back(pack_map(
                        "session_ready",
                        vec![("session_id", MsgPack::Str(sid))],
                    ));
                }
                "session_end" => {
                    let sid = field_str(&map, "session_id")?.to_owned();
                    self.inbox.push_back(pack_map(
                        "session_ended",
                        vec![("session_id", MsgPack::Str(sid))],
                    ));
                }
                "obs" => {
                    if let Some(MsgPack::Bin(b)) = map.get("frame") {
                        self.obs_sizes.push(b.clone());
                    }
                    let sid = field_str(&map, "session_id")?.to_owned();
                    let fid = field_int(&map, "frame_id", 0, MAX_SAFE_INT)?;
                    self.inbox.push_back(pack_map(
                        "obs_ack",
                        vec![
                            ("session_id", MsgPack::Str(sid.clone())),
                            ("frame_id", MsgPack::Int(fid)),
                        ],
                    ));
                    if field_bool(&map, "request")?
                        && let Some((step_rows, status)) = self.steps.pop_front()
                    {
                        let mp_rows = step_rows.into_iter().map(mp_f_row).collect();
                        let st = status.map(|s| MsgPack::Str(s.as_str().to_owned()));
                        self.inbox
                            .push_back(actions_msg(&sid, mp_rows, fid + 2, fid, st));
                    }
                }
                _ => {}
            }
            Ok(())
        }

        fn recv(&mut self, _timeout: Duration) -> Result<Option<Vec<u8>>, PointerError> {
            Ok(self.inbox.pop_front())
        }

        fn close(&mut self) {
            self.closed = true;
        }
    }

    #[test]
    fn probe_handshake_sends_only_config() {
        let mut seen = Vec::new();
        let status = probe(
            "ws://127.0.0.1:8770/ws",
            None,
            Duration::from_secs(2),
            "freefall",
            |_url, _key, _timeout| {
                let ws = FakeSocket::new(Vec::new());
                seen.push("connected");
                Ok(ws)
            },
        )
        .unwrap();
        assert!(status.contains("dexter-1-0.8b") && status.contains("30 Hz"));
        assert_eq!(seen, vec!["connected"]);
    }

    #[test]
    fn point_streams_and_stops_at_done_and_press_limit() {
        let steps = vec![
            (rows(0.5, 0.5, [0.0; 4], 0.0, 0.0), None),
            (rows(0.5, 0.5, [1.0, 0.0, 0.0, 0.0], 0.0, 0.0), None),
            (
                rows(0.5, 0.5, [0.0; 4], 0.0, 0.0),
                Some(StepStatus::Complete),
            ),
        ];
        let pointer = DexterPointer::new("ws://127.0.0.1:8770/ws")
            .unwrap()
            .with_max_seconds(3.0);
        let mut lines = Vec::new();
        let result = pointer.point(
            "Click the \"Search\" button",
            |_u, _k, _t| Ok(FakeSocket::new(steps)),
            &FakeCodec,
            || {
                Some(PointerFrame {
                    jpeg: b"ok".to_vec(),
                    width: 400,
                    height: 300,
                    seq: 1,
                })
            },
            Option::<fn(&[u8]) -> Result<(), String>>::None,
            |line| {
                lines.push(line.to_owned());
                Ok(true)
            },
            || false,
            false,
        );
        assert_eq!(result.status, PointStatus::Done);
        assert_eq!(lines, vec!["click 200 150"]);
        assert_eq!(result.steps, 3);
        assert_eq!(result.inference_ms, vec![9.0, 9.0, 9.0]);
        assert!(result.summary().starts_with("pointer done"));

        // Press limit stops repeated clicks.
        let click_steps = vec![(rows(0.3, 0.3, [1.0, 0.0, 0.0, 0.0], 0.0, 0.0), None); 10];
        let mut click_lines = Vec::new();
        let limited = pointer.point(
            "Click OK",
            |_u, _k, _t| Ok(FakeSocket::new(click_steps)),
            &FakeCodec,
            || {
                Some(PointerFrame {
                    jpeg: b"ok".to_vec(),
                    width: 400,
                    height: 300,
                    seq: 1,
                })
            },
            Option::<fn(&[u8]) -> Result<(), String>>::None,
            |line| {
                click_lines.push(line.to_owned());
                Ok(true)
            },
            || false,
            false,
        );
        assert_eq!(limited.status, PointStatus::Stopped);
        assert!(limited.detail.contains("press limit"));
        assert_eq!(click_lines, vec!["click 140 106", "click 140 106"]);
    }

    #[test]
    fn guard_failure_refuses_before_connect() {
        let mut connected = false;
        let pointer = DexterPointer::new("ws://127.0.0.1:8770/ws").unwrap();
        let result = pointer.point(
            "Click OK",
            |_u, _k, _t| {
                connected = true;
                Ok(FakeSocket::new(Vec::new()))
            },
            &FakeCodec,
            || {
                Some(PointerFrame {
                    jpeg: b"bad".to_vec(),
                    width: 400,
                    height: 300,
                    seq: 1,
                })
            },
            Some(|_jpeg: &[u8]| Err("frame shows content outside target".to_owned())),
            |_line| Ok(true),
            || false,
            false,
        );
        assert!(!connected);
        assert_eq!(result.status, PointStatus::Error);
        assert!(result.detail.contains("frame guard"));
    }

    #[test]
    fn dry_run_stops_after_first_press() {
        let steps = vec![
            (rows(0.2, 0.2, [0.0; 4], 0.0, 0.0), None),
            (rows(0.2, 0.2, [1.0, 0.0, 1.0, 0.0], 0.0, 0.0), None),
            (rows(0.2, 0.2, [0.0; 4], 0.0, 0.0), None),
        ];
        let pointer = DexterPointer::new("ws://127.0.0.1:8770/ws")
            .unwrap()
            .with_max_seconds(3.0);
        let mut lines = Vec::new();
        let result = pointer.point(
            "Double click item",
            |_u, _k, _t| Ok(FakeSocket::new(steps)),
            &FakeCodec,
            || {
                Some(PointerFrame {
                    jpeg: b"ok".to_vec(),
                    width: 400,
                    height: 300,
                    seq: 1,
                })
            },
            Option::<fn(&[u8]) -> Result<(), String>>::None,
            |line| {
                lines.push(line.to_owned());
                Ok(true)
            },
            || false,
            true,
        );
        assert_eq!(result.status, PointStatus::Pressed);
        assert_eq!(lines, vec!["move 110 84", "double 110 84"]);
        assert!(result.first_press_ms.is_some());
    }
}
