//! Local brain WebSocket connection manager and child-process lifecycle supervisor.
//!
//! Clean-room pure-Rust port of Freefall's macOS client sources:
//! - `freefall/app/Sources/FreefallClient/BrainConnection.swift`
//! - `freefall/app/Sources/FreefallClient/BrainProcess.swift`
//!
//! Supporting pure logic invoked by `BrainProcess` (`BrainLaunch.swift` and
//! `BrainLogs.swift` helpers for command selection, child environment scrubbing,
//! log rotation, URL rewriting, secret redaction, and failure explanation) is
//! included here using only `std`, `serde`, `thiserror`, and existing
//! `skystrike-core` modules (`ff_c_media`, `ff_c_owner`, `ff_c_transport`),
//! with zero external crates and zero `unsafe`.

use std::collections::BTreeMap;
use std::collections::hash_map::DefaultHasher;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::hash::{Hash, Hasher};
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ff_c_media::{HEADER_BYTES, MediaFrame, MediaFrameError, MediaKind};
use crate::ff_c_owner::random_hex;
use crate::ff_c_transport::{Incoming, Transport, WsTransport, ws_accept_key};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Maximum WebSocket text or binary message size accepted by [`BrainConnection`] (16 MiB).
pub const MAX_MESSAGE_SIZE: usize = 16 << 20;

/// Number of ports tried after the requested brain port when another program holds it
/// (`8766..=8775` for the default `8765`).
pub const FALLBACK_PORTS: u16 = 10;

/// Default port when a local brain URL omits an explicit port.
pub const DEFAULT_BRAIN_PORT: u16 = 8765;

/// Default WebSocket connect timeout used by [`BrainConnection::connect`].
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Default maximum wait for a newly spawned brain to start accepting TCP connections.
pub const DEFAULT_START_TIMEOUT: Duration = Duration::from_secs(25);

/// Default grace period when stopping a child brain before force-killing it.
pub const DEFAULT_STOP_TIMEOUT: Duration = Duration::from_secs(3);

/// Default sleep interval while polling a newly spawned brain for readiness.
pub const DEFAULT_POLL_INTERVAL: Duration = Duration::from_millis(200);

/// Default sleep interval while waiting for a stopping child brain to exit.
pub const DEFAULT_STOP_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Default timeout for [`probe_freefall_brain`].
pub const DEFAULT_PROBE_TIMEOUT: Duration = Duration::from_secs(1);

/// Default byte count read from the end of `brain.log` on launch failure.
pub const DEFAULT_LOG_TAIL_BYTES: usize = 4000;

/// Number of rotated previous brain logs retained next to `brain.log` (`brain.1.log`..`brain.3.log`).
pub const LOGS_KEPT: usize = 3;

/// Environment variable carrying the per-launch owner token to the child brain.
pub const OWNER_TOKEN_ENV: &str = "FREEFALL_OWNER_TOKEN";

/// Environment variable listing the key names (never values) passed to the child brain.
pub const APP_KEYS_ENV: &str = "FREEFALL_APP_KEYS";

/// Environment variable telling the child brain to exit when its stdin closes.
pub const EXIT_WITH_APP_ENV: &str = "FREEFALL_EXIT_WITH_APP";

/// Environment variable disabling Python stdio buffering for the child brain.
pub const PYTHONUNBUFFERED_ENV: &str = "PYTHONUNBUFFERED";

/// Relative location of a bundled brain inside a macOS `.app` bundle.
pub const BUNDLED_BRAIN_DIR: &str = "Contents/Resources/brain";

/// Python isolation flags used for a bundled interpreter.
pub const BUNDLED_FLAGS: [&str; 3] = ["-I", "-B", "-u"];

/// Plain-language error when no installed or bundled brain can be located.
pub const NOT_INSTALLED_MESSAGE: &str =
    "Freefall could not find its brain. In the Freefall folder, run: make app";

/// Probe WebSocket path used to distinguish a Freefall brain from another listener.
pub const PROBE_PATH: &str = "/v1/freefall-probe";

/// Expected RFC 6455 close code returned by a Freefall brain on [`PROBE_PATH`].
pub const PROBE_CLOSE_CODE: u16 = 1008;

/// Expected RFC 6455 close reason returned by a Freefall brain on [`PROBE_PATH`].
pub const PROBE_CLOSE_REASON: &str = "expected /v1/session";

/// Known API key environment variable names stripped from inherited environments.
pub const KEY_ACCOUNTS: [&str; 5] = [
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "DEEPSEEK_API_KEY",
];

const MAX_JSON_DEPTH: usize = 128;
const MAX_PROBE_HEADER_BYTES: usize = 16 * 1024;
const READER_POLL_INTERVAL: Duration = Duration::from_millis(20);

const AUTH_SCHEMES: &[&str] = &[
    "token",
    "apikey",
    "api-key",
    "oauth",
    "digest",
    "negotiate",
    "hawk",
    "mutual",
    "hoba",
    "mac",
    "hmac",
    "aws4-hmac-sha256",
];

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Errors returned by connection, framing, JSON, and brain-launch operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BrainProcessError {
    /// No bundled, recorded, sibling-venv, or `uv` brain installation was found.
    #[error("brain is not installed")]
    NotInstalled,
    /// A WebSocket or local endpoint URL was invalid or unsupported.
    #[error("invalid brain URL: {0}")]
    InvalidUrl(String),
    /// Spawning the brain executable failed.
    #[error("could not start the brain ({executable}): {message}")]
    SpawnFailed { executable: String, message: String },
    /// Encoding or decoding a JSON envelope or install manifest failed.
    #[error("json error: {0}")]
    Json(String),
    /// Encoding or decoding a binary media frame failed.
    #[error("media frame error: {0}")]
    Media(String),
    /// Sending on or opening a brain connection failed.
    #[error("connection error: {0}")]
    Connection(String),
}

// ---------------------------------------------------------------------------
// Minimal deterministic JSON value (sorted keys, unescaped slashes)
// ---------------------------------------------------------------------------

/// Minimal JSON value matching Freefall's `JSONValue` for [`Envelope`] and install manifests.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Returns an empty JSON object.
    pub fn empty_object() -> Self {
        Self::Object(BTreeMap::new())
    }

    /// Returns this value as a string slice if it is [`JsonValue::String`].
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns this value as an `f64` if it is [`JsonValue::Number`].
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            _ => None,
        }
    }

    /// Returns this value as an object map if it is [`JsonValue::Object`].
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Encodes this value into compact JSON with sorted object keys and unescaped slashes.
    pub fn encode(&self) -> Result<String, BrainProcessError> {
        let mut out = String::new();
        write_json_value(self, &mut out)?;
        Ok(out)
    }

    /// Parses a strict RFC 8259 JSON document.
    pub fn parse(input: &str) -> Result<Self, BrainProcessError> {
        let mut parser = JsonParser::new(input);
        let value = parser.parse_value(0)?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(BrainProcessError::Json("trailing characters".into()));
        }
        Ok(value)
    }
}

fn write_json_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json_value(val: &JsonValue, out: &mut String) -> Result<(), BrainProcessError> {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Number(n) => {
            if !n.is_finite() {
                return Err(BrainProcessError::Json("non-finite number".into()));
            }
            if *n == 0.0 {
                out.push('0');
            } else {
                let _ = write!(out, "{n}");
            }
        }
        JsonValue::String(s) => write_json_string(s, out),
        JsonValue::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_json_value(item, out)?;
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            out.push('{');
            for (idx, (k, v)) in map.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_json_string(k, out);
                out.push(':');
                write_json_value(v, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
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

    fn expect_byte(&mut self, expected: u8) -> Result<(), BrainProcessError> {
        if self.peek() == Some(expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(BrainProcessError::Json(format!(
                "expected '{}' at byte {}",
                expected as char, self.pos
            )))
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, BrainProcessError> {
        if depth > MAX_JSON_DEPTH {
            return Err(BrainProcessError::Json("nesting depth exceeded".into()));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'n') => {
                self.consume_literal(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b't') => {
                self.consume_literal(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.consume_literal(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(b) => Err(BrainProcessError::Json(format!(
                "unexpected byte 0x{b:02x} at byte {}",
                self.pos
            ))),
            None => Err(BrainProcessError::Json("unexpected end of input".into())),
        }
    }

    fn consume_literal(&mut self, lit: &[u8]) -> Result<(), BrainProcessError> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(BrainProcessError::Json(format!(
                "invalid literal at byte {}",
                self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String, BrainProcessError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let ch = self.src[self.pos..]
                .chars()
                .next()
                .ok_or_else(|| BrainProcessError::Json("invalid utf-8".into()))?;
            self.pos += ch.len_utf8();
            match ch {
                '"' => return Ok(out),
                '\\' => {
                    let esc = self
                        .bytes
                        .get(self.pos)
                        .copied()
                        .ok_or_else(|| BrainProcessError::Json("unterminated escape".into()))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err(BrainProcessError::Json(
                                        "missing low surrogate".into(),
                                    ));
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(BrainProcessError::Json(
                                        "invalid low surrogate".into(),
                                    ));
                                }
                                let scalar = 0x1_0000u32
                                    + ((u32::from(code) - 0xD800) << 10)
                                    + (u32::from(low) - 0xDC00);
                                let decoded = char::from_u32(scalar).ok_or_else(|| {
                                    BrainProcessError::Json("invalid unicode scalar".into())
                                })?;
                                out.push(decoded);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(BrainProcessError::Json(
                                    "unexpected low surrogate".into(),
                                ));
                            } else {
                                let decoded = char::from_u32(u32::from(code)).ok_or_else(|| {
                                    BrainProcessError::Json("invalid unicode scalar".into())
                                })?;
                                out.push(decoded);
                            }
                        }
                        other => {
                            return Err(BrainProcessError::Json(format!(
                                "invalid escape '\\{}'",
                                other as char
                            )));
                        }
                    }
                }
                c if (c as u32) < 0x20 => {
                    return Err(BrainProcessError::Json(
                        "unescaped control character in string".into(),
                    ));
                }
                c => out.push(c),
            }
        }
        Err(BrainProcessError::Json("unterminated string".into()))
    }

    fn parse_hex4(&mut self) -> Result<u16, BrainProcessError> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| BrainProcessError::Json("truncated \\u escape".into()))?;
        let text = std::str::from_utf8(slice)
            .map_err(|_| BrainProcessError::Json("invalid \\u escape".into()))?;
        let val = u16::from_str_radix(text, 16)
            .map_err(|_| BrainProcessError::Json("invalid hex in \\u escape".into()))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue, BrainProcessError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(BrainProcessError::Json("invalid number".into())),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(BrainProcessError::Json("invalid fractional number".into()));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(BrainProcessError::Json("invalid exponent".into()));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let n: f64 = self.src[start..self.pos]
            .parse()
            .map_err(|_| BrainProcessError::Json("number out of range".into()))?;
        if !n.is_finite() {
            return Err(BrainProcessError::Json("non-finite number".into()));
        }
        Ok(JsonValue::Number(n))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, BrainProcessError> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(BrainProcessError::Json(
                        "expected ',' or ']' in array".into(),
                    ));
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, BrainProcessError> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            let value = self.parse_value(depth)?;
            map.insert(key, value);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(BrainProcessError::Json(
                        "expected ',' or '}' in object".into(),
                    ));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Wire envelope and owned media frame (BrainConnection types)
// ---------------------------------------------------------------------------

/// Protocol v1 JSON envelope: `{"type", "id", "session", "ts", "data"}`.
#[derive(Debug, Clone, PartialEq)]
pub struct Envelope {
    pub event_type: String,
    pub id: String,
    pub session: Option<String>,
    pub ts: f64,
    pub data: JsonValue,
}

impl Envelope {
    /// Creates an [`Envelope`] with a freshly generated `evt_...` identifier.
    pub fn new(event_type: impl Into<String>, ts: f64, data: JsonValue) -> Self {
        Self {
            event_type: event_type.into(),
            id: Self::new_id(),
            session: None,
            ts,
            data,
        }
    }

    /// Generates an event identifier (`evt_` + 20 lowercase hex digits).
    pub fn new_id() -> String {
        static COUNTER: AtomicUsize = AtomicUsize::new(1);
        if let Ok(hex) = random_hex() {
            return format!("evt_{}", &hex[..20]);
        }
        let n = COUNTER.fetch_add(1, Ordering::Relaxed) as u128;
        let mut h = DefaultHasher::new();
        n.hash(&mut h);
        std::time::SystemTime::now().hash(&mut h);
        format!("evt_{:016x}{:04x}", h.finish(), (n & 0xffff) as u16)
    }

    /// Serializes this envelope with sorted keys and unescaped slashes.
    pub fn encode(&self) -> Result<String, BrainProcessError> {
        let mut out = String::with_capacity(
            64 + self.id.len()
                + self.event_type.len()
                + self.session.as_deref().map_or(0, str::len),
        );
        out.push_str("{\"data\":");
        write_json_value(&self.data, &mut out)?;
        out.push_str(",\"id\":");
        write_json_string(&self.id, &mut out);
        if let Some(session) = &self.session {
            out.push_str(",\"session\":");
            write_json_string(session, &mut out);
        }
        out.push_str(",\"ts\":");
        if !self.ts.is_finite() {
            return Err(BrainProcessError::Json("non-finite number".into()));
        }
        if self.ts == 0.0 {
            out.push('0');
        } else {
            let _ = write!(out, "{}", self.ts);
        }
        out.push_str(",\"type\":");
        write_json_string(&self.event_type, &mut out);
        out.push('}');
        Ok(out)
    }

    /// Parses a JSON envelope string.
    pub fn decode(text: &str) -> Result<Self, BrainProcessError> {
        let root = JsonValue::parse(text)?;
        let obj = root
            .as_object()
            .ok_or_else(|| BrainProcessError::Json("envelope must be an object".into()))?;
        let event_type = obj
            .get("type")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| BrainProcessError::Json("envelope missing string 'type'".into()))?
            .to_owned();
        let id = obj
            .get("id")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| BrainProcessError::Json("envelope missing string 'id'".into()))?
            .to_owned();
        let session = match obj.get("session") {
            None | Some(JsonValue::Null) => None,
            Some(JsonValue::String(s)) => Some(s.clone()),
            Some(_) => {
                return Err(BrainProcessError::Json(
                    "envelope 'session' must be string or null".into(),
                ));
            }
        };
        let ts = obj
            .get("ts")
            .and_then(JsonValue::as_f64)
            .filter(|t| t.is_finite())
            .ok_or_else(|| BrainProcessError::Json("envelope missing finite number 'ts'".into()))?;
        let data = obj
            .get("data")
            .cloned()
            .ok_or_else(|| BrainProcessError::Json("envelope missing 'data'".into()))?;
        Ok(Self {
            event_type,
            id,
            session,
            ts,
            data,
        })
    }
}

/// Owned binary media frame backed by [`crate::ff_c_media`] wire encoding (`>BdI`).
#[derive(Debug, Clone, PartialEq)]
pub struct OwnedMediaFrame {
    pub kind: MediaKind,
    pub ts: f64,
    pub seq: u32,
    pub payload: Vec<u8>,
}

impl OwnedMediaFrame {
    /// Constructs a new owned binary media frame.
    pub fn new(kind: MediaKind, ts: f64, seq: u32, payload: Vec<u8>) -> Self {
        Self {
            kind,
            ts,
            seq,
            payload,
        }
    }

    /// Encodes this frame into wire bytes (`[1B kind][8B be f64 ts][4B be u32 seq][payload]`).
    pub fn encode(&self) -> Vec<u8> {
        MediaFrame::new(self.kind, self.ts, self.seq, &self.payload).encode()
    }

    /// Validates and decodes an owned media frame from raw wire bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, MediaFrameError> {
        let view = MediaFrame::decode(bytes)?;
        Ok(Self {
            kind: view.header.kind,
            ts: view.header.ts,
            seq: view.header.seq,
            payload: view.payload.to_vec(),
        })
    }

    /// Wire byte length (`HEADER_BYTES + payload.len()`).
    pub fn wire_len(&self) -> usize {
        HEADER_BYTES + self.payload.len()
    }
}

/// Formats a WebSocket close code and optional UTF-8 reason matching `BrainConnection.swift`.
pub fn format_close_message(code: u16, reason: Option<&[u8]>) -> String {
    let r = reason
        .map(|bytes| String::from_utf8_lossy(bytes).into_owned())
        .unwrap_or_default();
    if r.is_empty() {
        format!("closed ({code})")
    } else {
        format!("closed ({code}): {r}")
    }
}

// ---------------------------------------------------------------------------
// BrainConnection (port of FreefallClient/BrainConnection.swift)
// ---------------------------------------------------------------------------

type EventCallback = Arc<dyn Fn(Envelope) + Send + Sync>;
type MediaCallback = Arc<dyn Fn(OwnedMediaFrame) + Send + Sync>;
type OpenCallback = Arc<dyn Fn() + Send + Sync>;
type CloseCallback = Arc<dyn Fn(String) + Send + Sync>;

#[derive(Default)]
struct ConnectionCallbacks {
    on_event: Option<EventCallback>,
    on_media: Option<MediaCallback>,
    on_open: Option<OpenCallback>,
    on_close: Option<CloseCallback>,
    sent_tap: Option<EventCallback>,
}

enum OutgoingCmd {
    Text(String),
    Binary(Vec<u8>),
    Close,
}

struct SharedConnState {
    is_open: AtomicBool,
    active: AtomicBool,
    sent_events: AtomicUsize,
    sent_frames: AtomicUsize,
    max_message_size: AtomicUsize,
    callbacks: Mutex<ConnectionCallbacks>,
}

impl SharedConnState {
    fn new(max_message_size: usize) -> Self {
        Self {
            is_open: AtomicBool::new(false),
            active: AtomicBool::new(false),
            sent_events: AtomicUsize::new(0),
            sent_frames: AtomicUsize::new(0),
            max_message_size: AtomicUsize::new(max_message_size),
            callbacks: Mutex::new(ConnectionCallbacks::default()),
        }
    }

    fn fire_open(&self) {
        self.is_open.store(true, Ordering::Release);
        let cb = self.callbacks.lock().ok().and_then(|c| c.on_open.clone());
        if let Some(cb) = cb {
            cb();
        }
    }

    fn fire_event(&self, env: Envelope) {
        let cb = self.callbacks.lock().ok().and_then(|c| c.on_event.clone());
        if let Some(cb) = cb {
            cb(env);
        }
    }

    fn fire_media(&self, frame: OwnedMediaFrame) {
        let cb = self.callbacks.lock().ok().and_then(|c| c.on_media.clone());
        if let Some(cb) = cb {
            cb(frame);
        }
    }

    fn fire_sent_tap(&self, env: Envelope) {
        let cb = self.callbacks.lock().ok().and_then(|c| c.sent_tap.clone());
        if let Some(cb) = cb {
            cb(env);
        }
    }

    /// Transitions to closed exactly once while `is_open || active`, matching Swift `closed(_:)`.
    fn closed(&self, why: String) {
        let was_open = self.is_open.swap(false, Ordering::AcqRel);
        let was_active = self.active.swap(false, Ordering::AcqRel);
        if !was_open && !was_active {
            return;
        }
        let cb = self.callbacks.lock().ok().and_then(|c| c.on_close.clone());
        if let Some(cb) = cb {
            cb(why);
        }
    }
}

/// One WebSocket connection to the brain (`/v1/session`).
///
/// Text frames carry JSON [`Envelope`]s and binary frames carry [`OwnedMediaFrame`]s.
/// Background I/O runs on a dedicated worker thread owning the [`Transport`].
pub struct BrainConnection {
    pub url: String,
    shared: Arc<SharedConnState>,
    cmd_tx: Option<mpsc::Sender<OutgoingCmd>>,
    worker: Option<JoinHandle<()>>,
}

impl BrainConnection {
    /// Creates a disconnected [`BrainConnection`] targeting `url`.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            shared: Arc::new(SharedConnState::new(MAX_MESSAGE_SIZE)),
            cmd_tx: None,
            worker: None,
        }
    }

    /// Sets the maximum incoming WebSocket message size (defaults to [`MAX_MESSAGE_SIZE`]).
    pub fn set_max_message_size(&self, max_bytes: usize) {
        self.shared
            .max_message_size
            .store(max_bytes, Ordering::Release);
    }

    /// Returns the configured maximum incoming message size.
    pub fn max_message_size(&self) -> usize {
        self.shared.max_message_size.load(Ordering::Acquire)
    }

    /// Registers a callback invoked when a valid JSON [`Envelope`] arrives.
    pub fn set_on_event<F>(&self, f: F)
    where
        F: Fn(Envelope) + Send + Sync + 'static,
    {
        if let Ok(mut cbs) = self.shared.callbacks.lock() {
            cbs.on_event = Some(Arc::new(f));
        }
    }

    /// Registers a callback invoked when a valid binary [`OwnedMediaFrame`] arrives.
    pub fn set_on_media<F>(&self, f: F)
    where
        F: Fn(OwnedMediaFrame) + Send + Sync + 'static,
    {
        if let Ok(mut cbs) = self.shared.callbacks.lock() {
            cbs.on_media = Some(Arc::new(f));
        }
    }

    /// Registers a callback invoked when the WebSocket connection opens.
    pub fn set_on_open<F>(&self, f: F)
    where
        F: Fn() + Send + Sync + 'static,
    {
        if let Ok(mut cbs) = self.shared.callbacks.lock() {
            cbs.on_open = Some(Arc::new(f));
        }
    }

    /// Registers a callback invoked once when the connection closes or errors.
    pub fn set_on_close<F>(&self, f: F)
    where
        F: Fn(String) + Send + Sync + 'static,
    {
        if let Ok(mut cbs) = self.shared.callbacks.lock() {
            cbs.on_close = Some(Arc::new(f));
        }
    }

    /// Registers a test tap invoked synchronously on every encoded outgoing [`Envelope`].
    pub fn set_sent_tap<F>(&self, f: F)
    where
        F: Fn(Envelope) + Send + Sync + 'static,
    {
        if let Ok(mut cbs) = self.shared.callbacks.lock() {
            cbs.sent_tap = Some(Arc::new(f));
        }
    }

    /// Returns `true` while the connection is open.
    pub fn is_open(&self) -> bool {
        self.shared.is_open.load(Ordering::Acquire)
    }

    /// Returns the number of encoded envelopes passed to [`Self::send_event`].
    pub fn sent_events(&self) -> usize {
        self.shared.sent_events.load(Ordering::Acquire)
    }

    /// Returns the number of binary media frames passed to [`Self::send_media`].
    pub fn sent_frames(&self) -> usize {
        self.shared.sent_frames.load(Ordering::Acquire)
    }

    /// Opens a loopback WebSocket connection to `self.url` with [`DEFAULT_CONNECT_TIMEOUT`].
    pub fn connect(&mut self) -> Result<(), BrainProcessError> {
        self.connect_with_timeout(DEFAULT_CONNECT_TIMEOUT)
    }

    /// Opens a loopback WebSocket connection to `self.url` using `timeout`.
    pub fn connect_with_timeout(&mut self, timeout: Duration) -> Result<(), BrainProcessError> {
        let transport =
            WsTransport::connect(&self.url, timeout).map_err(BrainProcessError::Connection)?;
        self.attach_transport(transport);
        Ok(())
    }

    /// Attaches an already-connected [`Transport`] (e.g. a loopback or in-memory test pair)
    /// and starts the background read/write pump.
    pub fn attach_transport<T>(&mut self, transport: T)
    where
        T: Transport + Send + 'static,
    {
        self.close();
        self.join_reader();
        let (tx, rx) = mpsc::channel();
        self.cmd_tx = Some(tx);
        self.shared.active.store(true, Ordering::Release);
        self.shared.fire_open();
        let shared = Arc::clone(&self.shared);
        self.worker = Some(thread::spawn(move || {
            run_connection_loop(transport, rx, shared)
        }));
    }

    /// Closes the connection normally without waiting for the peer to echo close.
    pub fn close(&mut self) {
        if let Some(tx) = self.cmd_tx.take() {
            let _ = tx.send(OutgoingCmd::Close);
        }
        self.shared.is_open.store(false, Ordering::Release);
    }

    /// Waits for the background worker thread to exit, if running.
    pub fn join_reader(&mut self) {
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }

    /// Encodes and sends a JSON [`Envelope`].
    ///
    /// Encoding failures return `Err` without incrementing [`Self::sent_events`].
    /// When disconnected, the event is still counted and passed to `sent_tap`,
    /// mirroring Swift's `BrainConnection.send(_:)`.
    pub fn send_event(&self, env: &Envelope) -> Result<(), BrainProcessError> {
        let text = env.encode()?;
        self.shared.sent_events.fetch_add(1, Ordering::AcqRel);
        self.shared.fire_sent_tap(env.clone());
        if let Some(tx) = &self.cmd_tx
            && tx.send(OutgoingCmd::Text(text)).is_err()
        {
            self.shared.closed("send failed: connection closed".into());
            return Err(BrainProcessError::Connection("connection closed".into()));
        }
        Ok(())
    }

    /// Encodes and sends a binary [`OwnedMediaFrame`].
    pub fn send_media(&self, frame: &OwnedMediaFrame) -> Result<(), BrainProcessError> {
        let bytes = frame.encode();
        self.shared.sent_frames.fetch_add(1, Ordering::AcqRel);
        if let Some(tx) = &self.cmd_tx
            && tx.send(OutgoingCmd::Binary(bytes)).is_err()
        {
            self.shared.closed("send failed: connection closed".into());
            return Err(BrainProcessError::Connection("connection closed".into()));
        }
        Ok(())
    }

    /// Processes a WebSocket close frame notification directly (matching URLSession delegate).
    pub fn handle_did_close(&self, code: u16, reason: Option<&[u8]>) {
        self.shared.closed(format_close_message(code, reason));
    }
}

impl Drop for BrainConnection {
    fn drop(&mut self) {
        self.close();
        self.join_reader();
    }
}

fn run_connection_loop<T: Transport>(
    mut transport: T,
    rx: mpsc::Receiver<OutgoingCmd>,
    shared: Arc<SharedConnState>,
) {
    loop {
        while let Ok(cmd) = rx.try_recv() {
            match cmd {
                OutgoingCmd::Text(text) => {
                    if let Err(err) = transport.send_text(text) {
                        shared.closed(format!("send failed: {err}"));
                        return;
                    }
                }
                OutgoingCmd::Binary(bytes) => {
                    if let Err(err) = transport.send_binary(bytes) {
                        shared.closed(format!("send failed: {err}"));
                        return;
                    }
                }
                OutgoingCmd::Close => {
                    shared.is_open.store(false, Ordering::Release);
                    shared.active.store(false, Ordering::Release);
                    return;
                }
            }
        }

        match transport.recv(READER_POLL_INTERVAL) {
            Ok(Some(Incoming::Text(text))) => {
                let max = shared.max_message_size.load(Ordering::Acquire);
                if text.len() > max {
                    shared.closed(format!("message exceeds max size ({max} bytes)"));
                    return;
                }
                if let Ok(env) = Envelope::decode(&text) {
                    shared.fire_event(env);
                }
            }
            Ok(Some(Incoming::Binary(bytes))) => {
                let max = shared.max_message_size.load(Ordering::Acquire);
                if bytes.len() > max {
                    shared.closed(format!("message exceeds max size ({max} bytes)"));
                    return;
                }
                if let Ok(frame) = OwnedMediaFrame::decode(&bytes) {
                    shared.fire_media(frame);
                }
            }
            Ok(Some(Incoming::Closed)) => {
                let reason = transport
                    .close_reason()
                    .unwrap_or_else(|| "connection closed".to_owned());
                shared.closed(reason);
                return;
            }
            Ok(None) => {}
            Err(err) => {
                shared.closed(err);
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// BrainProcess supporting types & pure launch helpers
// ---------------------------------------------------------------------------

/// Result of [`BrainProcess::ensure`] or [`BrainProcess::start`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// Another Freefall brain answered (or URL is remote); we use it as is.
    AlreadyRunning,
    /// This process started the brain (or confirmed our running child).
    Started,
    /// Plain-language failure message suitable for display in the UI.
    Failed(String),
}

/// Recorded Python/repo location from `brain.json`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BrainInstall {
    pub python: Option<String>,
    pub root: Option<String>,
}

/// Resolved command used to launch the brain or a `freefall` CLI tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrainCommand {
    pub executable: String,
    pub arguments: Vec<String>,
    /// `true` when pointing at the relocatable Python bundled inside the app.
    pub bundled: bool,
}

/// Normalized loopback host and port parsed from a brain URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalEndpoint {
    pub host: String,
    pub port: u16,
}

/// Verified owner session URL (literal bound IP) and token for our child brain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnerConnection {
    pub url: String,
    pub token: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OwnerInfo {
    token: String,
    host: String,
    port: u16,
    requested: u16,
}

/// Returns the default `brain.log` path for the current OS.
pub fn default_log_path() -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        return user_home()
            .join("Library")
            .join("Logs")
            .join("Freefall")
            .join("brain.log");
    }
    #[cfg(windows)]
    {
        let base = std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(user_home);
        base.join("Freefall").join("Logs").join("brain.log")
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        let base = std::env::var_os("XDG_STATE_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| user_home().join(".local").join("state"));
        base.join("freefall").join("brain.log")
    }
}

/// Creates the parent directory of [`default_log_path`] (best effort) and returns the path.
pub fn ensure_default_log_path() -> PathBuf {
    let path = default_log_path();
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    path
}

/// Returns the default `brain.json` install manifest path for the current OS.
pub fn install_json_path() -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        return user_home()
            .join("Library")
            .join("Application Support")
            .join("Freefall")
            .join("brain.json");
    }
    #[cfg(windows)]
    {
        let base = std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(user_home);
        base.join("Freefall").join("brain.json")
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        let base = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| user_home().join(".config"));
        base.join("freefall").join("brain.json")
    }
}

fn user_home() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Reads a [`BrainInstall`] manifest from `path`, returning `None` if missing or invalid.
pub fn read_install_from(path: &Path) -> Option<BrainInstall> {
    let text = fs::read_to_string(path).ok()?;
    parse_install_json(&text).ok()
}

/// Parses a `brain.json` manifest string into [`BrainInstall`].
pub fn parse_install_json(text: &str) -> Result<BrainInstall, BrainProcessError> {
    let val = JsonValue::parse(text)?;
    let obj = val
        .as_object()
        .ok_or_else(|| BrainProcessError::Json("install manifest must be an object".into()))?;
    let python = match obj.get("python") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::String(s)) => Some(s.clone()),
        Some(_) => {
            return Err(BrainProcessError::Json(
                "install 'python' must be string or null".into(),
            ));
        }
    };
    let root = match obj.get("root") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::String(s)) => Some(s.clone()),
        Some(_) => {
            return Err(BrainProcessError::Json(
                "install 'root' must be string or null".into(),
            ));
        }
    };
    Ok(BrainInstall { python, root })
}

/// Reads [`BrainInstall`] from the default [`install_json_path`].
pub fn read_install() -> Option<BrainInstall> {
    read_install_from(&install_json_path())
}

/// Candidate paths for the `uv` executable.
pub fn uv_candidates() -> Vec<String> {
    let home = user_home().to_string_lossy().into_owned();
    let mut out = vec![
        format!("{home}/.local/bin/uv"),
        "/opt/homebrew/bin/uv".to_owned(),
        "/usr/local/bin/uv".to_owned(),
        format!("{home}/.cargo/bin/uv"),
    ];
    #[cfg(windows)]
    {
        out.push(format!("{home}\\.local\\bin\\uv.exe"));
        out.push(format!("{home}\\.cargo\\bin\\uv.exe"));
    }
    out
}

/// Path to the bundled Python interpreter inside `bundle_path`.
pub fn bundled_python(bundle_path: &str) -> String {
    let base = bundle_path.trim_end_matches(['/', '\\']);
    format!("{base}/{BUNDLED_BRAIN_DIR}/python/bin/python3")
}

/// Computes `<root>` when the app runs from `<root>/app/build/Freefall.app`.
pub fn root_next_to(bundle_path: &str) -> String {
    let mut path = PathBuf::from(bundle_path);
    for _ in 0..3 {
        path.pop();
    }
    path.to_string_lossy().into_owned()
}

/// Selects the interpreter command for arbitrary `python <args>` invocation.
pub fn python_command(
    python_arguments: &[String],
    install: Option<&BrainInstall>,
    bundle_path: &str,
    uv_paths: &[String],
    exists: impl Fn(&str) -> bool,
) -> Result<BrainCommand, BrainProcessError> {
    let bundled = bundled_python(bundle_path);
    if exists(&bundled) {
        let mut arguments: Vec<String> = BUNDLED_FLAGS.iter().map(|s| (*s).to_owned()).collect();
        arguments.extend_from_slice(python_arguments);
        return Ok(BrainCommand {
            executable: bundled,
            arguments,
            bundled: true,
        });
    }

    let near_root = root_next_to(bundle_path);
    let mut roots = Vec::new();
    if let Some(root) = install.and_then(|i| i.root.as_deref())
        && exists(&format!("{root}/pyproject.toml"))
    {
        roots.push(root.to_owned());
    }
    if exists(&format!("{near_root}/pyproject.toml")) {
        roots.push(near_root);
    }

    let mut pythons = Vec::new();
    if let Some(py) = install.and_then(|i| i.python.as_deref()) {
        pythons.push(py.to_owned());
    }
    for root in &roots {
        pythons.push(format!("{root}/.venv/bin/python"));
    }
    if let Some(py) = pythons.into_iter().find(|p| exists(p)) {
        return Ok(BrainCommand {
            executable: py,
            arguments: python_arguments.to_vec(),
            bundled: false,
        });
    }

    if let Some(root) = roots.first()
        && let Some(uv) = uv_paths.iter().find(|p| exists(p))
    {
        let mut arguments = vec![
            "run".to_owned(),
            "--quiet".to_owned(),
            "--project".to_owned(),
            root.clone(),
            "python".to_owned(),
        ];
        arguments.extend_from_slice(python_arguments);
        return Ok(BrainCommand {
            executable: uv.clone(),
            arguments,
            bundled: false,
        });
    }

    Err(BrainProcessError::NotInstalled)
}

/// Resolves the `freefall.cli serve ...` command for launching the local brain.
#[allow(clippy::too_many_arguments)]
pub fn launch_command(
    install: Option<&BrainInstall>,
    bundle_path: &str,
    uv_paths: &[String],
    host: &str,
    port: u16,
    provider_spec: &str,
    extra_arguments: &[String],
    exists: impl Fn(&str) -> bool,
) -> Result<BrainCommand, BrainProcessError> {
    let mut serve = vec![
        "-m".to_owned(),
        "freefall.cli".to_owned(),
        "serve".to_owned(),
        "--host".to_owned(),
        host.to_owned(),
        "--port".to_owned(),
        port.to_string(),
        "--app-provider".to_owned(),
        provider_spec.to_owned(),
    ];
    serve.extend_from_slice(extra_arguments);
    python_command(&serve, install, bundle_path, uv_paths, exists)
}

/// Resolves a `freefall.cli <arguments...>` tool command with the installed brain's Python.
pub fn tool_command(
    install: Option<&BrainInstall>,
    bundle_path: &str,
    uv_paths: &[String],
    arguments: &[String],
    exists: impl Fn(&str) -> bool,
) -> Result<BrainCommand, BrainProcessError> {
    let mut full = vec!["-m".to_owned(), "freefall.cli".to_owned()];
    full.extend_from_slice(arguments);
    python_command(&full, install, bundle_path, uv_paths, exists)
}

/// Returns `true` if `name` is an inherited model API key environment variable (case-insensitive).
pub fn is_inherited_api_key_env(name: &str) -> bool {
    let bytes = name.as_bytes();
    (bytes.len() >= 8 && bytes[bytes.len() - 8..].eq_ignore_ascii_case(b"_API_KEY"))
        || KEY_ACCOUNTS.iter().any(|k| k.eq_ignore_ascii_case(name))
}

/// Builds the child process environment: strips inherited API keys and any prior owner token,
/// inserts non-empty `keys`, sets `FREEFALL_OWNER_TOKEN`, `FREEFALL_APP_KEYS`,
/// `FREEFALL_EXIT_WITH_APP=1`, and `PYTHONUNBUFFERED=1`.
pub fn child_environment(
    base: &BTreeMap<String, String>,
    keys: &BTreeMap<String, String>,
    owner_token: Option<&str>,
) -> BTreeMap<String, String> {
    let mut env: BTreeMap<String, String> = base
        .iter()
        .filter(|(k, _)| !is_inherited_api_key_env(k))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    env.remove(OWNER_TOKEN_ENV);

    let mut key_names = Vec::with_capacity(keys.len());
    for (k, v) in keys {
        if !v.is_empty() {
            env.insert(k.clone(), v.clone());
            key_names.push(k.as_str());
        }
    }

    if let Some(token) = owner_token {
        env.insert(OWNER_TOKEN_ENV.to_owned(), token.to_owned());
    }
    env.insert(APP_KEYS_ENV.to_owned(), key_names.join(","));
    env.insert(EXIT_WITH_APP_ENV.to_owned(), "1".to_owned());
    env.insert(PYTHONUNBUFFERED_ENV.to_owned(), "1".to_owned());
    env
}

/// Generates a fresh 32-byte random hex owner token (64 lowercase hex digits).
pub fn new_owner_token() -> Result<String, String> {
    random_hex()
}

/// Computes an in-memory fingerprint of non-empty sorted `(key, value)` pairs.
pub fn keys_fingerprint(keys: &BTreeMap<String, String>) -> u64 {
    let mut hasher = DefaultHasher::new();
    for (k, v) in keys {
        if !v.is_empty() {
            k.hash(&mut hasher);
            v.hash(&mut hasher);
        }
    }
    hasher.finish()
}

/// Computes `brain.1.log`..`brain.<keep>.log` next to `log`, newest first.
pub fn previous_log_paths(log: &Path, keep: usize) -> Vec<PathBuf> {
    if keep == 0 {
        return Vec::new();
    }
    let dir = log.parent().unwrap_or_else(|| Path::new(""));
    let stem = log
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let ext = log
        .extension()
        .map(|e| e.to_string_lossy().into_owned())
        .unwrap_or_default();
    (1..=keep)
        .map(|i| {
            let name = if ext.is_empty() {
                format!("{stem}.{i}")
            } else {
                format!("{stem}.{i}.{ext}")
            };
            dir.join(name)
        })
        .collect()
}

/// Rotates a non-empty `log` to `.1`..`.<keep>` and recreates an empty owner-only (`0600`) file.
///
/// Never panics or returns an error: rotation failures fall back to creating/truncating `log`.
pub fn rotate_logs(log: &Path, keep: usize) {
    if let Some(parent) = log.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = fs::create_dir_all(parent);
    }
    let older = previous_log_paths(log, keep);
    let size = fs::metadata(log).map(|m| m.len()).unwrap_or(0);
    if size > 0
        && let Some(last) = older.last()
    {
        let _ = fs::remove_file(last);
        for i in (1..older.len()).rev() {
            if older[i - 1].exists() {
                let _ = fs::rename(&older[i - 1], &older[i]);
            }
        }
        let _ = fs::rename(log, &older[0]);
    }
    let _ = create_private_empty_file(log);
}

fn create_private_empty_file(path: &Path) -> std::io::Result<()> {
    let mut opts = OpenOptions::new();
    opts.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let _file = opts.open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

/// Parses a URL string and returns the normalized loopback [`LocalEndpoint`], if local.
///
/// `localhost` is normalized to `127.0.0.1` so sessions connect to the literal IP bound by
/// the child brain. Missing ports default to [`DEFAULT_BRAIN_PORT`] (`8765`).
pub fn local_endpoint(url_str: &str) -> Option<LocalEndpoint> {
    let parts = split_url_authority(url_str)?;
    let normalized = if parts.host == "127.0.0.1" || parts.host.eq_ignore_ascii_case("localhost") {
        "127.0.0.1"
    } else if parts.host == "::1" {
        "::1"
    } else {
        return None;
    };
    let port = match parts.port {
        Some(p) => p,
        None => DEFAULT_BRAIN_PORT,
    };
    Some(LocalEndpoint {
        host: normalized.to_owned(),
        port,
    })
}

/// Rewrites only the host and port inside `url_str`, preserving scheme, userinfo, path,
/// query, and fragment. IPv6 hosts are automatically bracketed.
pub fn rewrite_url_host_port(url_str: &str, host: &str, port: u16) -> Option<String> {
    let parts = split_url_authority(url_str)?;
    let formatted_host = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_owned()
    };
    let userinfo = parts.userinfo.unwrap_or("");
    Some(format!(
        "{}://{userinfo}{formatted_host}:{port}{}",
        parts.scheme, parts.rest
    ))
}

struct UrlParts<'a> {
    scheme: &'a str,
    userinfo: Option<&'a str>,
    host: &'a str,
    port: Option<u16>,
    rest: &'a str,
}

fn split_url_authority(url_str: &str) -> Option<UrlParts<'_>> {
    let (scheme, after_scheme) = url_str.split_once("://")?;
    if scheme.is_empty()
        || !scheme
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        return None;
    }
    let auth_end = after_scheme
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme.len());
    let authority = &after_scheme[..auth_end];
    let rest = &after_scheme[auth_end..];
    if authority.is_empty() {
        return None;
    }
    let (userinfo, hostport) = match authority.rfind('@') {
        Some(idx) => (Some(&authority[..=idx]), &authority[idx + 1..]),
        None => (None, authority),
    };
    let (host, port_str) = if let Some(after_open) = hostport.strip_prefix('[') {
        let close = after_open.find(']')?;
        let inner = &after_open[..close];
        let trailing = &after_open[close + 1..];
        if trailing.is_empty() {
            (inner, None)
        } else {
            let p = trailing.strip_prefix(':')?;
            (inner, Some(p))
        }
    } else if let Some((h, p)) = hostport.rsplit_once(':') {
        if h.contains(':') {
            return None;
        }
        (h, Some(p))
    } else {
        (hostport, None)
    };
    if host.is_empty() {
        return None;
    }
    let port = match port_str {
        None | Some("") => None,
        Some(p) => {
            if !p.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let parsed: u16 = p.parse().ok()?;
            if parsed == 0 {
                return None;
            }
            Some(parsed)
        }
    };
    Some(UrlParts {
        scheme,
        userinfo,
        host,
        port,
        rest,
    })
}

/// Returns the first port in `(after + 1)..=min(after + count, 65535)` accepted by `is_free`.
pub fn next_free_port(after: u16, count: u16, is_free: impl Fn(u16) -> bool) -> Option<u16> {
    if after == u16::MAX || count == 0 {
        return None;
    }
    let start = after + 1;
    let end = after.saturating_add(count);
    (start..=end).find(|&port| is_free(port))
}

/// Plain-language message when the requested port and the next `count` fallback ports are taken.
pub fn ports_taken_message(port: u16, count: u16) -> String {
    format!(
        "Port {port} and the next {count} are used by other programs (not a Freefall brain), so Freefall's brain could not start. Quit one of them (to see which: lsof -nP -iTCP:{port} -sTCP:LISTEN), or set another port in Settings > Brain."
    )
}

/// Plain-language note when our brain moved off `requested` to `port`.
pub fn moved_port_note(requested: u16, port: u16) -> String {
    format!(
        "Port {requested} is used by another program (not a Freefall brain), so Freefall's brain listens on {port} this time."
    )
}

/// Turns the tail of `brain.log` into one plain-language explanation sentence.
pub fn explain_failure(log_tail: &str, port: u16, bundled: bool) -> String {
    if bundled
        && (log_tail.contains("No module named")
            || log_tail.contains("ModuleNotFoundError")
            || log_tail.contains("Library not loaded")
            || log_tail.contains("code signature"))
    {
        return "Freefall's built-in brain is damaged. Download Freefall again and replace the app."
            .to_owned();
    }
    if log_tail.contains("No module named") || log_tail.contains("ModuleNotFoundError") {
        return "The brain's Python setup is incomplete. In the Freefall folder, run: make app"
            .to_owned();
    }
    if log_tail.contains("already in use")
        || log_tail.contains("Address already in use")
        || log_tail.contains("Errno 48")
    {
        return format!(
            "Port {port} is taken by another program. Quit it, or change the brain URL in Settings."
        );
    }
    if log_tail.contains("must be private") {
        return "The folder ~/.freefall is shared with other users. Run: chmod 700 ~/.freefall"
            .to_owned();
    }
    if log_tail.contains("requires a different Python") || log_tail.contains("SyntaxError") {
        return "The brain needs Python 3.11 or newer. Run: make app".to_owned();
    }
    if let Some(last) = log_tail
        .split('\n')
        .map(str::trim)
        .rfind(|line| !line.is_empty())
    {
        let preview: String = last.chars().take(160).collect();
        return format!("The brain stopped: {preview}");
    }
    "The brain did not start. See ~/Library/Logs/Freefall/brain.log".to_owned()
}

// ---------------------------------------------------------------------------
// Secret & token redaction (mirrors BrainLaunch.redact)
// ---------------------------------------------------------------------------

/// Replaces `user:password@` in URLs inside whitespace-delimited tokens.
pub fn scrub_url_credentials(text: &str) -> String {
    if !text.contains("://") {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut token = String::new();
    let flush = |tok: &mut String, dst: &mut String| {
        if let Some(scheme_idx) = tok.find("://") {
            let after_scheme = scheme_idx + 3;
            if let Some(at_idx) = tok.rfind('@')
                && at_idx > after_scheme
            {
                dst.push_str(&tok[..after_scheme]);
                dst.push_str("[redacted]");
                dst.push_str(&tok[at_idx..]);
                tok.clear();
                return;
            }
        }
        dst.push_str(tok);
        tok.clear();
    };
    for ch in text.chars() {
        if ch.is_whitespace() {
            flush(&mut token, &mut out);
            out.push(ch);
        } else {
            token.push(ch);
        }
    }
    flush(&mut token, &mut out);
    out
}

/// Scrubs explicit secrets (len >= 8, longest first), URL credentials, and common API token shapes.
pub fn redact(text: &str, secrets: &[String]) -> String {
    let mut out = text.to_owned();
    let mut unique: Vec<&str> = secrets
        .iter()
        .map(String::as_str)
        .filter(|s| s.len() >= 8)
        .collect();
    if !unique.is_empty() {
        unique.sort_unstable_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        unique.dedup();
        for secret in unique {
            if out.contains(secret) {
                out = out.replace(secret, "[redacted]");
            }
        }
    }
    out = scrub_url_credentials(&out);
    out = redact_bearer_basic(&out);
    out = redact_authorization_headers(&out);
    out = redact_query_params(&out);
    out = redact_key_value_headers(&out);
    out = redact_named_assignments(&out);
    out = redact_token_prefixes(&out);
    out
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_auth_value_stop(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '"' | '\'' | ',' | ';' | '&' | '}')
}

fn match_auth_scheme_ci(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    for &scheme in AUTH_SCHEMES {
        let len = scheme.len();
        if bytes.len() >= len && bytes[..len].eq_ignore_ascii_case(scheme.as_bytes()) {
            return Some(len);
        }
    }
    // SCRAM-SHA-[0-9]+
    let prefix = b"scram-sha-";
    if bytes.len() > prefix.len()
        && bytes[..prefix.len()].eq_ignore_ascii_case(prefix)
        && bytes[prefix.len()].is_ascii_digit()
    {
        let mut end = prefix.len();
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
        }
        return Some(end);
    }
    None
}

fn match_scheme_word_ci(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    for prefix in [&b"bearer"[..], &b"basic"[..]] {
        let len = prefix.len();
        if bytes.len() >= len && bytes[..len].eq_ignore_ascii_case(prefix) {
            let next_ok = bytes.get(len).is_none_or(|b| !is_word_byte(*b));
            if next_ok {
                return Some(len);
            }
        }
    }
    if let Some(len) = match_auth_scheme_ci(s) {
        let next_ok = bytes.get(len).is_none_or(|b| !is_word_byte(*b));
        if next_ok {
            return Some(len);
        }
    }
    None
}

fn skip_ascii_ws(s: &str, mut idx: usize) -> usize {
    while let Some(ch) = s[idx..].chars().next() {
        if ch.is_whitespace() {
            idx += ch.len_utf8();
        } else {
            break;
        }
    }
    idx
}

fn take_until<F>(s: &str, mut idx: usize, stop: F) -> usize
where
    F: Fn(char) -> bool,
{
    while let Some(ch) = s[idx..].chars().next() {
        if stop(ch) {
            break;
        }
        idx += ch.len_utf8();
    }
    idx
}

fn redact_bearer_basic(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < bytes.len() {
        let at_boundary = i == 0 || !is_word_byte(bytes[i - 1]);
        if at_boundary {
            let matched = if bytes.len() - i >= 6 && bytes[i..i + 6].eq_ignore_ascii_case(b"bearer")
            {
                Some(6)
            } else if bytes.len() - i >= 5 && bytes[i..i + 5].eq_ignore_ascii_case(b"basic") {
                Some(5)
            } else {
                None
            };
            if let Some(kw_len) = matched {
                let ws_start = i + kw_len;
                let tok_start = skip_ascii_ws(input, ws_start);
                if tok_start > ws_start {
                    let mut tok_end = tok_start;
                    while tok_end < bytes.len() {
                        let b = bytes[tok_end];
                        if b.is_ascii_alphanumeric()
                            || matches!(b, b'.' | b'_' | b'~' | b'+' | b'/' | b'=' | b'-')
                        {
                            tok_end += 1;
                        } else {
                            break;
                        }
                    }
                    if tok_end - tok_start >= 6 {
                        out.push_str(&input[i..ws_start]);
                        out.push_str(" [redacted]");
                        i = tok_end;
                        continue;
                    }
                }
            }
        }
        let ch = input[i..].chars().next().expect("valid utf-8");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_authorization_headers(input: &str) -> String {
    const NEEDLE: &[u8] = b"authorization";
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes.len() - i >= NEEDLE.len()
            && bytes[i..i + NEEDLE.len()].eq_ignore_ascii_case(NEEDLE)
        {
            let mut j = i + NEEDLE.len();
            if bytes.get(j) == Some(&b'"') {
                j += 1;
            }
            j = skip_ascii_ws(input, j);
            if matches!(bytes.get(j), Some(b':' | b'=')) {
                j += 1;
                j = skip_ascii_ws(input, j);
                if bytes.get(j) == Some(&b'"') {
                    j += 1;
                }
                let val_start = j;
                let non_ws = skip_ascii_ws(input, val_start);
                if let Some(scheme_len) = match_auth_scheme_ci(&input[non_ws..]) {
                    let after_scheme = non_ws + scheme_len;
                    let tok_start = skip_ascii_ws(input, after_scheme);
                    if tok_start > after_scheme {
                        let tok_end = take_until(input, tok_start, is_auth_value_stop);
                        if tok_end - tok_start >= 6 {
                            out.push_str(&input[i..tok_start]);
                            out.push_str("[redacted]");
                            i = tok_end;
                            continue;
                        }
                    }
                }
                if match_scheme_word_ci(&input[non_ws..]).is_none() {
                    let val_end =
                        take_until(input, val_start, |c| matches!(c, '\r' | '\n' | '"' | '\''));
                    if val_end > val_start {
                        out.push_str(&input[i..val_start]);
                        out.push_str("[redacted]");
                        i = val_end;
                        continue;
                    }
                }
            }
        }
        let ch = input[i..].chars().next().expect("valid utf-8");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_query_params(input: &str) -> String {
    const PARAMS: &[&str] = &[
        "key",
        "api_key",
        "api-key",
        "apikey",
        "access_token",
        "access-token",
        "token",
        "secret",
        "sig",
        "signature",
        "x-amz-signature",
        "x-amz-security-token",
        "x-amz-credential",
        "x-goog-signature",
        "x-goog-credential",
    ];
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < bytes.len() {
        if matches!(bytes[i], b'?' | b'&' | b';') {
            let mut matched_end = None;
            for &name in PARAMS {
                let start = i + 1;
                let end = start + name.len();
                if end < bytes.len()
                    && bytes[start..end].eq_ignore_ascii_case(name.as_bytes())
                    && bytes[end] == b'='
                {
                    matched_end = Some(end + 1);
                    break;
                }
            }
            if let Some(val_start) = matched_end {
                let val_end = take_until(input, val_start, |c| {
                    c.is_whitespace() || matches!(c, '&' | '"' | '\'' | '<' | '>')
                });
                if val_end > val_start {
                    out.push_str(&input[i..val_start]);
                    out.push_str("[redacted]");
                    i = val_end;
                    continue;
                }
            }
        }
        let ch = input[i..].chars().next().expect("valid utf-8");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_key_value_headers(input: &str) -> String {
    const KEYS: &[&str] = &[
        "x-goog-api-key",
        "x-api-key",
        "api_key",
        "api-key",
        "apikey",
        "access_token",
        "access-token",
        "accesstoken",
        "authorization",
    ];
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < bytes.len() {
        let mut matched_len = None;
        for &key in KEYS {
            if bytes.len() - i >= key.len()
                && bytes[i..i + key.len()].eq_ignore_ascii_case(key.as_bytes())
            {
                matched_len = Some(key.len());
                break;
            }
        }
        if let Some(key_len) = matched_len {
            let mut j = i + key_len;
            if bytes.get(j) == Some(&b'"') {
                j += 1;
            }
            j = skip_ascii_ws(input, j);
            if matches!(bytes.get(j), Some(b':' | b'=')) {
                j += 1;
                j = skip_ascii_ws(input, j);
                if bytes.get(j) == Some(&b'"') {
                    j += 1;
                }
                let val_start = j;
                if match_scheme_word_ci(&input[val_start..]).is_none() {
                    let val_end = take_until(input, val_start, is_auth_value_stop);
                    if val_end - val_start >= 6 {
                        out.push_str(&input[i..val_start]);
                        out.push_str("[redacted]");
                        i = val_end;
                        continue;
                    }
                }
            }
        }
        let ch = input[i..].chars().next().expect("valid utf-8");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_named_assignments(input: &str) -> String {
    const NAMES: &[&str] = &[
        "signature",
        "accountkey",
        "sharedaccesskey",
        "sharedaccesssignature",
    ];
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < bytes.len() {
        let at_boundary = i == 0 || !is_word_byte(bytes[i - 1]);
        if at_boundary {
            let mut matched_len = None;
            for &name in NAMES {
                if bytes.len() - i >= name.len()
                    && bytes[i..i + name.len()].eq_ignore_ascii_case(name.as_bytes())
                {
                    matched_len = Some(name.len());
                    break;
                }
            }
            if let Some(name_len) = matched_len {
                let mut j = i + name_len;
                if bytes.get(j) == Some(&b'"') {
                    j += 1;
                }
                j = skip_ascii_ws(input, j);
                if bytes.get(j) == Some(&b'=') {
                    j += 1;
                    j = skip_ascii_ws(input, j);
                    if bytes.get(j) == Some(&b'"') {
                        j += 1;
                    }
                    let val_start = j;
                    let val_end = take_until(input, val_start, is_auth_value_stop);
                    if val_end - val_start >= 6 {
                        out.push_str(&input[i..val_start]);
                        out.push_str("[redacted]");
                        i = val_end;
                        continue;
                    }
                }
            }
        }
        let ch = input[i..].chars().next().expect("valid utf-8");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_token_prefixes(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < bytes.len() {
        let at_boundary = i == 0 || !is_word_byte(bytes[i - 1]);
        if at_boundary && let Some(end) = match_token_prefix(&bytes[i..]) {
            out.push_str("[redacted]");
            i += end;
            continue;
        }
        let ch = input[i..].chars().next().expect("valid utf-8");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn count_while(bytes: &[u8], start: usize, pred: impl Fn(u8) -> bool) -> usize {
    let mut idx = start;
    while idx < bytes.len() && pred(bytes[idx]) {
        idx += 1;
    }
    idx
}

fn match_token_prefix(s: &[u8]) -> Option<usize> {
    if s.starts_with(b"sk-") {
        let end = count_while(s, 3, |b| {
            b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
        });
        if end - 3 >= 8 {
            return Some(end);
        }
    }
    if s.starts_with(b"gsk_") {
        let end = count_while(s, 4, |b| b.is_ascii_alphanumeric());
        if end - 4 >= 16 {
            return Some(end);
        }
    }
    if s.starts_with(b"xai-") {
        let end = count_while(s, 4, |b| b.is_ascii_alphanumeric());
        if end - 4 >= 16 {
            return Some(end);
        }
    }
    if s.starts_with(b"xox")
        && s.len() > 4
        && matches!(s[3], b'a' | b'b' | b'p' | b'o' | b's' | b'r')
        && s[4] == b'-'
    {
        let end = count_while(s, 5, |b| b.is_ascii_alphanumeric() || b == b'-');
        if end - 5 >= 8 {
            return Some(end);
        }
    }
    if s.starts_with(b"vck_") {
        let end = count_while(s, 4, |b| {
            b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
        });
        if end - 4 >= 16 {
            return Some(end);
        }
    }
    if s.starts_with(b"AIza") {
        let end = count_while(s, 4, |b| {
            b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
        });
        if end - 4 >= 30 {
            return Some(end);
        }
    }
    if s.starts_with(b"eyJ") {
        let is_b64 = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
        let p1 = count_while(s, 3, is_b64);
        if p1 - 3 >= 8 && s.get(p1) == Some(&b'.') {
            let p2 = count_while(s, p1 + 1, is_b64);
            if p2 - (p1 + 1) >= 4 && s.get(p2) == Some(&b'.') {
                let p3 = count_while(s, p2 + 1, is_b64);
                if p3 - (p2 + 1) >= 4 {
                    return Some(p3);
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// TCP listening check & RFC 6455 Freefall brain probe
// ---------------------------------------------------------------------------

fn resolve_socket_addr(host: &str, port: u16) -> Option<SocketAddr> {
    let ip = match host.trim_matches(['[', ']']) {
        "localhost" => IpAddr::V4(Ipv4Addr::LOCALHOST),
        "::1" => IpAddr::V6(Ipv6Addr::LOCALHOST),
        other => other.parse::<IpAddr>().ok()?,
    };
    Some(SocketAddr::new(ip, port))
}

/// Returns `true` when something accepts TCP connections on `host:port`.
pub fn is_listening(host: &str, port: u16) -> bool {
    is_listening_timeout(host, port, Duration::from_millis(500))
}

/// Returns `true` when something accepts TCP connections on `host:port` within `timeout`.
pub fn is_listening_timeout(host: &str, port: u16, timeout: Duration) -> bool {
    let Some(addr) = resolve_socket_addr(host, port) else {
        return false;
    };
    TcpStream::connect_timeout(&addr, timeout).is_ok()
}

/// Probes `host:port` by requesting a WebSocket upgrade on [`PROBE_PATH`] and checking for
/// close code `1008` with reason `"expected /v1/session"` (matching `BrainProcess.probe`).
///
/// Never uses a proxy and bounds the entire exchange by `timeout`.
pub fn probe_freefall_brain(host: &str, port: u16, timeout: Duration) -> bool {
    let Some(addr) = resolve_socket_addr(host, port) else {
        return false;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, timeout) else {
        return false;
    };
    let deadline = Instant::now().checked_add(timeout);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let ws_key = probe_ws_key();
    let expected_accept = ws_accept_key(&ws_key);
    let host_header = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    };
    let request = format!(
        "GET {PROBE_PATH} HTTP/1.1\r\n\
         Host: {host_header}\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: {ws_key}\r\n\
         Sec-WebSocket-Version: 13\r\n\
         \r\n"
    );
    if !write_all_deadline(&mut stream, request.as_bytes(), deadline) {
        return false;
    }

    let Some((header_bytes, leftover)) = read_http_headers(&mut stream, deadline) else {
        return false;
    };
    if !validate_upgrade_response(&header_bytes, &expected_accept) {
        return false;
    }

    let mut reader = DeadlineReader::new(stream, deadline, leftover);
    loop {
        let mut head = [0u8; 2];
        if !reader.read_exact(&mut head) {
            return false;
        }
        let fin = (head[0] & 0x80) != 0;
        let rsv = head[0] & 0x70;
        let opcode = head[0] & 0x0f;
        let masked = (head[1] & 0x80) != 0;
        let len7 = head[1] & 0x7f;
        if rsv != 0 || masked {
            return false;
        }
        let payload_len: u64 = match len7 {
            0..=125 => u64::from(len7),
            126 => {
                let mut ext = [0u8; 2];
                if !reader.read_exact(&mut ext) {
                    return false;
                }
                u64::from(u16::from_be_bytes(ext))
            }
            127 => {
                let mut ext = [0u8; 8];
                if !reader.read_exact(&mut ext) {
                    return false;
                }
                let n = u64::from_be_bytes(ext);
                if (n >> 63) != 0 {
                    return false;
                }
                n
            }
            _ => unreachable!(),
        };
        match opcode {
            0x08 => {
                if !fin || payload_len > 125 {
                    return false;
                }
                let len = payload_len as usize;
                let mut payload = [0u8; 125];
                if !reader.read_exact(&mut payload[..len]) {
                    return false;
                }
                if len < 2 {
                    return false;
                }
                let code = u16::from_be_bytes([payload[0], payload[1]]);
                let reason = String::from_utf8_lossy(&payload[2..len]);
                return code == PROBE_CLOSE_CODE && reason == PROBE_CLOSE_REASON;
            }
            0x09 | 0x0a => {
                if !fin || payload_len > 125 || !reader.discard_exact(payload_len) {
                    return false;
                }
            }
            0x00..=0x02 => {
                if !reader.discard_exact(payload_len) {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

fn probe_ws_key() -> String {
    let mut bytes = [0u8; 16];
    if let Ok(hex) = random_hex() {
        for (i, out) in bytes.iter_mut().enumerate() {
            if let Ok(b) = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16) {
                *out = b;
            }
        }
    } else {
        bytes = *b"freefallprobe01!";
    }
    base64_encode(&bytes)
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn remaining(deadline: Option<Instant>) -> Option<Duration> {
    match deadline {
        Some(d) => {
            let left = d.saturating_duration_since(Instant::now());
            (!left.is_zero()).then_some(left)
        }
        None => Some(Duration::from_secs(60)),
    }
}

fn write_all_deadline(stream: &mut TcpStream, mut data: &[u8], deadline: Option<Instant>) -> bool {
    while !data.is_empty() {
        let Some(left) = remaining(deadline) else {
            return false;
        };
        if stream.set_write_timeout(Some(left)).is_err() {
            return false;
        }
        match stream.write(data) {
            Ok(0) => return false,
            Ok(n) => data = &data[n..],
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return false,
        }
    }
    true
}

fn read_http_headers(
    stream: &mut TcpStream,
    deadline: Option<Instant>,
) -> Option<(Vec<u8>, Vec<u8>)> {
    let mut raw = Vec::with_capacity(512);
    let mut chunk = [0u8; 1024];
    let mut search_from = 0usize;
    loop {
        if let Some(rel) = raw[search_from..].windows(4).position(|w| w == b"\r\n\r\n") {
            let end = search_from + rel + 4;
            let leftover = raw.split_off(end);
            return Some((raw, leftover));
        }
        search_from = raw.len().saturating_sub(3);
        if raw.len() >= MAX_PROBE_HEADER_BYTES {
            return None;
        }
        let left = remaining(deadline)?;
        stream.set_read_timeout(Some(left)).ok()?;
        let max_read = (MAX_PROBE_HEADER_BYTES - raw.len()).min(chunk.len());
        match stream.read(&mut chunk[..max_read]) {
            Ok(0) => return None,
            Ok(n) => raw.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
}

fn validate_upgrade_response(header_bytes: &[u8], expected_accept: &str) -> bool {
    let Ok(text) = std::str::from_utf8(header_bytes) else {
        return false;
    };
    let mut lines = text.split("\r\n");
    let Some(status_line) = lines.next() else {
        return false;
    };
    let mut parts = status_line.split_ascii_whitespace();
    let Some(version) = parts.next() else {
        return false;
    };
    let Some(code) = parts.next() else {
        return false;
    };
    if !version.starts_with("HTTP/1.") || code != "101" {
        return false;
    }
    let mut has_upgrade = false;
    let mut has_connection = false;
    let mut has_accept = false;
    for line in lines {
        if line.is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let name = name.trim();
        let value = value.trim();
        if name.eq_ignore_ascii_case("upgrade") {
            has_upgrade |= value
                .split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case("websocket"));
        } else if name.eq_ignore_ascii_case("connection") {
            has_connection |= value
                .split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case("upgrade"));
        } else if name.eq_ignore_ascii_case("sec-websocket-accept") && value == expected_accept {
            has_accept = true;
        }
    }
    has_upgrade && has_connection && has_accept
}

struct DeadlineReader {
    stream: TcpStream,
    deadline: Option<Instant>,
    buf: Vec<u8>,
    pos: usize,
}

impl DeadlineReader {
    fn new(stream: TcpStream, deadline: Option<Instant>, leftover: Vec<u8>) -> Self {
        Self {
            stream,
            deadline,
            buf: leftover,
            pos: 0,
        }
    }

    fn read_exact(&mut self, mut dst: &mut [u8]) -> bool {
        if self.pos < self.buf.len() {
            let avail = &self.buf[self.pos..];
            let take = avail.len().min(dst.len());
            dst[..take].copy_from_slice(&avail[..take]);
            self.pos += take;
            dst = &mut dst[take..];
            if self.pos == self.buf.len() {
                self.buf.clear();
                self.pos = 0;
            }
        }
        while !dst.is_empty() {
            let Some(left) = remaining(self.deadline) else {
                return false;
            };
            if self.stream.set_read_timeout(Some(left)).is_err() {
                return false;
            }
            match self.stream.read(dst) {
                Ok(0) => return false,
                Ok(n) => dst = &mut dst[n..],
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => return false,
            }
        }
        true
    }

    fn discard_exact(&mut self, mut count: u64) -> bool {
        if self.pos < self.buf.len() {
            let avail = (self.buf.len() - self.pos) as u64;
            let take = avail.min(count) as usize;
            self.pos += take;
            count -= take as u64;
            if self.pos == self.buf.len() {
                self.buf.clear();
                self.pos = 0;
            }
        }
        let mut scratch = [0u8; 4096];
        while count > 0 {
            let chunk = count.min(scratch.len() as u64) as usize;
            if !self.read_exact(&mut scratch[..chunk]) {
                return false;
            }
            count -= chunk as u64;
        }
        true
    }
}

// ---------------------------------------------------------------------------
// BrainProcess (port of FreefallClient/BrainProcess.swift)
// ---------------------------------------------------------------------------

/// Injectable configuration and probes for [`BrainProcess`].
pub struct BrainProcessConfig {
    pub install: Option<BrainInstall>,
    pub bundle_path: String,
    pub log_path: PathBuf,
    pub base_environment: BTreeMap<String, String>,
    pub uv_candidates: Vec<String>,
    pub start_timeout: Duration,
    pub stop_timeout: Duration,
    pub poll_interval: Duration,
    pub stop_poll_interval: Duration,
    pub probe_timeout: Duration,
    pub is_freefall_brain: HostPortPredicate,
    pub is_listening: HostPortPredicate,
    pub file_exists: Arc<dyn Fn(&str) -> bool + Send + Sync>,
}

/// Predicate over `(host, port)` shared across brain process config hooks.
pub type HostPortPredicate = Arc<dyn Fn(&str, u16) -> bool + Send + Sync>;

impl Default for BrainProcessConfig {
    fn default() -> Self {
        let probe_timeout = DEFAULT_PROBE_TIMEOUT;
        Self {
            install: read_install(),
            bundle_path: std::env::current_exe()
                .ok()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default(),
            log_path: ensure_default_log_path(),
            base_environment: std::env::vars().collect(),
            uv_candidates: uv_candidates(),
            start_timeout: DEFAULT_START_TIMEOUT,
            stop_timeout: DEFAULT_STOP_TIMEOUT,
            poll_interval: DEFAULT_POLL_INTERVAL,
            stop_poll_interval: DEFAULT_STOP_POLL_INTERVAL,
            probe_timeout,
            is_freefall_brain: Arc::new(move |host, port| {
                probe_freefall_brain(host, port, probe_timeout)
            }),
            is_listening: Arc::new(is_listening),
            file_exists: Arc::new(|path| Path::new(path).exists()),
        }
    }
}

#[derive(Default)]
struct ProcessInner {
    child: Option<Child>,
    stdin_pipe: Option<ChildStdin>,
    spec: Option<String>,
    args: Vec<String>,
    last_command: Option<BrainCommand>,
    keys_fingerprint: Option<u64>,
}

/// Starts the local brain when nothing listens on the brain port, restarts it when
/// provider spec, flags, or keys change, and stops it when dropped or requested.
///
/// Keys are passed only in the child process environment (never in arguments, files,
/// logs, or WebSocket messages) and are read only for a brain this instance starts or owns.
pub struct BrainProcess {
    config: BrainProcessConfig,
    /// Serializes `ensure`, `start`, `stop`, and `simulate_app_exit` (analog of Swift `queue`).
    op_lock: Mutex<()>,
    /// Protects child handle and launch metadata without being held during readiness sleeps.
    inner: Mutex<ProcessInner>,
    /// Protects the active owner token and bound port for non-blocking reads (`tokenLock`).
    owner: Mutex<Option<OwnerInfo>>,
    running: AtomicBool,
}

impl Default for BrainProcess {
    fn default() -> Self {
        Self::new()
    }
}

impl BrainProcess {
    /// Creates a [`BrainProcess`] with default OS paths and real TCP/WebSocket probes.
    pub fn new() -> Self {
        Self::with_config(BrainProcessConfig::default())
    }

    /// Creates a [`BrainProcess`] with custom paths, timeouts, and test hooks.
    pub fn with_config(config: BrainProcessConfig) -> Self {
        Self {
            config,
            op_lock: Mutex::new(()),
            inner: Mutex::new(ProcessInner::default()),
            owner: Mutex::new(None),
            running: AtomicBool::new(false),
        }
    }

    /// Resolves a `freefall` CLI subcommand using the installed brain's Python.
    pub fn tool(arguments: &[String]) -> Result<BrainCommand, BrainProcessError> {
        let bundle = std::env::current_exe()
            .ok()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        tool_command(
            read_install().as_ref(),
            &bundle,
            &uv_candidates(),
            arguments,
            |path| Path::new(path).exists(),
        )
    }

    /// Returns `true` if the child started by this object is still running.
    pub fn is_running(&self) -> bool {
        if let Ok(mut inner) = self.inner.lock() {
            if let Some(child) = inner.child.as_mut() {
                match child.try_wait() {
                    Ok(None) => {
                        self.running.store(true, Ordering::Release);
                        return true;
                    }
                    Ok(Some(_)) | Err(_) => {
                        self.running.store(false, Ordering::Release);
                        return false;
                    }
                }
            }
            self.running.store(false, Ordering::Release);
            return false;
        }
        self.running.load(Ordering::Acquire)
    }

    /// Provider spec of the running child, if started by this instance.
    pub fn spec(&self) -> Option<String> {
        self.inner.lock().ok().and_then(|i| i.spec.clone())
    }

    /// Extra `serve` arguments passed to the running child.
    pub fn args(&self) -> Vec<String> {
        self.inner
            .lock()
            .ok()
            .map(|i| i.args.clone())
            .unwrap_or_default()
    }

    /// The command used for the last attempted start (`None` before the first start).
    pub fn last_command(&self) -> Option<BrainCommand> {
        self.inner.lock().ok().and_then(|i| i.last_command.clone())
    }

    /// In-memory fingerprint of the keys passed to the running child.
    pub fn keys_fingerprint(&self) -> Option<u64> {
        self.inner.lock().ok().and_then(|i| i.keys_fingerprint)
    }

    /// Returns the owner token for `brain_url` only when it targets the brain this object
    /// started and that brain is still running.
    pub fn owner_token(&self, brain_url: &str) -> Option<String> {
        if !self.is_running() {
            return None;
        }
        let ep = local_endpoint(brain_url)?;
        let guard = self.owner.lock().ok()?;
        let o = guard.as_ref()?;
        if o.host == ep.host && (o.port == ep.port || o.requested == ep.port) {
            Some(o.token.clone())
        } else {
            None
        }
    }

    /// Returns the rewritten literal-IP session URL and owner token for the brain this object
    /// started, or `None` for any other brain.
    pub fn owner_connection(&self, brain_url: &str) -> Option<OwnerConnection> {
        let token = self.owner_token(brain_url)?;
        let ep = local_endpoint(brain_url)?;
        let port = self.listening_port().unwrap_or(ep.port);
        let url = rewrite_url_host_port(brain_url, &ep.host, port)?;
        Some(OwnerConnection { url, token })
    }

    /// Port where the brain this object started is listening, while it runs.
    pub fn listening_port(&self) -> Option<u16> {
        if !self.is_running() {
            return None;
        }
        self.owner.lock().ok()?.as_ref().map(|o| o.port)
    }

    /// Plain-language note when another program held the requested port and our brain moved.
    pub fn moved_note(&self) -> Option<String> {
        if !self.is_running() {
            return None;
        }
        let guard = self.owner.lock().ok()?;
        let o = guard.as_ref()?;
        if o.port != o.requested {
            Some(moved_port_note(o.requested, o.port))
        } else {
            None
        }
    }

    fn set_owner(&self, value: Option<OwnerInfo>) {
        if let Ok(mut guard) = self.owner.lock() {
            *guard = value;
        }
    }

    /// Ensures a brain answers at `brain_url`.
    ///
    /// - Remote URLs return [`Outcome::AlreadyRunning`] without invoking `keys`.
    /// - A Freefall brain started by someone else returns [`Outcome::AlreadyRunning`] without
    ///   invoking `keys`.
    /// - Our own brain is restarted if `provider_spec`, `arguments`, keys, or URL changed.
    /// - When another non-Freefall program holds the requested port, tries up to
    ///   [`FALLBACK_PORTS`] consecutive ports.
    pub fn ensure<F>(
        &self,
        brain_url: &str,
        provider_spec: &str,
        arguments: &[String],
        keys: F,
    ) -> Outcome
    where
        F: FnOnce() -> BTreeMap<String, String>,
    {
        let Some(ep) = local_endpoint(brain_url) else {
            return Outcome::AlreadyRunning;
        };
        let _op = self.op_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut keys_fn = Some(keys);
        let mut current_keys: Option<BTreeMap<String, String>> = None;

        if self.is_running() {
            let k = keys_fn.take().map(|f| f()).unwrap_or_default();
            let spec_changed = self.spec().as_deref() != Some(provider_spec);
            let args_changed = self.args() != arguments;
            let keys_changed = self.keys_fingerprint() != Some(keys_fingerprint(&k));
            current_keys = Some(k);
            if spec_changed || args_changed || keys_changed {
                self.stop_now();
            }
        }

        // URL changed to another port while our brain runs: stop ours so a fresh one binds cleanly.
        if self.is_running() && self.owner_token(brain_url).is_none() {
            self.stop_now();
        }

        // Our brain for this URL is alive on its port (or fallback port).
        if self.is_running()
            && let Some(port) = self.listening_port()
            && (self.config.is_listening)(&ep.host, port)
        {
            return Outcome::Started;
        }

        let mut port = ep.port;
        if (self.config.is_listening)(&ep.host, ep.port) {
            if (self.config.is_freefall_brain)(&ep.host, ep.port) {
                return Outcome::AlreadyRunning;
            }
            let next = next_free_port(ep.port, FALLBACK_PORTS, |candidate| {
                !(self.config.is_listening)(&ep.host, candidate)
            });
            let Some(free_port) = next else {
                return Outcome::Failed(ports_taken_message(ep.port, FALLBACK_PORTS));
            };
            port = free_port;
        }

        let resolved_keys =
            current_keys.unwrap_or_else(|| keys_fn.take().map(|f| f()).unwrap_or_default());
        self.start_locked(
            &ep.host,
            port,
            Some(ep.port),
            provider_spec,
            arguments,
            &resolved_keys,
        )
    }

    /// Runs [`Self::ensure`] on a background thread and invokes `done` with the [`Outcome`].
    pub fn ensure_async<K, D>(
        self: &Arc<Self>,
        brain_url: String,
        provider_spec: String,
        arguments: Vec<String>,
        keys: K,
        done: D,
    ) -> JoinHandle<()>
    where
        K: FnOnce() -> BTreeMap<String, String> + Send + 'static,
        D: FnOnce(Outcome) + Send + 'static,
    {
        let this = Arc::clone(self);
        thread::spawn(move || {
            let outcome = this.ensure(&brain_url, &provider_spec, &arguments, keys);
            done(outcome);
        })
    }

    /// Starts the child brain process on `host:port` and waits until it accepts TCP connections
    /// or exits / times out.
    pub fn start(
        &self,
        host: &str,
        port: u16,
        requested: Option<u16>,
        provider_spec: &str,
        arguments: &[String],
        keys: &BTreeMap<String, String>,
    ) -> Outcome {
        let _op = self.op_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.start_locked(host, port, requested, provider_spec, arguments, keys)
    }

    fn start_locked(
        &self,
        host: &str,
        port: u16,
        requested: Option<u16>,
        provider_spec: &str,
        arguments: &[String],
        keys: &BTreeMap<String, String>,
    ) -> Outcome {
        let fallback_install;
        let install = match self.config.install.as_ref() {
            Some(inst) => Some(inst),
            None => {
                fallback_install = read_install();
                fallback_install.as_ref()
            }
        };
        let cmd = match launch_command(
            install,
            &self.config.bundle_path,
            &self.config.uv_candidates,
            host,
            port,
            provider_spec,
            arguments,
            |path| (self.config.file_exists)(path),
        ) {
            Ok(c) => c,
            Err(_) => return Outcome::Failed(NOT_INSTALLED_MESSAGE.to_owned()),
        };

        if let Ok(mut inner) = self.inner.lock() {
            inner.last_command = Some(cmd.clone());
        }

        let token = match new_owner_token() {
            Ok(t) => t,
            Err(err) => {
                return Outcome::Failed(format!("Could not create owner token: {err}"));
            }
        };
        let env = child_environment(&self.config.base_environment, keys, Some(&token));

        rotate_logs(&self.config.log_path, LOGS_KEPT);
        let mut command = Command::new(&cmd.executable);
        command
            .args(&cmd.arguments)
            .env_clear()
            .envs(&env)
            .stdin(Stdio::piped());

        if let Ok(log_file) = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&self.config.log_path)
            && let Ok(err_file) = log_file.try_clone()
        {
            command.stdout(Stdio::from(log_file));
            command.stderr(Stdio::from(err_file));
        }

        let mut child = match command.spawn() {
            Ok(c) => c,
            Err(err) => {
                return Outcome::Failed(format!(
                    "Could not start the brain ({}): {err}",
                    cmd.executable
                ));
            }
        };
        let stdin_pipe = child.stdin.take();

        if let Ok(mut inner) = self.inner.lock() {
            inner.child = Some(child);
            inner.stdin_pipe = stdin_pipe;
            inner.spec = Some(provider_spec.to_owned());
            inner.args = arguments.to_vec();
            inner.keys_fingerprint = Some(keys_fingerprint(keys));
        }
        self.set_owner(Some(OwnerInfo {
            token,
            host: host.to_owned(),
            port,
            requested: requested.unwrap_or(port),
        }));
        self.running.store(true, Ordering::Release);

        let deadline = Instant::now() + self.config.start_timeout;
        while Instant::now() < deadline {
            if (self.config.is_listening)(host, port) {
                return Outcome::Started;
            }
            if !self.is_running() {
                break;
            }
            thread::sleep(self.config.poll_interval);
        }

        let secrets: Vec<String> = keys.values().cloned().collect();
        let tail = redact(&self.log_tail(DEFAULT_LOG_TAIL_BYTES), &secrets);
        self.stop_now();
        Outcome::Failed(explain_failure(&tail, port, cmd.bundled))
    }

    /// Closes the child's stdin pipe as an app crash would, without killing the child.
    pub fn simulate_app_exit(&self) {
        let _op = self.op_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(mut inner) = self.inner.lock() {
            inner.stdin_pipe.take();
        }
    }

    /// Reads up to the last `max_bytes` bytes of the configured brain log file as lossy UTF-8.
    pub fn log_tail(&self, max_bytes: usize) -> String {
        let Ok(bytes) = fs::read(&self.config.log_path) else {
            return String::new();
        };
        let start = bytes.len().saturating_sub(max_bytes);
        String::from_utf8_lossy(&bytes[start..]).into_owned()
    }

    /// Stops the brain started by this object (no-op for a brain someone else runs).
    pub fn stop(&self) {
        let _op = self.op_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.stop_now();
    }

    fn stop_now(&self) {
        let (child_opt, stdin_opt) = match self.inner.lock() {
            Ok(mut inner) => (inner.child.take(), inner.stdin_pipe.take()),
            Err(_) => (None, None),
        };
        if let Some(mut child) = child_opt {
            if matches!(child.try_wait(), Ok(None)) {
                send_sigterm_if_unix(&child);
                drop(stdin_opt);
                let deadline = Instant::now() + self.config.stop_timeout;
                while Instant::now() < deadline {
                    if !matches!(child.try_wait(), Ok(None)) {
                        break;
                    }
                    thread::sleep(self.config.stop_poll_interval);
                }
                if matches!(child.try_wait(), Ok(None)) {
                    let _ = child.kill();
                }
            }
            let _ = child.wait();
        } else {
            drop(stdin_opt);
        }
        if let Ok(mut inner) = self.inner.lock() {
            inner.spec = None;
            inner.args.clear();
            inner.keys_fingerprint = None;
        }
        self.set_owner(None);
        self.running.store(false, Ordering::Release);
    }
}

impl Drop for BrainProcess {
    fn drop(&mut self) {
        self.stop_now();
    }
}

#[cfg(unix)]
fn send_sigterm_if_unix(child: &Child) {
    let _ = Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

#[cfg(not(unix))]
fn send_sigterm_if_unix(_child: &Child) {}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ff_c_transport::mem_pair;
    use std::net::TcpListener;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "skystrike_ff_brain_conn_{name}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn envelope_round_trip_sorted_keys_unescaped_slashes() {
        let mut data = BTreeMap::new();
        data.insert("z".to_owned(), JsonValue::Bool(true));
        data.insert(
            "url".to_owned(),
            JsonValue::String("ws://127.0.0.1:8765/v1/session".to_owned()),
        );
        data.insert("a".to_owned(), JsonValue::Number(42.0));
        let env = Envelope {
            event_type: "session.create".to_owned(),
            id: "evt_0123456789abcdef0123".to_owned(),
            session: Some("sess_1".to_owned()),
            ts: 1.5,
            data: JsonValue::Object(data),
        };
        let wire = env.encode().unwrap();
        assert_eq!(
            wire,
            r#"{"data":{"a":42,"url":"ws://127.0.0.1:8765/v1/session","z":true},"id":"evt_0123456789abcdef0123","session":"sess_1","ts":1.5,"type":"session.create"}"#
        );
        let decoded = Envelope::decode(&wire).unwrap();
        assert_eq!(decoded, env);
    }

    #[test]
    fn owned_media_frame_round_trip_and_errors() {
        let frame = OwnedMediaFrame::new(MediaKind::ScreenFrame, 0.5, 17, b"jpeg".to_vec());
        let wire = frame.encode();
        assert_eq!(wire.len(), HEADER_BYTES + 4);
        assert_eq!(&wire[..13], &[1, 0x3f, 0xe0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 17]);
        let decoded = OwnedMediaFrame::decode(&wire).unwrap();
        assert_eq!(decoded, frame);
        assert!(OwnedMediaFrame::decode(&wire[..5]).is_err());
    }

    #[test]
    fn brain_connection_mem_pair_events_media_and_close() {
        let (client_tr, mut server_tr) = mem_pair();
        let mut conn = BrainConnection::new("ws://127.0.0.1:8765/v1/session");
        let opened = Arc::new(AtomicBool::new(false));
        let events = Arc::new(Mutex::new(Vec::new()));
        let media = Arc::new(Mutex::new(Vec::new()));
        let tapped = Arc::new(Mutex::new(Vec::new()));
        let closed = Arc::new(Mutex::new(None::<String>));

        let opened_c = Arc::clone(&opened);
        conn.set_on_open(move || opened_c.store(true, Ordering::SeqCst));
        let events_c = Arc::clone(&events);
        conn.set_on_event(move |e| events_c.lock().unwrap().push(e));
        let media_c = Arc::clone(&media);
        conn.set_on_media(move |m| media_c.lock().unwrap().push(m));
        let tapped_c = Arc::clone(&tapped);
        conn.set_sent_tap(move |e| tapped_c.lock().unwrap().push(e));
        let closed_c = Arc::clone(&closed);
        conn.set_on_close(move |why| *closed_c.lock().unwrap() = Some(why));

        conn.attach_transport(client_tr);
        assert!(opened.load(Ordering::SeqCst));
        assert!(conn.is_open());

        let outgoing = Envelope::new("input.text.append", 2.0, JsonValue::empty_object());
        conn.send_event(&outgoing).unwrap();
        let out_media = OwnedMediaFrame::new(MediaKind::AudioIn, 3.0, 7, vec![1, 2, 3, 4]);
        conn.send_media(&out_media).unwrap();
        assert_eq!(conn.sent_events(), 1);
        assert_eq!(conn.sent_frames(), 1);
        assert_eq!(tapped.lock().unwrap().len(), 1);

        match server_tr.recv(Duration::from_secs(1)).unwrap() {
            Some(Incoming::Text(t)) => assert_eq!(Envelope::decode(&t).unwrap(), outgoing),
            other => panic!("expected text envelope, got {other:?}"),
        }
        match server_tr.recv(Duration::from_secs(1)).unwrap() {
            Some(Incoming::Binary(b)) => {
                assert_eq!(OwnedMediaFrame::decode(&b).unwrap(), out_media);
            }
            other => panic!("expected binary frame, got {other:?}"),
        }

        let incoming = Envelope::new("say", 4.0, JsonValue::String("hi".to_owned()));
        server_tr.send_text("not json".to_owned()).unwrap();
        server_tr.send_text(incoming.encode().unwrap()).unwrap();
        let in_media = OwnedMediaFrame::new(MediaKind::VoiceOut, 5.0, 9, vec![9, 8]);
        server_tr.send_binary(in_media.encode()).unwrap();

        let wait_deadline = Instant::now() + Duration::from_secs(1);
        while Instant::now() < wait_deadline {
            if events.lock().unwrap().len() == 1 && media.lock().unwrap().len() == 1 {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(events.lock().unwrap().as_slice(), &[incoming]);
        assert_eq!(media.lock().unwrap().as_slice(), &[in_media]);

        drop(server_tr);
        conn.join_reader();
        assert!(!conn.is_open());
        assert!(closed.lock().unwrap().is_some());
    }

    #[test]
    fn format_close_message_matches_swift() {
        assert_eq!(format_close_message(1000, None), "closed (1000)");
        assert_eq!(format_close_message(1000, Some(b"")), "closed (1000)");
        assert_eq!(
            format_close_message(1008, Some(b"expected /v1/session")),
            "closed (1008): expected /v1/session"
        );
    }

    #[test]
    fn local_endpoint_and_rewrite_url() {
        assert_eq!(
            local_endpoint("ws://localhost:8765/v1/session"),
            Some(LocalEndpoint {
                host: "127.0.0.1".to_owned(),
                port: 8765
            })
        );
        assert_eq!(
            local_endpoint("ws://127.0.0.1/v1/session"),
            Some(LocalEndpoint {
                host: "127.0.0.1".to_owned(),
                port: 8765
            })
        );
        assert_eq!(
            local_endpoint("ws://[::1]:9001/v1/session"),
            Some(LocalEndpoint {
                host: "::1".to_owned(),
                port: 9001
            })
        );
        assert_eq!(local_endpoint("ws://example.com:8765/v1/session"), None);
        assert_eq!(local_endpoint("ws://127.0.0.1:0/v1/session"), None);
        assert_eq!(
            rewrite_url_host_port("ws://localhost:8765/v1/session?k=1", "127.0.0.1", 8766),
            Some("ws://127.0.0.1:8766/v1/session?k=1".to_owned())
        );
        assert_eq!(
            rewrite_url_host_port("ws://[::1]:8765/v1/session", "::1", 8768),
            Some("ws://[::1]:8768/v1/session".to_owned())
        );
    }

    #[test]
    fn next_free_port_and_messages() {
        assert_eq!(next_free_port(8765, 10, |p| p == 8768), Some(8768));
        assert_eq!(next_free_port(8765, 2, |p| p == 8768), None);
        assert_eq!(next_free_port(65535, 10, |_| true), None);
        assert_eq!(next_free_port(65530, 10, |p| p == 65535), Some(65535));
        assert!(ports_taken_message(8765, 10).contains("Port 8765 and the next 10"));
        assert!(moved_port_note(8765, 8766).contains("listens on 8766"));
    }

    #[test]
    fn child_environment_strips_inherited_keys_and_sets_flags() {
        let mut base = BTreeMap::new();
        base.insert("PATH".to_owned(), "/usr/bin".to_owned());
        base.insert("OPENAI_API_KEY".to_owned(), "inherited-openai".to_owned());
        base.insert("custom_api_key".to_owned(), "inherited-custom".to_owned());
        base.insert(OWNER_TOKEN_ENV.to_owned(), "stale-token".to_owned());

        let mut keys = BTreeMap::new();
        keys.insert("ANTHROPIC_API_KEY".to_owned(), "sk-ant-secret".to_owned());
        keys.insert("EMPTY_KEY".to_owned(), String::new());
        keys.insert("GEMINI_API_KEY".to_owned(), "gem-secret".to_owned());

        let env = child_environment(&base, &keys, Some("fresh-token"));
        assert_eq!(env.get("PATH").map(String::as_str), Some("/usr/bin"));
        assert!(!env.contains_key("OPENAI_API_KEY"));
        assert!(!env.contains_key("custom_api_key"));
        assert!(!env.contains_key("EMPTY_KEY"));
        assert_eq!(
            env.get("ANTHROPIC_API_KEY").map(String::as_str),
            Some("sk-ant-secret")
        );
        assert_eq!(
            env.get(OWNER_TOKEN_ENV).map(String::as_str),
            Some("fresh-token")
        );
        assert_eq!(
            env.get(APP_KEYS_ENV).map(String::as_str),
            Some("ANTHROPIC_API_KEY,GEMINI_API_KEY")
        );
        assert_eq!(env.get(EXIT_WITH_APP_ENV).map(String::as_str), Some("1"));
        assert_eq!(env.get(PYTHONUNBUFFERED_ENV).map(String::as_str), Some("1"));
    }

    #[test]
    fn launch_command_priority_order() {
        let args = vec!["--stt".to_owned(), "whisper-local".to_owned()];
        let bundled = "/app/Freefall.app/Contents/Resources/brain/python/bin/python3";
        let cmd = launch_command(
            None,
            "/app/Freefall.app",
            &[],
            "127.0.0.1",
            8765,
            "openai:gpt-6-luna",
            &args,
            |p| p == bundled,
        )
        .unwrap();
        assert!(cmd.bundled);
        assert_eq!(cmd.executable, bundled);
        assert_eq!(&cmd.arguments[..3], &["-I", "-B", "-u"]);

        let install = BrainInstall {
            python: Some("/venv/bin/python".to_owned()),
            root: Some("/repo".to_owned()),
        };
        let cmd2 = launch_command(
            Some(&install),
            "/app/Freefall.app",
            &["/usr/local/bin/uv".to_owned()],
            "127.0.0.1",
            8765,
            "ollama:qwen3-vl:4b-instruct",
            &[],
            |p| p == "/repo/pyproject.toml" || p == "/venv/bin/python",
        )
        .unwrap();
        assert!(!cmd2.bundled);
        assert_eq!(cmd2.executable, "/venv/bin/python");

        let cmd3 = launch_command(
            Some(&BrainInstall {
                python: None,
                root: Some("/repo".to_owned()),
            }),
            "/app/Freefall.app",
            &["/usr/local/bin/uv".to_owned()],
            "127.0.0.1",
            8765,
            "fake:demo",
            &[],
            |p| p == "/repo/pyproject.toml" || p == "/usr/local/bin/uv",
        )
        .unwrap();
        assert_eq!(cmd3.executable, "/usr/local/bin/uv");
        assert_eq!(
            &cmd3.arguments[..5],
            &["run", "--quiet", "--project", "/repo", "python"]
        );

        let err = launch_command(
            None,
            "/app/Freefall.app",
            &[],
            "127.0.0.1",
            8765,
            "fake:demo",
            &[],
            |_| false,
        );
        assert_eq!(err, Err(BrainProcessError::NotInstalled));
    }

    #[test]
    fn rotate_logs_shifts_up_to_kept() {
        let dir = temp_dir("rotate_logs");
        let log = dir.join("brain.log");
        fs::write(&log, "run1").unwrap();
        rotate_logs(&log, 3);
        assert_eq!(fs::read_to_string(&log).unwrap(), "");
        assert_eq!(fs::read_to_string(dir.join("brain.1.log")).unwrap(), "run1");

        fs::write(&log, "run2").unwrap();
        rotate_logs(&log, 3);
        assert_eq!(fs::read_to_string(dir.join("brain.1.log")).unwrap(), "run2");
        assert_eq!(fs::read_to_string(dir.join("brain.2.log")).unwrap(), "run1");

        fs::write(&log, "run3").unwrap();
        rotate_logs(&log, 3);
        fs::write(&log, "run4").unwrap();
        rotate_logs(&log, 3);
        assert_eq!(fs::read_to_string(dir.join("brain.1.log")).unwrap(), "run4");
        assert_eq!(fs::read_to_string(dir.join("brain.2.log")).unwrap(), "run3");
        assert_eq!(fs::read_to_string(dir.join("brain.3.log")).unwrap(), "run2");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn redact_and_explain_cover_common_shapes() {
        let raw = "err http://alice:s3cr3t@proxy:8080 Authorization: Bearer abcdef123456 sk-1234567890abcdef ?api_key=topsecret";
        let scrubbed = redact(raw, &["my-long-secret-value".to_owned()]);
        assert!(!scrubbed.contains("s3cr3t"));
        assert!(!scrubbed.contains("abcdef123456"));
        assert!(!scrubbed.contains("sk-1234567890abcdef"));
        assert!(!scrubbed.contains("topsecret"));
        assert!(scrubbed.contains("http://[redacted]@proxy:8080"));
        assert!(scrubbed.contains("Bearer [redacted]"));

        assert!(explain_failure("ModuleNotFoundError: foo", 8765, true).contains("built-in brain"));
        assert!(explain_failure("ModuleNotFoundError: foo", 8765, false).contains("make app"));
        assert!(explain_failure("Address already in use", 8765, false).contains("Port 8765"));
        assert!(explain_failure("must be private", 8765, false).contains("chmod 700"));
        assert!(explain_failure("SyntaxError: bad", 8765, false).contains("Python 3.11"));
        assert_eq!(
            explain_failure("\n  boom happened \n", 8765, false),
            "The brain stopped: boom happened"
        );
        assert!(explain_failure("", 8765, false).contains("brain.log"));
    }

    #[test]
    fn ensure_skips_keys_for_remote_and_foreign_brain() {
        let dir = temp_dir("ensure_remote");
        let key_calls = Arc::new(AtomicUsize::new(0));
        let proc_remote = BrainProcess::with_config(BrainProcessConfig {
            install: None,
            bundle_path: String::new(),
            log_path: dir.join("brain.log"),
            base_environment: BTreeMap::new(),
            uv_candidates: Vec::new(),
            start_timeout: Duration::from_millis(200),
            stop_timeout: Duration::from_millis(200),
            poll_interval: Duration::from_millis(10),
            stop_poll_interval: Duration::from_millis(10),
            probe_timeout: Duration::from_millis(200),
            is_freefall_brain: Arc::new(|_, _| true),
            is_listening: Arc::new(|_, _| true),
            file_exists: Arc::new(|_| false),
        });
        let kc = Arc::clone(&key_calls);
        let outcome =
            proc_remote.ensure("wss://remote.example/v1/session", "openai:x", &[], || {
                kc.fetch_add(1, Ordering::SeqCst);
                BTreeMap::new()
            });
        assert_eq!(outcome, Outcome::AlreadyRunning);
        assert_eq!(key_calls.load(Ordering::SeqCst), 0);

        let kc2 = Arc::clone(&key_calls);
        let outcome2 =
            proc_remote.ensure("ws://127.0.0.1:8765/v1/session", "openai:x", &[], || {
                kc2.fetch_add(1, Ordering::SeqCst);
                BTreeMap::new()
            });
        assert_eq!(outcome2, Outcome::AlreadyRunning);
        assert_eq!(key_calls.load(Ordering::SeqCst), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn probe_freefall_brain_distinguishes_brain_from_other_listener() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let n = stream.read(&mut buf).unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            let key = req
                .lines()
                .find_map(|l| {
                    l.split_once(':')
                        .filter(|(k, _)| k.eq_ignore_ascii_case("sec-websocket-key"))
                        .map(|(_, v)| v.trim().to_owned())
                })
                .unwrap();
            let accept = ws_accept_key(&key);
            let resp = format!(
                "HTTP/1.1 101 Switching Protocols\r\n\
                 Upgrade: websocket\r\n\
                 Connection: Upgrade\r\n\
                 Sec-WebSocket-Accept: {accept}\r\n\
                 \r\n"
            );
            stream.write_all(resp.as_bytes()).unwrap();
            let reason = b"expected /v1/session";
            let mut close = vec![0x88, (2 + reason.len()) as u8];
            close.extend_from_slice(&1008u16.to_be_bytes());
            close.extend_from_slice(reason);
            stream.write_all(&close).unwrap();
        });
        assert!(probe_freefall_brain(
            "127.0.0.1",
            addr.port(),
            Duration::from_secs(2)
        ));
        server.join().unwrap();

        let other = TcpListener::bind("127.0.0.1:0").unwrap();
        let other_addr = other.local_addr().unwrap();
        let other_server = thread::spawn(move || {
            let (mut stream, _) = other.accept().unwrap();
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
        });
        assert!(!probe_freefall_brain(
            "127.0.0.1",
            other_addr.port(),
            Duration::from_secs(2)
        ));
        other_server.join().unwrap();
    }
}
