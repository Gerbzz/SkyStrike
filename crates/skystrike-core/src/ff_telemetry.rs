//! Local-only, zero-cloud JSONL latency telemetry recorder, strict/streaming
//! run-log reader, typed-text & credential privacy backstop, and local app
//! readiness status reporter.
//!
//! Pure-Rust clean-room rewrite of Freefall's `telemetry.py` and `app_status.py`
//! (plus the latency clock primitives from `clock.py` and the `readiness.json`
//! schema from `InputReadiness.swift`).
//!
//! Privacy invariants:
//! - Strictly local filesystem only: nothing ever leaves the machine.
//! - Frames are never stored — only timestamps, sizes, and metadata.
//! - Typed text is never written to disk: every string is scrubbed to its
//!   character length and kind (`[typed 12 chars: password]`).
//! - Configured secret values, URL credentials, auth headers, query secrets,
//!   and common API token shapes are replaced with `[redacted]` before writing.
//! - Newly created run directories and logs are owner-only (`0o700` / `0o600`
//!   on Unix).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

// =============================================================================
// Constants
// =============================================================================

/// Placeholder emitted in place of redacted credentials and token shapes.
pub const REDACT_MARK: &str = "[redacted]";

/// Maximum prefix length (in bytes) scanned for token shapes by [`redact_str`].
pub const MAX_REDACT_SCAN: usize = 64 * 1024;

/// Maximum number of remembered typed values kept in memory by [`TypedTextScrubber`].
pub const MAX_REMEMBERED_VALUES: usize = 512;

/// Minimum character length for a remembered typed value to be scrubbed outside
/// explicit `type`/`write` command lines.
pub const MIN_VALUE_CHARS: usize = 3;

/// Remembered typed values shorter than this (in chars) are scrubbed only on
/// word boundaries so a typed `"done"` never corrupts `"undone"`.
pub const WORD_ONLY_BELOW: usize = 6;

/// Canonical names of the six per-action latency clocks (in milliseconds).
pub const LATENCY_CLOCKS: [&str; 6] = [
    "observation",
    "transport",
    "inference",
    "dispatch",
    "app_response",
    "feedback",
];

/// Relative path under the user's home directory for `readiness.json`.
pub const STATUS_FILE_REL: &str = "Library/Application Support/Freefall/readiness.json";

/// macOS System Settings privacy path referenced in readiness fixes.
pub const SETTINGS_PATH: &str = "System Settings > Privacy & Security";

/// macOS 27.0–27.2 settings page hosting Accessibility switches.
pub const DEVICE_CONTROL_PAGE: &str = "Device Control and Data Access";

/// Current schema version of `readiness.json`.
pub const READINESS_SCHEMA_VERSION: i64 = 1;

const UTF8_BOM: &[u8] = b"\xEF\xBB\xBF";
const MAX_JSON_DEPTH: usize = 64;
const MIN_SECRET_LEN: usize = 8;
const CUT_SECRET_LEN: usize = 12;
const COMMAND_COLUMN_WIDTH: usize = 34;

const DEFAULT_SECRET_ENVS: &[&str] = &[
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "DEEPSEEK_API_KEY",
    "GROQ_API_KEY",
    "MISTRAL_API_KEY",
    "XAI_API_KEY",
];

const SECRET_ENV_SUFFIXES: &[&str] = &["_API_KEY", "_KEY", "_TOKEN", "_SECRET"];

const AUTH_SCHEMES: &[&str] = &[
    "Token",
    "ApiKey",
    "API-Key",
    "OAuth",
    "Digest",
    "Negotiate",
    "Hawk",
    "Mutual",
    "HOBA",
    "MAC",
    "HMAC",
    "AWS4-HMAC-SHA256",
];

const QUERY_SECRET_KEYS: &[&str] = &[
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

const HEADER_SECRET_KEYS: &[&str] = &[
    "x-goog-api-key",
    "x-api-key",
    "api_key",
    "api-key",
    "apikey",
    "access_token",
    "access-token",
    "authorization",
];

const ASSIGN_SECRET_KEYS: &[&str] = &[
    "signature",
    "accountkey",
    "sharedaccesskey",
    "sharedaccesssignature",
];

static SESSION_SEQ: AtomicU64 = AtomicU64::new(1);

// =============================================================================
// Error Types
// =============================================================================

/// Error returned when writing local telemetry or readiness files.
#[derive(Debug, Error)]
pub enum TelemetryError {
    /// Local filesystem I/O failure (directory creation, open, write, flush, or rename).
    #[error("telemetry I/O error: {0}")]
    Io(#[from] io::Error),
}

/// A malformed, truncated, or non-regular-file record encountered while reading
/// a JSONL run log.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("line {line}: {message}")]
pub struct RunRecordError {
    /// 1-indexed line number in the run log (`0` for path-level errors such as
    /// non-regular files).
    pub line: usize,
    /// Human-readable description of why the record could not be read.
    pub message: String,
    /// `true` when the failure occurred on a line without a trailing `\n` that
    /// looks like an interrupted final write (truncated JSON or incomplete
    /// trailing UTF-8 sequence).
    pub unterminated: bool,
}

impl RunRecordError {
    /// Creates a new [`RunRecordError`].
    pub fn new(line: usize, message: impl Into<String>, unterminated: bool) -> Self {
        Self {
            line,
            message: message.into(),
            unterminated,
        }
    }
}

/// Error returned by [`iter_run`], [`read_run`], and [`read_run_lossy`].
#[derive(Debug, Error)]
pub enum RunError {
    /// Underlying filesystem error (for example, file not found or permission denied).
    #[error(transparent)]
    Io(#[from] io::Error),
    /// Invalid or non-regular run record.
    #[error(transparent)]
    Record(#[from] RunRecordError),
}

/// Error returned by [`TelemetryValue::parse_json`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("invalid JSON at byte {offset}: {message}")]
pub struct JsonParseError {
    /// Byte offset in the input string where parsing failed.
    pub offset: usize,
    /// Concise failure description.
    pub message: &'static str,
}

// =============================================================================
// Monotonic Session Clock & Per-Action Latency Timings
// =============================================================================

/// Monotonic session clock recording seconds elapsed since session start,
/// paired with the wall-clock Unix epoch timestamp of `t = 0`.
#[derive(Debug, Clone, Copy)]
pub struct SessionClock {
    t0_mono: Instant,
    t0_wall: f64,
}

impl Default for SessionClock {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionClock {
    /// Starts a new session clock anchored at the current monotonic and wall time.
    pub fn new() -> Self {
        Self {
            t0_mono: Instant::now(),
            t0_wall: current_unix_secs(),
        }
    }

    /// Creates a session clock from explicit monotonic and wall-clock origins.
    pub fn from_parts(t0_mono: Instant, t0_wall: f64) -> Self {
        Self { t0_mono, t0_wall }
    }

    /// Seconds elapsed since session start on the monotonic clock.
    pub fn now(&self) -> f64 {
        self.t0_mono.elapsed().as_secs_f64()
    }

    /// Converts an arbitrary monotonic [`Instant`] into signed session seconds.
    pub fn from_mono(&self, instant: Instant) -> f64 {
        if let Some(d) = instant.checked_duration_since(self.t0_mono) {
            d.as_secs_f64()
        } else if let Some(d) = self.t0_mono.checked_duration_since(instant) {
            -d.as_secs_f64()
        } else {
            0.0
        }
    }

    /// Converts session seconds `t` to a wall-clock Unix timestamp (seconds).
    pub fn wall(&self, t: f64) -> f64 {
        self.t0_wall + t
    }

    /// Returns the wall-clock Unix timestamp (seconds) at session start.
    pub fn t0_wall(&self) -> f64 {
        self.t0_wall
    }
}

/// Computes `(b - a)` in milliseconds rounded to 0.1 ms, or `None` if either
/// endpoint is missing.
pub fn ms_between(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    let (a, b) = (a?, b?);
    let raw = (b - a) * 1000.0;
    if !raw.is_finite() {
        return None;
    }
    Some((raw * 10.0).round() / 10.0)
}

/// The six derived per-action latency clocks plus `line` and `total` (all ms).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ActionClocks {
    /// Frame captured -> request sent (age of newest frame, including encode).
    pub observation: Option<f64>,
    /// Request sent -> response headers received.
    pub transport: Option<f64>,
    /// Response headers (or request sent) -> first token of this command's line.
    pub inference: Option<f64>,
    /// Line complete -> OS event posted (includes safety gate / risk decision).
    pub dispatch: Option<f64>,
    /// Event posted -> first changed frame after it.
    pub app_response: Option<f64>,
    /// Changed frame -> next planner request including it.
    pub feedback: Option<f64>,
    /// First token of line -> newline.
    pub line: Option<f64>,
    /// Frame captured -> OS event posted.
    pub total: Option<f64>,
}

impl ActionClocks {
    /// Converts the derived clocks into a JSON object [`TelemetryValue`].
    pub fn to_telemetry_value(&self) -> TelemetryValue {
        let mut map = BTreeMap::new();
        map.insert("observation".to_string(), opt_f64_val(self.observation));
        map.insert("transport".to_string(), opt_f64_val(self.transport));
        map.insert("inference".to_string(), opt_f64_val(self.inference));
        map.insert("dispatch".to_string(), opt_f64_val(self.dispatch));
        map.insert("app_response".to_string(), opt_f64_val(self.app_response));
        map.insert("feedback".to_string(), opt_f64_val(self.feedback));
        map.insert("line".to_string(), opt_f64_val(self.line));
        map.insert("total".to_string(), opt_f64_val(self.total));
        TelemetryValue::Object(map)
    }
}

/// Session-clock marks (in seconds) for a single executed command.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionTiming {
    pub turn: u32,
    pub index: u32,
    pub command: String,
    pub frame_t: Option<f64>,
    pub request_t: Option<f64>,
    pub headers_t: Option<f64>,
    pub line_start_t: Option<f64>,
    pub line_done_t: Option<f64>,
    pub dispatched_t: Option<f64>,
    pub app_response_t: Option<f64>,
    pub feedback_t: Option<f64>,
    #[serde(default)]
    pub extra: BTreeMap<String, TelemetryValue>,
}

impl ActionTiming {
    /// Creates a new [`ActionTiming`] with all timestamp marks unset.
    pub fn new(turn: u32, index: u32, command: impl Into<String>) -> Self {
        Self {
            turn,
            index,
            command: command.into(),
            frame_t: None,
            request_t: None,
            headers_t: None,
            line_start_t: None,
            line_done_t: None,
            dispatched_t: None,
            app_response_t: None,
            feedback_t: None,
            extra: BTreeMap::new(),
        }
    }

    /// Derives the six latency clocks plus `line` and `total` (milliseconds).
    pub fn clocks(&self) -> ActionClocks {
        let headers = self.headers_t.or(self.request_t);
        ActionClocks {
            observation: ms_between(self.frame_t, self.request_t),
            transport: ms_between(self.request_t, self.headers_t),
            inference: ms_between(headers, self.line_start_t),
            dispatch: ms_between(self.line_done_t, self.dispatched_t),
            app_response: ms_between(self.dispatched_t, self.app_response_t),
            feedback: ms_between(self.app_response_t, self.feedback_t),
            line: ms_between(self.line_start_t, self.line_done_t),
            total: ms_between(self.frame_t, self.dispatched_t),
        }
    }

    /// Formats a compact single-line breakdown:
    /// `"obs=... net=... inf=... line=... disp=... app=... fb=... total=... ms"`.
    pub fn format_line(&self) -> String {
        let c = self.clocks();
        let pairs = [
            ("obs", c.observation),
            ("net", c.transport),
            ("inf", c.inference),
            ("line", c.line),
            ("disp", c.dispatch),
            ("app", c.app_response),
            ("fb", c.feedback),
            ("total", c.total),
        ];
        let mut out = String::with_capacity(80);
        for (i, (short, v)) in pairs.into_iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            match v {
                Some(ms) => {
                    let _ = fmt::Write::write_fmt(&mut out, format_args!("{short}={ms:.0}"));
                }
                None => {
                    out.push_str(short);
                    out.push_str("=-");
                }
            }
        }
        out.push_str(" ms");
        out
    }

    /// Formats one display-width-aligned row for [`timing_table`].
    pub fn table_row(&self) -> String {
        let c = self.clocks();
        let vals = [
            c.observation,
            c.transport,
            c.inference,
            c.line,
            c.dispatch,
            c.app_response,
            c.feedback,
            c.total,
        ];
        let mut cells = String::with_capacity(vals.len() * 7);
        for v in vals {
            let s = match v {
                Some(ms) => format!("{ms:.0}"),
                None => "-".to_string(),
            };
            cells.push_str(&pad_right(&s, 7));
        }
        let cmd = pad_left(
            &truncate_display(&self.command, COMMAND_COLUMN_WIDTH),
            COMMAND_COLUMN_WIDTH,
        );
        let id = pad_left(&format!("{}.{}", self.turn, self.index), 5);
        format!("{id}  {cmd}{cells}")
    }

    /// Converts this timing entry into event fields suitable for [`Telemetry::event`].
    pub fn to_fields(&self) -> BTreeMap<String, TelemetryValue> {
        let mut map = BTreeMap::new();
        map.insert("turn".to_string(), TelemetryValue::from(self.turn));
        map.insert("index".to_string(), TelemetryValue::from(self.index));
        map.insert(
            "command".to_string(),
            TelemetryValue::from(self.command.as_str()),
        );
        map.insert("frame_t".to_string(), opt_f64_val(self.frame_t));
        map.insert("request_t".to_string(), opt_f64_val(self.request_t));
        map.insert("headers_t".to_string(), opt_f64_val(self.headers_t));
        map.insert("line_start_t".to_string(), opt_f64_val(self.line_start_t));
        map.insert("line_done_t".to_string(), opt_f64_val(self.line_done_t));
        map.insert("dispatched_t".to_string(), opt_f64_val(self.dispatched_t));
        map.insert(
            "app_response_t".to_string(),
            opt_f64_val(self.app_response_t),
        );
        map.insert("feedback_t".to_string(), opt_f64_val(self.feedback_t));
        map.insert(
            "extra".to_string(),
            TelemetryValue::Object(self.extra.clone()),
        );
        map.insert("clocks".to_string(), self.clocks().to_telemetry_value());
        map
    }
}

/// Formats the header and divider lines of the latency timing table.
pub fn timing_header() -> String {
    let cols = ["obs", "net", "inf", "line", "disp", "app", "fb", "total"];
    let mut head = format!(
        "{}  {}",
        pad_right("#", 5),
        pad_left("command", COMMAND_COLUMN_WIDTH)
    );
    for col in cols {
        head.push_str(&pad_right(col, 7));
    }
    let sep = "-".repeat(head.len());
    format!("{head}\n{sep}")
}

/// Formats a complete timing table for a slice of [`ActionTiming`] entries.
pub fn timing_table(timings: &[ActionTiming]) -> String {
    let mut out = timing_header();
    for t in timings {
        out.push('\n');
        out.push_str(&t.table_row());
    }
    out
}

fn opt_f64_val(v: Option<f64>) -> TelemetryValue {
    match v {
        Some(n) if n.is_finite() => TelemetryValue::Float(n),
        _ => TelemetryValue::Null,
    }
}

// =============================================================================
// Lightweight Zero-Dependency RFC 8259 JSON Value
// =============================================================================

/// Self-contained JSON value used by telemetry records and `readiness.json`
/// (`skystrike-core` intentionally has no `serde_json` dependency).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TelemetryValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<TelemetryValue>),
    Object(BTreeMap<String, TelemetryValue>),
}

impl TelemetryValue {
    /// Returns `true` if this value is [`TelemetryValue::Null`].
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Returns the boolean value if this is [`TelemetryValue::Bool`].
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns an `i64` if this is an exact integer number.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            Self::Float(n) if n.is_finite() && n.fract() == 0.0 => {
                if *n >= (i64::MIN as f64) && *n <= 9_007_199_254_740_992.0 {
                    Some(*n as i64)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Returns an `f64` if this is any finite JSON number.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(n) => Some(*n as f64),
            Self::Float(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }

    /// Returns a string slice if this is [`TelemetryValue::Str`].
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns a slice if this is [`TelemetryValue::Array`].
    pub fn as_array(&self) -> Option<&[TelemetryValue]> {
        match self {
            Self::Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Returns a map reference if this is [`TelemetryValue::Object`].
    pub fn as_object(&self) -> Option<&BTreeMap<String, TelemetryValue>> {
        match self {
            Self::Object(m) => Some(m),
            _ => None,
        }
    }

    /// Looks up a field by key when this value is a JSON object.
    pub fn get(&self, key: &str) -> Option<&TelemetryValue> {
        self.as_object()?.get(key)
    }

    /// Parses a single RFC 8259 JSON value from a UTF-8 string.
    pub fn parse_json(input: &str) -> Result<Self, JsonParseError> {
        let mut parser = JsonParser {
            bytes: input.as_bytes(),
            pos: 0,
            depth: 0,
        };
        let val = parser.parse_value()?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(JsonParseError {
                offset: parser.pos,
                message: "trailing data after JSON value",
            });
        }
        Ok(val)
    }

    /// Serializes this value as compact RFC 8259 JSON (no trailing newline).
    pub fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(128);
        self.write_json_compact(&mut out);
        out
    }

    /// Serializes this value as pretty-printed RFC 8259 JSON with 2-space indent.
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::with_capacity(256);
        self.write_json_pretty(&mut out, 0);
        out
    }

    fn write_json_compact(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Int(n) => {
                let _ = fmt::Write::write_fmt(out, format_args!("{n}"));
            }
            Self::Float(n) => write_json_float(*n, out),
            Self::Str(s) => write_json_str(s, out),
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json_compact(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_str(k, out);
                    out.push(':');
                    v.write_json_compact(out);
                }
                out.push('}');
            }
        }
    }

    fn write_json_pretty(&self, out: &mut String, indent: usize) {
        match self {
            Self::Null | Self::Bool(_) | Self::Int(_) | Self::Float(_) | Self::Str(_) => {
                self.write_json_compact(out);
            }
            Self::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push_str("[\n");
                let child = indent + 2;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    for _ in 0..child {
                        out.push(' ');
                    }
                    item.write_json_pretty(out, child);
                }
                out.push('\n');
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push(']');
            }
            Self::Object(map) => {
                if map.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push_str("{\n");
                let child = indent + 2;
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    for _ in 0..child {
                        out.push(' ');
                    }
                    write_json_str(k, out);
                    out.push_str(": ");
                    v.write_json_pretty(out, child);
                }
                out.push('\n');
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push('}');
            }
        }
    }
}

impl From<bool> for TelemetryValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

impl From<i32> for TelemetryValue {
    fn from(v: i32) -> Self {
        Self::Int(i64::from(v))
    }
}

impl From<i64> for TelemetryValue {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

impl From<u32> for TelemetryValue {
    fn from(v: u32) -> Self {
        Self::Int(i64::from(v))
    }
}

impl From<u64> for TelemetryValue {
    fn from(v: u64) -> Self {
        if let Ok(n) = i64::try_from(v) {
            Self::Int(n)
        } else {
            Self::Float(v as f64)
        }
    }
}

impl From<usize> for TelemetryValue {
    fn from(v: usize) -> Self {
        if let Ok(n) = i64::try_from(v) {
            Self::Int(n)
        } else {
            Self::Float(v as f64)
        }
    }
}

impl From<f64> for TelemetryValue {
    fn from(v: f64) -> Self {
        if v.is_finite() {
            Self::Float(v)
        } else {
            Self::Null
        }
    }
}

impl From<&str> for TelemetryValue {
    fn from(v: &str) -> Self {
        Self::Str(v.to_string())
    }
}

impl From<String> for TelemetryValue {
    fn from(v: String) -> Self {
        Self::Str(v)
    }
}

impl From<Vec<TelemetryValue>> for TelemetryValue {
    fn from(v: Vec<TelemetryValue>) -> Self {
        Self::Array(v)
    }
}

impl From<BTreeMap<String, TelemetryValue>> for TelemetryValue {
    fn from(v: BTreeMap<String, TelemetryValue>) -> Self {
        Self::Object(v)
    }
}

impl<T: Into<TelemetryValue>> From<Option<T>> for TelemetryValue {
    fn from(v: Option<T>) -> Self {
        match v {
            Some(inner) => inner.into(),
            None => Self::Null,
        }
    }
}

fn write_json_float(n: f64, out: &mut String) {
    if !n.is_finite() {
        out.push_str("null");
        return;
    }
    let normalized = if n == 0.0 { 0.0 } else { n };
    let start = out.len();
    let _ = fmt::Write::write_fmt(out, format_args!("{normalized}"));
    if !out[start..].contains(['.', 'e', 'E']) {
        out.push_str(".0");
    }
}

fn write_json_str(s: &str, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push('"');
    let bytes = s.as_bytes();
    let mut last = 0;
    for (i, &b) in bytes.iter().enumerate() {
        let esc = match b {
            b'"' => "\\\"",
            b'\\' => "\\\\",
            0x08 => "\\b",
            0x0C => "\\f",
            b'\n' => "\\n",
            b'\r' => "\\r",
            b'\t' => "\\t",
            0x00..=0x1F => {
                out.push_str(&s[last..i]);
                out.push_str("\\u00");
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0F) as usize] as char);
                last = i + 1;
                continue;
            }
            _ => continue,
        };
        out.push_str(&s[last..i]);
        out.push_str(esc);
        last = i + 1;
    }
    out.push_str(&s[last..]);
    out.push('"');
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn err(&self, message: &'static str) -> JsonParseError {
        JsonParseError {
            offset: self.pos,
            message,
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

    fn parse_value(&mut self) -> Result<TelemetryValue, JsonParseError> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(TelemetryValue::Str),
            Some(b't') => self.consume_literal(b"true", TelemetryValue::Bool(true)),
            Some(b'f') => self.consume_literal(b"false", TelemetryValue::Bool(false)),
            Some(b'n') => self.consume_literal(b"null", TelemetryValue::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(_) => Err(self.err("unexpected token")),
            None => Err(self.err("unexpected end of JSON")),
        }
    }

    fn consume_literal(
        &mut self,
        lit: &[u8],
        val: TelemetryValue,
    ) -> Result<TelemetryValue, JsonParseError> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(self.err("invalid literal"))
        }
    }

    fn parse_object(&mut self) -> Result<TelemetryValue, JsonParseError> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(self.err("nesting depth exceeded"));
        }
        self.depth += 1;
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(TelemetryValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("expected object key string"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected ':' after object key"));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(TelemetryValue::Object(map));
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
    }

    fn parse_array(&mut self) -> Result<TelemetryValue, JsonParseError> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(self.err("nesting depth exceeded"));
        }
        self.depth += 1;
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(TelemetryValue::Array(items));
        }
        loop {
            let val = self.parse_value()?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(TelemetryValue::Array(items));
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, JsonParseError> {
        if self.peek() != Some(b'"') {
            return Err(self.err("expected '\"'"));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| self.err("unterminated escape sequence"))?;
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
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(self.err("unpaired high UTF-16 surrogate"));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(self.err("invalid low UTF-16 surrogate"));
                            }
                            let cp = 0x10000
                                + ((u32::from(code) - 0xD800) << 10)
                                + (u32::from(low) - 0xDC00);
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| self.err("invalid unicode scalar"))?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(self.err("unexpected low UTF-16 surrogate"));
                        } else {
                            let ch = char::from_u32(u32::from(code))
                                .ok_or_else(|| self.err("invalid unicode scalar"))?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(self.err("invalid escape character")),
                }
                continue;
            }
            if b < 0x20 {
                return Err(self.err("unescaped control character in string"));
            }
            // Fast-path valid UTF-8 chunk up to the next quote, backslash, or control byte.
            let start = self.pos;
            while self.pos < self.bytes.len() {
                let c = self.bytes[self.pos];
                if c == b'"' || c == b'\\' || c < 0x20 {
                    break;
                }
                self.pos += 1;
            }
            let chunk = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| self.err("invalid UTF-8 in string"))?;
            out.push_str(chunk);
        }
        Err(self.err("unterminated string"))
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonParseError> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| self.err("short unicode escape"))?;
        self.pos += 4;
        let mut val: u16 = 0;
        for &b in slice {
            let digit = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => return Err(self.err("invalid hex digit in unicode escape")),
            };
            val = (val << 4) | digit;
        }
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<TelemetryValue, JsonParseError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("invalid number")),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit after decimal point"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| self.err("invalid number encoding"))?;
        if !is_float && let Ok(n) = raw.parse::<i64>() {
            return Ok(TelemetryValue::Int(n));
        }
        let f = raw
            .parse::<f64>()
            .map_err(|_| self.err("number out of range"))?;
        if !f.is_finite() {
            return Err(self.err("non-finite JSON number"));
        }
        Ok(TelemetryValue::Float(f))
    }
}

// =============================================================================
// Privacy Backstop 1: Typed-Text Scrubber (typed_text.py)
// =============================================================================

/// Sensitivity classification of a scrubbed typed value (ordered weakest to
/// strongest so a weaker classification never downgrades a stronger one).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TypedKind {
    Text,
    Payment,
    Credential,
    Password,
    CardNumber,
}

impl TypedKind {
    /// Canonical string label used inside `[typed N chars: <kind>]`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Payment => "payment",
            Self::Credential => "credential",
            Self::Password => "password",
            Self::CardNumber => "card number",
        }
    }

    /// Parses a label string into a [`TypedKind`], defaulting to [`TypedKind::Text`].
    pub fn from_label(label: &str) -> Self {
        match label {
            "payment" => Self::Payment,
            "credential" => Self::Credential,
            "password" => Self::Password,
            "card number" => Self::CardNumber,
            _ => Self::Text,
        }
    }
}

impl fmt::Display for TypedKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Checks whether a digit-only string satisfies the Luhn card checksum.
pub fn luhn_valid(digits: &str) -> bool {
    luhn_valid_bytes(digits.as_bytes())
}

fn luhn_valid_bytes(digits: &[u8]) -> bool {
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return false;
    }
    let mut total: u32 = 0;
    for (i, &b) in digits.iter().rev().enumerate() {
        let mut d = u32::from(b - b'0');
        if i % 2 == 1 {
            d = if d > 4 { d * 2 - 9 } else { d * 2 };
        }
        total += d;
    }
    total % 10 == 0
}

/// Determines the placeholder kind for `value`: [`TypedKind::CardNumber`] if it
/// holds 13–19 digits passing the Luhn checksum, otherwise `hint`.
pub fn typed_kind_of(value: &str, hint: TypedKind) -> TypedKind {
    let mut digits = [0u8; 19];
    let mut len = 0usize;
    for ch in value.chars() {
        if ch.is_whitespace() || ch == '-' {
            continue;
        }
        if !ch.is_ascii_digit() || len == 19 {
            return hint;
        }
        digits[len] = ch as u8;
        len += 1;
    }
    if len >= 13 && luhn_valid_bytes(&digits[..len]) {
        TypedKind::CardNumber
    } else {
        hint
    }
}

/// Formats `[typed N char(s): <kind>]` for a typed value.
pub fn typed_placeholder(value: &str, kind: TypedKind) -> String {
    let n = value.chars().count();
    let plural = if n == 1 { "" } else { "s" };
    format!("[typed {n} char{plural}: {}]", kind.as_str())
}

/// In-memory typed-text scrubber keeping only lengths and kinds in logs.
///
/// Remembered values live strictly in memory (newest [`MAX_REMEMBERED_VALUES`])
/// and are never persisted.
#[derive(Debug, Clone, Default)]
pub struct TypedTextScrubber {
    order: VecDeque<String>,
    kinds: BTreeMap<String, TypedKind>,
}

impl TypedTextScrubber {
    /// Creates an empty scrubber.
    pub fn new() -> Self {
        Self::default()
    }

    /// Remembers `value` so every future [`Self::scrub`] replaces it with its
    /// placeholder. A stronger [`TypedKind`] never gets downgraded to a weaker one.
    pub fn remember(&mut self, value: &str, kind: TypedKind) {
        if value.is_empty() {
            return;
        }
        if let Some(old) = self.kinds.get_mut(value) {
            *old = (*old).max(kind);
            self.order.retain(|v| v != value);
            self.order.push_back(value.to_string());
        } else {
            let owned = value.to_string();
            self.order.push_back(owned.clone());
            self.kinds.insert(owned, kind);
        }
        while self.order.len() > MAX_REMEMBERED_VALUES {
            if let Some(evicted) = self.order.pop_front() {
                self.kinds.remove(&evicted);
            }
        }
    }

    /// Drops every remembered typed value.
    pub fn forget_all(&mut self) {
        self.order.clear();
        self.kinds.clear();
    }

    /// Number of currently remembered values.
    pub fn len(&self) -> usize {
        self.kinds.len()
    }

    /// Returns `true` when no typed values are currently remembered.
    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }

    fn known_kind(&self, value: &str) -> TypedKind {
        let hint = self.kinds.get(value).copied().unwrap_or(TypedKind::Text);
        typed_kind_of(value, hint)
    }

    fn placeholder_for(&self, value: &str) -> String {
        typed_placeholder(value, self.known_kind(value))
    }

    /// Replaces quoted/bare `type`/`write` command payloads and remembered typed
    /// values in `text` with `[typed N chars: <kind>]`.
    pub fn scrub(&self, text: &str) -> String {
        if text.is_empty() {
            return String::new();
        }
        let step1 = self.scrub_quoted_type_lines(text);
        let step2_owned = match self.scrub_bare_type_lines(&step1) {
            Cow::Owned(s) => Some(s),
            Cow::Borrowed(_) => None,
        };
        let step2 = match step2_owned {
            Some(s) => s,
            None => step1.into_owned(),
        };
        if self.kinds.is_empty() {
            step2
        } else {
            self.scrub_remembered_values(step2)
        }
    }

    /// Recursively scrubs every string value inside `value`, keeping object keys intact.
    pub fn scrub_value(&self, value: &TelemetryValue) -> TelemetryValue {
        match value {
            TelemetryValue::Str(s) => TelemetryValue::Str(self.scrub(s)),
            TelemetryValue::Array(items) => {
                TelemetryValue::Array(items.iter().map(|v| self.scrub_value(v)).collect())
            }
            TelemetryValue::Object(map) => TelemetryValue::Object(
                map.iter()
                    .map(|(k, v)| (k.clone(), self.scrub_value(v)))
                    .collect(),
            ),
            other => other.clone(),
        }
    }

    /// Scrubs quoted `type "..."`, `type #3 "..."`, `write: “...”`, etc.
    fn scrub_quoted_type_lines<'a>(&self, text: &'a str) -> Cow<'a, str> {
        let bytes = text.as_bytes();
        let mut out: Option<String> = None;
        let mut last = 0;
        let mut pos = 0;
        while pos < bytes.len() {
            if !matches!(bytes[pos], b't' | b'T' | b'w' | b'W') {
                pos += 1;
                continue;
            }
            let Some(verb_len) = match_type_or_write_ci(text, pos) else {
                pos += 1;
                continue;
            };
            // Word boundary before verb.
            if pos > 0 && is_word_byte(bytes[pos - 1]) {
                pos += 1;
                continue;
            }
            let verb = &text[pos..pos + verb_len];
            let mut cursor = pos + verb_len;

            // Optional element id: \s*#\s*\d+
            let el_start = cursor;
            let mut el_end = cursor;
            {
                let mut probe = cursor;
                while probe < bytes.len() && is_horiz_ws(bytes[probe]) {
                    probe += 1;
                }
                if probe < bytes.len() && bytes[probe] == b'#' {
                    probe += 1;
                    while probe < bytes.len() && is_horiz_ws(bytes[probe]) {
                        probe += 1;
                    }
                    let dstart = probe;
                    while probe < bytes.len() && bytes[probe].is_ascii_digit() {
                        probe += 1;
                    }
                    if probe > dstart {
                        el_end = probe;
                        cursor = probe;
                    }
                }
            }
            let el = &text[el_start..el_end];

            // Separator: (\s+ | \s*:\s*) on same line.
            let mut sep_probe = cursor;
            let mut had_space = false;
            while sep_probe < bytes.len() && is_horiz_ws(bytes[sep_probe]) {
                sep_probe += 1;
                had_space = true;
            }
            let mut had_colon = false;
            if sep_probe < bytes.len() && bytes[sep_probe] == b':' {
                had_colon = true;
                sep_probe += 1;
                while sep_probe < bytes.len() && is_horiz_ws(bytes[sep_probe]) {
                    sep_probe += 1;
                }
            }
            if !had_space && !had_colon {
                pos += 1;
                continue;
            }

            // Must be followed by an opening quote character.
            let Some((open_q, close_q)) = text[sep_probe..].chars().next().and_then(matching_quote)
            else {
                pos += 1;
                continue;
            };

            let body_start = sep_probe + open_q.len_utf8();
            let line_end = find_line_end(text, body_start);
            let body = &text[body_start..line_end];

            let (value, tail) = match body.rfind(close_q) {
                Some(idx) => (&body[..idx], &body[idx + close_q.len_utf8()..]),
                None => (body, ""),
            };
            if !is_placeholder(value.trim()) {
                let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
                buf.push_str(&text[last..pos]);
                buf.push_str(verb);
                buf.push_str(el);
                buf.push(' ');
                buf.push_str(&self.placeholder_for(value));
                buf.push_str(tail);
                last = line_end;
            }
            pos = line_end;
        }
        match out {
            Some(mut buf) => {
                buf.push_str(&text[last..]);
                Cow::Owned(buf)
            }
            None => Cow::Borrowed(text),
        }
    }

    /// Scrubs unquoted `type hunter2`, `type: hunter2`, `type #3 hunter2`, `- write hi`
    /// where a command line stands (start of line, after `": "`, or after `"  "`).
    fn scrub_bare_type_lines<'a>(&self, text: &'a str) -> Cow<'a, str> {
        let bytes = text.as_bytes();
        let mut out: Option<String> = None;
        let mut last = 0;
        let mut pos = 0;

        while pos < bytes.len() {
            let valid_anchor = pos == 0
                || bytes[pos - 1] == b'\n'
                || (pos >= 2 && &bytes[pos - 2..pos] == b": ")
                || (pos >= 2 && &bytes[pos - 2..pos] == b"  ");

            if valid_anchor
                && let Some((replacement, end_pos)) = self.try_match_bare_command(text, pos)
            {
                let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
                buf.push_str(&text[last..pos]);
                buf.push_str(&replacement);
                last = end_pos;
                pos = end_pos;
                continue;
            }

            pos += 1;
        }
        match out {
            Some(mut buf) => {
                buf.push_str(&text[last..]);
                Cow::Owned(buf)
            }
            None => Cow::Borrowed(text),
        }
    }

    fn try_match_bare_command(&self, text: &str, start: usize) -> Option<(String, usize)> {
        let bytes = text.as_bytes();
        let mut cursor = start;
        // Optional bullet/whitespace prefix: [\s>*`-]* (excluding newlines so we stay on one line)
        while cursor < bytes.len()
            && matches!(bytes[cursor], b' ' | b'\t' | b'>' | b'*' | b'`' | b'-')
        {
            cursor += 1;
        }
        let prefix = &text[start..cursor];

        // Lowercase "type" or "write" only (matches Python _TYPE_BARE).
        let verb = if text[cursor..].starts_with("type") {
            "type"
        } else if text[cursor..].starts_with("write") {
            "write"
        } else {
            return None;
        };
        cursor += verb.len();

        // Optional element id: \s*#\s*\d+
        let el_start = cursor;
        let mut el_end = cursor;
        {
            let mut probe = cursor;
            while probe < bytes.len() && is_horiz_ws(bytes[probe]) {
                probe += 1;
            }
            if probe < bytes.len() && bytes[probe] == b'#' {
                probe += 1;
                while probe < bytes.len() && is_horiz_ws(bytes[probe]) {
                    probe += 1;
                }
                let dstart = probe;
                while probe < bytes.len() && bytes[probe].is_ascii_digit() {
                    probe += 1;
                }
                if probe > dstart {
                    el_end = probe;
                    cursor = probe;
                }
            }
        }
        let el = &text[el_start..el_end];

        // Separator: (\s*:\s* | \s+)
        let mut sep_probe = cursor;
        let mut had_space = false;
        while sep_probe < bytes.len() && is_horiz_ws(bytes[sep_probe]) {
            sep_probe += 1;
            had_space = true;
        }
        let mut had_colon = false;
        if sep_probe < bytes.len() && bytes[sep_probe] == b':' {
            had_colon = true;
            sep_probe += 1;
            while sep_probe < bytes.len() && is_horiz_ws(bytes[sep_probe]) {
                sep_probe += 1;
            }
        }
        if !had_space && !had_colon {
            return None;
        }
        if sep_probe >= text.len() {
            return None;
        }

        let first = text[sep_probe..].chars().next()?;
        if first == '\r'
            || first == '\n'
            || first == '['
            || first == '#'
            || matching_quote(first).is_some()
        {
            return None;
        }

        let line_end = find_line_end(text, sep_probe);
        if line_end <= sep_probe {
            return None;
        }
        let payload = &text[sep_probe..line_end];
        Some((
            format!("{prefix}{verb}{el} {}", self.placeholder_for(payload)),
            line_end,
        ))
    }

    fn scrub_remembered_values(&self, text: String) -> String {
        let mut values: Vec<&str> = self
            .kinds
            .keys()
            .map(String::as_str)
            .filter(|v| v.chars().count() >= MIN_VALUE_CHARS)
            .collect();
        if values.is_empty() {
            return text;
        }
        // Longest first so a longer remembered value is replaced before any shorter substring.
        values.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

        let mut out = text;
        for val in values {
            if !out.contains(val) {
                continue;
            }
            let word_only = val.chars().count() < WORD_ONLY_BELOW;
            let repl = self.placeholder_for(val);
            out = replace_exact(&out, val, &repl, word_only);
        }
        out
    }
}

/// Convenience one-shot typed-text scrub without any remembered values.
pub fn scrub_typed_text(text: &str) -> String {
    TypedTextScrubber::new().scrub(text)
}

fn match_type_or_write_ci(text: &str, pos: usize) -> Option<usize> {
    let rest = &text[pos..];
    if rest.len() >= 4 && rest.as_bytes()[..4].eq_ignore_ascii_case(b"type") {
        return Some(4);
    }
    if rest.len() >= 5 && rest.as_bytes()[..5].eq_ignore_ascii_case(b"write") {
        return Some(5);
    }
    None
}

fn matching_quote(ch: char) -> Option<(char, char)> {
    match ch {
        '"' => Some(('"', '"')),
        '\'' => Some(('\'', '\'')),
        '\u{201C}' => Some(('\u{201C}', '\u{201D}')),
        '\u{201D}' => Some(('\u{201D}', '\u{201D}')),
        '\u{2018}' => Some(('\u{2018}', '\u{2019}')),
        '\u{2019}' => Some(('\u{2019}', '\u{2019}')),
        '`' => Some(('`', '`')),
        _ => None,
    }
}

fn is_placeholder(s: &str) -> bool {
    let Some(rest) = s.strip_prefix("[typed ") else {
        return false;
    };
    let Some(rest) = rest.strip_suffix(']') else {
        return false;
    };
    let digits_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits_len == 0 {
        return false;
    }
    let after_digits = &rest[digits_len..];
    let after_unit = after_digits
        .strip_prefix(" chars: ")
        .or_else(|| after_digits.strip_prefix(" char: "));
    let Some(kind) = after_unit else {
        return false;
    };
    !kind.is_empty() && kind.bytes().all(|b| b.is_ascii_lowercase() || b == b' ')
}

fn find_line_end(text: &str, from: usize) -> usize {
    let bytes = text.as_bytes();
    let mut i = from;
    while i < bytes.len() && bytes[i] != b'\r' && bytes[i] != b'\n' {
        i += 1;
    }
    i
}

fn is_horiz_ws(b: u8) -> bool {
    b == b' ' || b == b'\t'
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn replace_exact(text: &str, needle: &str, replacement: &str, word_only: bool) -> String {
    if needle.is_empty() || !text.contains(needle) {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut search = 0;
    while let Some(rel) = text[search..].find(needle) {
        let start = search + rel;
        let end = start + needle.len();
        let boundary_ok = if word_only {
            let before_ok = text[..start]
                .chars()
                .next_back()
                .map(|c| !is_word_char(c))
                .unwrap_or(true);
            let after_ok = text[end..]
                .chars()
                .next()
                .map(|c| !is_word_char(c))
                .unwrap_or(true);
            before_ok && after_ok
        } else {
            true
        };
        if boundary_ok {
            out.push_str(&text[last..start]);
            out.push_str(replacement);
            last = end;
            search = end;
        } else {
            let step = text[start..].chars().next().map_or(1, char::len_utf8);
            search = start + step;
        }
    }
    out.push_str(&text[last..]);
    out
}

// =============================================================================
// Privacy Backstop 2: Credential Redactor (redact.py)
// =============================================================================

/// Collects secret values from the process environment (well-known provider
/// env vars plus any env var ending in `_API_KEY`, `_KEY`, `_TOKEN`, `_SECRET`)
/// merged with `extra`, including trimmed and URL percent-encoded forms, sorted
/// longest-first.
pub fn configured_secret_values(extra: &[String]) -> Vec<String> {
    let mut raw: BTreeSet<String> = BTreeSet::new();

    for &name in DEFAULT_SECRET_ENVS {
        if let Ok(val) = std::env::var(name) {
            insert_secret_variants(&mut raw, &val);
        }
    }
    for (k, v) in std::env::vars() {
        let kb = k.as_bytes();
        if SECRET_ENV_SUFFIXES.iter().any(|s| {
            let sb = s.as_bytes();
            kb.len() >= sb.len() && kb[kb.len() - sb.len()..].eq_ignore_ascii_case(sb)
        }) {
            insert_secret_variants(&mut raw, &v);
        }
    }
    for secret in extra {
        insert_secret_variants(&mut raw, secret);
    }

    let mut out: Vec<String> = raw
        .into_iter()
        .filter(|v| v.chars().count() >= MIN_SECRET_LEN)
        .collect();
    out.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    out
}

fn insert_secret_variants(set: &mut BTreeSet<String>, value: &str) {
    if value.is_empty() {
        return;
    }
    let trimmed = value.trim();
    for v in [value, trimmed] {
        if v.chars().count() >= MIN_SECRET_LEN {
            set.insert(v.to_string());
            let encoded = percent_encode_all(v);
            if encoded.chars().count() >= MIN_SECRET_LEN {
                set.insert(encoded);
            }
        }
    }
}

fn percent_encode_all(s: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    out
}

/// Scrubs credentials, URL passwords, auth headers, query secrets, provider key
/// shapes, and configured/extra secret values from `text`. Caps output to
/// [`MAX_REDACT_SCAN`] bytes.
pub fn redact_str(text: &str, extra_secrets: &[String]) -> String {
    if text.is_empty() {
        return String::new();
    }
    let secrets = configured_secret_values(extra_secrets);
    scrub_credentials(text, &secrets, false)
}

/// Recursively scrubs credentials from every string and object key in `value`,
/// preserving full string tails (with configured secrets still replaced in the
/// tail) so recorded JSON remains valid and untruncated.
pub fn redact_value(value: &TelemetryValue, extra_secrets: &[String]) -> TelemetryValue {
    let mut cached: Option<Vec<String>> = None;
    redact_value_inner(value, extra_secrets, &mut cached)
}

fn redact_value_inner(
    value: &TelemetryValue,
    extra: &[String],
    cached: &mut Option<Vec<String>>,
) -> TelemetryValue {
    match value {
        TelemetryValue::Str(s) => {
            if s.is_empty() {
                return TelemetryValue::Str(String::new());
            }
            let secrets = cached.get_or_insert_with(|| configured_secret_values(extra));
            TelemetryValue::Str(scrub_credentials(s, secrets, true))
        }
        TelemetryValue::Array(items) => TelemetryValue::Array(
            items
                .iter()
                .map(|v| redact_value_inner(v, extra, cached))
                .collect(),
        ),
        TelemetryValue::Object(map) => {
            let mut out = BTreeMap::new();
            for (k, v) in map {
                let rk = if k.is_empty() {
                    String::new()
                } else {
                    let secrets = cached.get_or_insert_with(|| configured_secret_values(extra));
                    scrub_credentials(k, secrets, true)
                };
                let rv = redact_value_inner(v, extra, cached);
                out.insert(rk, rv);
            }
            TelemetryValue::Object(out)
        }
        other => other.clone(),
    }
}

fn apply_cow(target: &mut Cow<'_, str>, f: impl FnOnce(&str) -> Cow<'_, str>) {
    let owned = match f(target) {
        Cow::Owned(s) => Some(s),
        Cow::Borrowed(_) => None,
    };
    if let Some(s) = owned {
        *target = Cow::Owned(s);
    }
}

fn scrub_credentials(input: &str, secrets: &[String], keep_tail: bool) -> String {
    let split_at = floor_char_boundary(input, MAX_REDACT_SCAN);
    let mut head: Cow<'_, str> = Cow::Borrowed(&input[..split_at]);
    let mut tail: Cow<'_, str> = if keep_tail && split_at < input.len() {
        Cow::Borrowed(&input[split_at..])
    } else {
        Cow::Borrowed("")
    };

    // 1. Configured/extra secret values (case-insensitive, longest first).
    for secret in secrets {
        if secret.is_empty() {
            continue;
        }
        apply_cow(&mut head, |s| {
            replace_case_insensitive(s, secret, REDACT_MARK)
        });
        if !tail.is_empty() {
            apply_cow(&mut tail, |s| {
                replace_case_insensitive(s, secret, REDACT_MARK)
            });
        }
    }

    // 2. Truncated head/tail fragments of key-shaped secrets.
    for secret in secrets {
        if is_key_shaped(secret) {
            apply_cow(&mut head, |s| scrub_cut_secret(s, secret));
        }
    }

    // 3. URL embedded credentials: scheme://user:pass@host -> scheme://[redacted]@host.
    if head.contains("://") && head.contains('@') {
        let scrubbed = scrub_url_credentials(&head);
        head = Cow::Owned(scrubbed);
    }

    // 4. Auth headers, query secrets, key-value headers, and provider key shapes.
    apply_cow(&mut head, scrub_auth_schemes);
    apply_cow(&mut head, scrub_query_secrets);
    apply_cow(&mut head, scrub_header_secrets);
    apply_cow(&mut head, scrub_assign_secrets);
    apply_cow(&mut head, scrub_provider_token_shapes);

    let mut out = head.into_owned();
    if !tail.is_empty() {
        out.push_str(&tail);
    }
    out
}

fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut idx = max_bytes;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn replace_case_insensitive<'a>(text: &'a str, needle: &str, replacement: &str) -> Cow<'a, str> {
    if needle.is_empty() {
        return Cow::Borrowed(text);
    }
    // Fast ASCII path (handles 99.9% of API keys and avoids Unicode case-length drift).
    if needle.is_ascii() {
        let tb = text.as_bytes();
        let nb = needle.as_bytes();
        if nb.len() > tb.len() {
            return Cow::Borrowed(text);
        }
        let first_lo = nb[0].to_ascii_lowercase();
        let first_hi = nb[0].to_ascii_uppercase();
        let mut out: Option<String> = None;
        let mut i = 0;
        let mut last = 0;
        while i + nb.len() <= tb.len() {
            let b = tb[i];
            if (b == first_lo || b == first_hi) && tb[i..i + nb.len()].eq_ignore_ascii_case(nb) {
                let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
                buf.push_str(&text[last..i]);
                buf.push_str(replacement);
                i += nb.len();
                last = i;
            } else {
                i += 1;
            }
        }
        return match out {
            Some(mut buf) => {
                buf.push_str(&text[last..]);
                Cow::Owned(buf)
            }
            None => Cow::Borrowed(text),
        };
    }
    // Non-ASCII fallback using exact match.
    if text.contains(needle) {
        Cow::Owned(text.replace(needle, replacement))
    } else {
        Cow::Borrowed(text)
    }
}

fn is_key_shaped(value: &str) -> bool {
    if value.len() < 16 || !value.is_ascii() {
        return false;
    }
    let mut has_alpha = false;
    let mut has_digit = false;
    for b in value.bytes() {
        if b.is_ascii_alphabetic() {
            has_alpha = true;
        } else if b.is_ascii_digit() {
            has_digit = true;
        } else if !matches!(b, b'.' | b'_' | b'~' | b'+' | b'/' | b'=' | b'-') {
            return false;
        }
    }
    has_alpha && has_digit
}

fn scrub_cut_secret<'a>(text: &'a str, secret: &str) -> Cow<'a, str> {
    if secret.len() < CUT_SECRET_LEN || !secret.is_ascii() {
        return Cow::Borrowed(text);
    }
    let n = CUT_SECRET_LEN;
    let head = &secret[..n];
    let tail = &secret[secret.len() - n..];
    let has_head = text.contains(head);
    let has_tail = text.contains(tail);
    if !has_head && !has_tail {
        return Cow::Borrowed(text);
    }
    let mut out = text.to_string();

    if has_head {
        let mut search = 0;
        while let Some(rel) = out[search..].find(head) {
            let start = search + rel;
            let mut end = start + n;
            let ob = out.as_bytes();
            let sb = secret.as_bytes();
            while end < ob.len() && end - start < sb.len() && ob[end] == sb[end - start] {
                end += 1;
            }
            out.replace_range(start..end, REDACT_MARK);
            search = start + REDACT_MARK.len();
        }
    }

    if out.contains(tail) {
        let mut search = 0;
        while let Some(rel) = out[search..].find(tail) {
            let hit = search + rel;
            let mut start = hit;
            let sb = secret.as_bytes();
            let ob = out.as_bytes();
            let mut k = sb.len() - n;
            while start > 0 && k > 0 && ob[start - 1] == sb[k - 1] {
                start -= 1;
                k -= 1;
            }
            out.replace_range(start..hit + n, REDACT_MARK);
            search = start + REDACT_MARK.len();
        }
    }
    Cow::Owned(out)
}

fn scrub_url_credentials(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut pos = 0;
    let bytes = text.as_bytes();
    while pos < bytes.len() {
        if bytes[pos].is_ascii_whitespace() {
            out.push(bytes[pos] as char);
            pos += 1;
            continue;
        }
        let start = pos;
        while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let token = &text[start..pos];
        if let Some(scheme) = token.find("://")
            && let Some(at) = token.rfind('@')
            && at > scheme + 3
        {
            out.push_str(&token[..scheme]);
            out.push_str("://");
            out.push_str(REDACT_MARK);
            out.push_str(&token[at..]);
            continue;
        }
        out.push_str(token);
    }
    out
}

fn scrub_auth_schemes(text: &str) -> Cow<'_, str> {
    let bytes = text.as_bytes();
    let mut out: Option<String> = None;
    let mut last = 0;
    let mut i = 0;
    while i < bytes.len() {
        if !matches!(bytes[i], b'b' | b'B') {
            i += 1;
            continue;
        }
        let before_ok = i == 0 || !is_word_byte(bytes[i - 1]);
        if before_ok {
            let scheme_len =
                if bytes[i..].len() >= 6 && bytes[i..i + 6].eq_ignore_ascii_case(b"bearer") {
                    Some(6)
                } else if bytes[i..].len() >= 5 && bytes[i..i + 5].eq_ignore_ascii_case(b"basic") {
                    Some(5)
                } else {
                    None
                };
            if let Some(slen) = scheme_len {
                let mut j = i + slen;
                let ws_start = j;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j > ws_start {
                    let tok_start = j;
                    while j < bytes.len() && is_bearer_token_byte(bytes[j]) {
                        j += 1;
                    }
                    if j - tok_start >= 6 {
                        let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
                        buf.push_str(&text[last..i]);
                        buf.push_str(&text[i..i + slen]);
                        buf.push(' ');
                        buf.push_str(REDACT_MARK);
                        last = j;
                        i = j;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&text[last..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(text),
    }
}

fn is_bearer_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'~' | b'+' | b'/' | b'=' | b'-')
}

fn is_value_stop_byte(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b'"' | b'\'' | b',' | b';' | b'&' | b'}' | b'<' | b'>')
}

fn scrub_query_secrets(text: &str) -> Cow<'_, str> {
    let bytes = text.as_bytes();
    let mut out: Option<String> = None;
    let mut last = 0;
    let mut i = 0;
    while i < bytes.len() {
        if matches!(bytes[i], b'?' | b'&' | b';')
            && let Some((key_end, val_end)) = match_query_secret(bytes, i)
        {
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
            buf.push_str(&text[last..key_end]);
            buf.push_str(REDACT_MARK);
            last = val_end;
            i = val_end;
            continue;
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&text[last..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(text),
    }
}

fn match_query_secret(bytes: &[u8], sep_pos: usize) -> Option<(usize, usize)> {
    let start = sep_pos + 1;
    for &key in QUERY_SECRET_KEYS {
        let kb = key.as_bytes();
        let eq = start + kb.len();
        if eq < bytes.len() && bytes[start..eq].eq_ignore_ascii_case(kb) && bytes[eq] == b'=' {
            let val_start = eq + 1;
            let mut val_end = val_start;
            while val_end < bytes.len()
                && !bytes[val_end].is_ascii_whitespace()
                && !matches!(bytes[val_end], b'&' | b'"' | b'\'' | b'<' | b'>')
            {
                val_end += 1;
            }
            if val_end > val_start {
                return Some((val_start, val_end));
            }
        }
    }
    None
}

fn scrub_header_secrets(text: &str) -> Cow<'_, str> {
    let bytes = text.as_bytes();
    let mut out: Option<String> = None;
    let mut last = 0;
    let mut i = 0;
    while i < bytes.len() {
        if !matches!(bytes[i], b'x' | b'X' | b'a' | b'A') {
            i += 1;
            continue;
        }
        let before_ok = i == 0 || !is_word_byte(bytes[i - 1]);
        if before_ok && let Some((prefix_end, val_end)) = match_header_secret(bytes, i) {
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
            buf.push_str(&text[last..prefix_end]);
            buf.push_str(REDACT_MARK);
            last = val_end;
            i = val_end;
            continue;
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&text[last..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(text),
    }
}

fn match_header_secret(bytes: &[u8], pos: usize) -> Option<(usize, usize)> {
    for &key in HEADER_SECRET_KEYS {
        let kb = key.as_bytes();
        if pos + kb.len() > bytes.len() || !bytes[pos..pos + kb.len()].eq_ignore_ascii_case(kb) {
            continue;
        }
        let mut j = pos + kb.len();
        if j < bytes.len() && matches!(bytes[j], b'"' | b'\'') {
            j += 1;
        }
        while j < bytes.len() && is_horiz_ws(bytes[j]) {
            j += 1;
        }
        if j >= bytes.len() || !matches!(bytes[j], b':' | b'=') {
            continue;
        }
        j += 1;
        while j < bytes.len() && is_horiz_ws(bytes[j]) {
            j += 1;
        }
        if j < bytes.len() && matches!(bytes[j], b'"' | b'\'') {
            j += 1;
        }
        let val_start = j;
        if key == "authorization" {
            // Preserve Bearer/Basic (handled by scrub_auth_schemes) and known auth scheme words.
            if starts_with_word_ci(bytes, val_start, b"bearer")
                || starts_with_word_ci(bytes, val_start, b"basic")
            {
                return None;
            }
            if let Some(scheme_len) = match_known_auth_scheme(bytes, val_start) {
                let mut k = val_start + scheme_len;
                let ws = k;
                while k < bytes.len() && is_horiz_ws(bytes[k]) {
                    k += 1;
                }
                if k > ws {
                    let tok_start = k;
                    while k < bytes.len() && !is_value_stop_byte(bytes[k]) {
                        k += 1;
                    }
                    if k - tok_start >= 6 {
                        return Some((tok_start, k));
                    }
                }
            }
            // Unknown scheme after Authorization: scrub the full header value up to
            // newline or closing quote so neither scheme nor token leaks.
            let mut val_end = val_start;
            while val_end < bytes.len() && !matches!(bytes[val_end], b'\r' | b'\n' | b'"' | b'\'') {
                val_end += 1;
            }
            if val_end > val_start {
                return Some((val_start, val_end));
            }
            return None;
        }
        let mut val_end = val_start;
        while val_end < bytes.len() && !is_value_stop_byte(bytes[val_end]) {
            val_end += 1;
        }
        if val_end - val_start >= 6 {
            return Some((val_start, val_end));
        }
    }
    None
}

fn match_known_auth_scheme(bytes: &[u8], pos: usize) -> Option<usize> {
    for &scheme in AUTH_SCHEMES {
        let sb = scheme.as_bytes();
        if starts_with_word_ci(bytes, pos, sb) {
            return Some(sb.len());
        }
    }
    // SCRAM-SHA-[0-9]+
    let prefix = b"scram-sha-";
    if pos + prefix.len() < bytes.len()
        && bytes[pos..pos + prefix.len()].eq_ignore_ascii_case(prefix)
    {
        let mut j = pos + prefix.len();
        let dstart = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > dstart && (j == bytes.len() || !is_word_byte(bytes[j])) {
            return Some(j - pos);
        }
    }
    None
}

fn starts_with_word_ci(bytes: &[u8], pos: usize, word: &[u8]) -> bool {
    if pos + word.len() > bytes.len() {
        return false;
    }
    if !bytes[pos..pos + word.len()].eq_ignore_ascii_case(word) {
        return false;
    }
    pos + word.len() == bytes.len() || !is_word_byte(bytes[pos + word.len()])
}

fn scrub_assign_secrets(text: &str) -> Cow<'_, str> {
    let bytes = text.as_bytes();
    let mut out: Option<String> = None;
    let mut last = 0;
    let mut i = 0;
    while i < bytes.len() {
        if !matches!(bytes[i], b's' | b'S' | b'a' | b'A') {
            i += 1;
            continue;
        }
        let before_ok = i == 0 || !is_word_byte(bytes[i - 1]);
        if before_ok && let Some((prefix_end, val_end)) = match_assign_secret(bytes, i) {
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
            buf.push_str(&text[last..prefix_end]);
            buf.push_str(REDACT_MARK);
            last = val_end;
            i = val_end;
            continue;
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&text[last..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(text),
    }
}

fn match_assign_secret(bytes: &[u8], pos: usize) -> Option<(usize, usize)> {
    for &key in ASSIGN_SECRET_KEYS {
        let kb = key.as_bytes();
        if pos + kb.len() > bytes.len() || !bytes[pos..pos + kb.len()].eq_ignore_ascii_case(kb) {
            continue;
        }
        let mut j = pos + kb.len();
        let quoted_key = if j < bytes.len() && matches!(bytes[j], b'"' | b'\'') {
            j += 1;
            true
        } else {
            false
        };
        while j < bytes.len() && is_horiz_ws(bytes[j]) {
            j += 1;
        }
        if j >= bytes.len() {
            continue;
        }
        // '=' always counts; ':' only after a quoted key (avoid matching "signature: expected ...").
        if bytes[j] == b'=' || (quoted_key && bytes[j] == b':') {
            j += 1;
        } else {
            continue;
        }
        while j < bytes.len() && is_horiz_ws(bytes[j]) {
            j += 1;
        }
        if j < bytes.len() && matches!(bytes[j], b'"' | b'\'') {
            j += 1;
        }
        let val_start = j;
        let mut val_end = val_start;
        while val_end < bytes.len() && !is_value_stop_byte(bytes[val_end]) {
            val_end += 1;
        }
        if val_end - val_start >= 6 {
            return Some((val_start, val_end));
        }
    }
    None
}

fn scrub_provider_token_shapes(text: &str) -> Cow<'_, str> {
    let bytes = text.as_bytes();
    let mut out: Option<String> = None;
    let mut last = 0;
    let mut i = 0;
    while i < bytes.len() {
        if !matches!(bytes[i], b's' | b'x' | b'v' | b'A' | b'e') {
            i += 1;
            continue;
        }
        let before_ok = i == 0 || !is_word_byte(bytes[i - 1]);
        if before_ok && let Some(end) = match_provider_token(bytes, i) {
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
            buf.push_str(&text[last..i]);
            buf.push_str(REDACT_MARK);
            last = end;
            i = end;
            continue;
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&text[last..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(text),
    }
}

fn match_provider_token(bytes: &[u8], pos: usize) -> Option<usize> {
    let rest = &bytes[pos..];

    // sk-[A-Za-z0-9_-]{8,}
    if rest.starts_with(b"sk-") {
        let mut j = pos + 3;
        while j < bytes.len()
            && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'_' | b'-'))
        {
            j += 1;
        }
        if j - (pos + 3) >= 8 {
            return Some(j);
        }
    }

    // xox[abposr]-[A-Za-z0-9-]{8,}
    if rest.len() >= 5
        && rest.starts_with(b"xox")
        && matches!(rest[3], b'a' | b'b' | b'p' | b'o' | b's' | b'r')
        && rest[4] == b'-'
    {
        let mut j = pos + 5;
        while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'-') {
            j += 1;
        }
        if j - (pos + 5) >= 8 {
            return Some(j);
        }
    }

    // vck_[A-Za-z0-9_-]{16,}
    if rest.starts_with(b"vck_") {
        let mut j = pos + 4;
        while j < bytes.len()
            && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'_' | b'-'))
        {
            j += 1;
        }
        if j - (pos + 4) >= 16 {
            return Some(j);
        }
    }

    // AIza[0-9A-Za-z_-]{30,}
    if rest.starts_with(b"AIza") {
        let mut j = pos + 4;
        while j < bytes.len()
            && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'_' | b'-'))
        {
            j += 1;
        }
        if j - (pos + 4) >= 30 {
            return Some(j);
        }
    }

    // JWT: eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}
    if rest.starts_with(b"eyJ") {
        let mut j = pos + 3;
        while j < bytes.len() && is_b64url_byte(bytes[j]) {
            j += 1;
        }
        if j - (pos + 3) >= 8 && j < bytes.len() && bytes[j] == b'.' {
            j += 1;
            let s2 = j;
            while j < bytes.len() && is_b64url_byte(bytes[j]) {
                j += 1;
            }
            if j - s2 >= 4 && j < bytes.len() && bytes[j] == b'.' {
                j += 1;
                let s3 = j;
                while j < bytes.len() && is_b64url_byte(bytes[j]) {
                    j += 1;
                }
                if j - s3 >= 4 {
                    return Some(j);
                }
            }
        }
    }

    None
}

fn is_b64url_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')
}

// =============================================================================
// Owner-Only Directory & File Helpers
// =============================================================================

/// Creates `path` (and missing parent directories) with owner-only permissions
/// (`0o700` on Unix). An existing directory keeps whatever permissions its owner
/// already set.
pub fn make_private_dir(path: &Path) -> io::Result<()> {
    if path.exists() {
        if path.is_dir() {
            return Ok(());
        }
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "path exists and is not a directory",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(path)
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(path)
    }
}

fn open_private_append(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.create(true).append(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

// =============================================================================
// Local-Only JSONL Telemetry Recorder & Reader (telemetry.py)
// =============================================================================

/// A single decoded JSONL telemetry record guaranteed to be a JSON object with a
/// string `"type"` field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetryRecord {
    pub fields: BTreeMap<String, TelemetryValue>,
}

impl TelemetryRecord {
    /// Returns the event `"type"` string.
    pub fn event_type(&self) -> &str {
        self.fields
            .get("type")
            .and_then(TelemetryValue::as_str)
            .unwrap_or("")
    }

    /// Returns the session timestamp `"t"` (seconds) if present and numeric.
    pub fn timestamp(&self) -> Option<f64> {
        self.fields.get("t").and_then(TelemetryValue::as_f64)
    }

    /// Looks up any field by name.
    pub fn get(&self, key: &str) -> Option<&TelemetryValue> {
        self.fields.get(key)
    }

    /// Consumes this record and returns its underlying field map.
    pub fn into_fields(self) -> BTreeMap<String, TelemetryValue> {
        self.fields
    }
}

/// Local-only JSONL recorder for session timings and events.
///
/// One `.jsonl` file per session under `runs_dir`. Nothing ever leaves the
/// machine; typed text and credentials are scrubbed before every write.
pub struct Telemetry {
    clock: SessionClock,
    session_id: String,
    enabled: bool,
    path: Option<PathBuf>,
    file: Option<File>,
    scrubber: TypedTextScrubber,
    extra_secrets: Vec<String>,
}

impl fmt::Debug for Telemetry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Telemetry")
            .field("session_id", &self.session_id)
            .field("enabled", &self.enabled)
            .field("path", &self.path)
            .field("open", &self.file.is_some())
            .finish()
    }
}

impl Telemetry {
    /// Opens a local telemetry recorder under `runs_dir`.
    ///
    /// When `enabled` is `false`, no directory or file is created and [`Self::event`]
    /// is a zero-cost no-op.
    pub fn new(
        runs_dir: impl AsRef<Path>,
        clock: SessionClock,
        session_id: Option<String>,
        enabled: bool,
    ) -> Result<Self, TelemetryError> {
        let session_id = session_id
            .filter(|s| !s.is_empty())
            .unwrap_or_else(generate_session_id);
        let (path, file) = if enabled {
            let dir = runs_dir.as_ref();
            make_private_dir(dir)?;
            let file_path = dir.join(format!("{session_id}.jsonl"));
            let fh = open_private_append(&file_path)?;
            (Some(file_path), Some(fh))
        } else {
            (None, None)
        };
        Ok(Self {
            clock,
            session_id,
            enabled,
            path,
            file,
            scrubber: TypedTextScrubber::new(),
            extra_secrets: Vec::new(),
        })
    }

    /// Creates a disabled (no-op) telemetry recorder that writes nothing to disk.
    pub fn disabled(clock: SessionClock) -> Self {
        Self {
            clock,
            session_id: generate_session_id(),
            enabled: false,
            path: None,
            file: None,
            scrubber: TypedTextScrubber::new(),
            extra_secrets: Vec::new(),
        }
    }

    /// Returns the session identifier.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Returns the path of the active `.jsonl` log, or `None` when disabled.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Returns `true` if telemetry recording was enabled at construction.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Returns `true` if the underlying log file handle is currently open.
    pub fn is_open(&self) -> bool {
        self.file.is_some()
    }

    /// Returns the session clock used to stamp recorded events.
    pub fn clock(&self) -> &SessionClock {
        &self.clock
    }

    /// Remembers a typed value in memory so any occurrence in future events is
    /// replaced with `[typed N chars: <kind>]`.
    pub fn remember_typed(&mut self, value: &str, kind: TypedKind) {
        self.scrubber.remember(value, kind);
    }

    /// Registers an additional secret value to redact from all future events.
    pub fn add_secret(&mut self, secret: impl Into<String>) {
        let s = secret.into();
        if !s.is_empty() {
            self.extra_secrets.push(s);
        }
    }

    /// Appends one scrubbed, redacted JSONL event line and flushes immediately.
    pub fn event(
        &mut self,
        event_type: &str,
        fields: BTreeMap<String, TelemetryValue>,
    ) -> Result<(), TelemetryError> {
        let Some(fh) = self.file.as_mut() else {
            return Ok(());
        };
        let t = (self.clock.now() * 10_000.0).round() / 10_000.0;
        let scrubbed_fields = self.scrubber.scrub_value(&TelemetryValue::Object(fields));
        let mut record = match scrubbed_fields {
            TelemetryValue::Object(m) => m,
            _ => BTreeMap::new(),
        };
        record.insert("t".to_string(), TelemetryValue::from(t));
        record.insert("type".to_string(), TelemetryValue::from(event_type));

        // Backstop: redact credentials across every string and key, keeping valid JSON.
        let safe = redact_value(&TelemetryValue::Object(record), &self.extra_secrets);
        let mut line = safe.to_json_string();
        line.push('\n');
        fh.write_all(line.as_bytes())?;
        fh.flush()?;
        Ok(())
    }

    /// Convenience helper accepting an iterator of `(key, value)` pairs.
    pub fn event_pairs<K, V>(
        &mut self,
        event_type: &str,
        pairs: impl IntoIterator<Item = (K, V)>,
    ) -> Result<(), TelemetryError>
    where
        K: Into<String>,
        V: Into<TelemetryValue>,
    {
        let mut fields = BTreeMap::new();
        for (k, v) in pairs {
            fields.insert(k.into(), v.into());
        }
        self.event(event_type, fields)
    }

    /// Records a `"timing"` event for an [`ActionTiming`] entry.
    pub fn record_timing(&mut self, timing: &ActionTiming) -> Result<(), TelemetryError> {
        self.event("timing", timing.to_fields())
    }

    /// Flushes and closes the underlying log file handle. Safe to call multiple times.
    pub fn close(&mut self) -> Result<(), TelemetryError> {
        if let Some(mut fh) = self.file.take() {
            fh.flush()?;
        }
        Ok(())
    }
}

/// Generates a local session identifier of the form `YYYYMMDD-HHMMSS-<6-hex>`.
pub fn generate_session_id() -> String {
    let now_dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = now_dur.as_secs() as i64;
    let (year, month, day, hour, min, sec) = unix_secs_to_utc_ymd_hms(secs);
    let seq = SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
    let mixed = now_dur.subsec_nanos() as u64
        ^ (std::process::id() as u64).wrapping_mul(0x9E37_79B9)
        ^ seq.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let hex = (mixed ^ (mixed >> 24)) & 0x00FF_FFFF;
    format!("{year:04}{month:02}{day:02}-{hour:02}{min:02}{sec:02}-{hex:06x}")
}

/// Streaming line-by-line JSONL run-log reader returned by [`iter_run`].
pub struct RunReader {
    reader: BufReader<File>,
    lineno: usize,
    buf: Vec<u8>,
    done: bool,
}

impl Iterator for RunReader {
    type Item = Result<TelemetryRecord, RunError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        loop {
            self.buf.clear();
            match self.reader.read_until(b'\n', &mut self.buf) {
                Ok(0) => {
                    self.done = true;
                    return None;
                }
                Ok(_) => {
                    self.lineno += 1;
                    let lineno = self.lineno;
                    let mut slice: &[u8] = &self.buf;
                    // Windows PowerShell may prepend a UTF-8 BOM at byte 0 of the file,
                    // never on subsequent lines or after whitespace.
                    if lineno == 1
                        && let Some(stripped) = slice.strip_prefix(UTF8_BOM)
                    {
                        slice = stripped;
                    }
                    if slice.iter().all(|b| b.is_ascii_whitespace()) {
                        continue;
                    }
                    let unterminated = !slice.ends_with(b"\n");
                    let line = match std::str::from_utf8(slice) {
                        Ok(s) => s,
                        Err(err) => {
                            self.done = true;
                            let incomplete = unterminated && err.error_len().is_none();
                            return Some(Err(RunError::Record(RunRecordError::new(
                                lineno,
                                "invalid UTF-8",
                                incomplete,
                            ))));
                        }
                    };
                    let val = match TelemetryValue::parse_json(line) {
                        Ok(v) => v,
                        Err(_) => {
                            self.done = true;
                            return Some(Err(RunError::Record(RunRecordError::new(
                                lineno,
                                "invalid JSON record",
                                unterminated,
                            ))));
                        }
                    };
                    match val {
                        TelemetryValue::Object(map)
                            if matches!(map.get("type"), Some(TelemetryValue::Str(_))) =>
                        {
                            return Some(Ok(TelemetryRecord { fields: map }));
                        }
                        _ => {
                            self.done = true;
                            return Some(Err(RunError::Record(RunRecordError::new(
                                lineno,
                                "expected an event object with a string type",
                                false,
                            ))));
                        }
                    }
                }
                Err(io_err) => {
                    self.done = true;
                    return Some(Err(RunError::Io(io_err)));
                }
            }
        }
    }
}

/// Opens a JSONL run log for streaming event iteration, identifying an
/// interrupted final write via [`RunRecordError::unterminated`].
///
/// Refuses non-regular files (such as `/dev/zero`, directories, or FIFOs) with
/// `RunRecordError { line: 0, message: "not a regular file", unterminated: false }`
/// rather than blocking or reading forever.
pub fn iter_run(path: impl AsRef<Path>) -> Result<RunReader, RunError> {
    let path = path.as_ref();
    match fs::metadata(path) {
        Ok(meta) => {
            if !meta.is_file() {
                return Err(RunError::Record(RunRecordError::new(
                    0,
                    "not a regular file",
                    false,
                )));
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            return Err(RunError::Io(err));
        }
        Err(err) => {
            return Err(RunError::Io(err));
        }
    }
    let file = File::open(path)?;
    Ok(RunReader {
        reader: BufReader::new(file),
        lineno: 0,
        buf: Vec::new(),
        done: false,
    })
}

/// Reads every record from a JSONL run log strictly, returning an error if any
/// record (including a truncated tail) is malformed.
pub fn read_run(path: impl AsRef<Path>) -> Result<Vec<TelemetryRecord>, RunError> {
    let mut records = Vec::new();
    for item in iter_run(path)? {
        records.push(item?);
    }
    Ok(records)
}

/// Reads all complete records from a JSONL run log, returning an optional
/// trailing [`RunRecordError`] when the final write was interrupted
/// (`unterminated == true`), while still failing hard on non-unterminated
/// corruption or I/O errors.
pub fn read_run_lossy(
    path: impl AsRef<Path>,
) -> Result<(Vec<TelemetryRecord>, Option<RunRecordError>), RunError> {
    let mut records = Vec::new();
    for item in iter_run(path)? {
        match item {
            Ok(rec) => records.push(rec),
            Err(RunError::Record(err)) if err.unterminated => {
                return Ok((records, Some(err)));
            }
            Err(err) => return Err(err),
        }
    }
    Ok((records, None))
}

// =============================================================================
// Local App Readiness Status & Doctor Reporting (app_status.py + InputReadiness)
// =============================================================================

/// macOS `(major, minor)` version pair used to pick the right System Settings
/// page for Accessibility / Device Control fixes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MacVersion {
    pub major: u32,
    pub minor: u32,
}

impl MacVersion {
    /// Creates a new `(major, minor)` version pair.
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }

    /// Parses a dotted macOS version string such as `"27.2.1"` -> `(27, 2)` or
    /// `"14"` -> `(14, 0)`. Returns `None` for empty or non-numeric input.
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        let mut parts = trimmed.split('.');
        let major = parts.next()?.parse::<u32>().ok()?;
        let minor = match parts.next() {
            Some(m) => m.parse::<u32>().ok()?,
            None => 0,
        };
        Some(Self { major, minor })
    }
}

/// Returns `true` on macOS 27.0–27.2 where Accessibility lives under
/// [`DEVICE_CONTROL_PAGE`] instead of `Privacy & Security > Accessibility`.
pub const fn opens_device_control(mac: Option<MacVersion>) -> bool {
    match mac {
        Some(v) => v.major == 27 && v.minor < 3,
        None => false,
    }
}

/// Detects this machine's macOS `(major, minor)` version, or `None` on non-macOS
/// platforms or if detection fails.
pub fn current_mac_version() -> Option<MacVersion> {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("sw_vers")
            .arg("-productVersion")
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let text = std::str::from_utf8(&out.stdout).ok()?;
        MacVersion::parse(text)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Microphone permission state recorded in `readiness.json`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MicrophoneStatus {
    Allowed,
    NotAsked,
    Denied,
    Restricted,
    Other(String),
}

impl MicrophoneStatus {
    /// Parses a wire string from `readiness.json`.
    pub fn from_wire(s: &str) -> Self {
        match s {
            "allowed" => Self::Allowed,
            "not-asked" => Self::NotAsked,
            "denied" => Self::Denied,
            "restricted" => Self::Restricted,
            other => Self::Other(other.to_string()),
        }
    }

    /// Returns the wire string value written to `readiness.json`.
    pub fn as_wire(&self) -> &str {
        match self {
            Self::Allowed => "allowed",
            Self::NotAsked => "not-asked",
            Self::Denied => "denied",
            Self::Restricted => "restricted",
            Self::Other(s) => s.as_str(),
        }
    }

    /// Human-readable status text printed by `doctor`.
    pub fn display_word(&self) -> &str {
        match self {
            Self::Allowed => "ok",
            Self::NotAsked => "not asked yet (asked when you first hold the talk key)",
            Self::Denied => "DENIED",
            Self::Restricted => "restricted",
            Self::Other(s) => s.as_str(),
        }
    }
}

/// Maps a raw `microphone` status string to its human-readable `doctor` text.
pub fn mic_status_word(raw: &str) -> Cow<'_, str> {
    match raw {
        "allowed" => Cow::Borrowed("ok"),
        "not-asked" => Cow::Borrowed("not asked yet (asked when you first hold the talk key)"),
        "denied" => Cow::Borrowed("DENIED"),
        "restricted" => Cow::Borrowed("restricted"),
        other => Cow::Borrowed(other),
    }
}

/// Local readiness snapshot written to `readiness.json` by the app (no keys,
/// no request text, no user paths beyond the app bundle path).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppReadinessStatus {
    pub version: i64,
    pub checked_at: String,
    #[serde(default)]
    pub app_path: Option<String>,
    pub screen_recording: bool,
    #[serde(default)]
    pub screen_frames_seen: bool,
    pub accessibility: bool,
    pub microphone: String,
    #[serde(default)]
    pub model_key: Option<String>,
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub talk_shortcut_problem: Option<String>,
    #[serde(default)]
    pub problems: Vec<String>,
}

impl AppReadinessStatus {
    /// Returns the typed [`MicrophoneStatus`] for this snapshot.
    pub fn microphone_status(&self) -> MicrophoneStatus {
        MicrophoneStatus::from_wire(&self.microphone)
    }

    /// Returns `true` when screen recording is granted or recent frames proved it works.
    pub fn screen_recording_works(&self) -> bool {
        self.screen_recording || self.screen_frames_seen
    }

    /// Converts this snapshot into a [`TelemetryValue`] matching `readiness.json`.
    pub fn to_telemetry_value(&self) -> TelemetryValue {
        let mut map = BTreeMap::new();
        map.insert("version".to_string(), TelemetryValue::Int(self.version));
        map.insert(
            "checked_at".to_string(),
            TelemetryValue::Str(self.checked_at.clone()),
        );
        if let Some(app_path) = &self.app_path {
            map.insert(
                "app_path".to_string(),
                TelemetryValue::Str(app_path.clone()),
            );
        }
        map.insert(
            "screen_recording".to_string(),
            TelemetryValue::Bool(self.screen_recording),
        );
        map.insert(
            "screen_frames_seen".to_string(),
            TelemetryValue::Bool(self.screen_frames_seen),
        );
        map.insert(
            "accessibility".to_string(),
            TelemetryValue::Bool(self.accessibility),
        );
        map.insert(
            "microphone".to_string(),
            TelemetryValue::Str(self.microphone.clone()),
        );
        if let Some(model_key) = &self.model_key {
            map.insert(
                "model_key".to_string(),
                TelemetryValue::Str(model_key.clone()),
            );
        }
        if let Some(provider) = &self.provider {
            map.insert(
                "provider".to_string(),
                TelemetryValue::Str(provider.clone()),
            );
        }
        if let Some(problem) = &self.talk_shortcut_problem {
            map.insert(
                "talk_shortcut_problem".to_string(),
                TelemetryValue::Str(problem.clone()),
            );
        }
        map.insert(
            "problems".to_string(),
            TelemetryValue::Array(
                self.problems
                    .iter()
                    .cloned()
                    .map(TelemetryValue::Str)
                    .collect(),
            ),
        );
        TelemetryValue::Object(map)
    }

    /// Validates and parses an [`AppReadinessStatus`] from a [`TelemetryValue`].
    ///
    /// Returns `None` if the value is not an object, `version != 1`, or any
    /// required field (`checked_at`, `screen_recording`, `accessibility`,
    /// `microphone`) is missing or has the wrong JSON type.
    pub fn from_telemetry_value(val: &TelemetryValue) -> Option<Self> {
        let obj = val.as_object()?;
        if obj.get("version")?.as_i64()? != READINESS_SCHEMA_VERSION {
            return None;
        }
        let checked_at = obj.get("checked_at")?.as_str()?.to_string();
        let screen_recording = obj.get("screen_recording")?.as_bool()?;
        let accessibility = obj.get("accessibility")?.as_bool()?;
        let microphone = obj.get("microphone")?.as_str()?.to_string();

        let screen_frames_seen = obj
            .get("screen_frames_seen")
            .and_then(TelemetryValue::as_bool)
            .unwrap_or(false);
        let app_path = obj
            .get("app_path")
            .and_then(TelemetryValue::as_str)
            .map(ToOwned::to_owned);
        let model_key = obj
            .get("model_key")
            .and_then(TelemetryValue::as_str)
            .map(ToOwned::to_owned);
        let provider = obj
            .get("provider")
            .and_then(TelemetryValue::as_str)
            .map(ToOwned::to_owned);
        let talk_shortcut_problem = obj
            .get("talk_shortcut_problem")
            .and_then(TelemetryValue::as_str)
            .map(ToOwned::to_owned);
        let problems = obj
            .get("problems")
            .and_then(TelemetryValue::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(TelemetryValue::as_str)
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .unwrap_or_default();

        Some(Self {
            version: READINESS_SCHEMA_VERSION,
            checked_at,
            app_path,
            screen_recording,
            screen_frames_seen,
            accessibility,
            microphone,
            model_key,
            provider,
            talk_shortcut_problem,
            problems,
        })
    }
}

/// Returns the default `readiness.json` path under `home` (or the current user's
/// home directory if `home` is `None`).
pub fn status_path(home: Option<&Path>) -> Option<PathBuf> {
    let base = match home {
        Some(h) => h.to_path_buf(),
        None => user_home_dir()?,
    };
    Some(base.join(STATUS_FILE_REL))
}

/// Returns `/Applications/Freefall.app` or `~/Applications/Freefall.app` if
/// present as a directory, else `None`.
pub fn installed_app(home: Option<&Path>) -> Option<PathBuf> {
    let base = match home {
        Some(h) => h.to_path_buf(),
        None => user_home_dir()?,
    };
    let places = [
        Path::new("/Applications/Freefall.app"),
        Path::new("Applications/Freefall.app"),
    ];
    installed_app_in(&base, &places)
}

/// Checks `places` (resolving relative entries against `home`) and returns the
/// first existing directory, else `None`.
pub fn installed_app_in(home: &Path, places: &[&Path]) -> Option<PathBuf> {
    for &place in places {
        let candidate = if place.is_absolute() {
            place.to_path_buf()
        } else {
            home.join(place)
        };
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    None
}

/// Reads and validates `readiness.json`, returning `None` if missing,
/// unreadable, malformed, or an unsupported schema version.
pub fn read_status(path: &Path) -> Option<AppReadinessStatus> {
    let text = fs::read_to_string(path).ok()?;
    let trimmed = text.strip_prefix('\u{FEFF}').unwrap_or(&text);
    let val = TelemetryValue::parse_json(trimmed).ok()?;
    AppReadinessStatus::from_telemetry_value(&val)
}

/// Writes `readiness.json` atomically with owner-only permissions (`0o700` dir
/// and `0o600` file on Unix).
pub fn write_status(status: &AppReadinessStatus, path: &Path) -> Result<(), TelemetryError> {
    if let Some(parent) = path.parent() {
        make_private_dir(parent)?;
    }
    let mut payload = status.to_telemetry_value().to_json_pretty();
    payload.push('\n');

    let seq = SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        ".{}.tmp.{}.{seq}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("readiness"),
        std::process::id()
    );
    let tmp_path = path.with_file_name(tmp_name);
    {
        let mut opts = OpenOptions::new();
        opts.create(true).truncate(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp_path)?;
        file.write_all(payload.as_bytes())?;
        file.flush()?;
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        // On Windows, fs::rename may fail if destination already exists; fall back
        // to removing destination and retrying rename, cleaning up tmp on failure.
        let _ = fs::remove_file(path);
        if let Err(err2) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(TelemetryError::Io(
                if err2.kind() == io::ErrorKind::NotFound {
                    err
                } else {
                    err2
                },
            ));
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

/// Output of [`report_readiness`]: human-readable status lines and actionable fixes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadinessReport {
    pub lines: Vec<String>,
    pub fixes: Vec<String>,
}

/// Formats `doctor` lines and actionable fixes for `Freefall.app`'s own
/// permissions (never confusing them with the terminal's permissions).
pub fn report_readiness(
    status: Option<&AppReadinessStatus>,
    app: Option<&Path>,
    now_unix_secs: Option<f64>,
    mac: Option<MacVersion>,
) -> ReadinessReport {
    let now = now_unix_secs.unwrap_or_else(current_unix_secs);
    let Some(st) = status else {
        let Some(app_path) = app else {
            return ReadinessReport {
                lines: vec![
                    "Freefall.app: not found in /Applications or ~/Applications (CLI only)."
                        .to_string(),
                ],
                fixes: Vec::new(),
            };
        };
        return ReadinessReport {
            lines: vec![format!(
                "Freefall.app at {}: no check recorded yet.",
                app_path.display()
            )],
            fixes: vec![
                "Open Freefall.app once (open -a Freefall) so it records its own permissions, then run freefall doctor again. The permissions listed at the top belong to this terminal, not to Freefall.app."
                    .to_string(),
            ],
        };
    };

    let where_str: Cow<'_, str> = match st.app_path.as_deref().filter(|s| !s.is_empty()) {
        Some(p) => Cow::Borrowed(p),
        None => match app {
            Some(p) => p.to_string_lossy(),
            None => Cow::Borrowed("Freefall.app"),
        },
    };

    let age = format_age(&st.checked_at, now);
    let talk = st
        .talk_shortcut_problem
        .as_deref()
        .filter(|s| !s.is_empty());

    let lines = vec![
        format!("Freefall.app's own permissions (recorded by the app {age}, {where_str}):"),
        format!(
            "  {:<17} {}",
            "Screen Recording",
            if st.screen_recording { "ok" } else { "MISSING" }
        ),
        format!(
            "  {:<17} {}",
            "Accessibility",
            if st.accessibility { "ok" } else { "MISSING" }
        ),
        format!("  {:<17} {}", "Microphone", mic_status_word(&st.microphone)),
        format!(
            "  {:<17} {}",
            "Talk shortcut",
            match talk {
                None => Cow::Borrowed("ok"),
                Some(t) => Cow::Owned(format!("NOT WORKING: {t}")),
            }
        ),
    ];

    let mut fixes = Vec::new();
    let tail = "turn on Freefall (not this terminal), then quit and reopen Freefall.";

    if !st.screen_recording {
        fixes.push(format!(
            "Freefall.app cannot see the screen: Screen Recording is off for Freefall. Open {SETTINGS_PATH} > Screen & System Audio Recording, {tail}"
        ));
    }
    if !st.accessibility {
        let effective_mac = mac.or_else(current_mac_version);
        let page = if opens_device_control(effective_mac) {
            DEVICE_CONTROL_PAGE
        } else {
            "Accessibility (on macOS 27.3 and later: System & App Protection Override)"
        };
        fixes.push(format!(
            "Freefall.app cannot read or use other apps, so no screen is sent and nothing is clicked or typed: Accessibility is off for Freefall. Open {SETTINGS_PATH} > {page}, {tail} Already on? Remove Freefall with - and add this copy with +."
        ));
    }
    if st.microphone == "denied" {
        fixes.push(format!(
            "Freefall.app cannot hear you: the microphone is off for Freefall. Open {SETTINGS_PATH} > Microphone and turn on Freefall, or type your request instead."
        ));
    }
    if let Some(problem) = talk {
        fixes.push(format!(
            "Freefall.app's talk shortcut does not work: {problem} Pick another in Freefall > Settings > Shortcuts."
        ));
    }

    ReadinessReport { lines, fixes }
}

/// Checks `home` for an installed `Freefall.app` and/or `readiness.json`,
/// returning `(report, has_app_or_status)`.
pub fn check_readiness(home: Option<&Path>, now_unix_secs: Option<f64>) -> (ReadinessReport, bool) {
    let app = installed_app(home);
    let status = status_path(home).and_then(|p| read_status(&p));
    let report = report_readiness(status.as_ref(), app.as_deref(), now_unix_secs, None);
    let present = app.is_some() || status.is_some();
    (report, present)
}

/// Formats how long ago `checked_at` (ISO-8601) was relative to `now_unix_secs`.
pub fn format_age(checked_at: &str, now_unix_secs: f64) -> String {
    let Some(then) = parse_iso8601_utc_secs(checked_at) else {
        return "at an unknown time".to_string();
    };
    let delta = now_unix_secs - then;
    let s = if delta.is_finite() && delta > 0.0 {
        delta.trunc() as i64
    } else {
        0
    };
    if s < 90 {
        return "just now".to_string();
    }
    if s < 90 * 60 {
        return format!("{} min ago", round_half_even(s as f64 / 60.0));
    }
    if s < 36 * 3600 {
        return format!("{} h ago", round_half_even(s as f64 / 3600.0));
    }
    format!("{} days ago", round_half_even(s as f64 / 86_400.0))
}

fn round_half_even(x: f64) -> i64 {
    let floor = x.floor();
    let frac = x - floor;
    if frac < 0.5 {
        floor as i64
    } else if frac > 0.5 {
        (floor + 1.0) as i64
    } else {
        let f = floor as i64;
        f + i64::from(f % 2 != 0)
    }
}

// =============================================================================
// Date/Time Helpers (Pure Rust, Zero External Dependencies)
// =============================================================================

/// Parses an ISO-8601 timestamp (`YYYY-MM-DDTHH:MM:SS[.fff](Z|±HH:MM)`) into
/// Unix epoch seconds.
pub fn parse_iso8601_utc_secs(raw: &str) -> Option<f64> {
    let s = raw.trim();
    if !s.is_ascii() || s.len() < 19 {
        return None;
    }
    let bytes = s.as_bytes();
    if bytes[4] != b'-'
        || bytes[7] != b'-'
        || !matches!(bytes[10], b'T' | b't' | b' ')
        || bytes[13] != b':'
        || bytes[16] != b':'
    {
        return None;
    }
    let year: i64 = s[0..4].parse().ok()?;
    let month: u32 = s[5..7].parse().ok()?;
    let day: u32 = s[8..10].parse().ok()?;
    let hour: u32 = s[11..13].parse().ok()?;
    let min: u32 = s[14..16].parse().ok()?;
    let sec: u32 = s[17..19].parse().ok()?;

    if !(1..=12).contains(&month)
        || !(1..=days_in_month(year, month)).contains(&day)
        || hour > 23
        || min > 59
        || sec > 59
    {
        return None;
    }

    let mut rest = &s[19..];
    let mut frac = 0.0f64;
    if let Some(after_dot) = rest.strip_prefix('.') {
        let dlen = after_dot.bytes().take_while(|b| b.is_ascii_digit()).count();
        if dlen == 0 {
            return None;
        }
        frac = rest[..1 + dlen].parse::<f64>().ok()?;
        rest = &after_dot[dlen..];
    }

    let tz_offset_secs: i64 = if rest.is_empty() || rest == "Z" || rest == "z" {
        0
    } else if rest.len() == 6
        && matches!(rest.as_bytes()[0], b'+' | b'-')
        && rest.as_bytes()[3] == b':'
    {
        let sign: i64 = if rest.as_bytes()[0] == b'-' { -1 } else { 1 };
        let tzh: i64 = rest[1..3].parse().ok()?;
        let tzm: i64 = rest[4..6].parse().ok()?;
        if tzh > 23 || tzm > 59 {
            return None;
        }
        sign * (tzh * 3600 + tzm * 60)
    } else {
        return None;
    };

    let days = days_from_civil(year, month, day);
    let secs = days * 86_400 + i64::from(hour) * 3600 + i64::from(min) * 60 + i64::from(sec)
        - tz_offset_secs;
    Some(secs as f64 + frac)
}

/// Formats Unix epoch seconds as an ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn format_iso8601_utc(unix_secs: i64) -> String {
    let (y, m, d, hh, mm, ss) = unix_secs_to_utc_ymd_hms(unix_secs);
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

fn current_unix_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn user_home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("USERPROFILE")
            .or_else(|| std::env::var_os("HOME"))
            .map(PathBuf::from)
    }
    #[cfg(not(windows))]
    {
        std::env::var_os("HOME").map(PathBuf::from)
    }
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Howard Hinnant's civil-to-days algorithm (days since 1970-01-01).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = u64::from(month);
    let d = u64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

/// Howard Hinnant's days-to-civil algorithm converting Unix seconds into UTC fields.
fn unix_secs_to_utc_ymd_hms(unix_secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = unix_secs.div_euclid(86_400);
    let rem = unix_secs.rem_euclid(86_400) as u32;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let year = y + i64::from(m <= 2);
    (year, m, d, hour, min, sec)
}

// =============================================================================
// Display-Width Helpers (for CJK/Emoji-Safe Timing Tables)
// =============================================================================

/// Approximates terminal display column width (combining marks = 0, CJK/wide
/// and emoji = 2, ordinary characters = 1).
pub fn display_width(s: &str) -> usize {
    s.chars().map(char_display_width).sum()
}

fn char_display_width(c: char) -> usize {
    let u = c as u32;
    if u == 0 || (0x0300..=0x036F).contains(&u) || (0xFE00..=0xFE0F).contains(&u) || u == 0x200D {
        return 0;
    }
    if (0x1100..=0x115F).contains(&u)
        || (0x2E80..=0xA4CF).contains(&u)
        || (0xAC00..=0xD7A3).contains(&u)
        || (0xF900..=0xFAFF).contains(&u)
        || (0xFE10..=0xFE19).contains(&u)
        || (0xFE30..=0xFE6F).contains(&u)
        || (0xFF00..=0xFF60).contains(&u)
        || (0xFFE0..=0xFFE6).contains(&u)
        || (0x1F300..=0x1FAFF).contains(&u)
        || (0x20000..=0x3FFFD).contains(&u)
    {
        return 2;
    }
    1
}

fn pad_left(s: &str, width: usize) -> String {
    let w = display_width(s);
    if w >= width {
        s.to_string()
    } else {
        let pad = width - w;
        let mut out = String::with_capacity(s.len() + pad);
        out.push_str(s);
        for _ in 0..pad {
            out.push(' ');
        }
        out
    }
}

fn pad_right(s: &str, width: usize) -> String {
    let w = display_width(s);
    if w >= width {
        s.to_string()
    } else {
        let pad = width - w;
        let mut out = String::with_capacity(s.len() + pad);
        for _ in 0..pad {
            out.push(' ');
        }
        out.push_str(s);
        out
    }
}

fn truncate_display(s: &str, max_width: usize) -> String {
    if display_width(s) <= max_width {
        return s.to_string();
    }
    let ellipsis = "...";
    let target = max_width.saturating_sub(ellipsis.len());
    let mut out = String::new();
    let mut used = 0;
    for ch in s.chars() {
        let cw = char_display_width(ch);
        if used + cw > target {
            break;
        }
        out.push(ch);
        used += cw;
    }
    out.push_str(ellipsis);
    out
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_NOW: f64 = 1_800_000_000.0; // 2027-01-15T08:00:00Z

    fn temp_dir(label: &str) -> PathBuf {
        let seq = SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "skystrike_ff_telemetry_{label}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    fn sample_status() -> AppReadinessStatus {
        AppReadinessStatus {
            version: 1,
            checked_at: "2027-01-15T07:57:00Z".to_string(),
            app_path: Some("/Applications/Freefall.app".to_string()),
            screen_recording: true,
            screen_frames_seen: false,
            accessibility: true,
            microphone: "allowed".to_string(),
            model_key: Some("saved".to_string()),
            provider: Some("OpenAI".to_string()),
            talk_shortcut_problem: None,
            problems: Vec::new(),
        }
    }

    // -------------------------------------------------------------------------
    // JSON Value Round-Trip Tests
    // -------------------------------------------------------------------------

    #[test]
    fn json_roundtrip_handles_escapes_unicode_and_numbers() {
        let mut obj = BTreeMap::new();
        obj.insert("type".to_string(), TelemetryValue::from("session"));
        obj.insert("t".to_string(), TelemetryValue::from(1.2345));
        obj.insert("count".to_string(), TelemetryValue::from(42i64));
        obj.insert("ok".to_string(), TelemetryValue::from(true));
        obj.insert("none".to_string(), TelemetryValue::Null);
        obj.insert(
            "text".to_string(),
            TelemetryValue::from("café\u{FEFF} \"hi\" \\\n\t😀"),
        );
        obj.insert(
            "list".to_string(),
            TelemetryValue::Array(vec![TelemetryValue::from(1), TelemetryValue::from("two")]),
        );
        let val = TelemetryValue::Object(obj);
        let encoded = val.to_json_string();
        let parsed = TelemetryValue::parse_json(&encoded).expect("valid JSON");
        assert_eq!(parsed, val);

        // Surrogate pair decoding (\uD83D\uDE00 == 😀)
        let surr = TelemetryValue::parse_json(r#"{"emoji":"\uD83D\uDE00"}"#).unwrap();
        assert_eq!(
            surr.get("emoji").and_then(TelemetryValue::as_str),
            Some("😀")
        );
    }

    #[test]
    fn json_parser_rejects_invalid_inputs() {
        for bad in [
            "",
            "{",
            r#"{"a": 1,}"#,
            r#"{"a": 01}"#,
            "\"unterminated",
            "\"raw\nnewline\"",
            r#"{"a": "\uD800"}"#,
            r#"{"a": "\uDC00"}"#,
            r#"{"a": 1} trailing"#,
        ] {
            assert!(
                TelemetryValue::parse_json(bad).is_err(),
                "expected error for {bad:?}"
            );
        }
    }

    // -------------------------------------------------------------------------
    // Typed-Text Scrubber & Credential Redactor Tests
    // -------------------------------------------------------------------------

    #[test]
    fn typed_text_scrubber_scrubs_quoted_bare_and_card_numbers() {
        let mut s = TypedTextScrubber::new();
        assert_eq!(s.scrub(r#"type "hunter2""#), "type [typed 7 chars: text]");
        assert_eq!(
            s.scrub(r#"type #3 "hunter2" (ok)"#),
            "type #3 [typed 7 chars: text] (ok)"
        );
        assert_eq!(
            s.scrub("write: \u{201C}smart quotes\u{201D}"),
            "write [typed 12 chars: text]"
        );
        assert_eq!(
            s.scrub(r#"cmd 1.2  type "unterminated"#),
            "cmd 1.2  type [typed 12 chars: text]"
        );
        assert_eq!(
            s.scrub(r#"type "4111 1111 1111 1111""#),
            "type [typed 19 chars: card number]"
        );
        assert_eq!(
            s.scrub(r#"type "4111 1111 1111 1112""#),
            "type [typed 19 chars: text]"
        );
        assert_eq!(s.scrub("press cmd+t"), "press cmd+t");
        assert_eq!(
            s.scrub("type [typed 7 chars: text]"),
            "type [typed 7 chars: text]"
        );

        // Bare unquoted command lines
        assert_eq!(s.scrub("type hunter2x"), "type [typed 8 chars: text]");
        assert_eq!(s.scrub("type: hunter2x"), "type [typed 8 chars: text]");
        assert_eq!(s.scrub("type #3 hunter2x"), "type #3 [typed 8 chars: text]");
        assert_eq!(
            s.scrub("confirm: type hunter2x"),
            "confirm: type [typed 8 chars: text]"
        );
        assert_eq!(
            s.scrub("cmd 1.2  type ok"),
            "cmd 1.2  type [typed 2 chars: text]"
        );
        assert_eq!(s.scrub("- write hi"), "- write [typed 2 chars: text]");

        // Prose stays untouched
        for kept in [
            "Type the query into the box",
            "the type of field is unknown",
            "type [typed 7 chars: text]",
        ] {
            assert_eq!(s.scrub(kept), kept);
        }

        // Remembered values and kind monotonicity
        let pw = "Tr0ub4dor&3-horse";
        s.remember(pw, TypedKind::Password);
        s.remember(pw, TypedKind::Text); // weaker kind must not downgrade
        let out = s.scrub(&format!("done: signed in with {pw}, then {pw}!"));
        assert!(!out.contains(pw));
        assert_eq!(out.matches("[typed 17 chars: password]").count(), 2);

        // Short values: word-boundary only for <6 chars; ignored outside type lines for <3 chars
        s.remember("done", TypedKind::Text);
        s.remember("ok", TypedKind::Text);
        assert_eq!(s.scrub("undone, done."), "undone, [typed 4 chars: text].");
        assert_eq!(s.scrub("ok then"), "ok then");
        assert_eq!(s.scrub(r#"type "ok""#), "type [typed 2 chars: text]");
    }

    #[test]
    fn credential_redactor_scrubs_tokens_urls_headers_queries_and_cuts() {
        let extra = vec!["mySuperSecretKey987654321".to_string()];
        assert_eq!(
            redact_str("Authorization: Bearer sk-proj-abcdef1234567890", &[]),
            "Authorization: Bearer [redacted]"
        );
        assert_eq!(
            redact_str("Authorization: Token tok_abcdef123456", &[]),
            "Authorization: Token [redacted]"
        );
        assert_eq!(
            redact_str("Authorization: CustomScheme opaqueSecretValue", &[]),
            "Authorization: [redacted]"
        );
        assert_eq!(
            redact_str("https://alice:hunter2@proxy.local:8443/v1", &[]),
            "https://[redacted]@proxy.local:8443/v1"
        );
        assert_eq!(
            redact_str("GET https://api.example.com/v1?key=secret123456&ok=1", &[]),
            "GET https://api.example.com/v1?key=[redacted]&ok=1"
        );
        assert_eq!(
            redact_str("x-api-key: topsecret9999", &[]),
            "x-api-key: [redacted]"
        );
        assert_eq!(
            redact_str("token sk-ant-api03-1234567890abcdef leaked", &[]),
            "token [redacted] leaked"
        );
        assert_eq!(
            redact_str("AIzaSyA1234567890abcdefghij1234567890", &[]),
            "[redacted]"
        );
        assert_eq!(
            redact_str("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.sig12345", &[]),
            "[redacted]"
        );
        // Case-insensitive configured secret + cut prefix
        assert_eq!(
            redact_str("echoed mysupersecretkey987654321!", &extra),
            "echoed [redacted]!"
        );
        assert_eq!(
            redact_str("truncated mySuperSecretKey...", &extra),
            "truncated [redacted]..."
        );
    }

    // -------------------------------------------------------------------------
    // Telemetry Recorder & Run Reader Tests
    // -------------------------------------------------------------------------

    #[test]
    fn telemetry_records_scrubbed_redacted_jsonl_and_reads_back() {
        let dir = temp_dir("recorder");
        let runs_dir = dir.join("runs");
        let clock = SessionClock::new();
        let mut tele = Telemetry::new(
            &runs_dir,
            clock,
            Some("20261222-101010-abcdef".into()),
            true,
        )
        .expect("open telemetry");
        let pw = "Tr0ub4dor&3-horse";
        let card = "4111 1111 1111 1111";
        let secret = "sk-live-9999888877776666";
        tele.remember_typed(pw, TypedKind::Password);
        tele.add_secret("customSecretToken12345");

        let mut fields = BTreeMap::new();
        fields.insert(
            "text".to_string(),
            TelemetryValue::from(format!("type \"{card}\"\nBearer {secret}")),
        );
        fields.insert(
            "nested".to_string(),
            TelemetryValue::Array(vec![
                TelemetryValue::from(pw),
                TelemetryValue::from("customSecretToken12345"),
            ]),
        );
        tele.event("turn_done", fields).expect("write event");

        let mut timing = ActionTiming::new(1, 1, r#"say "hello""#);
        timing.frame_t = Some(0.0);
        timing.request_t = Some(0.05);
        timing.headers_t = Some(0.15);
        timing.line_start_t = Some(0.25);
        timing.line_done_t = Some(0.30);
        timing.dispatched_t = Some(0.40);
        tele.record_timing(&timing).expect("write timing");
        tele.close().expect("close telemetry");

        let log_path = tele.path().expect("log path").to_path_buf();
        let raw = fs::read_to_string(&log_path).expect("read raw log");
        assert!(!raw.contains(pw));
        assert!(!raw.contains(card));
        assert!(!raw.contains(secret));
        assert!(!raw.contains("customSecretToken12345"));

        let records = read_run(&log_path).expect("read_run");
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].event_type(), "turn_done");
        let text = records[0]
            .get("text")
            .and_then(TelemetryValue::as_str)
            .unwrap();
        assert!(text.contains("[typed 19 chars: card number]"));
        assert!(text.contains("[redacted]"));
        assert_eq!(records[1].event_type(), "timing");
        assert_eq!(
            records[1]
                .get("clocks")
                .and_then(|c| c.get("total"))
                .and_then(TelemetryValue::as_f64),
            Some(400.0)
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn telemetry_disabled_writes_nothing() {
        let dir = temp_dir("disabled");
        let runs_dir = dir.join("runs_disabled");
        let mut tele = Telemetry::new(&runs_dir, SessionClock::new(), None, false).unwrap();
        assert!(!tele.is_enabled());
        assert!(!tele.is_open());
        assert!(tele.path().is_none());
        tele.event_pairs("session", [("provider", "fake:demo")])
            .unwrap();
        tele.close().unwrap();
        assert!(!runs_dir.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn replay_handles_bom_only_at_byte_zero_and_preserves_inner_bom() {
        let dir = temp_dir("bom");
        let path = dir.join("resaved.jsonl");
        let log = "{\"type\":\"session\",\"provider\":\"fake:demo\"}\r\n{\"type\":\"run_done\",\"t\":1,\"status\":\"done\",\"summary\":\"caf\u{00E9}\u{FEFF}!\"}";

        for prefix in [b"".as_slice(), UTF8_BOM] {
            let mut bytes = Vec::from(prefix);
            bytes.extend_from_slice(log.as_bytes());
            fs::write(&path, &bytes).unwrap();
            let recs = read_run(&path).expect("valid run");
            assert_eq!(recs.len(), 2);
            assert_eq!(
                recs[1].get("summary").and_then(TelemetryValue::as_str),
                Some("café\u{FEFF}!")
            );
        }

        // BOM anywhere except byte 0 must fail at the exact line.
        for (prefix, expected_line) in [
            (UTF8_BOM, 1usize),
            (b" ".as_slice(), 1),
            (b"\n".as_slice(), 2),
        ] {
            let mut bytes = Vec::from(prefix);
            bytes.extend_from_slice(UTF8_BOM);
            bytes.extend_from_slice(b"{\"type\":\"session\"}\n");
            fs::write(&path, &bytes).unwrap();
            let err = read_run(&path).unwrap_err();
            match err {
                RunError::Record(rec_err) => {
                    assert_eq!(rec_err.line, expected_line);
                    assert_eq!(rec_err.message, "invalid JSON record");
                }
                other => panic!("unexpected error: {other:?}"),
            }
        }

        // BOM before blank line preserves partial UTF-8 tail diagnostic on line 3.
        let mut partial = Vec::from(UTF8_BOM);
        partial.extend_from_slice(
            b"\r\n{\"type\":\"session\",\"provider\":\"fake:demo\"}\r\n{\"type\":\"\xe2\x82",
        );
        fs::write(&path, &partial).unwrap();
        let (recs, tail_err) = read_run_lossy(&path).expect("lossy read");
        assert_eq!(recs.len(), 1);
        let tail = tail_err.expect("expected unterminated tail error");
        assert_eq!(tail.line, 3);
        assert_eq!(tail.message, "invalid UTF-8");
        assert!(tail.unterminated);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn replay_distinguishes_interrupted_tail_from_corruption() {
        let dir = temp_dir("tails");
        let path = dir.join("log.jsonl");
        let head = b"{\"t\":0,\"type\":\"session\",\"provider\":\"fake:offline\"}\n";

        // Interrupted final writes (unterminated == true)
        for (tail, expected_msg) in [
            (
                b"{\"type\":\"run_done\",\"summary\":\"trunc".as_slice(),
                "invalid JSON record",
            ),
            (
                b"{\"type\":\"run_done\",\"summary\":\"\xe2\x82".as_slice(),
                "invalid UTF-8",
            ),
        ] {
            let mut data = Vec::from(head.as_slice());
            data.extend_from_slice(tail);
            fs::write(&path, &data).unwrap();
            let (recs, err) = read_run_lossy(&path).expect("lossy ok");
            assert_eq!(recs.len(), 1);
            let e = err.expect("tail error");
            assert_eq!(e.line, 2);
            assert_eq!(e.message, expected_msg);
            assert!(e.unterminated);
            // Strict read_run still fails.
            assert!(read_run(&path).is_err());
        }

        // Malformed non-interrupted records (unterminated == false)
        for bad_tail in [
            b"{\"type\":\"run_done\"\n".as_slice(),
            b"[\"not an event\"]\n".as_slice(),
            b"{\"type\":\"unclosed\"\n{\"type\":\"session\"}\n".as_slice(),
            b"{\"type\":\"run_done\",\"summary\":\"\xe2\x82\n".as_slice(),
            b"\xff".as_slice(),
        ] {
            let mut data = Vec::from(head.as_slice());
            data.extend_from_slice(bad_tail);
            fs::write(&path, &data).unwrap();
            let err = read_run_lossy(&path).unwrap_err();
            match err {
                RunError::Record(rec_err) => {
                    assert_eq!(rec_err.line, 2);
                    assert!(
                        !rec_err.unterminated,
                        "should not be unterminated for {bad_tail:?}"
                    );
                }
                other => panic!("expected record error, got {other:?}"),
            }
        }

        // Valid final record without trailing newline succeeds.
        fs::write(
            &path,
            r#"{"t":1,"type":"run_done","status":"done","summary":"complete"}"#,
        )
        .unwrap();
        let recs = read_run(&path).expect("valid no-newline record");
        assert_eq!(recs.len(), 1);
        assert_eq!(
            recs[0].get("summary").and_then(TelemetryValue::as_str),
            Some("complete")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn iter_run_refuses_directory_and_reports_missing_file() {
        let dir = temp_dir("non_regular");
        match iter_run(&dir) {
            Err(RunError::Record(e)) => {
                assert_eq!(e.line, 0);
                assert_eq!(e.message, "not a regular file");
                assert!(!e.unterminated);
            }
            Ok(_) => panic!("directory must be refused"),
            Err(other) => panic!("unexpected error: {other:?}"),
        }

        let missing = dir.join("missing.jsonl");
        match iter_run(&missing) {
            Err(RunError::Io(e)) => assert_eq!(e.kind(), io::ErrorKind::NotFound),
            Ok(_) => panic!("missing file must fail"),
            Err(other) => panic!("unexpected error: {other:?}"),
        }

        let _ = fs::remove_dir_all(&dir);
    }

    // -------------------------------------------------------------------------
    // ActionTiming & Display-Width Alignment Tests
    // -------------------------------------------------------------------------

    #[test]
    fn action_timing_clocks_and_wide_table_alignment() {
        let mut t1 = ActionTiming::new(1, 1, "click 10 10");
        t1.frame_t = Some(0.0);
        t1.request_t = Some(0.1);
        t1.headers_t = Some(0.2);
        t1.line_start_t = Some(0.3);
        t1.line_done_t = Some(0.4);
        t1.dispatched_t = Some(0.5);
        t1.app_response_t = Some(0.6);
        t1.feedback_t = Some(0.7);

        let mut t2 = t1.clone();
        t2.command = "点击 发送 按钮".to_string();

        let mut t3 = t1.clone();
        t3.command = "click ".to_string() + &"点击发送按钮".repeat(4);

        let c = t1.clocks();
        assert_eq!(c.observation, Some(100.0));
        assert_eq!(c.transport, Some(100.0));
        assert_eq!(c.inference, Some(100.0));
        assert_eq!(c.line, Some(100.0));
        assert_eq!(c.dispatch, Some(100.0));
        assert_eq!(c.app_response, Some(100.0));
        assert_eq!(c.feedback, Some(100.0));
        assert_eq!(c.total, Some(500.0));
        assert_eq!(
            t1.format_line(),
            "obs=100 net=100 inf=100 line=100 disp=100 app=100 fb=100 total=500 ms"
        );

        let table = timing_table(&[t1, t2, t3]);
        let widths: BTreeSet<usize> = table.lines().map(display_width).collect();
        assert_eq!(widths.len(), 1, "misaligned table:\n{table}");
    }

    // -------------------------------------------------------------------------
    // App Readiness Status & Doctor Reporting Tests (app_status.py)
    // -------------------------------------------------------------------------

    #[test]
    fn readiness_all_allowed_reports_ok_and_no_fix() {
        let st = sample_status();
        let rep = report_readiness(Some(&st), None, Some(TEST_NOW), None);
        assert!(rep.fixes.is_empty());
        assert!(rep.lines[0].contains("recorded by the app 3 min ago, /Applications/Freefall.app"));
        let sr_ok = rep
            .lines
            .iter()
            .any(|l| l.contains("Screen Recording") && l.ends_with("ok"));
        let talk_ok = rep
            .lines
            .iter()
            .any(|l| l.contains("Talk shortcut") && l.ends_with("ok"));
        assert!(sr_ok);
        assert!(talk_ok);
    }

    #[test]
    fn readiness_missing_grants_name_freefall_not_terminal_and_respect_mac_version() {
        let mut st = sample_status();
        st.screen_recording = false;
        st.accessibility = false;
        st.microphone = "denied".to_string();

        // macOS 27.3+
        let rep = report_readiness(
            Some(&st),
            None,
            Some(TEST_NOW),
            Some(MacVersion::new(27, 3)),
        );
        assert_eq!(rep.fixes.len(), 3);
        let text = rep.fixes.join("\n");
        assert!(text.contains("Screen Recording is off for Freefall"));
        assert!(text.contains("Accessibility is off for Freefall"));
        assert!(text.contains("System & App Protection Override"));
        assert!(!text.contains("Device Control"));
        assert!(text.contains("the microphone is off for Freefall"));
        assert_eq!(
            text.matches("turn on Freefall (not this terminal)").count(),
            2
        );
        let lines_text = rep.lines.join("\n");
        assert!(lines_text.contains("MISSING"));
        assert!(lines_text.contains("DENIED"));

        // macOS 27.0 and 27.2 -> Device Control and Data Access
        for minor in [0u32, 2] {
            let mut st_ax = sample_status();
            st_ax.accessibility = false;
            let rep27 = report_readiness(
                Some(&st_ax),
                None,
                Some(TEST_NOW),
                Some(MacVersion::new(27, minor)),
            );
            assert_eq!(
                rep27.fixes,
                vec![
                    "Freefall.app cannot read or use other apps, so no screen is sent and nothing is clicked or typed: Accessibility is off for Freefall. Open System Settings > Privacy & Security > Device Control and Data Access, turn on Freefall (not this terminal), then quit and reopen Freefall. Already on? Remove Freefall with - and add this copy with +."
                ]
            );
        }
    }

    #[test]
    fn readiness_talk_shortcut_and_not_asked_mic() {
        let mut st = sample_status();
        st.talk_shortcut_problem = Some("⌥Space is already used by another app.".to_string());
        let rep = report_readiness(Some(&st), None, Some(TEST_NOW), None);
        assert_eq!(
            rep.fixes,
            vec![
                "Freefall.app's talk shortcut does not work: ⌥Space is already used by another app. Pick another in Freefall > Settings > Shortcuts."
            ]
        );

        let mut st2 = sample_status();
        st2.microphone = "not-asked".to_string();
        let rep2 = report_readiness(Some(&st2), None, Some(TEST_NOW), None);
        assert!(rep2.fixes.is_empty());
        assert!(rep2.lines.iter().any(|l| l.contains("not asked yet")));
    }

    #[test]
    fn readiness_installed_app_and_cli_only_modes() {
        let dir = temp_dir("app_places");
        let nowhere = dir.join("nowhere/Freefall.app");
        let rel = Path::new("Applications/Freefall.app");
        assert!(installed_app_in(&dir, &[nowhere.as_path(), rel]).is_none());

        let app_dir = dir.join(rel);
        fs::create_dir_all(&app_dir).unwrap();
        assert_eq!(
            installed_app_in(&dir, &[nowhere.as_path(), rel]),
            Some(app_dir.clone())
        );

        let rep = report_readiness(None, Some(&app_dir), Some(TEST_NOW), None);
        assert!(rep.lines[0].contains("no check recorded yet"));
        assert!(rep.fixes[0].contains("open -a Freefall"));
        assert!(rep.fixes[0].contains("belong to this terminal, not to Freefall.app"));

        let cli_only = report_readiness(None, None, Some(TEST_NOW), None);
        assert!(cli_only.fixes.is_empty());
        assert!(cli_only.lines[0].contains("CLI only"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn readiness_read_write_roundtrip_and_invalid_files_ignored() {
        let dir = temp_dir("readiness_io");
        let spath = status_path(Some(&dir)).expect("status path");
        let mut st = sample_status();
        st.screen_recording = false;
        write_status(&st, &spath).expect("write readiness.json");

        let loaded = read_status(&spath).expect("read readiness.json");
        assert_eq!(loaded, st);

        let (rep, has_app) = check_readiness(Some(&dir), Some(TEST_NOW));
        assert!(has_app);
        assert_eq!(rep.fixes.len(), 1);
        assert!(rep.fixes[0].contains("Screen Recording"));

        for bad in [
            "not json",
            "[1]",
            r#"{"version":2,"checked_at":"2027-01-15T07:57:00Z","screen_recording":true,"accessibility":true,"microphone":"allowed"}"#,
            r#"{"version":1,"checked_at":"2027-01-15T07:57:00Z","screen_recording":true,"accessibility":"yes","microphone":"allowed"}"#,
        ] {
            fs::write(&spath, bad).unwrap();
            assert!(read_status(&spath).is_none(), "should reject {bad}");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn iso8601_and_age_wording_and_mac_version_parsing() {
        assert_eq!(
            format_age("2027-01-15T08:00:00Z", TEST_NOW + 30.0),
            "just now"
        );
        assert_eq!(
            format_age("2027-01-15T08:00:00Z", TEST_NOW + 3.0 * 3600.0),
            "3 h ago"
        );
        assert_eq!(
            format_age("2027-01-15T08:00:00Z", TEST_NOW + 3.0 * 86_400.0),
            "3 days ago"
        );
        assert_eq!(
            format_age("not-a-timestamp", TEST_NOW),
            "at an unknown time"
        );
        assert_eq!(format_age("2027年01月15日", TEST_NOW), "at an unknown time");
        assert_eq!(format_iso8601_utc(1_800_000_000), "2027-01-15T08:00:00Z");
        assert_eq!(
            parse_iso8601_utc_secs("2027-01-15T08:00:00Z"),
            Some(1_800_000_000.0)
        );
        assert_eq!(
            parse_iso8601_utc_secs("2027-01-15T10:00:00+02:00"),
            Some(1_800_000_000.0)
        );

        assert_eq!(MacVersion::parse("27.2.1"), Some(MacVersion::new(27, 2)));
        assert_eq!(MacVersion::parse("14"), Some(MacVersion::new(14, 0)));
        assert_eq!(MacVersion::parse(""), None);
        assert!(opens_device_control(Some(MacVersion::new(27, 0))));
        assert!(opens_device_control(Some(MacVersion::new(27, 2))));
        assert!(!opens_device_control(Some(MacVersion::new(27, 3))));
        assert!(!opens_device_control(Some(MacVersion::new(26, 6))));
        assert!(!opens_device_control(None));
    }
}
