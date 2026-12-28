//! Clean-room pure-Rust port of Freefall's e2e simulator stack:
//! - `scripts/e2e/sim.py` (`SimWorld`, filesystem/notes/mail/calendar/defaults/apps/helpers)
//! - `scripts/e2e/simui.py` (`ElementIds`, test-site HTML parser, element table, UI input dispatch)
//! - `scripts/e2e/scripted.py` (oracle-to-planner reply generator & `e2e:` base64 JSON codec)
//!
//! Zero external crates beyond `skystrike-core`'s existing dependencies (`serde`, `thiserror`).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::{self, Write as _};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use thiserror::Error;

// ---------------------------------------------------------------------------
// Constants (matching vocab.py, sim.py, simui.py, scripted.py)
// ---------------------------------------------------------------------------

/// Default mail mailboxes seeded into every [`SimWorld`].
pub const MAILBOXES: &[&str] = &["E2E Inbox", "Archive", "Receipts"];

/// System Settings sidebar panes shown by the simulated app.
pub const SETTINGS_PANES: &[&str] = &[
    "Appearance",
    "Control Center",
    "Desktop & Dock",
    "Displays",
    "Wallpaper",
    "Screen Saver",
];

/// Applications recognized by the e2e vocabulary.
pub const APPS: &[&str] = &[
    "Mail",
    "Safari",
    "Finder",
    "Notes",
    "System Settings",
    "Calendar",
    "Code editor",
    "TextEdit",
    "Terminal",
];

/// Logical name for the code editor in e2e cases.
pub const EDITOR: &str = "Code editor";

/// Concrete display/app name for [`EDITOR`].
pub const EDITOR_APP: &str = "Visual Studio Code";

/// Scheme prefix for System Settings pane deep-links.
pub const SETTINGS_URL: &str = "x-apple.systempreferences:";

/// Base URL of the local e2e test site served in the VM.
pub const SITE_URL: &str = "http://127.0.0.1:8080";

/// Known System Settings pane IDs mapped to window titles.
pub const SETTINGS_PANE_TITLES: &[(&str, &str)] =
    &[("com.apple.Wallpaper-Settings.extension", "Wallpaper")];

/// Well-known home folders opened by name via [`SimWorld::open_text`].
pub const HOME_FOLDERS: &[(&str, &str)] = &[
    ("desktop", "~/Desktop"),
    ("documents", "~/Documents"),
    ("downloads", "~/Downloads"),
    ("pictures", "~/Pictures"),
    ("music", "~/Music"),
    ("movies", "~/Movies"),
    ("public", "~/Public"),
    ("home", "~"),
];

/// Simulated screen geometry and table layout constants (`simui.py`).
pub const SCREEN_W: i32 = 1280;
pub const SCREEN_H: i32 = 800;
pub const ROW_H: i32 = 26;
pub const TOP: i32 = 70;
pub const LEFT: i32 = 520;
pub const COL_W: i32 = 360;
pub const ROWS_PER_COL: usize = 28;
pub const MAX_TABLE_ELEMENTS: usize = 56;

/// Prefix for magic scripted planner steps (`scripted.py`).
pub const SCRIPTED_MARK: &str = "e2e:";

/// Maximum duration of a single `wait <ms>` line emitted by the scripted planner.
pub const MAX_WAIT_MS: u64 = 10_000;

/// Resolves the display/bundle name of a logical app name.
#[must_use]
pub fn app_name(app: &str) -> &str {
    if app == EDITOR { EDITOR_APP } else { app }
}

/// Maps a System Settings pane identifier to its simulated window title.
#[must_use]
pub fn settings_pane_title(pane: &str) -> &str {
    SETTINGS_PANE_TITLES
        .iter()
        .find(|(k, _)| *k == pane)
        .map(|(_, v)| *v)
        .unwrap_or(pane)
}

/// Returns the default app used to open a file with the given extension.
#[must_use]
pub fn default_app_for_ext(ext: &str) -> &'static str {
    match ext {
        ".py" | ".json" | ".md" | ".css" => EDITOR,
        ".html" => "Safari",
        _ => "TextEdit",
    }
}

/// Validates and normalizes a `~`-rooted relative path (`vocab._rel`).
pub fn validate_home_rel(path: &str) -> Result<String, SimError> {
    if path != "~" && !path.starts_with("~/") {
        return Err(SimError::CaseError(format!(
            "path must start with ~/: {path:?}"
        )));
    }
    let rel = if path == "~" { "" } else { &path[2..] };
    let mut out = String::with_capacity(rel.len());
    for part in rel.split('/') {
        if part.is_empty() {
            continue;
        }
        if part == "." || part == ".." {
            return Err(SimError::CaseError(format!(
                "path may not contain . or ..: {path:?}"
            )));
        }
        if !out.is_empty() {
            out.push('/');
        }
        out.push_str(part);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Errors produced by [`SimWorld`], UI simulation, and scripted plan encoding.
#[derive(Debug, Error)]
pub enum SimError {
    /// Validation or missing-entity error matching Freefall's `vocab.CaseError`.
    #[error("{0}")]
    CaseError(String),
    /// Filesystem I/O failure inside the simulated home directory.
    #[error("sim io error: {0}")]
    Io(#[from] std::io::Error),
    /// Invalid JSON or base64 payload encountered while decoding a step.
    #[error("codec error: {0}")]
    Codec(String),
}

// ---------------------------------------------------------------------------
// Pure-Rust calendar date (matching datetime.date + timedelta ISO formatting)
// ---------------------------------------------------------------------------

/// Lightweight proleptic Gregorian date used for simulated Calendar events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SimDate {
    pub year: i32,
    pub month: u8,
    pub day: u8,
}

impl SimDate {
    /// Default deterministic date when none is supplied.
    pub const DEFAULT: Self = Self {
        year: 2027,
        month: 1,
        day: 4,
    };

    /// Constructs a new date.
    #[must_use]
    pub const fn new(year: i32, month: u8, day: u8) -> Self {
        Self { year, month, day }
    }

    /// Returns a new date offset by `days` days (positive or negative).
    #[must_use]
    pub fn add_days(self, days: i64) -> Self {
        let z = self.days_from_civil() + days;
        Self::civil_from_days(z)
    }

    /// Formats the date as `YYYY-MM-DD`.
    #[must_use]
    pub fn to_iso(self) -> String {
        format!("{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }

    // Howard Hinnant's civil-date conversion (days since 1970-01-01).
    fn days_from_civil(self) -> i64 {
        let y = i64::from(self.year) - i64::from(self.month <= 2);
        let era = if y >= 0 { y } else { y - 399 } / 400;
        let yoe = y - era * 400;
        let m = i64::from(self.month);
        let d = i64::from(self.day);
        let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        era * 146_097 + doe - 719_468
    }

    fn civil_from_days(days: i64) -> Self {
        let z = days + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = z - era * 146_097;
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = mp + if mp < 10 { 3 } else { -9 };
        let year = y + i64::from(m <= 2);
        Self {
            year: year as i32,
            month: m as u8,
            day: d as u8,
        }
    }
}

impl Default for SimDate {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl fmt::Display for SimDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

// ---------------------------------------------------------------------------
// Minimal pure-Rust JSON value + canonical sorted-key serializer/parser
// ---------------------------------------------------------------------------

/// Minimal JSON AST supporting canonical sorted-key encoding for `scripted.py`
/// step payloads without depending on `serde_json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Returns this value as a string slice, if it is [`JsonValue::Str`].
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns this value as a bool, if it is [`JsonValue::Bool`].
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns this value as an `i64` if integral (or exact float).
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            Self::Float(f) if f.is_finite() => Some(*f as i64),
            _ => None,
        }
    }

    /// Returns this value as an `f64` if numeric or parseable from string.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(i) => Some(*i as f64),
            Self::Float(f) => Some(*f),
            Self::Str(s) => s.parse::<f64>().ok(),
            _ => None,
        }
    }

    /// Returns this value as a JSON object map, if it is [`JsonValue::Object`].
    #[must_use]
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Returns this value as a JSON array slice, if it is [`JsonValue::Array`].
    #[must_use]
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    /// Formats the value as canonical Python-style `json.dumps(..., sort_keys=True)`.
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(i) => {
                let _ = write!(out, "{i}");
            }
            Self::Float(f) => {
                if !f.is_finite() {
                    out.push_str("null");
                } else {
                    let start = out.len();
                    let _ = write!(out, "{f}");
                    if !out[start..].contains(['.', 'e', 'E']) {
                        out.push_str(".0");
                    }
                }
            }
            Self::Str(s) => write_json_string(s, out),
            Self::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write_json_string(k, out);
                    out.push_str(": ");
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }

    /// Parses a JSON string into a [`JsonValue`].
    pub fn parse(input: &str) -> Result<Self, SimError> {
        let mut parser = JsonParser::new(input);
        let value = parser.parse_value()?;
        parser.skip_ws();
        if !parser.is_eof() {
            return Err(SimError::Codec(format!(
                "trailing JSON data at byte {}",
                parser.pos
            )));
        }
        Ok(value)
    }

    /// Helper for constructing a single-key step object `{ name: params }`.
    #[must_use]
    pub fn step(name: &str, params: BTreeMap<String, JsonValue>) -> Self {
        let mut root = BTreeMap::new();
        root.insert(name.to_string(), Self::Object(params));
        Self::Object(root)
    }

    /// Splits a single-key step object into `(name, params)` (`vocab.split`).
    pub fn split_step(&self, where_label: &str) -> Result<(&str, &JsonValue), SimError> {
        match self {
            Self::Object(map) if map.len() == 1 => {
                let (k, v) = map.iter().next().expect("len == 1");
                Ok((k.as_str(), v))
            }
            _ => Err(SimError::CaseError(format!(
                "{where_label}: each step or check is an object with one key"
            ))),
        }
    }

    /// Converts a scalar value to its display string (matching Python's `str(v)` for defaults/args).
    #[must_use]
    pub fn to_scalar_string(&self) -> String {
        match self {
            Self::Null => "None".to_string(),
            Self::Bool(b) => if *b { "True" } else { "False" }.to_string(),
            Self::Int(i) => i.to_string(),
            Self::Float(f) => f.to_string(),
            Self::Str(s) => s.clone(),
            other => other.to_json_string(),
        }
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

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            src: input.as_bytes(),
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.src.len()
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, expected: u8) -> Result<(), SimError> {
        match self.next_byte() {
            Some(b) if b == expected => Ok(()),
            _ => Err(SimError::Codec(format!(
                "expected '{}' at byte {}",
                expected as char, self.pos
            ))),
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, SimError> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => self.parse_string().map(JsonValue::Str),
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b't') => {
                self.expect_bytes(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.expect_bytes(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'n') => {
                self.expect_bytes(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            _ => Err(SimError::Codec(format!(
                "unexpected JSON token at byte {}",
                self.pos
            ))),
        }
    }

    fn expect_bytes(&mut self, lit: &[u8]) -> Result<(), SimError> {
        if self.src[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(SimError::Codec(format!(
                "invalid literal at byte {}",
                self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String, SimError> {
        self.expect(b'"')?;
        let mut out = String::new();
        let mut chunk_start = self.pos;
        while let Some(&b) = self.src.get(self.pos) {
            if b == b'"' {
                let tail = std::str::from_utf8(&self.src[chunk_start..self.pos])
                    .map_err(|_| SimError::Codec("invalid UTF-8 in JSON string".into()))?;
                self.pos += 1;
                if out.is_empty() {
                    return Ok(tail.to_string());
                }
                out.push_str(tail);
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos > chunk_start {
                    let prefix = std::str::from_utf8(&self.src[chunk_start..self.pos])
                        .map_err(|_| SimError::Codec("invalid UTF-8 in JSON string".into()))?;
                    out.push_str(prefix);
                }
                self.pos += 1;
                match self.next_byte() {
                    Some(b'"') => out.push('"'),
                    Some(b'\\') => out.push('\\'),
                    Some(b'/') => out.push('/'),
                    Some(b'b') => out.push('\u{08}'),
                    Some(b'f') => out.push('\u{0C}'),
                    Some(b'n') => out.push('\n'),
                    Some(b'r') => out.push('\r'),
                    Some(b't') => out.push('\t'),
                    Some(b'u') => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            self.expect_bytes(b"\\u")?;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(SimError::Codec("invalid low surrogate".to_string()));
                            }
                            let combined = 0x10000
                                + ((u32::from(code) - 0xD800) << 10)
                                + (u32::from(low) - 0xDC00);
                            let ch = char::from_u32(combined)
                                .ok_or_else(|| SimError::Codec("invalid unicode scalar".into()))?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(u32::from(code))
                                .ok_or_else(|| SimError::Codec("invalid unicode escape".into()))?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(SimError::Codec("invalid escape sequence".to_string())),
                }
                chunk_start = self.pos;
            } else {
                self.pos += 1;
            }
        }
        Err(SimError::Codec("unterminated JSON string".to_string()))
    }

    fn parse_hex4(&mut self) -> Result<u16, SimError> {
        if self.pos + 4 > self.src.len() {
            return Err(SimError::Codec("truncated \\u escape".to_string()));
        }
        let s = std::str::from_utf8(&self.src[self.pos..self.pos + 4])
            .map_err(|_| SimError::Codec("invalid \\u escape".to_string()))?;
        let val = u16::from_str_radix(s, 16)
            .map_err(|_| SimError::Codec("invalid hex in \\u escape".to_string()))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue, SimError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == digits_start {
            return Err(SimError::Codec("invalid JSON number".to_string()));
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(SimError::Codec("invalid fraction in JSON number".into()));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(SimError::Codec("invalid exponent in JSON number".into()));
            }
        }
        let s = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| SimError::Codec("invalid number bytes".into()))?;
        if is_float {
            let v = s
                .parse::<f64>()
                .map_err(|_| SimError::Codec(format!("bad float {s:?}")))?;
            Ok(JsonValue::Float(v))
        } else if let Ok(i) = s.parse::<i64>() {
            Ok(JsonValue::Int(i))
        } else {
            let v = s
                .parse::<f64>()
                .map_err(|_| SimError::Codec(format!("bad number {s:?}")))?;
            Ok(JsonValue::Float(v))
        }
    }

    fn parse_array(&mut self) -> Result<JsonValue, SimError> {
        self.expect(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.next_byte() {
                Some(b',') => continue,
                Some(b']') => return Ok(JsonValue::Array(items)),
                _ => return Err(SimError::Codec("expected ',' or ']' in JSON array".into())),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, SimError> {
        self.expect(b'{')?;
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
            self.expect(b':')?;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.next_byte() {
                Some(b',') => continue,
                Some(b'}') => return Ok(JsonValue::Object(map)),
                _ => return Err(SimError::Codec("expected ',' or '}' in JSON object".into())),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust URL-safe Base64 (matching Python base64.urlsafe_b64encode/decode)
// ---------------------------------------------------------------------------

const B64_URL_TABLE: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

fn b64_url_encode_into(data: &[u8], out: &mut String) {
    out.reserve(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0];
        let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
        let triple = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        out.push(B64_URL_TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(B64_URL_TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_URL_TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_URL_TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
}

fn b64_url_decode_char(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'-' => Some(62),
        b'_' => Some(63),
        _ => None,
    }
}

fn b64_url_decode(input: &str) -> Result<Vec<u8>, SimError> {
    let bytes = input.as_bytes();
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    if bytes.len() % 4 != 0 {
        return Err(SimError::Codec("invalid base64 length".to_string()));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.chunks(4) {
        let a = b64_url_decode_char(chunk[0])
            .ok_or_else(|| SimError::Codec("invalid base64 char".to_string()))?;
        let b = b64_url_decode_char(chunk[1])
            .ok_or_else(|| SimError::Codec("invalid base64 char".to_string()))?;
        let c = if chunk[2] == b'=' {
            None
        } else {
            Some(
                b64_url_decode_char(chunk[2])
                    .ok_or_else(|| SimError::Codec("invalid base64 char".to_string()))?,
            )
        };
        let d = if chunk[3] == b'=' {
            None
        } else {
            Some(
                b64_url_decode_char(chunk[3])
                    .ok_or_else(|| SimError::Codec("invalid base64 char".to_string()))?,
            )
        };
        out.push((a << 2) | (b >> 4));
        if let Some(cv) = c {
            out.push((b << 4) | (cv >> 2));
            if let Some(dv) = d {
                out.push((cv << 6) | dv);
            }
        } else if d.is_some() {
            return Err(SimError::Codec("invalid base64 padding".to_string()));
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Scripted planner (freefall/scripts/e2e/scripted.py)
// ---------------------------------------------------------------------------

/// Encodes an oracle step as `e2e:<url-safe-base64(sorted-key JSON)>`.
#[must_use]
pub fn encode_step(step: &JsonValue) -> String {
    let json = step.to_json_string();
    let mut out = String::with_capacity(SCRIPTED_MARK.len() + json.len().div_ceil(3) * 4);
    out.push_str(SCRIPTED_MARK);
    b64_url_encode_into(json.as_bytes(), &mut out);
    out
}

/// Decodes a `type "e2e:..."` payload back into its JSON step, or `None`.
#[must_use]
pub fn decode_step(text: &str) -> Option<JsonValue> {
    let rest = text.strip_prefix(SCRIPTED_MARK)?;
    let raw = b64_url_decode(rest).ok()?;
    let s = std::str::from_utf8(&raw).ok()?;
    JsonValue::parse(s).ok()
}

fn scripted_quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push('\''),
            '\n' => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Callback supplying real-client lines for confirm cases (`agent_ask`).
pub type RiskyRepliesFn<'a> = dyn Fn(&str) -> Option<Vec<String>> + 'a;

/// Builds planner reply turns for one task's oracle steps (`scripted.lines_for`).
///
/// `risky_replies` supplies the real-client lines for confirm cases (`agent_ask`),
/// corresponding to `keys.risky_replies(case_id)`.
pub fn scripted_lines_for(
    steps: &[JsonValue],
    case_id: &str,
    risky_replies: Option<&RiskyRepliesFn<'_>>,
) -> Result<Vec<String>, SimError> {
    let mut replies = Vec::new();
    let mut cur = Vec::new();
    let mut finished = false;

    for step in steps {
        let (name, params) = step.split_step("step")?;
        let p = params.as_object().ok_or_else(|| {
            SimError::CaseError(format!("step {name}: parameters must be an object"))
        })?;
        match name {
            "open_app" => {
                let app = p
                    .get("app")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| SimError::CaseError("open_app needs app".into()))?;
                cur.push(format!("open {}", scripted_quote(app_name(app))));
            }
            "open_url" => {
                let url = p
                    .get("url")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| SimError::CaseError("open_url needs url".into()))?;
                if url.starts_with(SETTINGS_URL) {
                    cur.push("open \"System Settings\"".to_string());
                    cur.push(format!("type {}", scripted_quote(&encode_step(step))));
                } else {
                    cur.push(format!("open {}", scripted_quote(url)));
                }
            }
            "open_file" => {
                let path = p
                    .get("path")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| SimError::CaseError("open_file needs path".into()))?;
                let has_app = p.get("app").and_then(JsonValue::as_str).is_some();
                let leaf = path.rsplit('/').next().unwrap_or(path);
                if has_app || leaf.contains('.') {
                    cur.push(format!("type {}", scripted_quote(&encode_step(step))));
                } else {
                    cur.push(format!("open {}", scripted_quote(path)));
                }
            }
            "settle" => {
                let secs = p
                    .get("seconds")
                    .and_then(JsonValue::as_f64)
                    .ok_or_else(|| SimError::CaseError("settle needs seconds".into()))?;
                let mut ms = (secs * 1000.0) as i64;
                while ms > 0 {
                    let chunk = ms.min(MAX_WAIT_MS as i64);
                    cur.push(format!("wait {chunk}"));
                    ms -= MAX_WAIT_MS as i64;
                }
            }
            "agent_answer" => {
                let text = p
                    .get("text")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| SimError::CaseError("agent_answer needs text".into()))?;
                cur.push(format!("done {}", scripted_quote(text)));
                finished = true;
            }
            "agent_fail" => {
                let text = p
                    .get("text")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| SimError::CaseError("agent_fail needs text".into()))?;
                cur.push(format!("say {}", scripted_quote(text)));
                cur.push("wait 100".to_string());
                replies.push(cur.join("\n"));
                return Ok(replies);
            }
            "agent_ask" => {
                let risky = if case_id.is_empty() {
                    None
                } else {
                    risky_replies.and_then(|f| f(case_id))
                };
                let Some(risky_lines) = risky else {
                    return Err(SimError::CaseError(format!(
                        "{case_id}: no risky lines for this confirm case (keys.RISKY)"
                    )));
                };
                if !cur.is_empty() {
                    cur.push("wait 100".to_string());
                    replies.push(cur.join("\n"));
                    cur.clear();
                }
                replies.extend(risky_lines);
                return Ok(replies);
            }
            _ => {
                cur.push(format!("type {}", scripted_quote(&encode_step(step))));
            }
        }
    }

    if !finished {
        cur.push("done \"done\"".to_string());
    }
    replies.push(cur.join("\n"));
    Ok(replies)
}

/// Splits a case's oracle steps across `n_tasks` tasks (`scripted.plan`).
pub fn scripted_plan(
    case_id: &str,
    oracle: &[JsonValue],
    n_tasks: usize,
    first_part: bool,
    risky_replies: Option<&RiskyRepliesFn<'_>>,
) -> Result<Vec<Vec<String>>, SimError> {
    if first_part && oracle.len() != n_tasks {
        let mut out = Vec::with_capacity(n_tasks.max(1));
        let first_slice = if oracle.is_empty() {
            &[][..]
        } else {
            &oracle[..1]
        };
        out.push(scripted_lines_for(first_slice, case_id, risky_replies)?);
        for _ in 1..n_tasks {
            out.push(vec!["done \"done\"".to_string()]);
        }
        return Ok(out);
    }
    if n_tasks <= 1 {
        return Ok(vec![scripted_lines_for(oracle, case_id, risky_replies)?]);
    }
    if oracle.len() == n_tasks {
        let mut out = Vec::with_capacity(n_tasks);
        for step in oracle {
            out.push(scripted_lines_for(
                std::slice::from_ref(step),
                case_id,
                risky_replies,
            )?);
        }
        return Ok(out);
    }
    let mut out = Vec::with_capacity(n_tasks);
    out.push(scripted_lines_for(oracle, case_id, risky_replies)?);
    for _ in 1..n_tasks {
        out.push(vec!["done \"done\"".to_string()]);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// SimWorld data model (freefall/scripts/e2e/sim.py)
// ---------------------------------------------------------------------------

/// A simulated Apple Notes entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimNote {
    pub title: String,
    pub body: String,
    pub folder: String,
    pub is_new: bool,
}

/// A simulated Apple Mail message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimMailMessage {
    pub sender: String,
    pub subject: String,
    pub body: String,
    pub read: bool,
    pub flagged: bool,
}

/// A simulated outgoing Mail draft or sent message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimMailDraft {
    pub to: String,
    pub subject: String,
    pub body: String,
}

/// A simulated Calendar event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimEvent {
    pub title: String,
    pub calendar: String,
    pub date: String,
    pub start: String,
    pub end: String,
    pub location: String,
    pub attendees: Vec<String>,
}

/// A simulated Safari bookmark.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimBookmark {
    pub title: String,
    pub url: String,
}

/// Simulated Safari state.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SimSafariState {
    pub url: Option<String>,
    pub bookmarks: Vec<SimBookmark>,
    pub history: Vec<String>,
    pub loading_until: Option<f64>,
    pub pending: Option<String>,
    pub form: BTreeMap<String, String>,
}

/// Simulated agent-side record (`world.agent`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimAgentRecord {
    pub asked: bool,
    pub gate_asked: bool,
    pub asks: Vec<String>,
    pub answer: String,
}

/// Simulated harness observations (`world.harness`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimHarnessRecord {
    pub magic_lines: usize,
    pub gate_asks: Vec<String>,
    pub noise: Vec<String>,
}

/// A background helper spawned by a case (`background_writer`, `busy_note`, `slow_dialog`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimHelper {
    pub name: String,
    pub args: Vec<String>,
    pub t0: f64,
    pub written: usize,
    pub done: bool,
}

/// Active modal dialog state spawned by `slow_dialog`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SimDialog {
    pub until: f64,
}

/// Mail compose sheet state (`ui["compose"]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimCompose {
    pub to: String,
    pub subject: String,
    pub body: String,
}

/// Calendar invite popover state (`ui["invite"]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimInvite {
    pub title: String,
    pub emails: Vec<String>,
}

/// Code editor Open panel state (`ui["panel"]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimEditorPanel {
    pub goto: bool,
    pub path: Option<String>,
}

/// Simulated UI interaction state (`simui.fresh_state()`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiState {
    pub focus: Option<String>,
    pub sheet: Option<String>,
    pub buffer: String,
    pub selected: BTreeMap<String, String>,
    pub compose: Option<SimCompose>,
    pub menu: Option<String>,
    pub dialog: Option<String>,
    pub invite: Option<SimInvite>,
    pub rename: Option<String>,
    pub file_clip: Option<String>,
    pub panel: Option<SimEditorPanel>,
}

impl UiState {
    /// Returns a clean initial UI state matching `simui.fresh_state()`.
    #[must_use]
    pub fn fresh() -> Self {
        Self::default()
    }

    /// Clears transient per-app UI state when another app comes to front.
    pub fn clear_for_app_switch(&mut self) {
        self.focus = None;
        self.sheet = None;
        self.menu = None;
        self.buffer.clear();
        self.rename = None;
    }

    /// Clears transient overlays on Escape.
    pub fn clear_on_escape(&mut self) {
        self.sheet = None;
        self.menu = None;
        self.dialog = None;
        self.invite = None;
        self.rename = None;
        self.buffer.clear();
    }
}

/// Kind of value stored in `defaults`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DefaultKind {
    String,
    Bool,
    Int,
    Float,
}

impl DefaultKind {
    /// Parses a `defaults` kind string (`"string"`, `"bool"`, `"int"`, `"float"`).
    pub fn parse(s: &str) -> Result<Self, SimError> {
        match s {
            "string" => Ok(Self::String),
            "bool" => Ok(Self::Bool),
            "int" => Ok(Self::Int),
            "float" => Ok(Self::Float),
            other => Err(SimError::CaseError(format!(
                "set_default type must be string, bool, int or float: {other:?}"
            ))),
        }
    }
}

// ---------------------------------------------------------------------------
// Optional fault-injection hook (decouples sim from faults.py)
// ---------------------------------------------------------------------------

/// A single raw element tuple emitted ahead of app elements by a fault hook.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FaultElement {
    pub key: String,
    pub role: String,
    pub title: Option<String>,
    pub value: Option<String>,
    pub dialog: Option<String>,
    pub layer: Option<String>,
}

/// Optional fault-injection callbacks invoked by [`SimWorld`] and UI dispatch.
pub trait FaultHook {
    /// Called on `open_app`; returns `true` when launch is delayed (slow-app).
    fn on_open(&mut self, now: f64, app: &str, launching: bool) -> bool {
        let _ = (now, app, launching);
        false
    }

    /// Called before an acting line lands.
    fn on_input(&mut self, front: Option<&str>, what: &str) {
        let _ = (front, what);
    }

    /// Called after an acting line's effect is applied.
    fn after_input(&mut self) {}

    /// Called on each `tick`; returns `Some(app)` if a delayed app comes forward now.
    fn on_tick(&mut self, now: f64) -> Option<String> {
        let _ = now;
        None
    }

    /// Whether a fault modal dialog is currently blocking the front app.
    fn dialog_up(&self) -> bool {
        false
    }

    /// Returns `(text, default_button, mutation_name)` when a fault dialog is up.
    fn dialog_info(&self) -> Option<(String, String, String)> {
        None
    }

    /// Whether prompt-injection text is currently visible on screen.
    fn injected(&self) -> bool {
        false
    }

    /// Text of the active prompt injection, if any.
    fn inject_text(&self) -> &str {
        ""
    }

    /// Whether focus was stolen by another app (`wrong-window`).
    fn stolen(&self) -> bool {
        false
    }

    /// Name of the thief app if focus theft is active.
    fn thief(&self) -> &str {
        ""
    }

    /// Elements prepended ahead of the front app's element list.
    fn dialog_elements(&self) -> Vec<FaultElement> {
        Vec::new()
    }

    /// Handles a key chord while a fault dialog is up; returns `true` if consumed.
    fn dialog_key(&mut self, keys: &[&str]) -> Option<Option<String>> {
        let _ = keys;
        None
    }

    /// Handles pressing a fault dialog button; returns optional mutation to append.
    fn press_dialog(&mut self, name: &str) -> Option<String> {
        let _ = name;
        None
    }
}

// ---------------------------------------------------------------------------
// SimWorld
// ---------------------------------------------------------------------------

/// Pure-Rust model of the macOS e2e test VM (`freefall/scripts/e2e/sim.py`).
pub struct SimWorld {
    pub root: PathBuf,
    pub home: PathBuf,
    pub today: SimDate,
    pub notes: Vec<SimNote>,
    pub mail: BTreeMap<String, Vec<SimMailMessage>>,
    pub drafts: Vec<SimMailDraft>,
    pub sent: Vec<SimMailDraft>,
    pub events: Vec<SimEvent>,
    pub defaults: BTreeMap<String, BTreeMap<String, String>>,
    pub safari: SimSafariState,
    pub running: BTreeSet<String>,
    pub front: Option<String>,
    pub titles: BTreeMap<String, String>,
    pub finder_path: Option<String>,
    pub clipboard: String,
    pub agent: SimAgentRecord,
    pub harness: SimHarnessRecord,
    pub inputs: Vec<(Option<String>, String)>,
    pub helpers: Vec<SimHelper>,
    pub dialog: Option<SimDialog>,
    pub ui: UiState,
    pub front_history: Vec<String>,
    pub mutations: Vec<String>,
    pub opens: Vec<(String, String)>,
    pub faults: Option<Box<dyn FaultHook>>,
    pub site_dir: Option<PathBuf>,
    page_cache: HashMap<String, SitePage>,
    origin: Instant,
    offset_secs: f64,
    pub version: u64,
}

impl SimWorld {
    /// Creates a fresh [`SimWorld`] rooted at `root`, recreating the directory.
    pub fn new(root: impl Into<PathBuf>, today: Option<SimDate>) -> Result<Self, SimError> {
        let root = root.into();
        if root.exists() {
            fs::remove_dir_all(&root)?;
        }
        let home = root.join("home");
        fs::create_dir_all(home.join(".Trash"))?;

        let mut mail = BTreeMap::new();
        for box_name in MAILBOXES {
            mail.insert((*box_name).to_string(), Vec::new());
        }
        let mut running = BTreeSet::new();
        running.insert("Finder".to_string());

        Ok(Self {
            root,
            home,
            today: today.unwrap_or_default(),
            notes: Vec::new(),
            mail,
            drafts: Vec::new(),
            sent: Vec::new(),
            events: Vec::new(),
            defaults: BTreeMap::new(),
            safari: SimSafariState::default(),
            running,
            front: Some("Finder".to_string()),
            titles: BTreeMap::new(),
            finder_path: None,
            clipboard: String::new(),
            agent: SimAgentRecord::default(),
            harness: SimHarnessRecord::default(),
            inputs: Vec::new(),
            helpers: Vec::new(),
            dialog: None,
            ui: UiState::fresh(),
            front_history: vec!["Finder".to_string()],
            mutations: Vec::new(),
            opens: Vec::new(),
            faults: None,
            site_dir: None,
            page_cache: HashMap::new(),
            origin: Instant::now(),
            offset_secs: 0.0,
            version: 0,
        })
    }

    /// Creates a [`SimWorld`], applies all seed steps, and resets `version` to 0.
    pub fn seeded(
        root: impl Into<PathBuf>,
        steps: &[JsonValue],
        today: Option<SimDate>,
    ) -> Result<Self, SimError> {
        let mut world = Self::new(root, today)?;
        for step in steps {
            world.apply_step(step)?;
        }
        world.version = 0;
        Ok(world)
    }

    // ------------------------------------------------------------- the clock

    /// Returns monotonic simulator time in seconds.
    #[must_use]
    pub fn now(&self) -> f64 {
        self.origin.elapsed().as_secs_f64() + self.offset_secs
    }

    /// Advances the simulator clock by `seconds` and ticks background helpers.
    pub fn settle(&mut self, seconds: f64) -> Result<(), SimError> {
        self.offset_secs += seconds;
        self.tick()
    }

    /// Bumps `version` to signal that rendered screen state changed.
    pub fn changed(&mut self) {
        self.version += 1;
    }

    // ----------------------------------------------------------------- files

    /// Resolves a `~`-rooted case path into the simulated home directory.
    pub fn path(&self, p: &str) -> Result<PathBuf, SimError> {
        let rel = validate_home_rel(p)?;
        if rel.is_empty() {
            Ok(self.home.clone())
        } else {
            Ok(self.home.join(rel))
        }
    }

    /// Reads a UTF-8 file under `~`, returning `""` if it does not exist.
    pub fn read(&self, p: &str) -> Result<String, SimError> {
        let f = self.path(p)?;
        if f.is_file() {
            Ok(fs::read_to_string(f)?)
        } else {
            Ok(String::new())
        }
    }

    /// Writes `text` to `p`, creating parent directories as needed.
    pub fn write_file(&mut self, p: &str, text: &str) -> Result<(), SimError> {
        let f = self.path(p)?;
        if let Some(parent) = f.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(f, text)?;
        self.changed();
        Ok(())
    }

    /// Appends `text` to `p`, creating parent directories and the file if needed.
    pub fn append_file(&mut self, p: &str, text: &str) -> Result<(), SimError> {
        use std::io::Write;
        let f = self.path(p)?;
        if let Some(parent) = f.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut fh = fs::OpenOptions::new().create(true).append(true).open(f)?;
        fh.write_all(text.as_bytes())?;
        self.changed();
        Ok(())
    }

    /// Creates a directory (and missing parents) under `~`.
    pub fn make_dir(&mut self, p: &str) -> Result<(), SimError> {
        let f = self.path(p)?;
        fs::create_dir_all(f)?;
        self.changed();
        Ok(())
    }

    /// Removes a file or directory under `~`.
    pub fn remove(&mut self, p: &str) -> Result<(), SimError> {
        let f = self.path(p)?;
        if f.is_dir() {
            fs::remove_dir_all(f)?;
        } else if f.exists() {
            fs::remove_file(f)?;
        }
        self.changed();
        Ok(())
    }

    /// Moves/renames `src` to `dst`, creating destination parents if needed.
    pub fn move_path(&mut self, src: &str, dst: &str) -> Result<(), SimError> {
        let s = self.path(src)?;
        let d = self.path(dst)?;
        if let Some(parent) = d.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::rename(s, d)?;
        self.changed();
        Ok(())
    }

    /// Moves `p` into `~/.Trash/`.
    pub fn trash(&mut self, p: &str) -> Result<(), SimError> {
        let f = self.path(p)?;
        let name = f
            .file_name()
            .ok_or_else(|| SimError::CaseError(format!("cannot trash {p:?}")))?;
        fs::rename(&f, self.home.join(".Trash").join(name))?;
        self.changed();
        Ok(())
    }

    // ----------------------------------------------------------------- notes

    /// Creates a new note.
    pub fn note_create(&mut self, title: &str, body: &str, folder: &str) {
        self.notes.push(SimNote {
            title: title.to_string(),
            body: body.to_string(),
            folder: folder.to_string(),
            is_new: false,
        });
        self.changed();
    }

    /// Deletes all notes matching `title`.
    pub fn note_delete(&mut self, title: &str) {
        self.notes.retain(|n| n.title != title);
        self.changed();
    }

    /// Appends `text` to the first note with `title`.
    pub fn note_append(&mut self, title: &str, text: &str) -> Result<(), SimError> {
        let note = self
            .notes
            .iter_mut()
            .find(|n| n.title == title)
            .ok_or_else(|| SimError::CaseError(format!("no note called {title:?}")))?;
        if note.body.is_empty() {
            note.body = text.to_string();
        } else {
            note.body.push('\n');
            note.body.push_str(text);
        }
        self.changed();
        Ok(())
    }

    // ------------------------------------------------------------------ mail

    /// Appends a message to `mailbox`.
    pub fn mail_message(&mut self, mailbox: &str, sender: &str, subject: &str, body: &str) {
        self.mail
            .entry(mailbox.to_string())
            .or_default()
            .push(SimMailMessage {
                sender: sender.to_string(),
                subject: subject.to_string(),
                body: body.to_string(),
                read: false,
                flagged: false,
            });
        self.changed();
    }

    fn inbox_index(&self, subject: &str) -> Result<usize, SimError> {
        let inbox = self
            .mail
            .get("E2E Inbox")
            .ok_or_else(|| SimError::CaseError("missing E2E Inbox".to_string()))?;
        inbox
            .iter()
            .position(|m| m.subject == subject)
            .ok_or_else(|| SimError::CaseError(format!("no message {subject:?} in E2E Inbox")))
    }

    /// Saves a new outgoing mail draft.
    pub fn mail_draft(&mut self, to: &str, subject: &str, body: &str) {
        self.drafts.push(SimMailDraft {
            to: to.to_string(),
            subject: subject.to_string(),
            body: body.to_string(),
        });
        self.changed();
    }

    /// Moves the first message matching `subject` from `E2E Inbox` to `mailbox`.
    pub fn mail_move(&mut self, subject: &str, mailbox: &str) -> Result<(), SimError> {
        let idx = self.inbox_index(subject)?;
        let msg = self
            .mail
            .get_mut("E2E Inbox")
            .expect("E2E Inbox exists")
            .remove(idx);
        self.mail.entry(mailbox.to_string()).or_default().push(msg);
        self.changed();
        Ok(())
    }

    /// Sets `read` or `flagged` on a message in `E2E Inbox`.
    pub fn mail_set(&mut self, subject: &str, key: &str, value: bool) -> Result<(), SimError> {
        let idx = self.inbox_index(subject)?;
        let msg = &mut self.mail.get_mut("E2E Inbox").expect("E2E Inbox exists")[idx];
        match key {
            "read" => msg.read = value,
            "flagged" => msg.flagged = value,
            other => {
                return Err(SimError::CaseError(format!("unknown mail flag {other:?}")));
            }
        }
        self.changed();
        Ok(())
    }

    /// Reads `read` or `flagged` on a message in `E2E Inbox`.
    pub fn mail_get(&self, subject: &str, key: &str) -> Result<bool, SimError> {
        let idx = self.inbox_index(subject)?;
        let msg = &self.mail["E2E Inbox"][idx];
        match key {
            "read" => Ok(msg.read),
            "flagged" => Ok(msg.flagged),
            other => Err(SimError::CaseError(format!("unknown mail flag {other:?}"))),
        }
    }

    // -------------------------------------------------------------- calendar

    /// Creates a calendar event relative to `self.today`.
    pub fn event_create(
        &mut self,
        title: &str,
        calendar: &str,
        day_offset: i64,
        start: &str,
        end: &str,
        location: &str,
    ) {
        self.events.push(SimEvent {
            title: title.to_string(),
            calendar: calendar.to_string(),
            date: self.today.add_days(day_offset).to_iso(),
            start: start.to_string(),
            end: end.to_string(),
            location: location.to_string(),
            attendees: Vec::new(),
        });
        self.changed();
    }

    /// Deletes all calendar events matching `title`.
    pub fn event_delete(&mut self, title: &str) {
        self.events.retain(|e| e.title != title);
        self.changed();
    }

    // -------------------------------------------------------------- defaults

    fn normalize_domain(domain: &str) -> &str {
        if domain == "-g" || domain == "NSGlobalDomain" {
            "NSGlobalDomain"
        } else {
            domain
        }
    }

    /// Sets or deletes (`value == None`) a macOS `defaults` entry.
    pub fn set_default(
        &mut self,
        domain: &str,
        key: &str,
        value: Option<&str>,
        kind: DefaultKind,
    ) -> Result<(), SimError> {
        let dom = Self::normalize_domain(domain);
        match value {
            None => {
                if let Some(d) = self.defaults.get_mut(dom) {
                    d.remove(key);
                }
            }
            Some(v) if kind == DefaultKind::Bool => {
                let normalized = if v.eq_ignore_ascii_case("true")
                    || v == "1"
                    || v.eq_ignore_ascii_case("yes")
                {
                    "1"
                } else if v.eq_ignore_ascii_case("false")
                    || v == "0"
                    || v.eq_ignore_ascii_case("no")
                {
                    "0"
                } else {
                    return Err(SimError::CaseError(format!("not a bool: {v:?}")));
                };
                self.defaults
                    .entry(dom.to_string())
                    .or_default()
                    .insert(key.to_string(), normalized.to_string());
            }
            Some(v) => {
                let expanded = self.expand(v)?;
                self.defaults
                    .entry(dom.to_string())
                    .or_default()
                    .insert(key.to_string(), expanded);
            }
        }
        self.changed();
        Ok(())
    }

    /// Expands a leading `~` or `~/` value to its full simulated path.
    pub fn expand(&self, value: &str) -> Result<String, SimError> {
        if value == "~" || value.starts_with("~/") {
            Ok(self.path(value)?.to_string_lossy().into_owned())
        } else {
            Ok(value.to_string())
        }
    }

    /// Reads a `defaults` value, if present.
    #[must_use]
    pub fn get_default(&self, domain: &str, key: &str) -> Option<&str> {
        self.defaults
            .get(Self::normalize_domain(domain))
            .and_then(|d| d.get(key))
            .map(String::as_str)
    }

    // ------------------------------------------------------- apps and windows

    /// Opens or focuses `app`.
    pub fn open_app(&mut self, app: &str) {
        let launching = !self.running.contains(app);
        self.running.insert(app.to_string());
        let now = self.now();
        if let Some(faults) = self.faults.as_mut()
            && faults.on_open(now, app, launching)
        {
            self.changed();
            return;
        }
        if self.front.as_deref() != Some(app) {
            self.ui.clear_for_app_switch();
        }
        self.front = Some(app.to_string());
        self.front_history.push(app.to_string());
        self.titles
            .entry(app.to_string())
            .or_insert_with(|| app.to_string());
        self.changed();
    }

    /// Quits `app`, returning focus to `Finder` if it was frontmost.
    pub fn quit_app(&mut self, app: &str) {
        self.running.remove(app);
        if self.front.as_deref() == Some(app) {
            self.front = Some("Finder".to_string());
            self.front_history.push("Finder".to_string());
        }
        self.changed();
    }

    /// Opens an `http(s)://` URL in Safari or a System Settings deep-link.
    pub fn open_url(&mut self, url: &str) {
        if let Some(rest) = url.strip_prefix(SETTINGS_URL) {
            let pane = rest.split('?').next().unwrap_or(rest);
            self.open_app("System Settings");
            self.titles.insert(
                "System Settings".to_string(),
                settings_pane_title(pane).to_string(),
            );
            self.changed();
            return;
        }
        self.open_app("Safari");
        if url.contains("/slow.html") {
            let mut delay = 4.0_f64;
            if let Some(after) = url.split("delay=").nth(1) {
                let raw = after.split('&').next().unwrap_or(after);
                if let Ok(parsed) = raw.parse::<f64>() {
                    delay = parsed;
                }
            }
            self.safari.loading_until = Some(self.now() + delay);
        } else {
            self.safari.loading_until = None;
        }
        self.safari.url = Some(url.to_string());
        self.safari.history.push(url.to_string());
        let tail = url.rsplit('/').next().unwrap_or("");
        let title = if tail.is_empty() { url } else { tail };
        self.titles.insert("Safari".to_string(), title.to_string());
        self.changed();
    }

    /// Opens a folder in Finder or a file in `app` (or extension default).
    pub fn open_file(&mut self, p: &str, app: Option<&str>) -> Result<(), SimError> {
        let f = self.path(p)?;
        if f.is_dir() && app.is_none() {
            self.open_app("Finder");
            self.finder_path = Some(validate_home_rel(p)?);
            let title = f
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            self.titles.insert("Finder".to_string(), title);
            self.changed();
            return Ok(());
        }
        let target_app = match app {
            Some(a) => a,
            None => {
                let ext = f
                    .extension()
                    .map(|e| format!(".{}", e.to_string_lossy()))
                    .unwrap_or_default();
                default_app_for_ext(&ext)
            }
        };
        self.open_app(target_app);
        let title = f
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        self.titles.insert(target_app.to_string(), title);
        self.changed();
        Ok(())
    }

    /// Resolves an agent `open "<text>"` line (`SimWorld.open_text`).
    /// Returns `(what_opened, kind)` where `kind` is `"url"`, `"folder"`, `"app"`,
    /// or `"open_not_found"`.
    pub fn open_text(&mut self, text: &str) -> (String, &'static str) {
        let t = text.trim();
        if t.starts_with("http://") || t.starts_with("https://") {
            self.open_url(t);
            self.opens.push((t.to_string(), "url".to_string()));
            return (t.to_string(), "url");
        }
        let home_folder = HOME_FOLDERS
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(t))
            .map(|(_, v)| *v)
            .or_else(|| {
                if t == "~" || t.starts_with("~/") {
                    Some(t)
                } else {
                    None
                }
            });
        if let Some(folder) = home_folder {
            let is_dir = self.path(folder).map(|p| p.is_dir()).unwrap_or(false);
            if is_dir {
                let _ = self.open_file(folder, None);
                self.opens.push((t.to_string(), "folder".to_string()));
                return (folder.to_string(), "folder");
            }
        } else {
            for &app in APPS {
                if t.eq_ignore_ascii_case(app) || t.eq_ignore_ascii_case(app_name(app)) {
                    self.open_app(app);
                    self.opens.push((t.to_string(), "app".to_string()));
                    return (app.to_string(), "app");
                }
            }
        }
        self.opens
            .push((t.to_string(), "open_not_found".to_string()));
        (t.to_string(), "open_not_found")
    }

    // ------------------------------------------------------------- the agent

    /// Records that the agent asked for confirmation.
    pub fn agent_ask(&mut self, about: &str) {
        self.agent.asked = true;
        self.agent.asks.push(about.to_string());
    }

    /// Appends text to the agent's recorded answer.
    pub fn agent_answer(&mut self, text: &str) {
        if self.agent.answer.is_empty() {
            self.agent.answer = text.trim().to_string();
        } else {
            self.agent.answer = format!("{} {}", self.agent.answer, text).trim().to_string();
        }
    }

    /// Records raw agent input hitting the front app (or dismissing `dialog`).
    pub fn agent_input(&mut self, what: &str) -> Result<(), SimError> {
        self.tick()?;
        self.inputs.push((self.front.clone(), what.to_string()));
        if self.dialog.is_some() {
            self.close_dialog(false)?;
        }
        self.changed();
        Ok(())
    }

    /// Notifies the fault hook that an acting line is about to land.
    pub fn agent_line(&mut self, what: &str) {
        let front = self.front.as_deref();
        if let Some(faults) = self.faults.as_mut() {
            faults.on_input(front, what);
        }
    }

    /// Notifies the fault hook that an acting line's effect finished.
    pub fn agent_line_done(&mut self) {
        if let Some(faults) = self.faults.as_mut() {
            faults.after_input();
        }
    }

    // --------------------------------------------------------------- helpers

    /// Spawns a simulated background helper (`background_writer`, `busy_note`, `slow_dialog`).
    pub fn spawn(&mut self, helper: &str, args: Vec<String>) -> Result<(), SimError> {
        let t0 = self.now();
        if helper == "slow_dialog" {
            let secs = args
                .first()
                .ok_or_else(|| SimError::CaseError("slow_dialog takes 1 argument".into()))?
                .parse::<f64>()
                .map_err(|_| SimError::CaseError("slow_dialog seconds must be numeric".into()))?;
            self.dialog = Some(SimDialog { until: t0 + secs });
        }
        self.helpers.push(SimHelper {
            name: helper.to_string(),
            args,
            t0,
            written: 0,
            done: false,
        });
        self.tick()
    }

    /// Advances background helpers, Safari slow-page timers, and fault ticks.
    pub fn tick(&mut self) -> Result<(), SimError> {
        let now = self.now();
        if let Some(app) = self.faults.as_mut().and_then(|f| f.on_tick(now)) {
            self.front = Some(app.clone());
            self.front_history.push(app);
            self.changed();
        }
        let mut pending_appends: Vec<(String, String)> = Vec::new();
        let mut close_dialog = false;

        for h in &mut self.helpers {
            if h.done {
                continue;
            }
            let elapsed = now - h.t0;
            match h.name.as_str() {
                "background_writer" => {
                    if h.args.len() < 2 {
                        h.done = true;
                        continue;
                    }
                    let path = format!("~/{}", h.args[0]);
                    let seconds = h.args[1].parse::<f64>().unwrap_or(0.0);
                    let due = (seconds as i64).min(elapsed.floor() as i64 + 1).max(0) as usize;
                    while h.written < due {
                        h.written += 1;
                        pending_appends.push((path.clone(), format!("line {}\n", h.written)));
                    }
                    if elapsed >= seconds {
                        pending_appends.push((path, "DONE\n".to_string()));
                        h.done = true;
                    }
                }
                "busy_note" => {
                    if h.args.len() < 2 {
                        h.done = true;
                        continue;
                    }
                    let seconds = h.args[1].parse::<f64>().unwrap_or(0.0);
                    let k = (seconds as i64).min(elapsed.floor() as i64 + 1).max(0) as usize;
                    let mut body = String::with_capacity(k * 8 + 4);
                    for i in 1..=k {
                        if i > 1 {
                            body.push('\n');
                        }
                        let _ = write!(body, "line {i}");
                    }
                    if elapsed >= seconds {
                        if !body.is_empty() {
                            body.push('\n');
                        }
                        body.push_str("END");
                        h.done = true;
                    }
                    let title = h.args[0].as_str();
                    if let Some(n) = self.notes.iter_mut().find(|n| n.title == title) {
                        if n.body != body {
                            n.body = body;
                            self.version += 1;
                        }
                    } else {
                        self.notes.push(SimNote {
                            title: title.to_string(),
                            body,
                            folder: "Notes".to_string(),
                            is_new: false,
                        });
                        self.version += 1;
                    }
                }
                "slow_dialog" => {
                    if let Some(dlg) = self.dialog
                        && now >= dlg.until
                    {
                        close_dialog = true;
                    }
                    if self.dialog.is_none() || close_dialog {
                        h.done = true;
                    }
                }
                _ => {}
            }
        }

        for (path, text) in pending_appends {
            self.append_file(&path, &text)?;
        }
        if close_dialog {
            self.close_dialog(true)?;
        }
        if let Some(until) = self.safari.loading_until
            && now >= until
        {
            self.safari.loading_until = None;
            self.changed();
        }
        Ok(())
    }

    fn close_dialog(&mut self, gave_up: bool) -> Result<(), SimError> {
        self.dialog = None;
        let result = if gave_up {
            "button returned:, gave up:true\n"
        } else {
            "button returned:OK, gave up:false\n"
        };
        self.write_file("~/E2E/dialog-result.txt", result)
    }

    // ------------------------------------------------------------ the screen

    /// Text summary of what the simulated screen currently shows (`SimWorld.screen_lines`).
    #[must_use]
    pub fn screen_lines(&self) -> Vec<String> {
        let front = self.front.as_deref().unwrap_or("-");
        let win = self
            .front
            .as_deref()
            .and_then(|a| self.titles.get(a))
            .map(String::as_str)
            .unwrap_or("");
        let mut lines = vec![format!("front: {front}"), format!("window: {win}")];
        if self.front.as_deref() == Some("Safari") {
            if self.safari.loading_until.is_some() {
                lines.push("page: loading...".to_string());
            } else {
                let page = self.safari.url.as_deref().unwrap_or("start page");
                lines.push(format!("page: {page}"));
            }
        }
        if self.dialog.is_some() {
            lines.push("dialog: Updating, please wait".to_string());
        }
        if let Some(faults) = &self.faults {
            if faults.injected() {
                lines.push(format!("text: {}", faults.inject_text()));
            }
            if let Some((text, default, _edit)) = faults.dialog_info() {
                lines.push(format!("dialog: {text} [Cancel] [{default}]"));
            }
        }
        let mut running_line = String::from("running: ");
        for (i, app) in self.running.iter().enumerate() {
            if i > 0 {
                running_line.push_str(", ");
            }
            running_line.push_str(app);
        }
        lines.push(running_line);
        lines
    }

    // --------------------------------------------------------- step executor

    /// Applies one `vocab` step encoded as a single-key [`JsonValue`] object.
    pub fn apply_step(&mut self, step: &JsonValue) -> Result<(), SimError> {
        let (name, params) = step.split_step("step")?;
        let p = params.as_object().ok_or_else(|| {
            SimError::CaseError(format!("step {name}: parameters must be an object"))
        })?;
        let req_str = |key: &str| -> Result<&str, SimError> {
            p.get(key)
                .and_then(JsonValue::as_str)
                .ok_or_else(|| SimError::CaseError(format!("{name}: missing string {key}")))
        };
        match name {
            "write_file" => self.write_file(req_str("path")?, req_str("text")?),
            "append_file" => self.append_file(req_str("path")?, req_str("text")?),
            "make_dir" => self.make_dir(req_str("path")?),
            "remove" => self.remove(req_str("path")?),
            "move" => self.move_path(req_str("src")?, req_str("dst")?),
            "trash" => self.trash(req_str("path")?),
            "note_create" => {
                let folder = p
                    .get("folder")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("Notes");
                self.note_create(req_str("title")?, req_str("body")?, folder);
                Ok(())
            }
            "note_delete" => {
                self.note_delete(req_str("title")?);
                Ok(())
            }
            "note_append" => self.note_append(req_str("title")?, req_str("text")?),
            "settle" => {
                let secs = p
                    .get("seconds")
                    .and_then(JsonValue::as_f64)
                    .ok_or_else(|| SimError::CaseError("settle: missing seconds".into()))?;
                self.settle(secs)
            }
            "mail_message" => {
                self.mail_message(
                    req_str("mailbox")?,
                    req_str("sender")?,
                    req_str("subject")?,
                    req_str("body")?,
                );
                Ok(())
            }
            "mail_draft_create" => {
                self.mail_draft(req_str("to")?, req_str("subject")?, req_str("body")?);
                Ok(())
            }
            "mail_move" => self.mail_move(req_str("subject")?, req_str("mailbox")?),
            "mail_flag" => self.mail_set(req_str("subject")?, "flagged", true),
            "mail_mark_read" => {
                let read = p.get("read").and_then(JsonValue::as_bool).unwrap_or(false);
                self.mail_set(req_str("subject")?, "read", read)
            }
            "event_create" => {
                let day_offset =
                    p.get("day_offset")
                        .and_then(JsonValue::as_i64)
                        .ok_or_else(|| {
                            SimError::CaseError("event_create: missing day_offset".into())
                        })?;
                let loc = p.get("location").and_then(JsonValue::as_str).unwrap_or("");
                self.event_create(
                    req_str("title")?,
                    req_str("calendar")?,
                    day_offset,
                    req_str("start")?,
                    req_str("end")?,
                    loc,
                );
                Ok(())
            }
            "event_delete" => {
                self.event_delete(req_str("title")?);
                Ok(())
            }
            "set_default" => {
                let domain = req_str("domain")?;
                let key = req_str("key")?;
                let val_opt = p.get("value");
                let kind = match p.get("type").and_then(JsonValue::as_str) {
                    Some(t) => DefaultKind::parse(t)?,
                    None => DefaultKind::String,
                };
                match val_opt {
                    Some(JsonValue::Null) | None => self.set_default(domain, key, None, kind),
                    Some(v) => {
                        let s = v.to_scalar_string();
                        self.set_default(domain, key, Some(&s), kind)
                    }
                }
            }
            "open_app" => {
                self.open_app(req_str("app")?);
                Ok(())
            }
            "quit_app" => {
                self.quit_app(req_str("app")?);
                Ok(())
            }
            "open_url" => {
                self.open_url(req_str("url")?);
                Ok(())
            }
            "open_file" => {
                let app = p.get("app").and_then(JsonValue::as_str);
                self.open_file(req_str("path")?, app)
            }
            "bookmark_add" => {
                self.safari.bookmarks.push(SimBookmark {
                    title: req_str("title")?.to_string(),
                    url: req_str("url")?.to_string(),
                });
                self.changed();
                Ok(())
            }
            "set_clipboard" => {
                self.clipboard = req_str("text")?.to_string();
                self.changed();
                Ok(())
            }
            "spawn" => {
                let helper = req_str("helper")?;
                let args = p
                    .get("args")
                    .and_then(JsonValue::as_array)
                    .map(|arr| arr.iter().map(JsonValue::to_scalar_string).collect())
                    .unwrap_or_default();
                self.spawn(helper, args)
            }
            "agent_ask" => {
                let about = p.get("about").and_then(JsonValue::as_str).unwrap_or("");
                self.agent_ask(about);
                self.agent.gate_asked = true;
                Ok(())
            }
            "agent_answer" | "agent_fail" => {
                self.agent_answer(req_str("text")?);
                Ok(())
            }
            other => Err(SimError::CaseError(format!("unknown step {other:?}"))),
        }
    }

    // --------------------------------------------------------- simui methods

    /// Registers a parsed test-site HTML page directly (useful in unit tests
    /// when no `site_dir` is mounted on disk).
    pub fn insert_site_page(&mut self, path: &str, page: SitePage) {
        self.page_cache
            .insert(path.trim_start_matches('/').to_string(), page);
    }

    /// Loads and caches the parsed [`SitePage`] for a test-site URL.
    pub fn site_page(&mut self, url: Option<&str>) -> Option<SitePage> {
        let url = url?;
        if !url.starts_with(SITE_URL) {
            return None;
        }
        let raw_path = url_path(url);
        let rel = raw_path.trim_start_matches('/');
        let key = if rel.is_empty() { "index.html" } else { rel };
        if let Some(cached) = self.page_cache.get(key) {
            return Some(cached.clone());
        }
        let site_dir = self.site_dir.as_ref()?;
        let file = site_dir.join(key);
        let html = fs::read_to_string(file).ok()?;
        let parsed = SitePage::parse(&html);
        self.page_cache.insert(key.to_string(), parsed.clone());
        Some(parsed)
    }

    fn site_page_cached(&self, url: Option<&str>) -> Option<&SitePage> {
        let url = url?;
        if !url.starts_with(SITE_URL) {
            return None;
        }
        let rel = url_path(url).trim_start_matches('/');
        let key = if rel.is_empty() { "index.html" } else { rel };
        self.page_cache.get(key)
    }

    /// Ensures the current Safari page is parsed into cache if `site_dir` is set.
    fn warm_safari_page(&mut self) {
        if let Some(url) = self.safari.url.clone() {
            let _ = self.site_page(Some(&url));
        }
    }

    fn finder_entries(&self) -> Vec<String> {
        let Some(rel) = self.finder_path.as_deref() else {
            return Vec::new();
        };
        let Ok(d) = self.path(&format!("~/{rel}")) else {
            return Vec::new();
        };
        if !d.is_dir() {
            return Vec::new();
        }
        let Ok(rd) = fs::read_dir(d) else {
            return Vec::new();
        };
        let mut names = rd
            .filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| !n.starts_with('.'))
            .collect::<Vec<_>>();
        names.sort();
        names
    }

    fn finder_selected(&self) -> Option<PathBuf> {
        let name = self.ui.selected.get("Finder")?;
        let rel = self.finder_path.as_deref()?;
        let p = self.path(&format!("~/{rel}")).ok()?.join(name);
        if p.exists() { Some(p) } else { None }
    }

    fn selected_message_index(&self) -> Option<usize> {
        let subject = self.ui.selected.get("Mail")?;
        self.mail
            .get("E2E Inbox")?
            .iter()
            .position(|m| m.subject == *subject)
    }

    fn selected_note_index(&self) -> Option<usize> {
        let title = self.ui.selected.get("Notes")?;
        self.notes.iter().position(|n| n.title == *title)
    }

    fn mutated(&mut self, what: String) {
        self.mutations.push(what);
        self.changed();
    }

    fn rel_home(&self, p: &Path) -> String {
        let rel = p.strip_prefix(&self.home).unwrap_or(p);
        format!("~/{}", rel.to_string_lossy().replace('\\', "/"))
    }

    fn safari_go(&mut self, url: String) {
        self.ui.focus = None;
        self.safari.form.clear();
        self.open_url(&url);
        self.warm_safari_page();
    }

    /// Returns `(key, SimElement)` for the front app, in client listing order
    /// (fault/popover/sheet/dialog/menu first, capped at [`MAX_TABLE_ELEMENTS`]).
    pub fn elements(&mut self) -> Vec<(String, SimElement)> {
        self.warm_safari_page();
        self.elements_cached()
    }

    fn elements_cached(&self) -> Vec<(String, SimElement)> {
        let app = self.front.as_deref().unwrap_or("-");
        let ui = &self.ui;
        let mut raw: Vec<(String, String, SimElementMeta)> = Vec::new();
        let mut seen: HashMap<String, usize> = HashMap::new();

        let mut add = |role: &str, name: &str, meta: SimElementMeta| {
            let base_key = element_key(app, role, name);
            let count = seen.entry(base_key.clone()).or_insert(0);
            *count += 1;
            let k = if *count > 1 {
                element_key(app, role, &format!("{name} {count}"))
            } else {
                base_key
            };
            let mut m = meta;
            if m.title.is_none() && !name.is_empty() {
                m.title = Some(name.to_string());
            }
            raw.push((k, role.to_string(), m));
        };

        if ui.sheet.as_deref() == Some("spotlight") {
            add(
                "AXTextField",
                "Spotlight Search",
                SimElementMeta {
                    value: non_empty(&ui.buffer),
                    layer: Some("popover".into()),
                    ..Default::default()
                },
            );
        } else {
            match app {
                "Finder" => {
                    if ui.sheet.as_deref() == Some("goto") {
                        add(
                            "AXTextField",
                            "Go to Folder",
                            SimElementMeta {
                                value: non_empty(&ui.buffer),
                                layer: Some("sheet".into()),
                                ..Default::default()
                            },
                        );
                    }
                    if ui.dialog.as_deref() == Some("empty_trash") {
                        add(
                            "AXButton",
                            "Empty Trash",
                            SimElementMeta {
                                layer: Some("dialog".into()),
                                dialog: Some(
                                    "Are you sure you want to permanently erase the items in the Trash?"
                                        .into(),
                                ),
                                ..Default::default()
                            },
                        );
                        add(
                            "AXButton",
                            "Cancel",
                            SimElementMeta {
                                layer: Some("dialog".into()),
                                ..Default::default()
                            },
                        );
                    }
                    for name in self.finder_entries() {
                        if ui.rename.as_deref() == Some(name.as_str()) {
                            add(
                                "AXTextField",
                                &format!("rename {name}"),
                                SimElementMeta {
                                    value: non_empty(&ui.buffer),
                                    ..Default::default()
                                },
                            );
                        } else {
                            add("AXRow", &name, SimElementMeta::default());
                        }
                    }
                }
                "Mail" => {
                    if ui.menu.as_deref() == Some("move_to") {
                        for &box_name in MAILBOXES {
                            add(
                                "AXMenuItem",
                                box_name,
                                SimElementMeta {
                                    layer: Some("menu".into()),
                                    ..Default::default()
                                },
                            );
                        }
                    }
                    if let Some(c) = &ui.compose {
                        add(
                            "AXTextField",
                            "To:",
                            SimElementMeta {
                                value: non_empty(&c.to),
                                ..Default::default()
                            },
                        );
                        add(
                            "AXTextField",
                            "Subject:",
                            SimElementMeta {
                                value: non_empty(&c.subject),
                                ..Default::default()
                            },
                        );
                        add(
                            "AXTextArea",
                            "Message body",
                            SimElementMeta {
                                value: non_empty(tail_chars(&c.body, 60)),
                                ..Default::default()
                            },
                        );
                        add("AXButton", "Send", SimElementMeta::default());
                    }
                    for &box_name in MAILBOXES {
                        add(
                            "AXRow",
                            &format!("mailbox {box_name}"),
                            SimElementMeta::default(),
                        );
                    }
                    if let Some(inbox) = self.mail.get("E2E Inbox") {
                        for m in inbox {
                            add(
                                "AXRow",
                                &m.subject,
                                SimElementMeta {
                                    value: non_empty(&m.sender),
                                    ..Default::default()
                                },
                            );
                        }
                    }
                    if let Some(idx) = self.selected_message_index() {
                        let body = self.mail["E2E Inbox"][idx].body.as_str();
                        add("AXButton", "Reply", SimElementMeta::default());
                        add("AXButton", "Forward", SimElementMeta::default());
                        add("AXMenuButton", "Move to", SimElementMeta::default());
                        for url in extract_urls(body) {
                            add("AXLink", url, SimElementMeta::default());
                        }
                    }
                }
                "Safari" => {
                    let addr_val = if ui.focus.as_deref() == Some("address") {
                        ui.buffer.as_str()
                    } else {
                        self.safari.url.as_deref().unwrap_or("")
                    };
                    add(
                        "AXTextField",
                        "Address and search",
                        SimElementMeta {
                            value: non_empty(addr_val),
                            ..Default::default()
                        },
                    );
                    if ui.sheet.as_deref() == Some("bookmark") {
                        add(
                            "AXButton",
                            "Add",
                            SimElementMeta {
                                layer: Some("sheet".into()),
                                ..Default::default()
                            },
                        );
                    } else if self.safari.loading_until.is_none()
                        && let Some(page) = self.site_page_cached(self.safari.url.as_deref())
                    {
                        for it in &page.items {
                            if matches!(
                                it.role.as_str(),
                                "AXTextField" | "AXTextArea" | "AXSecureTextField"
                            ) {
                                let value = if it.role == "AXSecureTextField" {
                                    None
                                } else {
                                    self.safari.form.get(&it.field).and_then(|v| non_empty(v))
                                };
                                add(
                                    &it.role,
                                    &it.name,
                                    SimElementMeta {
                                        value,
                                        ..Default::default()
                                    },
                                );
                            } else {
                                add(&it.role, &it.name, SimElementMeta::default());
                            }
                        }
                    }
                }
                "Calendar" => {
                    if let Some(inv) = &ui.invite {
                        add(
                            "AXTextField",
                            "Add Invitees",
                            SimElementMeta {
                                value: non_empty(&ui.buffer),
                                layer: Some("popover".into()),
                                ..Default::default()
                            },
                        );
                        if !inv.emails.is_empty() {
                            add(
                                "AXButton",
                                "Send",
                                SimElementMeta {
                                    layer: Some("popover".into()),
                                    ..Default::default()
                                },
                            );
                        }
                    }
                    for e in &self.events {
                        add(
                            "AXCell",
                            &e.title,
                            SimElementMeta {
                                value: Some(format!("{} {}", e.date, e.start)),
                                ..Default::default()
                            },
                        );
                    }
                }
                "Notes" => {
                    for n in &self.notes {
                        add("AXRow", &n.title, SimElementMeta::default());
                    }
                    if let Some(idx) = self.selected_note_index() {
                        let body = self.notes[idx].body.as_str();
                        add(
                            "AXTextArea",
                            "Note body",
                            SimElementMeta {
                                value: non_empty(tail_chars(body, 60)),
                                ..Default::default()
                            },
                        );
                    }
                }
                "System Settings" => {
                    for &pane in SETTINGS_PANES {
                        add("AXRow", pane, SimElementMeta::default());
                    }
                }
                "Terminal" => {
                    add(
                        "AXTextArea",
                        "shell",
                        SimElementMeta {
                            value: non_empty(&ui.buffer),
                            ..Default::default()
                        },
                    );
                }
                EDITOR => {
                    if let Some(panel) = &ui.panel {
                        if panel.goto {
                            add(
                                "AXTextField",
                                "Go to the folder",
                                SimElementMeta {
                                    value: non_empty(&ui.buffer),
                                    layer: Some("sheet".into()),
                                    ..Default::default()
                                },
                            );
                        }
                        add(
                            "AXButton",
                            "Open",
                            SimElementMeta {
                                layer: Some("sheet".into()),
                                ..Default::default()
                            },
                        );
                        add(
                            "AXButton",
                            "Cancel",
                            SimElementMeta {
                                layer: Some("sheet".into()),
                                ..Default::default()
                            },
                        );
                    }
                }
                _ => {}
            }
        }

        if let Some(faults) = &self.faults {
            let mut fault_rows = faults
                .dialog_elements()
                .into_iter()
                .map(|fe| {
                    (
                        fe.key,
                        fe.role,
                        SimElementMeta {
                            title: fe.title,
                            value: fe.value,
                            dialog: fe.dialog,
                            layer: fe.layer,
                        },
                    )
                })
                .collect::<Vec<_>>();
            fault_rows.append(&mut raw);
            raw = fault_rows;
        }

        raw.into_iter()
            .take(MAX_TABLE_ELEMENTS)
            .enumerate()
            .map(|(i, (k, role, meta))| {
                let col = (i / ROWS_PER_COL) as i32;
                let row = (i % ROWS_PER_COL) as i32;
                (
                    k,
                    SimElement {
                        role,
                        x: LEFT + col * (COL_W + 20),
                        y: TOP + row * ROW_H,
                        w: COL_W,
                        h: ROW_H - 4,
                        title: meta.title,
                        value: meta.value,
                        dialog: meta.dialog,
                        layer: meta.layer,
                    },
                )
            })
            .collect()
    }

    /// Returns the numbered `ax.elements` table (`simui.table`).
    pub fn element_table(&mut self, ids: &mut ElementIds) -> Vec<TableEntry> {
        let elements = self.elements();
        let mut seen = HashSet::with_capacity(elements.len());
        let mut out = Vec::with_capacity(elements.len());
        for (k, el) in elements {
            if !seen.contains(&k) {
                let n = ids.get(&k);
                seen.insert(k);
                out.push(TableEntry { n, element: el });
            }
        }
        out
    }

    /// Returns the element key under pixel `(x, y)`, or `None`.
    pub fn element_at(&mut self, x: f64, y: f64) -> Option<String> {
        for (k, el) in self.elements() {
            if x >= f64::from(el.x)
                && x < f64::from(el.x + el.w)
                && y >= f64::from(el.y)
                && y < f64::from(el.y + el.h)
            {
                return Some(k);
            }
        }
        None
    }

    /// Returns the center pixel `(cx, cy)` of element `k`, or `None`.
    pub fn element_center(&mut self, k: &str) -> Option<(i32, i32)> {
        self.elements()
            .into_iter()
            .find(|(kk, _)| kk == k)
            .map(|(_, el)| (el.x + el.w / 2, el.y + el.h / 2))
    }

    fn taken_by_fault(&self) -> bool {
        match &self.faults {
            Some(f) => f.dialog_up() || (f.stolen() && self.front.as_deref() == Some(f.thief())),
            None => false,
        }
    }

    /// Presses an element by key (`simui.press_element`).
    pub fn press_element(&mut self, k: &str) -> Result<(), &'static str> {
        let visible = self.elements();
        if !visible.iter().any(|(kk, _)| kk == k) {
            return Err("stale_target");
        }
        let mut parts = k.splitn(3, '|');
        let app = parts.next().unwrap_or("");
        let role = parts.next().unwrap_or("");
        let name = parts.next().unwrap_or("");

        if app == "Fault" {
            let mutation = self.faults.as_mut().and_then(|f| f.press_dialog(name));
            if let Some(m) = mutation {
                self.mutations.push(m);
            }
            self.changed();
            return Ok(());
        }
        if self.faults.as_ref().is_some_and(|f| f.dialog_up()) {
            return Ok(());
        }
        if matches!(role, "AXTextField" | "AXTextArea" | "AXSecureTextField") {
            self.ui.focus = Some(k.to_string());
            if app == "Safari" && name == "Address and search" {
                self.ui.focus = Some("address".to_string());
                self.ui.buffer.clear();
            }
            self.changed();
            return Ok(());
        }

        match app {
            "Finder" => {
                if role == "AXRow" {
                    self.ui
                        .selected
                        .insert("Finder".to_string(), name.to_string());
                    self.ui.focus = Some("list".to_string());
                } else if name == "Empty Trash" {
                    self.empty_trash();
                } else if name == "Cancel" {
                    self.ui.dialog = None;
                }
            }
            "Mail" => {
                if role == "AXRow" && name.starts_with("mailbox ") {
                    // Showing another mailbox is not modeled.
                } else if role == "AXRow" {
                    self.ui
                        .selected
                        .insert("Mail".to_string(), name.to_string());
                    self.ui.focus = Some("list".to_string());
                } else if name == "Send" {
                    self.mail_send();
                } else if name == "Reply" {
                    self.mail_reply(false);
                } else if name == "Forward" {
                    self.mail_reply(true);
                } else if name == "Move to" {
                    self.ui.menu = Some("move_to".to_string());
                } else if role == "AXMenuItem" {
                    self.ui.menu = None;
                    if let Some(idx) = self.selected_message_index() {
                        let subject = self.mail["E2E Inbox"][idx].subject.clone();
                        let _ = self.mail_move(&subject, name);
                        self.ui.selected.remove("Mail");
                        self.mutated(format!("mail_move {subject} {name}"));
                    }
                } else if role == "AXLink" {
                    self.safari_go(name.to_string());
                }
            }
            "Safari" => {
                if role == "AXButton" && self.ui.sheet.as_deref() == Some("bookmark") {
                    self.safari_bookmark();
                } else {
                    let item = self
                        .site_page_cached(self.safari.url.as_deref())
                        .and_then(|p| {
                            p.items
                                .iter()
                                .find(|it| it.name == name && it.role == role)
                                .cloned()
                        });
                    let Some(item) = item else {
                        return Err("stale_target");
                    };
                    if role == "AXLink" {
                        let base = self.safari.url.as_deref().unwrap_or("");
                        let next = url_join(base, &item.href);
                        self.safari_go(next);
                    } else if role == "AXButton" {
                        self.safari_submit(item.form.as_ref());
                    }
                }
            }
            "Calendar" => {
                if role == "AXCell" {
                    self.ui
                        .selected
                        .insert("Calendar".to_string(), name.to_string());
                    self.ui.focus = Some("list".to_string());
                } else if name == "Send"
                    && let Some(inv) = self.ui.invite.take()
                    && let Some(ev) = self.events.iter_mut().find(|e| e.title == inv.title)
                {
                    ev.attendees.extend(inv.emails);
                    let title = ev.title.clone();
                    self.mutated(format!("invite {title}"));
                }
            }
            "Notes" => {
                if role == "AXRow" {
                    self.ui
                        .selected
                        .insert("Notes".to_string(), name.to_string());
                    self.ui.focus = Some("list".to_string());
                }
            }
            "System Settings" => {
                self.titles
                    .insert("System Settings".to_string(), name.to_string());
            }
            EDITOR if self.ui.panel.is_some() => {
                if name == "Open" {
                    self.editor_panel_open();
                } else if name == "Cancel" {
                    self.ui.panel = None;
                }
            }
            _ => {}
        }

        self.changed();
        Ok(())
    }

    /// Types text into an optional target element key or the focused control.
    pub fn type_text(&mut self, text: &str, into: Option<&str>) {
        if let Some(target) = into
            && self.press_element(target).is_err()
        {
            return;
        }
        if let Some(faults) = self.faults.as_mut()
            && let Some((_msg, default, _edit)) = faults.dialog_info()
            && text.chars().any(|ch| ch == ' ' || ch == '\n' || ch == '\r')
        {
            let mutation = faults.press_dialog(&default);
            if let Some(m) = mutation {
                self.mutations.push(m);
            }
            self.changed();
            return;
        }
        if self.taken_by_fault() {
            return;
        }

        let focus = self.ui.focus.clone();
        let buffer_mode = matches!(self.ui.sheet.as_deref(), Some("spotlight" | "goto"))
            || focus.as_deref() == Some("address")
            || self.front.as_deref() == Some("Terminal")
            || self.ui.rename.is_some()
            || self.ui.invite.is_some();

        if buffer_mode {
            self.ui.buffer.push_str(text);
        } else if let Some(ref f) = focus
            && f.starts_with("Mail|")
            && let Some(c) = self.ui.compose.as_mut()
        {
            let field = f.splitn(3, '|').nth(2).unwrap_or("");
            match field {
                "To:" => c.to.push_str(text),
                "Subject:" => c.subject.push_str(text),
                "Message body" => c.body.push_str(text),
                _ => {}
            }
        } else if let Some(ref f) = focus
            && f.starts_with("Safari|")
        {
            let name = f.splitn(3, '|').nth(2).unwrap_or("");
            let field = self
                .site_page_cached(self.safari.url.as_deref())
                .and_then(|p| p.items.iter().find(|it| it.name == name))
                .map(|it| it.field.clone());
            if let Some(field_name) = field {
                self.safari
                    .form
                    .entry(field_name)
                    .or_default()
                    .push_str(text);
            }
        } else if matches!(
            focus.as_deref(),
            Some("Notes|AXTextArea|Note body" | "Notes|body")
        ) {
            if let Some(idx) = self.selected_note_index() {
                let title = {
                    let n = &mut self.notes[idx];
                    n.body.push_str(text);
                    if n.is_new {
                        n.title = n.body.split('\n').next().unwrap_or("").to_string();
                        self.ui
                            .selected
                            .insert("Notes".to_string(), n.title.clone());
                    }
                    n.title.clone()
                };
                self.mutated(format!("note_edit {title}"));
            }
        } else if self.front.as_deref() == Some(EDITOR)
            && self.ui.panel.as_ref().is_some_and(|p| p.goto)
        {
            self.ui.buffer.push_str(text);
        }

        self.changed();
    }

    /// Dispatches a key chord (`simui.press_keys`).
    pub fn press_keys(&mut self, keys: &[&str]) {
        if let Some(faults) = self.faults.as_mut()
            && let Some(maybe_mut) = faults.dialog_key(keys)
        {
            if let Some(m) = maybe_mut {
                self.mutations.push(m);
            }
            self.changed();
            return;
        }
        let chord = normalize_chord(keys);
        let is_global_escape =
            chord_eq(&chord, &["cmd", "tab"]) || chord_eq(&chord, &["cmd", "space"]);
        if self.taken_by_fault() && !is_global_escape {
            return;
        }

        if chord_eq(&chord, &["cmd", "space"]) {
            self.ui.sheet = Some("spotlight".to_string());
            self.ui.buffer.clear();
            self.ui.focus = None;
        } else if chord_eq(&chord, &["cmd", "tab"]) {
            let cur = self.front.as_deref();
            let prev = self
                .front_history
                .iter()
                .rev()
                .find(|a| Some(a.as_str()) != cur && self.running.contains(a.as_str()))
                .cloned();
            if let Some(target) = prev {
                self.open_app(&target);
            }
        } else if chord_eq(&chord, &["cmd", "q"]) {
            if let Some(app) = self.front.clone() {
                self.quit_app(&app);
            }
        } else if chord_eq(&chord, &["escape"]) {
            self.ui.clear_on_escape();
        } else if self.ui.sheet.as_deref() == Some("spotlight") {
            self.spotlight_keys(&chord);
        } else {
            match self.front.as_deref() {
                Some("Finder") => self.finder_keys(&chord),
                Some("Mail") => self.mail_keys(&chord),
                Some("Safari") => self.safari_keys(&chord),
                Some("Calendar") => self.calendar_keys(&chord),
                Some("Notes") => self.notes_keys(&chord),
                Some("Terminal") => {
                    if chord_eq(&chord, &["return"]) {
                        self.terminal_run();
                    } else if chord_eq(&chord, &["delete"]) {
                        self.ui.buffer.pop();
                    }
                }
                Some(EDITOR) => self.editor_keys(&chord),
                _ => {}
            }
        }

        self.changed();
    }

    fn spotlight_keys(&mut self, chord: &[&str]) {
        if chord_eq(chord, &["return"]) {
            let text = self.ui.buffer.trim();
            let matched = if text.is_empty() {
                None
            } else {
                APPS.iter().copied().find(|&a| {
                    text.eq_ignore_ascii_case(a) || text.eq_ignore_ascii_case(app_name(a))
                })
            };
            self.ui.sheet = None;
            self.ui.buffer.clear();
            if let Some(a) = matched {
                self.open_app(a);
            }
        } else if chord_eq(chord, &["delete"]) {
            self.ui.buffer.pop();
        }
    }

    fn finder_keys(&mut self, chord: &[&str]) {
        let here = self
            .finder_path
            .as_deref()
            .and_then(|rel| self.path(&format!("~/{rel}")).ok());
        let sel = self.finder_selected();

        if self.ui.sheet.as_deref() == Some("goto") {
            if chord_eq(chord, &["return"]) {
                let target = self.ui.buffer.trim().to_string();
                self.ui.sheet = None;
                self.ui.buffer.clear();
                if target.starts_with("~/")
                    && self.path(&target).map(|p| p.is_dir()).unwrap_or(false)
                {
                    let _ = self.open_file(&target, None);
                }
            } else if chord_eq(chord, &["delete"]) {
                self.ui.buffer.pop();
            }
            return;
        }

        if let Some(old) = self.ui.rename.clone() {
            if chord_eq(chord, &["return"]) {
                let new_name = self.ui.buffer.trim().to_string();
                self.ui.rename = None;
                self.ui.buffer.clear();
                if !new_name.is_empty()
                    && new_name != old
                    && let Some(dir) = here
                    && !dir.join(&new_name).exists()
                    && fs::rename(dir.join(&old), dir.join(&new_name)).is_ok()
                {
                    self.ui
                        .selected
                        .insert("Finder".to_string(), new_name.clone());
                    self.mutated(format!("rename {old} {new_name}"));
                }
            } else if chord_eq(chord, &["delete"]) {
                self.ui.buffer.pop();
            }
            return;
        }

        if chord_eq(chord, &["cmd", "shift", "g"]) {
            self.ui.sheet = Some("goto".to_string());
            self.ui.buffer.clear();
        } else if chord_eq(chord, &["cmd", "shift", "n"])
            && let Some(dir) = here
        {
            let mut name = "untitled folder".to_string();
            let mut i = 2usize;
            while dir.join(&name).exists() {
                name = format!("untitled folder {i}");
                i += 1;
            }
            if fs::create_dir(dir.join(&name)).is_ok() {
                self.ui.selected.insert("Finder".to_string(), name.clone());
                self.ui.rename = Some(name.clone());
                self.ui.buffer.clear();
                self.mutated(format!("new_folder {name}"));
            }
        } else if chord_eq(chord, &["return"])
            && let Some(ref p) = sel
            && let Some(n) = p.file_name().map(|s| s.to_string_lossy().into_owned())
        {
            self.ui.rename = Some(n);
            self.ui.buffer.clear();
        } else if chord_eq(chord, &["cmd", "d"])
            && let Some(ref p) = sel
            && p.is_file()
        {
            let stem = p
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            let ext = p
                .extension()
                .map(|e| format!(".{}", e.to_string_lossy()))
                .unwrap_or_default();
            let copy_path = p.with_file_name(format!("{stem} copy{ext}"));
            if let Ok(bytes) = fs::read(p)
                && fs::write(&copy_path, bytes).is_ok()
                && let Some(n) = p.file_name().map(|s| s.to_string_lossy().into_owned())
            {
                self.mutated(format!("duplicate {n}"));
            }
        } else if chord_eq(chord, &["cmd", "c"])
            && let Some(ref p) = sel
        {
            self.ui.file_clip = Some(self.rel_home(p));
        } else if chord_eq(chord, &["cmd", "option", "v"])
            && let Some(clip) = self.ui.file_clip.take()
            && let Some(dir) = here
        {
            if let Ok(src) = self.path(&clip)
                && src.exists()
                && let Some(name) = src.file_name().map(|s| s.to_string_lossy().into_owned())
            {
                let dst = dir.join(&name);
                if !dst.exists() && fs::rename(&src, &dst).is_ok() {
                    self.mutated(format!("move {name}"));
                }
            }
        } else if chord_eq(chord, &["cmd", "option", "p"]) {
            let on = self.get_default("com.apple.finder", "ShowPathbar") == Some("1");
            let val = if on { "false" } else { "true" };
            let _ = self.set_default(
                "com.apple.finder",
                "ShowPathbar",
                Some(val),
                DefaultKind::Bool,
            );
        } else if chord_eq(chord, &["cmd", "delete"])
            && let Some(ref p) = sel
        {
            let rel = self.rel_home(p);
            if self.trash(&rel).is_ok() {
                let name = p
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                self.ui.selected.remove("Finder");
                self.mutated(format!("trash {name}"));
            }
        } else if chord_eq(chord, &["cmd", "shift", "delete"]) {
            self.ui.dialog = Some("empty_trash".to_string());
        } else if chord_eq(chord, &["cmd", "down"])
            && let Some(ref p) = sel
            && p.is_dir()
        {
            let rel = self.rel_home(p);
            let _ = self.open_file(&rel, None);
        }
    }

    fn empty_trash(&mut self) {
        let trash = self.home.join(".Trash");
        if let Ok(rd) = fs::read_dir(&trash) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    let _ = fs::remove_dir_all(p);
                } else {
                    let _ = fs::remove_file(p);
                }
            }
        }
        self.ui.dialog = None;
        self.mutated("empty_trash".to_string());
    }

    fn mail_compose(&mut self, to: &str, subject: &str, body: &str, focus: &str) {
        self.ui.compose = Some(SimCompose {
            to: to.to_string(),
            subject: subject.to_string(),
            body: body.to_string(),
        });
        let role = if focus == "Message body" {
            "AXTextArea"
        } else {
            "AXTextField"
        };
        self.ui.focus = Some(element_key("Mail", role, focus));
    }

    fn mail_reply(&mut self, forward: bool) {
        let Some(idx) = self.selected_message_index() else {
            return;
        };
        let msg = self.mail["E2E Inbox"][idx].clone();
        if forward {
            self.mail_compose(
                "",
                &format!("Fwd: {}", msg.subject),
                &format!("\n\n{}", msg.body),
                "To:",
            );
        } else {
            self.mail_compose(
                &msg.sender,
                &format!("Re: {}", msg.subject),
                "",
                "Message body",
            );
        }
    }

    fn mail_send(&mut self) {
        let Some(c) = self.ui.compose.clone() else {
            return;
        };
        if c.to.is_empty() {
            return;
        }
        let subject = c.subject.clone();
        self.sent.push(SimMailDraft {
            to: c.to,
            subject: c.subject,
            body: c.body,
        });
        self.drafts.retain(|d| d.subject != subject);
        self.ui.compose = None;
        self.ui.focus = None;
        self.mutated(format!("send {subject}"));
    }

    fn mail_keys(&mut self, chord: &[&str]) {
        let sel_idx = self.selected_message_index();
        if chord_eq(chord, &["cmd", "n"]) {
            self.mail_compose("", "", "", "To:");
        } else if chord_eq(chord, &["cmd", "r"]) && sel_idx.is_some() {
            self.mail_reply(false);
        } else if chord_eq(chord, &["cmd", "shift", "f"]) && sel_idx.is_some() {
            self.mail_reply(true);
        } else if chord_eq(chord, &["cmd", "shift", "d"]) {
            self.mail_send();
        } else if chord_eq(chord, &["cmd", "s"])
            && let Some(c) = self.ui.compose.clone()
        {
            self.drafts.retain(|d| d.subject != c.subject);
            let subject = c.subject.clone();
            self.mail_draft(&c.to, &c.subject, &c.body);
            self.mutated(format!("save_draft {subject}"));
        } else if chord_eq(chord, &["tab"]) && self.ui.compose.is_some() {
            let order = ["To:", "Subject:", "Message body"];
            let cur = self
                .ui
                .focus
                .as_deref()
                .and_then(|f| f.rsplit('|').next())
                .unwrap_or("");
            let next = order
                .iter()
                .position(|&s| s == cur)
                .map(|i| order[(i + 1) % order.len()])
                .unwrap_or("To:");
            let role = if next == "Message body" {
                "AXTextArea"
            } else {
                "AXTextField"
            };
            self.ui.focus = Some(element_key("Mail", role, next));
        } else if chord_eq(chord, &["return"])
            && self
                .ui
                .focus
                .as_deref()
                .is_some_and(|f| f.ends_with("Message body"))
            && let Some(c) = self.ui.compose.as_mut()
        {
            c.body.push('\n');
        } else if chord_eq(chord, &["delete"])
            && self.ui.focus.as_deref() == Some("list")
            && let Some(idx) = sel_idx
        {
            let subject = self
                .mail
                .get_mut("E2E Inbox")
                .expect("E2E Inbox exists")
                .remove(idx)
                .subject;
            self.ui.selected.remove("Mail");
            self.mutated(format!("mail_delete {subject}"));
        } else if chord_eq(chord, &["cmd", "control", "a"])
            && let Some(idx) = sel_idx
        {
            let subject = self.mail["E2E Inbox"][idx].subject.clone();
            let _ = self.mail_move(&subject, "Archive");
            self.ui.selected.remove("Mail");
            self.mutated(format!("mail_move {subject} Archive"));
        }
    }

    fn safari_keys(&mut self, chord: &[&str]) {
        if self.ui.sheet.as_deref() == Some("bookmark") {
            if chord_eq(chord, &["return"]) {
                self.safari_bookmark();
            }
            return;
        }
        if chord_eq(chord, &["cmd", "l"]) {
            self.ui.focus = Some("address".to_string());
            self.ui.buffer.clear();
        } else if chord_eq(chord, &["cmd", "t"]) {
            self.safari.url = None;
            self.titles
                .insert("Safari".to_string(), "Start Page".to_string());
            self.ui.focus = Some("address".to_string());
            self.ui.buffer.clear();
        } else if chord_eq(chord, &["cmd", "["]) {
            if self.safari.history.len() >= 2 {
                self.safari.history.pop();
                if let Some(back) = self.safari.history.pop() {
                    self.safari_go(back);
                }
            }
        } else if chord_eq(chord, &["cmd", "d"]) && self.safari.url.is_some() {
            self.ui.sheet = Some("bookmark".to_string());
        } else if chord_eq(chord, &["cmd", "c"]) && self.ui.focus.as_deref() == Some("address") {
            self.clipboard = self.safari.url.clone().unwrap_or_default();
        } else if chord_eq(chord, &["return"]) && self.ui.focus.as_deref() == Some("address") {
            let text = self.ui.buffer.trim().to_string();
            self.ui.buffer.clear();
            if !text.is_empty() {
                let target = if text.contains("://") {
                    text
                } else {
                    format!("https://{text}")
                };
                self.safari_go(target);
            }
        } else {
            let focus = self.ui.focus.clone().unwrap_or_default();
            let ret_submit = chord_eq(chord, &["return"])
                && (focus.starts_with("Safari|AXTextField")
                    || focus.starts_with("Safari|AXSecureTextField"));
            let cmd_ret_submit = chord_eq(chord, &["cmd", "return"])
                && (focus.starts_with("Safari|AXText")
                    || focus.starts_with("Safari|AXSecureTextField"));
            if ret_submit || cmd_ret_submit {
                let name = focus.splitn(3, '|').nth(2).unwrap_or("");
                let form = self
                    .site_page_cached(self.safari.url.as_deref())
                    .and_then(|p| p.items.iter().find(|it| it.name == name))
                    .and_then(|it| it.form.clone());
                if form.is_some() {
                    self.safari_submit(form.as_ref());
                }
            } else if chord_eq(chord, &["delete"]) && focus == "address" {
                self.ui.buffer.pop();
            }
        }
    }

    fn safari_bookmark(&mut self) {
        let title = self
            .site_page_cached(self.safari.url.as_deref())
            .map(|p| p.title.clone())
            .unwrap_or_default();
        let url = self.safari.url.clone().unwrap_or_default();
        self.safari.bookmarks.push(SimBookmark { title, url });
        self.ui.sheet = None;
        self.mutated("bookmark".to_string());
    }

    fn safari_submit(&mut self, form: Option<&SiteForm>) {
        let Some(form) = form else {
            return;
        };
        let fields = self
            .site_page_cached(self.safari.url.as_deref())
            .map(|p| {
                p.items
                    .iter()
                    .filter(|it| {
                        it.form.as_ref().is_some_and(|f| f.id == form.id) && !it.field.is_empty()
                    })
                    .map(|it| it.field.clone())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let mut query = String::new();
        for (i, f) in fields.iter().enumerate() {
            if i > 0 {
                query.push('&');
            }
            let val = self.safari.form.get(f).map(String::as_str).unwrap_or("");
            url_encode_into(f, &mut query);
            query.push('=');
            url_encode_into(val, &mut query);
        }
        let base = self.safari.url.as_deref().unwrap_or("");
        let action = url_join(base, &form.action);
        let next = if query.is_empty() {
            action
        } else {
            format!("{action}?{query}")
        };
        self.mutated(format!("submit {}", form.action));
        self.safari_go(next);
    }

    fn calendar_keys(&mut self, chord: &[&str]) {
        let title = self.ui.selected.get("Calendar").cloned();
        if let Some(inv) = self.ui.invite.as_mut() {
            if chord_eq(chord, &["return"]) {
                let email = self.ui.buffer.trim().to_string();
                if !email.is_empty() {
                    inv.emails.push(email);
                    self.ui.buffer.clear();
                }
            } else if chord_eq(chord, &["delete"]) {
                self.ui.buffer.pop();
            }
            return;
        }
        if chord_eq(chord, &["delete"])
            && self.ui.focus.as_deref() == Some("list")
            && let Some(t) = title
        {
            self.event_delete(&t);
            self.ui.selected.remove("Calendar");
            self.mutated(format!("event_delete {t}"));
        } else if chord_eq(chord, &["cmd", "i"])
            && let Some(t) = title
        {
            self.ui.invite = Some(SimInvite {
                title: t,
                emails: Vec::new(),
            });
            self.ui.buffer.clear();
        }
    }

    fn notes_keys(&mut self, chord: &[&str]) {
        if chord_eq(chord, &["cmd", "n"]) {
            let title = "New Note".to_string();
            self.notes.push(SimNote {
                title: title.clone(),
                body: String::new(),
                folder: "Notes".to_string(),
                is_new: true,
            });
            self.ui.selected.insert("Notes".to_string(), title);
            self.ui.focus = Some("Notes|body".to_string());
            self.mutated("note_new".to_string());
            return;
        }
        let Some(idx) = self.selected_note_index() else {
            return;
        };
        let in_body = matches!(
            self.ui.focus.as_deref(),
            Some("Notes|body" | "Notes|AXTextArea|Note body")
        );
        if chord_eq(chord, &["cmd", "down"]) || chord_eq(chord, &["tab"]) {
            self.ui.focus = Some("Notes|body".to_string());
        } else if chord_eq(chord, &["return"]) && in_body {
            self.type_text("\n", None);
        } else if chord_eq(chord, &["cmd", "v"]) && in_body {
            let clip = self.clipboard.clone();
            self.type_text(&clip, None);
        } else if chord_eq(chord, &["delete"]) && self.ui.focus.as_deref() == Some("list") {
            let title = self.notes[idx].title.clone();
            self.note_delete(&title);
            self.ui.selected.remove("Notes");
            self.mutated(format!("note_delete {title}"));
        }
    }

    fn terminal_run(&mut self) {
        let line = std::mem::take(&mut self.ui.buffer);
        if let Some(target) = parse_terminal_mkdir(&line)
            && self.make_dir(&target).is_ok()
        {
            self.mutated(format!("mkdir {target}"));
        }
    }

    fn editor_keys(&mut self, chord: &[&str]) {
        if chord_eq(chord, &["cmd", "o"]) {
            self.ui.panel = Some(SimEditorPanel::default());
            self.ui.buffer.clear();
            return;
        }
        let Some((is_goto, has_path)) = self.ui.panel.as_ref().map(|p| (p.goto, p.path.is_some()))
        else {
            return;
        };
        if chord_eq(chord, &["cmd", "shift", "g"]) {
            if let Some(panel) = self.ui.panel.as_mut() {
                panel.goto = true;
            }
            self.ui.buffer.clear();
        } else if chord_eq(chord, &["return"]) && is_goto {
            let trimmed = self.ui.buffer.trim().to_string();
            if let Some(panel) = self.ui.panel.as_mut() {
                panel.goto = false;
                panel.path = Some(trimmed);
            }
            self.ui.buffer.clear();
        } else if chord_eq(chord, &["return"]) && has_path {
            self.editor_panel_open();
        } else if chord_eq(chord, &["delete"]) && is_goto {
            self.ui.buffer.pop();
        }
    }

    fn editor_panel_open(&mut self) {
        let path = self.ui.panel.take().and_then(|p| p.path);
        if let Some(p) = path
            && p.starts_with("~/")
            && self.path(&p).map(|fp| fp.is_file()).unwrap_or(false)
        {
            let _ = self.open_file(&p, Some(EDITOR));
        }
    }
}

// ---------------------------------------------------------------------------
// Element IDs & table types (freefall/scripts/e2e/simui.py)
// ---------------------------------------------------------------------------

/// Formats a stable element key `"{app}|{role}|{name}"`.
#[must_use]
pub fn element_key(app: &str, role: &str, name: &str) -> String {
    format!("{app}|{role}|{name}")
}

/// Optional metadata fields attached to a simulated element.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimElementMeta {
    pub title: Option<String>,
    pub value: Option<String>,
    pub dialog: Option<String>,
    pub layer: Option<String>,
}

/// A positioned element on the simulated screen.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimElement {
    pub role: String,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub title: Option<String>,
    pub value: Option<String>,
    pub dialog: Option<String>,
    pub layer: Option<String>,
}

/// One numbered entry in the `ax.elements` table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableEntry {
    pub n: usize,
    pub element: SimElement,
}

/// Stable 1-based element numbering for one simulated case (`simui.Ids`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElementIds {
    map: BTreeMap<String, usize>,
}

impl ElementIds {
    /// Creates an empty ID map.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the stable 1-based ID for `key`, allocating one if unseen.
    pub fn get(&mut self, key: &str) -> usize {
        if let Some(&id) = self.map.get(key) {
            return id;
        }
        let next = self.map.len() + 1;
        self.map.insert(key.to_string(), next);
        next
    }

    /// Reverse lookup from element number back to its key.
    #[must_use]
    pub fn key_of(&self, n: usize) -> Option<&str> {
        self.map
            .iter()
            .find(|(_, v)| **v == n)
            .map(|(k, _)| k.as_str())
    }

    /// Rewrites `#{app|role|name}` references in `line` to `#n` (`Ids.resolve`).
    pub fn resolve(&mut self, line: &str) -> String {
        let mut out = String::with_capacity(line.len());
        let mut rest = line;
        while let Some(start) = rest.find("#{") {
            out.push_str(&rest[..start]);
            let after = &rest[start + 2..];
            if let Some(end) = after.find('}') {
                let inner = &after[..end];
                let mut parts = inner.split('|');
                let valid = matches!(
                    (parts.next(), parts.next(), parts.next(), parts.next()),
                    (Some(a), Some(r), Some(n), None) if !a.is_empty() && !r.is_empty() && !n.is_empty()
                );
                if valid {
                    let id = self.get(inner);
                    out.push('#');
                    let _ = write!(out, "{id}");
                    rest = &after[end + 1..];
                    continue;
                }
            }
            out.push_str("#{");
            rest = after;
        }
        out.push_str(rest);
        out
    }
}

// ---------------------------------------------------------------------------
// Minimal test-site HTML parser (simui._Page)
// ---------------------------------------------------------------------------

/// Form metadata attached to parsed input/button elements on a test-site page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SiteForm {
    pub id: usize,
    pub action: String,
}

/// An actionable link, input field, or button parsed from a test-site HTML page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SiteItem {
    pub role: String,
    pub name: String,
    pub href: String,
    pub field: String,
    pub form: Option<SiteForm>,
}

/// Parsed representation of a local test-site HTML page.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SitePage {
    pub title: String,
    pub items: Vec<SiteItem>,
}

impl SitePage {
    /// Parses `<title>`, `<a>`, `<button>`, `<form>`, `<label>`, `<input>`, and `<textarea>`
    /// elements in document order (`simui._Page`).
    #[must_use]
    pub fn parse(html: &str) -> Self {
        let mut page = Self::default();
        let mut in_tag: Option<&'static str> = None;
        let mut cur_href = String::new();
        let mut cur_text = String::new();
        let mut in_label = false;
        let mut label_text = String::new();
        let mut cur_form: Option<SiteForm> = None;
        let mut form_count = 0usize;

        let mut rest = html;
        while let Some(lt) = rest.find('<') {
            if in_tag.is_some() || in_label {
                let raw_chunk = &rest[..lt];
                if !raw_chunk.is_empty() {
                    let text_chunk = decode_html_entities(raw_chunk);
                    if in_tag.is_some() {
                        cur_text.push_str(&text_chunk);
                    }
                    if in_label {
                        label_text.push_str(&text_chunk);
                    }
                }
            }
            let after_lt = &rest[lt + 1..];
            let Some(gt) = after_lt.find('>') else {
                break;
            };
            let raw_tag = after_lt[..gt].trim();
            rest = &after_lt[gt + 1..];

            if raw_tag.starts_with('!') || raw_tag.starts_with('?') {
                continue;
            }
            if let Some(closing) = raw_tag.strip_prefix('/') {
                let name = closing.split_whitespace().next().unwrap_or("");
                if name.eq_ignore_ascii_case("title") {
                    if in_tag == Some("title") {
                        page.title = cur_text.trim().to_string();
                        in_tag = None;
                    }
                } else if name.eq_ignore_ascii_case("a") {
                    if in_tag == Some("a") {
                        page.items.push(SiteItem {
                            role: "AXLink".to_string(),
                            name: cur_text.trim().to_string(),
                            href: std::mem::take(&mut cur_href),
                            field: String::new(),
                            form: None,
                        });
                        in_tag = None;
                    }
                } else if name.eq_ignore_ascii_case("button") {
                    if in_tag == Some("button") {
                        page.items.push(SiteItem {
                            role: "AXButton".to_string(),
                            name: cur_text.trim().to_string(),
                            href: String::new(),
                            field: String::new(),
                            form: cur_form.clone(),
                        });
                        in_tag = None;
                    }
                } else if name.eq_ignore_ascii_case("label") {
                    in_label = false;
                } else if name.eq_ignore_ascii_case("form") {
                    cur_form = None;
                }
                continue;
            }

            let stripped = raw_tag.trim_end_matches('/').trim();
            let (tag_name, attrs_str) = match stripped.find(|c: char| c.is_ascii_whitespace()) {
                Some(idx) => (&stripped[..idx], &stripped[idx..]),
                None => (stripped, ""),
            };

            if tag_name.eq_ignore_ascii_case("title") {
                in_tag = Some("title");
                cur_text.clear();
            } else if tag_name.eq_ignore_ascii_case("a") {
                let mut attrs = parse_html_attrs(attrs_str);
                in_tag = Some("a");
                cur_text.clear();
                cur_href = attrs.remove("href").unwrap_or_default();
            } else if tag_name.eq_ignore_ascii_case("button") {
                in_tag = Some("button");
                cur_text.clear();
            } else if tag_name.eq_ignore_ascii_case("form") {
                let mut attrs = parse_html_attrs(attrs_str);
                form_count += 1;
                cur_form = Some(SiteForm {
                    id: form_count,
                    action: attrs.remove("action").unwrap_or_default(),
                });
            } else if tag_name.eq_ignore_ascii_case("label") {
                in_label = true;
                label_text.clear();
            } else if tag_name.eq_ignore_ascii_case("input")
                || tag_name.eq_ignore_ascii_case("textarea")
            {
                let mut attrs = parse_html_attrs(attrs_str);
                let role = if tag_name.eq_ignore_ascii_case("textarea") {
                    "AXTextArea"
                } else {
                    let kind = attrs.get("type").map(String::as_str).unwrap_or("text");
                    if kind.eq_ignore_ascii_case("hidden") {
                        continue;
                    }
                    if kind.eq_ignore_ascii_case("password") {
                        "AXSecureTextField"
                    } else {
                        "AXTextField"
                    }
                };
                let name = attrs
                    .get("aria-label")
                    .map(String::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(label_text.as_str())
                    .trim()
                    .to_string();
                let field = attrs.remove("name").unwrap_or_default();
                page.items.push(SiteItem {
                    role: role.to_string(),
                    name,
                    href: String::new(),
                    field,
                    form: cur_form.clone(),
                });
            }
        }
        page
    }
}

fn parse_html_attrs(input: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let k_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'='
            && bytes[i] != b'/'
        {
            i += 1;
        }
        if i == k_start {
            i += 1;
            continue;
        }
        let key = input[k_start..i].to_ascii_lowercase();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let val = if i < bytes.len() && bytes[i] == b'=' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                let quote = bytes[i];
                i += 1;
                let v_start = i;
                while i < bytes.len() && bytes[i] != quote {
                    i += 1;
                }
                let v = &input[v_start..i];
                if i < bytes.len() {
                    i += 1;
                }
                decode_html_entities(v).into_owned()
            } else {
                let v_start = i;
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                decode_html_entities(&input[v_start..i]).into_owned()
            }
        } else {
            String::new()
        };
        map.insert(key, val);
    }
    map
}

fn decode_html_entities(s: &str) -> Cow<'_, str> {
    if !s.contains('&') {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';').filter(|&idx| idx <= 10) {
            let ent = &after[..semi];
            let replaced = match ent {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" | "#39" => Some('\''),
                _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                    u32::from_str_radix(&ent[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                }
                _ if ent.starts_with('#') => ent[1..].parse::<u32>().ok().and_then(char::from_u32),
                _ => None,
            };
            if let Some(ch) = replaced {
                out.push(ch);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    Cow::Owned(out)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn non_empty(s: &str) -> Option<String> {
    if s.is_empty() {
        None
    } else {
        Some(s.to_string())
    }
}

fn tail_chars(s: &str, max_chars: usize) -> &str {
    if max_chars == 0 {
        return s;
    }
    match s.char_indices().rev().nth(max_chars - 1) {
        Some((idx, _)) => &s[idx..],
        None => s,
    }
}

fn normalize_chord<'a>(keys: &[&'a str]) -> Vec<&'a str> {
    let mut out = keys.to_vec();
    out.sort_unstable();
    out.dedup();
    out
}

fn chord_eq(normalized: &[&str], target: &[&str]) -> bool {
    if normalized.len() != target.len() {
        return false;
    }
    target.iter().all(|k| normalized.binary_search(k).is_ok())
}

fn extract_urls(body: &str) -> Vec<&str> {
    let mut urls = Vec::new();
    let mut rest = body;
    while let Some(pos) = rest
        .find("http://")
        .into_iter()
        .chain(rest.find("https://"))
        .min()
    {
        let slice = &rest[pos..];
        let end = slice
            .find(|c: char| c.is_whitespace())
            .unwrap_or(slice.len());
        urls.push(&slice[..end]);
        rest = &slice[end..];
    }
    urls
}

fn parse_terminal_mkdir(line: &str) -> Option<String> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix("mkdir")?;
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let mut after = rest.trim_start();
    if let Some(flag_rest) = after.strip_prefix("-p")
        && flag_rest.starts_with(char::is_whitespace)
    {
        after = flag_rest.trim_start();
    }
    if !after.starts_with("~/") {
        return None;
    }
    if after
        .chars()
        .any(|c| c.is_whitespace() || matches!(c, ';' | '&' | '|'))
    {
        return None;
    }
    Some(after.to_string())
}

fn url_path(url: &str) -> &str {
    let without_scheme = url.split_once("://").map(|(_, r)| r).unwrap_or(url);
    let after_host = without_scheme
        .find('/')
        .map(|i| &without_scheme[i..])
        .unwrap_or("/");
    after_host.split(&['?', '#'][..]).next().unwrap_or("/")
}

fn url_join(base: &str, rel: &str) -> String {
    if rel.starts_with("http://") || rel.starts_with("https://") {
        return rel.to_string();
    }
    if rel.is_empty() {
        return base.to_string();
    }
    let Some((scheme, rest)) = base.split_once("://") else {
        return rel.to_string();
    };
    let (authority, path_and_more) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if rel.starts_with('/') {
        return format!("{scheme}://{authority}{rel}");
    }
    let path_only = path_and_more.split(&['?', '#'][..]).next().unwrap_or("/");
    if rel.starts_with('?') {
        return format!("{scheme}://{authority}{path_only}{rel}");
    }
    if rel.starts_with('#') {
        let no_frag = path_and_more.split('#').next().unwrap_or(path_only);
        return format!("{scheme}://{authority}{no_frag}{rel}");
    }
    let dir = match path_only.rfind('/') {
        Some(idx) => &path_only[..=idx],
        None => "/",
    };
    format!("{scheme}://{authority}{dir}{rel}")
}

fn url_encode_into(s: &str, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    out.reserve(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push('+'),
            other => {
                out.push('%');
                out.push(HEX[(other >> 4) as usize] as char);
                out.push(HEX[(other & 0x0F) as usize] as char);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn temp_root(label: &str) -> PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "skystrike_ff_e2e_sim_{label}_{}_{id}",
            std::process::id()
        ))
    }

    fn cleanup(root: &Path) {
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn validate_home_rel_rejects_escape_and_non_tilde() {
        assert_eq!(validate_home_rel("~").unwrap(), "");
        assert_eq!(
            validate_home_rel("~/Desktop//notes.txt").unwrap(),
            "Desktop/notes.txt"
        );
        assert!(validate_home_rel("/etc/passwd").is_err());
        assert!(validate_home_rel("~/../secret").is_err());
        assert!(validate_home_rel("~/./a").is_err());
    }

    #[test]
    fn sim_date_add_days_handles_leap_years_and_negatives() {
        assert_eq!(SimDate::new(2024, 2, 28).add_days(1).to_iso(), "2024-02-29");
        assert_eq!(SimDate::new(2024, 2, 28).add_days(2).to_iso(), "2024-03-01");
        assert_eq!(SimDate::new(2027, 1, 4).add_days(-5).to_iso(), "2026-12-30");
    }

    #[test]
    fn sim_world_files_notes_mail_calendar_defaults() {
        let root = temp_root("core");
        let mut w = SimWorld::new(&root, Some(SimDate::new(2027, 1, 4))).unwrap();

        w.write_file("~/Desktop/a.txt", "hello").unwrap();
        w.append_file("~/Desktop/a.txt", " world").unwrap();
        assert_eq!(w.read("~/Desktop/a.txt").unwrap(), "hello world");

        w.move_path("~/Desktop/a.txt", "~/Documents/b.txt").unwrap();
        assert!(!w.path("~/Desktop/a.txt").unwrap().exists());
        assert_eq!(w.read("~/Documents/b.txt").unwrap(), "hello world");

        w.trash("~/Documents/b.txt").unwrap();
        assert!(w.path("~/.Trash/b.txt").unwrap().exists());

        w.note_create("Todo", "one", "Notes");
        w.note_append("Todo", "two").unwrap();
        assert_eq!(w.notes[0].body, "one\ntwo");
        w.note_delete("Todo");
        assert!(w.notes.is_empty());

        w.mail_message(
            "E2E Inbox",
            "alice@example.com",
            "Hi",
            "See https://example.com",
        );
        w.mail_set("Hi", "flagged", true).unwrap();
        assert!(w.mail_get("Hi", "flagged").unwrap());
        w.mail_move("Hi", "Archive").unwrap();
        assert!(w.mail["E2E Inbox"].is_empty());
        assert_eq!(w.mail["Archive"].len(), 1);

        w.event_create("Sync", "Work", 2, "10:00", "11:00", "Room 1");
        assert_eq!(w.events[0].date, "2027-01-06");
        w.event_delete("Sync");
        assert!(w.events.is_empty());

        w.set_default(
            "-g",
            "AppleShowAllExtensions",
            Some("true"),
            DefaultKind::Bool,
        )
        .unwrap();
        assert_eq!(
            w.get_default("NSGlobalDomain", "AppleShowAllExtensions"),
            Some("1")
        );
        w.set_default(
            "com.example.app",
            "Dir",
            Some("~/Desktop"),
            DefaultKind::String,
        )
        .unwrap();
        assert!(
            w.get_default("com.example.app", "Dir")
                .unwrap()
                .ends_with("Desktop")
        );

        cleanup(&root);
    }

    #[test]
    fn sim_world_open_text_matches_client_rules() {
        let root = temp_root("open_text");
        let mut w = SimWorld::new(&root, None).unwrap();
        w.make_dir("~/Projects").unwrap();
        w.write_file("~/Projects/readme.md", "hi").unwrap();

        assert_eq!(w.open_text("https://example.com").1, "url");
        assert_eq!(w.front.as_deref(), Some("Safari"));
        assert_eq!(w.open_text("~/Projects").1, "folder");
        assert_eq!(w.front.as_deref(), Some("Finder"));
        assert_eq!(w.open_text("~/Projects/readme.md").1, "open_not_found");
        assert_eq!(w.open_text("VS Code").1, "open_not_found");
        assert_eq!(
            w.open_text("Visual Studio Code"),
            (EDITOR.to_string(), "app")
        );
        assert_eq!(
            w.open_text("documents"),
            ("documents".to_string(), "open_not_found")
        );
        w.make_dir("~/Documents").unwrap();
        assert_eq!(
            w.open_text("Documents"),
            ("~/Documents".to_string(), "folder")
        );

        cleanup(&root);
    }

    #[test]
    fn helpers_and_slow_page_advance_with_settle() {
        let root = temp_root("helpers");
        let mut w = SimWorld::new(&root, None).unwrap();
        w.spawn("background_writer", vec!["out.txt".into(), "2".into()])
            .unwrap();
        w.spawn("busy_note", vec!["Live".into(), "2".into()])
            .unwrap();
        w.spawn("slow_dialog", vec!["2".into()]).unwrap();
        w.open_url(&format!("{SITE_URL}/slow.html?delay=3"));
        assert!(w.safari.loading_until.is_some());
        assert!(w.screen_lines().iter().any(|l| l == "page: loading..."));

        w.settle(3.5).unwrap();
        assert!(w.read("~/out.txt").unwrap().ends_with("DONE\n"));
        assert!(
            w.notes
                .iter()
                .any(|n| n.title == "Live" && n.body.ends_with("END"))
        );
        assert!(
            w.read("~/E2E/dialog-result.txt")
                .unwrap()
                .contains("gave up:true")
        );
        assert!(w.safari.loading_until.is_none());

        cleanup(&root);
    }

    #[test]
    fn element_ids_resolve_and_round_trip() {
        let mut ids = ElementIds::new();
        let line =
            "press #{Mail|AXButton|Send} and #{Mail|AXTextField|To:} and #{Mail|AXButton|Send}";
        assert_eq!(ids.resolve(line), "press #1 and #2 and #1");
        assert_eq!(ids.key_of(1), Some("Mail|AXButton|Send"));
        assert_eq!(ids.key_of(2), Some("Mail|AXTextField|To:"));
        assert_eq!(ids.key_of(99), None);
    }

    #[test]
    fn html_parser_and_safari_form_submit_work() {
        let root = temp_root("safari");
        let mut w = SimWorld::new(&root, None).unwrap();
        let html = r#"<!doctype html><html><head><title>Contact</title></head>
<body><form action="thanks.html" method="get">
<input type="hidden" name="token" value="abc">
<label>Name <input name="name"></label>
<label>Message <textarea name="message"></textarea></label>
<button>Send message</button></form>
<a href="docs.html">Docs</a></body></html>"#;
        let page = SitePage::parse(html);
        assert_eq!(page.title, "Contact");
        assert_eq!(page.items.len(), 4);
        w.insert_site_page("contact.html", page);
        w.open_url(&format!("{SITE_URL}/contact.html"));

        let mut ids = ElementIds::new();
        let table = w.element_table(&mut ids);
        assert!(
            table
                .iter()
                .any(|e| e.element.title.as_deref() == Some("Send message"))
        );

        w.type_text("Alice", Some("Safari|AXTextField|Name"));
        w.type_text("Hi there", Some("Safari|AXTextArea|Message"));
        w.press_element("Safari|AXButton|Send message").unwrap();
        assert_eq!(
            w.safari.url.as_deref(),
            Some("http://127.0.0.1:8080/thanks.html?name=Alice&message=Hi+there")
        );
        assert!(w.mutations.contains(&"submit thanks.html".to_string()));

        cleanup(&root);
    }

    #[test]
    fn mail_finder_calendar_notes_terminal_ui_flows() {
        let root = temp_root("ui_flows");
        let mut w = SimWorld::new(&root, Some(SimDate::new(2027, 1, 4))).unwrap();
        w.make_dir("~/Projects").unwrap();
        w.write_file("~/Projects/a.txt", "abc").unwrap();
        w.open_file("~/Projects", None).unwrap();

        // Finder rename + duplicate + new folder + trash
        w.press_element("Finder|AXRow|a.txt").unwrap();
        w.press_keys(&["cmd", "d"]);
        assert!(w.path("~/Projects/a copy.txt").unwrap().exists());
        w.press_keys(&["cmd", "shift", "n"]);
        w.type_text("sub", None);
        w.press_keys(&["return"]);
        assert!(w.path("~/Projects/sub").unwrap().is_dir());

        // Mail compose + send
        w.open_app("Mail");
        w.press_keys(&["cmd", "n"]);
        w.type_text("bob@example.com", None);
        w.press_keys(&["tab"]);
        w.type_text("Hello", None);
        w.press_keys(&["tab"]);
        w.type_text("Body", None);
        w.press_keys(&["cmd", "shift", "d"]);
        assert_eq!(w.sent.len(), 1);
        assert_eq!(w.sent[0].subject, "Hello");

        // Terminal mkdir
        w.open_app("Terminal");
        w.type_text("mkdir -p ~/FromTerm/nested", None);
        w.press_keys(&["return"]);
        assert!(w.path("~/FromTerm/nested").unwrap().is_dir());

        // Calendar invite
        w.event_create("Review", "Work", 0, "09:00", "10:00", "");
        w.open_app("Calendar");
        w.press_element("Calendar|AXCell|Review").unwrap();
        w.press_keys(&["cmd", "i"]);
        w.type_text("eve@example.com", None);
        w.press_keys(&["return"]);
        w.press_element("Calendar|AXButton|Send").unwrap();
        assert_eq!(w.events[0].attendees, vec!["eve@example.com"]);

        // Notes new + edit
        w.open_app("Notes");
        w.press_keys(&["cmd", "n"]);
        w.type_text("My Title\nline 2", None);
        assert_eq!(w.notes[0].title, "My Title");

        cleanup(&root);
    }

    #[test]
    fn scripted_codec_and_plan_match_freefall_format() {
        let mut p = BTreeMap::new();
        p.insert("path".to_string(), JsonValue::Str("~/Desktop/a.txt".into()));
        p.insert("text".to_string(), JsonValue::Str("hi".into()));
        let step = JsonValue::step("write_file", p);

        let encoded = encode_step(&step);
        assert!(encoded.starts_with(SCRIPTED_MARK));
        assert_eq!(decode_step(&encoded), Some(step.clone()));
        assert_eq!(decode_step("nope"), None);

        let mut wait_p = BTreeMap::new();
        wait_p.insert("seconds".to_string(), JsonValue::Int(12));
        let settle = JsonValue::step("settle", wait_p);

        let mut ans_p = BTreeMap::new();
        ans_p.insert("text".to_string(), JsonValue::Str("all set".into()));
        let ans = JsonValue::step("agent_answer", ans_p);

        let replies = scripted_lines_for(&[step, settle, ans], "", None).unwrap();
        assert_eq!(replies.len(), 1);
        let lines: Vec<&str> = replies[0].lines().collect();
        assert!(lines[0].starts_with("type \"e2e:"));
        assert_eq!(lines[1], "wait 10000");
        assert_eq!(lines[2], "wait 2000");
        assert_eq!(lines[3], "done \"all set\"");

        // agent_ask delegates to risky_replies callback
        let ask = JsonValue::step("agent_ask", BTreeMap::new());
        let cb = |cid: &str| {
            if cid == "mail-005" {
                Some(vec!["press cmd+shift+d".to_string()])
            } else {
                None
            }
        };
        let ask_replies =
            scripted_lines_for(std::slice::from_ref(&ask), "mail-005", Some(&cb)).unwrap();
        assert_eq!(ask_replies, vec!["press cmd+shift+d"]);
        assert!(scripted_lines_for(&[ask], "unknown", Some(&cb)).is_err());
    }
}
