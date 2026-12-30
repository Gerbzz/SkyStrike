//! Zero-allocation operational logging, bounded rotating file sink, and
//! defense-in-depth secret/ANSI/BiDi/`strip_home` redaction.
//!
//! Design invariants:
//! - Callers populate a stack-allocated [`LogRecord`] (`size_of::<LogRecord>() <= 1024`)
//!   with **zero heap allocations** on the producer thread and push it into a
//!   bounded `sync_channel(256)` via non-blocking `try_send`.
//! - All string scrubbing, JSON/text encoding, home-path stripping, ANSI/BiDi
//!   neutralization, and rotating file I/O run exclusively on a dedicated
//!   below-normal-priority background thread.
//! - Rotating logs keep at most 2 generations (active + `.1`) guarded by an
//!   exclusive sibling `.lock` file while allowing lock-free backward [`tail_log`]
//!   reads verified by OS file identity across concurrent rotations.

use std::collections::BTreeMap;
use std::fmt::{self, Write as FmtWrite};
use std::fs::{self, File, TryLockError};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum per-field byte width captured on the stack.
pub const MAX_FIELD_BYTES: usize = 256;
/// Maximum structured fields per [`LogRecord`].
pub const MAX_LOG_SLOTS: usize = 12;
/// Maximum rendered bytes per single output frame (newline included).
pub const MAX_LINE_BYTES: usize = 4096;
/// Default bounded producer->worker queue capacity.
pub const DEFAULT_QUEUE_CAPACITY: usize = 256;

const REPORT_INTERVAL: Duration = Duration::from_secs(10);
const RETRY_INTERVAL: Duration = Duration::from_secs(1);
const SHUTDOWN_DRAIN_BUDGET: Duration = Duration::from_millis(200);
const REDACTED_MARKER: &str = "[redacted]";

/// Secret token prefixes scrubbed anywhere on a token boundary.
const SECRET_PREFIXES: &[&str] = &[
    "sk-",
    "sk_live_",
    "sk_test_",
    "rk_live_",
    "pk_live_",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "glpat-",
    "xoxb-",
    "xoxp-",
    "xoxa-",
    "xoxs-",
    "aiza",
    "asia",
    "npm_",
    "pypi-",
    "sq0csp-",
    "-----begin ",
];

/// Sensitive query/JSON/key-value names whose assigned values are redacted.
const SENSITIVE_KEYS: &[&str] = &[
    "key",
    "api_key",
    "apikey",
    "access_token",
    "token",
    "id_token",
    "refresh_token",
    "sig",
    "signature",
    "password",
    "passwd",
    "secret",
    "client_secret",
    "private_key",
    "code",
];

/// Sensitive HTTP headers whose full line values are redacted.
const SENSITIVE_HEADERS: &[&str] = &[
    "authorization",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "x-api-key",
    "api-key",
    "xi-api-key",
    "x-goog-api-key",
    "x-auth-token",
];

/// SkyStrike workspace logging domains expanded by [`LogFilter`].
const DOMAINS: &[(&str, &[&str])] = &[
    ("app", &["cli", "config", "doctor", "logging", "signing"]),
    ("daemon", &["daemon", "mcp", "ipc", "subprocess"]),
    ("control", &["control", "authority", "scheduler", "ledger"]),
    (
        "desktop",
        &[
            "capture",
            "wgc",
            "uia_worker",
            "input",
            "hooks",
            "private_fs",
        ],
    ),
    ("voice", &["voice", "wasapi", "vad", "stt", "tts"]),
    (
        "providers",
        &["providers", "router", "grounder", "oauth", "vault"],
    ),
    (
        "proto",
        &["skyproto", "pipe", "shm", "security", "transport"],
    ),
    ("ui", &["ui", "hud", "overlay", "tray", "recording"]),
    ("data", &["context", "memory", "telemetry", "replay_span"]),
];

/// Severity level for operational logs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LogLevel {
    Off,
    Error,
    #[default]
    Warn,
    Info,
    Debug,
    Trace,
}

impl LogLevel {
    /// Returns the uppercase canonical level label.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "OFF",
            Self::Error => "ERROR",
            Self::Warn => "WARN",
            Self::Info => "INFO",
            Self::Debug => "DEBUG",
            Self::Trace => "TRACE",
        }
    }
}

impl FromStr for LogLevel {
    type Err = LogError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "off" => Ok(Self::Off),
            "error" => Ok(Self::Error),
            "warn" => Ok(Self::Warn),
            "info" => Ok(Self::Info),
            "debug" => Ok(Self::Debug),
            "trace" => Ok(Self::Trace),
            _ => Err(LogError::InvalidLevel),
        }
    }
}

/// Output wire format for operational logs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LogFormat {
    #[default]
    Text,
    Jsonl,
}

impl FromStr for LogFormat {
    type Err = LogError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "text" => Ok(Self::Text),
            "jsonl" => Ok(Self::Jsonl),
            _ => Err(LogError::InvalidFormat),
        }
    }
}

/// Errors produced by operational logging configuration or I/O.
#[derive(Debug, Error)]
pub enum LogError {
    #[error("invalid logging level (use off, error, warn, info, debug, or trace)")]
    InvalidLevel,
    #[error("unknown logging domain")]
    UnknownDomain,
    #[error("invalid logging format (use text or jsonl)")]
    InvalidFormat,
    #[error("max_file_bytes must be 0 or between 4096 and 16777216")]
    InvalidSize,
    #[error("invalid log file path")]
    InvalidFile,
    #[error("log writer I/O failed: {0}")]
    Io(#[from] io::Error),
}

/// Typed field value carried inside a stack [`LogRecord`] or scrubbed output line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LogValue<T> {
    Signed(i128),
    Unsigned(u128),
    Float(f64),
    Bool(bool),
    Text(T),
    Marker(&'static str),
}

impl<T> LogValue<T> {
    pub fn map_text<U>(self, f: impl FnOnce(T) -> U) -> LogValue<U> {
        match self {
            Self::Signed(n) => LogValue::Signed(n),
            Self::Unsigned(n) => LogValue::Unsigned(n),
            Self::Float(n) => LogValue::Float(n),
            Self::Bool(b) => LogValue::Bool(b),
            Self::Text(t) => LogValue::Text(f(t)),
            Self::Marker(m) => LogValue::Marker(m),
        }
    }
}

type FieldSlot = (&'static str, LogValue<(u16, u16)>);

/// Fixed-size inline structured field table (zero heap allocations).
#[derive(Clone, Copy)]
pub struct LogFields {
    slots: [FieldSlot; MAX_LOG_SLOTS],
    text: [u8; 352],
    used: u16,
    len: u16,
    pub omitted: u32,
}

impl Default for LogFields {
    fn default() -> Self {
        Self {
            slots: [("", LogValue::Bool(false)); MAX_LOG_SLOTS],
            text: [0u8; 352],
            used: 0,
            len: 0,
            omitted: 0,
        }
    }
}

impl LogFields {
    /// Iterates over captured fields as zero-copy slices into the stack buffer.
    pub fn iter(&self) -> impl Iterator<Item = (&'static str, LogValue<&str>)> {
        self.slots[..usize::from(self.len)]
            .iter()
            .map(|&(name, value)| {
                (
                    name,
                    value.map_text(|(start, end)| {
                        std::str::from_utf8(&self.text[usize::from(start)..usize::from(end)])
                            .expect("copied UTF-8 slice")
                    }),
                )
            })
    }

    /// Inherits non-colliding fields from an enclosing span's fields.
    pub fn inherit(&mut self, outer: &Self) {
        for (key, value) in outer.iter() {
            if !self.slots[..usize::from(self.len)]
                .iter()
                .any(|(name, _)| *name == key)
            {
                self.put(key, value);
            }
        }
    }

    /// Inserts or updates a field in stack storage, substituting `[oversize]`
    /// if the inline text arena would overflow or truncate a URL mid-authority.
    pub fn put(&mut self, key: &'static str, value: LogValue<&str>) {
        let count = usize::from(self.len);
        let index = self.slots[..count]
            .iter()
            .position(|(name, _)| *name == key)
            .unwrap_or(count);
        if index == MAX_LOG_SLOTS || key.len() > MAX_FIELD_BYTES {
            self.omitted = self
                .omitted
                .saturating_add(u32::from(!matches!(value, LogValue::Marker(_))));
            return;
        }
        let stored = match value {
            LogValue::Text(text) => {
                let start = usize::from(self.used);
                let mut n = text.len().min(MAX_FIELD_BYTES);
                while !text.is_char_boundary(n) {
                    n -= 1;
                }
                // Cutting a URL before '@' could expose userinfo as an apparent host.
                let partial_url = n < text.len() && text[..n].contains("://");
                if start + n > self.text.len() || partial_url {
                    self.omitted = self.omitted.saturating_add(1);
                    LogValue::Marker("[oversize]")
                } else {
                    if n < text.len() {
                        self.omitted = self.omitted.saturating_add(1);
                    }
                    self.text[start..start + n].copy_from_slice(&text.as_bytes()[..n]);
                    self.used = (start + n) as u16;
                    LogValue::Text((start as u16, self.used))
                }
            }
            LogValue::Signed(n) => LogValue::Signed(n),
            LogValue::Unsigned(n) => LogValue::Unsigned(n),
            LogValue::Float(n) => {
                if n.is_finite() {
                    LogValue::Float(n)
                } else {
                    self.omitted = self.omitted.saturating_add(1);
                    LogValue::Marker("[non-finite]")
                }
            }
            LogValue::Bool(b) => LogValue::Bool(b),
            LogValue::Marker(m) => LogValue::Marker(m),
        };
        self.slots[index] = (key, stored);
        self.len = self.len.max(index as u16 + 1);
    }

    /// Formats a `Debug` value onto a bounded stack buffer; drops the entire
    /// value as `[oversize]` if formatting overflows `MAX_FIELD_BYTES`.
    pub fn put_debug(&mut self, key: &'static str, value: &dyn fmt::Debug) {
        let mut buf = StackDebugBuf {
            bytes: [0u8; MAX_FIELD_BYTES],
            len: 0,
            overflow: false,
        };
        if write!(buf, "{value:?}").is_err() || buf.overflow {
            self.omitted = self.omitted.saturating_add(1);
            self.put(key, LogValue::Marker("[oversize]"));
        } else {
            let text = std::str::from_utf8(&buf.bytes[..buf.len]).expect("UTF-8 Debug output");
            self.put(key, LogValue::Text(text));
        }
    }
}

struct StackDebugBuf {
    bytes: [u8; MAX_FIELD_BYTES],
    len: usize,
    overflow: bool,
}

impl FmtWrite for StackDebugBuf {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if s.len() > self.bytes.len() - self.len {
            self.overflow = true;
            return Err(fmt::Error);
        }
        self.bytes[self.len..self.len + s.len()].copy_from_slice(s.as_bytes());
        self.len += s.len();
        Ok(())
    }
}

/// Zero-allocation stack operational log record (`<= 1024` bytes).
///
/// No heap-backed strings or vectors cross the producer/worker channel boundary.
#[derive(Clone, Copy)]
pub struct LogRecord {
    pub time: SystemTime,
    pub level: LogLevel,
    pub target: &'static str,
    pub name: &'static str,
    pub fields: LogFields,
}

// Compile-time guarantee that `LogRecord` (including slots, inline text arena,
// metadata pointers, and alignment padding) never exceeds 1024 bytes.
const _: () = assert!(std::mem::size_of::<LogRecord>() <= 1024);

impl LogRecord {
    /// Creates a new stack-allocated operational log record.
    #[inline]
    pub fn new(level: LogLevel, target: &'static str, name: &'static str) -> Self {
        Self {
            time: SystemTime::now(),
            level,
            target,
            name,
            fields: LogFields::default(),
        }
    }

    /// Creates a summary warning record emitted by the sink thread when records
    /// were dropped or fields omitted.
    pub fn summary(name: &'static str, count: u64) -> Self {
        let mut record = Self::new(LogLevel::Warn, "skystrike::logging", name);
        record
            .fields
            .put("count", LogValue::Unsigned(u128::from(count)));
        record
    }

    #[inline]
    pub fn with_i64(mut self, key: &'static str, value: i64) -> Self {
        self.fields.put(key, LogValue::Signed(i128::from(value)));
        self
    }

    #[inline]
    pub fn with_u64(mut self, key: &'static str, value: u64) -> Self {
        self.fields.put(key, LogValue::Unsigned(u128::from(value)));
        self
    }

    #[inline]
    pub fn with_i128(mut self, key: &'static str, value: i128) -> Self {
        self.fields.put(key, LogValue::Signed(value));
        self
    }

    #[inline]
    pub fn with_u128(mut self, key: &'static str, value: u128) -> Self {
        self.fields.put(key, LogValue::Unsigned(value));
        self
    }

    #[inline]
    pub fn with_f64(mut self, key: &'static str, value: f64) -> Self {
        self.fields.put(key, LogValue::Float(value));
        self
    }

    #[inline]
    pub fn with_bool(mut self, key: &'static str, value: bool) -> Self {
        self.fields.put(key, LogValue::Bool(value));
        self
    }

    #[inline]
    pub fn with_str(mut self, key: &'static str, value: &str) -> Self {
        self.fields.put(key, LogValue::Text(value));
        self
    }

    #[inline]
    pub fn with_debug(mut self, key: &'static str, value: &dyn fmt::Debug) -> Self {
        self.fields.put_debug(key, value);
        self
    }

    #[inline]
    pub fn with_error_marker(mut self, key: &'static str) -> Self {
        self.fields.omitted = self.fields.omitted.saturating_add(1);
        self.fields.put(key, LogValue::Marker("[error]"));
        self
    }

    #[inline]
    pub fn with_bytes_marker(mut self, key: &'static str) -> Self {
        self.fields.omitted = self.fields.omitted.saturating_add(1);
        self.fields.put(key, LogValue::Marker("[bytes]"));
        self
    }
}

// ============================================================================
// Workspace-Isolated Domain Filter
// ============================================================================

/// Domain-aware log level filter isolated to SkyStrike workspace targets.
#[derive(Clone, Debug)]
pub struct LogFilter {
    default: LogLevel,
    targets: Vec<(String, LogLevel)>,
}

impl Default for LogFilter {
    fn default() -> Self {
        Self {
            default: LogLevel::Warn,
            targets: Vec::new(),
        }
    }
}

impl LogFilter {
    /// Parses a comma-separated operator filter specification (e.g. `"warn,desktop=debug"`).
    pub fn parse(spec: &str) -> Result<Self, LogError> {
        Self::parse_inner(spec, false)
    }

    /// Parses an environment-style filter allowing raw `crate::module=level` targets.
    pub fn parse_env(spec: &str) -> Result<Self, LogError> {
        Self::parse_inner(spec, true)
    }

    fn parse_inner(spec: &str, allow_raw: bool) -> Result<Self, LogError> {
        if spec.trim().is_empty() {
            return Err(LogError::InvalidLevel);
        }
        let mut default = None;
        let mut targets = Vec::new();
        for directive in spec.split(',').map(str::trim) {
            if directive.is_empty() {
                return Err(LogError::InvalidLevel);
            }
            let Some((key, level_str)) = directive.split_once('=') else {
                if default.is_some() {
                    return Err(LogError::InvalidLevel);
                }
                default = Some(directive.parse()?);
                continue;
            };
            let key = key.trim();
            let level = level_str.trim().parse()?;
            if let Some((_, modules)) = DOMAINS.iter().find(|(alias, _)| *alias == key) {
                for module in *modules {
                    targets.push((format!("skystrike::{module}"), level));
                }
            } else if allow_raw
                && key.split("::").all(|seg| {
                    !seg.is_empty()
                        && seg
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                })
            {
                targets.push((key.to_owned(), level));
            } else {
                return Err(LogError::UnknownDomain);
            }
        }
        Ok(Self {
            default: default.unwrap_or_default(),
            targets,
        })
    }

    /// Returns `true` if `target` at `level` should be emitted.
    ///
    /// Foreign third-party crate targets are never enabled.
    pub fn enabled(&self, target: &str, level: LogLevel) -> bool {
        if level == LogLevel::Off || !is_workspace_target(target) {
            return false;
        }
        let threshold = self
            .targets
            .iter()
            .filter(|(prefix, _)| matches_target_prefix(target, prefix))
            .max_by_key(|(prefix, _)| prefix.len())
            .map_or(self.default, |(_, lvl)| *lvl);
        level <= threshold
    }
}

fn is_workspace_target(target: &str) -> bool {
    matches_target_prefix(target, "skystrike")
        || matches_target_prefix(target, "skystrike_core")
        || matches_target_prefix(target, "skystrike_win")
        || matches_target_prefix(target, "skystrike_voice")
        || matches_target_prefix(target, "skystrike_providers")
        || matches_target_prefix(target, "skystrike_ui")
        || matches_target_prefix(target, "skyproto")
}

fn matches_target_prefix(target: &str, prefix: &str) -> bool {
    target
        .strip_prefix(prefix)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with("::"))
}

// ============================================================================
// Defense-in-Depth Redactor (Secrets, ANSI, BiDi, Control Chars, strip_home)
// ============================================================================

/// Defense-in-depth operational log redactor.
#[derive(Clone, Debug, Default)]
pub struct Redactor {
    home_dir: String,
}

impl Redactor {
    /// Constructs a redactor with an explicit home directory path to strip to `~`.
    pub fn new(home_dir: impl Into<String>) -> Self {
        let mut h = home_dir.into();
        while h.ends_with(['/', '\\']) && h.len() > 3 {
            h.pop();
        }
        Self { home_dir: h }
    }

    /// Constructs a redactor using the current process's home directory, if known.
    pub fn from_process_home() -> Self {
        let home = std::env::home_dir()
            .and_then(|p| p.into_os_string().into_string().ok())
            .unwrap_or_default();
        Self::new(home)
    }

    /// Scrubs a single text string of URL secrets, bearer/API keys, Debug-escaped
    /// quoted secrets, ANSI escapes, BiDi controls, C0/C1 controls, and home paths.
    pub fn scrub(&self, input: &str) -> String {
        scrub_text(input, &self.home_dir)
    }

    /// Renders a [`LogRecord`] into a bounded UTF-8 byte frame ending in `\n`.
    ///
    /// Returns `(frame_bytes, omitted_field_count)`.
    pub fn render(&self, record: &LogRecord, format: LogFormat) -> (Vec<u8>, u64) {
        render_record(record, format, &self.home_dir)
    }
}

/// Strips URL userinfo (`user:pass@`), query strings (`?...`), and fragments (`#...`).
fn strip_urls(mut s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    while let Some((prefix, rest)) = s.split_once("://") {
        out.push_str(prefix);
        out.push_str("://");
        let end = rest
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '>' | '`'))
            .unwrap_or(rest.len());
        let url = &rest[..end];
        let public = url.split(['?', '#']).next().unwrap_or_default();
        let (authority, path) = public.split_at(public.find('/').unwrap_or(public.len()));
        out.push_str(authority.rsplit('@').next().unwrap_or_default());
        out.push_str(path);
        s = &rest[end..];
    }
    out.push_str(s);
    out
}

#[inline]
fn is_path_sep(c: char) -> bool {
    matches!(c, '/' | '\\')
}

/// Matches and strips a user's home directory prefix (case-insensitive on
/// Windows drive paths, tolerating Debug-doubled `\\` backslashes).
pub fn strip_home<'a>(s: &'a str, home: &str) -> Option<&'a str> {
    if home.is_empty() {
        return None;
    }
    let drive = home.as_bytes().get(1) == Some(&b':');
    let mut n = 0usize;
    for hb in home.bytes() {
        let sb = *s.as_bytes().get(n)?;
        if is_path_sep(sb as char) && is_path_sep(hb as char) {
            if drive && s.as_bytes()[n..].starts_with(b"\\\\") {
                n += 1;
            }
        } else if sb != hb && !(drive && sb.eq_ignore_ascii_case(&hb)) {
            return None;
        }
        n += 1;
    }
    let rest = s.get(n..)?;
    rest.chars()
        .next()
        .is_none_or(|c| {
            is_path_sep(c)
                || c.is_whitespace()
                || matches!(c, '"' | '\'' | ')' | ']' | '}' | ',' | ';')
        })
        .then_some(rest)
}

#[inline]
fn is_bidi_control(c: char) -> bool {
    matches!(
        c,
        '\u{061C}' // Arabic Letter Mark
            | '\u{200E}'..='\u{200F}' // LRM, RLM
            | '\u{202A}'..='\u{202E}' // LRE, RLE, PDF, LRO, RLO
            | '\u{2066}'..='\u{2069}' // LRI, RLI, FSI, PDI
    )
}

/// Returns byte length of an ANSI CSI or OSC escape sequence starting at `\x1b`.
fn ansi_sequence_len(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&0x1b) {
        return None;
    }
    match bytes.get(1) {
        // CSI: ESC [ <parameter/intermediate bytes 0x20..=0x3F>* <final byte 0x40..=0x7E>
        Some(b'[') => {
            let mut i = 2;
            while i < bytes.len() {
                if (0x40..=0x7e).contains(&bytes[i]) {
                    return Some(i + 1);
                }
                if !(0x20..=0x3f).contains(&bytes[i]) {
                    return Some(i);
                }
                i += 1;
            }
            Some(bytes.len())
        }
        // OSC: ESC ] ... (BEL 0x07 | ST ESC \)
        Some(b']') => {
            let mut i = 2;
            while i < bytes.len() {
                if bytes[i] == 0x07 {
                    return Some(i + 1);
                }
                if bytes[i] == 0x1b && bytes.get(i + 1) == Some(&b'\\') {
                    return Some(i + 2);
                }
                i += 1;
            }
            Some(bytes.len())
        }
        _ => None,
    }
}

fn token_end(s: &str) -> usize {
    s.find(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '&' | '#'
                    | '?'
                    | '"'
                    | '\''
                    | '`'
                    | '<'
                    | '>'
                    | ','
                    | ';'
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '{'
                    | '}'
            )
    })
    .unwrap_or(s.len())
}

fn trim_key_quotes(mut s: &str) -> &str {
    loop {
        if let Some(rest) = s.strip_prefix("\\\"").or_else(|| s.strip_prefix("\\'")) {
            s = rest;
        } else if let Some(rest) = s.strip_prefix(['"', '\'']) {
            s = rest;
        } else {
            return s;
        }
    }
}

fn skip_quoted(s: &str, quote: u8, escaped_delim: bool) -> &str {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == quote {
            let mut bs = 0;
            while bs < i && bytes[i - 1 - bs] == b'\\' {
                bs += 1;
            }
            if escaped_delim {
                if bs % 2 == 0 {
                    // Unescaped outer delimiter (e.g. closing Rust Debug quote).
                    return &s[i..];
                }
                if bs % 4 == 1 {
                    return &s[i + 1..];
                }
            } else if bs % 2 == 0 {
                return &s[i + 1..];
            }
        }
        i += 1;
    }
    ""
}

fn skip_value(s: &str) -> &str {
    if let Some(rest) = s.strip_prefix("\\\"") {
        return skip_quoted(rest, b'"', true);
    }
    if let Some(rest) = s.strip_prefix("\\'") {
        return skip_quoted(rest, b'\'', true);
    }
    if let Some(quote @ ('"' | '\'' | '`')) = s.chars().next() {
        return skip_quoted(&s[1..], quote as u8, false);
    }
    let end = s
        .find(|c: char| c.is_whitespace() || matches!(c, '&' | ';' | ',' | '}' | ']' | ')'))
        .unwrap_or(s.len());
    &s[end..]
}

fn looks_like_jwt(token: &str) -> bool {
    let end = token_end(token);
    let candidate = &token[..end];
    if !candidate.starts_with("eyJ") || candidate.len() < 20 {
        return false;
    }
    candidate.bytes().filter(|&b| b == b'.').count() == 2
}

/// Defense-in-depth scrubbing of secrets, URL credentials, ANSI escapes, BiDi
/// overrides, control characters, and user home directories.
pub fn scrub_text(input: &str, home: &str) -> String {
    let source = strip_urls(input);
    let lower = source.to_ascii_lowercase();
    let mut rest = source.as_str();
    let mut clean = String::with_capacity(rest.len());

    while let Some(c) = rest.chars().next() {
        // Neutralize full ANSI CSI / OSC escape sequences cleanly.
        if c == '\x1b'
            && let Some(seq_len) = ansi_sequence_len(rest)
        {
            clean.push_str("[ansi]");
            rest = &rest[seq_len..];
            continue;
        }

        let i = source.len() - rest.len();
        let previous = source[..i].chars().next_back();
        let boundary = !previous.is_some_and(|p| p.is_alphanumeric() || p == '_');

        if boundary
            && (!previous.is_some_and(is_path_sep) || lower[..i].ends_with("file://"))
            && let Some(tail) = strip_home(rest, home)
        {
            clean.push('~');
            rest = tail;
            continue;
        }

        if boundary && (c.is_ascii_alphabetic() || c == '-') {
            let token_lower = &lower[i..];
            if SECRET_PREFIXES.iter().any(|p| token_lower.starts_with(p))
                || rest.starts_with("hf_")
                || (token_lower.starts_with("akia") && !token_lower.starts_with("akia_"))
                || looks_like_jwt(rest)
            {
                clean.push_str(REDACTED_MARKER);
                if token_lower.starts_with("-----begin ") {
                    // Scrub entire PEM block through end of line/payload.
                    rest = &rest[rest.find('\n').unwrap_or(rest.len())..];
                } else {
                    rest = &rest[token_end(rest)..];
                }
                continue;
            }

            if c.is_ascii_alphabetic() {
                let n = token_lower
                    .bytes()
                    .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
                    .count();
                let key = &token_lower[..n];
                let after = &rest[n..];

                if key == "bearer" && after.starts_with(char::is_whitespace) {
                    clean.push_str(REDACTED_MARKER);
                    rest = skip_value(after.trim_start());
                    continue;
                }

                let is_header = SENSITIVE_HEADERS.contains(&key);
                let assignment = trim_key_quotes(after).trim_start();
                if (is_header || SENSITIVE_KEYS.contains(&key))
                    && assignment.starts_with(['=', ':'])
                {
                    let value = &assignment[1..];
                    clean.push_str(&rest[..n]);
                    clean.push(assignment.as_bytes()[0] as char);
                    clean.push_str(REDACTED_MARKER);
                    rest = if is_header {
                        &value[value.find(['\r', '\n']).unwrap_or(value.len())..]
                    } else if value
                        .trim_start()
                        .get(..7)
                        .is_some_and(|v| v.eq_ignore_ascii_case("bearer "))
                    {
                        skip_value(value.trim_start()[7..].trim_start())
                    } else {
                        skip_value(value.trim_start())
                    };
                    continue;
                }
            }
        }

        if c.is_control() || is_bidi_control(c) || matches!(c, '\u{2028}' | '\u{2029}') {
            clean.extend(c.escape_default());
        } else {
            clean.push(c);
        }
        rest = &rest[c.len_utf8()..];
    }

    clean
}

/// Formats `SystemTime` as UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SS.mmmZ`).
pub fn format_utc_timestamp(time: SystemTime) -> String {
    let elapsed = time.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = elapsed.as_secs();
    let (year, month, day) = civil_from_days((secs / 86_400) as i64);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z",
        (secs / 3_600) % 24,
        (secs / 60) % 60,
        secs % 60,
        elapsed.subsec_millis()
    )
}

/// Howard Hinnant's civil date algorithm from days since 1970-01-01.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32)
}

fn push_json_escaped(buf: &mut Vec<u8>, s: &str) {
    buf.push(b'"');
    for ch in s.chars() {
        match ch {
            '"' => buf.extend_from_slice(b"\\\""),
            '\\' => buf.extend_from_slice(b"\\\\"),
            '\x08' => buf.extend_from_slice(b"\\b"),
            '\x0c' => buf.extend_from_slice(b"\\f"),
            '\n' => buf.extend_from_slice(b"\\n"),
            '\r' => buf.extend_from_slice(b"\\r"),
            '\t' => buf.extend_from_slice(b"\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(buf, "\\u{:04x}", c as u32);
            }
            c => {
                let mut tmp = [0u8; 4];
                buf.extend_from_slice(c.encode_utf8(&mut tmp).as_bytes());
            }
        }
    }
    buf.push(b'"');
}

fn encode_rendered_line(
    timestamp: &str,
    level: &str,
    target: &str,
    name: &str,
    fields: &BTreeMap<String, LogValue<String>>,
    format: LogFormat,
    buf: &mut Vec<u8>,
) {
    buf.clear();
    match format {
        LogFormat::Jsonl => {
            buf.extend_from_slice(b"{\"timestamp\":");
            push_json_escaped(buf, timestamp);
            buf.extend_from_slice(b",\"level\":");
            push_json_escaped(buf, level);
            buf.extend_from_slice(b",\"target\":");
            push_json_escaped(buf, target);
            buf.extend_from_slice(b",\"name\":");
            push_json_escaped(buf, name);
            buf.extend_from_slice(b",\"fields\":{");
            for (idx, (k, v)) in fields.iter().enumerate() {
                if idx > 0 {
                    buf.push(b',');
                }
                push_json_escaped(buf, k);
                buf.push(b':');
                match v {
                    LogValue::Signed(n) => {
                        let _ = write!(buf, "{n}");
                    }
                    LogValue::Unsigned(n) => {
                        let _ = write!(buf, "{n}");
                    }
                    LogValue::Bool(b) => {
                        buf.extend_from_slice(if *b { b"true" } else { b"false" });
                    }
                    LogValue::Float(n) => {
                        if n.is_finite() {
                            let _ = write!(buf, "{n}");
                        } else {
                            push_json_escaped(buf, "[non-finite]");
                        }
                    }
                    LogValue::Text(s) => push_json_escaped(buf, s),
                    LogValue::Marker(m) => push_json_escaped(buf, m),
                }
            }
            buf.extend_from_slice(b"}}\n");
        }
        LogFormat::Text => {
            let _ = write!(buf, "{timestamp} {level} {target} {name}");
            for (k, v) in fields {
                buf.push(b' ');
                buf.extend_from_slice(k.as_bytes());
                buf.push(b'=');
                match v {
                    LogValue::Signed(n) => {
                        let _ = write!(buf, "{n}");
                    }
                    LogValue::Unsigned(n) => {
                        let _ = write!(buf, "{n}");
                    }
                    LogValue::Bool(b) => {
                        buf.extend_from_slice(if *b { b"true" } else { b"false" });
                    }
                    LogValue::Float(n) => {
                        let _ = write!(buf, "{n}");
                    }
                    LogValue::Text(s) => buf.extend_from_slice(s.as_bytes()),
                    LogValue::Marker(m) => buf.extend_from_slice(m.as_bytes()),
                }
            }
            buf.push(b'\n');
        }
    }
}

/// Scrubs and renders `record` into a bounded `<= MAX_LINE_BYTES` frame.
pub fn render_record(record: &LogRecord, format: LogFormat, home: &str) -> (Vec<u8>, u64) {
    let bound_meta = |s: &str| {
        if s.len() > MAX_FIELD_BYTES {
            return "[oversize]".to_owned();
        }
        let scrubbed = scrub_text(s, home);
        if scrubbed.len() > 512 {
            "[oversize]".to_owned()
        } else {
            scrubbed
        }
    };

    let timestamp = format_utc_timestamp(record.time);
    let level = record.level.as_str();
    let target = bound_meta(record.target);
    let name = bound_meta(record.name);
    let mut fields = BTreeMap::new();

    for (key, value) in record.fields.iter() {
        let lower = key.to_ascii_lowercase();
        let sensitive = SENSITIVE_HEADERS.contains(&lower.as_str())
            || (SENSITIVE_KEYS.contains(&lower.as_str())
                && (lower != "code" || matches!(value, LogValue::Text(_))));
        let cleaned_val = if sensitive {
            LogValue::Marker(REDACTED_MARKER)
        } else {
            value.map_text(|s| scrub_text(s, home))
        };
        fields.insert(scrub_text(key, home), cleaned_val);
    }

    let mut buf = Vec::with_capacity(256);
    let mut omitted = 0u64;
    loop {
        encode_rendered_line(&timestamp, level, &target, &name, &fields, format, &mut buf);
        if buf.len() <= MAX_LINE_BYTES || fields.is_empty() {
            return (buf, omitted);
        }
        fields.pop_last();
        omitted = omitted.saturating_add(1);
    }
}

// ============================================================================
// Bounded Channel Operational Logger + Rotating File Sink + Lock-Free Tail
// ============================================================================

/// Configuration for the rotating file log writer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogConfig {
    pub format: LogFormat,
    pub max_file_bytes: u64,
    pub queue_capacity: usize,
    pub filter_spec: String,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            format: LogFormat::Text,
            max_file_bytes: 2 * 1024 * 1024,
            queue_capacity: DEFAULT_QUEUE_CAPACITY,
            filter_spec: "warn".to_owned(),
        }
    }
}

impl LogConfig {
    pub fn validate(&self) -> Result<LogFilter, LogError> {
        if !matches!(self.max_file_bytes, 0 | 4_096..=16_777_216) {
            return Err(LogError::InvalidSize);
        }
        LogFilter::parse(&self.filter_spec)
    }
}

#[derive(Default)]
struct WorkerState {
    closing: AtomicBool,
    dropped_records: AtomicU64,
    omitted_fields: AtomicU64,
    finished: Mutex<bool>,
    completion: Condvar,
}

/// Non-blocking cloneable producer handle backed by a bounded `sync_channel`.
#[derive(Clone)]
pub struct OperationalLogger {
    sender: SyncSender<Option<LogRecord>>,
    state: Arc<WorkerState>,
    filter: Arc<LogFilter>,
}

impl OperationalLogger {
    /// Returns `true` if `target` at `level` passes the configured filter and
    /// the worker has not begun shutting down.
    #[inline]
    pub fn enabled(&self, target: &str, level: LogLevel) -> bool {
        !self.state.closing.load(Ordering::Acquire) && self.filter.enabled(target, level)
    }

    /// Publishes a stack [`LogRecord`] without blocking or heap-allocating.
    ///
    /// Returns `true` if enqueued, or `false` if dropped due to backpressure,
    /// filtering, or shutdown.
    pub fn publish(&self, record: LogRecord) -> bool {
        if !self.enabled(record.target, record.level) {
            return false;
        }
        if record.fields.omitted != 0 {
            self.state
                .omitted_fields
                .fetch_add(u64::from(record.fields.omitted), Ordering::Relaxed);
        }
        match self.sender.try_send(Some(record)) {
            Ok(()) => true,
            Err(_) => {
                self.state.dropped_records.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    /// Total records dropped due to channel backpressure or sink errors.
    pub fn dropped_count(&self) -> u64 {
        self.state.dropped_records.load(Ordering::Relaxed)
    }

    /// Total fields omitted due to inline buffer bounds or line length limits.
    pub fn omitted_field_count(&self) -> u64 {
        self.state.omitted_fields.load(Ordering::Relaxed)
    }
}

/// RAII lifetime guard for the background operational logging worker thread.
#[must_use = "keep LogWorkerGuard alive until shutdown to drain operational logs"]
pub struct LogWorkerGuard {
    sender: SyncSender<Option<LogRecord>>,
    state: Arc<WorkerState>,
    #[cfg(windows)]
    thread: Option<thread::JoinHandle<()>>,
    #[cfg(not(windows))]
    _thread: Option<thread::JoinHandle<()>>,
}

impl LogWorkerGuard {
    /// Closes publication and drains queued records up to `200 ms`.
    pub fn shutdown(self) {
        drop(self);
    }
}

impl Drop for LogWorkerGuard {
    fn drop(&mut self) {
        self.state.closing.store(true, Ordering::Release);
        let _ = self.sender.try_send(None);
        #[cfg(windows)]
        if let Some(handle) = self.thread.as_ref() {
            use std::os::windows::io::AsRawHandle;
            // Boost back to normal priority during shutdown drain so we don't starve.
            win_thread::set_thread_priority_normal(handle.as_raw_handle());
        }
        if let Ok(finished) = self.state.finished.lock() {
            let _ =
                self.state
                    .completion
                    .wait_timeout_while(finished, SHUTDOWN_DRAIN_BUDGET, |done| !*done);
        }
    }
}

/// Starts an operational logger writing to a rotating file (or `stderr` when
/// `path` is `None` or `max_file_bytes == 0`).
pub fn start_logger(
    path: Option<&Path>,
    config: &LogConfig,
    redactor: Redactor,
) -> Result<(OperationalLogger, LogWorkerGuard), LogError> {
    let filter = config.validate()?;
    start_logger_with_filter(
        path,
        config.format,
        config.max_file_bytes,
        config.queue_capacity,
        filter,
        redactor,
    )
}

/// Starts an operational logger using a pre-parsed [`LogFilter`] (for example from
/// [`LogFilter::parse_env`]), writing to a rotating file or `stderr`.
pub fn start_logger_with_filter(
    path: Option<&Path>,
    format: LogFormat,
    max_file_bytes: u64,
    queue_capacity: usize,
    filter: LogFilter,
    redactor: Redactor,
) -> Result<(OperationalLogger, LogWorkerGuard), LogError> {
    if !matches!(max_file_bytes, 0 | 4_096..=16_777_216) {
        return Err(LogError::InvalidSize);
    }
    let filter = Arc::new(filter);
    let capacity = queue_capacity.max(1);
    match path {
        Some(p) if max_file_bytes > 0 => {
            let sink = RotatingLogWriter::open(p, max_file_bytes)?;
            spawn_worker(sink, format, capacity, filter, redactor)
        }
        _ => spawn_worker(io::stderr(), format, capacity, filter, redactor),
    }
}

/// Starts an operational logger backed by any custom `Write + Send + 'static` sink.
pub fn start_logger_with_sink(
    sink: impl Write + Send + 'static,
    format: LogFormat,
    capacity: usize,
    filter: LogFilter,
    redactor: Redactor,
) -> Result<(OperationalLogger, LogWorkerGuard), LogError> {
    spawn_worker(sink, format, capacity.max(1), Arc::new(filter), redactor)
}

fn spawn_worker(
    sink: impl Write + Send + 'static,
    format: LogFormat,
    capacity: usize,
    filter: Arc<LogFilter>,
    redactor: Redactor,
) -> Result<(OperationalLogger, LogWorkerGuard), LogError> {
    let (sender, receiver) = mpsc::sync_channel(capacity);
    let state = Arc::new(WorkerState::default());
    let worker_state = Arc::clone(&state);

    let handle = thread::Builder::new()
        .name("skystrike-log".into())
        .spawn(move || {
            if !worker_state.closing.load(Ordering::Acquire) {
                #[cfg(windows)]
                win_thread::lower_current_thread_priority();
            }
            run_worker_loop(sink, format, receiver, &worker_state, &redactor);
            if let Ok(mut done) = worker_state.finished.lock() {
                *done = true;
                worker_state.completion.notify_one();
            }
        })?;

    let logger = OperationalLogger {
        sender: sender.clone(),
        state: Arc::clone(&state),
        filter,
    };
    let guard = LogWorkerGuard {
        sender,
        state,
        #[cfg(windows)]
        thread: Some(handle),
        #[cfg(not(windows))]
        _thread: Some(handle),
    };
    Ok((logger, guard))
}

fn run_worker_loop(
    mut sink: impl Write,
    format: LogFormat,
    receiver: Receiver<Option<LogRecord>>,
    state: &WorkerState,
    redactor: &Redactor,
) {
    let mut retry_at: Option<Instant> = None;
    let mut next_report = Instant::now() + REPORT_INTERVAL;

    let mut write_one = |record: &LogRecord| -> bool {
        if retry_at.is_some_and(|deadline| Instant::now() < deadline) {
            return false;
        }
        let (line, omitted) = redactor.render(record, format);
        if omitted > 0 {
            state.omitted_fields.fetch_add(omitted, Ordering::Relaxed);
        }
        if sink.write_all(&line).is_err() {
            retry_at = Some(Instant::now() + RETRY_INTERVAL);
            return false;
        }
        retry_at = None;
        true
    };

    loop {
        let timeout = if state.closing.load(Ordering::Acquire) {
            Duration::ZERO
        } else {
            next_report.saturating_duration_since(Instant::now())
        };
        match receiver.recv_timeout(timeout) {
            Ok(Some(record)) => {
                if !write_one(&record) {
                    state.dropped_records.fetch_add(1, Ordering::Relaxed);
                }
            }
            Ok(None) | Err(RecvTimeoutError::Disconnected) => {
                // Drain any remaining queued records non-blockingly before exiting.
                while let Ok(Some(record)) = receiver.try_recv() {
                    if !write_one(&record) {
                        state.dropped_records.fetch_add(1, Ordering::Relaxed);
                    }
                }
                break;
            }
            Err(RecvTimeoutError::Timeout)
                if timeout.is_zero() && state.closing.load(Ordering::Acquire) =>
            {
                break;
            }
            Err(RecvTimeoutError::Timeout) => {}
        }

        if Instant::now() >= next_report {
            flush_summary_counters(state, &mut write_one);
            next_report = Instant::now() + REPORT_INTERVAL;
        }
    }

    flush_summary_counters(state, &mut write_one);
    let _ = sink.flush();
}

fn flush_summary_counters(state: &WorkerState, write_one: &mut impl FnMut(&LogRecord) -> bool) {
    for (name, counter) in [
        ("log_dropped", &state.dropped_records),
        ("omitted_fields", &state.omitted_fields),
    ] {
        let n = counter.swap(0, Ordering::Relaxed);
        if n != 0 && !write_one(&LogRecord::summary(name, n)) {
            counter.fetch_add(n, Ordering::Relaxed);
        }
    }
}

/// Installs a sanitized process panic hook that emits a fixed `"process_panic"`
/// record with only source line/column metadata (never logging arbitrary panic
/// payload strings that could carry secrets).
pub fn install_sanitized_panic_hook(logger: OperationalLogger) {
    std::panic::set_hook(Box::new(move |info| {
        let mut rec = LogRecord::new(LogLevel::Error, "skystrike::logging", "process_panic");
        if let Some(loc) = info.location() {
            rec = rec
                .with_u64("line", u64::from(loc.line()))
                .with_u64("column", u64::from(loc.column()));
        }
        let _ = logger.publish(rec);
    }));
}

// ============================================================================
// Zero-Allocation `tracing::Subscriber` Bridge (`OperationalLayer`)
// ============================================================================

#[inline]
const fn map_tracing_level(level: &tracing::Level) -> LogLevel {
    match *level {
        tracing::Level::ERROR => LogLevel::Error,
        tracing::Level::WARN => LogLevel::Warn,
        tracing::Level::INFO => LogLevel::Info,
        tracing::Level::DEBUG => LogLevel::Debug,
        tracing::Level::TRACE => LogLevel::Trace,
    }
}

struct StackFieldVisitor<'a>(&'a mut LogFields);

impl tracing::field::Visit for StackFieldVisitor<'_> {
    fn record_f64(&mut self, field: &tracing::field::Field, value: f64) {
        self.0.put(field.name(), LogValue::Float(value));
    }

    fn record_i64(&mut self, field: &tracing::field::Field, value: i64) {
        self.0
            .put(field.name(), LogValue::Signed(i128::from(value)));
    }

    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        self.0
            .put(field.name(), LogValue::Unsigned(u128::from(value)));
    }

    fn record_i128(&mut self, field: &tracing::field::Field, value: i128) {
        self.0.put(field.name(), LogValue::Signed(value));
    }

    fn record_u128(&mut self, field: &tracing::field::Field, value: u128) {
        self.0.put(field.name(), LogValue::Unsigned(value));
    }

    fn record_bool(&mut self, field: &tracing::field::Field, value: bool) {
        self.0.put(field.name(), LogValue::Bool(value));
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.0.put(field.name(), LogValue::Text(value));
    }

    fn record_error(
        &mut self,
        field: &tracing::field::Field,
        _value: &(dyn std::error::Error + 'static),
    ) {
        self.0.omitted = self.0.omitted.saturating_add(1);
        self.0.put(field.name(), LogValue::Marker("[error]"));
    }

    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn fmt::Debug) {
        self.0.put_debug(field.name(), value);
    }
}

/// Zero-allocation `tracing::Subscriber` forwarding workspace `tracing` events
/// directly into an [`OperationalLogger`] stack [`LogRecord`] channel.
pub struct OperationalLayer {
    logger: OperationalLogger,
    next_span_id: AtomicU64,
}

impl OperationalLayer {
    /// Wraps an [`OperationalLogger`] as a `tracing::Subscriber`.
    pub fn new(logger: OperationalLogger) -> Self {
        Self {
            logger,
            next_span_id: AtomicU64::new(1),
        }
    }

    /// Returns a reference to the underlying [`OperationalLogger`].
    pub fn logger(&self) -> &OperationalLogger {
        &self.logger
    }

    /// Installs this [`OperationalLayer`] as the process-global `tracing` subscriber.
    pub fn install_global(self) -> Result<(), tracing::subscriber::SetGlobalDefaultError> {
        tracing::subscriber::set_global_default(self)
    }
}

impl tracing::Subscriber for OperationalLayer {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        self.logger
            .enabled(metadata.target(), map_tracing_level(metadata.level()))
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        let id = self.next_span_id.fetch_add(1, Ordering::Relaxed).max(1);
        tracing::span::Id::from_u64(id)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let meta = event.metadata();
        let level = map_tracing_level(meta.level());
        if !self.logger.enabled(meta.target(), level) {
            return;
        }
        let mut record = LogRecord::new(level, meta.target(), meta.name());
        event.record(&mut StackFieldVisitor(&mut record.fields));
        let _ = self.logger.publish(record);
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

fn sibling_path(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// Two-generation rotating log writer (`<path>` + `<path>.1`) with exclusive
/// sibling `.lock` coordination and crash-truncated-line recovery.
pub struct RotatingLogWriter {
    path: PathBuf,
    limit: u64,
    len: u64,
    active: Option<File>,
    _lock: File,
}

impl RotatingLogWriter {
    /// Opens or creates a rotating log at `path` bounded to `limit` bytes per generation.
    pub fn open(path: &Path, limit: u64) -> io::Result<Self> {
        if limit < MAX_LINE_BYTES as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "rotation limit must be at least 4096 bytes",
            ));
        }
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            reject_symlink(parent)?;
            if !parent.exists() {
                fs::create_dir_all(parent)?;
            }
        }
        reject_symlink(path)?;
        let lock_path = sibling_path(path, ".lock");
        reject_symlink(&lock_path)?;
        let lock = File::options()
            .create(true)
            .read(true)
            .append(true)
            .open(&lock_path)?;
        lock.try_lock().map_err(|e| match e {
            TryLockError::WouldBlock => io::Error::from(io::ErrorKind::AddrInUse),
            TryLockError::Error(err) => err,
        })?;

        let mut writer = Self {
            path: path.to_owned(),
            limit,
            len: 0,
            active: None,
            _lock: lock,
        };
        writer.reopen()?;
        Ok(writer)
    }

    fn reopen(&mut self) -> io::Result<()> {
        reject_symlink(&self.path)?;
        let mut active = File::options()
            .create(true)
            .read(true)
            .append(true)
            .open(&self.path)?;
        self.len = active.metadata()?.len();
        if self.len > 0 {
            let mut last = [0u8; 1];
            active.seek(SeekFrom::End(-1))?;
            active.read_exact(&mut last)?;
            // A prior crash may have left a partial frame; rotate instead of concatenating.
            if last[0] != b'\n' {
                self.len = self.limit;
            }
        }
        self.active = Some(active);
        Ok(())
    }

    fn rotate(&mut self) -> io::Result<()> {
        self.flush()?;
        drop(self.active.take());
        let previous = sibling_path(&self.path, ".1");
        reject_symlink(&previous)?;
        reject_symlink(&self.path)?;
        if previous.exists() {
            fs::remove_file(&previous)?;
        }
        fs::rename(&self.path, &previous)?;
        let fresh = File::options()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&self.path)?;
        self.active = Some(fresh);
        self.len = 0;
        Ok(())
    }
}

impl Write for RotatingLogWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.len() as u64 > self.limit {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "single log frame exceeds rotation limit",
            ));
        }
        if self.active.is_none() {
            self.reopen()?;
        }
        if self.len > self.limit - buf.len() as u64 {
            self.rotate()?;
        }
        if let Err(err) = self.active.as_mut().unwrap().write_all(buf) {
            self.active = None;
            return Err(err);
        }
        self.len += buf.len() as u64;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.active.as_mut().map_or(Ok(()), Write::flush)
    }
}

fn reject_symlink(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
        Ok(meta) => {
            if meta.is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "log path cannot be a symbolic link",
                ));
            }
            #[cfg(windows)]
            {
                use std::os::windows::fs::MetadataExt;
                const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
                if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "log path cannot be a reparse point",
                    ));
                }
            }
            Ok(())
        }
    }
}

#[cfg(windows)]
type OsFileIdentity = (u32, u32, u32);
#[cfg(not(windows))]
type OsFileIdentity = (u64, u64);

fn query_file_identity(file: &File) -> io::Result<OsFileIdentity> {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        win_thread::file_identity_by_handle(file.as_raw_handle())
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::fs::MetadataExt;
        let meta = file.metadata()?;
        Ok((meta.dev(), meta.ino()))
    }
}

fn open_existing_readonly(path: &Path) -> io::Result<Option<File>> {
    reject_symlink(path)?;
    match File::open(path) {
        Ok(f) => Ok(Some(f)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Reads the newest `limit` complete log lines in chronological order without
/// acquiring the writer lock, tolerating concurrent log rotation via OS file
/// identity checks (`GetFileInformationByHandle` on Windows).
pub fn tail_log(path: &Path, limit: usize) -> io::Result<Vec<String>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let mut active = open_existing_readonly(path)?;
    let mut lines = Vec::new();
    for attempt in 0..2 {
        lines.clear();
        let initial_id = active.as_ref().map(query_file_identity).transpose()?;
        if let Some(file) = active.take() {
            read_lines_backwards(file, limit, &mut lines)?;
        }
        let previous = if lines.len() < limit {
            open_existing_readonly(&sibling_path(path, ".1"))?
        } else {
            None
        };
        let current = open_existing_readonly(path)?;
        let current_id = current.as_ref().map(query_file_identity).transpose()?;
        if initial_id == current_id {
            if let Some(prev_file) = previous {
                read_lines_backwards(prev_file, limit, &mut lines)?;
            }
            break;
        }
        if attempt == 0 {
            active = current;
        }
    }
    lines.reverse();
    Ok(lines)
}

fn read_lines_backwards(mut file: File, limit: usize, lines: &mut Vec<String>) -> io::Result<()> {
    let mut end = file.metadata()?.len();
    let mut block = [0u8; 8192];
    let mut reversed = Vec::new();
    let mut seen_newline = false;

    while end > 0 && lines.len() < limit {
        let take = end.min(block.len() as u64) as usize;
        end -= take as u64;
        file.seek(SeekFrom::Start(end))?;
        file.read_exact(&mut block[..take])?;
        for &byte in block[..take].iter().rev() {
            if byte == b'\n' {
                if seen_newline {
                    push_reversed_line(&mut reversed, lines);
                    if lines.len() == limit {
                        return Ok(());
                    }
                }
                seen_newline = true;
            } else if seen_newline && reversed.len() < MAX_LINE_BYTES {
                reversed.push(byte);
            }
        }
    }
    if seen_newline && lines.len() < limit && !reversed.is_empty() {
        push_reversed_line(&mut reversed, lines);
    }
    Ok(())
}

fn push_reversed_line(reversed: &mut Vec<u8>, lines: &mut Vec<String>) {
    if reversed.len() < MAX_LINE_BYTES {
        reversed.reverse();
        if reversed.last() == Some(&b'\r') {
            reversed.pop();
        }
        if let Ok(text) = std::str::from_utf8(reversed) {
            lines.push(text.to_owned());
        }
    }
    reversed.clear();
}

#[cfg(windows)]
mod win_thread {
    use std::ffi::c_void;
    use std::io;

    const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
    const THREAD_PRIORITY_NORMAL: i32 = 0;

    #[repr(C)]
    #[derive(Default)]
    struct Filetime {
        low: u32,
        high: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ByHandleFileInformation {
        file_attributes: u32,
        creation_time: Filetime,
        last_access_time: Filetime,
        last_write_time: Filetime,
        volume_serial_number: u32,
        file_size_high: u32,
        file_size_low: u32,
        number_of_links: u32,
        file_index_high: u32,
        file_index_low: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn SetThreadPriority(h_thread: *mut c_void, priority: i32) -> i32;
        fn GetFileInformationByHandle(
            h_file: *mut c_void,
            info: *mut ByHandleFileInformation,
        ) -> i32;
    }

    pub(super) fn lower_current_thread_priority() {
        // SAFETY: `GetCurrentThread` returns the valid pseudo-handle for this thread.
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }

    pub(super) fn set_thread_priority_normal(handle: *mut c_void) {
        if !handle.is_null() {
            // SAFETY: Caller owns the live JoinHandle thread handle during Drop.
            unsafe {
                let _ = SetThreadPriority(handle, THREAD_PRIORITY_NORMAL);
            }
        }
    }

    pub(super) fn file_identity_by_handle(handle: *mut c_void) -> io::Result<(u32, u32, u32)> {
        let mut info = ByHandleFileInformation::default();
        // SAFETY: `handle` is an open Win32 file handle owned by caller's `File`.
        let ok = unsafe { GetFileInformationByHandle(handle, &mut info) };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok((
            info.volume_serial_number,
            info.file_index_high,
            info.file_index_low,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "skystrike_log_test_{label}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn stack_record_size_and_scalar_field_handling() {
        assert!(std::mem::size_of::<LogRecord>() <= 1024);

        struct HugeDebug;
        impl fmt::Debug for HugeDebug {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("canary")?;
                for _ in 0..300 {
                    f.write_str("x")?;
                }
                Ok(())
            }
        }

        let record = LogRecord::new(LogLevel::Info, "skystrike::control", "dispatch")
            .with_i64("i", i64::MIN)
            .with_u64("u", u64::MAX)
            .with_f64("nan", f64::NAN)
            .with_f64("ok", 1.25)
            .with_bool("flag", true)
            .with_debug("huge", &HugeDebug)
            .with_str(
                "long_url",
                &format!("https://user:pass@example.com/{}", "a".repeat(300)),
            )
            .with_error_marker("err")
            .with_bytes_marker("raw");

        assert!(record.fields.omitted >= 5);
        let collected: BTreeMap<_, _> = record.fields.iter().collect();
        assert_eq!(collected["i"], LogValue::Signed(i128::from(i64::MIN)));
        assert_eq!(collected["u"], LogValue::Unsigned(u128::from(u64::MAX)));
        assert_eq!(collected["nan"], LogValue::Marker("[non-finite]"));
        assert_eq!(collected["huge"], LogValue::Marker("[oversize]"));
        assert_eq!(collected["long_url"], LogValue::Marker("[oversize]"));
        assert_eq!(collected["err"], LogValue::Marker("[error]"));
        assert_eq!(collected["raw"], LogValue::Marker("[bytes]"));
    }

    #[test]
    fn redactor_scrubs_secrets_urls_ansi_bidi_debug_quotes_and_home() {
        let home = r"C:\Users\Alice";
        let redactor = Redactor::new(home);

        // URL userinfo + query + fragment
        assert_eq!(
            redactor.scrub("open https://user:secret@host.test:8443/v1?token=abc#frag now"),
            "open https://host.test:8443/v1 now"
        );

        // Secret prefixes + JWT + Bearer
        let secret_line =
            "tok sk-live12345 ghp_abcdef012345 AKIAIOSFODNN7EXAMPLE Bearer my.secret.tok";
        let cleaned = redactor.scrub(secret_line);
        assert!(!cleaned.contains("live12345"), "{cleaned}");
        assert!(!cleaned.contains("abcdef012345"), "{cleaned}");
        assert!(!cleaned.contains("AKIAIOSFODNN7EXAMPLE"), "{cleaned}");
        assert!(!cleaned.contains("my.secret.tok"), "{cleaned}");

        // Debug-escaped JSON secrets
        let debug_json = r#"payload="{\"api_key\": \"supersecret99\", \"ok\": 1}""#;
        let cleaned_debug = redactor.scrub(debug_json);
        assert!(!cleaned_debug.contains("supersecret99"), "{cleaned_debug}");
        assert!(cleaned_debug.contains("[redacted]"), "{cleaned_debug}");

        // ANSI CSI & OSC neutralization
        let ansi = "before \x1b[31;1mRED\x1b[0m mid \x1b]0;evil-title\x07 after";
        let cleaned_ansi = redactor.scrub(ansi);
        assert!(!cleaned_ansi.contains('\x1b'), "{cleaned_ansi}");
        assert!(cleaned_ansi.contains("[ansi]"), "{cleaned_ansi}");

        // BiDi override and C0 newline escaping
        let bidi = "safe\u{202E}evil\nforged\rline";
        let cleaned_bidi = redactor.scrub(bidi);
        assert!(!cleaned_bidi.contains('\u{202E}'), "{cleaned_bidi}");
        assert!(!cleaned_bidi.contains('\n'), "{cleaned_bidi}");
        assert!(!cleaned_bidi.contains('\r'), "{cleaned_bidi}");

        // strip_home on Windows normal, case-insensitive, Debug-escaped \\, and boundary check
        assert_eq!(
            redactor.scrub(r"path C:\Users\Alice\docs\file.txt"),
            r"path ~\docs\file.txt"
        );
        assert_eq!(
            redactor.scrub(r#"debug "c:\\users\\alice\\secret.json""#),
            r#"debug "~\\secret.json""#
        );
        // Must NOT strip sibling username C:\Users\Alice2
        assert_eq!(
            redactor.scrub(r"other C:\Users\Alice2\file.txt"),
            r"other C:\Users\Alice2\file.txt"
        );
    }

    #[test]
    fn jsonl_and_text_render_respects_line_budget_and_sensitive_field_names() {
        let redactor = Redactor::new(r"C:\Users\Neil");
        let rec = LogRecord::new(LogLevel::Warn, "skystrike::providers", "auth")
            .with_str("api_key", "raw-value-must-hide")
            .with_str("authorization", "Bearer raw-header")
            .with_str("path", r"C:\Users\Neil\cfg.toml")
            .with_u64("code", 200);

        let (jsonl, omitted) = redactor.render(&rec, LogFormat::Jsonl);
        assert_eq!(omitted, 0);
        let text = String::from_utf8(jsonl).unwrap();
        assert!(text.ends_with('\n'));
        assert!(text.len() <= MAX_LINE_BYTES);
        assert!(!text.contains("raw-value-must-hide"), "{text}");
        assert!(!text.contains("raw-header"), "{text}");
        assert!(!text.contains("Neil"), "{text}");
        assert!(text.contains("\"code\":200"), "{text}");
        assert!(text.contains("\"api_key\":\"[redacted]\""), "{text}");
    }

    #[test]
    fn filter_isolates_workspace_domains_and_blocks_foreign_crates() {
        let filter = LogFilter::parse("off,desktop=debug,proto=trace").unwrap();
        assert!(filter.enabled("skystrike::capture", LogLevel::Debug));
        assert!(filter.enabled("skystrike::capture::dxgi", LogLevel::Info));
        assert!(!filter.enabled("skystrike::capture", LogLevel::Trace));
        assert!(filter.enabled("skystrike::skyproto", LogLevel::Trace));
        assert!(!filter.enabled("skystrike::voice", LogLevel::Error));
        assert!(!filter.enabled("hyper::client", LogLevel::Error));
        assert!(!filter.enabled("tokio::net", LogLevel::Error));

        assert!(LogFilter::parse("").is_err());
        assert!(LogFilter::parse("unknown_domain=info").is_err());
    }

    #[test]
    fn rotating_writer_enforces_lock_rotates_two_generations_and_tails_lock_free() {
        let dir = unique_temp_dir("rotate");
        let path = dir.join("daemon.log");

        let mut writer = RotatingLogWriter::open(&path, 4096).unwrap();
        // Second concurrent opener must be rejected via sibling lock.
        let second = RotatingLogWriter::open(&path, 4096);
        assert!(
            matches!(second, Err(ref e) if e.kind() == io::ErrorKind::AddrInUse),
            "expected AddrInUse"
        );

        for i in 0..5 {
            writeln!(writer, "{i}{}", "x".repeat(2046)).unwrap();
        }
        writer.flush().unwrap();

        let prev = sibling_path(&path, ".1");
        assert_eq!(prev.metadata().unwrap().len(), 4096);
        assert_eq!(path.metadata().unwrap().len(), 2048);
        assert!(!sibling_path(&path, ".2").exists());

        // Lock-free backward tail reads newest lines in chronological order while locked.
        let all = tail_log(&path, 10).unwrap();
        let tags: Vec<u8> = all.iter().map(|l| l.as_bytes()[0]).collect();
        assert_eq!(tags, b"234");
        let last_two = tail_log(&path, 2).unwrap();
        assert_eq!(last_two[0].as_bytes()[0], b'3');
        assert_eq!(last_two[1].as_bytes()[0], b'4');

        drop(writer);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn background_worker_drains_and_redacts_on_shutdown() {
        let dir = unique_temp_dir("worker");
        let path = dir.join("ops.jsonl");
        let cfg = LogConfig {
            format: LogFormat::Jsonl,
            max_file_bytes: 8192,
            queue_capacity: 64,
            filter_spec: "info".to_owned(),
        };
        let (logger, guard) =
            start_logger(Some(&path), &cfg, Redactor::new(r"C:\Users\SecretUser")).unwrap();

        assert!(
            logger.publish(
                LogRecord::new(LogLevel::Info, "skystrike::control", "start")
                    .with_str("token", "sk-never-write-this")
                    .with_str("cfg", r"C:\Users\SecretUser\skystrike.toml")
            )
        );
        assert!(!logger.publish(LogRecord::new(
            LogLevel::Debug,
            "skystrike::control",
            "filtered_out"
        )));

        guard.shutdown();

        let lines = tail_log(&path, 10).unwrap();
        assert_eq!(lines.len(), 1, "expected 1 drained line: {lines:?}");
        assert!(!lines[0].contains("sk-never-write-this"));
        assert!(!lines[0].contains("SecretUser"));
        assert!(lines[0].contains("[redacted]"));
        assert!(lines[0].contains("skystrike.toml"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn span_inheritance_partial_crash_rotation_text_format_and_backpressure() {
        // 1. Span field inheritance: inner event fields win over outer span fields.
        let mut outer = LogFields::default();
        outer.put("req", LogValue::Unsigned(42));
        outer.put("phase", LogValue::Text("outer"));

        let mut rec =
            LogRecord::new(LogLevel::Info, "skystrike::control", "step").with_str("phase", "inner");
        rec.fields.inherit(&outer);
        let map: BTreeMap<_, _> = rec.fields.iter().collect();
        assert_eq!(map["req"], LogValue::Unsigned(42));
        assert_eq!(map["phase"], LogValue::Text("inner"));

        // 2. Text format rendering + JWT / PEM / header scrubbing.
        let redactor = Redactor::new(r"C:\Users\Dev");
        let jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U";
        let scrubbed_jwt = redactor.scrub(&format!("jwt={jwt} x-api-key: topsecret\nnext"));
        assert!(!scrubbed_jwt.contains("eyJzdWI"), "{scrubbed_jwt}");
        assert!(!scrubbed_jwt.contains("topsecret"), "{scrubbed_jwt}");
        let scrubbed_pem = redactor.scrub("-----BEGIN PRIVATE KEY-----abc\nrest");
        assert!(!scrubbed_pem.contains("PRIVATE KEY"), "{scrubbed_pem}");

        let (text_bytes, _) = redactor.render(&rec, LogFormat::Text);
        let text_line = String::from_utf8(text_bytes).unwrap();
        assert!(text_line.contains("INFO skystrike::control step"));
        assert!(text_line.contains("phase=inner"));
        assert!(text_line.contains("req=42"));
        assert!(text_line.ends_with('\n'));

        // 3. Partial crash line without trailing '\n' forces immediate rotation on reopen.
        let dir = unique_temp_dir("crash_rotate");
        let path = dir.join("crash.log");
        fs::write(&path, b"truncated-frame-without-newline").unwrap();
        {
            let mut writer = RotatingLogWriter::open(&path, 4096).unwrap();
            writeln!(writer, "fresh-line").unwrap();
            writer.flush().unwrap();
        }
        assert_eq!(
            fs::read(sibling_path(&path, ".1")).unwrap(),
            b"truncated-frame-without-newline"
        );
        assert_eq!(fs::read(&path).unwrap(), b"fresh-line\n");
        let _ = fs::remove_dir_all(&dir);

        // 4. Bounded queue backpressure increments dropped_count without blocking.
        struct SlowSink;
        impl Write for SlowSink {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                thread::sleep(Duration::from_millis(20));
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let (logger, guard) = start_logger_with_sink(
            SlowSink,
            LogFormat::Text,
            1,
            LogFilter::parse("info").unwrap(),
            Redactor::default(),
        )
        .unwrap();
        let mut dropped = 0usize;
        for i in 0..32u64 {
            if !logger.publish(
                LogRecord::new(LogLevel::Info, "skystrike::control", "burst").with_u64("i", i),
            ) {
                dropped += 1;
            }
        }
        assert!(
            dropped > 0,
            "bounded capacity=1 should drop bursts non-blockingly"
        );
        assert!(logger.dropped_count() >= dropped as u64);
        guard.shutdown();
    }

    #[test]
    fn operational_layer_captures_tracing_events_and_scrubs_secrets() {
        let dir = unique_temp_dir("layer");
        let path = dir.join("tracing.jsonl");
        let cfg = LogConfig {
            format: LogFormat::Jsonl,
            max_file_bytes: 8192,
            queue_capacity: 64,
            filter_spec: "info".to_owned(),
        };
        let (logger, guard) =
            start_logger(Some(&path), &cfg, Redactor::new(r"C:\Users\TraceUser")).unwrap();
        let layer = OperationalLayer::new(logger);

        tracing::subscriber::with_default(layer, || {
            tracing::warn!(
                target: "skystrike::control",
                api_key = "sk-live-secret-999",
                user_path = r"C:\Users\TraceUser\wallet.dat",
                step = 7u64,
                "layer_event"
            );
            tracing::error!(target: "external_crate::noisy", "must_be_ignored");
        });

        guard.shutdown();

        let lines = tail_log(&path, 10).unwrap();
        assert_eq!(
            lines.len(),
            1,
            "expected exactly 1 workspace tracing event: {lines:?}"
        );
        assert!(lines[0].contains("\"step\":7"), "{}", lines[0]);
        assert!(lines[0].contains("[redacted]"), "{}", lines[0]);
        assert!(!lines[0].contains("sk-live-secret-999"), "{}", lines[0]);
        assert!(!lines[0].contains("TraceUser"), "{}", lines[0]);
        assert!(!lines[0].contains("must_be_ignored"), "{}", lines[0]);

        let _ = fs::remove_dir_all(&dir);
    }
}
