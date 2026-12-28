//! Privacy-preserving structured session log, model activity records, latency
//! metrics, and audit timeline.
//!
//! Clean-room Rust rewrite of Freefall's `SessionLog.swift` (with URL/secret
//! scrubbing from `BrainLaunch.swift`) and `activity.py` (with `StreamTiming`
//! from `providers/base.py`).
//!
//! Design invariants:
//! - **Default-private logging**: literal text in a [`LogLine`] is public, while
//!   interpolated values are private unless explicitly marked public or
//!   matching a safe wire ID shape (`^[a-z]{0,8}[_-]?[0-9]{1,20}$`).
//! - **Secret & URL scrubbing**: both the public (`shown`) and private
//!   (`hidden`) halves of every log entry have brain URL credentials, query
//!   tokens, explicit secrets, and common API-key/JWT shapes redacted.
//! - **Counts and names only**: [`ModelCallRecord`] never carries prompts,
//!   replies, typed text, or screen text; every string field is truncated to
//!   [`MAX_TEXT`] Unicode scalar values.
//! - **Honest billing**: dollar costs come strictly from provider-reported
//!   billing (`BillingKind::Reported`), `0.0` for local/fake vendors, or `None`
//!   for subscription plans and unknown pricing — never estimates.

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Unified log subsystem identifier matching Freefall's `SessionLog.subsystem`.
pub const SUBSYSTEM: &str = "ai.freefall.app";

/// Maximum number of Unicode scalar values kept in any [`ModelCallRecord`]
/// string field (`activity.py::MAX_TEXT`).
pub const MAX_TEXT: usize = 64;

/// Placeholder used in [`LogLine::public_text`] for omitted private parts.
pub const REDACTED_ELLIPSIS: &str = "…";

/// Replacement token used by [`redact`] and [`scrub_url`].
pub const REDACTED_MARKER: &str = "[redacted]";

/// Vendors that run locally on the user's machine (zero per-request cost).
pub const LOCAL_VENDORS: &[&str] = &["ollama", "lmstudio"];

/// Scripted or fake planners with no underlying model (zero per-request cost).
pub const FAKE_VENDORS: &[&str] = &["fake", "demo", "scripted"];

/// Subscription-billed vendors whose per-request dollar cost is not reported.
pub const PLAN_VENDORS: &[&str] = &["chatgpt", "codex"];

/// Auth schemes recognized after `Authorization:` in addition to `Bearer` and
/// `Basic` (`BrainLaunch.swift::authSchemes`).
const EXTRA_AUTH_SCHEMES: &[&str] = &[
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

/// Query parameter keys whose values are redacted.
const SENSITIVE_QUERY_KEYS: &[&str] = &[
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

/// Header/key-value names whose non-scheme token values are redacted.
const SENSITIVE_HEADER_KEYS: &[&str] = &[
    "x-goog-api-key",
    "x-api-key",
    "api_key",
    "api-key",
    "apikey",
    "access_token",
    "access-token",
    "authorization",
];

/// Assignment keys (`key=value`) whose values are redacted.
const SENSITIVE_ASSIGNMENT_KEYS: &[&str] = &[
    "signature",
    "accountkey",
    "sharedaccesskey",
    "sharedaccesssignature",
];

/// Errors produced by session log and activity record operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SessionLogError {
    /// An unrecognized `model.call` source string was supplied.
    #[error("unknown model call source '{0}'")]
    UnknownSource(String),
}

// ---------------------------------------------------------------------------
// Privacy-aware LogLine & SessionLog (SessionLog.swift)
// ---------------------------------------------------------------------------

/// One segment of a [`LogLine`], tagged with whether it carries private data.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogPart {
    pub text: String,
    pub is_private: bool,
}

impl LogPart {
    /// Creates a public segment.
    pub fn public(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            is_private: false,
        }
    }

    /// Creates a private segment.
    pub fn private(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            is_private: true,
        }
    }
}

/// A structured log line that tracks which of its segments may appear in a
/// public system log.
///
/// Literal text is public; interpolated values are private by default unless
/// explicitly appended via [`LogLine::push_public`] or validated as a wire ID
/// via [`LogLine::push_id`] / [`LogLine::push_ids`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogLine {
    parts: Vec<LogPart>,
}

impl LogLine {
    /// Creates an empty log line.
    pub fn new() -> Self {
        Self { parts: Vec::new() }
    }

    /// Creates a log line from a single public literal string.
    pub fn literal(value: impl Into<String>) -> Self {
        Self {
            parts: vec![LogPart::public(value)],
        }
    }

    /// Returns the underlying segments of this line.
    pub fn parts(&self) -> &[LogPart] {
        &self.parts
    }

    /// Appends a public literal segment.
    pub fn push_literal(&mut self, literal: impl Into<String>) -> &mut Self {
        self.parts.push(LogPart::public(literal));
        self
    }

    /// Consuming builder variant of [`LogLine::push_literal`].
    pub fn with_literal(mut self, literal: impl Into<String>) -> Self {
        self.push_literal(literal);
        self
    }

    /// Appends a private interpolated value (default for dynamic values).
    pub fn push_private<T: fmt::Display>(&mut self, value: T) -> &mut Self {
        self.parts.push(LogPart::private(value.to_string()));
        self
    }

    /// Consuming builder variant of [`LogLine::push_private`].
    pub fn with_private<T: fmt::Display>(mut self, value: T) -> Self {
        self.push_private(value);
        self
    }

    /// Appends a value explicitly marked public.
    ///
    /// Only use for app-generated enums, counts, fixed labels, or error
    /// domains — never typed text, screen text, file/app names, URLs, or
    /// clipboard contents.
    pub fn push_public<T: fmt::Display>(&mut self, value: T) -> &mut Self {
        self.parts.push(LogPart::public(value.to_string()));
        self
    }

    /// Consuming builder variant of [`LogLine::push_public`].
    pub fn with_public<T: fmt::Display>(mut self, value: T) -> Self {
        self.push_public(value);
        self
    }

    /// Appends another [`LogLine`], preserving the privacy tags of all its
    /// parts.
    pub fn push_line(&mut self, line: &LogLine) -> &mut Self {
        self.parts.extend(line.parts.iter().cloned());
        self
    }

    /// Consuming builder variant of [`LogLine::push_line`].
    pub fn with_line(mut self, line: &LogLine) -> Self {
        self.push_line(line);
        self
    }

    /// Appends a wire ID: public only when [`LogLine::looks_like_id`] returns
    /// `true`, otherwise private.
    pub fn push_id(&mut self, id: &str) -> &mut Self {
        self.parts.push(LogPart {
            text: id.to_string(),
            is_private: !Self::looks_like_id(id),
        });
        self
    }

    /// Consuming builder variant of [`LogLine::push_id`].
    pub fn with_id(mut self, id: &str) -> Self {
        self.push_id(id);
        self
    }

    /// Appends a bracketed list of wire IDs (`[id1, id2]`), applying
    /// [`LogLine::looks_like_id`] to each element independently.
    pub fn push_ids<S: AsRef<str>>(&mut self, ids: &[S]) -> &mut Self {
        self.push_literal("[");
        for (i, id) in ids.iter().enumerate() {
            if i > 0 {
                self.push_literal(", ");
            }
            self.push_id(id.as_ref());
        }
        self.push_literal("]");
        self
    }

    /// Consuming builder variant of [`LogLine::push_ids`].
    pub fn with_ids<S: AsRef<str>>(mut self, ids: &[S]) -> Self {
        self.push_ids(ids);
        self
    }

    /// Returns the full unredacted line (for stdout, tests, and the private
    /// half of the system log).
    pub fn text(&self) -> String {
        let mut out = String::new();
        for part in &self.parts {
            out.push_str(&part.text);
        }
        out
    }

    /// Returns the public view of the line with every private segment replaced
    /// by `"…"`.
    pub fn public_text(&self) -> String {
        let mut out = String::new();
        for part in &self.parts {
            if part.is_private {
                out.push_str(REDACTED_ELLIPSIS);
            } else {
                out.push_str(&part.text);
            }
        }
        out
    }

    /// Returns `true` if any segment in this line is marked private.
    pub fn has_private(&self) -> bool {
        self.parts.iter().any(|p| p.is_private)
    }

    /// Returns `true` iff `s` matches the wire ID grammar
    /// `^[a-z]{0,8}[_-]?[0-9]{1,20}$`.
    pub fn looks_like_id(s: &str) -> bool {
        let bytes = s.as_bytes();
        let mut idx = 0usize;

        let mut letters = 0usize;
        while idx < bytes.len() && bytes[idx].is_ascii_lowercase() {
            letters += 1;
            idx += 1;
        }
        if letters > 8 {
            return false;
        }

        if idx < bytes.len() && (bytes[idx] == b'_' || bytes[idx] == b'-') {
            idx += 1;
        }

        let mut digits = 0usize;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            digits += 1;
            idx += 1;
        }

        idx == bytes.len() && (1..=20).contains(&digits)
    }
}

impl From<&str> for LogLine {
    fn from(value: &str) -> Self {
        Self::literal(value)
    }
}

impl From<String> for LogLine {
    fn from(value: String) -> Self {
        Self::literal(value)
    }
}

impl fmt::Display for LogLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.public_text())
    }
}

/// The public (`shown`) and optional private (`hidden`) halves produced by
/// [`SessionLog::fields`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionLogFields {
    /// Safe to expose in the public system log.
    pub shown: String,
    /// Full line with secrets/URL credentials scrubbed; `Some` only when the
    /// original [`LogLine`] contained at least one private segment.
    pub hidden: Option<String>,
}

/// Pure formatting & scrubbing entry points matching Freefall's `SessionLog`.
pub struct SessionLog;

impl SessionLog {
    /// Produces the scrubbed `(shown, hidden)` pair for a [`LogLine`].
    ///
    /// Both halves have any brain URL credentials and common secret/token
    /// shapes removed. `hidden` is `None` when `line.has_private()` is `false`.
    pub fn fields(line: &LogLine, url: Option<&str>) -> SessionLogFields {
        let scrub = |s: &str| match url {
            Some(u) => scrub_url(s, u),
            None => redact(s, &[]),
        };
        let shown = scrub(&line.public_text());
        let hidden = if line.has_private() {
            Some(scrub(&line.text()))
        } else {
            None
        };
        SessionLogFields { shown, hidden }
    }

    /// Formats a unified log notice string (`Freefall: <shown>` or
    /// `Freefall: <shown> | <hidden>`).
    pub fn format_notice(line: &LogLine, url: Option<&str>) -> String {
        let fields = Self::fields(line, url);
        match fields.hidden {
            Some(hidden) => format!("Freefall: {} | {}", fields.shown, hidden),
            None => format!("Freefall: {}", fields.shown),
        }
    }
}

// ---------------------------------------------------------------------------
// URL & Secret Redaction (BrainLaunch.swift::scrub / redact)
// ---------------------------------------------------------------------------

/// Returns the display form of a URL: `scheme://host[:port][path]` with user,
/// password, query, and fragment stripped.
pub fn display_url(raw_url: &str) -> String {
    let Some(scheme_end) = raw_url.find("://") else {
        return "the brain".to_string();
    };
    let scheme = &raw_url[..scheme_end];
    if scheme.is_empty()
        || !scheme
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        return "the brain".to_string();
    }

    let after_scheme = &raw_url[scheme_end + 3..];
    let without_fragment = after_scheme.split('#').next().unwrap_or(after_scheme);
    let without_query = without_fragment
        .split('?')
        .next()
        .unwrap_or(without_fragment);

    let (authority, path) = match without_query.find('/') {
        Some(slash) => (&without_query[..slash], &without_query[slash..]),
        None => (without_query, ""),
    };

    // Strip userinfo (`user:pass@`) up to the last `@` in the authority.
    let host_port = match authority.rfind('@') {
        Some(at) => &authority[at + 1..],
        None => authority,
    };

    if host_port.is_empty() {
        return "the brain".to_string();
    }

    format!("{scheme}://{host_port}{path}")
}

/// Extracts credential-bearing components from a URL: user, password, query
/// values, fragment, and their percent-decoded forms.
pub fn url_secrets(raw_url: &str) -> Vec<String> {
    let Some(scheme_end) = raw_url.find("://") else {
        return Vec::new();
    };
    let after_scheme = &raw_url[scheme_end + 3..];
    let mut raw_items: Vec<String> = Vec::new();

    let (before_fragment, fragment) = match after_scheme.split_once('#') {
        Some((b, f)) => (b, Some(f)),
        None => (after_scheme, None),
    };
    let (before_query, query) = match before_fragment.split_once('?') {
        Some((b, q)) => (b, Some(q)),
        None => (before_fragment, None),
    };

    let authority = match before_query.find('/') {
        Some(slash) => &before_query[..slash],
        None => before_query,
    };

    if let Some(at) = authority.rfind('@') {
        let userinfo = &authority[..at];
        match userinfo.split_once(':') {
            Some((user, pass)) => {
                if !user.is_empty() {
                    raw_items.push(user.to_string());
                }
                if !pass.is_empty() {
                    raw_items.push(pass.to_string());
                }
            }
            None => {
                if !userinfo.is_empty() {
                    raw_items.push(userinfo.to_string());
                }
            }
        }
    }

    if let Some(q) = query {
        for pair in q.split('&') {
            if let Some((_, val)) = pair.split_once('=')
                && !val.is_empty()
            {
                raw_items.push(val.to_string());
            }
        }
    }

    if let Some(f) = fragment
        && !f.is_empty()
    {
        raw_items.push(f.to_string());
    }

    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for item in raw_items {
        if seen.insert(item.clone()) {
            out.push(item.clone());
        }
        let decoded = percent_decode(&item);
        if !decoded.is_empty() && seen.insert(decoded.clone()) {
            out.push(decoded);
        }
    }
    out
}

/// Scrubs a connection/session message using a brain URL: replaces the full
/// URL with [`display_url`], redacts every URL credential of length `>= 4`
/// (longest first), and runs [`redact`] for standard token shapes.
pub fn scrub_url(text: &str, raw_url: &str) -> String {
    let mut out = if raw_url.is_empty() {
        text.to_string()
    } else {
        text.replace(raw_url, &display_url(raw_url))
    };

    let mut secrets: Vec<String> = url_secrets(raw_url)
        .into_iter()
        .filter(|s| s.chars().count() >= 4)
        .collect();
    secrets.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    secrets.dedup();

    for secret in &secrets {
        out = out.replace(secret, REDACTED_MARKER);
    }

    redact(&out, &[])
}

/// Redacts `user:password@` credentials inside any `scheme://...@host` token,
/// preserving the host even when the password contains `/` or `@`.
pub fn scrub_url_credentials(text: &str) -> String {
    if !text.contains("://") {
        return text.to_string();
    }

    let mut out = String::with_capacity(text.len());
    let mut token = String::new();

    let flush = |tok: &mut String, dst: &mut String| {
        if let Some(scheme) = tok.find("://") {
            let after_scheme = scheme + 3;
            if let Some(at) = tok.rfind('@')
                && at > after_scheme
            {
                dst.push_str(&tok[..after_scheme]);
                dst.push_str(REDACTED_MARKER);
                dst.push_str(&tok[at..]);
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

/// Scrubs explicit `secrets` (length `>= 8`, longest first), URL credentials,
/// and common API-key, auth-header, query-token, and JWT shapes from `text`.
pub fn redact(text: &str, secrets: &[&str]) -> String {
    let mut out = text.to_string();

    let mut dedup_secrets: Vec<&str> = secrets
        .iter()
        .copied()
        .filter(|s| s.chars().count() >= 8)
        .collect();
    dedup_secrets.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    dedup_secrets.dedup();

    for s in dedup_secrets {
        out = out.replace(s, REDACTED_MARKER);
    }

    out = scrub_url_credentials(&out);
    out = redact_bearer_and_basic(&out);
    out = redact_authorization_headers(&out);
    out = redact_sensitive_query_params(&out);
    out = redact_sensitive_headers(&out);
    out = redact_sensitive_assignments(&out);
    out = redact_prefixed_tokens(&out);
    out
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_bearer_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'~' | b'+' | b'/' | b'=' | b'-')
}

fn is_header_value_byte(b: u8) -> bool {
    !b.is_ascii_whitespace() && !matches!(b, b'"' | b'\'' | b',' | b';' | b'&' | b'}')
}

fn is_query_value_byte(b: u8) -> bool {
    !b.is_ascii_whitespace() && !matches!(b, b'&' | b'"' | b'\'' | b'<' | b'>')
}

fn is_auth_scheme_word(word: &str) -> bool {
    let lower = word.to_ascii_lowercase();
    if lower == "bearer" || lower == "basic" {
        return true;
    }
    if EXTRA_AUTH_SCHEMES.contains(&lower.as_str()) {
        return true;
    }
    if let Some(rest) = lower.strip_prefix("scram-sha-") {
        return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
    }
    false
}

fn redact_bearer_and_basic(text: &str) -> String {
    let bytes = text.as_bytes();
    let lower = text.to_ascii_lowercase();
    let lower_bytes = lower.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;

    while i < bytes.len() {
        let prev_is_word = i > 0 && is_word_byte(bytes[i - 1]);
        let matched_scheme = if !prev_is_word {
            if lower_bytes[i..].starts_with(b"bearer") {
                Some(6usize)
            } else if lower_bytes[i..].starts_with(b"basic") {
                Some(5usize)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(scheme_len) = matched_scheme {
            let mut j = i + scheme_len;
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
                    out.push_str(&text[i..i + scheme_len]);
                    out.push(' ');
                    out.push_str(REDACTED_MARKER);
                    i = j;
                    continue;
                }
            }
        }

        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn redact_authorization_headers(text: &str) -> String {
    let bytes = text.as_bytes();
    let lower = text.to_ascii_lowercase();
    let lower_bytes = lower.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;

    while i < bytes.len() {
        if lower_bytes[i..].starts_with(b"authorization") {
            let mut j = i + "authorization".len();
            if j < bytes.len() && bytes[j] == b'"' {
                j += 1;
            }
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && (bytes[j] == b':' || bytes[j] == b'=') {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'"' {
                    j += 1;
                }
                let val_start = j;

                // Read the first token word to see if it is a known auth scheme.
                let mut w_end = val_start;
                while w_end < bytes.len()
                    && (bytes[w_end].is_ascii_alphanumeric() || bytes[w_end] == b'-')
                {
                    w_end += 1;
                }
                let first_word = &text[val_start..w_end];
                if is_auth_scheme_word(first_word) {
                    let lower_word = first_word.to_ascii_lowercase();
                    if lower_word != "bearer" && lower_word != "basic" {
                        let mut k = w_end;
                        let ws_start = k;
                        while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                            k += 1;
                        }
                        if k > ws_start {
                            let tok_start = k;
                            while k < bytes.len() && is_header_value_byte(bytes[k]) {
                                k += 1;
                            }
                            if k - tok_start >= 6 {
                                out.push_str(&text[i..tok_start]);
                                out.push_str(REDACTED_MARKER);
                                i = k;
                                continue;
                            }
                        }
                    }
                } else {
                    // Raw authorization value without a known scheme: redact up to CR/LF/quote.
                    let mut k = val_start;
                    while k < bytes.len() && !matches!(bytes[k], b'\r' | b'\n' | b'"' | b'\'') {
                        k += 1;
                    }
                    if k > val_start && &text[val_start..k] != REDACTED_MARKER {
                        out.push_str(&text[i..val_start]);
                        out.push_str(REDACTED_MARKER);
                        i = k;
                        continue;
                    }
                }
            }
        }

        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn redact_sensitive_query_params(text: &str) -> String {
    let bytes = text.as_bytes();
    let lower = text.to_ascii_lowercase();
    let lower_bytes = lower.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;

    while i < bytes.len() {
        if matches!(bytes[i], b'?' | b'&' | b';') {
            let mut matched = None;
            for key in SENSITIVE_QUERY_KEYS {
                let klen = key.len();
                if lower_bytes[i + 1..].starts_with(key.as_bytes())
                    && i + 1 + klen < bytes.len()
                    && bytes[i + 1 + klen] == b'='
                {
                    matched = Some(i + 1 + klen + 1);
                    break;
                }
            }
            if let Some(val_start) = matched {
                let mut val_end = val_start;
                while val_end < bytes.len() && is_query_value_byte(bytes[val_end]) {
                    val_end += 1;
                }
                if val_end > val_start {
                    out.push_str(&text[i..val_start]);
                    out.push_str(REDACTED_MARKER);
                    i = val_end;
                    continue;
                }
            }
        }

        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn redact_sensitive_headers(text: &str) -> String {
    let bytes = text.as_bytes();
    let lower = text.to_ascii_lowercase();
    let lower_bytes = lower.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;

    while i < bytes.len() {
        let mut matched_len = None;
        for key in SENSITIVE_HEADER_KEYS {
            if lower_bytes[i..].starts_with(key.as_bytes()) {
                matched_len = Some(key.len());
                break;
            }
        }

        if let Some(klen) = matched_len {
            let mut j = i + klen;
            if j < bytes.len() && bytes[j] == b'"' {
                j += 1;
            }
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && (bytes[j] == b':' || bytes[j] == b'=') {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'"' {
                    j += 1;
                }
                let val_start = j;
                let mut val_end = val_start;
                while val_end < bytes.len() && is_header_value_byte(bytes[val_end]) {
                    val_end += 1;
                }
                let candidate = &text[val_start..val_end];
                if val_end - val_start >= 6
                    && !is_auth_scheme_word(candidate)
                    && candidate != REDACTED_MARKER
                {
                    out.push_str(&text[i..val_start]);
                    out.push_str(REDACTED_MARKER);
                    i = val_end;
                    continue;
                }
            }
        }

        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn redact_sensitive_assignments(text: &str) -> String {
    let bytes = text.as_bytes();
    let lower = text.to_ascii_lowercase();
    let lower_bytes = lower.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;

    while i < bytes.len() {
        let prev_is_word = i > 0 && is_word_byte(bytes[i - 1]);
        let mut matched_len = None;
        if !prev_is_word {
            for key in SENSITIVE_ASSIGNMENT_KEYS {
                if lower_bytes[i..].starts_with(key.as_bytes()) {
                    matched_len = Some(key.len());
                    break;
                }
            }
        }

        if let Some(klen) = matched_len {
            let mut j = i + klen;
            if j < bytes.len() && bytes[j] == b'"' {
                j += 1;
            }
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'=' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'"' {
                    j += 1;
                }
                let val_start = j;
                let mut val_end = val_start;
                while val_end < bytes.len() && is_header_value_byte(bytes[val_end]) {
                    val_end += 1;
                }
                if val_end - val_start >= 6 && &text[val_start..val_end] != REDACTED_MARKER {
                    out.push_str(&text[i..val_start]);
                    out.push_str(REDACTED_MARKER);
                    i = val_end;
                    continue;
                }
            }
        }

        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn redact_prefixed_tokens(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;

    while i < bytes.len() {
        let prev_is_word = i > 0 && is_word_byte(bytes[i - 1]);
        if !prev_is_word && let Some(end) = match_prefixed_token(bytes, i) {
            out.push_str(REDACTED_MARKER);
            i = end;
            continue;
        }

        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn match_prefixed_token(bytes: &[u8], start: usize) -> Option<usize> {
    let rest = &bytes[start..];

    // sk-[A-Za-z0-9_\-]{8,}
    if rest.starts_with(b"sk-") {
        let mut j = start + 3;
        while j < bytes.len()
            && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'-')
        {
            j += 1;
        }
        if j - (start + 3) >= 8 {
            return Some(j);
        }
    }

    // gsk_[A-Za-z0-9]{16,}
    if rest.starts_with(b"gsk_") {
        let mut j = start + 4;
        while j < bytes.len() && bytes[j].is_ascii_alphanumeric() {
            j += 1;
        }
        if j - (start + 4) >= 16 {
            return Some(j);
        }
    }

    // xai-[A-Za-z0-9]{16,}
    if rest.starts_with(b"xai-") {
        let mut j = start + 4;
        while j < bytes.len() && bytes[j].is_ascii_alphanumeric() {
            j += 1;
        }
        if j - (start + 4) >= 16 {
            return Some(j);
        }
    }

    // xox[abposr]-[A-Za-z0-9\-]{8,}
    if rest.len() >= 5
        && rest.starts_with(b"xox")
        && matches!(rest[3], b'a' | b'b' | b'p' | b'o' | b's' | b'r')
        && rest[4] == b'-'
    {
        let mut j = start + 5;
        while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'-') {
            j += 1;
        }
        if j - (start + 5) >= 8 {
            return Some(j);
        }
    }

    // vck_[A-Za-z0-9_\-]{16,}
    if rest.starts_with(b"vck_") {
        let mut j = start + 4;
        while j < bytes.len()
            && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'-')
        {
            j += 1;
        }
        if j - (start + 4) >= 16 {
            return Some(j);
        }
    }

    // AIza[0-9A-Za-z_\-]{30,}
    if rest.starts_with(b"AIza") {
        let mut j = start + 4;
        while j < bytes.len()
            && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'-')
        {
            j += 1;
        }
        if j - (start + 4) >= 30 {
            return Some(j);
        }
    }

    // JWT: eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}
    if rest.starts_with(b"eyJ") {
        let is_b64url = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
        let mut j = start + 3;
        while j < bytes.len() && is_b64url(bytes[j]) {
            j += 1;
        }
        if j - (start + 3) >= 8 && j < bytes.len() && bytes[j] == b'.' {
            j += 1;
            let p2 = j;
            while j < bytes.len() && is_b64url(bytes[j]) {
                j += 1;
            }
            if j - p2 >= 4 && j < bytes.len() && bytes[j] == b'.' {
                j += 1;
                let p3 = j;
                while j < bytes.len() && is_b64url(bytes[j]) {
                    j += 1;
                }
                if j - p3 >= 4 {
                    return Some(j);
                }
            }
        }
    }

    None
}

// ---------------------------------------------------------------------------
// Model Activity Records & Stream Timing (activity.py + providers/base.py)
// ---------------------------------------------------------------------------

/// Who issued a model request (`activity.py::SOURCES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelCallSource {
    Planner,
    Decider,
    Helper,
}

impl ModelCallSource {
    /// Wire string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Planner => "planner",
            Self::Decider => "decider",
            Self::Helper => "helper",
        }
    }
}

impl fmt::Display for ModelCallSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ModelCallSource {
    type Err = SessionLogError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "planner" => Ok(Self::Planner),
            "decider" => Ok(Self::Decider),
            "helper" => Ok(Self::Helper),
            other => Err(SessionLogError::UnknownSource(other.to_string())),
        }
    }
}

/// How the dollar cost of a model call was determined (`activity.py::cost`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BillingKind {
    /// Provider explicitly reported a non-negative `cost_usd` for this request.
    Reported,
    /// Local inference engine (`ollama`, `lmstudio`): `$0.00`.
    Local,
    /// Scripted/demo provider (`fake`, `demo`, `scripted`): `$0.00`.
    Fake,
    /// Subscription plan (`chatgpt`, `codex`): per-request cost is `None`.
    Plan,
    /// Pricing unknown: per-request cost is `None`, never estimated.
    Unknown,
}

impl BillingKind {
    /// Wire string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Reported => "reported",
            Self::Local => "local",
            Self::Fake => "fake",
            Self::Plan => "plan",
            Self::Unknown => "unknown",
        }
    }
}

impl fmt::Display for BillingKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Monotonic wall-clock marks (in seconds) and usage counters for one streamed
/// model request (`providers/base.py::StreamTiming`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StreamTiming {
    /// Monotonic timestamp (seconds) when the request started.
    pub request_start_secs: f64,
    /// Monotonic timestamp (seconds) when response headers arrived.
    pub headers_at_secs: Option<f64>,
    /// Monotonic timestamp (seconds) when the first non-empty text delta arrived.
    pub first_token_at_secs: Option<f64>,
    /// Monotonic timestamp (seconds) when the stream finished.
    pub done_at_secs: Option<f64>,
    /// Prompt/input tokens reported by the provider.
    pub input_tokens: Option<u64>,
    /// Completion/output tokens reported by the provider.
    pub output_tokens: Option<u64>,
    /// Provider-billed cost in USD (`usage.cost`); never estimated.
    pub cost_usd: Option<f64>,
    /// True if the reply hit `max_tokens` and may be cut mid-line.
    pub truncated: bool,
}

impl StreamTiming {
    /// Creates a new timing record anchored at `request_start_secs`.
    pub fn new(request_start_secs: f64) -> Self {
        Self {
            request_start_secs,
            ..Self::default()
        }
    }

    /// Marks the first arrival of response headers (idempotent).
    pub fn mark_headers(&mut self, now_secs: f64) {
        if self.headers_at_secs.is_none() {
            self.headers_at_secs = Some(now_secs);
        }
    }

    /// Marks the first non-empty output token (idempotent).
    pub fn mark_token(&mut self, now_secs: f64) {
        if self.first_token_at_secs.is_none() {
            self.first_token_at_secs = Some(now_secs);
        }
    }

    /// Marks completion of the streamed response.
    pub fn mark_done(&mut self, now_secs: f64) {
        self.done_at_secs = Some(now_secs);
    }

    /// Transport latency in milliseconds (`headers_at - request_start`).
    pub fn transport_latency_ms(&self) -> Option<f64> {
        self.headers_at_secs
            .map(|h| ((h - self.request_start_secs) * 1000.0).max(0.0))
    }

    /// Time to first token in milliseconds (`first_token_at - request_start`).
    pub fn ttft_ms(&self) -> Option<f64> {
        self.first_token_at_secs
            .map(|t| ((t - self.request_start_secs) * 1000.0).max(0.0))
    }

    /// Total request latency in milliseconds (`done_at - request_start`).
    pub fn total_latency_ms(&self) -> Option<f64> {
        self.done_at_secs
            .map(|d| ((d - self.request_start_secs) * 1000.0).max(0.0))
    }

    /// Streaming generation phase in milliseconds (`done_at - first_token_at`).
    pub fn stream_duration_ms(&self) -> Option<f64> {
        match (self.first_token_at_secs, self.done_at_secs) {
            (Some(t), Some(d)) => Some(((d - t) * 1000.0).max(0.0)),
            _ => None,
        }
    }
}

/// Truncates `s` to at most [`MAX_TEXT`] Unicode scalar values.
pub fn short_text(s: &str) -> String {
    s.chars().take(MAX_TEXT).collect()
}

/// Splits `"vendor:model"` on the first `':'` (`activity.py::split_name`).
///
/// If no `':'` is present, returns `(name, "")`.
pub fn split_provider_name(name: &str) -> (&str, &str) {
    match name.split_once(':') {
        Some((vendor, model)) => (vendor, model),
        None => (name, ""),
    }
}

/// Resolves `(usd, billing)` for one request (`activity.py::cost`).
///
/// A finite, non-negative `reported_cost_usd` always wins as
/// [`BillingKind::Reported`]. Otherwise local/fake vendors report `0.0`,
/// subscription plans report `None` with [`BillingKind::Plan`], and anything
/// else reports `None` with [`BillingKind::Unknown`].
pub fn resolve_cost(vendor: &str, reported_cost_usd: Option<f64>) -> (Option<f64>, BillingKind) {
    if let Some(cost) = reported_cost_usd
        && cost.is_finite()
        && cost >= 0.0
    {
        return (Some(cost), BillingKind::Reported);
    }
    if LOCAL_VENDORS.contains(&vendor) {
        return (Some(0.0), BillingKind::Local);
    }
    if FAKE_VENDORS.contains(&vendor) {
        return (Some(0.0), BillingKind::Fake);
    }
    if PLAN_VENDORS.contains(&vendor) {
        return (None, BillingKind::Plan);
    }
    (None, BillingKind::Unknown)
}

/// Structured `model.call` payload for one model request (`activity.py::model_call`).
///
/// Contains counts, latency metrics, and short names only — never prompts,
/// replies, typed text, or screen text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelCallRecord {
    pub task_id: Option<String>,
    pub source: ModelCallSource,
    pub provider: String,
    pub model: String,
    pub turn: Option<u32>,
    pub images: u32,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub usd: Option<f64>,
    pub billing: BillingKind,
    pub cmd_ids: Vec<String>,
    pub transport_latency_ms: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub total_latency_ms: Option<f64>,
    pub truncated: bool,
}

impl ModelCallRecord {
    /// Builds a [`ModelCallRecord`] from a [`ModelCallSource`] and
    /// [`StreamTiming`].
    pub fn from_timing(
        source: ModelCallSource,
        provider_name: &str,
        timing: &StreamTiming,
        images: i32,
        task_id: Option<&str>,
        turn: Option<u32>,
        cmd_ids: &[&str],
    ) -> Self {
        let (vendor, model) = split_provider_name(provider_name);
        let (usd, billing) = resolve_cost(vendor, timing.cost_usd);
        Self {
            task_id: task_id.map(short_text),
            source,
            provider: short_text(vendor),
            model: short_text(model),
            turn,
            images: images.max(0) as u32,
            input_tokens: timing.input_tokens,
            output_tokens: timing.output_tokens,
            usd,
            billing,
            cmd_ids: cmd_ids.iter().map(|c| short_text(c)).collect(),
            transport_latency_ms: timing.transport_latency_ms(),
            ttft_ms: timing.ttft_ms(),
            total_latency_ms: timing.total_latency_ms(),
            truncated: timing.truncated,
        }
    }
}

/// Convenience constructor matching `activity.py::model_call`, validating the
/// string `source` against `planner | decider | helper`.
pub fn model_call(
    source: &str,
    provider_name: &str,
    timing: &StreamTiming,
    images: i32,
    task_id: Option<&str>,
    turn: Option<u32>,
    cmd_ids: &[&str],
) -> Result<ModelCallRecord, SessionLogError> {
    let parsed_source = ModelCallSource::from_str(source)?;
    Ok(ModelCallRecord::from_timing(
        parsed_source,
        provider_name,
        timing,
        images,
        task_id,
        turn,
        cmd_ids,
    ))
}

// ---------------------------------------------------------------------------
// Session Turn Timeline, Latency Summary & Audit Log
// ---------------------------------------------------------------------------

/// One scrubbed audit log entry recorded on the session timeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditEntry {
    /// Monotonic session timestamp in seconds (rounded to 4 decimal places).
    pub t_secs_x10000: u64,
    /// Publicly visible scrubbed line.
    pub shown: String,
    /// Private full scrubbed line (present only when private segments existed).
    pub hidden: Option<String>,
}

impl AuditEntry {
    /// Timestamp in seconds.
    pub fn timestamp_secs(&self) -> f64 {
        self.t_secs_x10000 as f64 / 10_000.0
    }
}

/// Summary statistics over a set of latency samples in milliseconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatencySummary {
    pub count: usize,
    pub min_ms: f64,
    pub max_ms: f64,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
}

impl LatencySummary {
    /// Computes latency percentiles from a slice of finite non-negative
    /// millisecond samples. Returns `None` if no valid samples are present.
    pub fn from_samples(samples: &[f64]) -> Option<Self> {
        let mut sorted: Vec<f64> = samples
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .collect();
        if sorted.is_empty() {
            return None;
        }
        sorted.sort_by(|a, b| a.total_cmp(b));
        let count = sorted.len();
        let sum: f64 = sorted.iter().sum();
        Some(Self {
            count,
            min_ms: sorted[0],
            max_ms: sorted[count - 1],
            mean_ms: sum / count as f64,
            p50_ms: percentile(&sorted, 0.50),
            p95_ms: percentile(&sorted, 0.95),
        })
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    let clamped = p.clamp(0.0, 1.0);
    let idx = ((sorted.len() - 1) as f64 * clamped).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Aggregated metrics across a session's audit log and model activity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionAuditSummary {
    pub total_entries: usize,
    pub total_model_calls: usize,
    pub total_images: u64,
    pub total_input_tokens: u64,
    pub total_output_tokens: u64,
    /// Sum of all known dollar costs (`Reported`, `Local`, `Fake`).
    pub known_usd: f64,
    /// True if at least one model call had `Plan` or `Unknown` billing.
    pub has_unpriced_calls: bool,
    pub ttft_summary: Option<LatencySummary>,
    pub total_latency_summary: Option<LatencySummary>,
    pub calls_by_source: BTreeMap<ModelCallSource, usize>,
}

/// In-memory session timeline combining scrubbed [`AuditEntry`] records and
/// [`ModelCallRecord`] activity metrics.
#[derive(Debug, Clone, Default)]
pub struct SessionTimeline {
    brain_url: Option<String>,
    entries: Vec<AuditEntry>,
    model_calls: Vec<ModelCallRecord>,
}

impl SessionTimeline {
    /// Creates an empty session timeline with an optional brain URL whose
    /// credentials will be scrubbed from all recorded log lines.
    pub fn new(brain_url: Option<String>) -> Self {
        Self {
            brain_url,
            entries: Vec::new(),
            model_calls: Vec::new(),
        }
    }

    /// Updates the brain URL used for scrubbing future log entries.
    pub fn set_brain_url(&mut self, brain_url: Option<String>) {
        self.brain_url = brain_url;
    }

    /// Records a privacy-aware [`LogLine`] at monotonic timestamp `t_secs`.
    pub fn record_line(&mut self, t_secs: f64, line: &LogLine) -> &AuditEntry {
        let fields = SessionLog::fields(line, self.brain_url.as_deref());
        let scaled = if t_secs.is_finite() && t_secs >= 0.0 {
            (t_secs * 10_000.0).round() as u64
        } else {
            0
        };
        self.entries.push(AuditEntry {
            t_secs_x10000: scaled,
            shown: fields.shown,
            hidden: fields.hidden,
        });
        self.entries.last().expect("entry just pushed")
    }

    /// Records a [`ModelCallRecord`] on the session timeline.
    pub fn record_model_call(&mut self, record: ModelCallRecord) {
        self.model_calls.push(record);
    }

    /// Returns all recorded audit log entries in chronological order.
    pub fn entries(&self) -> &[AuditEntry] {
        &self.entries
    }

    /// Returns all recorded model calls in chronological order.
    pub fn model_calls(&self) -> &[ModelCallRecord] {
        &self.model_calls
    }

    /// Returns all model calls belonging to a specific turn number.
    pub fn calls_for_turn(&self, turn: u32) -> Vec<&ModelCallRecord> {
        self.model_calls
            .iter()
            .filter(|c| c.turn == Some(turn))
            .collect()
    }

    /// Computes aggregate token, cost, source, and latency metrics for the
    /// session.
    pub fn summary(&self) -> SessionAuditSummary {
        let mut total_images = 0u64;
        let mut total_input_tokens = 0u64;
        let mut total_output_tokens = 0u64;
        let mut known_usd = 0.0f64;
        let mut has_unpriced_calls = false;
        let mut ttfts = Vec::new();
        let mut totals = Vec::new();
        let mut calls_by_source: BTreeMap<ModelCallSource, usize> = BTreeMap::new();

        for call in &self.model_calls {
            total_images += u64::from(call.images);
            if let Some(inp) = call.input_tokens {
                total_input_tokens += inp;
            }
            if let Some(out) = call.output_tokens {
                total_output_tokens += out;
            }
            match call.usd {
                Some(usd) if usd.is_finite() && usd >= 0.0 => known_usd += usd,
                _ => has_unpriced_calls = true,
            }
            if let Some(ttft) = call.ttft_ms {
                ttfts.push(ttft);
            }
            if let Some(total) = call.total_latency_ms {
                totals.push(total);
            }
            *calls_by_source.entry(call.source).or_insert(0) += 1;
        }

        SessionAuditSummary {
            total_entries: self.entries.len(),
            total_model_calls: self.model_calls.len(),
            total_images,
            total_input_tokens,
            total_output_tokens,
            known_usd,
            has_unpriced_calls,
            ttft_summary: LatencySummary::from_samples(&ttfts),
            total_latency_summary: LatencySummary::from_samples(&totals),
            calls_by_source,
        }
    }

    /// Clears all recorded entries and model calls while keeping `brain_url`.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.model_calls.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_URL: &str = "ws://127.0.0.1:8765/v1/session?token=sekrit-token-value";

    #[test]
    fn user_content_is_never_public() {
        let content = "open ~/Documents/payslip.pdf and paste hunter2";
        let line = LogLine::literal("capture failed for ").with_private(content);
        let fields = SessionLog::fields(&line, Some(SAMPLE_URL));
        assert_eq!(fields.shown, "capture failed for …");
        assert_eq!(
            fields.hidden.as_deref(),
            Some("capture failed for open ~/Documents/payslip.pdf and paste hunter2")
        );
    }

    #[test]
    fn public_only_line_has_no_hidden_half() {
        let line = LogLine::literal("connected to brain, mode ").with_public("drive");
        let fields = SessionLog::fields(&line, Some(SAMPLE_URL));
        assert_eq!(fields.shown, "connected to brain, mode drive");
        assert_eq!(fields.hidden, None);
        assert_eq!(
            SessionLog::format_notice(&line, Some(SAMPLE_URL)),
            "Freefall: connected to brain, mode drive"
        );
    }

    #[test]
    fn url_secrets_are_scrubbed_from_both_halves() {
        let line = LogLine::literal("closed ")
            .with_private("sekrit-token-value")
            .with_literal(" ")
            .with_public(SAMPLE_URL);
        let fields = SessionLog::fields(&line, Some(SAMPLE_URL));
        assert!(!fields.shown.contains("sekrit"));
        assert!(fields.shown.contains("ws://127.0.0.1:8765/v1/session"));
        let hidden = fields.hidden.expect("private part present");
        assert!(!hidden.contains("sekrit"));
        assert!(hidden.contains("[redacted]"));
    }

    #[test]
    fn only_id_shaped_strings_are_public() {
        let ids = ["c_000000000012", "c1", "my secret words", "hunter2x"];
        let line = LogLine::literal("nack ").with_ids(&ids);
        let fields = SessionLog::fields(&line, None);
        assert_eq!(fields.shown, "nack [c_000000000012, c1, …, …]");
        assert_eq!(
            fields.hidden.as_deref(),
            Some("nack [c_000000000012, c1, my secret words, hunter2x]")
        );
    }

    #[test]
    fn looks_like_id_edge_cases() {
        assert!(LogLine::looks_like_id("0"));
        assert!(LogLine::looks_like_id("c1"));
        assert!(LogLine::looks_like_id("c_000000000012"));
        assert!(LogLine::looks_like_id("abcdefgh-12345678901234567890"));
        assert!(!LogLine::looks_like_id(""));
        assert!(!LogLine::looks_like_id("abcdefghi-1")); // 9 letters
        assert!(!LogLine::looks_like_id("a_123456789012345678901")); // 21 digits
        assert!(!LogLine::looks_like_id("C_1")); // uppercase
        assert!(!LogLine::looks_like_id("a__1")); // two separators
        assert!(!LogLine::looks_like_id("hunter2x"));
    }

    #[test]
    fn nested_log_line_preserves_privacy() {
        let note = LogLine::literal("Blocked by ").with_private("Slack");
        let line = LogLine::literal("cmd ")
            .with_id("c_000000000001")
            .with_literal(": ")
            .with_line(&note);
        let fields = SessionLog::fields(&line, Some(SAMPLE_URL));
        assert_eq!(fields.shown, "cmd c_000000000001: Blocked by …");
        assert_eq!(
            fields.hidden.as_deref(),
            Some("cmd c_000000000001: Blocked by Slack")
        );
    }

    #[test]
    fn redact_handles_keys_headers_urls_and_jwt() {
        let text = "proxy http://alice:p@ss/word@proxy.local:8080/x \
                    Authorization: Bearer abcdef123456 \
                    key sk-proj-1234567890abcdef \
                    groq gsk_1234567890abcdef \
                    xai xai-1234567890abcdef \
                    slack xoxb-1234567890 \
                    jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig12345 \
                    ?api_key=supersecret&ok=1";
        let scrubbed = redact(text, &["my-long-secret-value", "short"]);
        assert!(!scrubbed.contains("p@ss/word"));
        assert!(scrubbed.contains("http://[redacted]@proxy.local:8080/x"));
        assert!(scrubbed.contains("Bearer [redacted]"));
        assert!(!scrubbed.contains("sk-proj-1234567890abcdef"));
        assert!(!scrubbed.contains("gsk_1234567890abcdef"));
        assert!(!scrubbed.contains("xai-1234567890abcdef"));
        assert!(!scrubbed.contains("xoxb-1234567890"));
        assert!(!scrubbed.contains("eyJhbGciOiJIUzI1NiJ9"));
        assert!(scrubbed.contains("?api_key=[redacted]&ok=1"));
    }

    #[test]
    fn redact_replaces_longest_secret_first() {
        let text = "value=abcdefgh12345678";
        let scrubbed = redact(text, &["abcdefgh", "abcdefgh12345678"]);
        assert_eq!(scrubbed, "value=[redacted]");
    }

    #[test]
    fn split_provider_name_and_short_text_unicode_safe() {
        assert_eq!(
            split_provider_name("openrouter:google/gemini-3.1-flash-lite"),
            ("openrouter", "google/gemini-3.1-flash-lite")
        );
        assert_eq!(split_provider_name("ollama"), ("ollama", ""));

        let long_unicode = "é".repeat(80);
        let shortened = short_text(&long_unicode);
        assert_eq!(shortened.chars().count(), MAX_TEXT);
    }

    #[test]
    fn resolve_cost_rules_match_activity_py() {
        assert_eq!(
            resolve_cost("openrouter", Some(0.0042)),
            (Some(0.0042), BillingKind::Reported)
        );
        // Reported cost takes precedence even for local/fake vendors.
        assert_eq!(
            resolve_cost("ollama", Some(0.0)),
            (Some(0.0), BillingKind::Reported)
        );
        // Negative or non-finite reported cost falls back to vendor rules.
        assert_eq!(
            resolve_cost("ollama", Some(-1.0)),
            (Some(0.0), BillingKind::Local)
        );
        assert_eq!(
            resolve_cost("lmstudio", Some(f64::NAN)),
            (Some(0.0), BillingKind::Local)
        );
        assert_eq!(resolve_cost("fake", None), (Some(0.0), BillingKind::Fake));
        assert_eq!(resolve_cost("demo", None), (Some(0.0), BillingKind::Fake));
        assert_eq!(
            resolve_cost("scripted", None),
            (Some(0.0), BillingKind::Fake)
        );
        assert_eq!(resolve_cost("chatgpt", None), (None, BillingKind::Plan));
        assert_eq!(resolve_cost("codex", None), (None, BillingKind::Plan));
        assert_eq!(resolve_cost("openai", None), (None, BillingKind::Unknown));
    }

    #[test]
    fn model_call_validates_source_and_clamps_fields() {
        let mut timing = StreamTiming::new(10.0);
        timing.mark_headers(10.12);
        timing.mark_token(10.35);
        timing.mark_done(11.10);
        timing.input_tokens = Some(1200);
        timing.output_tokens = Some(85);
        timing.cost_usd = Some(0.0015);

        let err = model_call("invalid", "openai:gpt-5", &timing, 1, None, None, &[]).unwrap_err();
        assert_eq!(err, SessionLogError::UnknownSource("invalid".to_string()));

        let long_id = "t".repeat(100);
        let rec = model_call(
            "planner",
            "openrouter:google/gemini-3.1-flash-lite",
            &timing,
            -3,
            Some(&long_id),
            Some(2),
            &["c_000000000001"],
        )
        .unwrap();

        assert_eq!(rec.source, ModelCallSource::Planner);
        assert_eq!(rec.provider, "openrouter");
        assert_eq!(rec.model, "google/gemini-3.1-flash-lite");
        assert_eq!(rec.turn, Some(2));
        assert_eq!(rec.images, 0);
        assert_eq!(rec.task_id.as_deref().map(|s| s.len()), Some(MAX_TEXT));
        assert_eq!(rec.input_tokens, Some(1200));
        assert_eq!(rec.output_tokens, Some(85));
        assert_eq!(rec.usd, Some(0.0015));
        assert_eq!(rec.billing, BillingKind::Reported);
        assert_eq!(rec.cmd_ids, vec!["c_000000000001"]);
        assert!((rec.transport_latency_ms.unwrap() - 120.0).abs() < 1e-6);
        assert!((rec.ttft_ms.unwrap() - 350.0).abs() < 1e-6);
        assert!((rec.total_latency_ms.unwrap() - 1100.0).abs() < 1e-6);
    }

    #[test]
    fn session_timeline_aggregates_audit_and_latency_metrics() {
        let mut timeline = SessionTimeline::new(Some(SAMPLE_URL.to_string()));
        timeline.record_line(
            0.25,
            &LogLine::literal("connected, token ").with_private("sekrit-token-value"),
        );

        let mut t1 = StreamTiming::new(1.0);
        t1.mark_token(1.2);
        t1.mark_done(1.8);
        t1.input_tokens = Some(500);
        t1.output_tokens = Some(40);
        t1.cost_usd = Some(0.002);
        timeline.record_model_call(ModelCallRecord::from_timing(
            ModelCallSource::Planner,
            "openrouter:anthropic/claude-haiku",
            &t1,
            2,
            Some("task_1"),
            Some(1),
            &["c_0001"],
        ));

        let mut t2 = StreamTiming::new(2.0);
        t2.mark_token(2.4);
        t2.mark_done(3.0);
        t2.input_tokens = Some(300);
        t2.output_tokens = Some(20);
        timeline.record_model_call(ModelCallRecord::from_timing(
            ModelCallSource::Decider,
            "chatgpt:default",
            &t2,
            1,
            Some("task_1"),
            Some(1),
            &[],
        ));

        assert_eq!(timeline.entries().len(), 1);
        assert!(!timeline.entries()[0].shown.contains("sekrit"));
        let hidden = timeline.entries()[0].hidden.as_deref().unwrap();
        assert!(!hidden.contains("sekrit"));
        assert_eq!(timeline.calls_for_turn(1).len(), 2);

        let summary = timeline.summary();
        assert_eq!(summary.total_entries, 1);
        assert_eq!(summary.total_model_calls, 2);
        assert_eq!(summary.total_images, 3);
        assert_eq!(summary.total_input_tokens, 800);
        assert_eq!(summary.total_output_tokens, 60);
        assert!((summary.known_usd - 0.002).abs() < 1e-9);
        assert!(summary.has_unpriced_calls);
        assert_eq!(
            summary.calls_by_source.get(&ModelCallSource::Planner),
            Some(&1)
        );
        assert_eq!(
            summary.calls_by_source.get(&ModelCallSource::Decider),
            Some(&1)
        );

        let ttft = summary.ttft_summary.expect("ttft summary");
        assert_eq!(ttft.count, 2);
        assert!((ttft.min_ms - 200.0).abs() < 1e-6);
        assert!((ttft.max_ms - 400.0).abs() < 1e-6);
        assert!((ttft.mean_ms - 300.0).abs() < 1e-6);
    }
}
