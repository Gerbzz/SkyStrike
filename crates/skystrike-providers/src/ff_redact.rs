//! Secret/token text redaction, frame privacy guard, password-manager exclusion
//! rules, and destination disclosure / egress policy.
//!
//! Clean-room pure-Rust port of Freefall's `redact.py`, `privacy.py`,
//! `capture/backends.py` password-manager exclusions, and `safety/egress.py`
//! destination disclosure rules. Uses zero external regex or image crates.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::io::{self, Write};
use std::net::IpAddr;
use std::sync::{OnceLock, RwLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

// ============================================================================
// Constants
// ============================================================================

/// Replacement marker inserted in place of scrubbed secrets and tokens.
pub const MARK: &str = "[redacted]";

/// Maximum number of characters scanned by [`redact`] and [`scrub_long_tokens`].
pub const MAX_SCAN: usize = 64 * 1024;

/// Minimum length for an environment variable or extra secret value to be scrubbed.
pub const MIN_SECRET_LEN: usize = 8;

/// Prefix/suffix length used to detect secrets truncated before scrubbing.
pub const CUT_LEN: usize = 12;

/// Grayscale luma threshold above which a pixel counts as visible content.
pub const LIT: u8 = 24;

/// Default maximum allowed fraction of lit pixels outside a target app box.
pub const MAX_LIT_OUTSIDE: f64 = 0.02;

/// Default maximum allowed fraction of lit pixels outside known window rects in [`FrameGuard`].
pub const DEFAULT_FRAME_GUARD_LIMIT: f64 = 0.005;

/// Default pixel padding applied around window rects for JPEG edge bleed.
pub const DEFAULT_RECT_PAD: i32 = 6;

/// Default maximum seconds a [`FrameGuard`] will hold unknown-size frames before tripping.
pub const DEFAULT_MAX_HELD_SECS: f64 = 2.0;

/// Environment variable suffixes automatically treated as holding secrets.
pub const SECRET_SUFFIXES: &[&str] = &["_API_KEY", "_KEY", "_TOKEN", "_SECRET"];

/// Default provider API key environment variable names (ported from Freefall `config.py`).
pub const DEFAULT_KEY_ENVS: &[(&str, &[&str])] = &[
    ("openai", &["OPENAI_API_KEY"]),
    ("anthropic", &["ANTHROPIC_API_KEY", "CLAUDE_API_KEY"]),
    ("gemini", &["GEMINI_API_KEY", "GOOGLE_API_KEY"]),
    ("openrouter", &["OPENROUTER_API_KEY"]),
    ("deepseek", &["DEEPSEEK_API_KEY"]),
    ("vercel", &["AI_GATEWAY_API_KEY"]),
    ("openai-compatible", &["OPENAI_COMPATIBLE_API_KEY"]),
    ("ollama", &["OLLAMA_API_KEY"]),
    ("deepgram", &["DEEPGRAM_API_KEY"]),
    ("typesafe", &["TYPESAFE_API_KEY"]),
    ("dashscope", &["DASHSCOPE_API_KEY"]),
    ("dexter", &["FREEFALL_DEXTER_KEY"]),
];

/// Password managers and OS credential dialogs that must never appear in
/// window-filtered screen captures (macOS bundle identifiers).
pub const PASSWORD_MANAGER_BUNDLE_IDS: &[&str] = &[
    "com.1password.1password",
    "com.agilebits.onepassword7",
    "com.agilebits.onepassword-osx",
    "com.bitwarden.desktop",
    "org.keepassxc.keepassxc",
    "com.dashlane.dashlanephonefinal",
    "com.dashlane.Dashlane",
    "com.lastpass.LastPass",
    "me.proton.pass.electron",
    "ch.protonmail.pass",
    "com.apple.keychainaccess",
    "com.apple.Passwords",
    "com.apple.SecurityAgent",
];

/// Windows process names for password managers and OS credential prompts.
pub const PASSWORD_MANAGER_PROCESS_NAMES: &[&str] = &[
    "1password.exe",
    "bitwarden.exe",
    "keepassxc.exe",
    "keepass.exe",
    "dashlane.exe",
    "lastpass.exe",
    "protonpass.exe",
    "credentialuibroker.exe",
];

/// Offline safety deciders that never transmit data off the machine.
pub const OFFLINE_DECIDERS: &[&str] = &["local", "heuristic", "none", "fake"];

/// Offline providers that replay scripts locally and transmit nothing.
pub const OFFLINE_PROVIDERS: &[&str] = &["fake"];

/// Self-hosted provider/decider vendors that are local when configured on loopback.
pub const SELF_HOSTED_VENDORS: &[&str] = &[
    "openai-compatible",
    "ollama",
    "lmstudio",
    "vllm",
    "nemotron",
];

/// Speech-to-text backends that transmit no audio off the machine.
pub const OFFLINE_STT: &[&str] = &["fake", "off", "whisper-local"];

const AUTH_SCHEMES_FIXED: &[&str] = &[
    "AWS4-HMAC-SHA256",
    "Negotiate",
    "API-Key",
    "ApiKey",
    "Digest",
    "Mutual",
    "Token",
    "OAuth",
    "Hawk",
    "HOBA",
    "HMAC",
    "MAC",
];

const QUERY_SECRET_KEYS: &[&str] = &[
    "x-amz-security-token",
    "x-amz-credential",
    "x-amz-signature",
    "x-goog-credential",
    "x-goog-signature",
    "access_token",
    "access-token",
    "accesstoken",
    "signature",
    "api_key",
    "api-key",
    "apikey",
    "secret",
    "token",
    "key",
    "sig",
];

const HEADER_SECRET_KEYS: &[&str] = &[
    "x-goog-api-key",
    "authorization",
    "access_token",
    "access-token",
    "accesstoken",
    "x-api-key",
    "api_key",
    "api-key",
    "apikey",
];

const KV_SECRET_KEYS: &[&str] = &[
    "sharedaccesssignature",
    "sharedaccesskey",
    "accountkey",
    "signature",
];

const ID_LABEL_WORDS: &[&str] = &["correlation", "request", "cf", "trace"];

// ============================================================================
// Errors
// ============================================================================

/// Errors returned by privacy guards, rectangle validation, and egress checks.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum PrivacyError {
    #[error("box must have x0 <= x1 and y0 <= y1 (got ({x0}, {y0}, {x1}, {y1}))")]
    InvalidBox { x0: i32, y0: i32, x1: i32, y1: i32 },

    #[error("box_around needs at least one rect")]
    EmptyRects,

    #[error(
        "frame buffer size mismatch: expected {expected} pixels for {width}x{height}, got {actual}"
    )]
    InvalidFrameBuffer {
        width: u32,
        height: u32,
        expected: usize,
        actual: usize,
    },

    #[error(
        "frame shows content outside the target app ({lit_percent:.1}% lit); refusing to continue"
    )]
    FrameLeakDetected { lit_fraction: f64, lit_percent: f64 },

    #[error("invalid {kind}")]
    InvalidSpec { kind: String },

    #[error(
        "{kind} '{spec}' is not allowed: a caller can choose only {allowed_summary} (add others to {setting} in your config) or one that stays on this computer"
    )]
    EgressDenied {
        kind: String,
        spec: String,
        allowed_summary: String,
        setting: String,
    },
}

// ============================================================================
// Secret Env Registry & Discovery
// ============================================================================

fn extra_envs_store() -> &'static RwLock<HashSet<String>> {
    static STORE: OnceLock<RwLock<HashSet<String>>> = OnceLock::new();
    STORE.get_or_init(|| RwLock::new(HashSet::new()))
}

/// Treat environment variable `name` as holding a secret from now on.
pub fn remember_env(name: &str) {
    if name.is_empty() {
        return;
    }
    if let Ok(mut guard) = extra_envs_store().write() {
        guard.insert(name.to_string());
    }
}

#[inline]
fn ends_with_ignore_ascii_case(s: &str, suffix: &str) -> bool {
    s.len() >= suffix.len()
        && s.as_bytes()[s.len() - suffix.len()..].eq_ignore_ascii_case(suffix.as_bytes())
}

/// Return all environment variable names currently treated as secrets.
pub fn secret_env_names() -> HashSet<String> {
    let mut names: HashSet<String> = DEFAULT_KEY_ENVS
        .iter()
        .flat_map(|(_, vars)| vars.iter().copied())
        .map(str::to_string)
        .collect();

    if let Ok(guard) = extra_envs_store().read() {
        names.extend(guard.iter().cloned());
    }

    for (key, _) in std::env::vars() {
        if SECRET_SUFFIXES
            .iter()
            .any(|suffix| ends_with_ignore_ascii_case(&key, suffix))
        {
            names.insert(key);
        }
    }

    names
}

/// Percent-encode a string with `safe=""` (matches Python `urllib.parse.quote(v, safe="")`).
pub fn percent_encode_all(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push('%');
            out.push(hex_upper(byte >> 4));
            out.push(hex_upper(byte & 0x0F));
        }
    }
    out
}

/// Percent-decode `%XX` sequences into UTF-8 (lossy on invalid UTF-8 bytes).
pub fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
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

fn hex_upper(nibble: u8) -> char {
    match nibble {
        0..=9 => (b'0' + nibble) as char,
        10..=15 => (b'A' + (nibble - 10)) as char,
        _ => '0',
    }
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Values of every configured secret env var (raw, trimmed, and percent-encoded),
/// sorted longest-first, filtered to length >= [`MIN_SECRET_LEN`].
pub fn configured_secrets() -> Vec<String> {
    let mut values: HashSet<String> = HashSet::new();
    for name in secret_env_names() {
        if let Ok(value) = std::env::var(&name) {
            for candidate in [value.as_str(), value.trim()] {
                if !candidate.is_empty() {
                    values.insert(candidate.to_string());
                    values.insert(percent_encode_all(candidate));
                }
            }
        }
    }
    let mut list: Vec<String> = values
        .into_iter()
        .filter(|v| v.chars().count() >= MIN_SECRET_LEN)
        .collect();
    list.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    list
}

/// Passwords embedded in `*_PROXY` environment variables (raw and percent-decoded).
pub fn proxy_passwords() -> Vec<String> {
    let mut out: HashSet<String> = HashSet::new();
    for (key, url) in std::env::vars() {
        if ends_with_ignore_ascii_case(&key, "_PROXY")
            && !url.is_empty()
            && let Some(password) = extract_url_password(&url)
            && !password.is_empty()
        {
            out.insert(percent_decode(&password));
            out.insert(password);
        }
    }
    let mut list: Vec<String> = out.into_iter().collect();
    list.sort();
    list
}

fn extract_url_password(raw: &str) -> Option<String> {
    let after_scheme = match raw.find("://") {
        Some(idx) => &raw[idx + 3..],
        None => raw.trim_start_matches('/'),
    };
    let authority_end = after_scheme
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme.len());
    let authority = &after_scheme[..authority_end];
    let at = authority.rfind('@')?;
    let userinfo = &authority[..at];
    let colon = userinfo.find(':')?;
    Some(userinfo[colon + 1..].to_string())
}

fn collect_secret_values(extra: &[&str]) -> Vec<String> {
    let mut set: HashSet<String> = configured_secrets().into_iter().collect();
    for p in proxy_passwords() {
        if p.chars().count() >= MIN_SECRET_LEN {
            set.insert(p);
        }
    }
    for &e in extra {
        if e.chars().count() >= MIN_SECRET_LEN {
            set.insert(e.to_string());
        }
    }
    let mut list: Vec<String> = set.into_iter().collect();
    list.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    list
}

// ============================================================================
// Core Scrubbing Engine (Pure Rust, Linear-Time)
// ============================================================================

fn split_at_chars(s: &str, max_chars: usize) -> (&str, &str) {
    if s.len() <= max_chars {
        return (s, "");
    }
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => (&s[..byte_idx], &s[byte_idx..]),
        None => (s, ""),
    }
}

fn is_key_shaped_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'~' | b'+' | b'/' | b'=' | b'-')
}

/// True when `value` looks like an API key (`>= 16` chars in `[A-Za-z0-9._~+/=-]`,
/// containing at least one ASCII digit and one ASCII letter).
fn is_key_shaped(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() < 16 {
        return false;
    }
    let mut has_digit = false;
    let mut has_alpha = false;
    for &b in bytes {
        if !is_key_shaped_char(b) {
            return false;
        }
        if b.is_ascii_digit() {
            has_digit = true;
        } else if b.is_ascii_alphabetic() {
            has_alpha = true;
        }
    }
    has_digit && has_alpha
}

/// Case-insensitive literal replacement for secret values.
fn replace_case_insensitive(text: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() || text.is_empty() {
        return text.to_string();
    }

    // Fast path for ASCII needles (covers virtually all API keys and tokens).
    if needle.is_ascii() {
        let tb = text.as_bytes();
        let nb = needle.as_bytes();
        let nlen = nb.len();
        if nlen > tb.len() {
            return text.to_string();
        }
        let first_lower = nb[0].to_ascii_lowercase();
        let mut out = String::with_capacity(text.len());
        let mut last = 0;
        let mut i = 0;
        while i + nlen <= tb.len() {
            if tb[i].to_ascii_lowercase() == first_lower && tb[i..i + nlen].eq_ignore_ascii_case(nb)
            {
                out.push_str(&text[last..i]);
                out.push_str(replacement);
                i += nlen;
                last = i;
            } else {
                i += 1;
            }
        }
        out.push_str(&text[last..]);
        return out;
    }

    // General Unicode fallback: char-by-char lowercase comparison.
    let needle_chars: Vec<char> = needle.to_lowercase().chars().collect();
    let text_chars: Vec<(usize, char)> = text.char_indices().collect();
    let text_lower: Vec<char> = text_chars
        .iter()
        .map(|(_, c)| c.to_lowercase().next().unwrap_or(*c))
        .collect();

    let nlen = needle_chars.len();
    if nlen == 0 || nlen > text_lower.len() {
        return text.to_string();
    }

    let mut out = String::with_capacity(text.len());
    let mut idx = 0;
    while idx < text_chars.len() {
        if idx + nlen <= text_lower.len() && text_lower[idx..idx + nlen] == needle_chars[..] {
            out.push_str(replacement);
            idx += nlen;
        } else {
            out.push(text_chars[idx].1);
            idx += 1;
        }
    }
    out
}

/// Scrub truncated prefix or suffix runs (`>= CUT_LEN`) of a key-shaped secret.
fn scrub_cut(mut text: String, value: &str) -> String {
    debug_assert!(value.is_ascii() && value.len() >= CUT_LEN);
    let n = CUT_LEN;
    let vb = value.as_bytes();
    let head = &value[..n];
    let tail = &value[value.len() - n..];

    // Forward prefix match
    let mut search_from = 0;
    while let Some(rel) = text[search_from..].find(head) {
        let i = search_from + rel;
        let tb = text.as_bytes();
        let mut j = i + n;
        while j < tb.len() && (j - i) < vb.len() && tb[j] == vb[j - i] {
            j += 1;
        }
        let mut next = String::with_capacity(text.len());
        next.push_str(&text[..i]);
        next.push_str(MARK);
        next.push_str(&text[j..]);
        text = next;
        search_from = i + MARK.len();
    }

    // Backward suffix match
    let mut search_from = 0;
    while let Some(rel) = text[search_from..].find(tail) {
        let orig_i = search_from + rel;
        let mut i = orig_i;
        let tb = text.as_bytes();
        // If `tail` is periodic (e.g. "0a0a0a..."), find() hits the leftmost
        // occurrence; advance to the rightmost position that still forms a
        // contiguous suffix of `value`.
        let mut end = i + n;
        let mut cand = orig_i + 1;
        while cand + n <= tb.len() && cand <= end {
            let span = cand + n - orig_i;
            if span > vb.len() {
                break;
            }
            if tb[orig_i..cand + n] == vb[vb.len() - span..] {
                i = cand;
                end = cand + n;
            }
            cand += 1;
        }
        let mut j = i;
        let mut k: isize = (vb.len() - n) as isize - 1;
        while j > 0 && k >= 0 && tb[j - 1] == vb[k as usize] {
            j -= 1;
            k -= 1;
        }
        let mut next = String::with_capacity(text.len());
        next.push_str(&text[..j]);
        next.push_str(MARK);
        next.push_str(&text[i + n..]);
        text = next;
        search_from = j + MARK.len();
    }

    text
}

/// Scrub `user:password@` in URLs inside whitespace-free tokens (linear time).
fn scrub_url_credentials_in_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let bytes = text.as_bytes();

    while i < bytes.len() {
        let ch = text[i..].chars().next().unwrap();
        if ch.is_whitespace() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            let start = i;
            while i < bytes.len() {
                let c = text[i..].chars().next().unwrap();
                if c.is_whitespace() {
                    break;
                }
                i += c.len_utf8();
            }
            let token = &text[start..i];
            if let Some(scheme_pos) = token.find("://")
                && let Some(at_pos) = token.rfind('@')
                && at_pos >= scheme_pos + 3
            {
                out.push_str(&token[..scheme_pos]);
                out.push_str("://");
                out.push_str(MARK);
                out.push_str(&token[at_pos..]);
                continue;
            }
            out.push_str(token);
        }
    }

    out
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_word_boundary_before(bytes: &[u8], idx: usize) -> bool {
    idx == 0 || !is_word_byte(bytes[idx - 1])
}

fn is_word_boundary_after(bytes: &[u8], end: usize) -> bool {
    end >= bytes.len() || !is_word_byte(bytes[end])
}

fn starts_with_ci(bytes: &[u8], pos: usize, kw: &[u8]) -> bool {
    pos + kw.len() <= bytes.len() && bytes[pos..pos + kw.len()].eq_ignore_ascii_case(kw)
}

/// Match an auth scheme from `_AUTH_SCHEMES` at `pos`, returning its byte length.
fn match_auth_scheme(bytes: &[u8], pos: usize) -> Option<usize> {
    if starts_with_ci(bytes, pos, b"SCRAM-SHA-") {
        let mut end = pos + "SCRAM-SHA-".len();
        let start_digits = end;
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
        }
        if end > start_digits {
            return Some(end - pos);
        }
    }
    for &scheme in AUTH_SCHEMES_FIXED {
        if starts_with_ci(bytes, pos, scheme.as_bytes()) {
            return Some(scheme.len());
        }
    }
    None
}

/// Match `Bearer`, `Basic`, or any `_AUTH_SCHEMES` followed by a word boundary.
fn match_known_scheme_word(bytes: &[u8], pos: usize) -> Option<usize> {
    for kw in [b"Bearer".as_slice(), b"Basic".as_slice()] {
        if starts_with_ci(bytes, pos, kw) && is_word_boundary_after(bytes, pos + kw.len()) {
            return Some(kw.len());
        }
    }
    if let Some(len) = match_auth_scheme(bytes, pos)
        && is_word_boundary_after(bytes, pos + len)
    {
        return Some(len);
    }
    None
}

fn is_token_delim(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b'"' | b'\'' | b',' | b';' | b'&' | b'}')
}

fn is_query_val_delim(b: u8) -> bool {
    b.is_ascii_whitespace()
        || matches!(
            b,
            b'&' | b'"' | b'\'' | b'<' | b'>' | b')' | b']' | b'}' | b'#' | b';'
        )
}

fn skip_ascii_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn skip_opt_quote(bytes: &[u8], i: usize) -> usize {
    if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
        i + 1
    } else {
        i
    }
}

/// Pattern 1: `\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=\-]{6,}` (case-insensitive)
fn apply_bearer_basic(text: String) -> String {
    let bytes = text.as_bytes();
    let mut out: Option<String> = None;
    let mut last = 0;
    let mut i = 0;

    while i < bytes.len() {
        if matches!(bytes[i], b'b' | b'B') && is_word_boundary_before(bytes, i) {
            let mut matched = None;
            for kw in [b"Bearer".as_slice(), b"Basic".as_slice()] {
                if starts_with_ci(bytes, i, kw) {
                    let after_kw = i + kw.len();
                    let after_ws = skip_ascii_ws(bytes, after_kw);
                    if after_ws > after_kw {
                        let mut tok_end = after_ws;
                        while tok_end < bytes.len() && is_key_shaped_char(bytes[tok_end]) {
                            tok_end += 1;
                        }
                        if tok_end - after_ws >= 6 {
                            matched = Some((after_kw, tok_end));
                            break;
                        }
                    }
                }
            }
            if let Some((after_kw, end)) = matched {
                let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
                buf.push_str(&text[last..i]);
                buf.push_str(&text[i..after_kw]);
                buf.push(' ');
                buf.push_str(MARK);
                i = end;
                last = i;
                continue;
            }
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&text[last..]);
            buf
        }
        None => text,
    }
}

/// Pattern 2: `(authorization["']?\s*[:=]\s*["']?<AUTH_SCHEMES>\s+)[^\s"',;&}]{6,}`
fn apply_auth_known_scheme(text: String) -> String {
    let bytes = text.as_bytes();
    let mut out: Option<String> = None;
    let mut last = 0;
    let mut i = 0;

    while i < bytes.len() {
        if matches!(bytes[i], b'a' | b'A') && starts_with_ci(bytes, i, b"authorization") {
            let p = skip_opt_quote(bytes, i + "authorization".len());
            let p = skip_ascii_ws(bytes, p);
            if p < bytes.len() && (bytes[p] == b':' || bytes[p] == b'=') {
                let p = skip_ascii_ws(bytes, p + 1);
                let p = skip_opt_quote(bytes, p);
                if let Some(scheme_len) = match_auth_scheme(bytes, p) {
                    let after_scheme = p + scheme_len;
                    let after_ws = skip_ascii_ws(bytes, after_scheme);
                    if after_ws > after_scheme {
                        let mut tok_end = after_ws;
                        while tok_end < bytes.len() && !is_token_delim(bytes[tok_end]) {
                            tok_end += 1;
                        }
                        if tok_end - after_ws >= 6 {
                            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
                            buf.push_str(&text[last..after_ws]);
                            buf.push_str(MARK);
                            i = tok_end;
                            last = i;
                            continue;
                        }
                    }
                }
            }
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&text[last..]);
            buf
        }
        None => text,
    }
}

/// Pattern 3: `(authorization["']?\s*[:=]\s*["']?)(?!\s*["']?\s*(?:Bearer|Basic|<AUTH_SCHEMES>)\b)[^\r\n"']+`
fn apply_auth_unknown_scheme(text: String) -> String {
    let bytes = text.as_bytes();
    let mut out: Option<String> = None;
    let mut last = 0;
    let mut i = 0;

    while i < bytes.len() {
        if matches!(bytes[i], b'a' | b'A') && starts_with_ci(bytes, i, b"authorization") {
            let p = skip_opt_quote(bytes, i + "authorization".len());
            let p = skip_ascii_ws(bytes, p);
            if p < bytes.len() && (bytes[p] == b':' || bytes[p] == b'=') {
                let p = skip_ascii_ws(bytes, p + 1);
                let prefix_end = skip_opt_quote(bytes, p);
                // Negative lookahead: \s*["']?\s*(?:Bearer|Basic|<AUTH_SCHEMES>)\b
                let la = skip_ascii_ws(bytes, prefix_end);
                let la = skip_opt_quote(bytes, la);
                let la = skip_ascii_ws(bytes, la);
                if match_known_scheme_word(bytes, la).is_none() {
                    let mut val_end = prefix_end;
                    while val_end < bytes.len()
                        && !matches!(bytes[val_end], b'\r' | b'\n' | b'"' | b'\'')
                    {
                        val_end += 1;
                    }
                    if val_end > prefix_end {
                        let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
                        buf.push_str(&text[last..prefix_end]);
                        buf.push_str(MARK);
                        i = val_end;
                        last = i;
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
            buf
        }
        None => text,
    }
}

/// Pattern 4: query/signed URL secret parameters (`?key=...`, `&sig=...`, etc.)
fn apply_query_secrets(text: String) -> String {
    let bytes = text.as_bytes();
    let mut out: Option<String> = None;
    let mut last = 0;
    let mut i = 0;

    while i < bytes.len() {
        if matches!(bytes[i], b'?' | b'&' | b';') {
            let mut matched = None;
            for &key in QUERY_SECRET_KEYS {
                let kb = key.as_bytes();
                let eq_pos = i + 1 + kb.len();
                if eq_pos < bytes.len()
                    && bytes[i + 1..eq_pos].eq_ignore_ascii_case(kb)
                    && bytes[eq_pos] == b'='
                {
                    let val_start = eq_pos + 1;
                    let mut val_end = val_start;
                    while val_end < bytes.len() && !is_query_val_delim(bytes[val_end]) {
                        val_end += 1;
                    }
                    if val_end > val_start {
                        matched = Some((val_start, val_end));
                        break;
                    }
                }
            }
            if let Some((prefix_end, end)) = matched {
                let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
                buf.push_str(&text[last..prefix_end]);
                buf.push_str(MARK);
                i = end;
                last = i;
                continue;
            }
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&text[last..]);
            buf
        }
        None => text,
    }
}

/// Pattern 5: `((?:x-goog-api-key|x-api-key|api[_-]?key|access[_-]?token|authorization)["']?\s*[:=]\s*["']?)(?!Bearer\b|Basic\b|<AUTH_SCHEMES>\b)[^\s"',;&}]{6,}`
fn apply_header_secrets(text: String) -> String {
    let bytes = text.as_bytes();
    let mut out: Option<String> = None;
    let mut last = 0;
    let mut i = 0;

    while i < bytes.len() {
        if matches!(bytes[i], b'a' | b'A' | b'x' | b'X') {
            let mut matched = None;
            for &key in HEADER_SECRET_KEYS {
                if starts_with_ci(bytes, i, key.as_bytes()) {
                    let p = skip_opt_quote(bytes, i + key.len());
                    let p = skip_ascii_ws(bytes, p);
                    if p < bytes.len() && (bytes[p] == b':' || bytes[p] == b'=') {
                        let p = skip_ascii_ws(bytes, p + 1);
                        let prefix_end = skip_opt_quote(bytes, p);
                        if match_known_scheme_word(bytes, prefix_end).is_none() {
                            let mut val_end = prefix_end;
                            while val_end < bytes.len() && !is_token_delim(bytes[val_end]) {
                                val_end += 1;
                            }
                            if val_end - prefix_end >= 6 {
                                matched = Some((prefix_end, val_end));
                                break;
                            }
                        }
                    }
                }
            }
            if let Some((prefix_end, end)) = matched {
                let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
                buf.push_str(&text[last..prefix_end]);
                buf.push_str(MARK);
                i = end;
                last = i;
                continue;
            }
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&text[last..]);
            buf
        }
        None => text,
    }
}

/// Pattern 6: AWS SigV4 `Signature=...` and Azure `AccountKey=` / `SharedAccessKey=` / `SharedAccessSignature=`
fn apply_sig_and_azure_kv(text: String) -> String {
    let bytes = text.as_bytes();
    let mut out: Option<String> = None;
    let mut last = 0;
    let mut i = 0;

    while i < bytes.len() {
        if matches!(bytes[i], b's' | b'S' | b'a' | b'A') && is_word_boundary_before(bytes, i) {
            let mut matched = None;
            for &key in KV_SECRET_KEYS {
                if starts_with_ci(bytes, i, key.as_bytes()) {
                    let after_key = i + key.len();
                    let has_quote = after_key < bytes.len()
                        && (bytes[after_key] == b'"' || bytes[after_key] == b'\'');
                    let p = if has_quote { after_key + 1 } else { after_key };
                    let p = skip_ascii_ws(bytes, p);
                    let sep_ok =
                        p < bytes.len() && (bytes[p] == b'=' || (has_quote && bytes[p] == b':'));
                    if sep_ok {
                        let p = skip_ascii_ws(bytes, p + 1);
                        let prefix_end = skip_opt_quote(bytes, p);
                        let mut val_end = prefix_end;
                        while val_end < bytes.len() && !is_token_delim(bytes[val_end]) {
                            val_end += 1;
                        }
                        if val_end - prefix_end >= 6 {
                            matched = Some((prefix_end, val_end));
                            break;
                        }
                    }
                }
            }
            if let Some((prefix_end, end)) = matched {
                let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
                buf.push_str(&text[last..prefix_end]);
                buf.push_str(MARK);
                i = end;
                last = i;
                continue;
            }
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&text[last..]);
            buf
        }
        None => text,
    }
}

/// Patterns 7-11: known token prefixes (`sk-`, `xox[abposr]-`, `vck_`, `AIza`, JWT `eyJ...`).
fn apply_known_token_shapes(text: String) -> String {
    let bytes = text.as_bytes();
    let mut out: Option<String> = None;
    let mut last = 0;
    let mut i = 0;

    while i < bytes.len() {
        let mut matched_end = None;
        if matches!(bytes[i], b's' | b'x' | b'v' | b'A' | b'e') && is_word_boundary_before(bytes, i)
        {
            match bytes[i] {
                // \bsk-[A-Za-z0-9_\-]{8,}
                b's' if bytes[i..].starts_with(b"sk-") => {
                    let mut e = i + 3;
                    while e < bytes.len()
                        && (bytes[e].is_ascii_alphanumeric()
                            || bytes[e] == b'_'
                            || bytes[e] == b'-')
                    {
                        e += 1;
                    }
                    if e - (i + 3) >= 8 {
                        matched_end = Some(e);
                    }
                }
                // \bxox[abposr]-[A-Za-z0-9\-]{8,}
                b'x' if i + 5 <= bytes.len()
                    && bytes[i..].starts_with(b"xox")
                    && matches!(bytes[i + 3], b'a' | b'b' | b'p' | b'o' | b's' | b'r')
                    && bytes[i + 4] == b'-' =>
                {
                    let mut e = i + 5;
                    while e < bytes.len() && (bytes[e].is_ascii_alphanumeric() || bytes[e] == b'-')
                    {
                        e += 1;
                    }
                    if e - (i + 5) >= 8 {
                        matched_end = Some(e);
                    }
                }
                // \bvck_[A-Za-z0-9_\-]{16,}
                b'v' if bytes[i..].starts_with(b"vck_") => {
                    let mut e = i + 4;
                    while e < bytes.len()
                        && (bytes[e].is_ascii_alphanumeric()
                            || bytes[e] == b'_'
                            || bytes[e] == b'-')
                    {
                        e += 1;
                    }
                    if e - (i + 4) >= 16 {
                        matched_end = Some(e);
                    }
                }
                // \bAIza[0-9A-Za-z_\-]{30,}
                b'A' if bytes[i..].starts_with(b"AIza") => {
                    let mut e = i + 4;
                    while e < bytes.len()
                        && (bytes[e].is_ascii_alphanumeric()
                            || bytes[e] == b'_'
                            || bytes[e] == b'-')
                    {
                        e += 1;
                    }
                    if e - (i + 4) >= 30 {
                        matched_end = Some(e);
                    }
                }
                // \beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}
                b'e' if bytes[i..].starts_with(b"eyJ") => {
                    let is_b64url = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
                    let mut e = i + 3;
                    while e < bytes.len() && is_b64url(bytes[e]) {
                        e += 1;
                    }
                    if e - (i + 3) >= 8 && e < bytes.len() && bytes[e] == b'.' {
                        let s2 = e + 1;
                        let mut e2 = s2;
                        while e2 < bytes.len() && is_b64url(bytes[e2]) {
                            e2 += 1;
                        }
                        if e2 - s2 >= 4 && e2 < bytes.len() && bytes[e2] == b'.' {
                            let s3 = e2 + 1;
                            let mut e3 = s3;
                            while e3 < bytes.len() && is_b64url(bytes[e3]) {
                                e3 += 1;
                            }
                            if e3 - s3 >= 4 {
                                matched_end = Some(e3);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if let Some(end) = matched_end {
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
            buf.push_str(&text[last..i]);
            buf.push_str(MARK);
            i = end;
            last = i;
        } else {
            i += 1;
        }
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&text[last..]);
            buf
        }
        None => text,
    }
}

fn scrub_internal(text: &str, values: &[String], lowered: &[String], keep_tail: bool) -> String {
    if text.is_empty() {
        return String::new();
    }

    let (head_slice, tail_slice) = {
        let (h, t) = split_at_chars(text, MAX_SCAN);
        (h, if keep_tail { t } else { "" })
    };

    let mut head = head_slice.to_string();
    let mut rest = tail_slice.to_string();

    if !values.is_empty() {
        let mut head_folded = head.to_lowercase();
        let mut rest_folded = if rest.is_empty() {
            String::new()
        } else {
            rest.to_lowercase()
        };

        for (value, low) in values.iter().zip(lowered.iter()) {
            if !low.is_empty() && head_folded.contains(low.as_str()) {
                head = replace_case_insensitive(&head, value, MARK);
                head_folded = head.to_lowercase();
            }
            if !rest.is_empty() && !low.is_empty() && rest_folded.contains(low.as_str()) {
                rest = replace_case_insensitive(&rest, value, MARK);
                rest_folded = rest.to_lowercase();
            }
        }

        for value in values {
            if is_key_shaped(value) {
                let prefix = &value[..CUT_LEN];
                let suffix = &value[value.len() - CUT_LEN..];
                if head.contains(prefix) || head.contains(suffix) {
                    head = scrub_cut(head, value);
                }
            }
        }
    }

    if head.contains("://") && head.contains('@') {
        head = scrub_url_credentials_in_text(&head);
    }

    head = apply_bearer_basic(head);
    head = apply_auth_known_scheme(head);
    head = apply_auth_unknown_scheme(head);
    head = apply_query_secrets(head);
    head = apply_header_secrets(head);
    head = apply_sig_and_azure_kv(head);
    head = apply_known_token_shapes(head);

    if !rest.is_empty() {
        head.push_str(&rest);
    }
    head
}

/// Scrub configured key values (any case, trimmed, percent-encoded, or cut short),
/// proxy passwords, `extra` values, URL credentials, and known token shapes.
///
/// Only the first [`MAX_SCAN`] characters are kept.
pub fn redact(text: &str, extra: &[&str]) -> String {
    if text.is_empty() {
        return String::new();
    }
    let values = collect_secret_values(extra);
    let lowered: Vec<String> = values.iter().map(|v| v.to_lowercase()).collect();
    scrub_internal(text, &values, &lowered, false)
}

/// Recursively scrub every string (including object keys) inside a [`serde_json::Value`].
///
/// Unlike [`redact`], strings longer than [`MAX_SCAN`] keep their tail (with
/// configured secret values still replaced in the tail) so structured logs stay valid.
pub fn redact_value(value: &Value, extra: &[&str]) -> Value {
    let mut cache: Option<(Vec<String>, Vec<String>)> = None;

    fn walk(v: &Value, extra: &[&str], cache: &mut Option<(Vec<String>, Vec<String>)>) -> Value {
        match v {
            Value::String(s) => {
                if s.is_empty() {
                    return Value::String(String::new());
                }
                let (values, lowered) = cache.get_or_insert_with(|| {
                    let vals = collect_secret_values(extra);
                    let lows = vals.iter().map(|x| x.to_lowercase()).collect();
                    (vals, lows)
                });
                Value::String(scrub_internal(s, values, lowered, true))
            }
            Value::Array(items) => {
                Value::Array(items.iter().map(|x| walk(x, extra, cache)).collect())
            }
            Value::Object(map) => {
                let mut out = serde_json::Map::with_capacity(map.len());
                for (k, val) in map {
                    let scrubbed_k = if k.is_empty() {
                        String::new()
                    } else {
                        let (values, lowered) = cache.get_or_insert_with(|| {
                            let vals = collect_secret_values(extra);
                            let lows = vals.iter().map(|x| x.to_lowercase()).collect();
                            (vals, lows)
                        });
                        scrub_internal(k, values, lowered, true)
                    };
                    out.insert(scrubbed_k, walk(val, extra, cache));
                }
                Value::Object(out)
            }
            other => other.clone(),
        }
    }

    walk(value, extra, &mut cache)
}

// ============================================================================
// High-Entropy / Unknown-Shape Provider Token Scrubber
// ============================================================================

const LONG_PIECE: usize = 16;
const BASE64_MIN: usize = 20;

fn is_keyish_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'*' | b'+' | b'/' | b'=')
}

fn looks_random(piece: &str) -> bool {
    if piece.len() < LONG_PIECE {
        return false;
    }
    let mut digits = 0usize;
    let mut letters = 0usize;
    let mut seen = [false; 128];
    let mut distinct = 0usize;

    for b in piece.bytes() {
        if b.is_ascii_digit() {
            digits += 1;
        } else if b.is_ascii_alphabetic() {
            letters += 1;
        }
        if (b as usize) < 128 && !seen[b as usize] {
            seen[b as usize] = true;
            distinct += 1;
        }
    }
    digits >= 2 && letters >= 2 && distinct >= 10
}

fn looks_base64(run: &str) -> bool {
    let mut compact_len = 0usize;
    let mut digits = 0usize;
    let mut letters = 0usize;
    let mut seen = [false; 128];
    let mut distinct = 0usize;
    let mut prev_kind: Option<u8> = None;
    let mut switches = 0usize;

    for b in run.bytes() {
        if !b.is_ascii_alphanumeric() {
            continue;
        }
        compact_len += 1;
        let kind = if b.is_ascii_digit() {
            digits += 1;
            0
        } else if b.is_ascii_uppercase() {
            letters += 1;
            1
        } else {
            letters += 1;
            2
        };
        if !seen[b as usize] {
            seen[b as usize] = true;
            distinct += 1;
        }
        if let Some(prev) = prev_kind
            && prev != kind
        {
            switches += 1;
        }
        prev_kind = Some(kind);
    }

    compact_len >= BASE64_MIN
        && digits >= 2
        && letters >= 2
        && distinct >= 10
        && (switches as f64) >= 0.3 * (compact_len as f64)
}

fn is_support_id_prefix(run: &str) -> bool {
    let bytes = run.as_bytes();
    if bytes.len() < 5 {
        return false;
    }
    (starts_with_ci(bytes, 0, b"req_") || starts_with_ci(bytes, 0, b"gen-"))
        && bytes[4].is_ascii_alphanumeric()
}

/// Check if the up-to-40 chars immediately before a run end with a request/trace ID label.
fn preceded_by_id_label(text: &str, run_start: usize) -> bool {
    // Walk back at most 40 chars safely on UTF-8 boundaries.
    let mut start = run_start;
    let mut count = 0;
    for (idx, _) in text[..run_start].char_indices().rev() {
        start = idx;
        count += 1;
        if count >= 40 {
            break;
        }
    }
    let before = text[start..run_start].to_ascii_lowercase();
    let trimmed = before
        .trim_end_matches(|c: char| c.is_ascii_whitespace() || matches!(c, '"' | '\'' | '`' | '('));
    let trimmed = if let Some(s) = trimmed.strip_suffix("is") {
        if s.chars().last().is_none_or(|c| !c.is_ascii_alphanumeric()) {
            s
        } else {
            trimmed
        }
    } else if let Some(s) = trimmed.strip_suffix([':', '=']) {
        s
    } else {
        trimmed
    };
    let trimmed =
        trimmed.trim_end_matches(|c: char| c.is_ascii_whitespace() || matches!(c, '"' | '\''));

    // Check known label endings:
    // request[\s_-]?id | cf[\s_-]?ray | trace[\s_-]?id | trace | correlation[\s_-]?id
    let check_two_word = |first: &str, second: &str| -> bool {
        if let Some(rest) = trimmed.strip_suffix(second) {
            let rest = rest.strip_suffix([' ', '_', '-']).unwrap_or(rest);
            if let Some(prefix) = rest.strip_suffix(first) {
                return prefix
                    .chars()
                    .last()
                    .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_');
            }
        }
        false
    };

    if check_two_word("request", "id")
        || check_two_word("cf", "ray")
        || check_two_word("trace", "id")
        || check_two_word("correlation", "id")
    {
        return true;
    }

    if let Some(prefix) = trimmed.strip_suffix("trace")
        && prefix
            .chars()
            .last()
            .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_')
    {
        return true;
    }

    let _ = ID_LABEL_WORDS;
    false
}

/// Scrub key-like tokens of unknown shape: random high-entropy segments (`>= 16` chars),
/// base64 secrets (`>= 20` alnum with `+`/`/`/`=`), or partially masked keys (`****`).
/// Preserves support IDs (`req_...`, `gen-...`, `request id`, `cf-ray`, `trace id`).
pub fn scrub_long_tokens(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let (scan, _) = split_at_chars(text, MAX_SCAN);
    let bytes = scan.as_bytes();
    let mut out = String::with_capacity(scan.len());
    let mut last = 0;
    let mut i = 0;

    while i < bytes.len() {
        if is_keyish_byte(bytes[i]) && bytes[i] != b'=' {
            let start = i;
            while i < bytes.len() && is_keyish_byte(bytes[i]) {
                if bytes[i] == b'=' {
                    // Only consume '=' as trailing base64 padding, not as a key=value separator.
                    let mut eq_end = i;
                    while eq_end < bytes.len() && bytes[eq_end] == b'=' {
                        eq_end += 1;
                    }
                    if eq_end < bytes.len() && is_keyish_byte(bytes[eq_end]) {
                        break;
                    }
                    i = eq_end;
                    break;
                }
                i += 1;
            }
            let run = &scan[start..i];
            if run.len() >= 12
                && !is_support_id_prefix(run)
                && ((run.contains("****") && run.bytes().any(|b| b.is_ascii_alphanumeric()))
                    || run.split(['-', '_', '*', '+', '/', '=']).any(looks_random)
                    || (run.bytes().any(|b| matches!(b, b'+' | b'/' | b'=')) && looks_base64(run)))
                && !preceded_by_id_label(scan, start)
            {
                out.push_str(&scan[last..start]);
                out.push_str(MARK);
                last = i;
            }
        } else {
            i += 1;
        }
    }

    out.push_str(&scan[last..]);
    out
}

/// Run [`redact`] followed by [`scrub_long_tokens`] for provider error text.
pub fn redact_provider_text(text: &str, extra: &[&str]) -> String {
    scrub_long_tokens(&redact(text, extra))
}

// ============================================================================
// URL Origin Truncation & Safe Error Formatting
// ============================================================================

fn url_end(url: &str) -> usize {
    let mut end = url.len();
    let host_start = url.find("://").map(|i| i + 3).unwrap_or(0);
    let host_end = url[host_start..]
        .find(['/', '?', '#'])
        .map(|i| host_start + i)
        .unwrap_or(end);
    if let Some(rel) = url[host_start..host_end].find(['(', ')']) {
        end = host_start + rel;
    }

    let mut open_at: Vec<usize> = Vec::new();
    for (i, ch) in url[..end].char_indices() {
        if ch == '(' {
            open_at.push(i);
        } else if ch == ')' && open_at.pop().is_none() {
            end = i;
            break;
        }
    }
    if let Some(&first_open) = open_at.first()
        && first_open < end
    {
        end = first_open;
    }
    let bytes = url.as_bytes();
    while end > 0 && matches!(bytes[end - 1], b'.' | b',' | b';' | b':' | b'!' | b'?') {
        end -= 1;
    }
    end
}

fn parse_scheme_host_port(url: &str) -> Option<(String, String, Option<u16>, bool)> {
    let scheme_end = url.find("://")?;
    let scheme = url[..scheme_end].to_ascii_lowercase();
    let after_scheme = &url[scheme_end + 3..];

    let (authority, rest) = match after_scheme.find(['/', '?', '#']) {
        Some(idx) => (&after_scheme[..idx], &after_scheme[idx..]),
        None => (after_scheme, ""),
    };

    // Strip any user:pass@ prefix
    let hostport = match authority.rfind('@') {
        Some(at) => &authority[at + 1..],
        None => authority,
    };
    if hostport.is_empty() {
        return None;
    }

    let (host, port) = if hostport.starts_with('[') {
        let close = hostport.find(']')?;
        let ipv6 = &hostport[1..close];
        if ipv6.is_empty() {
            return None;
        }
        let after_bracket = &hostport[close + 1..];
        let port = if after_bracket.is_empty() {
            None
        } else {
            let pstr = after_bracket.strip_prefix(':')?;
            if pstr.is_empty() {
                None
            } else {
                Some(pstr.parse::<u16>().ok()?)
            }
        };
        (format!("[{}]", ipv6.to_ascii_lowercase()), port)
    } else if let Some(colon) = hostport.rfind(':') {
        let h = &hostport[..colon];
        let pstr = &hostport[colon + 1..];
        if h.is_empty() || h.contains(':') {
            return None;
        }
        let port = if pstr.is_empty() {
            None
        } else {
            Some(pstr.parse::<u16>().ok()?)
        };
        (h.to_ascii_lowercase(), port)
    } else {
        (hostport.to_ascii_lowercase(), None)
    };

    if host.is_empty() {
        return None;
    }

    let (path, has_qf) = match rest.find(['?', '#']) {
        Some(idx) => (&rest[..idx], true),
        None => (rest, false),
    };
    let has_rest = !path.trim_matches('/').is_empty() || has_qf;
    Some((scheme, host, port, has_rest))
}

fn format_url_origin(whole: &str) -> String {
    let end = url_end(whole);
    let (url, tail) = (&whole[..end], &whole[end..]);
    let processed_tail = if tail.contains("://") {
        scrub_urls_to_origin(tail)
    } else {
        tail.to_string()
    };

    match parse_scheme_host_port(url) {
        Some((scheme, host, port, has_rest)) => {
            let mut out = format!("{scheme}://{host}");
            if let Some(p) = port {
                let _ = write!(out, ":{p}");
            }
            if has_rest {
                out.push_str("/\u{2026}");
            }
            out.push_str(&processed_tail);
            out
        }
        None => format!("[url]{processed_tail}"),
    }
}

/// Replace every URL in `text` with its `scheme://host[:port][/…]` origin.
pub fn scrub_urls_to_origin(text: &str) -> String {
    if !text.contains("://") {
        return text.to_string();
    }
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;

    while i < bytes.len() {
        if is_word_boundary_before(bytes, i) && bytes[i].is_ascii_alphabetic() {
            let mut s_end = i + 1;
            while s_end < bytes.len()
                && (bytes[s_end].is_ascii_alphanumeric()
                    || matches!(bytes[s_end], b'+' | b'.' | b'-'))
            {
                s_end += 1;
            }
            if s_end + 3 <= bytes.len() && &bytes[s_end..s_end + 3] == b"://" {
                let mut u_end = s_end + 3;
                while u_end < bytes.len()
                    && !bytes[u_end].is_ascii_whitespace()
                    && !matches!(bytes[u_end], b'\'' | b'"' | b'<' | b'>')
                {
                    u_end += 1;
                }
                if u_end > s_end + 3 {
                    out.push_str(&format_url_origin(&text[i..u_end]));
                    i = u_end;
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

/// Scrub an error message (`Type: message`) before truncating to `limit` chars.
pub fn describe_error(type_name: &str, message: &str, limit: usize, with_type: bool) -> String {
    let raw = if with_type {
        format!("{type_name}: {message}")
    } else {
        message.to_string()
    };
    let scrubbed = redact(&raw, &[]);
    let (head, _) = split_at_chars(&scrubbed, limit);
    head.to_string()
}

/// Format a single-line safe error summary: scrubs secrets, trims URLs to origin,
/// annotates missing request host, collapses whitespace, and truncates to `limit`.
pub fn error_text(
    type_name: &str,
    message: &str,
    request_host: Option<&str>,
    limit: usize,
) -> String {
    let trimmed = message.trim();
    let detail = if type_name == "JSONDecodeError" {
        format!("the reply was not valid JSON ({trimmed})")
    } else {
        trimmed.to_string()
    };

    let needs_host = request_host.filter(|h| !h.is_empty() && !detail.contains(*h));

    let mut text = if type_name == "ProviderError" && !detail.is_empty() {
        detail
    } else if !detail.is_empty() {
        format!("{type_name}: {detail}")
    } else {
        type_name.to_string()
    };

    if let Some(host) = needs_host {
        text.push_str(" (");
        text.push_str(host);
        text.push(')');
    }

    let redacted = redact(&text, &[]);
    let origin_only = scrub_urls_to_origin(&redacted);
    let mut collapsed = String::with_capacity(origin_only.len());
    for (idx, part) in origin_only.split_whitespace().enumerate() {
        if idx > 0 {
            collapsed.push(' ');
        }
        collapsed.push_str(part);
    }
    let (head, _) = split_at_chars(&collapsed, limit);
    head.to_string()
}

/// Format an untrusted/provider error safely: [`error_text`] at [`MAX_SCAN`],
/// then [`scrub_long_tokens`], ensuring `type_name:` prefix before truncating to `limit`.
pub fn safe_error(
    type_name: &str,
    message: &str,
    request_host: Option<&str>,
    limit: usize,
) -> String {
    let base = error_text(type_name, message, request_host, MAX_SCAN);
    let mut text = scrub_long_tokens(&base);
    if text != type_name
        && !(text.starts_with(type_name) && text.as_bytes().get(type_name.len()) == Some(&b':'))
    {
        text = format!("{type_name}: {text}");
    }
    let (head, _) = split_at_chars(&text, limit);
    head.to_string()
}

/// A [`Write`] wrapper that scrubs UTF-8 text chunks before forwarding to the inner writer.
pub struct RedactingWriter<W: Write> {
    inner: W,
    extra: Vec<String>,
}

impl<W: Write> RedactingWriter<W> {
    pub fn new(inner: W) -> Self {
        Self {
            inner,
            extra: Vec::new(),
        }
    }

    pub fn with_extra(inner: W, extra: Vec<String>) -> Self {
        Self { inner, extra }
    }

    pub fn into_inner(self) -> W {
        self.inner
    }
}

impl<W: Write> Write for RedactingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let text = String::from_utf8_lossy(buf);
        let extra_refs: Vec<&str> = self.extra.iter().map(String::as_str).collect();
        let values = collect_secret_values(&extra_refs);
        let lowered: Vec<String> = values.iter().map(|v| v.to_lowercase()).collect();
        let scrubbed = scrub_internal(&text, &values, &lowered, true);
        self.inner.write_all(scrubbed.as_bytes())?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

// ============================================================================
// Frame Privacy Guard (Ported from Freefall `privacy.py`)
// ============================================================================

/// Inclusive bounding box `(x0, y0, x1, y1)` in frame pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoxRect {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
}

impl BoxRect {
    /// Construct and validate a box (`x0 <= x1` and `y0 <= y1`).
    pub fn new(x0: i32, y0: i32, x1: i32, y1: i32) -> Result<Self, PrivacyError> {
        if x1 < x0 || y1 < y0 {
            return Err(PrivacyError::InvalidBox { x0, y0, x1, y1 });
        }
        Ok(Self { x0, y0, x1, y1 })
    }
}

/// Window rectangle `(x, y, w, h)` in frame pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl WindowRect {
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }

    pub const fn is_valid(&self) -> bool {
        self.w > 0 && self.h > 0
    }
}

/// Filter out non-positive or malformed window rects (fail-closed).
pub fn sanitize_rects(rects: &[WindowRect]) -> Vec<WindowRect> {
    rects.iter().copied().filter(WindowRect::is_valid).collect()
}

/// Compute a [`BoxRect`] around element rects plus window-chrome margins.
pub fn box_around(
    rects: &[WindowRect],
    margin_x: i32,
    margin_y: i32,
) -> Result<BoxRect, PrivacyError> {
    if rects.is_empty() {
        return Err(PrivacyError::EmptyRects);
    }
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;
    for r in rects {
        min_x = min_x.min(r.x);
        min_y = min_y.min(r.y);
        max_x = max_x.max(r.x.saturating_add(r.w));
        max_y = max_y.max(r.y.saturating_add(r.h));
    }
    BoxRect::new(
        min_x.saturating_sub(margin_x),
        min_y.saturating_sub(margin_y),
        max_x.saturating_add(margin_x),
        max_y.saturating_add(margin_y),
    )
}

/// Decoded 8-bit grayscale frame (`0..=255` luma per pixel, row-major).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrayFrame {
    pub width: u32,
    pub height: u32,
    pub luma: Vec<u8>,
}

impl GrayFrame {
    /// Construct from raw 8-bit luma bytes.
    pub fn from_luma(width: u32, height: u32, luma: Vec<u8>) -> Result<Self, PrivacyError> {
        let expected = (width as usize).saturating_mul(height as usize);
        if luma.len() != expected {
            return Err(PrivacyError::InvalidFrameBuffer {
                width,
                height,
                expected,
                actual: luma.len(),
            });
        }
        Ok(Self {
            width,
            height,
            luma,
        })
    }

    /// Convert an RGB24 buffer to grayscale using ITU-R BT.601 luma weights
    /// (matching Pillow's `Image.convert("L")`).
    pub fn from_rgb(width: u32, height: u32, rgb: &[u8]) -> Result<Self, PrivacyError> {
        let pixels = (width as usize).saturating_mul(height as usize);
        let expected = pixels.saturating_mul(3);
        if rgb.len() != expected {
            return Err(PrivacyError::InvalidFrameBuffer {
                width,
                height,
                expected,
                actual: rgb.len(),
            });
        }
        let mut luma = Vec::with_capacity(pixels);
        for chunk in rgb.as_chunks::<3>().0 {
            let l = ((299u32 * chunk[0] as u32
                + 587u32 * chunk[1] as u32
                + 114u32 * chunk[2] as u32
                + 500)
                / 1000) as u8;
            luma.push(l);
        }
        Ok(Self {
            width,
            height,
            luma,
        })
    }

    /// Convert an RGBA32 buffer to grayscale using ITU-R BT.601 luma weights.
    pub fn from_rgba(width: u32, height: u32, rgba: &[u8]) -> Result<Self, PrivacyError> {
        let pixels = (width as usize).saturating_mul(height as usize);
        let expected = pixels.saturating_mul(4);
        if rgba.len() != expected {
            return Err(PrivacyError::InvalidFrameBuffer {
                width,
                height,
                expected,
                actual: rgba.len(),
            });
        }
        let mut luma = Vec::with_capacity(pixels);
        for chunk in rgba.as_chunks::<4>().0 {
            let l = ((299u32 * chunk[0] as u32
                + 587u32 * chunk[1] as u32
                + 114u32 * chunk[2] as u32
                + 500)
                / 1000) as u8;
            luma.push(l);
        }
        Ok(Self {
            width,
            height,
            luma,
        })
    }

    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

#[inline]
fn count_lit(slice: &[u8]) -> u64 {
    slice.iter().filter(|&&p| p > LIT).count() as u64
}

fn count_lit_outside_clamped_box(
    luma: &[u8],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> u64 {
    let mut lit_out = count_lit(&luma[..y0 * w]);
    for y in y0..=y1 {
        let row = &luma[y * w..(y + 1) * w];
        lit_out += count_lit(&row[..x0]);
        lit_out += count_lit(&row[x1 + 1..]);
    }
    lit_out += count_lit(&luma[(y1 + 1) * w..h * w]);
    lit_out
}

/// Fraction of lit pixels (`luma > LIT`) outside the inclusive `box_rect`.
pub fn lit_outside(frame: &GrayFrame, box_rect: BoxRect) -> Result<f64, PrivacyError> {
    let b = BoxRect::new(box_rect.x0, box_rect.y0, box_rect.x1, box_rect.y1)?;
    let w = frame.width as i32;
    let h = frame.height as i32;
    if w == 0 || h == 0 {
        return Ok(0.0);
    }

    let wu = frame.width as usize;
    let hu = frame.height as usize;
    let total = (frame.width as u64) * (frame.height as u64);

    if b.x1 < 0 || b.x0 >= w || b.y1 < 0 || b.y0 >= h {
        let lit_out = count_lit(&frame.luma[..wu * hu]);
        return Ok(lit_out as f64 / total.max(1) as f64);
    }

    let ix0 = b.x0.max(0) as usize;
    let iy0 = b.y0.max(0) as usize;
    let ix1 = b.x1.min(w - 1) as usize;
    let iy1 = b.y1.min(h - 1) as usize;

    let lit_out = count_lit_outside_clamped_box(&frame.luma, wu, hu, ix0, iy0, ix1, iy1);
    let inside_w = (ix1 - ix0 + 1) as u64;
    let inside_h = (iy1 - iy0 + 1) as u64;
    let outside = total.saturating_sub(inside_w * inside_h).max(1);
    Ok(lit_out as f64 / outside as f64)
}

/// Fraction of lit pixels (`luma > LIT`) outside the union of `rects`, each grown by `pad` px.
pub fn lit_outside_rects(frame: &GrayFrame, rects: &[WindowRect], pad: i32) -> f64 {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w == 0 || h == 0 {
        return 0.0;
    }

    let mut valid_iter = rects.iter().filter(|r| r.is_valid());
    let Some(first) = valid_iter.next() else {
        let total = (w * h) as u64;
        let lit_out = count_lit(&frame.luma[..w * h]);
        return lit_out as f64 / total.max(1) as f64;
    };
    let second = valid_iter.next();
    if second.is_none() {
        let x0 = (first.x - pad).max(0).min(w as i32 - 1);
        let y0 = (first.y - pad).max(0).min(h as i32 - 1);
        let x1 = (first.x + first.w + pad).max(0).min(w as i32 - 1);
        let y1 = (first.y + first.h + pad).max(0).min(h as i32 - 1);
        let total = (w * h) as u64;
        if x1 >= x0 && y1 >= y0 && (first.x + first.w + pad) >= 0 && (first.y + first.h + pad) >= 0
        {
            let ux0 = x0 as usize;
            let uy0 = y0 as usize;
            let ux1 = x1 as usize;
            let uy1 = y1 as usize;
            let inside = ((ux1 - ux0 + 1) as u64) * ((uy1 - uy0 + 1) as u64);
            let outside = total.saturating_sub(inside).max(1);
            let lit_out = count_lit_outside_clamped_box(&frame.luma, w, h, ux0, uy0, ux1, uy1);
            return lit_out as f64 / outside as f64;
        }
        let lit_out = count_lit(&frame.luma[..w * h]);
        return lit_out as f64 / total.max(1) as f64;
    }

    let mut keep = vec![true; w * h];
    for r in std::iter::once(first).chain(second).chain(valid_iter) {
        let x0 = (r.x - pad).max(0).min(w as i32 - 1);
        let y0 = (r.y - pad).max(0).min(h as i32 - 1);
        let x1 = (r.x + r.w + pad).max(0).min(w as i32 - 1);
        let y1 = (r.y + r.h + pad).max(0).min(h as i32 - 1);
        if x1 >= x0 && y1 >= y0 && (r.x + r.w + pad) >= 0 && (r.y + r.h + pad) >= 0 {
            let ux0 = x0 as usize;
            let ux1 = x1 as usize;
            for y in y0..=y1 {
                let row = (y as usize) * w;
                keep[row + ux0..=row + ux1].fill(false);
            }
        }
    }

    let mut outside = 0u64;
    let mut lit_out = 0u64;
    for (&is_out, &px) in keep.iter().zip(frame.luma.iter()) {
        if is_out {
            outside += 1;
            if px > LIT {
                lit_out += 1;
            }
        }
    }
    lit_out as f64 / outside.max(1) as f64
}

/// Verify that `frame` has at most `limit` fraction of lit pixels outside `box_rect`.
pub fn check_frame(frame: &GrayFrame, box_rect: BoxRect, limit: f64) -> Result<(), PrivacyError> {
    let frac = lit_outside(frame, box_rect)?;
    if frac > limit {
        return Err(PrivacyError::FrameLeakDetected {
            lit_fraction: frac,
            lit_percent: frac * 100.0,
        });
    }
    Ok(())
}

/// Single diagnostic log entry recorded by [`FrameGuard`] (capped at 64 entries).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameGuardEntry {
    pub width: u32,
    pub height: u32,
    pub lit_outside: f64,
    pub passed: bool,
}

/// Fail-closed per-frame privacy guard enforcing target-app window isolation.
#[derive(Debug, Clone)]
pub struct FrameGuard {
    pub by_size: HashMap<(u32, u32), Vec<WindowRect>>,
    pub unknown: Option<(u32, u32)>,
    pub any_size: Vec<WindowRect>,
    pub limit: f64,
    pub passed: u64,
    pub blocked: u64,
    pub held: u64,
    pub held_since: Option<Instant>,
    pub max_held_s: f64,
    pub tripped: Option<String>,
    pub worst: f64,
    pub log: Vec<FrameGuardEntry>,
}

impl FrameGuard {
    /// Create a new fail-closed [`FrameGuard`].
    pub fn new(rects: Option<&[WindowRect]>, size: Option<(u32, u32)>, limit: f64) -> Self {
        let mut guard = Self {
            by_size: HashMap::new(),
            unknown: None,
            any_size: if size.is_none() {
                rects.map(sanitize_rects).unwrap_or_default()
            } else {
                Vec::new()
            },
            limit,
            passed: 0,
            blocked: 0,
            held: 0,
            held_since: None,
            max_held_s: DEFAULT_MAX_HELD_SECS,
            tripped: None,
            worst: 0.0,
            log: Vec::new(),
        };
        if let Some(sz) = size {
            guard.learn(sz, rects.unwrap_or(&[]));
        }
        guard
    }

    /// Trip if the current run of held frames has exceeded `max_held_s`.
    pub fn held_too_long(&mut self) -> bool {
        self.held_too_long_at(Instant::now())
    }

    /// Deterministic variant of [`Self::held_too_long`] for testing.
    pub fn held_too_long_at(&mut self, now: Instant) -> bool {
        if self.tripped.is_none()
            && let Some(since) = self.held_since
            && now.saturating_duration_since(since)
                > Duration::from_secs_f64(self.max_held_s.max(0.0))
        {
            self.tripped = Some(format!(
                "frames held (unknown size) for over {} s",
                self.max_held_s
            ));
        }
        self.tripped.is_some()
    }

    /// Store target window rects for one frame size. An empty slice replaces
    /// previous rects so frames are held instead of passing against stale geometry.
    pub fn learn(&mut self, size: (u32, u32), rects: &[WindowRect]) {
        let cleaned = sanitize_rects(rects);
        let non_empty = !cleaned.is_empty();
        self.by_size.insert(size, cleaned);
        if non_empty && self.unknown == Some(size) {
            self.unknown = None;
        }
    }

    /// Evaluate one captured grayscale frame against known window rects.
    pub fn evaluate(&mut self, frame: &GrayFrame) -> bool {
        self.evaluate_at(frame, Instant::now())
    }

    /// Deterministic variant of [`Self::evaluate`] for testing.
    pub fn evaluate_at(&mut self, frame: &GrayFrame, now: Instant) -> bool {
        if self.tripped.is_some() {
            self.blocked += 1;
            return false;
        }

        let size = frame.size();
        let rects: &[WindowRect] = match self.by_size.get(&size) {
            Some(r) => r.as_slice(),
            None => self.any_size.as_slice(),
        };

        let frac = if rects.is_empty() {
            1.0
        } else {
            lit_outside_rects(frame, rects, DEFAULT_RECT_PAD)
        };
        let ok = !rects.is_empty() && frac <= self.limit;

        if self.log.len() < 64 {
            let rounded = (frac * 10_000.0).round() / 10_000.0;
            self.log.push(FrameGuardEntry {
                width: size.0,
                height: size.1,
                lit_outside: rounded,
                passed: ok,
            });
        }

        if rects.is_empty() {
            self.unknown = Some(size);
            self.held += 1;
            match self.held_since {
                None => self.held_since = Some(now),
                Some(since) => {
                    if now.saturating_duration_since(since)
                        > Duration::from_secs_f64(self.max_held_s.max(0.0))
                    {
                        self.tripped = Some(format!(
                            "frames held (unknown size {}x{}) for over {} s",
                            size.0, size.1, self.max_held_s
                        ));
                    }
                }
            }
            return false;
        }

        self.held_since = None;
        if frac > self.worst {
            self.worst = frac;
        }
        if ok {
            self.passed += 1;
        } else {
            self.blocked += 1;
            self.tripped = Some(format!(
                "{}x{} frame {:.2}% lit outside the target's windows",
                size.0,
                size.1,
                frac * 100.0
            ));
        }
        ok
    }
}

// ============================================================================
// Password-Manager Privacy Rules
// ============================================================================

/// Returns `true` if `bundle_id` belongs to a known password manager or OS
/// credential dialog that must always be excluded from screen capture.
pub fn is_password_manager_bundle(bundle_id: &str) -> bool {
    let trimmed = bundle_id.trim();
    PASSWORD_MANAGER_BUNDLE_IDS
        .iter()
        .any(|&pm| pm.eq_ignore_ascii_case(trimmed))
}

/// Returns `true` if `process_name` (basename or full path) belongs to a known
/// Windows password manager or OS credential UI process.
pub fn is_password_manager_process(process_name: &str) -> bool {
    let base = process_name
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(process_name)
        .trim();
    PASSWORD_MANAGER_PROCESS_NAMES
        .iter()
        .any(|&pm| pm.eq_ignore_ascii_case(base))
}

/// Merge user-trusted and untrusted (e.g. working-directory) capture exclusions
/// with mandatory [`PASSWORD_MANAGER_BUNDLE_IDS`]. Untrusted configs can only
/// add exclusions, never remove built-in password-manager protections.
pub fn merge_excluded_bundles(trusted: &[String], untrusted_extra: &[String]) -> Vec<String> {
    let cap = PASSWORD_MANAGER_BUNDLE_IDS.len() + trusted.len() + untrusted_extra.len();
    let mut seen: HashSet<String> = HashSet::with_capacity(cap);
    let mut out: Vec<String> = Vec::with_capacity(cap);

    for &pm in PASSWORD_MANAGER_BUNDLE_IDS {
        let lower = pm.to_ascii_lowercase();
        if seen.insert(lower) {
            out.push(pm.to_string());
        }
    }
    for item in trusted.iter().chain(untrusted_extra.iter()) {
        let trimmed = item.trim();
        if !trimmed.is_empty() && seen.insert(trimmed.to_ascii_lowercase()) {
            out.push(trimmed.to_string());
        }
    }
    out
}

// ============================================================================
// Destination Disclosure & Egress Policy (Ported from Freefall `safety/egress.py`)
// ============================================================================

/// Which subsystem a caller is selecting a backend for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EgressKind {
    Provider,
    Decider,
    LiveProvider,
    Stt,
}

impl EgressKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Provider => "provider",
            Self::Decider => "decider",
            Self::LiveProvider => "live provider",
            Self::Stt => "stt",
        }
    }
}

/// Configuration snapshot used to evaluate egress allow-lists and destination disclosure.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EgressConfig {
    pub provider: String,
    pub decider: String,
    pub live_provider: String,
    pub stt: String,
    pub pointer: Option<String>,
    pub allowed_providers: Vec<String>,
    pub allowed_deciders: Vec<String>,
    /// Vendor -> configured base URL (e.g. `"ollama" -> "http://localhost:11434/v1"`).
    pub base_urls: HashMap<String, String>,
    /// Optional explicit pointer server URL.
    pub pointer_url: Option<String>,
}

/// Structured destination disclosure describing what data stays local vs. leaves the machine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DestinationDisclosure {
    pub screen_stays_local: bool,
    pub voice_stays_local: bool,
    pub remote_screen_specs: Vec<String>,
    pub remote_voice_specs: Vec<String>,
    pub summary: String,
}

/// Split a `vendor:model` spec into `(vendor_lowercased, rest)`.
pub fn split_spec(spec: &str) -> (String, String) {
    let trimmed = spec.trim();
    match trimmed.split_once(':') {
        Some((vendor, rest)) => (vendor.trim().to_ascii_lowercase(), rest.trim().to_string()),
        None => (trimmed.to_ascii_lowercase(), String::new()),
    }
}

/// True when `spec` refers to an Ollama cloud tag (`:cloud` or `-cloud`), which
/// forwards requests off-device even through a local Ollama server.
pub fn is_ollama_cloud(spec: &str) -> bool {
    let trimmed = spec.trim();
    ends_with_ignore_ascii_case(trimmed, ":cloud") || ends_with_ignore_ascii_case(trimmed, "-cloud")
}

/// True when `host` is a loopback hostname or IP (`localhost`, `127.0.0.0/8`, `::1`).
pub fn is_loopback_host(host: &str) -> bool {
    let h = host.trim().trim_start_matches('[').trim_end_matches(']');
    if h.eq_ignore_ascii_case("localhost") {
        return true;
    }
    match h.parse::<IpAddr>() {
        Ok(ip) => ip.is_loopback(),
        Err(_) => false,
    }
}

fn url_is_loopback(url: &str) -> bool {
    parse_scheme_host_port(url)
        .map(|(_, host, _, _)| is_loopback_host(&host))
        .unwrap_or(false)
}

fn default_self_hosted_url(vendor: &str) -> Option<&'static str> {
    match vendor {
        "ollama" => Some("http://localhost:11434/v1"),
        "lmstudio" => Some("http://localhost:1234/v1"),
        "vllm" | "openai-compatible" => Some("http://localhost:8000/v1"),
        "nemotron" => Some("http://127.0.0.1:8000/v1"),
        "whisper-local" => Some("http://127.0.0.1:8178/v1"),
        _ => None,
    }
}

fn loopback_server(cfg: &EgressConfig, vendor: &str) -> bool {
    let url = cfg
        .base_urls
        .get(vendor)
        .map(String::as_str)
        .or_else(|| default_self_hosted_url(vendor));
    match url {
        Some(u) => url_is_loopback(u),
        None => false,
    }
}

/// True when `spec` keeps all data on this computer.
pub fn is_local_spec(kind: EgressKind, spec: &str, cfg: &EgressConfig) -> bool {
    if is_ollama_cloud(spec) {
        return false;
    }
    let (vendor, rest) = split_spec(spec);
    match kind {
        EgressKind::Decider => {
            if OFFLINE_DECIDERS.contains(&vendor.as_str()) {
                return true;
            }
            if vendor == "structured" {
                return !rest.is_empty() && is_local_spec(EgressKind::Provider, &rest, cfg);
            }
            SELF_HOSTED_VENDORS.contains(&vendor.as_str()) && loopback_server(cfg, &vendor)
        }
        EgressKind::Stt => {
            if OFFLINE_STT.contains(&vendor.as_str()) {
                return true;
            }
            vendor == "openai-compatible" && loopback_server(cfg, &vendor)
        }
        EgressKind::Provider | EgressKind::LiveProvider => {
            if OFFLINE_PROVIDERS.contains(&vendor.as_str()) {
                return true;
            }
            SELF_HOSTED_VENDORS.contains(&vendor.as_str()) && loopback_server(cfg, &vendor)
        }
    }
}

fn pointer_is_local(cfg: &EgressConfig) -> bool {
    let pointer = match cfg.pointer.as_deref() {
        Some(p) if !p.trim().is_empty() => p.trim(),
        _ => return true,
    };
    if pointer.eq_ignore_ascii_case("off") || pointer.eq_ignore_ascii_case("none") {
        return true;
    }
    match cfg.pointer_url.as_deref() {
        Some(url) => url_is_loopback(url),
        None => false,
    }
}

/// Return all configured specs for `kind` (primary + allow-listed).
pub fn configured_specs(kind: EgressKind, cfg: &EgressConfig) -> Vec<String> {
    let mut out = Vec::new();
    match kind {
        EgressKind::Decider => {
            if !cfg.decider.trim().is_empty() {
                out.push(cfg.decider.trim().to_string());
            }
            out.extend(
                cfg.allowed_deciders
                    .iter()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
            );
        }
        EgressKind::LiveProvider => {
            if !cfg.live_provider.trim().is_empty() {
                out.push(cfg.live_provider.trim().to_string());
            }
            out.extend(
                cfg.allowed_providers
                    .iter()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
            );
        }
        EgressKind::Provider => {
            if !cfg.provider.trim().is_empty() {
                out.push(cfg.provider.trim().to_string());
            }
            out.extend(
                cfg.allowed_providers
                    .iter()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
            );
        }
        EgressKind::Stt => {
            if !cfg.stt.trim().is_empty() {
                out.push(cfg.stt.trim().to_string());
            }
        }
    }
    out
}

fn spec_matches_allowed(spec: &str, allowed: &str) -> bool {
    let allowed = allowed.trim();
    if allowed == "*" {
        return true;
    }
    if is_ollama_cloud(spec) {
        return spec.trim() == allowed;
    }
    let (vendor, rest) = split_spec(spec);
    let (a_vendor, a_rest) = split_spec(allowed);
    if a_vendor.is_empty() || vendor != a_vendor {
        return false;
    }
    a_rest.is_empty() || rest == a_rest
}

/// Check whether `spec` is permitted for `kind` under `cfg` (configured or local).
pub fn check_egress(
    kind: EgressKind,
    spec: &str,
    cfg: &EgressConfig,
) -> Result<String, PrivacyError> {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed.len() > 256 {
        return Err(PrivacyError::InvalidSpec {
            kind: kind.as_str().to_string(),
        });
    }
    let allowed = configured_specs(kind, cfg);
    if allowed.iter().any(|a| spec_matches_allowed(trimmed, a)) || is_local_spec(kind, trimmed, cfg)
    {
        return Ok(trimmed.to_string());
    }
    let setting = match kind {
        EgressKind::Decider => "allowed_deciders",
        _ => "allowed_providers",
    };
    let allowed_summary = allowed
        .iter()
        .map(|a| format!("'{a}'"))
        .collect::<Vec<_>>()
        .join(", ");
    Err(PrivacyError::EgressDenied {
        kind: kind.as_str().to_string(),
        spec: trimmed.to_string(),
        allowed_summary,
        setting: setting.to_string(),
    })
}

/// True when no screen frame or app text leaves this computer outside Live mode.
pub fn screen_stays_local(cfg: &EgressConfig) -> bool {
    let planners = configured_specs(EgressKind::Provider, cfg);
    let deciders = configured_specs(EgressKind::Decider, cfg);
    if planners.is_empty() {
        return false;
    }
    if planners
        .iter()
        .chain(deciders.iter())
        .any(|s| is_ollama_cloud(s))
    {
        return false;
    }
    planners
        .iter()
        .all(|s| is_local_spec(EgressKind::Provider, s, cfg))
        && deciders
            .iter()
            .all(|s| is_local_spec(EgressKind::Decider, s, cfg))
        && pointer_is_local(cfg)
}

/// Produce a human-readable destination disclosure report for UI/CLI transparency.
pub fn disclose_destinations(cfg: &EgressConfig) -> DestinationDisclosure {
    let mut remote_screen = Vec::new();
    for spec in configured_specs(EgressKind::Provider, cfg) {
        if !is_local_spec(EgressKind::Provider, &spec, cfg) {
            remote_screen.push(spec);
        }
    }
    for spec in configured_specs(EgressKind::Decider, cfg) {
        if !is_local_spec(EgressKind::Decider, &spec, cfg) {
            remote_screen.push(spec);
        }
    }
    if !pointer_is_local(cfg)
        && let Some(p) = &cfg.pointer
    {
        remote_screen.push(format!("pointer:{p}"));
    }

    let mut remote_voice = Vec::new();
    if !cfg.stt.trim().is_empty() && !is_local_spec(EgressKind::Stt, &cfg.stt, cfg) {
        remote_voice.push(cfg.stt.trim().to_string());
    }

    let screen_local = screen_stays_local(cfg);
    let voice_local = remote_voice.is_empty();

    let summary = match (screen_local, voice_local) {
        (true, true) => "Screen frames and voice stay on this computer.".to_string(),
        (true, false) => format!(
            "Screen frames stay on this computer; voice is sent to: {}.",
            remote_voice.join(", ")
        ),
        (false, true) => format!(
            "Screen frames may be sent to: {}; voice stays on this computer.",
            remote_screen.join(", ")
        ),
        (false, false) => format!(
            "Screen frames may be sent to: {}; voice is sent to: {}.",
            remote_screen.join(", "),
            remote_voice.join(", ")
        ),
    };

    DestinationDisclosure {
        screen_stays_local: screen_local,
        voice_stays_local: voice_local,
        remote_screen_specs: remote_screen,
        remote_voice_specs: remote_voice,
        summary,
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn redacts_bearer_basic_and_custom_auth_schemes() {
        let s = "Authorization: Bearer sk_live_abc1234567890 status=401";
        assert_eq!(
            redact(s, &[]),
            "Authorization: Bearer [redacted] status=401"
        );

        let b = "Authorization: Basic dXNlcjpwYXNzMTIz";
        assert_eq!(redact(b, &[]), "Authorization: Basic [redacted]");

        let t = "Authorization: Token tok_9876543210, ok";
        assert_eq!(redact(t, &[]), "Authorization: Token [redacted], ok");

        let u = "Authorization: CustomOpaqueSecretValue\nnext line";
        assert_eq!(redact(u, &[]), "Authorization: [redacted]\nnext line");
    }

    #[test]
    fn redacts_query_params_headers_and_signed_urls() {
        let q = "GET https://example.com/v1?key=AIzaSySecret123456&model=gemini";
        assert_eq!(
            redact(q, &[]),
            "GET https://example.com/v1?key=[redacted]&model=gemini"
        );

        let sas = "https://acct.blob.core.windows.net/c/b?sv=2022&sig=abc%2Fdef%3D";
        assert_eq!(
            redact(sas, &[]),
            "https://acct.blob.core.windows.net/c/b?sv=2022&sig=[redacted]"
        );

        let hdr = r#"{"x-api-key": "my_secret_value_99", "ok": true}"#;
        assert_eq!(
            redact(hdr, &[]),
            r#"{"x-api-key": "[redacted]", "ok": true}"#
        );

        let az = "AccountKey=AbCdEfGh1234567890==;EndpointSuffix=core.windows.net";
        assert_eq!(
            redact(az, &[]),
            "AccountKey=[redacted];EndpointSuffix=core.windows.net"
        );

        // Bare "signature: expected ..." is prose, not a secret.
        let prose = "signature: expected string but got integer";
        assert_eq!(redact(prose, &[]), prose);
    }

    #[test]
    fn redacts_known_token_shapes_and_url_credentials() {
        assert_eq!(
            redact("key sk-proj-abcdef1234567890", &[]),
            "key [redacted]"
        );
        assert_eq!(redact("bot xoxb-1234567890-abcdef", &[]), "bot [redacted]");
        assert_eq!(
            redact("vercel vck_1234567890abcdef1234", &[]),
            "vercel [redacted]"
        );
        assert_eq!(
            redact("g AIzaSyA123456789012345678901234567890", &[]),
            "g [redacted]"
        );
        assert_eq!(
            redact(
                "jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
                &[]
            ),
            "jwt [redacted]"
        );
        assert_eq!(
            redact("proxy http://alice:p@ss/word@proxy.local:8080/path", &[]),
            "proxy http://[redacted]@proxy.local:8080/path"
        );
    }

    #[test]
    fn redacts_extra_secrets_case_insensitively_and_when_truncated() {
        let secret = "AbCd1234EfGh5678IjKl9012";
        let lower_msg = format!("unknown vendor '{}'", secret.to_lowercase());
        assert_eq!(redact(&lower_msg, &[secret]), "unknown vendor '[redacted]'");

        // Truncated prefix (first 14 chars >= CUT_LEN)
        let cut_head = format!("leaked prefix: {}...", &secret[..14]);
        assert_eq!(redact(&cut_head, &[secret]), "leaked prefix: [redacted]...");

        // Truncated suffix (last 14 chars >= CUT_LEN)
        let cut_tail = format!("leaked suffix: ...{}", &secret[secret.len() - 14..]);
        assert_eq!(redact(&cut_tail, &[secret]), "leaked suffix: ...[redacted]");
    }

    #[test]
    fn redact_value_walks_nested_json_and_keys() {
        let secret = "SuperSecretKey99887766";
        let input = json!({
            "SuperSecretKey99887766": "val",
            "nested": ["Bearer my_token_123456", 42, true]
        });
        let out = redact_value(&input, &[secret]);
        assert_eq!(
            out,
            json!({
                "[redacted]": "val",
                "nested": ["Bearer [redacted]", 42, true]
            })
        );
    }

    #[test]
    fn scrub_long_tokens_preserves_support_ids_and_scrubs_random_keys() {
        let msg = "failed req_1234567890abcdef1234 and cf-ray: 8f1a2b3c4d5e6f70-CDG with gsk_ab12****************wxyz and key 9aB3cD4eF5gH6iJ7kL8m";
        let out = scrub_long_tokens(msg);
        assert!(out.contains("req_1234567890abcdef1234"));
        assert!(out.contains("8f1a2b3c4d5e6f70-CDG"));
        assert!(!out.contains("gsk_ab12"));
        assert!(!out.contains("9aB3cD4eF5gH6iJ7kL8m"));
        assert!(out.contains(MARK));
    }

    #[test]
    fn url_origin_and_safe_error_trim_paths_and_preserve_parens() {
        let text = "(see https://api.openai.com:443/v1/chat?key=sk-1234567890ab).";
        let out = scrub_urls_to_origin(&redact(text, &[]));
        assert_eq!(out, "(see https://api.openai.com:443/\u{2026}).");

        let err = safe_error(
            "ProviderError",
            "failed at https://api.example.com/v1/run?token=abcdef123456\nwith 9aB3cD4eF5gH6iJ7kL8m",
            Some("api.example.com"),
            300,
        );
        assert!(err.starts_with("ProviderError: "));
        assert!(err.contains("https://api.example.com/\u{2026}"));
        assert!(!err.contains("abcdef123456"));
        assert!(!err.contains("9aB3cD4eF5gH6iJ7kL8m"));
    }

    #[test]
    fn redacting_writer_scrubs_stream_writes() {
        let mut writer = RedactingWriter::with_extra(Vec::new(), vec!["MyTopSecret12345".into()]);
        writeln!(writer, "token=MyTopSecret12345").unwrap();
        let bytes = writer.into_inner();
        assert_eq!(String::from_utf8(bytes).unwrap(), "token=[redacted]\n");
    }

    #[test]
    fn frame_guard_passes_isolated_and_trips_on_leak_or_timeout() {
        // 10x10 frame, target window at (2, 2, 4, 4) -> padded by 6 covers entire 10x10.
        // Use a larger 40x40 frame so outside region exists.
        let mut luma = vec![0u8; 40 * 40];
        // Light up inside rect (10, 10, 10, 10)
        for y in 12..18 {
            for x in 12..18 {
                luma[y * 40 + x] = 200;
            }
        }
        let clean_frame = GrayFrame::from_luma(40, 40, luma.clone()).unwrap();

        let rect = WindowRect::new(10, 10, 10, 10);
        let mut guard = FrameGuard::new(Some(&[rect]), Some((40, 40)), DEFAULT_FRAME_GUARD_LIMIT);
        let t0 = Instant::now();
        assert!(guard.evaluate_at(&clean_frame, t0));
        assert_eq!(guard.passed, 1);
        assert!(guard.tripped.is_none());

        // Unknown frame size is held and trips after max_held_s
        let other = GrayFrame::from_luma(20, 20, vec![0u8; 400]).unwrap();
        assert!(!guard.evaluate_at(&other, t0));
        assert_eq!(guard.held, 1);
        assert!(guard.tripped.is_none());
        assert!(guard.held_too_long_at(t0 + Duration::from_secs(3)));
        assert!(guard.tripped.is_some());

        // Leaking pixel outside window trips a fresh guard immediately
        let mut leaky_luma = luma;
        for y in 0..4 {
            for x in 0..4 {
                leaky_luma[y * 40 + x] = 255;
            }
        }
        let leaky = GrayFrame::from_luma(40, 40, leaky_luma).unwrap();
        let mut guard2 = FrameGuard::new(Some(&[rect]), Some((40, 40)), DEFAULT_FRAME_GUARD_LIMIT);
        assert!(!guard2.evaluate_at(&leaky, t0));
        assert!(guard2.tripped.is_some());
    }

    #[test]
    fn box_around_and_check_frame_validate_inputs() {
        assert!(BoxRect::new(10, 10, 5, 20).is_err());
        assert!(box_around(&[], 60, 80).is_err());

        let b = box_around(&[WindowRect::new(100, 100, 50, 40)], 10, 20).unwrap();
        assert_eq!(
            b,
            BoxRect {
                x0: 90,
                y0: 80,
                x1: 160,
                y1: 160
            }
        );

        let frame = GrayFrame::from_luma(20, 20, vec![255u8; 400]).unwrap();
        let res = check_frame(&frame, BoxRect::new(5, 5, 10, 10).unwrap(), MAX_LIT_OUTSIDE);
        assert!(matches!(res, Err(PrivacyError::FrameLeakDetected { .. })));
    }

    #[test]
    fn password_manager_exclusions_are_always_enforced() {
        assert!(is_password_manager_bundle("com.1password.1password"));
        assert!(is_password_manager_bundle("COM.APPLE.PASSWORDS"));
        assert!(!is_password_manager_bundle("com.apple.TextEdit"));

        assert!(is_password_manager_process(
            r"C:\Program Files\Bitwarden\Bitwarden.exe"
        ));
        assert!(is_password_manager_process("CredentialUIBroker.exe"));
        assert!(!is_password_manager_process("notepad.exe"));

        let merged = merge_excluded_bundles(
            &["com.example.bank".into()],
            &["com.example.notes".into(), "com.1password.1password".into()],
        );
        assert!(merged.iter().any(|b| b == "com.1password.1password"));
        assert!(merged.iter().any(|b| b == "com.example.bank"));
        assert!(merged.iter().any(|b| b == "com.example.notes"));
    }

    #[test]
    fn egress_policy_and_destination_disclosure() {
        let local_cfg = EgressConfig {
            provider: "ollama:llama3".into(),
            decider: "local".into(),
            stt: "whisper-local".into(),
            ..Default::default()
        };
        assert!(screen_stays_local(&local_cfg));
        let disc = disclose_destinations(&local_cfg);
        assert!(disc.screen_stays_local);
        assert!(disc.voice_stays_local);

        // Ollama cloud tags are never local and cannot be selected via bare "ollama"
        let mut cloud_cfg = local_cfg.clone();
        cloud_cfg.allowed_providers = vec!["ollama".into()];
        assert!(check_egress(EgressKind::Provider, "ollama:gemma4:cloud", &cloud_cfg).is_err());

        // Explicitly allowed cloud tag passes
        cloud_cfg
            .allowed_providers
            .push("ollama:gemma4:cloud".into());
        assert!(check_egress(EgressKind::Provider, "ollama:gemma4:cloud", &cloud_cfg).is_ok());

        // Remote provider disclosure
        let remote_cfg = EgressConfig {
            provider: "openai:gpt-4o".into(),
            decider: "local".into(),
            stt: "openai:whisper-1".into(),
            ..Default::default()
        };
        let rdisc = disclose_destinations(&remote_cfg);
        assert!(!rdisc.screen_stays_local);
        assert!(!rdisc.voice_stays_local);
        assert_eq!(rdisc.remote_screen_specs, vec!["openai:gpt-4o"]);
        assert_eq!(rdisc.remote_voice_specs, vec!["openai:whisper-1"]);
    }
}
