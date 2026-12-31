//! Loopback `127.0.0.1:0` `CliModelProxy` with bidirectional OpenAI <-> Anthropic
//! (plus OpenAI Responses & `/v1/responses/compact`) wire/SSE translation,
//! integer nanodollar `BudgetGuard` ceiling enforcement, recursive JSON/base64
//! secret redaction, and instant `JoinSet` killswitch cancellation.
//!
//! Design invariants:
//! - Binds strictly to `127.0.0.1:0` and authenticates every inference request
//!   against an ephemeral 64-hex bearer token compared in constant time.
//! - Uses `reqwest::redirect::Policy::none()` so upstream redirects can never
//!   leak real API keys to third-party origins.
//! - Enforces a strict `4 MiB` SSE line buffer cap and `32 MiB` request body cap.
//! - Translates OpenAI Chat/Responses <-> Anthropic Messages requests, JSON
//!   responses, and streaming SSE tool calls/text deltas losslessly.
//! - Evaluates [`BudgetGuard`] *before* contacting upstream and tracks
//!   `cached_tokens` and `/v1/responses/compact` accounting.
//! - Redacts nested/stringified JSON, secrets, bearer tokens, base64 blobs,
//!   image data URIs, and URL credentials/queries with an iterative depth cap
//!   so deeply nested payloads never blow the stack or leak secrets.
//! - Aborts all active in-flight upstream streams immediately via `JoinSet::abort_all()`
//!   when the [`ProxyKillswitch`] fires.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::mcp_broker::{ZeroizingBytes, constant_time_eq, random_hex};
use futures_util::StreamExt;
use reqwest::header::{HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use skystrike_core::ledger::json_codec::sha256_hex;
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tokio::task::{JoinHandle, JoinSet};

/// Maximum HTTP header block size accepted from loopback clients (`32 KiB`).
pub const MAX_HEADER_BYTES: usize = 32 * 1024;
/// Maximum HTTP header count accepted from loopback clients.
pub const MAX_HEADERS: usize = 100;
/// Maximum HTTP request body size accepted from loopback clients (`32 MiB`).
pub const MAX_REQUEST_BYTES: usize = 32 * 1024 * 1024;
/// Maximum non-streaming upstream response bytes buffered (`50 MiB`).
pub const MAX_RESPONSE_BYTES: usize = 50 * 1024 * 1024;
/// Maximum single SSE line length buffered during streaming translation (`4 MiB`).
pub const MAX_SSE_LINE_BYTES: usize = 4 * 1024 * 1024;
/// Maximum chunk-size header line length for HTTP/1.1 chunked encoding.
const MAX_CHUNK_LINE_BYTES: usize = 1024;
/// Maximum trailer block bytes for HTTP/1.1 chunked encoding.
const MAX_TRAILER_BYTES: usize = 8 * 1024;
/// Maximum recursion depth allowed when parsing/redacting nested JSON strings.
pub const MAX_REDACTION_DEPTH: usize = 48;
/// Default `max_tokens` injected when translating OpenAI requests without one to Anthropic.
const DEFAULT_ANTHROPIC_MAX_TOKENS: u64 = 4096;
/// Minimum contiguous base64 run redacted as `[binary text omitted]`.
const MIN_BASE64_REDACT_LEN: usize = 2000;

// ============================================================================
// Wire Dialect & Errors
// ============================================================================

/// HTTP API wire dialect spoken by either the local CLI client or the upstream provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProxyDialect {
    OpenAiChat,
    OpenAiResponses,
    AnthropicMessages,
}

/// Errors produced by [`CliModelProxy`], wire translators, or [`BudgetGuard`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProxyError {
    #[error("proxy bind/io error: {0}")]
    Io(String),
    #[error("wire translation error: {0}")]
    Translation(String),
    #[error("budget ceiling exceeded: {0}")]
    BudgetExceeded(String),
    #[error("proxy killswitch already active")]
    Killed,
    #[error("invalid proxy configuration: {0}")]
    Config(String),
}

// ============================================================================
// Ephemeral 64-Hex Bearer Token (OS CSPRNG, Constant-Time Compare, Volatile Wipe)
// ============================================================================

/// 256-bit (64 lowercase hex characters) ephemeral bearer token scoped to one
/// [`CliModelProxy`] instance. Generated from OS CSPRNG (`BCryptGenRandom` on Windows
/// / `/dev/urandom` on Unix), never printed by `Debug`, compared in constant time with
/// `black_box`, and wiped via `ptr::write_volatile` on `Drop` (via [`ZeroizingBytes`]).
#[derive(Clone)]
pub struct EphemeralToken {
    bytes: ZeroizingBytes,
}

impl EphemeralToken {
    /// Generates a fresh 64-hex-character cryptographically random token from the OS CSPRNG.
    pub fn generate() -> Self {
        let hex = random_hex(32).unwrap_or_else(|_| {
            // Fallback mixing wall clock + PID if OS CSPRNG is ever unavailable.
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let mut seed = Vec::with_capacity(24);
            seed.extend_from_slice(&nanos.to_le_bytes());
            seed.extend_from_slice(&std::process::id().to_le_bytes());
            sha256_hex(&seed)
        });
        Self {
            bytes: ZeroizingBytes::new(hex.into_bytes()),
        }
    }

    /// Constructs a token from an explicit string (primarily for deterministic tests).
    pub fn from_string(value: impl Into<String>) -> Self {
        Self {
            bytes: ZeroizingBytes::new(value.into().into_bytes()),
        }
    }

    pub fn as_str(&self) -> &str {
        std::str::from_utf8(self.bytes.as_bytes()).unwrap_or_default()
    }

    /// Constant-time equality check against a candidate header token.
    pub fn matches(&self, candidate: &str) -> bool {
        constant_time_eq(self.bytes.as_bytes(), candidate.as_bytes())
    }
}

impl fmt::Debug for EphemeralToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("EphemeralToken([redacted])")
    }
}

// ============================================================================
// Token Usage, Tariff & Pre-Request BudgetGuard Ceiling
// ============================================================================

/// Token usage reported by OpenAI Chat, OpenAI Responses, or Anthropic Messages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub cache_creation_tokens: u64,
    pub output_tokens: u64,
}

impl TokenUsage {
    pub const fn total_tokens(self) -> u64 {
        self.input_tokens.saturating_add(self.output_tokens)
    }

    pub const fn fresh_input_tokens(self) -> u64 {
        self.input_tokens.saturating_sub(self.cached_tokens)
    }

    pub fn merge_max(&mut self, other: Self) {
        self.input_tokens = self.input_tokens.max(other.input_tokens);
        self.cached_tokens = self.cached_tokens.max(other.cached_tokens);
        self.cache_creation_tokens = self.cache_creation_tokens.max(other.cache_creation_tokens);
        self.output_tokens = self.output_tokens.max(other.output_tokens);
    }
}

/// Nanodollar-per-token tariff enabling exact integer micro-USD cost accounting.
///
/// Example: `$3.00 / 1M tokens` = `3_000` nanodollars per token (`3 µUSD` per 1,000 tokens).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TariffRate {
    pub fresh_input_nano_usd: u64,
    pub cached_input_nano_usd: u64,
    pub output_nano_usd: u64,
}

impl TariffRate {
    /// Computes exact cost in micro-USD (`1e-6 USD`), rounding up on any non-zero remainder
    /// so budget ceilings fail closed.
    pub fn cost_micro_usd(self, usage: TokenUsage) -> u64 {
        let fresh =
            (usage.fresh_input_tokens() as u128).saturating_mul(self.fresh_input_nano_usd as u128);
        let cached =
            (usage.cached_tokens as u128).saturating_mul(self.cached_input_nano_usd as u128);
        let output = (usage.output_tokens as u128).saturating_mul(self.output_nano_usd as u128);
        let total_nano = fresh.saturating_add(cached).saturating_add(output);
        total_nano.div_ceil(1_000).min(u64::MAX as u128) as u64
    }
}

/// Configured ceilings enforced by [`BudgetGuard`] before dispatching requests upstream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetConfig {
    pub max_requests: Option<u64>,
    pub max_total_tokens: Option<u64>,
    pub max_spend_micro_usd: Option<u64>,
    pub tariff: TariffRate,
}

/// Live snapshot of [`BudgetGuard`] accounting counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetSnapshot {
    pub requests_started: u64,
    pub requests_completed: u64,
    pub requests_rejected: u64,
    pub compactions_completed: u64,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub cache_creation_tokens: u64,
    pub output_tokens: u64,
    pub spend_micro_usd: u64,
}

/// Optional synchronous pre-request policy callback evaluated alongside [`BudgetGuard`].
pub type BeforeRequestHook = Arc<dyn Fn(&str, &Value) -> Result<(), String> + Send + Sync>;

/// Thread-safe pre-request ceiling enforcer and usage/compaction accountant.
pub struct BudgetGuard {
    config: BudgetConfig,
    state: Mutex<BudgetSnapshot>,
    before_request: Option<BeforeRequestHook>,
}

impl BudgetGuard {
    pub fn new(config: BudgetConfig) -> Self {
        Self {
            config,
            state: Mutex::new(BudgetSnapshot::default()),
            before_request: None,
        }
    }

    pub fn with_before_request_hook(mut self, hook: BeforeRequestHook) -> Self {
        self.before_request = Some(hook);
        self
    }

    /// Evaluates ceilings and optional custom pre-request hook before forwarding upstream.
    pub fn check_and_admit(&self, path: &str, payload: &Value) -> Result<(), ProxyError> {
        if let Some(hook) = &self.before_request
            && let Err(reason) = hook(path, payload)
        {
            if let Ok(mut guard) = self.state.lock() {
                guard.requests_rejected = guard.requests_rejected.saturating_add(1);
            }
            return Err(ProxyError::BudgetExceeded(reason));
        }
        let mut guard = self
            .state
            .lock()
            .map_err(|_| ProxyError::BudgetExceeded("budget state poisoned".into()))?;
        if let Some(max_req) = self.config.max_requests
            && guard.requests_started >= max_req
        {
            guard.requests_rejected = guard.requests_rejected.saturating_add(1);
            return Err(ProxyError::BudgetExceeded(format!(
                "request ceiling reached ({max_req})"
            )));
        }
        let total_tokens = guard.input_tokens.saturating_add(guard.output_tokens);
        if let Some(max_tok) = self.config.max_total_tokens
            && total_tokens >= max_tok
        {
            guard.requests_rejected = guard.requests_rejected.saturating_add(1);
            return Err(ProxyError::BudgetExceeded(format!(
                "token ceiling reached ({total_tokens}/{max_tok})"
            )));
        }
        if let Some(max_usd) = self.config.max_spend_micro_usd
            && guard.spend_micro_usd >= max_usd
        {
            guard.requests_rejected = guard.requests_rejected.saturating_add(1);
            return Err(ProxyError::BudgetExceeded(format!(
                "spend ceiling reached ({}/{max_usd} micro-USD)",
                guard.spend_micro_usd
            )));
        }
        guard.requests_started = guard.requests_started.saturating_add(1);
        Ok(())
    }

    /// Records completed turn usage (including `cached_tokens` and `/v1/responses/compact`).
    pub fn record_completion(&self, usage: TokenUsage, is_compaction: bool) {
        if let Ok(mut guard) = self.state.lock() {
            guard.requests_completed = guard.requests_completed.saturating_add(1);
            if is_compaction {
                guard.compactions_completed = guard.compactions_completed.saturating_add(1);
            }
            guard.input_tokens = guard.input_tokens.saturating_add(usage.input_tokens);
            guard.cached_tokens = guard.cached_tokens.saturating_add(usage.cached_tokens);
            guard.cache_creation_tokens = guard
                .cache_creation_tokens
                .saturating_add(usage.cache_creation_tokens);
            guard.output_tokens = guard.output_tokens.saturating_add(usage.output_tokens);
            let cost = self.config.tariff.cost_micro_usd(usage);
            guard.spend_micro_usd = guard.spend_micro_usd.saturating_add(cost);
        }
    }

    pub fn snapshot(&self) -> BudgetSnapshot {
        self.state.lock().map(|g| *g).unwrap_or_default()
    }
}

/// Extracts [`TokenUsage`] from OpenAI Chat, OpenAI Responses, or Anthropic JSON/SSE frames.
pub fn extract_usage_from_json(value: &Value) -> Option<TokenUsage> {
    let usage = value
        .get("usage")
        .filter(|u| u.is_object())
        .or_else(|| value.pointer("/response/usage").filter(|u| u.is_object()))
        .or_else(|| value.pointer("/message/usage").filter(|u| u.is_object()))?;

    let input = usage
        .get("input_tokens")
        .or_else(|| usage.get("prompt_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output = usage
        .get("output_tokens")
        .or_else(|| usage.get("completion_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cached = usage
        .get("cache_read_input_tokens")
        .or_else(|| usage.pointer("/prompt_tokens_details/cached_tokens"))
        .or_else(|| usage.pointer("/input_tokens_details/cached_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_creation = usage
        .get("cache_creation_input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);

    if input == 0 && output == 0 && cached == 0 && cache_creation == 0 {
        return None;
    }
    Some(TokenUsage {
        input_tokens: input,
        cached_tokens: cached,
        cache_creation_tokens: cache_creation,
        output_tokens: output,
    })
}

// ============================================================================
// Recursive Secret Redaction & Audit Tee
// ============================================================================

const SENSITIVE_KEY_SUBSTRINGS: &[&str] = &[
    "api_key",
    "apikey",
    "auth_token",
    "password",
    "passwd",
    "authorization",
    "cookie",
    "encrypted_content",
    "client_secret",
    "private_key",
    "access_token",
    "refresh_token",
    "id_token",
    "secret",
];

const SENSITIVE_EXACT_KEYS: &[&str] = &[
    "headers",
    "token",
    "screenshot",
    "base64",
    "x-api-key",
    "x-goog-api-key",
    "xi-api-key",
];

const SECRET_TOKEN_PREFIXES: &[&str] = &[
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
    "akia",
    "asia",
    "hf_",
    "npm_",
    "pypi-",
    "vck_",
    "sq0csp-",
    "-----begin ",
];

fn is_sensitive_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    SENSITIVE_EXACT_KEYS.contains(&lower.as_str())
        || SENSITIVE_KEY_SUBSTRINGS
            .iter()
            .any(|needle| lower.contains(needle))
}

/// Recursively redacts secrets, sensitive keys, nested/stringified JSON,
/// base64 blobs, image data URIs, bearer tokens, and URL credentials/queries.
///
/// Enforces an iterative nesting cap ([`MAX_REDACTION_DEPTH`]) so deeply nested
/// JSON strings (even 10,000 levels deep) return `"[nested JSON omitted]"`
/// without risking stack overflow or exposing unconfigured inner secrets.
pub fn redact_json_value(value: &Value, explicit_secrets: &[String]) -> Value {
    let mut sorted_secrets: Vec<&str> = explicit_secrets
        .iter()
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .collect();
    sorted_secrets.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    sorted_secrets.dedup();
    redact_value_inner(value, &sorted_secrets, 0)
}

/// Redacts a standalone string using the full recursive JSON + plain-text scrubber.
pub fn redact_string(input: &str, explicit_secrets: &[String]) -> String {
    let mut sorted_secrets: Vec<&str> = explicit_secrets
        .iter()
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .collect();
    sorted_secrets.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    sorted_secrets.dedup();
    redact_string_inner(input, &sorted_secrets, 0)
}

fn redact_value_inner(value: &Value, secrets: &[&str], depth: usize) -> Value {
    if depth > MAX_REDACTION_DEPTH {
        return Value::String("[nested JSON omitted]".into());
    }
    match value {
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                if is_sensitive_key(k) {
                    out.insert(k.clone(), Value::String("[redacted]".into()));
                } else {
                    out.insert(k.clone(), redact_value_inner(v, secrets, depth + 1));
                }
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| redact_value_inner(item, secrets, depth + 1))
                .collect(),
        ),
        Value::String(s) => Value::String(redact_string_inner(s, secrets, depth)),
        other => other.clone(),
    }
}

fn redact_string_inner(input: &str, secrets: &[&str], depth: usize) -> String {
    let mut text = input.to_owned();
    for secret in secrets {
        if text.contains(secret) {
            text = text.replace(secret, "[redacted]");
        }
    }

    let trimmed = text.trim_start();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        match check_json_nesting_depth(trimmed, MAX_REDACTION_DEPTH.saturating_sub(depth)) {
            NestingCheck::ExceedsDepth => return "[nested JSON omitted]".into(),
            NestingCheck::WithinDepth => {
                if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
                    let redacted = redact_value_inner(&parsed, secrets, depth + 1);
                    return serde_json::to_string(&redacted)
                        .unwrap_or_else(|_| "[nested JSON omitted]".into());
                }
            }
            NestingCheck::Malformed => {}
        }
    }

    scrub_plain_string(&text)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NestingCheck {
    WithinDepth,
    ExceedsDepth,
    Malformed,
}

/// Iterative O(N) bracket/brace depth scanner that runs *before* `serde_json::from_str`
/// so pathological 10,000-deep JSON payloads are immediately classified as
/// `ExceedsDepth` without touching recursion limits.
fn check_json_nesting_depth(s: &str, max_depth: usize) -> NestingCheck {
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escape = false;
    for b in s.bytes() {
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' | b'[' => {
                depth += 1;
                if depth > max_depth {
                    return NestingCheck::ExceedsDepth;
                }
            }
            b'}' | b']' => {
                if depth == 0 {
                    return NestingCheck::Malformed;
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    if in_string || depth != 0 {
        NestingCheck::Malformed
    } else {
        NestingCheck::WithinDepth
    }
}

fn scrub_plain_string(input: &str) -> String {
    let s1 = redact_bearer_tokens(input);
    let s2 = redact_data_image_uris(&s1);
    let s3 = redact_long_base64(&s2);
    let s4 = redact_secret_prefixes(&s3);
    strip_url_credentials_and_queries(&s4)
}

fn redact_bearer_tokens(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < bytes.len() {
        let boundary = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
        if boundary
            && bytes.len() >= i + 7
            && bytes[i..i + 6].eq_ignore_ascii_case(b"bearer")
            && bytes[i + 6].is_ascii_whitespace()
        {
            out.push_str(&input[i..i + 6]);
            let mut j = i + 6;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                out.push(bytes[j] as char);
                j += 1;
            }
            let tok_start = j;
            while j < bytes.len() && is_bearer_token_byte(bytes[j]) {
                j += 1;
            }
            if j > tok_start {
                out.push_str("[redacted]");
                i = j;
                continue;
            }
            i = tok_start;
            continue;
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_bearer_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'~' | b'+' | b'/' | b'-' | b'=')
}

fn redact_data_image_uris(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = rest.find("data:image/") {
        out.push_str(&rest[..pos]);
        let after = &rest[pos..];
        let end = after
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '>' | ')'))
            .unwrap_or(after.len());
        out.push_str("[image omitted]");
        rest = &after[end..];
    }
    out.push_str(rest);
    out
}

fn redact_long_base64(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < bytes.len() {
        if is_b64_payload_byte(bytes[i]) {
            let start = i;
            while i < bytes.len() && is_b64_payload_byte(bytes[i]) {
                i += 1;
            }
            let mut pad = i;
            let mut eq = 0;
            while pad < bytes.len() && bytes[pad] == b'=' && eq < 2 {
                pad += 1;
                eq += 1;
            }
            if i - start >= MIN_BASE64_REDACT_LEN {
                out.push_str("[binary text omitted]");
                i = pad;
            } else {
                out.push_str(&input[start..pad]);
                i = pad;
            }
        } else {
            let ch = input[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

#[inline]
fn is_b64_payload_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'-' | b'_')
}

fn redact_secret_prefixes(input: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        let prev = input[..i].chars().next_back();
        let boundary = !prev.is_some_and(|c| c.is_alphanumeric() || c == '_');
        let slice = &input[i..];
        let lower_slice = &lower[i..];
        if boundary
            && (SECRET_TOKEN_PREFIXES
                .iter()
                .any(|p| lower_slice.starts_with(p))
                || looks_like_jwt_token(slice))
        {
            out.push_str("[redacted]");
            if lower_slice.starts_with("-----begin ") {
                let end = slice.find('\n').map(|p| p + 1).unwrap_or(slice.len());
                i += end;
            } else {
                let end = slice
                    .find(|c: char| {
                        c.is_whitespace()
                            || matches!(c, '"' | '\'' | ',' | ';' | ')' | ']' | '}' | '<' | '>')
                    })
                    .unwrap_or(slice.len());
                i += end;
            }
            continue;
        }
        let ch = slice.chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn looks_like_jwt_token(s: &str) -> bool {
    let end = s
        .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | ';' | ')' | ']' | '}'))
        .unwrap_or(s.len());
    let candidate = &s[..end];
    candidate.starts_with("eyJ")
        && candidate.len() >= 20
        && candidate.bytes().filter(|&b| b == b'.').count() == 2
}

fn strip_url_credentials_and_queries(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(scheme_pos) = find_http_scheme(rest) {
        out.push_str(&rest[..scheme_pos]);
        let url_start = &rest[scheme_pos..];
        let url_end = url_start
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '>' | '`'))
            .unwrap_or(url_start.len());
        let raw_url = &url_start[..url_end];
        if let Some((scheme, after_scheme)) = raw_url.split_once("://") {
            let without_qf = after_scheme.split(['?', '#']).next().unwrap_or_default();
            let (authority, path) =
                without_qf.split_at(without_qf.find('/').unwrap_or(without_qf.len()));
            let clean_host = authority.rsplit('@').next().unwrap_or(authority);
            out.push_str(scheme);
            out.push_str("://");
            out.push_str(clean_host);
            out.push_str(path);
        } else {
            out.push_str("[URL omitted]");
        }
        rest = &url_start[url_end..];
    }
    out.push_str(rest);
    out
}

fn find_http_scheme(s: &str) -> Option<usize> {
    let a = s.find("https://");
    let b = s.find("http://");
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

/// Redacted audit event emitted by [`CliModelProxy`]'s redaction tee.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProxyAuditEvent {
    pub event: String,
    pub path: String,
    pub status_code: Option<u16>,
    pub payload: Value,
    pub timestamp_ms: u64,
}

/// Bounded in-memory audit tee collecting redacted request/response/abort records.
pub struct AuditTee {
    capacity: usize,
    secrets: Vec<String>,
    events: Mutex<VecDeque<ProxyAuditEvent>>,
}

impl AuditTee {
    pub fn new(capacity: usize, explicit_secrets: Vec<String>) -> Self {
        Self {
            capacity: capacity.max(1),
            secrets: explicit_secrets,
            events: Mutex::new(VecDeque::with_capacity(capacity.min(256))),
        }
    }

    /// Records a redacted event into the bounded audit ring.
    pub fn record(&self, event: &str, path: &str, status_code: Option<u16>, payload: &Value) {
        let redacted = redact_json_value(payload, &self.secrets);
        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        if let Ok(mut queue) = self.events.lock() {
            if queue.len() >= self.capacity {
                queue.pop_front();
            }
            queue.push_back(ProxyAuditEvent {
                event: event.to_owned(),
                path: path.to_owned(),
                status_code,
                payload: redacted,
                timestamp_ms,
            });
        }
    }

    pub fn snapshot(&self) -> Vec<ProxyAuditEvent> {
        self.events
            .lock()
            .map(|q| q.iter().cloned().collect())
            .unwrap_or_default()
    }
}

// ============================================================================
// Bidirectional OpenAI <-> Anthropic (+ Responses) Wire Translators
// ============================================================================

/// Translates an OpenAI Chat Completions request JSON into an Anthropic Messages request JSON.
pub fn translate_openai_chat_to_anthropic_request(
    mut payload: Value,
    target_model: Option<&str>,
) -> Result<Value, ProxyError> {
    let obj = payload
        .as_object_mut()
        .ok_or_else(|| ProxyError::Translation("request body must be a JSON object".into()))?;

    if let Some(n) = obj.get("n").and_then(Value::as_u64)
        && n > 1
    {
        return Err(ProxyError::Translation(
            "anthropic translator: n > 1 is not supported".into(),
        ));
    }

    if let Some(model) = target_model {
        obj.insert("model".into(), Value::String(model.to_owned()));
    }

    // 1. Extract system / developer messages into Anthropic top-level `system`.
    let raw_messages = obj
        .remove("messages")
        .and_then(|v| match v {
            Value::Array(arr) => Some(arr),
            _ => None,
        })
        .unwrap_or_default();

    let mut system_parts: Vec<Value> = Vec::new();
    let mut structured_system = false;
    let mut non_system_messages: Vec<Value> = Vec::new();

    for msg in raw_messages {
        let Some(msg_obj) = msg.as_object() else {
            return Err(ProxyError::Translation(
                "message must be a JSON object".into(),
            ));
        };
        let role = msg_obj.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "system" || role == "developer" {
            match msg_obj.get("content") {
                Some(Value::String(text)) => system_parts.push(Value::String(text.clone())),
                Some(Value::Array(blocks)) => {
                    structured_system = true;
                    for block in blocks {
                        system_parts.push(convert_openai_content_block_to_anthropic(block));
                    }
                }
                Some(other) => {
                    return Err(ProxyError::Translation(format!(
                        "anthropic translator: unsupported system content {other}"
                    )));
                }
                None => {}
            }
        } else {
            non_system_messages.push(msg);
        }
    }

    if let Some(rf) = obj.get("response_format").and_then(Value::as_object)
        && rf.get("type").and_then(Value::as_str) == Some("json_object")
    {
        system_parts.push(Value::String(
            "Respond with valid JSON only. Do not include any text outside the JSON object.".into(),
        ));
    }

    if !system_parts.is_empty() {
        let system_value = if !structured_system {
            let joined = system_parts
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join("\n");
            Value::String(joined)
        } else {
            let blocks: Vec<Value> = system_parts
                .into_iter()
                .map(|part| match part {
                    Value::String(text) => json!({"type": "text", "text": text}),
                    other => other,
                })
                .collect();
            Value::Array(blocks)
        };
        obj.insert("system".into(), system_value);
    }

    // 2. Convert messages, coalescing parallel `role: "tool"` turns into one user `tool_result` list.
    let mut anthropic_messages: Vec<Value> = Vec::new();
    for msg in non_system_messages {
        let mut msg_obj = msg
            .as_object()
            .cloned()
            .ok_or_else(|| ProxyError::Translation("message must be a JSON object".into()))?;
        let role = msg_obj
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();

        if let Some(Value::Array(blocks)) = msg_obj.get("content") {
            let converted: Vec<Value> = blocks
                .iter()
                .map(convert_openai_content_block_to_anthropic)
                .collect();
            msg_obj.insert("content".into(), Value::Array(converted));
        }

        if role == "tool" {
            let call_id = msg_obj
                .get("tool_call_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    ProxyError::Translation(
                        "anthropic translator: tool result requires non-empty tool_call_id".into(),
                    )
                })?
                .to_owned();
            let content = msg_obj
                .remove("content")
                .unwrap_or(Value::String(String::new()));
            let result_block = json!({
                "type": "tool_result",
                "tool_use_id": call_id,
                "content": content,
            });
            let merged = anthropic_messages
                .last_mut()
                .and_then(Value::as_object_mut)
                .filter(|last| last.get("role").and_then(Value::as_str) == Some("user"))
                .and_then(|last| last.get_mut("content"))
                .and_then(Value::as_array_mut)
                .filter(|arr| {
                    arr.first()
                        .and_then(|first| first.get("type"))
                        .and_then(Value::as_str)
                        == Some("tool_result")
                });
            if let Some(arr) = merged {
                arr.push(result_block);
            } else {
                anthropic_messages.push(json!({
                    "role": "user",
                    "content": [result_block],
                }));
            }
            continue;
        }

        if let Some(raw_calls) = msg_obj.remove("tool_calls") {
            let calls = raw_calls.as_array().ok_or_else(|| {
                ProxyError::Translation(
                    "anthropic translator: tool_calls must be an assistant array".into(),
                )
            })?;
            if role != "assistant" {
                return Err(ProxyError::Translation(
                    "anthropic translator: tool_calls only permitted on assistant messages".into(),
                ));
            }
            let mut content_blocks: Vec<Value> = match msg_obj.remove("content") {
                Some(Value::Array(arr)) => arr,
                Some(Value::String(text)) if !text.is_empty() => {
                    vec![json!({"type": "text", "text": text})]
                }
                _ => Vec::new(),
            };
            for call in calls {
                content_blocks.push(convert_openai_tool_call_to_anthropic(call)?);
            }
            msg_obj.insert("content".into(), Value::Array(content_blocks));
        }

        anthropic_messages.push(Value::Object(msg_obj));
    }
    obj.insert("messages".into(), Value::Array(anthropic_messages));

    // 3. Rename stop -> stop_sequences and max_completion_tokens -> max_tokens.
    if let Some(stop) = obj.remove("stop") {
        let seqs = match stop {
            Value::String(s) => Value::Array(vec![Value::String(s)]),
            other => other,
        };
        obj.insert("stop_sequences".into(), seqs);
    }
    if !obj.contains_key("max_tokens") {
        if let Some(mct) = obj.remove("max_completion_tokens") {
            obj.insert("max_tokens".into(), mct);
        } else {
            obj.insert("max_tokens".into(), json!(DEFAULT_ANTHROPIC_MAX_TOKENS));
        }
    }

    // 4. Convert tools and tool_choice + parallel_tool_calls.
    if let Some(Value::Array(tools)) = obj.get("tools").cloned() {
        let mut converted_tools = Vec::with_capacity(tools.len());
        for tool in tools {
            if let Some(fn_def) = tool.get("function").and_then(Value::as_object) {
                let mut t = Map::new();
                if let Some(name) = fn_def.get("name") {
                    t.insert("name".into(), name.clone());
                }
                if let Some(desc) = fn_def.get("description") {
                    t.insert("description".into(), desc.clone());
                }
                t.insert(
                    "input_schema".into(),
                    fn_def
                        .get("parameters")
                        .cloned()
                        .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                );
                converted_tools.push(Value::Object(t));
            } else {
                converted_tools.push(tool);
            }
        }
        obj.insert("tools".into(), Value::Array(converted_tools));
    }

    let mut translated_choice: Option<Map<String, Value>> = match obj.remove("tool_choice") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let ty = match s.as_str() {
                "auto" => "auto",
                "none" => "none",
                "required" => "any",
                other => {
                    return Err(ProxyError::Translation(format!(
                        "anthropic translator: unsupported tool_choice {other:?}"
                    )));
                }
            };
            let mut m = Map::new();
            m.insert("type".into(), Value::String(ty.into()));
            Some(m)
        }
        Some(Value::Object(choice_obj)) => {
            if choice_obj.get("type").and_then(Value::as_str) != Some("function") {
                return Err(ProxyError::Translation(
                    "anthropic translator: object tool_choice must select a function".into(),
                ));
            }
            let name = choice_obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    ProxyError::Translation(
                        "anthropic translator: tool_choice requires function name".into(),
                    )
                })?;
            let mut m = Map::new();
            m.insert("type".into(), Value::String("tool".into()));
            m.insert("name".into(), Value::String(name.to_owned()));
            Some(m)
        }
        _ => {
            return Err(ProxyError::Translation(
                "anthropic translator: invalid tool_choice".into(),
            ));
        }
    };

    if let Some(parallel_val) = obj.remove("parallel_tool_calls") {
        let parallel = parallel_val.as_bool().ok_or_else(|| {
            ProxyError::Translation(
                "anthropic translator: parallel_tool_calls must be a boolean".into(),
            )
        })?;
        let has_tools = obj
            .get("tools")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty());
        if translated_choice.is_some() || has_tools {
            let choice = translated_choice.get_or_insert_with(|| {
                let mut m = Map::new();
                m.insert("type".into(), Value::String("auto".into()));
                m
            });
            if choice.get("type").and_then(Value::as_str) != Some("none") {
                choice.insert("disable_parallel_tool_use".into(), Value::Bool(!parallel));
            }
        }
    }
    if let Some(choice) = translated_choice {
        obj.insert("tool_choice".into(), Value::Object(choice));
    }

    // 5. Strip fields Anthropic Messages rejects.
    for key in [
        "n",
        "frequency_penalty",
        "presence_penalty",
        "logprobs",
        "top_logprobs",
        "response_format",
        "stream_options",
        "max_completion_tokens",
    ] {
        obj.remove(key);
    }

    Ok(payload)
}

fn convert_openai_content_block_to_anthropic(block: &Value) -> Value {
    if block.get("type").and_then(Value::as_str) == Some("image_url")
        && let Some(uri) = block.pointer("/image_url/url").and_then(Value::as_str)
        && let Some((media_type, data)) = parse_base64_data_uri(uri)
    {
        return json!({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": data,
            }
        });
    }
    block.clone()
}

fn parse_base64_data_uri(uri: &str) -> Option<(&str, &str)> {
    let rest = uri.strip_prefix("data:")?;
    let (media_type, data) = rest.split_once(";base64,")?;
    (!media_type.is_empty()).then_some((media_type, data))
}

fn convert_openai_tool_call_to_anthropic(call: &Value) -> Result<Value, ProxyError> {
    let obj = call.as_object().ok_or_else(|| {
        ProxyError::Translation("anthropic translator: tool call must be an object".into())
    })?;
    let ty = obj.get("type").and_then(Value::as_str);
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let fn_obj = obj.get("function").and_then(Value::as_object);
    let name = fn_obj
        .and_then(|f| f.get("name"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let args_str = fn_obj
        .and_then(|f| f.get("arguments"))
        .and_then(Value::as_str);

    let (Some("function"), Some(id), Some(name), Some(args_str)) = (ty, id, name, args_str) else {
        return Err(ProxyError::Translation(
            "anthropic translator: tool call requires id, function name, and JSON object arguments"
                .into(),
        ));
    };

    let input = parse_strict_json_object(args_str)?;
    Ok(json!({
        "type": "tool_use",
        "id": id,
        "name": name,
        "input": input,
    }))
}

fn parse_strict_json_object(raw: &str) -> Result<Value, ProxyError> {
    let mut stream = serde_json::Deserializer::from_str(raw).into_iter::<Value>();
    let first = stream.next().transpose().map_err(|_| {
        ProxyError::Translation(
            "anthropic translator: tool call requires valid JSON object arguments".into(),
        )
    })?;
    let trailing = stream.next();
    match (first, trailing) {
        (Some(val @ Value::Object(_)), None) => Ok(val),
        _ => Err(ProxyError::Translation(
            "anthropic translator: tool call requires single JSON object arguments".into(),
        )),
    }
}

/// Translates an Anthropic Messages JSON response into an OpenAI Chat Completions response JSON.
pub fn translate_anthropic_to_openai_chat_response(anthropic: &Value) -> Result<Value, ProxyError> {
    let obj = anthropic.as_object().ok_or_else(|| {
        ProxyError::Translation("anthropic response must be a JSON object".into())
    })?;
    let mut text = String::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    if let Some(blocks) = obj.get("content").and_then(Value::as_array) {
        for block in blocks {
            match block.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(t) = block.get("text").and_then(Value::as_str) {
                        text.push_str(t);
                    }
                }
                Some("tool_use") => {
                    let args_str = serde_json::to_string(block.get("input").unwrap_or(&json!({})))
                        .unwrap_or_else(|_| "{}".into());
                    tool_calls.push(json!({
                        "id": block.get("id").cloned().unwrap_or(Value::String(String::new())),
                        "type": "function",
                        "function": {
                            "name": block.get("name").cloned().unwrap_or(Value::String(String::new())),
                            "arguments": args_str,
                        }
                    }));
                }
                _ => {}
            }
        }
    }

    let mut message = Map::new();
    message.insert("role".into(), Value::String("assistant".into()));
    message.insert(
        "content".into(),
        if text.is_empty() {
            Value::Null
        } else {
            Value::String(text)
        },
    );
    if !tool_calls.is_empty() {
        message.insert("tool_calls".into(), Value::Array(tool_calls));
    }

    let finish_reason = map_anthropic_stop_reason(
        obj.get("stop_reason")
            .and_then(Value::as_str)
            .unwrap_or("end_turn"),
    );

    let usage = extract_usage_from_json(anthropic).unwrap_or_default();
    let mut usage_obj = json!({
        "prompt_tokens": usage.input_tokens,
        "completion_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens(),
    });
    if usage.cached_tokens > 0 {
        usage_obj["prompt_tokens_details"] = json!({
            "cached_tokens": usage.cached_tokens
        });
    }

    Ok(json!({
        "id": obj.get("id").cloned().unwrap_or_else(|| Value::String("msg_proxy".into())),
        "object": "chat.completion",
        "created": 0,
        "model": obj.get("model").cloned().unwrap_or(Value::String(String::new())),
        "choices": [{
            "index": 0,
            "message": Value::Object(message),
            "finish_reason": finish_reason,
        }],
        "usage": usage_obj,
    }))
}

fn map_anthropic_stop_reason(reason: &str) -> &'static str {
    match reason {
        "end_turn" | "stop_sequence" => "stop",
        "max_tokens" => "length",
        "tool_use" => "tool_calls",
        "refusal" => "content_filter",
        _ => "stop",
    }
}

fn map_openai_finish_reason(reason: &str) -> &'static str {
    match reason {
        "stop" => "end_turn",
        "length" => "max_tokens",
        "tool_calls" => "tool_use",
        "content_filter" => "refusal",
        _ => "end_turn",
    }
}

/// Translates an Anthropic Messages request JSON into an OpenAI Chat Completions request JSON.
pub fn translate_anthropic_to_openai_chat_request(
    payload: &Value,
    target_model: Option<&str>,
) -> Result<Value, ProxyError> {
    let obj = payload
        .as_object()
        .ok_or_else(|| ProxyError::Translation("request body must be a JSON object".into()))?;
    let mut chat = Map::new();
    let stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    chat.insert("stream".into(), Value::Bool(stream));
    if stream {
        chat.insert("stream_options".into(), json!({"include_usage": true}));
    }
    if let Some(model) = target_model.or_else(|| obj.get("model").and_then(Value::as_str)) {
        chat.insert("model".into(), Value::String(model.to_owned()));
    }
    if let Some(max_tokens) = obj.get("max_tokens") {
        chat.insert("max_tokens".into(), max_tokens.clone());
    }
    if let Some(temp) = obj.get("temperature") {
        chat.insert("temperature".into(), temp.clone());
    }
    if let Some(top_p) = obj.get("top_p") {
        chat.insert("top_p".into(), top_p.clone());
    }
    if let Some(stops) = obj.get("stop_sequences") {
        chat.insert("stop".into(), stops.clone());
    }

    let mut messages = Vec::new();
    if let Some(sys) = obj.get("system") {
        messages.push(json!({
            "role": "system",
            "content": convert_anthropic_content_to_openai(sys)?,
        }));
    }

    let raw_msgs = obj
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            ProxyError::Translation("anthropic request missing messages array".into())
        })?;

    for msg in raw_msgs {
        let msg_obj = msg
            .as_object()
            .ok_or_else(|| ProxyError::Translation("message must be an object".into()))?;
        let role = msg_obj
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| ProxyError::Translation("message missing role".into()))?;
        let content = msg_obj.get("content").unwrap_or(&Value::Null);

        if let Some(blocks) = content.as_array() {
            let mut text_parts = Vec::new();
            let mut tool_calls = Vec::new();
            let mut tool_results = Vec::new();

            for block in blocks {
                match block.get("type").and_then(Value::as_str) {
                    Some("tool_use") if role == "assistant" => {
                        let id = block.get("id").and_then(Value::as_str).unwrap_or("");
                        let name = block.get("name").and_then(Value::as_str).unwrap_or("");
                        let args = serde_json::to_string(block.get("input").unwrap_or(&json!({})))
                            .unwrap_or_else(|_| "{}".into());
                        tool_calls.push(json!({
                            "id": id,
                            "type": "function",
                            "function": { "name": name, "arguments": args }
                        }));
                    }
                    Some("tool_result") if role == "user" => {
                        let call_id = block
                            .get("tool_use_id")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let result_content = block
                            .get("content")
                            .map(convert_anthropic_content_to_openai)
                            .transpose()?
                            .unwrap_or(Value::String(String::new()));
                        tool_results.push(json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": result_content,
                        }));
                    }
                    _ => {
                        text_parts.push(convert_anthropic_block_to_openai(block)?);
                    }
                }
            }

            if !tool_results.is_empty() {
                messages.extend(tool_results);
            }
            if !text_parts.is_empty() || !tool_calls.is_empty() {
                let mut out_msg = Map::new();
                out_msg.insert("role".into(), Value::String(role.to_owned()));
                if !text_parts.is_empty() {
                    if text_parts.len() == 1
                        && text_parts[0].get("type").and_then(Value::as_str) == Some("text")
                    {
                        out_msg.insert("content".into(), text_parts[0]["text"].clone());
                    } else {
                        out_msg.insert("content".into(), Value::Array(text_parts));
                    }
                } else {
                    out_msg.insert("content".into(), Value::Null);
                }
                if !tool_calls.is_empty() {
                    out_msg.insert("tool_calls".into(), Value::Array(tool_calls));
                }
                messages.push(Value::Object(out_msg));
            }
        } else {
            messages.push(json!({
                "role": role,
                "content": convert_anthropic_content_to_openai(content)?,
            }));
        }
    }
    chat.insert("messages".into(), Value::Array(messages));

    if let Some(tools) = obj.get("tools").and_then(Value::as_array) {
        let mut out_tools = Vec::with_capacity(tools.len());
        for t in tools {
            let t_obj = t
                .as_object()
                .ok_or_else(|| ProxyError::Translation("tool must be an object".into()))?;
            let mut f = Map::new();
            if let Some(name) = t_obj.get("name") {
                f.insert("name".into(), name.clone());
            }
            if let Some(desc) = t_obj.get("description") {
                f.insert("description".into(), desc.clone());
            }
            if let Some(schema) = t_obj.get("input_schema") {
                f.insert("parameters".into(), schema.clone());
            }
            out_tools.push(json!({"type": "function", "function": Value::Object(f)}));
        }
        chat.insert("tools".into(), Value::Array(out_tools));
    }

    if let Some(choice) = obj.get("tool_choice").and_then(Value::as_object) {
        match choice.get("type").and_then(Value::as_str) {
            Some("auto") => {
                chat.insert("tool_choice".into(), Value::String("auto".into()));
            }
            Some("none") => {
                chat.insert("tool_choice".into(), Value::String("none".into()));
            }
            Some("any") => {
                chat.insert("tool_choice".into(), Value::String("required".into()));
            }
            Some("tool") => {
                let name = choice
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ProxyError::Translation("tool_choice missing name".into()))?;
                chat.insert(
                    "tool_choice".into(),
                    json!({"type": "function", "function": {"name": name}}),
                );
            }
            _ => {}
        }
        if let Some(disable_parallel) = choice
            .get("disable_parallel_tool_use")
            .and_then(Value::as_bool)
        {
            chat.insert("parallel_tool_calls".into(), Value::Bool(!disable_parallel));
        }
    }

    Ok(Value::Object(chat))
}

fn convert_anthropic_content_to_openai(content: &Value) -> Result<Value, ProxyError> {
    if content.is_string() || content.is_null() {
        return Ok(content.clone());
    }
    let blocks = content
        .as_array()
        .ok_or_else(|| ProxyError::Translation("invalid anthropic content".into()))?;
    let mut out = Vec::with_capacity(blocks.len());
    for block in blocks {
        out.push(convert_anthropic_block_to_openai(block)?);
    }
    Ok(Value::Array(out))
}

fn convert_anthropic_block_to_openai(block: &Value) -> Result<Value, ProxyError> {
    match block.get("type").and_then(Value::as_str) {
        Some("text") => Ok(json!({
            "type": "text",
            "text": block.get("text").and_then(Value::as_str).unwrap_or(""),
        })),
        Some("image") => {
            let src = block
                .get("source")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    ProxyError::Translation("anthropic image block missing source".into())
                })?;
            let mime = src
                .get("media_type")
                .and_then(Value::as_str)
                .unwrap_or("image/png");
            let data = src.get("data").and_then(Value::as_str).unwrap_or("");
            Ok(json!({
                "type": "image_url",
                "image_url": { "url": format!("data:{mime};base64,{data}") }
            }))
        }
        _ => Ok(block.clone()),
    }
}

/// Translates an OpenAI Chat Completions JSON response into an Anthropic Messages JSON response.
pub fn translate_openai_chat_to_anthropic_response(openai: &Value) -> Result<Value, ProxyError> {
    let choice = openai
        .pointer("/choices/0")
        .and_then(Value::as_object)
        .ok_or_else(|| ProxyError::Translation("openai response missing choices[0]".into()))?;
    let message = choice
        .get("message")
        .and_then(Value::as_object)
        .ok_or_else(|| ProxyError::Translation("openai response missing message".into()))?;

    let mut content = Vec::new();
    if let Some(text) = message.get("content").and_then(Value::as_str)
        && !text.is_empty()
    {
        content.push(json!({"type": "text", "text": text}));
    }
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            let id = call.get("id").and_then(Value::as_str).unwrap_or("call_0");
            let name = call
                .pointer("/function/name")
                .and_then(Value::as_str)
                .unwrap_or("");
            let args_raw = call
                .pointer("/function/arguments")
                .and_then(Value::as_str)
                .unwrap_or("{}");
            let input = serde_json::from_str::<Value>(args_raw).unwrap_or_else(|_| json!({}));
            content.push(json!({
                "type": "tool_use",
                "id": id,
                "name": name,
                "input": input,
            }));
        }
    }

    let stop_reason = map_openai_finish_reason(
        choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .unwrap_or("stop"),
    );
    let usage = extract_usage_from_json(openai).unwrap_or_default();
    let mut usage_obj = json!({
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
    });
    if usage.cached_tokens > 0 {
        usage_obj["cache_read_input_tokens"] = json!(usage.cached_tokens);
    }

    Ok(json!({
        "id": openai.get("id").cloned().unwrap_or_else(|| Value::String("msg_proxy".into())),
        "type": "message",
        "role": "assistant",
        "model": openai.get("model").cloned().unwrap_or(Value::String(String::new())),
        "content": content,
        "stop_reason": stop_reason,
        "usage": usage_obj,
    }))
}

/// Translates an OpenAI Responses API request into an OpenAI Chat Completions request.
pub fn translate_responses_to_openai_chat_request(
    payload: &Value,
    target_model: Option<&str>,
) -> Result<Value, ProxyError> {
    let obj = payload
        .as_object()
        .ok_or_else(|| ProxyError::Translation("responses body must be a JSON object".into()))?;
    let mut chat = Map::new();
    let stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    chat.insert("stream".into(), Value::Bool(stream));
    if stream {
        chat.insert("stream_options".into(), json!({"include_usage": true}));
    }
    if let Some(model) = target_model.or_else(|| obj.get("model").and_then(Value::as_str)) {
        chat.insert("model".into(), Value::String(model.to_owned()));
    }
    if let Some(v) = obj.get("max_output_tokens") {
        chat.insert("max_tokens".into(), v.clone());
    }
    for key in ["temperature", "top_p", "tool_choice", "parallel_tool_calls"] {
        if let Some(v) = obj.get(key) {
            chat.insert(key.into(), v.clone());
        }
    }

    let mut messages = Vec::new();
    if let Some(inst) = obj.get("instructions").and_then(Value::as_str)
        && !inst.is_empty()
    {
        messages.push(json!({"role": "system", "content": inst}));
    }
    if let Some(input) = obj.get("input") {
        if let Some(text) = input.as_str() {
            messages.push(json!({"role": "user", "content": text}));
        } else if let Some(items) = input.as_array() {
            for item in items {
                match item.get("type").and_then(Value::as_str) {
                    Some("function_call") => {
                        messages.push(json!({
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": item["call_id"],
                                "type": "function",
                                "function": {
                                    "name": item["name"],
                                    "arguments": item["arguments"],
                                }
                            }]
                        }));
                    }
                    Some("function_call_output") => {
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": item["call_id"],
                            "content": item["output"],
                        }));
                    }
                    _ => {
                        let role = item.get("role").and_then(Value::as_str).unwrap_or("user");
                        let content = convert_responses_content_to_chat(&item["content"]);
                        messages.push(json!({"role": role, "content": content}));
                    }
                }
            }
        }
    }
    chat.insert("messages".into(), Value::Array(messages));

    if let Some(tools) = obj.get("tools").and_then(Value::as_array) {
        let mut out_tools = Vec::with_capacity(tools.len());
        for t in tools {
            if t.get("type").and_then(Value::as_str) == Some("function") && t.get("name").is_some()
            {
                let mut f = Map::new();
                for k in ["name", "description", "parameters", "strict"] {
                    if let Some(v) = t.get(k) {
                        f.insert(k.into(), v.clone());
                    }
                }
                out_tools.push(json!({"type": "function", "function": Value::Object(f)}));
            } else {
                out_tools.push(t.clone());
            }
        }
        chat.insert("tools".into(), Value::Array(out_tools));
    }

    Ok(Value::Object(chat))
}

fn convert_responses_content_to_chat(content: &Value) -> Value {
    if content.is_string() || content.is_null() {
        return content.clone();
    }
    let Some(blocks) = content.as_array() else {
        return content.clone();
    };
    let converted: Vec<Value> = blocks
        .iter()
        .map(|b| match b.get("type").and_then(Value::as_str) {
            Some("input_text" | "output_text" | "text") => {
                json!({"type": "text", "text": b.get("text").and_then(Value::as_str).unwrap_or("")})
            }
            Some("input_image") => {
                let mut img =
                    json!({"url": b.get("image_url").and_then(Value::as_str).unwrap_or("")});
                if let Some(detail) = b.get("detail") {
                    img["detail"] = detail.clone();
                }
                json!({"type": "image_url", "image_url": img})
            }
            _ => b.clone(),
        })
        .collect();
    Value::Array(converted)
}

/// Translates an OpenAI Chat Completions JSON response into an OpenAI Responses JSON object.
pub fn translate_openai_chat_to_responses_response(openai: &Value) -> Result<Value, ProxyError> {
    let choice = openai
        .pointer("/choices/0")
        .and_then(Value::as_object)
        .ok_or_else(|| ProxyError::Translation("openai response missing choices[0]".into()))?;
    let message = choice
        .get("message")
        .and_then(Value::as_object)
        .ok_or_else(|| ProxyError::Translation("openai response missing message".into()))?;
    let id = openai
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("resp_proxy");

    let mut output = Vec::new();
    if let Some(text) = message.get("content").and_then(Value::as_str)
        && !text.is_empty()
    {
        output.push(json!({
            "type": "message",
            "id": format!("msg_{id}"),
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }));
    }
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            let call_id = call.get("id").and_then(Value::as_str).unwrap_or("call_0");
            output.push(json!({
                "type": "function_call",
                "id": format!("fc_{call_id}"),
                "call_id": call_id,
                "name": call.pointer("/function/name").and_then(Value::as_str).unwrap_or(""),
                "arguments": call.pointer("/function/arguments").and_then(Value::as_str).unwrap_or("{}"),
                "status": "completed",
            }));
        }
    }

    let finish = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .unwrap_or("stop");
    let usage = extract_usage_from_json(openai).unwrap_or_default();
    let mut resp = json!({
        "id": id,
        "object": "response",
        "status": if matches!(finish, "length" | "content_filter") { "incomplete" } else { "completed" },
        "output": output,
        "usage": {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens(),
            "input_tokens_details": { "cached_tokens": usage.cached_tokens }
        }
    });
    if finish == "length" {
        resp["incomplete_details"] = json!({"reason": "max_output_tokens"});
    } else if finish == "content_filter" {
        resp["incomplete_details"] = json!({"reason": "content_filter"});
    }
    Ok(resp)
}

// ============================================================================
// Bidirectional Streaming SSE Wire Translators
// ============================================================================

/// Stateful line-by-line SSE translator converting Anthropic Messages SSE streams
/// into OpenAI Chat Completions `chat.completion.chunk` SSE streams.
pub struct AnthropicToOpenAiSseTranslator {
    current_event: String,
    msg_id: String,
    model: String,
    next_tool_index: usize,
    active_tool_index: Option<usize>,
    usage: TokenUsage,
    finished: bool,
}

impl Default for AnthropicToOpenAiSseTranslator {
    fn default() -> Self {
        Self::new()
    }
}

impl AnthropicToOpenAiSseTranslator {
    pub fn new() -> Self {
        Self {
            current_event: String::new(),
            msg_id: "msg_stream".into(),
            model: String::new(),
            next_tool_index: 0,
            active_tool_index: None,
            usage: TokenUsage::default(),
            finished: false,
        }
    }

    pub fn observed_usage(&self) -> TokenUsage {
        self.usage
    }

    /// Feeds one SSE line (with or without `\r\n`) and returns 0..N formatted SSE frames.
    pub fn feed_line(&mut self, raw_line: &str) -> Vec<String> {
        let line = raw_line.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            // WHATWG SSE spec: blank line dispatches the event and resets `event:` type.
            self.current_event.clear();
            return Vec::new();
        }
        if let Some(ev) = line.strip_prefix("event:") {
            self.current_event = ev.trim().to_owned();
            return Vec::new();
        }
        let Some(raw_data) = line.strip_prefix("data:") else {
            return Vec::new();
        };
        let raw_data = raw_data.trim();
        let Ok(event) = serde_json::from_str::<Value>(raw_data) else {
            return Vec::new();
        };
        if let Some(u) = extract_usage_from_json(&event) {
            self.usage.merge_max(u);
        }
        let event_type = if self.current_event.is_empty() {
            event
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned()
        } else {
            self.current_event.clone()
        };

        let mut out = Vec::new();
        match event_type.as_str() {
            "message_start" => {
                if let Some(id) = event.pointer("/message/id").and_then(Value::as_str) {
                    self.msg_id = id.to_owned();
                }
                if let Some(model) = event.pointer("/message/model").and_then(Value::as_str) {
                    self.model = model.to_owned();
                }
                out.push(format_openai_sse_chunk(
                    &self.msg_id,
                    &self.model,
                    json!({"role": "assistant", "content": ""}),
                    None,
                    None,
                ));
            }
            "content_block_start" => {
                if let Some(block) = event.get("content_block")
                    && block.get("type").and_then(Value::as_str) == Some("tool_use")
                {
                    let idx = self.next_tool_index;
                    self.next_tool_index += 1;
                    self.active_tool_index = Some(idx);
                    let id = block.get("id").and_then(Value::as_str).unwrap_or("");
                    let name = block.get("name").and_then(Value::as_str).unwrap_or("");
                    out.push(format_openai_sse_chunk(
                        &self.msg_id,
                        &self.model,
                        json!({
                            "tool_calls": [{
                                "index": idx,
                                "id": id,
                                "type": "function",
                                "function": { "name": name, "arguments": "" }
                            }]
                        }),
                        None,
                        None,
                    ));
                }
            }
            "content_block_delta" => {
                if let Some(delta) = event.get("delta") {
                    match delta.get("type").and_then(Value::as_str) {
                        Some("text_delta") => {
                            let text = delta.get("text").and_then(Value::as_str).unwrap_or("");
                            out.push(format_openai_sse_chunk(
                                &self.msg_id,
                                &self.model,
                                json!({"content": text}),
                                None,
                                None,
                            ));
                        }
                        Some("input_json_delta") => {
                            if let Some(idx) = self.active_tool_index {
                                let partial = delta
                                    .get("partial_json")
                                    .and_then(Value::as_str)
                                    .unwrap_or("");
                                out.push(format_openai_sse_chunk(
                                    &self.msg_id,
                                    &self.model,
                                    json!({
                                        "tool_calls": [{
                                            "index": idx,
                                            "function": { "arguments": partial }
                                        }]
                                    }),
                                    None,
                                    None,
                                ));
                            }
                        }
                        _ => {}
                    }
                }
            }
            "content_block_stop" => {
                self.active_tool_index = None;
            }
            "message_delta" => {
                let stop_reason = event
                    .pointer("/delta/stop_reason")
                    .and_then(Value::as_str)
                    .unwrap_or("end_turn");
                let usage_val = (self.usage.total_tokens() > 0).then(|| {
                    let mut u = json!({
                        "prompt_tokens": self.usage.input_tokens,
                        "completion_tokens": self.usage.output_tokens,
                        "total_tokens": self.usage.total_tokens(),
                    });
                    if self.usage.cached_tokens > 0 {
                        u["prompt_tokens_details"] =
                            json!({"cached_tokens": self.usage.cached_tokens});
                    }
                    u
                });
                out.push(format_openai_sse_chunk(
                    &self.msg_id,
                    &self.model,
                    json!({}),
                    Some(map_anthropic_stop_reason(stop_reason)),
                    usage_val,
                ));
            }
            "message_stop" if !self.finished => {
                self.finished = true;
                out.push("data: [DONE]\n\n".to_owned());
            }
            _ => {}
        }
        out
    }

    pub fn finish(&mut self) -> Vec<String> {
        if self.finished {
            Vec::new()
        } else {
            self.finished = true;
            vec!["data: [DONE]\n\n".to_owned()]
        }
    }
}

fn format_openai_sse_chunk(
    id: &str,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
    usage: Option<Value>,
) -> String {
    let mut chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }]
    });
    if let Some(u) = usage {
        chunk["usage"] = u;
    }
    format!("data: {chunk}\n\n")
}

/// Stateful line-by-line SSE translator converting OpenAI Chat Completions SSE
/// streams into Anthropic Messages SSE streams (`message_start`, `content_block_*`,
/// `message_delta`, `message_stop`).
pub struct OpenAiToAnthropicSseTranslator {
    msg_id: String,
    model: String,
    started: bool,
    text_block_open: Option<usize>,
    next_block_index: usize,
    tool_blocks: BTreeMap<usize, usize>,
    open_tool_blocks: Vec<usize>,
    finish_reason: Option<String>,
    usage: TokenUsage,
    finished: bool,
}

impl Default for OpenAiToAnthropicSseTranslator {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenAiToAnthropicSseTranslator {
    pub fn new() -> Self {
        Self {
            msg_id: "msg_stream".into(),
            model: String::new(),
            started: false,
            text_block_open: None,
            next_block_index: 0,
            tool_blocks: BTreeMap::new(),
            open_tool_blocks: Vec::new(),
            finish_reason: None,
            usage: TokenUsage::default(),
            finished: false,
        }
    }

    pub fn observed_usage(&self) -> TokenUsage {
        self.usage
    }

    /// Feeds one SSE line from an OpenAI Chat stream and emits Anthropic SSE events.
    pub fn feed_line(&mut self, raw_line: &str) -> Vec<String> {
        let line = raw_line.trim_end_matches(['\r', '\n']);
        let Some(raw_data) = line.strip_prefix("data:") else {
            return Vec::new();
        };
        let raw_data = raw_data.trim();
        if raw_data == "[DONE]" {
            return self.finish();
        }
        let Ok(chunk) = serde_json::from_str::<Value>(raw_data) else {
            return Vec::new();
        };
        if let Some(u) = extract_usage_from_json(&chunk) {
            self.usage.merge_max(u);
        }
        if let Some(id) = chunk.get("id").and_then(Value::as_str)
            && !id.is_empty()
        {
            self.msg_id = id.to_owned();
        }
        if let Some(model) = chunk.get("model").and_then(Value::as_str)
            && !model.is_empty()
        {
            self.model = model.to_owned();
        }

        let mut out = Vec::new();
        if !self.started {
            self.started = true;
            out.push(format_anthropic_sse(
                "message_start",
                json!({
                    "type": "message_start",
                    "message": {
                        "id": self.msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": self.model,
                        "content": [],
                        "usage": {
                            "input_tokens": self.usage.input_tokens,
                            "output_tokens": 0,
                        }
                    }
                }),
            ));
        }

        let Some(choice) = chunk.pointer("/choices/0") else {
            return out;
        };
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            self.finish_reason = Some(reason.to_owned());
        }
        let Some(delta) = choice.get("delta") else {
            return out;
        };

        if let Some(text) = delta.get("content").and_then(Value::as_str)
            && !text.is_empty()
        {
            let idx = *self.text_block_open.get_or_insert_with(|| {
                let idx = self.next_block_index;
                self.next_block_index += 1;
                out.push(format_anthropic_sse(
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": { "type": "text", "text": "" }
                    }),
                ));
                idx
            });
            out.push(format_anthropic_sse(
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": { "type": "text_delta", "text": text }
                }),
            ));
        }

        if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
            if let Some(text_idx) = self.text_block_open.take() {
                out.push(format_anthropic_sse(
                    "content_block_stop",
                    json!({"type": "content_block_stop", "index": text_idx}),
                ));
            }
            for tc in tool_calls {
                let tc_idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let block_idx = match self.tool_blocks.get(&tc_idx).copied() {
                    Some(existing) => existing,
                    None => {
                        let idx = self.next_block_index;
                        self.next_block_index += 1;
                        self.tool_blocks.insert(tc_idx, idx);
                        self.open_tool_blocks.push(idx);
                        let id = tc.get("id").and_then(Value::as_str).unwrap_or("call_0");
                        let name = tc
                            .pointer("/function/name")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        out.push(format_anthropic_sse(
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": id,
                                    "name": name,
                                    "input": {}
                                }
                            }),
                        ));
                        idx
                    }
                };
                if let Some(args) = tc.pointer("/function/arguments").and_then(Value::as_str)
                    && !args.is_empty()
                {
                    out.push(format_anthropic_sse(
                        "content_block_delta",
                        json!({
                            "type": "content_block_delta",
                            "index": block_idx,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": args
                            }
                        }),
                    ));
                }
            }
        }

        out
    }

    pub fn finish(&mut self) -> Vec<String> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;
        let mut out = Vec::new();
        if !self.started {
            self.started = true;
            out.push(format_anthropic_sse(
                "message_start",
                json!({
                    "type": "message_start",
                    "message": {
                        "id": self.msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": self.model,
                        "content": []
                    }
                }),
            ));
        }
        if let Some(text_idx) = self.text_block_open.take() {
            out.push(format_anthropic_sse(
                "content_block_stop",
                json!({"type": "content_block_stop", "index": text_idx}),
            ));
        }
        for block_idx in self.open_tool_blocks.drain(..) {
            out.push(format_anthropic_sse(
                "content_block_stop",
                json!({"type": "content_block_stop", "index": block_idx}),
            ));
        }
        let stop_reason = map_openai_finish_reason(self.finish_reason.as_deref().unwrap_or("stop"));
        let mut usage_obj = json!({
            "input_tokens": self.usage.input_tokens,
            "output_tokens": self.usage.output_tokens,
        });
        if self.usage.cached_tokens > 0 {
            usage_obj["cache_read_input_tokens"] = json!(self.usage.cached_tokens);
        }
        out.push(format_anthropic_sse(
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": stop_reason },
                "usage": usage_obj,
            }),
        ));
        out.push(format_anthropic_sse(
            "message_stop",
            json!({"type": "message_stop"}),
        ));
        out
    }
}

fn format_anthropic_sse(event: &str, data: Value) -> String {
    format!("event: {event}\ndata: {data}\n\n")
}

fn format_responses_sse(event: &str, data: Value) -> String {
    format!("event: {event}\ndata: {data}\n\n")
}

#[derive(Default)]
struct StreamToolCallAcc {
    item_id: String,
    call_id: String,
    name: String,
    arguments: String,
    output_index: usize,
}

/// Stateful line-by-line SSE translator converting OpenAI Chat Completions SSE
/// chunks into OpenAI Responses API SSE events (`response.created`,
/// `response.output_text.delta`, `response.function_call_arguments.delta`,
/// `response.completed`).
pub struct ChatToResponsesSseTranslator {
    response_id: String,
    model: String,
    created_emitted: bool,
    message_item_id: String,
    message_output_index: Option<usize>,
    next_output_index: usize,
    text_accum: String,
    tool_calls: BTreeMap<usize, StreamToolCallAcc>,
    usage: TokenUsage,
    finished: bool,
}

impl Default for ChatToResponsesSseTranslator {
    fn default() -> Self {
        Self::new()
    }
}

impl ChatToResponsesSseTranslator {
    pub fn new() -> Self {
        Self {
            response_id: "resp_stream".into(),
            model: String::new(),
            created_emitted: false,
            message_item_id: "msg_stream_0".into(),
            message_output_index: None,
            next_output_index: 0,
            text_accum: String::new(),
            tool_calls: BTreeMap::new(),
            usage: TokenUsage::default(),
            finished: false,
        }
    }

    pub fn observed_usage(&self) -> TokenUsage {
        self.usage
    }

    pub fn feed_line(&mut self, raw_line: &str) -> Vec<String> {
        let line = raw_line.trim_end_matches(['\r', '\n']);
        let Some(raw_data) = line.strip_prefix("data:") else {
            return Vec::new();
        };
        let raw_data = raw_data.trim();
        if raw_data == "[DONE]" {
            return self.finish();
        }
        let Ok(chunk) = serde_json::from_str::<Value>(raw_data) else {
            return Vec::new();
        };
        if let Some(u) = extract_usage_from_json(&chunk) {
            self.usage.merge_max(u);
        }
        if let Some(id) = chunk.get("id").and_then(Value::as_str)
            && !id.is_empty()
        {
            self.response_id = format!("resp_{id}");
        }
        if let Some(model) = chunk.get("model").and_then(Value::as_str)
            && !model.is_empty()
        {
            self.model = model.to_owned();
        }

        let mut out = Vec::new();
        if !self.created_emitted {
            self.created_emitted = true;
            out.push(format_responses_sse(
                "response.created",
                json!({
                    "type": "response.created",
                    "response": {
                        "id": self.response_id,
                        "object": "response",
                        "status": "in_progress",
                        "model": self.model,
                        "output": []
                    }
                }),
            ));
        }

        let Some(choice) = chunk.pointer("/choices/0") else {
            return out;
        };
        let delta = choice.get("delta");

        if let Some(text) = delta.and_then(|d| d.get("content")).and_then(Value::as_str)
            && !text.is_empty()
        {
            let output_index = match self.message_output_index {
                Some(idx) => idx,
                None => {
                    let idx = self.next_output_index;
                    self.next_output_index += 1;
                    self.message_output_index = Some(idx);
                    out.push(format_responses_sse(
                        "response.output_item.added",
                        json!({
                            "type": "response.output_item.added",
                            "output_index": idx,
                            "item": {
                                "id": self.message_item_id,
                                "type": "message",
                                "status": "in_progress",
                                "role": "assistant",
                                "content": []
                            }
                        }),
                    ));
                    out.push(format_responses_sse(
                        "response.content_part.added",
                        json!({
                            "type": "response.content_part.added",
                            "item_id": self.message_item_id,
                            "output_index": idx,
                            "content_index": 0,
                            "part": { "type": "output_text", "text": "" }
                        }),
                    ));
                    idx
                }
            };
            self.text_accum.push_str(text);
            out.push(format_responses_sse(
                "response.output_text.delta",
                json!({
                    "type": "response.output_text.delta",
                    "item_id": self.message_item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "delta": text
                }),
            ));
        }

        if let Some(tcs) = delta
            .and_then(|d| d.get("tool_calls"))
            .and_then(Value::as_array)
        {
            for tc in tcs {
                let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let is_new = !self.tool_calls.contains_key(&idx);
                if is_new {
                    let out_idx = self.next_output_index;
                    self.next_output_index += 1;
                    let call_id = tc
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .unwrap_or_else(|| format!("call_{idx}"));
                    let name = tc
                        .pointer("/function/name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let item_id = format!("fc_{idx}");
                    out.push(format_responses_sse(
                        "response.output_item.added",
                        json!({
                            "type": "response.output_item.added",
                            "output_index": out_idx,
                            "item": {
                                "id": item_id,
                                "type": "function_call",
                                "status": "in_progress",
                                "call_id": call_id,
                                "name": name,
                                "arguments": ""
                            }
                        }),
                    ));
                    self.tool_calls.insert(
                        idx,
                        StreamToolCallAcc {
                            item_id,
                            call_id,
                            name,
                            arguments: String::new(),
                            output_index: out_idx,
                        },
                    );
                }
                if let Some(acc) = self.tool_calls.get_mut(&idx)
                    && let Some(args) = tc.pointer("/function/arguments").and_then(Value::as_str)
                    && !args.is_empty()
                {
                    acc.arguments.push_str(args);
                    out.push(format_responses_sse(
                        "response.function_call_arguments.delta",
                        json!({
                            "type": "response.function_call_arguments.delta",
                            "item_id": acc.item_id,
                            "output_index": acc.output_index,
                            "delta": args
                        }),
                    ));
                }
            }
        }

        out
    }

    pub fn finish(&mut self) -> Vec<String> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;
        let mut out = Vec::new();
        if !self.created_emitted {
            self.created_emitted = true;
            out.push(format_responses_sse(
                "response.created",
                json!({
                    "type": "response.created",
                    "response": {
                        "id": self.response_id,
                        "object": "response",
                        "status": "in_progress",
                        "model": self.model,
                        "output": []
                    }
                }),
            ));
        }

        let mut output_items: Vec<Value> = Vec::new();
        if let Some(msg_idx) = self.message_output_index {
            out.push(format_responses_sse(
                "response.output_text.done",
                json!({
                    "type": "response.output_text.done",
                    "item_id": self.message_item_id,
                    "output_index": msg_idx,
                    "content_index": 0,
                    "text": self.text_accum
                }),
            ));
            output_items.push(json!({
                "id": self.message_item_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": self.text_accum }]
            }));
        }

        for acc in self.tool_calls.values() {
            out.push(format_responses_sse(
                "response.function_call_arguments.done",
                json!({
                    "type": "response.function_call_arguments.done",
                    "item_id": acc.item_id,
                    "output_index": acc.output_index,
                    "arguments": acc.arguments
                }),
            ));
            output_items.push(json!({
                "id": acc.item_id,
                "type": "function_call",
                "status": "completed",
                "call_id": acc.call_id,
                "name": acc.name,
                "arguments": acc.arguments
            }));
        }

        out.push(format_responses_sse(
            "response.completed",
            json!({
                "type": "response.completed",
                "response": {
                    "id": self.response_id,
                    "object": "response",
                    "status": "completed",
                    "model": self.model,
                    "output": output_items,
                    "usage": {
                        "input_tokens": self.usage.input_tokens,
                        "output_tokens": self.usage.output_tokens,
                        "total_tokens": self.usage.total_tokens(),
                        "input_tokens_details": {
                            "cached_tokens": self.usage.cached_tokens
                        }
                    }
                }
            }),
        ));
        out
    }
}

/// Unified SSE translator handling same-dialect passthrough and bidirectional
/// OpenAI Chat / Responses <-> Anthropic Messages streaming. Fails closed on
/// any unsupported cross-dialect streaming pair.
enum StreamAdapter {
    Passthrough {
        usage: TokenUsage,
    },
    AnthropicToOpenAi(AnthropicToOpenAiSseTranslator),
    OpenAiToAnthropic(OpenAiToAnthropicSseTranslator),
    ChatToResponses(ChatToResponsesSseTranslator),
    AnthropicToResponses {
        anthropic_to_chat: AnthropicToOpenAiSseTranslator,
        chat_to_responses: ChatToResponsesSseTranslator,
    },
}

impl StreamAdapter {
    fn new(client: ProxyDialect, upstream: ProxyDialect) -> Result<Self, ProxyError> {
        match (client, upstream) {
            (a, b) if a == b => Ok(Self::Passthrough {
                usage: TokenUsage::default(),
            }),
            (ProxyDialect::OpenAiChat, ProxyDialect::AnthropicMessages) => Ok(
                Self::AnthropicToOpenAi(AnthropicToOpenAiSseTranslator::new()),
            ),
            (ProxyDialect::AnthropicMessages, ProxyDialect::OpenAiChat) => Ok(
                Self::OpenAiToAnthropic(OpenAiToAnthropicSseTranslator::new()),
            ),
            (ProxyDialect::OpenAiResponses, ProxyDialect::OpenAiChat) => {
                Ok(Self::ChatToResponses(ChatToResponsesSseTranslator::new()))
            }
            (ProxyDialect::OpenAiResponses, ProxyDialect::AnthropicMessages) => {
                Ok(Self::AnthropicToResponses {
                    anthropic_to_chat: AnthropicToOpenAiSseTranslator::new(),
                    chat_to_responses: ChatToResponsesSseTranslator::new(),
                })
            }
            _ => Err(ProxyError::Translation(format!(
                "unsupported streaming dialect translation: {upstream:?} -> {client:?}"
            ))),
        }
    }

    fn feed_line(&mut self, line: &str) -> Vec<String> {
        match self {
            Self::Passthrough { usage } => {
                if let Some(raw_data) = line.trim_end_matches(['\r', '\n']).strip_prefix("data:")
                    && let Ok(val) = serde_json::from_str::<Value>(raw_data.trim())
                    && let Some(u) = extract_usage_from_json(&val)
                {
                    usage.merge_max(u);
                }
                vec![line.to_owned()]
            }
            Self::AnthropicToOpenAi(t) => t.feed_line(line),
            Self::OpenAiToAnthropic(t) => t.feed_line(line),
            Self::ChatToResponses(t) => t.feed_line(line),
            Self::AnthropicToResponses {
                anthropic_to_chat,
                chat_to_responses,
            } => {
                let mut out = Vec::new();
                for chat_chunk in anthropic_to_chat.feed_line(line) {
                    for subline in chat_chunk.split_inclusive('\n') {
                        out.extend(chat_to_responses.feed_line(subline));
                    }
                }
                out
            }
        }
    }

    fn finish(&mut self) -> Vec<String> {
        match self {
            Self::Passthrough { .. } => Vec::new(),
            Self::AnthropicToOpenAi(t) => t.finish(),
            Self::OpenAiToAnthropic(t) => t.finish(),
            Self::ChatToResponses(t) => t.finish(),
            Self::AnthropicToResponses {
                anthropic_to_chat,
                chat_to_responses,
            } => {
                let mut out = Vec::new();
                for chat_chunk in anthropic_to_chat.finish() {
                    for subline in chat_chunk.split_inclusive('\n') {
                        out.extend(chat_to_responses.feed_line(subline));
                    }
                }
                out.extend(chat_to_responses.finish());
                out
            }
        }
    }

    fn observed_usage(&self) -> TokenUsage {
        match self {
            Self::Passthrough { usage } => *usage,
            Self::AnthropicToOpenAi(t) => t.observed_usage(),
            Self::OpenAiToAnthropic(t) => t.observed_usage(),
            Self::ChatToResponses(t) => t.observed_usage(),
            Self::AnthropicToResponses {
                anthropic_to_chat,
                chat_to_responses,
            } => {
                let mut u = anthropic_to_chat.observed_usage();
                u.merge_max(chat_to_responses.observed_usage());
                u
            }
        }
    }
}

// ============================================================================
// Instant Killswitch & Loopback CliModelProxy Server
// ============================================================================

/// Shared instant killswitch signal capable of aborting all in-flight proxy streams.
#[derive(Clone)]
pub struct ProxyKillswitch {
    triggered: Arc<AtomicBool>,
    tx: watch::Sender<bool>,
}

impl Default for ProxyKillswitch {
    fn default() -> Self {
        Self::new()
    }
}

impl ProxyKillswitch {
    pub fn new() -> Self {
        let (tx, _) = watch::channel(false);
        Self {
            triggered: Arc::new(AtomicBool::new(false)),
            tx,
        }
    }

    /// Fires the killswitch, immediately signalling every listener and active stream to abort.
    pub fn trigger(&self) {
        self.triggered.store(true, Ordering::Release);
        let _ = self.tx.send(true);
    }

    pub fn is_triggered(&self) -> bool {
        self.triggered.load(Ordering::Acquire)
    }

    pub fn subscribe(&self) -> watch::Receiver<bool> {
        self.tx.subscribe()
    }
}

/// Upstream target configuration for [`CliModelProxy`].
#[derive(Clone)]
pub struct ProxyUpstreamConfig {
    pub base_url: String,
    pub dialect: ProxyDialect,
    pub api_key: Option<String>,
    pub model_override: Option<String>,
    pub anthropic_version: String,
    pub request_timeout: Duration,
    pub extra_headers: BTreeMap<String, String>,
}

impl ProxyUpstreamConfig {
    pub fn new(base_url: impl Into<String>, dialect: ProxyDialect) -> Self {
        Self {
            base_url: base_url.into(),
            dialect,
            api_key: None,
            model_override: None,
            anthropic_version: "2023-06-01".into(),
            request_timeout: Duration::from_secs(180),
            extra_headers: BTreeMap::new(),
        }
    }

    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    pub fn with_model_override(mut self, model: impl Into<String>) -> Self {
        self.model_override = Some(model.into());
        self
    }
}

impl fmt::Debug for ProxyUpstreamConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProxyUpstreamConfig")
            .field("base_url", &self.base_url)
            .field("dialect", &self.dialect)
            .field("has_api_key", &self.api_key.is_some())
            .field("model_override", &self.model_override)
            .finish()
    }
}

/// Loopback `127.0.0.1:0` HTTP/1.1 reverse proxy supervising external CLI model traffic.
pub struct CliModelProxy {
    addr: SocketAddr,
    token: EphemeralToken,
    killswitch: ProxyKillswitch,
    budget: Arc<BudgetGuard>,
    audit: Arc<AuditTee>,
    server_task: Option<JoinHandle<()>>,
}

struct ProxyShared {
    token: EphemeralToken,
    upstream: ProxyUpstreamConfig,
    client: reqwest::Client,
    budget: Arc<BudgetGuard>,
    audit: Arc<AuditTee>,
    killswitch: ProxyKillswitch,
}

impl CliModelProxy {
    /// Starts a loopback `127.0.0.1:0` model proxy with default budget and audit tee.
    pub async fn start(
        upstream: ProxyUpstreamConfig,
        budget: Arc<BudgetGuard>,
        killswitch: ProxyKillswitch,
    ) -> Result<Self, ProxyError> {
        let mut secrets = Vec::new();
        if let Some(k) = &upstream.api_key {
            secrets.push(k.clone());
        }
        let audit = Arc::new(AuditTee::new(512, secrets));
        Self::start_with_audit(upstream, budget, audit, killswitch).await
    }

    /// Starts a loopback `127.0.0.1:0` model proxy with an explicit [`AuditTee`].
    pub async fn start_with_audit(
        upstream: ProxyUpstreamConfig,
        budget: Arc<BudgetGuard>,
        audit: Arc<AuditTee>,
        killswitch: ProxyKillswitch,
    ) -> Result<Self, ProxyError> {
        if killswitch.is_triggered() {
            return Err(ProxyError::Killed);
        }
        if upstream.base_url.trim().is_empty() {
            return Err(ProxyError::Config(
                "upstream base_url must not be empty".into(),
            ));
        }
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(upstream.request_timeout)
            .build()
            .map_err(|e| ProxyError::Config(format!("failed to build HTTP client: {e}")))?;

        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
            .await
            .map_err(|e| ProxyError::Io(format!("bind 127.0.0.1:0 failed: {e}")))?;
        let addr = listener
            .local_addr()
            .map_err(|e| ProxyError::Io(format!("local_addr failed: {e}")))?;

        let token = EphemeralToken::generate();
        let shared = Arc::new(ProxyShared {
            token: token.clone(),
            upstream,
            client,
            budget: budget.clone(),
            audit: audit.clone(),
            killswitch: killswitch.clone(),
        });

        let mut kill_rx = killswitch.subscribe();
        let server_task = tokio::spawn(async move {
            let mut active: JoinSet<()> = JoinSet::new();
            loop {
                tokio::select! {
                    biased;
                    _ = wait_for_kill(&mut kill_rx) => {
                        active.abort_all();
                        while active.join_next().await.is_some() {}
                        break;
                    }
                    Some(_) = active.join_next(), if !active.is_empty() => {}
                    accepted = listener.accept() => {
                        let Ok((stream, _peer)) = accepted else {
                            break;
                        };
                        let state = shared.clone();
                        active.spawn(async move {
                            handle_connection(stream, state).await;
                        });
                    }
                }
            }
        });

        Ok(Self {
            addr,
            token,
            killswitch,
            budget,
            audit,
            server_task: Some(server_task),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Base URL without `/v1` suffix (`http://127.0.0.1:<port>`).
    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// OpenAI-compatible base URL (`http://127.0.0.1:<port>/v1`).
    pub fn openai_base_url(&self) -> String {
        format!("http://{}/v1", self.addr)
    }

    /// Anthropic-compatible base URL (`http://127.0.0.1:<port>`).
    pub fn anthropic_base_url(&self) -> String {
        self.base_url()
    }

    /// Ephemeral 64-hex bearer token required by this proxy instance.
    pub fn bearer_token(&self) -> &str {
        self.token.as_str()
    }

    /// Standard environment overrides injecting loopback base URLs, ephemeral token, and `NO_PROXY`.
    pub fn env_overrides(&self) -> BTreeMap<String, String> {
        let mut env = BTreeMap::new();
        env.insert("OPENAI_BASE_URL".into(), self.openai_base_url());
        env.insert("OPENAI_API_KEY".into(), self.bearer_token().to_owned());
        env.insert("ANTHROPIC_BASE_URL".into(), self.anthropic_base_url());
        env.insert("ANTHROPIC_API_KEY".into(), self.bearer_token().to_owned());
        env.insert("NO_PROXY".into(), "127.0.0.1,localhost".into());
        env.insert("no_proxy".into(), "127.0.0.1,localhost".into());
        env
    }

    pub fn budget(&self) -> &Arc<BudgetGuard> {
        &self.budget
    }

    pub fn audit(&self) -> &Arc<AuditTee> {
        &self.audit
    }

    pub fn killswitch(&self) -> &ProxyKillswitch {
        &self.killswitch
    }

    /// Triggers the killswitch and awaits immediate teardown of all in-flight streams.
    pub async fn shutdown(mut self) {
        self.killswitch.trigger();
        if let Some(handle) = self.server_task.take() {
            let _ = handle.await;
        }
    }
}

impl Drop for CliModelProxy {
    fn drop(&mut self) {
        self.killswitch.trigger();
        if let Some(handle) = self.server_task.take() {
            handle.abort();
        }
    }
}

async fn wait_for_kill(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
}

// ============================================================================
// HTTP/1.1 Loopback Request Handling & Streaming Bridge
// ============================================================================

struct ParsedRequestHead {
    method: String,
    target: String,
    content_length: Option<usize>,
    chunked: bool,
    expect_continue: bool,
    anthropic_version: Option<String>,
    anthropic_beta: Option<String>,
    authenticated: bool,
}

async fn handle_connection(stream: TcpStream, shared: Arc<ProxyShared>) {
    let mut reader = BufReader::with_capacity(16 * 1024, stream);
    let head = match read_request_head(&mut reader, &shared.token).await {
        Ok(h) => h,
        Err((status, code, msg)) => {
            let _ = write_json_error(reader.get_mut(), status, code, msg).await;
            return;
        }
    };

    if head.method == "GET" && head.target == "/health" {
        let body = serde_json::to_vec(&json!({
            "status": if shared.killswitch.is_triggered() { "stopping" } else { "ok" },
            "budget": shared.budget.snapshot(),
        }))
        .unwrap_or_else(|_| b"{}".to_vec());
        let _ = write_json_response(reader.get_mut(), 200, &body).await;
        return;
    }

    if !head.authenticated {
        let _ = write_json_error(
            reader.get_mut(),
            401,
            "unauthorized",
            "missing or invalid loopback proxy bearer token",
        )
        .await;
        return;
    }

    if head.method != "POST" {
        let _ = write_json_error(
            reader.get_mut(),
            405,
            "method_not_allowed",
            "only POST is supported on model endpoints",
        )
        .await;
        return;
    }

    let (client_dialect, is_compaction, beta_query) = match classify_route(&head.target) {
        Some(route) => route,
        None => {
            let _ = write_json_error(
                reader.get_mut(),
                404,
                "not_found",
                "unsupported loopback proxy endpoint",
            )
            .await;
            return;
        }
    };

    let raw_body = match read_request_body(&mut reader, &head).await {
        Ok(b) => b,
        Err((status, code, msg)) => {
            let _ = write_json_error(reader.get_mut(), status, code, msg).await;
            return;
        }
    };

    let payload: Value = match serde_json::from_slice::<Value>(&raw_body) {
        Ok(v) if v.is_object() => v,
        _ => {
            let _ = write_json_error(
                reader.get_mut(),
                400,
                "invalid_json",
                "request body must be a valid JSON object",
            )
            .await;
            return;
        }
    };

    if shared.killswitch.is_triggered() {
        shared.audit.record(
            "model_interrupted",
            &head.target,
            Some(503),
            &json!({"reason": "killswitch"}),
        );
        let _ = write_json_error(
            reader.get_mut(),
            503,
            "killswitch_active",
            "proxy killswitch triggered",
        )
        .await;
        return;
    }

    if let Err(err) = shared.budget.check_and_admit(&head.target, &payload) {
        shared.audit.record(
            "model_budget_rejected",
            &head.target,
            Some(429),
            &json!({"error": err.to_string()}),
        );
        let _ = write_json_error(reader.get_mut(), 429, "budget_exceeded", &err.to_string()).await;
        return;
    }

    shared
        .audit
        .record("model_request", &head.target, None, &payload);

    let wants_stream = payload
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let upstream_dialect = shared.upstream.dialect;
    let target_model = shared.upstream.model_override.as_deref();
    let (upstream_url, translated_body) = match prepare_upstream_request(
        &shared.upstream.base_url,
        client_dialect,
        upstream_dialect,
        &head.target,
        is_compaction,
        beta_query,
        payload,
        target_model,
    ) {
        Ok(pair) => pair,
        Err(err) => {
            shared.audit.record(
                "model_error",
                &head.target,
                Some(400),
                &json!({"error": err.to_string()}),
            );
            let _ = write_json_error(reader.get_mut(), 400, "translation_error", &err.to_string())
                .await;
            return;
        }
    };

    let mut req = shared
        .client
        .post(&upstream_url)
        .header("content-type", "application/json")
        .header("accept-encoding", "identity")
        .header(
            "accept",
            if wants_stream {
                "text/event-stream"
            } else {
                "application/json"
            },
        );

    match upstream_dialect {
        ProxyDialect::AnthropicMessages => {
            req = req.header(
                "anthropic-version",
                head.anthropic_version
                    .as_deref()
                    .unwrap_or(shared.upstream.anthropic_version.as_str()),
            );
            if let Some(beta) = &head.anthropic_beta {
                req = req.header("anthropic-beta", beta.as_str());
            }
            if let Some(key) = &shared.upstream.api_key {
                req = req.header("x-api-key", key.as_str());
            }
        }
        ProxyDialect::OpenAiChat | ProxyDialect::OpenAiResponses => {
            if let Some(key) = &shared.upstream.api_key {
                req = req.header("authorization", format!("Bearer {key}"));
            }
        }
    }
    for (k, v) in &shared.upstream.extra_headers {
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(v),
        ) {
            req = req.header(name, val);
        }
    }

    let mut kill_rx = shared.killswitch.subscribe();
    let upstream_resp = tokio::select! {
        biased;
        _ = wait_for_kill(&mut kill_rx) => {
            shared.audit.record("model_interrupted", &head.target, Some(503), &json!({"stage": "connect"}));
            return;
        }
        res = req.body(translated_body).send() => match res {
            Ok(resp) => resp,
            Err(err) => {
                let status = if err.is_timeout() { 504 } else { 502 };
                shared.audit.record("model_error", &head.target, Some(status), &json!({"error": err.to_string()}));
                let _ = write_json_error(reader.get_mut(), status, "upstream_error", "upstream model request failed").await;
                return;
            }
        }
    };

    let status_u16 = upstream_resp.status().as_u16();
    let upstream_is_sse = upstream_resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));

    if status_u16 >= 400 || !upstream_is_sse {
        let mut resp_bytes = Vec::new();
        let mut stream = upstream_resp.bytes_stream();
        loop {
            tokio::select! {
                biased;
                _ = wait_for_kill(&mut kill_rx) => {
                    shared.audit.record("model_interrupted", &head.target, Some(503), &json!({"stage": "body"}));
                    return;
                }
                next_chunk = stream.next() => match next_chunk {
                    Some(Ok(chunk)) => {
                        if resp_bytes.len().saturating_add(chunk.len()) > MAX_RESPONSE_BYTES {
                            let _ = write_json_error(reader.get_mut(), 502, "response_too_large", "upstream response exceeded 50 MiB limit").await;
                            return;
                        }
                        resp_bytes.extend_from_slice(&chunk);
                    }
                    Some(Err(_)) => {
                        let _ = write_json_error(reader.get_mut(), 502, "upstream_error", "upstream stream read failed").await;
                        return;
                    }
                    None => break,
                }
            }
        }

        if status_u16 >= 400 {
            let err_val = serde_json::from_slice::<Value>(&resp_bytes).unwrap_or_else(
                |_| json!({"raw": String::from_utf8_lossy(&resp_bytes).to_string()}),
            );
            shared
                .audit
                .record("model_error", &head.target, Some(status_u16), &err_val);
            let _ = write_json_response(reader.get_mut(), status_u16, &resp_bytes).await;
            return;
        }

        let parsed_resp: Value = match serde_json::from_slice(&resp_bytes) {
            Ok(v) => v,
            Err(_) => {
                let _ = write_json_error(
                    reader.get_mut(),
                    502,
                    "invalid_upstream_json",
                    "upstream returned invalid JSON",
                )
                .await;
                return;
            }
        };

        let usage = extract_usage_from_json(&parsed_resp).unwrap_or_default();
        shared.budget.record_completion(usage, is_compaction);
        shared.audit.record(
            "model_response",
            &head.target,
            Some(status_u16),
            &parsed_resp,
        );

        let final_bytes =
            match translate_upstream_response(client_dialect, upstream_dialect, &parsed_resp) {
                Ok(v) => serde_json::to_vec(&v).unwrap_or(resp_bytes),
                Err(err) => {
                    let _ = write_json_error(
                        reader.get_mut(),
                        502,
                        "translation_error",
                        &err.to_string(),
                    )
                    .await;
                    return;
                }
            };
        let _ = write_json_response(reader.get_mut(), status_u16, &final_bytes).await;
        return;
    }

    // Streaming SSE bridge with strict 4 MiB line cap & instant killswitch abort.
    // Fail closed BEFORE writing 200 OK headers if cross-dialect streaming is unsupported.
    let mut adapter = match StreamAdapter::new(client_dialect, upstream_dialect) {
        Ok(a) => a,
        Err(err) => {
            let _ = write_json_error(
                reader.get_mut(),
                501,
                "unsupported_stream_translation",
                &err.to_string(),
            )
            .await;
            return;
        }
    };

    let client_sock = reader.get_mut();
    let header_str = format!(
        "HTTP/1.1 {status_u16} OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
    );
    if client_sock.write_all(header_str.as_bytes()).await.is_err() {
        return;
    }

    let mut line_buf: Vec<u8> = Vec::new();
    let mut stream = upstream_resp.bytes_stream();

    loop {
        tokio::select! {
            biased;
            _ = wait_for_kill(&mut kill_rx) => {
                shared.audit.record("model_interrupted", &head.target, Some(status_u16), &json!({"stage": "sse"}));
                return;
            }
            next_chunk = stream.next() => match next_chunk {
                Some(Ok(chunk)) => {
                    for &b in chunk.iter() {
                        if line_buf.len() >= MAX_SSE_LINE_BYTES {
                            shared.audit.record("model_error", &head.target, Some(502), &json!({"error": "sse_line_limit_exceeded"}));
                            return;
                        }
                        line_buf.push(b);
                        if b == b'\n' {
                            let line_str = String::from_utf8_lossy(&line_buf).into_owned();
                            line_buf.clear();
                            for frame in adapter.feed_line(&line_str) {
                                if client_sock.write_all(frame.as_bytes()).await.is_err() {
                                    return;
                                }
                            }
                            if client_sock.flush().await.is_err() {
                                return;
                            }
                        }
                    }
                }
                Some(Err(err)) => {
                    shared.audit.record("model_error", &head.target, Some(502), &json!({"error": err.to_string()}));
                    return;
                }
                None => break,
            }
        }
    }

    if !line_buf.is_empty() {
        let trailing = String::from_utf8_lossy(&line_buf).into_owned();
        for frame in adapter.feed_line(&trailing) {
            let _ = client_sock.write_all(frame.as_bytes()).await;
        }
    }
    for tail in adapter.finish() {
        let _ = client_sock.write_all(tail.as_bytes()).await;
    }
    let _ = client_sock.flush().await;

    let usage = adapter.observed_usage();
    shared.budget.record_completion(usage, is_compaction);
    shared.audit.record(
        "model_response",
        &head.target,
        Some(status_u16),
        &json!({
            "stream": true,
            "usage": usage,
        }),
    );
}

fn classify_route(target: &str) -> Option<(ProxyDialect, bool, bool)> {
    match target {
        "/v1/chat/completions" => Some((ProxyDialect::OpenAiChat, false, false)),
        "/v1/responses" => Some((ProxyDialect::OpenAiResponses, false, false)),
        "/v1/responses/compact" => Some((ProxyDialect::OpenAiResponses, true, false)),
        "/v1/messages" => Some((ProxyDialect::AnthropicMessages, false, false)),
        "/v1/messages?beta=true" => Some((ProxyDialect::AnthropicMessages, false, true)),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_upstream_request(
    upstream_base: &str,
    client_dialect: ProxyDialect,
    upstream_dialect: ProxyDialect,
    raw_target: &str,
    is_compaction: bool,
    beta_query: bool,
    mut payload: Value,
    model_override: Option<&str>,
) -> Result<(String, Vec<u8>), ProxyError> {
    let base = upstream_base.trim_end_matches('/');

    let translated = match (client_dialect, upstream_dialect) {
        (a, b) if a == b => {
            if let Some(m) = model_override
                && let Some(obj) = payload.as_object_mut()
            {
                obj.insert("model".into(), Value::String(m.to_owned()));
            }
            payload
        }
        (ProxyDialect::OpenAiChat, ProxyDialect::AnthropicMessages) => {
            translate_openai_chat_to_anthropic_request(payload, model_override)?
        }
        (ProxyDialect::AnthropicMessages, ProxyDialect::OpenAiChat) => {
            translate_anthropic_to_openai_chat_request(&payload, model_override)?
        }
        (ProxyDialect::OpenAiResponses, ProxyDialect::OpenAiChat) => {
            translate_responses_to_openai_chat_request(&payload, model_override)?
        }
        (ProxyDialect::OpenAiResponses, ProxyDialect::AnthropicMessages) => {
            let as_chat = translate_responses_to_openai_chat_request(&payload, model_override)?;
            translate_openai_chat_to_anthropic_request(as_chat, model_override)?
        }
        _ => {
            return Err(ProxyError::Translation(format!(
                "unsupported wire translation {client_dialect:?} -> {upstream_dialect:?}"
            )));
        }
    };

    let url = match upstream_dialect {
        ProxyDialect::AnthropicMessages => {
            let path = if base.ends_with("/v1") {
                "/messages"
            } else {
                "/v1/messages"
            };
            if beta_query {
                format!("{base}{path}?beta=true")
            } else {
                format!("{base}{path}")
            }
        }
        ProxyDialect::OpenAiChat => {
            let path = if base.ends_with("/v1") {
                "/chat/completions"
            } else {
                "/v1/chat/completions"
            };
            format!("{base}{path}")
        }
        ProxyDialect::OpenAiResponses => {
            let suffix = if is_compaction || raw_target == "/v1/responses/compact" {
                "/responses/compact"
            } else {
                "/responses"
            };
            if base.ends_with("/v1") {
                format!("{base}{suffix}")
            } else {
                format!("{base}/v1{suffix}")
            }
        }
    };

    let body = serde_json::to_vec(&translated)
        .map_err(|e| ProxyError::Translation(format!("serialize upstream request: {e}")))?;
    Ok((url, body))
}

fn translate_upstream_response(
    client_dialect: ProxyDialect,
    upstream_dialect: ProxyDialect,
    upstream_json: &Value,
) -> Result<Value, ProxyError> {
    match (client_dialect, upstream_dialect) {
        (a, b) if a == b => Ok(upstream_json.clone()),
        (ProxyDialect::OpenAiChat, ProxyDialect::AnthropicMessages) => {
            translate_anthropic_to_openai_chat_response(upstream_json)
        }
        (ProxyDialect::AnthropicMessages, ProxyDialect::OpenAiChat) => {
            translate_openai_chat_to_anthropic_response(upstream_json)
        }
        (ProxyDialect::OpenAiResponses, ProxyDialect::OpenAiChat) => {
            translate_openai_chat_to_responses_response(upstream_json)
        }
        (ProxyDialect::OpenAiResponses, ProxyDialect::AnthropicMessages) => {
            let as_chat = translate_anthropic_to_openai_chat_response(upstream_json)?;
            translate_openai_chat_to_responses_response(&as_chat)
        }
        _ => Err(ProxyError::Translation(format!(
            "unsupported response translation {upstream_dialect:?} -> {client_dialect:?}"
        ))),
    }
}

async fn read_http_line(
    reader: &mut BufReader<TcpStream>,
    buf: &mut Vec<u8>,
    max_len: usize,
    too_large_status: u16,
) -> Result<String, (u16, &'static str, &'static str)> {
    buf.clear();
    let n = reader
        .take(max_len as u64 + 1)
        .read_until(b'\n', buf)
        .await
        .map_err(|_| (400, "bad_request", "failed reading HTTP line"))?;
    if n == 0 || buf.len() > max_len {
        return Err((
            too_large_status,
            "header_too_large",
            "HTTP header too large",
        ));
    }
    let stripped = buf
        .strip_suffix(b"\r\n")
        .or_else(|| buf.strip_suffix(b"\n"))
        .ok_or((400, "bad_request", "malformed HTTP line ending"))?;
    if stripped.iter().any(|&b| (b < 32 && b != b'\t') || b == 127) {
        return Err((400, "bad_request", "control byte in HTTP header"));
    }
    std::str::from_utf8(stripped)
        .map(str::to_owned)
        .map_err(|_| (400, "bad_request", "non-UTF8 HTTP header"))
}

async fn read_request_head(
    reader: &mut BufReader<TcpStream>,
    expected_token: &EphemeralToken,
) -> Result<ParsedRequestHead, (u16, &'static str, &'static str)> {
    let mut buf = Vec::new();
    let start_line = read_http_line(reader, &mut buf, MAX_HEADER_BYTES, 431).await?;
    let mut parts = start_line.split(' ');
    let method = parts
        .next()
        .ok_or((400, "bad_request", "missing HTTP method"))?
        .to_owned();
    let target = parts
        .next()
        .ok_or((400, "bad_request", "missing HTTP request target"))?
        .to_owned();
    let version = parts
        .next()
        .ok_or((400, "bad_request", "missing HTTP version"))?;
    if version != "HTTP/1.1" || parts.next().is_some() {
        return Err((400, "bad_request", "unsupported HTTP version"));
    }

    let mut remaining = MAX_HEADER_BYTES.saturating_sub(buf.len());
    let mut has_host = false;
    let mut authenticated = false;
    let mut auth_seen = false;
    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    let mut expect_continue = false;
    let mut is_json = false;
    let mut anthropic_version = None;
    let mut anthropic_beta = None;

    for count in 0..=MAX_HEADERS {
        let line = read_http_line(reader, &mut buf, remaining, 431).await?;
        remaining = remaining.saturating_sub(buf.len());
        if line.is_empty() {
            break;
        }
        if count == MAX_HEADERS {
            return Err((431, "too_many_headers", "header count exceeded"));
        }
        let (raw_name, raw_val) =
            line.split_once(':')
                .ok_or((400, "bad_request", "malformed header field"))?;
        let name = raw_name.trim().to_ascii_lowercase();
        let val = raw_val.trim();

        match name.as_str() {
            "host" => {
                if has_host || val.is_empty() {
                    return Err((400, "bad_request", "invalid Host header"));
                }
                has_host = true;
            }
            "authorization" => {
                if auth_seen {
                    return Err((401, "unauthorized", "duplicate auth header"));
                }
                auth_seen = true;
                if let Some((scheme, tok)) = val.split_once(' ')
                    && scheme.eq_ignore_ascii_case("bearer")
                    && expected_token.matches(tok.trim())
                {
                    authenticated = true;
                }
            }
            "x-api-key" => {
                if auth_seen {
                    return Err((401, "unauthorized", "duplicate auth header"));
                }
                auth_seen = true;
                if expected_token.matches(val) {
                    authenticated = true;
                }
            }
            "content-length" => {
                if content_length.is_some() || chunked || !val.bytes().all(|b| b.is_ascii_digit()) {
                    return Err((400, "bad_request", "invalid Content-Length"));
                }
                let n = val
                    .parse::<usize>()
                    .map_err(|_| (413, "payload_too_large", "Content-Length overflow"))?;
                if n > MAX_REQUEST_BYTES {
                    return Err((413, "payload_too_large", "request body exceeds 32 MiB"));
                }
                content_length = Some(n);
            }
            "transfer-encoding" => {
                if chunked || content_length.is_some() || !val.eq_ignore_ascii_case("chunked") {
                    return Err((400, "bad_request", "unsupported Transfer-Encoding"));
                }
                chunked = true;
            }
            "upgrade" => return Err((400, "bad_request", "HTTP upgrade rejected")),
            "connection"
                if val
                    .split(',')
                    .any(|tok| tok.trim().eq_ignore_ascii_case("upgrade")) =>
            {
                return Err((400, "bad_request", "connection upgrade rejected"));
            }
            "content-type" => {
                let media = val.split(';').next().unwrap_or("").trim();
                if media.eq_ignore_ascii_case("application/json") {
                    is_json = true;
                } else {
                    return Err((415, "unsupported_media_type", "expected application/json"));
                }
            }
            "content-encoding" if !val.eq_ignore_ascii_case("identity") => {
                return Err((
                    415,
                    "unsupported_media_type",
                    "compressed request bodies unsupported",
                ));
            }
            "expect" => {
                if expect_continue || !val.eq_ignore_ascii_case("100-continue") {
                    return Err((417, "expectation_failed", "unsupported Expect header"));
                }
                expect_continue = true;
            }
            "anthropic-version" => anthropic_version = Some(val.to_owned()),
            "anthropic-beta" => anthropic_beta = Some(val.to_owned()),
            _ => {}
        }
    }

    if !has_host {
        return Err((400, "bad_request", "missing Host header"));
    }
    if method == "POST" {
        if !chunked && content_length.is_none() {
            return Err((411, "length_required", "missing Content-Length or chunked"));
        }
        if !is_json {
            return Err((
                415,
                "unsupported_media_type",
                "missing application/json Content-Type",
            ));
        }
    }

    Ok(ParsedRequestHead {
        method,
        target,
        content_length,
        chunked,
        expect_continue,
        anthropic_version,
        anthropic_beta,
        authenticated,
    })
}

async fn read_request_body(
    reader: &mut BufReader<TcpStream>,
    head: &ParsedRequestHead,
) -> Result<Vec<u8>, (u16, &'static str, &'static str)> {
    if head.expect_continue {
        reader
            .get_mut()
            .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
            .await
            .map_err(|_| (400, "bad_request", "failed sending 100 Continue"))?;
    }

    if let Some(len) = head.content_length {
        if len > MAX_REQUEST_BYTES {
            return Err((413, "payload_too_large", "request body exceeds 32 MiB"));
        }
        let mut body = vec![0u8; len];
        reader
            .read_exact(&mut body)
            .await
            .map_err(|_| (400, "bad_request", "truncated request body"))?;
        if !reader.buffer().is_empty() {
            return Err((400, "bad_request", "pipelined trailing bytes rejected"));
        }
        return Ok(body);
    }

    if !head.chunked {
        return Err((411, "length_required", "missing Content-Length or chunked"));
    }

    // Chunked transfer decoding with strict trailer sanitization.
    let mut body = Vec::new();
    let mut line_buf = Vec::new();
    loop {
        let size_line = read_http_line(reader, &mut line_buf, MAX_CHUNK_LINE_BYTES, 400).await?;
        let hex = size_line.split(';').next().unwrap_or("").trim();
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err((400, "bad_request", "invalid chunk size"));
        }
        let chunk_len = usize::from_str_radix(hex, 16)
            .map_err(|_| (413, "payload_too_large", "chunk size overflow"))?;
        if chunk_len > MAX_REQUEST_BYTES.saturating_sub(body.len()) {
            return Err((413, "payload_too_large", "chunked body exceeds 32 MiB"));
        }
        if chunk_len == 0 {
            let mut rem = MAX_TRAILER_BYTES;
            loop {
                let trailer = read_http_line(reader, &mut line_buf, rem, 431).await?;
                if trailer.is_empty() {
                    break;
                }
                rem = rem.saturating_sub(line_buf.len());
                if let Some((name, _)) = trailer.split_once(':') {
                    match name.trim().to_ascii_lowercase().as_str() {
                        "content-length" | "transfer-encoding" | "host" | "authorization"
                        | "x-api-key" | "connection" | "upgrade" => {
                            return Err((400, "bad_request", "forbidden trailer header"));
                        }
                        _ => {}
                    }
                }
            }
            break;
        }
        let start = body.len();
        body.resize(start + chunk_len, 0);
        reader
            .read_exact(&mut body[start..])
            .await
            .map_err(|_| (400, "bad_request", "truncated chunk payload"))?;
        let crlf = read_http_line(reader, &mut line_buf, 2, 400).await?;
        if !crlf.is_empty() {
            return Err((400, "bad_request", "missing CRLF after chunk payload"));
        }
    }
    if !reader.buffer().is_empty() {
        return Err((400, "bad_request", "pipelined trailing bytes rejected"));
    }
    Ok(body)
}

async fn write_json_response(
    sock: &mut TcpStream,
    status: u16,
    body: &[u8],
) -> Result<(), std::io::Error> {
    let reason = reqwest::StatusCode::from_u16(status)
        .ok()
        .and_then(|s| s.canonical_reason())
        .unwrap_or("Status");
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    sock.write_all(head.as_bytes()).await?;
    sock.write_all(body).await?;
    sock.flush().await
}

async fn write_json_error(
    sock: &mut TcpStream,
    status: u16,
    code: &str,
    message: &str,
) -> Result<(), std::io::Error> {
    let body = serde_json::to_vec(&json!({
        "error": {
            "type": "proxy_error",
            "code": code,
            "message": message,
        }
    }))
    .unwrap_or_else(|_| b"{}".to_vec());
    write_json_response(sock, status, &body).await
}

// ============================================================================
// Deterministic Unit & Loopback Integration Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn ephemeral_token_is_64_hex_constant_time_and_redacted_in_debug() {
        let t1 = EphemeralToken::generate();
        let t2 = EphemeralToken::generate();
        assert_eq!(t1.as_str().len(), 64);
        assert!(t1.as_str().bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(t1.as_str(), t2.as_str());
        assert!(t1.matches(t1.as_str()));
        assert!(!t1.matches(t2.as_str()));
        let dbg = format!("{t1:?}");
        assert!(!dbg.contains(t1.as_str()));
        assert!(dbg.contains("[redacted]"));
    }

    #[test]
    fn openai_to_anthropic_request_translation_handles_tools_images_and_json_hint() {
        let input = json!({
            "model": "alias",
            "messages": [
                {"role": "system", "content": "Be exact."},
                {"role": "user", "content": [
                    {"type": "text", "text": "Inspect"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
                ]},
                {"role": "assistant", "content": "Calling tools.", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a.txt\",\"n\":9007199254740993}"}},
                    {"id": "c2", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"b.txt\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "alpha"},
                {"role": "tool", "tool_call_id": "c2", "content": "beta"}
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read",
                    "description": "Read file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
                }
            }],
            "tool_choice": "required",
            "parallel_tool_calls": false,
            "stop": ["DONE"],
            "response_format": {"type": "json_object"}
        });

        let out =
            translate_openai_chat_to_anthropic_request(input, Some("claude-sonnet-5-6")).unwrap();
        assert_eq!(out["model"], "claude-sonnet-5-6");
        assert!(out["system"].as_str().unwrap().contains("Be exact."));
        assert!(out["system"].as_str().unwrap().contains("valid JSON only"));
        assert_eq!(out["stop_sequences"], json!(["DONE"]));
        assert_eq!(
            out["tool_choice"],
            json!({"type": "any", "disable_parallel_tool_use": true})
        );
        assert_eq!(out["tools"][0]["input_schema"]["type"], "object");

        // User image block translated to Anthropic base64 source.
        assert_eq!(out["messages"][0]["content"][1]["type"], "image");
        assert_eq!(
            out["messages"][0]["content"][1]["source"]["media_type"],
            "image/png"
        );
        assert_eq!(out["messages"][0]["content"][1]["source"]["data"], "QUJD");

        // Assistant tool_calls translated with exact 64-bit integer preserved.
        assert_eq!(
            out["messages"][1]["content"][1]["input"]["n"],
            json!(9007199254740993u64)
        );

        // Consecutive tool results coalesced into ONE user message.
        assert_eq!(out["messages"].as_array().unwrap().len(), 3);
        assert_eq!(out["messages"][2]["role"], "user");
        assert_eq!(out["messages"][2]["content"].as_array().unwrap().len(), 2);
        assert_eq!(out["messages"][2]["content"][0]["tool_use_id"], "c1");
        assert_eq!(out["messages"][2]["content"][1]["tool_use_id"], "c2");

        // Trailing garbage in tool call JSON arguments MUST fail closed.
        let bad = json!({
            "messages": [{
                "role": "assistant",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{} trailing"}
                }]
            }]
        });
        assert!(translate_openai_chat_to_anthropic_request(bad, None).is_err());
    }

    #[test]
    fn bidirectional_sse_translators_preserve_streaming_tool_calls_and_cached_usage() {
        // 1. Anthropic SSE -> OpenAI Chat SSE
        let mut a2o = AnthropicToOpenAiSseTranslator::new();
        let anthropic_lines = [
            "event: message_start",
            r#"data: {"type":"message_start","message":{"id":"msg_1","model":"claude-sonnet-5-6","usage":{"input_tokens":120,"cache_read_input_tokens":80,"output_tokens":0}}}"#,
            "event: content_block_start",
            r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            "event: content_block_delta",
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Checking..."}}"#,
            "event: content_block_stop",
            r#"data: {"type":"content_block_stop","index":0}"#,
            "event: content_block_start",
            r#"data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"tu_1","name":"desktop_act","input":{}}}"#,
            "event: content_block_delta",
            r#"data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"x\":10"}}"#,
            "event: content_block_delta",
            r#"data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":",\"y\":20}"}}"#,
            "event: content_block_stop",
            r#"data: {"type":"content_block_stop","index":1}"#,
            "event: message_delta",
            r#"data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":35}}"#,
            "event: message_stop",
            r#"data: {"type":"message_stop"}"#,
        ];

        let mut openai_chunks = Vec::new();
        for l in anthropic_lines {
            openai_chunks.extend(a2o.feed_line(l));
        }
        assert_eq!(a2o.observed_usage().input_tokens, 120);
        assert_eq!(a2o.observed_usage().cached_tokens, 80);
        assert_eq!(a2o.observed_usage().output_tokens, 35);
        assert!(openai_chunks.last().unwrap().contains("[DONE]"));

        // Feed those translated OpenAI SSE chunks BACK through OpenAI -> Anthropic SSE!
        let mut o2a = OpenAiToAnthropicSseTranslator::new();
        let mut roundtrip_events = Vec::new();
        for chunk in &openai_chunks {
            for line in chunk.lines() {
                roundtrip_events.extend(o2a.feed_line(line));
            }
        }
        let joined = roundtrip_events.concat();
        assert!(joined.contains("event: message_start"));
        assert!(joined.contains("Checking..."));
        assert!(joined.contains("\"name\":\"desktop_act\""));
        assert!(joined.contains("\\\"x\\\":10"));
        assert!(joined.contains("\\\"y\\\":20"));
        assert!(joined.contains("\"stop_reason\":\"tool_use\""));
        assert!(joined.contains("event: message_stop"));
        assert_eq!(o2a.observed_usage().cached_tokens, 80);
    }

    #[test]
    fn recursive_secret_redaction_scrubs_nested_json_base64_urls_and_deep_nesting() {
        // 10,000-deep nested JSON string must never blow stack or leak inner secrets.
        let deep = format!(
            "{}{{\"password\":\"super-secret\",\"encrypted_content\":\"enc-val\"}}{}",
            "[".repeat(10_000),
            "]".repeat(10_000)
        );
        assert_eq!(redact_string(&deep, &[]), "[nested JSON omitted]");

        // Stringified JSON inside a field gets parsed and scrubbed recursively.
        let nested_payload = json!({
            "nested": r#"{"api_key":"sk-live-secret123","url":"https://user:pass@api.example.com/v1/chat?token=abc#frag","note":"Bearer my-secret-tok"}"#,
            "authorization": "Bearer top-secret",
            "blob": "A".repeat(2500),
            "img": "data:image/jpeg;base64,/9j/4AAQSkZJRg==",
            "explicit": "custom-secret-value-xyz"
        });
        let redacted = redact_json_value(&nested_payload, &["custom-secret-value-xyz".into()]);
        assert_eq!(redacted["authorization"], "[redacted]");
        assert_eq!(redacted["blob"], "[binary text omitted]");
        assert_eq!(redacted["img"], "[image omitted]");
        assert_eq!(redacted["explicit"], "[redacted]");

        let inner: Value = serde_json::from_str(redacted["nested"].as_str().unwrap()).unwrap();
        assert_eq!(inner["api_key"], "[redacted]");
        assert_eq!(inner["url"], "https://api.example.com/v1/chat");
        assert_eq!(inner["note"], "Bearer [redacted]");

        // Malformed JSON prefix falls back to plain-string redaction cleanly.
        let malformed = "{not json; known-secret Bearer tok-999 https://u:p@host.test/p?k=1#f";
        assert_eq!(
            redact_string(malformed, &["known-secret".into()]),
            "{not json; [redacted] Bearer [redacted] https://host.test/p"
        );
    }

    #[test]
    fn budget_guard_enforces_spend_token_and_request_ceilings_and_compactions() {
        let guard = BudgetGuard::new(BudgetConfig {
            max_requests: Some(3),
            max_total_tokens: Some(1_000),
            max_spend_micro_usd: Some(50),
            tariff: TariffRate {
                fresh_input_nano_usd: 100, // 0.1 uUSD / token
                cached_input_nano_usd: 10, // 0.01 uUSD / token
                output_nano_usd: 200,      // 0.2 uUSD / token
            },
        });

        guard.check_and_admit("/v1/responses", &json!({})).unwrap();
        guard.record_completion(
            TokenUsage {
                input_tokens: 300,
                cached_tokens: 200, // 100 fresh (10 uUSD) + 200 cached (2 uUSD)
                cache_creation_tokens: 0,
                output_tokens: 100, // 20 uUSD -> total 32 uUSD
            },
            false,
        );
        let snap1 = guard.snapshot();
        assert_eq!(snap1.spend_micro_usd, 32);
        assert_eq!(snap1.cached_tokens, 200);
        assert_eq!(snap1.compactions_completed, 0);

        // Second request (compaction) succeeds and pushes spend past 50 uUSD.
        guard
            .check_and_admit("/v1/responses/compact", &json!({}))
            .unwrap();
        guard.record_completion(
            TokenUsage {
                input_tokens: 200,
                cached_tokens: 0,
                cache_creation_tokens: 0,
                output_tokens: 0, // +20 uUSD -> 52 uUSD
            },
            true,
        );
        assert_eq!(guard.snapshot().compactions_completed, 1);
        assert_eq!(guard.snapshot().spend_micro_usd, 52);

        // Third request MUST be blocked pre-dispatch!
        let err = guard
            .check_and_admit("/v1/responses", &json!({}))
            .unwrap_err();
        assert!(matches!(err, ProxyError::BudgetExceeded(_)));
        assert_eq!(guard.snapshot().requests_rejected, 1);
    }

    #[tokio::test]
    async fn loopback_proxy_translates_anthropic_sse_enforces_auth_and_budget_and_aborts_on_killswitch()
     {
        // Spawn a local mock Anthropic server that supports both normal SSE and a stalling stream.
        let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();

        let mock_task = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = mock_listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    if req.contains("\"stall\"") {
                        let _ = sock
                            .write_all(
                                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\nevent: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_hang\",\"model\":\"claude\"}}\n\n",
                            )
                            .await;
                        let _ = sock.flush().await;
                        // Hold stream open for 30s unless proxy killswitch aborts us immediately.
                        tokio::time::sleep(Duration::from_secs(30)).await;
                        return;
                    }
                    let sse = concat!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                        "event: message_start\n",
                        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_live\",\"model\":\"claude-sonnet-5-6\",\"usage\":{\"input_tokens\":50,\"cache_read_input_tokens\":20}}}\n\n",
                        "event: content_block_start\n",
                        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                        "event: content_block_delta\n",
                        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello SkyStrike\"}}\n\n",
                        "event: content_block_stop\n",
                        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
                        "event: message_delta\n",
                        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":10}}\n\n",
                        "event: message_stop\n",
                        "data: {\"type\":\"message_stop\"}\n\n"
                    );
                    let _ = sock.write_all(sse.as_bytes()).await;
                    let _ = sock.flush().await;
                });
            }
        });

        let upstream = ProxyUpstreamConfig::new(
            format!("http://{mock_addr}"),
            ProxyDialect::AnthropicMessages,
        )
        .with_api_key("sk-ant-upstream-real-secret")
        .with_model_override("claude-sonnet-5-6");

        let budget = Arc::new(BudgetGuard::new(BudgetConfig {
            max_requests: Some(2),
            ..Default::default()
        }));
        let killswitch = ProxyKillswitch::new();
        let proxy = CliModelProxy::start(upstream, budget.clone(), killswitch.clone())
            .await
            .unwrap();

        let client = reqwest::Client::new();

        // 1. Missing/wrong bearer token rejected with 401.
        let unauth = client
            .post(format!("{}/chat/completions", proxy.openai_base_url()))
            .header("authorization", "Bearer wrong-token")
            .json(&json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status().as_u16(), 401);

        // 2. Authorized OpenAI Chat SSE request translated cleanly to Anthropic upstream & back!
        let resp = client
            .post(format!("{}/chat/completions", proxy.openai_base_url()))
            .header("authorization", format!("Bearer {}", proxy.bearer_token()))
            .json(&json!({
                "model": "client-alias",
                "stream": true,
                "messages": [{"role": "user", "content": "hi with sk-ant-upstream-real-secret"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status().as_u16(), 200);
        let body_text = resp.text().await.unwrap();
        assert!(body_text.contains("Hello SkyStrike"));
        assert!(body_text.contains("data: [DONE]"));
        assert_eq!(budget.snapshot().cached_tokens, 20);
        assert_eq!(budget.snapshot().requests_completed, 1);

        // Verify audit tee redacted the upstream real secret!
        let audit_json = serde_json::to_string(&proxy.audit().snapshot()).unwrap();
        assert!(!audit_json.contains("sk-ant-upstream-real-secret"));

        // 3. Stalling stream aborts in < 200ms (typically < 10ms) when killswitch fires!
        let stall_url = format!("{}/chat/completions", proxy.openai_base_url());
        let stall_tok = proxy.bearer_token().to_owned();
        let stall_client = client.clone();
        let stall_fut = tokio::spawn(async move {
            let r = stall_client
                .post(stall_url)
                .header("authorization", format!("Bearer {stall_tok}"))
                .json(&json!({
                    "model": "stall",
                    "stream": true,
                    "messages": [{"role": "user", "content": "stall"}]
                }))
                .send()
                .await
                .unwrap();
            let _ = r.text().await;
        });

        tokio::time::sleep(Duration::from_millis(60)).await;
        let t0 = Instant::now();
        killswitch.trigger();
        tokio::time::timeout(Duration::from_millis(500), stall_fut)
            .await
            .expect("killswitch must abort stalling upstream stream rapidly")
            .unwrap();
        assert!(
            t0.elapsed() < Duration::from_millis(250),
            "killswitch abort took {:?}",
            t0.elapsed()
        );

        proxy.shutdown().await;
        mock_task.abort();
    }

    #[test]
    fn anthropic_to_openai_and_responses_roundtrip_translations() {
        let anth_req = json!({
            "model": "claude-sonnet-5-6",
            "stream": true,
            "max_tokens": 512,
            "system": "Follow policy.",
            "stop_sequences": ["END"],
            "tools": [{
                "name": "click",
                "description": "Click coordinate",
                "input_schema": {"type": "object", "properties": {"x": {"type": "integer"}}}
            }],
            "tool_choice": {"type": "tool", "name": "click", "disable_parallel_tool_use": true},
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "See screen"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "AA=="}}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "tu_9", "name": "click", "input": {"x": 42}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_9", "content": "clicked"}
                ]}
            ]
        });

        let oai_req =
            translate_anthropic_to_openai_chat_request(&anth_req, Some("gpt-6.3-astra")).unwrap();
        assert_eq!(oai_req["model"], "gpt-6.3-astra");
        assert_eq!(oai_req["stop"], json!(["END"]));
        assert_eq!(oai_req["parallel_tool_calls"], false);
        assert_eq!(
            oai_req["tool_choice"],
            json!({"type": "function", "function": {"name": "click"}})
        );
        assert_eq!(oai_req["messages"][0]["role"], "system");
        assert_eq!(
            oai_req["messages"][1]["content"][1]["image_url"]["url"],
            "data:image/jpeg;base64,AA=="
        );
        assert_eq!(oai_req["messages"][2]["tool_calls"][0]["id"], "tu_9");
        assert_eq!(oai_req["messages"][3]["role"], "tool");
        assert_eq!(oai_req["messages"][3]["tool_call_id"], "tu_9");

        // OpenAI Chat response -> Anthropic response preserves tool_use & cached tokens.
        let oai_resp = json!({
            "id": "chatcmpl_1",
            "model": "gpt-6.3-astra",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Clicking now",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "click", "arguments": "{\"x\":42}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 25,
                "prompt_tokens_details": {"cached_tokens": 60}
            }
        });
        let anth_resp = translate_openai_chat_to_anthropic_response(&oai_resp).unwrap();
        assert_eq!(anth_resp["stop_reason"], "tool_use");
        assert_eq!(anth_resp["content"][0]["text"], "Clicking now");
        assert_eq!(anth_resp["content"][1]["type"], "tool_use");
        assert_eq!(anth_resp["content"][1]["input"]["x"], 42);
        assert_eq!(anth_resp["usage"]["cache_read_input_tokens"], 60);

        // OpenAI Responses request -> Chat -> Responses response preserves function calls.
        let resp_req = json!({
            "model": "gpt-6.3-astra",
            "instructions": "Be terse",
            "max_output_tokens": 256,
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "go"}]},
                {"type": "function_call", "call_id": "fc_1", "name": "click", "arguments": "{\"x\":1}"},
                {"type": "function_call_output", "call_id": "fc_1", "output": "ok"}
            ],
            "tools": [{"type": "function", "name": "click", "parameters": {"type": "object"}}]
        });
        let as_chat = translate_responses_to_openai_chat_request(&resp_req, None).unwrap();
        assert_eq!(as_chat["max_tokens"], 256);
        assert_eq!(as_chat["messages"][0]["role"], "system");
        assert_eq!(as_chat["messages"][2]["tool_calls"][0]["id"], "fc_1");
        assert_eq!(as_chat["messages"][3]["role"], "tool");

        let back_to_resp = translate_openai_chat_to_responses_response(&oai_resp).unwrap();
        assert_eq!(back_to_resp["object"], "response");
        assert_eq!(back_to_resp["output"][1]["type"], "function_call");
        assert_eq!(
            back_to_resp["usage"]["input_tokens_details"]["cached_tokens"],
            60
        );
    }

    #[tokio::test]
    async fn loopback_proxy_handles_chunked_compact_enforces_429_and_rejects_smuggling() {
        let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        let upstream_hits = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let hits_clone = upstream_hits.clone();

        let mock_task = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = mock_listener.accept().await else {
                    break;
                };
                let hits = hits_clone.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 4096];
                    let _ = sock.read(&mut buf).await;
                    hits.fetch_add(1, Ordering::SeqCst);
                    let resp_body = json!({
                        "id": "resp_compact_1",
                        "object": "response",
                        "status": "completed",
                        "output": [],
                        "usage": {
                            "input_tokens": 400,
                            "output_tokens": 50,
                            "input_tokens_details": {"cached_tokens": 300}
                        }
                    })
                    .to_string();
                    let raw = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                        resp_body.len()
                    );
                    let _ = sock.write_all(raw.as_bytes()).await;
                    let _ = sock.flush().await;
                });
            }
        });

        let upstream =
            ProxyUpstreamConfig::new(format!("http://{mock_addr}"), ProxyDialect::OpenAiResponses);
        let budget = Arc::new(BudgetGuard::new(BudgetConfig {
            max_requests: Some(1),
            ..Default::default()
        }));
        let proxy = CliModelProxy::start(upstream, budget.clone(), ProxyKillswitch::new())
            .await
            .unwrap();

        // 1. Send chunked POST /v1/responses/compact over raw TCP.
        let body_json = r#"{"model":"gpt-6.3-astra","input":"compact me"}"#;
        let chunk_req = format!(
            "POST /v1/responses/compact HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
            proxy.bearer_token(),
            body_json.len(),
            body_json
        );
        let mut s = TcpStream::connect(proxy.local_addr()).await.unwrap();
        s.write_all(chunk_req.as_bytes()).await.unwrap();
        let mut raw_resp = String::new();
        s.read_to_string(&mut raw_resp).await.unwrap();
        assert!(raw_resp.starts_with("HTTP/1.1 200 OK"), "{raw_resp}");
        assert_eq!(budget.snapshot().compactions_completed, 1);
        assert_eq!(budget.snapshot().cached_tokens, 300);
        assert_eq!(upstream_hits.load(Ordering::SeqCst), 1);

        // 2. Second request exceeds max_requests=1 and returns 429 WITHOUT hitting upstream.
        let client = reqwest::Client::new();
        let over_budget = client
            .post(format!("{}/responses", proxy.openai_base_url()))
            .header("authorization", format!("Bearer {}", proxy.bearer_token()))
            .json(&json!({"model": "gpt-6.3-astra", "input": "blocked"}))
            .send()
            .await
            .unwrap();
        assert_eq!(over_budget.status().as_u16(), 429);
        assert_eq!(upstream_hits.load(Ordering::SeqCst), 1);

        // 3. Raw TCP smuggling checks: missing Host & Upgrade header both return 400.
        for bad_req in [
            format!(
                "POST /v1/responses HTTP/1.1\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}",
                proxy.bearer_token()
            ),
            format!(
                "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {}\r\nUpgrade: websocket\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}",
                proxy.bearer_token()
            ),
        ] {
            let mut sock = TcpStream::connect(proxy.local_addr()).await.unwrap();
            sock.write_all(bad_req.as_bytes()).await.unwrap();
            let mut out = String::new();
            sock.read_to_string(&mut out).await.unwrap();
            assert!(out.starts_with("HTTP/1.1 400"), "{out}");
        }

        // 4. GET /health returns 200 with budget snapshot.
        let health = client
            .get(format!("{}/health", proxy.base_url()))
            .send()
            .await
            .unwrap();
        assert_eq!(health.status().as_u16(), 200);
        let health_json: Value = health.json().await.unwrap();
        assert_eq!(health_json["status"], "ok");
        assert_eq!(health_json["budget"]["compactions_completed"], 1);

        proxy.shutdown().await;
        mock_task.abort();
    }

    #[test]
    fn responses_sse_adapters_translate_chat_and_anthropic_and_clear_event_on_blank_line() {
        // 1. Blank line clears AnthropicToOpenAiSseTranslator::current_event so a subsequent
        // data-only event reads its embedded `type` instead of reusing stale `event:`.
        let mut ant_t = AnthropicToOpenAiSseTranslator::new();
        ant_t.feed_line("event: ping\n");
        ant_t.feed_line("\n"); // must clear current_event!
        let frames = ant_t.feed_line(
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n",
        );
        assert_eq!(frames.len(), 1);
        assert!(frames[0].contains("\"content\":\"hi\""), "{frames:?}");

        // 2. OpenAiResponses <- OpenAiChat SSE emits authentic Responses SSE events.
        let mut chat_to_resp =
            StreamAdapter::new(ProxyDialect::OpenAiResponses, ProxyDialect::OpenAiChat).unwrap();
        let mut emitted = String::new();
        for line in [
            "data: {\"id\":\"cmpl_1\",\"model\":\"gpt-5\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hello \"}}]}\n",
            "data: {\"id\":\"cmpl_1\",\"model\":\"gpt-5\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Codex\"}}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":4}}\n",
            "data: [DONE]\n",
        ] {
            for f in chat_to_resp.feed_line(line) {
                emitted.push_str(&f);
            }
        }
        for f in chat_to_resp.finish() {
            emitted.push_str(&f);
        }
        assert!(emitted.contains("event: response.created"), "{emitted}");
        assert!(
            emitted.contains("event: response.output_text.delta"),
            "{emitted}"
        );
        assert!(emitted.contains("event: response.completed"), "{emitted}");
        assert!(emitted.contains("Hello Codex"), "{emitted}");

        // 3. OpenAiResponses <- AnthropicMessages SSE translates both text and tool calls.
        let mut ant_to_resp = StreamAdapter::new(
            ProxyDialect::OpenAiResponses,
            ProxyDialect::AnthropicMessages,
        )
        .unwrap();
        let mut ant_emitted = String::new();
        for line in [
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_9\",\"model\":\"claude-4\",\"usage\":{\"input_tokens\":12,\"output_tokens\":0}}}\n",
            "\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"desktop_observe\"}}\n",
            "\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"include_image\\\":false}\"}}\n",
            "\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":8}}\n",
            "\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n",
            "\n",
        ] {
            for f in ant_to_resp.feed_line(line) {
                ant_emitted.push_str(&f);
            }
        }
        for f in ant_to_resp.finish() {
            ant_emitted.push_str(&f);
        }
        assert!(
            ant_emitted.contains("event: response.created"),
            "{ant_emitted}"
        );
        assert!(
            ant_emitted.contains("event: response.function_call_arguments.delta"),
            "{ant_emitted}"
        );
        assert!(
            ant_emitted.contains("event: response.completed"),
            "{ant_emitted}"
        );
        assert!(ant_emitted.contains("desktop_observe"), "{ant_emitted}");

        // 4. Unsupported streaming pair fails closed instead of silently passing through!
        assert!(
            StreamAdapter::new(
                ProxyDialect::AnthropicMessages,
                ProxyDialect::OpenAiResponses
            )
            .is_err()
        );
    }
}
