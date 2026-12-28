//! Pure-Rust OpenAI-compatible Chat Completions SSE streaming adapter and shared HTTP helpers.
//!
//! Clean-room Rust 2024 port of Freefall's `providers/openai_compatible.py` and
//! `providers/_http.py` (along with the shared provider contracts from `providers/base.py`,
//! loopback host rules from `config.py`, and coordinate-space rules from `commands.py`):
//! - OpenAI-compatible `/v1/chat/completions` streaming for Ollama, LM Studio, vLLM, and any
//!   compatible server.
//! - Multimodal vision payload builder encoding frames as `image_url` base64 data URIs before
//!   the last user message's text, with unit temperature (`1`) for Moonshot Kimi models
//!   (`kimi-*`) and `0.2` for all other models.
//! - Ollama detection (`ollama:` vendor or loopback port `11434`) with default thinking-off
//!   payload fields (`reasoning_effort: "none"`, `think: false`) unless configured on, plus
//!   passthrough `reasoning_effort` for other OpenAI-compatible servers.
//! - Shared per-origin keep-alive HTTP pool (`120 s` idle keep-alive, `300 s` local loopback
//!   read timeout with `no_proxy()`, `60 s` remote read timeout), HTTPS TLS pre-warming via
//!   `HEAD /`, and background tail-drain (`1,000 ms`) to recycle warm sockets after `[DONE]`
//!   or an early terminal event.
//! - Incremental, zero-buffering SSE `data:` JSON parser with split-`\r\n` safety, multi-line
//!   JSON reassembly, comment/blank-line handling, `[DONE]` termination, and `NoStreamEvents`
//!   validation.
//! - Credential-scrubbed HTTP and inline SSE error extraction (`ff_redact::redact_provider_text`),
//!   HTTP 404 model-not-found guidance, `Retry-After` / transient blip classification, and
//!   cooperative cancellation (`tokio::sync::watch`).

use std::collections::HashMap;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue, RETRY_AFTER};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use skyproto::transport::{
    HTTP_KEEPALIVE_SECS, HTTP_LOCAL_READ_TIMEOUT_SECS, HTTP_REMOTE_READ_TIMEOUT_SECS, SSE_DRAIN_MS,
};
use thiserror::Error;
use tokio::sync::{Mutex, watch};

use crate::ProviderError;
use crate::ff_redact::redact_provider_text;

// ============================================================================
// Constants
// ============================================================================

/// Default vendor identifier for generic OpenAI-compatible servers.
pub const DEFAULT_VENDOR: &str = "openai-compatible";
/// Canonical vendor identifier for Ollama servers.
pub const OLLAMA_VENDOR: &str = "ollama";
/// Default TCP port used by local Ollama servers.
pub const OLLAMA_PORT: u16 = 11434;

/// Default visible output token budget when callers omit `max_tokens`.
pub const DEFAULT_MAX_TOKENS: u32 = 800;
/// Default sampling temperature for OpenAI-compatible Chat Completions requests.
pub const DEFAULT_TEMPERATURE: f64 = 0.2;
/// Required unit sampling temperature for Moonshot Kimi models (`kimi-*`).
pub const UNIT_TEMPERATURE: u32 = 1;

/// `reasoning_effort` value sent to disable Ollama thinking on `/v1/chat/completions`.
pub const OLLAMA_THINK_OFF_REASONING_EFFORT: &str = "none";

/// Default `User-Agent` header matching Freefall's `_http.py`.
pub const USER_AGENT: &str = "freefall/0.1";

/// TCP connect timeout matching `_http.py::DEFAULT_TIMEOUT`.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Remote server read timeout matching `_http.py::DEFAULT_TIMEOUT` (`60 s`).
pub const REMOTE_READ_TIMEOUT: Duration = Duration::from_secs(HTTP_REMOTE_READ_TIMEOUT_SECS);
/// Local loopback server read timeout matching `_http.py::LOCAL_TIMEOUT` (`300 s`).
pub const LOCAL_READ_TIMEOUT: Duration = Duration::from_secs(HTTP_LOCAL_READ_TIMEOUT_SECS);
/// Write timeout matching `_http.py::DEFAULT_TIMEOUT`.
pub const WRITE_TIMEOUT: Duration = Duration::from_secs(30);
/// Connection pool acquisition timeout matching `_http.py::DEFAULT_TIMEOUT`.
pub const POOL_TIMEOUT: Duration = Duration::from_secs(10);

/// Idle pooled connection keep-alive expiry (`120 s`), avoiding repeated TCP/TLS handshakes
/// across user pauses between requests.
pub const KEEPALIVE_EXPIRY: Duration = Duration::from_secs(HTTP_KEEPALIVE_SECS);
/// Timeout for lightweight `HEAD /` TLS pre-warming requests (`5 s`).
pub const WARM_TIMEOUT: Duration = Duration::from_secs(5);
/// Ceiling for background SSE tail draining (`1,000 ms`) so warm connections return to the pool.
pub const DRAIN_TIMEOUT: Duration = Duration::from_millis(SSE_DRAIN_MS);

/// Default retry delay for transient HTTP/network blips (`1 s`).
pub const BLIP_WAIT: Duration = Duration::from_secs(1);
/// Maximum `Retry-After` delay honored for transient blips (`5 s`).
pub const BLIP_MAX_WAIT: Duration = Duration::from_secs(5);

/// Maximum character length of scrubbed HTTP error messages (`_http.py::_safe_error_text`).
pub const MAX_HTTP_ERROR_CHARS: usize = 400;
/// Maximum character length of scrubbed inline SSE error messages (`openai_compatible.py`).
pub const MAX_STREAM_ERROR_CHARS: usize = 200;
/// Hard ceiling on a single SSE line to prevent unbounded memory growth on malformed streams.
pub const MAX_SSE_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Vendors that have their own dedicated API key env entry in Freefall's `DEFAULT_KEY_ENVS`.
///
/// Mirrors `openai_compatible.py::create`: `"ollama"` resolves only its own key (`OLLAMA_API_KEY`)
/// and never falls back to `"openai-compatible"` (`OPENAI_COMPATIBLE_API_KEY`), while unlisted
/// compatible vendors such as `"lmstudio"` and `"vllm"` fall back to `"openai-compatible"`.
pub const DEDICATED_KEY_VENDORS: &[&str] = &[
    "openai",
    "anthropic",
    "gemini",
    "openrouter",
    "deepseek",
    "vercel",
    "openai-compatible",
    "ollama",
    "deepgram",
    "typesafe",
    "dashscope",
    "dexter",
];

// ============================================================================
// Shared Provider Types & Coordinate Space
// ============================================================================

/// Coordinate convention used by a model family when emitting click coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CoordinateSpace {
    /// Screenshot pixel coordinates.
    Pixels,
    /// Normalized `0..=1000` grid coordinates.
    Norm1000,
}

impl CoordinateSpace {
    /// Returns the wire/config label (`"pixels"` or `"norm1000"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pixels => "pixels",
            Self::Norm1000 => "norm1000",
        }
    }
}

/// Determines the coordinate convention by model id for multi-vendor OpenAI-compatible adapters.
///
/// Mirrors Freefall's `commands.py::model_space`:
/// - `qwen3-vl`, `qwen3.5`, and `holo3` / `holo-3` (with optional `.N` minor) at the leaf model
///   name followed by end-of-string, `:`, or `-` use [`CoordinateSpace::Norm1000`].
/// - Any model id containing `"gemini"` (case-insensitive) uses [`CoordinateSpace::Norm1000`].
/// - Everything else (including `qwen2.5-vl`) uses [`CoordinateSpace::Pixels`].
pub fn model_space(model: &str) -> CoordinateSpace {
    let lower = model.to_ascii_lowercase();
    let leaf = lower.rsplit('/').next().unwrap_or(lower.as_str());
    if has_norm1000_prefix(leaf) || lower.contains("gemini") {
        CoordinateSpace::Norm1000
    } else {
        CoordinateSpace::Pixels
    }
}

fn has_norm1000_prefix(leaf: &str) -> bool {
    let rest = if let Some(after) = leaf
        .strip_prefix("qwen3-vl")
        .or_else(|| leaf.strip_prefix("qwen3.5"))
    {
        after
    } else if let Some(after_holo) = leaf
        .strip_prefix("holo-3")
        .or_else(|| leaf.strip_prefix("holo3"))
    {
        if let Some(after_dot) = after_holo.strip_prefix('.') {
            let digits = after_dot.bytes().take_while(u8::is_ascii_digit).count();
            if digits == 0 {
                return false;
            }
            &after_dot[digits..]
        } else {
            after_holo
        }
    } else {
        return false;
    };
    rest.is_empty() || rest.starts_with(':') || rest.starts_with('-')
}

/// Returns `true` for Moonshot Kimi models (`kimi-*`, e.g. `moonshotai/kimi-k2.5`), which answer
/// HTTP 400 `"only 1 is allowed"` to any sampling temperature other than `1`.
pub fn requires_unit_temperature(model: &str) -> bool {
    let leaf = model.rsplit('/').next().unwrap_or(model);
    leaf.as_bytes()
        .get(..5)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"kimi-"))
}

/// Returns the Ollama thinking-off fields merged into `/chat/completions` payloads.
///
/// Mirrors `openai_compatible.py::OLLAMA_THINK_OFF`:
/// - `/v1/chat/completions` reads `reasoning_effort: "none"`.
/// - Native `/api/chat` reads `think: false`.
///
/// Ollama ignores unknown fields, so sending both covers every Ollama release.
pub fn ollama_think_off_fields() -> Map<String, Value> {
    let mut map = Map::new();
    map.insert(
        "reasoning_effort".to_string(),
        Value::String(OLLAMA_THINK_OFF_REASONING_EFFORT.to_string()),
    );
    map.insert("think".to_string(), Value::Bool(false));
    map
}

/// Chat participant role in an OpenAI-compatible Chat Completions conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    /// Returns the wire-format role string (`"system"`, `"user"`, or `"assistant"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

/// One plain-text chat message; visual frames travel separately in [`Frame`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

impl Message {
    /// Creates a message with the specified role and text content.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }

    /// Creates a `system` message.
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, content)
    }

    /// Creates a `user` message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, content)
    }

    /// Creates an `assistant` message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(Role::Assistant, content)
    }
}

/// One captured, encoded visual frame sent alongside a user prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub bytes: Vec<u8>,
    pub mime: String,
    pub width: u32,
    pub height: u32,
    pub timestamp_s: f64,
    pub seq: u64,
    pub label: String,
}

impl Frame {
    /// Constructs a JPEG-encoded frame (`image/jpeg`).
    pub fn jpeg(bytes: Vec<u8>, width: u32, height: u32, timestamp_s: f64) -> Self {
        Self::with_mime(bytes, "image/jpeg", width, height, timestamp_s)
    }

    /// Constructs a PNG-encoded frame (`image/png`).
    pub fn png(bytes: Vec<u8>, width: u32, height: u32, timestamp_s: f64) -> Self {
        Self::with_mime(bytes, "image/png", width, height, timestamp_s)
    }

    /// Constructs a frame with an explicit MIME type (e.g. `image/jpeg`, `image/png`, `image/webp`).
    pub fn with_mime(
        bytes: Vec<u8>,
        mime: impl Into<String>,
        width: u32,
        height: u32,
        timestamp_s: f64,
    ) -> Self {
        Self {
            bytes,
            mime: mime.into(),
            width,
            height,
            timestamp_s,
            seq: 0,
            label: String::new(),
        }
    }

    /// Returns the standard base64 encoding of the raw image bytes.
    pub fn base64_data(&self) -> String {
        BASE64_STANDARD.encode(&self.bytes)
    }

    /// Returns a `data:<mime>;base64,...` URI suitable for OpenAI `image_url.url`.
    pub fn data_url(&self) -> String {
        let encoded_len = self.bytes.len().div_ceil(3).saturating_mul(4);
        let mut out = String::with_capacity(5 + self.mime.len() + 8 + encoded_len);
        out.push_str("data:");
        out.push_str(&self.mime);
        out.push_str(";base64,");
        BASE64_STANDARD.encode_string(&self.bytes, &mut out);
        out
    }
}

/// Optional function/tool description matching Freefall's `base.py::ToolSpec`.
///
/// The base OpenAI-compatible line-command adapter accepts tools for interface parity and does
/// not attach function schemas (subclasses like Vercel override payload/streaming).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// Monotonic wall-clock marks, token counts, provider-reported cost, and truncation telemetry.
#[derive(Debug, Clone)]
pub struct StreamTiming {
    pub request_start: Instant,
    pub headers_at: Option<Instant>,
    pub first_token_at: Option<Instant>,
    pub done_at: Option<Instant>,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    /// Provider-reported dollar cost when present (`usage.cost`); never estimated locally.
    pub cost_usd: Option<f64>,
    /// True when `choice.finish_reason == "length"` (reply hit `max_tokens`; last line may be cut).
    pub truncated: bool,
}

impl Default for StreamTiming {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamTiming {
    /// Starts a new timing record anchored at `Instant::now()`.
    pub fn new() -> Self {
        Self {
            request_start: Instant::now(),
            headers_at: None,
            first_token_at: None,
            done_at: None,
            input_tokens: None,
            output_tokens: None,
            cost_usd: None,
            truncated: false,
        }
    }

    /// Records the moment response headers arrived (transport setup complete).
    pub fn mark_headers(&mut self) {
        if self.headers_at.is_none() {
            self.headers_at = Some(Instant::now());
        }
    }

    /// Records the moment the first non-empty text delta arrived.
    pub fn mark_token(&mut self) {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
    }

    /// Records the moment the stream completed.
    pub fn mark_done(&mut self) {
        self.done_at = Some(Instant::now());
    }

    /// Elapsed duration from request start to response headers.
    pub fn ttfb(&self) -> Option<Duration> {
        self.headers_at
            .map(|t| t.saturating_duration_since(self.request_start))
    }

    /// Elapsed duration from request start to the first non-empty text delta.
    pub fn ttft(&self) -> Option<Duration> {
        self.first_token_at
            .map(|t| t.saturating_duration_since(self.request_start))
    }

    /// Total wall-clock duration from request start to completion.
    pub fn total_duration(&self) -> Option<Duration> {
        self.done_at
            .map(|t| t.saturating_duration_since(self.request_start))
    }
}

// ============================================================================
// Errors, Blip Classification & Retry-After
// ============================================================================

/// Errors produced by the OpenAI-compatible adapter and shared HTTP/SSE transport helpers.
#[derive(Debug, Error)]
pub enum OpenAICompatError {
    #[error("no base URL for {vendor}")]
    MissingBaseUrl { vendor: String },

    #[error("invalid URL: {0}")]
    InvalidUrl(String),

    #[error("invalid HTTP header value: {0}")]
    InvalidHeader(String),

    #[error("stream cancelled by caller")]
    Cancelled,

    #[error("HTTP {status} from {host}: {message}")]
    HttpStatus {
        status: u16,
        host: String,
        message: String,
        retry_after: Option<Duration>,
    },

    #[error("{vendor} error: {message}")]
    ApiError { vendor: String, message: String },

    #[error("{host} sent no stream events (reply type {content_type})")]
    NoStreamEvents { host: String, content_type: String },

    #[error("invalid JSON from {host}")]
    InvalidJson { host: String },

    #[error("unexpected response from {host}")]
    UnexpectedResponse { host: String },

    #[error("SSE line exceeded maximum length of {max_bytes} bytes")]
    LineTooLong { max_bytes: usize },

    #[error("HTTP transport error: {0}")]
    Transport(String),
}

impl OpenAICompatError {
    /// Returns the HTTP status code when this error originated from an HTTP error response.
    pub fn status(&self) -> Option<u16> {
        match self {
            Self::HttpStatus { status, .. } => Some(*status),
            _ => None,
        }
    }

    /// Returns the parsed `Retry-After` duration when supplied by the server.
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::HttpStatus { retry_after, .. } => *retry_after,
            _ => None,
        }
    }

    /// Returns the recommended retry delay for transient HTTP/network blips, or `None` when
    /// the failure is permanent (e.g. bad key, HTTP 400, missing model, cancelled).
    pub fn blip_delay(&self) -> Option<Duration> {
        match self {
            Self::HttpStatus {
                status,
                retry_after,
                ..
            } if is_blip_status(*status) => {
                Some(retry_after.map_or(BLIP_WAIT, |d| d.min(BLIP_MAX_WAIT)))
            }
            Self::Transport(_) => Some(BLIP_WAIT),
            _ => None,
        }
    }

    /// One-sentence user-facing remediation hint matching Freefall's `base.py::next_step`.
    pub fn next_step(&self) -> Option<&'static str> {
        match self {
            Self::HttpStatus {
                status: 401 | 403, ..
            } => Some(
                "Re-enter the key in Settings > Models (or check the key variable for the command line).",
            ),
            Self::HttpStatus { status: 429, .. } => Some("Wait a minute or pick another model."),
            Self::HttpStatus { status, .. } if is_blip_status(*status) => {
                Some("Try again in a minute or pick another model.")
            }
            Self::Transport(_) => Some("Check your connection or proxy, then try again."),
            _ => None,
        }
    }

    /// Returns `true` when the model server ended the stream because it failed to parse the
    /// model's own reply (e.g. Ollama's Qwen `<tool_call>` XML parser error; `base.py::unreadable_reply`).
    pub fn is_unreadable_reply(&self) -> bool {
        let lower = self.to_string().to_ascii_lowercase();
        lower.contains("xml syntax error") || lower.contains("tool call parsing failed")
    }
}

impl From<OpenAICompatError> for ProviderError {
    fn from(err: OpenAICompatError) -> Self {
        match err {
            OpenAICompatError::MissingBaseUrl { .. }
            | OpenAICompatError::InvalidUrl(_)
            | OpenAICompatError::InvalidHeader(_) => Self::Config(err.to_string()),
            other => Self::Transport(other.to_string()),
        }
    }
}

/// Returns `true` for HTTP statuses treated as retryable transient server blips.
pub const fn is_blip_status(status: u16) -> bool {
    matches!(status, 429 | 500 | 502 | 503 | 504)
}

/// Parses a numeric `Retry-After` header in delta-seconds form (HTTP dates are ignored).
pub fn parse_retry_after(value: Option<&str>) -> Option<Duration> {
    let raw = value?.trim();
    if raw.is_empty() {
        return None;
    }
    let secs: f64 = raw.parse().ok()?;
    if secs >= 0.0 && secs.is_finite() {
        Duration::try_from_secs_f64(secs).ok()
    } else {
        None
    }
}

// ============================================================================
// Loopback Detection, Timeouts, Origin & Safe Error Formatting (_http.py)
// ============================================================================

/// Timeout bundle mirroring `_http.py`'s `DEFAULT_TIMEOUT` and `LOCAL_TIMEOUT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HttpTimeoutConfig {
    pub connect: Duration,
    pub read: Duration,
    pub write: Duration,
    pub pool: Duration,
}

impl HttpTimeoutConfig {
    /// Standard remote server timeout profile (`10 s` connect, `60 s` read, `30 s` write, `10 s` pool).
    pub const DEFAULT: Self = Self {
        connect: CONNECT_TIMEOUT,
        read: REMOTE_READ_TIMEOUT,
        write: WRITE_TIMEOUT,
        pool: POOL_TIMEOUT,
    };

    /// Extended loopback server timeout profile (`300 s` read for local Ollama/LM Studio/vLLM).
    pub const LOCAL: Self = Self {
        connect: CONNECT_TIMEOUT,
        read: LOCAL_READ_TIMEOUT,
        write: WRITE_TIMEOUT,
        pool: POOL_TIMEOUT,
    };
}

/// Returns `true` when `host` identifies this machine (`localhost`, `localhost.`, `127.0.0.0/8`,
/// `::1`, or IPv4-mapped IPv6 loopback `::ffff:127.0.0.0/104`).
///
/// Mirrors Freefall's `config.py::_is_loopback`.
pub fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim();
    if trimmed.is_empty() {
        return false;
    }
    let name = trimmed
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim_end_matches('.');
    if name.eq_ignore_ascii_case("localhost") {
        return true;
    }
    match name.parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => v4.is_loopback(),
        Ok(IpAddr::V6(v6)) => ipv6_is_loopback_or_mapped(v6),
        Err(_) => false,
    }
}

fn ipv6_is_loopback_or_mapped(v6: Ipv6Addr) -> bool {
    if v6.is_loopback() {
        return true;
    }
    let segs = v6.segments();
    if segs[0] == 0
        && segs[1] == 0
        && segs[2] == 0
        && segs[3] == 0
        && segs[4] == 0
        && segs[5] == 0xffff
    {
        let mapped = Ipv4Addr::new(
            (segs[6] >> 8) as u8,
            segs[6] as u8,
            (segs[7] >> 8) as u8,
            segs[7] as u8,
        );
        return mapped.is_loopback();
    }
    false
}

/// Returns `true` when `url` targets a loopback host.
pub fn is_loopback_url(url: &str) -> bool {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return false;
    }
    if let Ok(parsed) = reqwest::Url::parse(trimmed) {
        return parsed.host_str().is_some_and(is_loopback_host);
    }
    let host = extract_host(trimmed);
    !host.is_empty() && is_loopback_host(&host)
}

/// Returns [`HttpTimeoutConfig::LOCAL`] for a loopback URL and [`HttpTimeoutConfig::DEFAULT`]
/// for any remote or unparseable URL, mirroring `_http.py::timeout_for`.
pub fn timeout_for(url: &str) -> HttpTimeoutConfig {
    if is_loopback_url(url) {
        HttpTimeoutConfig::LOCAL
    } else {
        HttpTimeoutConfig::DEFAULT
    }
}

/// Extracts `scheme://host[:port]` origin without paths, query strings, or userinfo,
/// mirroring `_http.py::_origin`.
pub fn url_origin(url: &str) -> Result<String, OpenAICompatError> {
    let trimmed = url.trim();
    let parsed = reqwest::Url::parse(trimmed)
        .map_err(|_| OpenAICompatError::InvalidUrl("invalid origin URL".to_string()))?;
    let host = parsed
        .host_str()
        .filter(|h| !h.is_empty())
        .ok_or_else(|| OpenAICompatError::InvalidUrl("URL has no host".to_string()))?;
    let scheme = parsed.scheme();
    Ok(match parsed.port() {
        Some(port) => format!("{scheme}://{host}:{port}"),
        None => format!("{scheme}://{host}"),
    })
}

/// Extracts the host portion of a URL for safe diagnostic error messages (never echoes credentials).
pub fn extract_host(url: &str) -> String {
    let trimmed = url.trim();
    if let Ok(parsed) = reqwest::Url::parse(trimmed)
        && let Some(host) = parsed.host_str()
    {
        return host.to_string();
    }
    let after_scheme = trimmed.split_once("://").map_or(trimmed, |(_, rest)| rest);
    let authority = after_scheme.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority
        .rsplit_once('@')
        .map_or(authority, |(_, rest)| rest);
    if let Some(rest) = host_port.strip_prefix('[') {
        match rest.split_once(']') {
            Some((v6, _)) => format!("[{v6}]"),
            None => host_port.to_string(),
        }
    } else {
        host_port.split(':').next().unwrap_or("").to_string()
    }
}

/// Returns `true` for the `ollama:` vendor or any OpenAI-compatible server listening on Ollama's
/// default port (`11434`) on a loopback host.
///
/// Mirrors `openai_compatible.py::is_ollama`.
pub fn is_ollama(vendor: &str, base_url: &str) -> bool {
    if vendor == OLLAMA_VENDOR {
        return true;
    }
    let Ok(parsed) = reqwest::Url::parse(base_url.trim()) else {
        return false;
    };
    parsed.port() == Some(OLLAMA_PORT) && parsed.host_str().is_some_and(is_loopback_host)
}

/// Truncates `text` to at most `max_chars` Unicode scalar values.
fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    text.chars().take(max_chars).collect()
}

/// Extracts a concise, credential-scrubbed error message from an HTTP error body.
///
/// Mirrors `_http.py::_safe_error_text`:
/// - Drops echoed account IDs and extra fields when the body is JSON.
/// - Appends ` (<code>)` after the message when an error code/status is present and not already
///   contained in the message (placed after so `invalid_api_key: ...` never trips key redaction).
/// - Redacts secrets BEFORE truncating to `limit` characters so a key is never left half-visible.
pub fn safe_error_text(body: &[u8], limit: usize) -> String {
    safe_error_text_with_extras(body, limit, &[])
}

/// Like [`safe_error_text`], additionally scrubbing any literal secret values in `extra_secrets`.
pub fn safe_error_text_with_extras(body: &[u8], limit: usize, extra_secrets: &[&str]) -> String {
    let decoded = String::from_utf8_lossy(body);
    let text = match serde_json::from_str::<Value>(&decoded) {
        Ok(data) => {
            let mut err = match &data {
                Value::Object(map) => map.get("error").unwrap_or(&data),
                _ => &data,
            };
            if let Value::Array(items) = err
                && let Some(first @ Value::Object(map)) = items.first()
            {
                err = map.get("error").unwrap_or(first);
            }
            if let Value::Object(map) = err {
                let mut msg = map
                    .get("message")
                    .and_then(value_to_nonempty_display)
                    .or_else(|| map.get("type").and_then(value_to_nonempty_display))
                    .or_else(|| map.get("status").and_then(value_to_nonempty_display))
                    .unwrap_or_else(|| err.to_string());
                if let Some(code) = map
                    .get("code")
                    .and_then(code_to_string)
                    .or_else(|| map.get("status").and_then(code_to_string))
                    && !msg.contains(&code)
                {
                    msg = format!("{msg} ({code})");
                }
                msg
            } else {
                value_to_display(err)
            }
        }
        Err(_) => decoded.into_owned(),
    };
    let scrubbed = redact_provider_text(&text, extra_secrets);
    truncate_chars(&scrubbed, limit)
}

fn value_to_nonempty_display(v: &Value) -> Option<String> {
    match v {
        Value::Null => None,
        Value::Bool(false) => None,
        Value::String(s) if s.is_empty() => None,
        Value::String(s) => Some(s.clone()),
        Value::Bool(true) => Some("true".to_string()),
        Value::Number(n) => Some(n.to_string()),
        Value::Array(arr) if arr.is_empty() => None,
        Value::Object(map) if map.is_empty() => None,
        other => Some(other.to_string()),
    }
}

fn value_to_display(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn code_to_string(v: &Value) -> Option<String> {
    match v {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Number(n) if n.is_i64() || n.is_u64() => Some(n.to_string()),
        _ => None,
    }
}

/// Appended to HTTP 404 responses to identify which model spec was requested and where to change it.
///
/// Mirrors `_http.py::model_not_found_hint`.
pub fn model_not_found_hint(model_spec: &str) -> String {
    let vendor = model_spec.split(':').next().unwrap_or(model_spec);
    format!(
        " Freefall asked this server for the model \"{model_spec}\", from the `provider` setting. \
         Pick a model the server has: in the app, Settings > Models; in ~/.config/freefall/config.toml, \
         provider = \"{vendor}:<model name>\"."
    )
}

/// Builds a keep-alive `reqwest::Client` matching `_http.py::client`:
/// - `120 s` idle keep-alive expiry.
/// - `300 s` read timeout and `no_proxy()` on loopback URLs; `60 s` read timeout elsewhere.
/// - `User-Agent: freefall/0.1`.
pub fn build_http_client(base_url: &str) -> Result<reqwest::Client, OpenAICompatError> {
    let loopback = is_loopback_url(base_url);
    let timeouts = timeout_for(base_url);
    let mut builder = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(timeouts.connect)
        .read_timeout(timeouts.read)
        .pool_idle_timeout(KEEPALIVE_EXPIRY)
        .pool_max_idle_per_host(10)
        .tcp_nodelay(true);
    if loopback {
        builder = builder.no_proxy();
    }
    builder
        .build()
        .map_err(|e| OpenAICompatError::Transport(redact_provider_text(&e.to_string(), &[])))
}

// ============================================================================
// Incremental SSE JSON Framing Parser (_http.py::_sse_data + sse_json)
// ============================================================================

/// Incremental, zero-buffering SSE `data:` JSON object parser.
///
/// Mirrors `_http.py::_sse_data` and `sse_json`:
/// - Handles `\r\n`, `\n`, and `\r` line boundaries split arbitrarily across chunks.
/// - Ignores SSE comment lines (`: keepalive`), `event:`, `id:`, `retry:`, and empty `data:`.
/// - Emits complete single-line JSON objects immediately without waiting for blank separators.
/// - Reassembles multi-line JSON objects split across `data:` lines when decoding fails with EOF,
///   flushing on blank lines, `data: [DONE]`, or stream EOF.
/// - Stops cleanly at `data: [DONE]` so callers can hand the response to [`finish_later`].
/// - Reports [`OpenAICompatError::NoStreamEvents`] at EOF if no non-empty `data:` line arrived.
#[derive(Debug, Default)]
pub struct SseJsonParser {
    line_buf: Vec<u8>,
    saw_cr: bool,
    saw_data: bool,
    done: bool,
    pending: Vec<String>,
}

impl SseJsonParser {
    /// Creates a fresh incremental SSE JSON parser.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if at least one non-empty `data:` payload was observed.
    pub fn saw_data(&self) -> bool {
        self.saw_data
    }

    /// Returns `true` once `data: [DONE]` has been processed.
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Feeds raw bytes from an HTTP response body, returning every complete JSON object decoded.
    pub fn push_chunk(&mut self, chunk: &[u8]) -> Result<Vec<Value>, OpenAICompatError> {
        let mut events = Vec::new();
        let mut pos = 0;
        while pos < chunk.len() && !self.done {
            if self.saw_cr {
                self.saw_cr = false;
                if chunk[pos] == b'\n' {
                    pos += 1;
                    continue;
                }
            }
            let remaining = &chunk[pos..];
            if let Some(rel) = remaining.iter().position(|&b| b == b'\r' || b == b'\n') {
                let slice = &remaining[..rel];
                if !slice.is_empty() {
                    if slice.len() > MAX_SSE_LINE_BYTES.saturating_sub(self.line_buf.len()) {
                        return Err(OpenAICompatError::LineTooLong {
                            max_bytes: MAX_SSE_LINE_BYTES,
                        });
                    }
                    self.line_buf.extend_from_slice(slice);
                }
                if remaining[rel] == b'\r' {
                    self.saw_cr = true;
                }
                pos += rel + 1;
                self.process_current_line(&mut events);
            } else {
                if remaining.len() > MAX_SSE_LINE_BYTES.saturating_sub(self.line_buf.len()) {
                    return Err(OpenAICompatError::LineTooLong {
                        max_bytes: MAX_SSE_LINE_BYTES,
                    });
                }
                self.line_buf.extend_from_slice(remaining);
                break;
            }
        }
        Ok(events)
    }

    /// Flushes any trailing unterminated line and pending multi-line `data:` buffer at EOF.
    ///
    /// Returns [`OpenAICompatError::NoStreamEvents`] if the stream carried no `data:` payloads.
    pub fn finish(
        &mut self,
        host: &str,
        content_type: &str,
    ) -> Result<Vec<Value>, OpenAICompatError> {
        let mut events = Vec::new();
        if !self.done && !self.line_buf.is_empty() {
            self.process_current_line(&mut events);
        }
        if !self.done {
            if !self.saw_data {
                let kind = content_type
                    .split(';')
                    .next()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("no content type");
                return Err(OpenAICompatError::NoStreamEvents {
                    host: host.to_string(),
                    content_type: kind.to_string(),
                });
            }
            Self::flush_pending(&mut self.pending, &mut events);
        }
        Ok(events)
    }

    fn process_current_line(&mut self, events: &mut Vec<Value>) {
        if self.line_buf.is_empty() {
            Self::flush_pending(&mut self.pending, events);
            return;
        }
        {
            let line = String::from_utf8_lossy(&self.line_buf);
            Self::process_line(
                &line,
                &mut self.saw_data,
                &mut self.done,
                &mut self.pending,
                events,
            );
        }
        self.line_buf.clear();
    }

    fn process_line(
        line: &str,
        saw_data: &mut bool,
        done: &mut bool,
        pending: &mut Vec<String>,
        events: &mut Vec<Value>,
    ) {
        if line.is_empty() {
            Self::flush_pending(pending, events);
            return;
        }
        let Some(rest) = line.strip_prefix("data:") else {
            return;
        };
        let data = rest.trim();
        if data.is_empty() {
            return;
        }
        *saw_data = true;
        if data == "[DONE]" {
            Self::flush_pending(pending, events);
            *done = true;
            return;
        }
        if !pending.is_empty() {
            pending.push(data.to_string());
            return;
        }
        match serde_json::from_str::<Value>(data) {
            Ok(Value::Object(map)) => events.push(Value::Object(map)),
            Ok(_) => {}
            Err(err) if err.is_eof() => {
                // Only an incomplete first line can continue across subsequent `data:` lines.
                pending.push(data.to_string());
            }
            Err(_) => {}
        }
    }

    fn flush_pending(pending: &mut Vec<String>, events: &mut Vec<Value>) {
        if pending.is_empty() {
            return;
        }
        let raw = pending.join("\n");
        pending.clear();
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&raw) {
            events.push(Value::Object(map));
        }
    }
}

// ============================================================================
// Pooled HTTP Client, Warm-up, Tail Drain, post_json & sse_json (_http.py)
// ============================================================================

/// Drains the trailing HTTP chunked-encoding terminator from an early-finished SSE `Response`
/// in a background Tokio task (up to [`DRAIN_TIMEOUT`]) so the warm socket returns cleanly to
/// the keep-alive pool.
///
/// Mirrors `_http.py::finish_later` and `drain`.
pub fn finish_later(mut resp: reqwest::Response) {
    tokio::spawn(async move {
        let _ = tokio::time::timeout(DRAIN_TIMEOUT, async {
            while let Ok(Some(_)) = resp.chunk().await {}
        })
        .await;
    });
}

/// Request descriptor for [`HttpClientPool::sse_json`].
#[derive(Debug, Clone)]
pub struct SseJsonRequest<'a> {
    pub url: &'a str,
    pub headers: HeaderMap,
    pub payload: &'a Value,
    pub base_url: &'a str,
    pub model_spec: &'a str,
    pub extra_secrets: &'a [&'a str],
}

/// Per-origin pooled HTTP client registry mirroring `_http.py`'s `_clients`, `client()`, `warm()`,
/// `aclose_all()`, `sse_json()`, and `post_json()`.
#[derive(Clone, Default)]
pub struct HttpClientPool {
    clients: Arc<Mutex<HashMap<String, reqwest::Client>>>,
}

impl fmt::Debug for HttpClientPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpClientPool").finish_non_exhaustive()
    }
}

impl HttpClientPool {
    /// Creates an empty HTTP client pool.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a pooled `reqwest::Client` keyed by `base_url` (building one on first use).
    ///
    /// Loopback targets automatically disable system proxies and use [`LOCAL_READ_TIMEOUT`].
    pub async fn client(&self, base_url: &str) -> Result<reqwest::Client, OpenAICompatError> {
        let trimmed = base_url.trim();
        let mut guard = self.clients.lock().await;
        if let Some(existing) = guard.get(trimmed) {
            return Ok(existing.clone());
        }
        let built = build_http_client(trimmed)?;
        guard.insert(trimmed.to_string(), built.clone());
        Ok(built)
    }

    /// Registers a pre-built `reqwest::Client` under `key` (useful for shared pools or tests).
    pub async fn insert_client(&self, key: impl Into<String>, client: reqwest::Client) {
        let mut guard = self.clients.lock().await;
        guard.insert(key.into(), client);
    }

    /// Returns the number of cached per-origin clients currently in the pool.
    pub async fn len(&self) -> usize {
        self.clients.lock().await.len()
    }

    /// Returns `true` when no clients are currently pooled.
    pub async fn is_empty(&self) -> bool {
        self.clients.lock().await.is_empty()
    }

    /// Drops all pooled clients so idle connections are closed, mirroring `_http.py::aclose_all`.
    pub async fn close_all(&self) {
        self.clients.lock().await.clear();
    }

    /// Opens the pooled connection to a remote HTTPS server before its first model call via a
    /// lightweight `HEAD /` request with no API key, model name, or screenshot data.
    ///
    /// Loopback and non-HTTPS URLs return `false` immediately without sending traffic.
    /// Any HTTP response returns `true`; network/timeout failures return `false`.
    pub async fn warm(&self, base_url: &str) -> bool {
        let trimmed = base_url.trim();
        if trimmed.is_empty() {
            return false;
        }
        let Ok(parsed) = reqwest::Url::parse(trimmed) else {
            return false;
        };
        if parsed.scheme() != "https" {
            return false;
        }
        let Some(host) = parsed.host_str() else {
            return false;
        };
        if host.is_empty() || is_loopback_host(host) {
            return false;
        }
        let Ok(origin) = url_origin(trimmed) else {
            return false;
        };
        let Ok(client) = self.client(trimmed).await else {
            return false;
        };
        let root = format!("{origin}/");
        matches!(
            tokio::time::timeout(WARM_TIMEOUT, client.head(root).send()).await,
            Ok(Ok(_))
        )
    }

    /// POSTs a JSON payload and returns the decoded JSON object, mirroring `_http.py::post_json`.
    pub async fn post_json(
        &self,
        url: &str,
        headers: HeaderMap,
        payload: &Value,
        base_url: &str,
        timeout: Option<Duration>,
    ) -> Result<Value, OpenAICompatError> {
        let trimmed_base = base_url.trim();
        let owned_origin;
        let pool_key: &str = if trimmed_base.is_empty() {
            owned_origin = url_origin(url)?;
            &owned_origin
        } else {
            trimmed_base
        };
        let client = self.client(pool_key).await?;
        let host = extract_host(url);

        let mut req_builder = client.post(url).headers(headers).json(payload);
        if let Some(t) = timeout {
            req_builder = req_builder.timeout(t);
        }

        let resp = req_builder
            .send()
            .await
            .map_err(|e| OpenAICompatError::Transport(redact_provider_text(&e.to_string(), &[])))?;

        let status = resp.status().as_u16();
        let retry_after = parse_retry_after(
            resp.headers()
                .get(RETRY_AFTER)
                .and_then(|v| v.to_str().ok()),
        );
        let body = resp
            .bytes()
            .await
            .map_err(|e| OpenAICompatError::Transport(redact_provider_text(&e.to_string(), &[])))?;

        if status >= 400 {
            return Err(OpenAICompatError::HttpStatus {
                status,
                host,
                message: safe_error_text(&body, MAX_HTTP_ERROR_CHARS),
                retry_after,
            });
        }

        let data: Value = serde_json::from_slice(&body)
            .map_err(|_| OpenAICompatError::InvalidJson { host: host.clone() })?;
        if !data.is_object() {
            return Err(OpenAICompatError::UnexpectedResponse { host });
        }
        Ok(data)
    }

    /// POSTs `req.payload` and streams each SSE `data:` JSON object to `on_event` as it arrives.
    ///
    /// Mirrors `_http.py::sse_json`:
    /// - Marks `timing.mark_headers()` once HTTP response headers arrive.
    /// - Appends [`model_not_found_hint`] on HTTP 404 when `req.model_spec` is non-empty.
    /// - Supports an optional `is_last` predicate identifying a terminal event after which the
    ///   stream is handed off to [`finish_later`] immediately.
    /// - Hands off to [`finish_later`] on `data: [DONE]` so warm keep-alive sockets are reused.
    /// - Supports cooperative cancellation via `cancel` (`watch::Receiver<bool>`), dropping the
    ///   response immediately without draining when cancelled.
    pub async fn sse_json<L, F>(
        &self,
        req: SseJsonRequest<'_>,
        mut timing: Option<&mut StreamTiming>,
        mut cancel: Option<watch::Receiver<bool>>,
        mut is_last: Option<L>,
        mut on_event: F,
    ) -> Result<(), OpenAICompatError>
    where
        L: FnMut(&Value) -> bool,
        F: FnMut(Value, Option<&mut StreamTiming>) -> Result<(), OpenAICompatError>,
    {
        if is_cancelled(&cancel) {
            return Err(OpenAICompatError::Cancelled);
        }

        let trimmed_base = req.base_url.trim();
        let owned_origin;
        let pool_key: &str = if trimmed_base.is_empty() {
            owned_origin = url_origin(req.url)?;
            &owned_origin
        } else {
            trimmed_base
        };
        let client = self.client(pool_key).await?;
        let host = extract_host(req.url);

        let send_fut = client
            .post(req.url)
            .headers(req.headers)
            .json(req.payload)
            .send();

        let mut resp = await_with_cancel(send_fut, &mut cancel)
            .await?
            .map_err(|e| {
                OpenAICompatError::Transport(redact_provider_text(
                    &e.to_string(),
                    req.extra_secrets,
                ))
            })?;

        if let Some(t) = timing.as_deref_mut() {
            t.mark_headers();
        }

        let status = resp.status().as_u16();
        let content_type = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();

        if status >= 400 {
            let retry_after = parse_retry_after(
                resp.headers()
                    .get(RETRY_AFTER)
                    .and_then(|v| v.to_str().ok()),
            );
            let body = await_with_cancel(resp.bytes(), &mut cancel)
                .await?
                .map_err(|e| {
                    OpenAICompatError::Transport(redact_provider_text(
                        &e.to_string(),
                        req.extra_secrets,
                    ))
                })?;
            let mut message =
                safe_error_text_with_extras(&body, MAX_HTTP_ERROR_CHARS, req.extra_secrets);
            if status == 404 && !req.model_spec.is_empty() {
                message.push_str(&model_not_found_hint(req.model_spec));
            }
            return Err(OpenAICompatError::HttpStatus {
                status,
                host,
                message,
                retry_after,
            });
        }

        let mut parser = SseJsonParser::new();
        loop {
            if is_cancelled(&cancel) {
                return Err(OpenAICompatError::Cancelled);
            }
            let next_chunk = await_with_cancel(resp.chunk(), &mut cancel)
                .await?
                .map_err(|e| {
                    OpenAICompatError::Transport(redact_provider_text(
                        &e.to_string(),
                        req.extra_secrets,
                    ))
                })?;

            let Some(chunk) = next_chunk else {
                break;
            };

            let events = parser.push_chunk(&chunk)?;
            for ev in events {
                let terminal = is_last.as_mut().is_some_and(|pred| pred(&ev));
                if terminal {
                    finish_later(resp);
                    on_event(ev, timing.as_deref_mut())?;
                    return Ok(());
                }
                on_event(ev, timing.as_deref_mut())?;
            }

            if parser.is_done() {
                finish_later(resp);
                return Ok(());
            }
        }

        let trailing = parser.finish(&host, &content_type)?;
        for ev in trailing {
            on_event(ev, timing.as_deref_mut())?;
        }
        Ok(())
    }
}

fn is_cancelled(cancel: &Option<watch::Receiver<bool>>) -> bool {
    cancel.as_ref().is_some_and(|rx| *rx.borrow())
}

async fn await_with_cancel<T, Fut>(
    fut: Fut,
    cancel: &mut Option<watch::Receiver<bool>>,
) -> Result<T, OpenAICompatError>
where
    Fut: std::future::Future<Output = T>,
{
    let Some(rx) = cancel.as_mut() else {
        return Ok(fut.await);
    };
    if *rx.borrow() {
        return Err(OpenAICompatError::Cancelled);
    }
    tokio::select! {
        biased;
        _ = wait_until_cancelled(rx) => Err(OpenAICompatError::Cancelled),
        res = fut => Ok(res),
    }
}

async fn wait_until_cancelled(rx: &mut watch::Receiver<bool>) {
    loop {
        if *rx.borrow() {
            return;
        }
        if rx.changed().await.is_err() {
            // Sender dropped without setting true; wait forever so the request finishes normally.
            std::future::pending::<()>().await;
        }
    }
}

// ============================================================================
// OpenAI-Compatible Payload & SSE Event Parser (openai_compatible.py)
// ============================================================================

/// Builds the OpenAI-compatible `/chat/completions` streaming JSON payload.
///
/// Mirrors `openai_compatible.py::build_payload`:
/// - Images are encoded as `image_url` data URIs and prepended before the last `user` message's
///   text part (appending a trailing `user` message if the conversation does not end with one).
/// - Uses `temperature: 1` for Moonshot Kimi models (`kimi-*`), otherwise `0.2`.
/// - Requests streaming usage chunks via `stream_options: {"include_usage": true}`.
pub fn build_payload(
    model: &str,
    messages: &[Message],
    images: &[Frame],
    max_tokens: u32,
) -> Value {
    let mut out: Vec<Value> = Vec::with_capacity(messages.len() + usize::from(!images.is_empty()));
    for m in messages {
        let mut obj = Map::with_capacity(2);
        obj.insert(
            "role".to_string(),
            Value::String(m.role.as_str().to_string()),
        );
        obj.insert("content".to_string(), Value::String(m.content.clone()));
        out.push(Value::Object(obj));
    }

    if !images.is_empty() {
        let last_is_user = out
            .last()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            == Some("user");
        if !last_is_user {
            let mut user_msg = Map::with_capacity(2);
            user_msg.insert("role".to_string(), Value::String("user".to_string()));
            user_msg.insert("content".to_string(), Value::String(String::new()));
            out.push(Value::Object(user_msg));
        }
        if let Some(Value::Object(last)) = out.last_mut() {
            let text = match last.remove("content") {
                Some(Value::String(s)) => s,
                _ => String::new(),
            };
            let mut parts: Vec<Value> =
                Vec::with_capacity(images.len() + usize::from(!text.is_empty()));
            for frame in images {
                parts.push(json!({
                    "type": "image_url",
                    "image_url": {
                        "url": frame.data_url(),
                    }
                }));
            }
            if !text.is_empty() {
                parts.push(json!({
                    "type": "text",
                    "text": text,
                }));
            }
            last.insert("content".to_string(), Value::Array(parts));
        }
    }

    let temperature = if requires_unit_temperature(model) {
        json!(UNIT_TEMPERATURE)
    } else {
        json!(DEFAULT_TEMPERATURE)
    };

    json!({
        "model": model,
        "messages": out,
        "stream": true,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream_options": { "include_usage": true },
    })
}

/// Structured event emitted incrementally by [`OpenAICompatSseParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenAICompatStreamEvent {
    /// Non-empty assistant text delta (`choices[].delta.content`).
    TextDelta(String),
    /// Terminal `data: [DONE]` marker.
    Done,
}

/// Stateful OpenAI-compatible SSE parser tracking text deltas, timing, token counts,
/// provider-reported `usage.cost`, truncation (`finish_reason == "length"`), and inline errors.
#[derive(Debug)]
pub struct OpenAICompatSseParser {
    framing: SseJsonParser,
    pub timing: StreamTiming,
    vendor: String,
    api_key: Option<String>,
}

impl Default for OpenAICompatSseParser {
    fn default() -> Self {
        Self::new(DEFAULT_VENDOR, None)
    }
}

impl OpenAICompatSseParser {
    /// Creates a fresh OpenAI-compatible SSE parser anchored at `Instant::now()`.
    pub fn new(vendor: impl Into<String>, api_key: Option<String>) -> Self {
        Self {
            framing: SseJsonParser::new(),
            timing: StreamTiming::new(),
            vendor: vendor.into(),
            api_key,
        }
    }

    /// Returns `true` once `data: [DONE]` has been observed.
    pub fn is_done(&self) -> bool {
        self.framing.is_done()
    }

    /// Feeds raw SSE bytes and emits ordered [`OpenAICompatStreamEvent`] items.
    pub fn push_chunk(
        &mut self,
        chunk: &[u8],
    ) -> Result<Vec<OpenAICompatStreamEvent>, OpenAICompatError> {
        let json_events = self.framing.push_chunk(chunk)?;
        let mut out = Vec::new();
        for ev in json_events {
            self.handle_json_event(&ev, &mut out)?;
        }
        if self.framing.is_done() {
            self.timing.mark_done();
            out.push(OpenAICompatStreamEvent::Done);
        }
        Ok(out)
    }

    /// Finalizes the stream at EOF and updates `timing.done_at`.
    pub fn finish(
        &mut self,
        host: &str,
        content_type: &str,
    ) -> Result<Vec<OpenAICompatStreamEvent>, OpenAICompatError> {
        let was_done = self.framing.is_done();
        let json_events = self.framing.finish(host, content_type)?;
        let mut out = Vec::new();
        for ev in json_events {
            self.handle_json_event(&ev, &mut out)?;
        }
        if self.framing.is_done() && !was_done {
            out.push(OpenAICompatStreamEvent::Done);
        }
        self.timing.mark_done();
        Ok(out)
    }

    /// Applies one decoded SSE JSON event to `self.timing` and appends any text deltas to `out`.
    pub fn handle_json_event(
        &mut self,
        ev: &Value,
        out: &mut Vec<OpenAICompatStreamEvent>,
    ) -> Result<(), OpenAICompatError> {
        let key_opt = self.api_key.as_deref().filter(|k| !k.is_empty());
        let extra: &[&str] = key_opt.as_slice();
        apply_chat_completion_event(ev, &self.vendor, extra, &mut self.timing, |delta| {
            out.push(OpenAICompatStreamEvent::TextDelta(delta.to_string()));
        })
    }
}

fn apply_chat_completion_event<F>(
    ev: &Value,
    vendor: &str,
    extra_secrets: &[&str],
    timing: &mut StreamTiming,
    mut on_delta: F,
) -> Result<(), OpenAICompatError>
where
    F: FnMut(&str),
{
    if let Some(err) = ev.get("error") {
        let raw_msg = match err {
            Value::Object(map) => map.get("message").map(value_to_display).unwrap_or_default(),
            other => value_to_display(other),
        };
        let scrubbed = redact_provider_text(&raw_msg, extra_secrets);
        return Err(OpenAICompatError::ApiError {
            vendor: vendor.to_string(),
            message: truncate_chars(&scrubbed, MAX_STREAM_ERROR_CHARS),
        });
    }

    if let Some(choices) = ev.get("choices").and_then(Value::as_array) {
        for choice in choices {
            if let Some(text) = choice
                .get("delta")
                .and_then(|d| d.get("content"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                timing.mark_token();
                on_delta(text);
            }
            if choice.get("finish_reason").and_then(Value::as_str) == Some("length") {
                timing.truncated = true;
            }
        }
    }

    if let Some(usage) = ev.get("usage").and_then(Value::as_object) {
        if let Some(prompt_tokens) = usage.get("prompt_tokens").and_then(Value::as_u64) {
            timing.input_tokens = Some(prompt_tokens);
        }
        if let Some(completion_tokens) = usage.get("completion_tokens").and_then(Value::as_u64) {
            timing.output_tokens = Some(completion_tokens);
        }
        // Only non-negative finite numbers count (never bool, string, or null).
        if let Some(cost) = usage
            .get("cost")
            .and_then(Value::as_f64)
            .filter(|&c| c.is_finite() && c >= 0.0)
        {
            timing.cost_usd = Some(cost);
        }
    }

    Ok(())
}

// ============================================================================
// Configuration & Factory (openai_compatible.py::create)
// ============================================================================

/// Ollama thinking policy mirroring `[ollama] think = false | true | ["model", ...]` in Freefall.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum OllamaThinkPolicy {
    /// Thinking off for every Ollama model (default).
    #[default]
    Off,
    /// Thinking kept on for every Ollama model (`think = true`).
    All,
    /// Thinking kept on only for the listed exact Ollama model names (`think = ["qwen3-vl:8b"]`).
    Models(Vec<String>),
}

impl OllamaThinkPolicy {
    /// Returns `true` when configuration keeps Ollama thinking enabled for `model`.
    pub fn allows_thinking(&self, model: &str) -> bool {
        match self {
            Self::Off => false,
            Self::All => true,
            Self::Models(models) => models.iter().any(|m| m == model),
        }
    }
}

/// Default Freefall base URL for built-in OpenAI-compatible vendors.
pub fn default_base_url(vendor: &str) -> Option<&'static str> {
    match vendor {
        "ollama" => Some("http://localhost:11434/v1"),
        "lmstudio" => Some("http://localhost:1234/v1"),
        "vllm" | "openai-compatible" => Some("http://localhost:8000/v1"),
        "openrouter" => Some("https://openrouter.ai/api/v1"),
        "deepseek" => Some("https://api.deepseek.com"),
        "vercel" => Some("https://ai-gateway.vercel.sh/v1"),
        "openai" => Some("https://api.openai.com/v1"),
        _ => None,
    }
}

/// Typed configuration input for [`create`], mirroring the fields of Freefall's `Config`
/// read by `openai_compatible.py::create`.
#[derive(Clone)]
pub struct OpenAICompatConfig {
    /// Per-vendor base URLs (e.g. `"ollama" -> "http://localhost:11434/v1"`).
    pub base_urls: HashMap<String, String>,
    /// Per-vendor resolved API keys (never logged in `Debug`).
    pub api_keys: HashMap<String, String>,
    /// Vendors that own a dedicated key lookup entry instead of falling back to `"openai-compatible"`.
    pub key_vendors: Vec<String>,
    /// `[ollama] think` policy.
    pub ollama_think: OllamaThinkPolicy,
    /// Configured `reasoning_effort` value sent to non-think-off OpenAI-compatible servers.
    pub reasoning_effort: String,
}

impl Default for OpenAICompatConfig {
    fn default() -> Self {
        let mut base_urls = HashMap::new();
        for vendor in ["ollama", "lmstudio", "vllm", "openai-compatible"] {
            if let Some(url) = default_base_url(vendor) {
                base_urls.insert(vendor.to_string(), url.to_string());
            }
        }
        Self {
            base_urls,
            api_keys: HashMap::new(),
            key_vendors: DEDICATED_KEY_VENDORS
                .iter()
                .map(|&v| v.to_string())
                .collect(),
            ollama_think: OllamaThinkPolicy::Off,
            reasoning_effort: String::new(),
        }
    }
}

impl fmt::Debug for OpenAICompatConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let key_names: Vec<&str> = self.api_keys.keys().map(String::as_str).collect();
        f.debug_struct("OpenAICompatConfig")
            .field("base_urls", &self.base_urls)
            .field("api_key_vendors", &key_names)
            .field("key_vendors", &self.key_vendors)
            .field("ollama_think", &self.ollama_think)
            .field("reasoning_effort", &self.reasoning_effort)
            .finish()
    }
}

impl OpenAICompatConfig {
    /// Returns the resolved base URL for `vendor` with any trailing slash stripped.
    pub fn base_url(&self, vendor: &str) -> String {
        self.base_urls
            .get(vendor)
            .map(String::as_str)
            .or_else(|| default_base_url(vendor))
            .unwrap_or("")
            .trim()
            .trim_end_matches('/')
            .to_string()
    }

    /// Returns `true` when `vendor` has its own dedicated key slot (so it will not inherit
    /// `"openai-compatible"`'s key).
    pub fn has_key_vendor(&self, vendor: &str) -> bool {
        self.key_vendors.iter().any(|v| v == vendor)
    }

    /// Returns the non-empty API key configured for `vendor`, if any.
    pub fn api_key(&self, vendor: &str) -> Option<String> {
        self.api_keys.get(vendor).filter(|k| !k.is_empty()).cloned()
    }

    /// Returns `true` when Ollama thinking is kept on for `model`.
    pub fn ollama_think(&self, model: &str) -> bool {
        self.ollama_think.allows_thinking(model)
    }
}

/// Builds an [`OpenAICompatibleProvider`] from typed configuration, mirroring
/// `openai_compatible.py::create`.
pub fn create(
    model: impl Into<String>,
    config: &OpenAICompatConfig,
    vendor: &str,
) -> OpenAICompatibleProvider {
    let model = model.into();
    let vendor_name = if vendor.trim().is_empty() {
        DEFAULT_VENDOR
    } else {
        vendor.trim()
    };
    let key_vendor = if config.has_key_vendor(vendor_name) {
        vendor_name
    } else {
        DEFAULT_VENDOR
    };
    let base_url = config.base_url(vendor_name);
    let think_off = is_ollama(vendor_name, &base_url) && !config.ollama_think(&model);
    OpenAICompatibleProvider::new(model, config.api_key(key_vendor), base_url)
        .with_vendor(vendor_name)
        .with_think_off(think_off)
        .with_reasoning_effort(&config.reasoning_effort)
}

// ============================================================================
// OpenAICompatibleProvider (openai_compatible.py)
// ============================================================================

/// Final outcome of a completed OpenAI-compatible streaming request.
#[derive(Debug, Clone)]
pub struct StreamOutcome {
    pub text: String,
    pub timing: StreamTiming,
}

/// OpenAI-compatible `/v1/chat/completions` streaming provider adapter for Ollama, LM Studio,
/// vLLM, and any server speaking Chat Completions SSE.
#[derive(Clone)]
pub struct OpenAICompatibleProvider {
    vendor: String,
    model: String,
    name: String,
    api_key: Option<String>,
    base_url: String,
    think_off: bool,
    reasoning_effort: String,
    timing: StreamTiming,
    coordinate_space: CoordinateSpace,
    pool: HttpClientPool,
}

impl fmt::Debug for OpenAICompatibleProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAICompatibleProvider")
            .field("vendor", &self.vendor)
            .field("model", &self.model)
            .field("name", &self.name)
            .field(
                "api_key",
                &if self.has_api_key() {
                    "<redacted>"
                } else {
                    "<none>"
                },
            )
            .field("base_url", &self.base_url)
            .field("think_off", &self.think_off)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("coordinate_space", &self.coordinate_space)
            .finish()
    }
}

impl OpenAICompatibleProvider {
    /// Creates a new OpenAI-compatible provider with default vendor `"openai-compatible"`.
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
    ) -> Self {
        let model = model.into();
        let vendor = DEFAULT_VENDOR.to_string();
        let name = format!("{vendor}:{model}");
        let coordinate_space = model_space(&model);
        let base_url = base_url.into().trim().trim_end_matches('/').to_string();
        let api_key = api_key.filter(|k| !k.is_empty());
        Self {
            vendor,
            model,
            name,
            api_key,
            base_url,
            think_off: false,
            reasoning_effort: String::new(),
            timing: StreamTiming::new(),
            coordinate_space,
            pool: HttpClientPool::new(),
        }
    }

    /// Sets the vendor identifier (updating [`Self::name`] to `"{vendor}:{model}"`).
    pub fn with_vendor(mut self, vendor: impl Into<String>) -> Self {
        let v = vendor.into();
        if !v.is_empty() {
            self.vendor = v;
            self.name = format!("{}:{}", self.vendor, self.model);
        }
        self
    }

    /// Enables or disables Ollama thinking-off fields (`reasoning_effort: "none"`, `think: false`).
    pub fn with_think_off(mut self, think_off: bool) -> Self {
        self.think_off = think_off;
        self
    }

    /// Sets the configured `reasoning_effort` (trimmed; ignored when [`Self::think_off`] is true).
    pub fn with_reasoning_effort(mut self, effort: impl AsRef<str>) -> Self {
        self.reasoning_effort = effort.as_ref().trim().to_string();
        self
    }

    /// Injects a shared [`HttpClientPool`] so multiple adapters reuse keep-alive sockets.
    pub fn with_pool(mut self, pool: HttpClientPool) -> Self {
        self.pool = pool;
        self
    }

    /// Always `true`: OpenAI-compatible vision endpoints accept `image_url` data URIs.
    pub const fn supports_images(&self) -> bool {
        true
    }

    /// Always `false`: Chat Completions text + vision transport only.
    pub const fn supports_audio_in(&self) -> bool {
        false
    }

    /// Vendor name (e.g. `"openai-compatible"`, `"ollama"`, `"lmstudio"`, `"vllm"`).
    pub fn vendor(&self) -> &str {
        &self.vendor
    }

    /// Raw model identifier.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Qualified provider specification (`"{vendor}:{model}"`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Configured base URL with trailing slashes removed.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Whether Ollama thinking-off fields are injected into payloads.
    pub const fn think_off(&self) -> bool {
        self.think_off
    }

    /// Trimmed `reasoning_effort` configured for this provider.
    pub fn reasoning_effort(&self) -> &str {
        &self.reasoning_effort
    }

    /// Coordinate convention inferred from the model identifier.
    pub const fn coordinate_space(&self) -> CoordinateSpace {
        self.coordinate_space
    }

    /// Timing, token usage, cost, and truncation telemetry from the most recent stream call.
    pub fn timing(&self) -> &StreamTiming {
        &self.timing
    }

    /// Returns `true` when a non-empty API key is configured.
    pub fn has_api_key(&self) -> bool {
        self.api_key.as_deref().is_some_and(|k| !k.is_empty())
    }

    /// Returns a handle to the underlying [`HttpClientPool`].
    pub fn pool(&self) -> &HttpClientPool {
        &self.pool
    }

    /// Full `/chat/completions` endpoint URL.
    pub fn chat_completions_url(&self) -> String {
        format!("{}/chat/completions", self.base_url)
    }

    /// Builds request headers (`content-type: application/json`, plus sensitive
    /// `authorization: Bearer <key>` only when an API key is configured).
    ///
    /// Mirrors `OpenAICompatibleProvider.headers()`.
    pub fn headers(&self) -> Result<HeaderMap, OpenAICompatError> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        if let Some(key) = self.api_key.as_deref().filter(|k| !k.is_empty()) {
            let mut auth = HeaderValue::from_str(&format!("Bearer {key}")).map_err(|_| {
                OpenAICompatError::InvalidHeader(
                    "authorization header contains invalid bytes".to_string(),
                )
            })?;
            auth.set_sensitive(true);
            headers.insert(AUTHORIZATION, auth);
        }
        Ok(headers)
    }

    /// Builds the `/chat/completions` request payload with optional Ollama thinking-off or
    /// `reasoning_effort` fields.
    ///
    /// Mirrors `OpenAICompatibleProvider.payload()`.
    pub fn payload(&self, messages: &[Message], images: &[Frame], max_tokens: u32) -> Value {
        let mut payload = build_payload(&self.model, messages, images, max_tokens);
        if let Some(obj) = payload.as_object_mut() {
            if self.think_off {
                for (k, v) in ollama_think_off_fields() {
                    obj.insert(k, v);
                }
            } else if !self.reasoning_effort.is_empty() {
                obj.insert(
                    "reasoning_effort".to_string(),
                    Value::String(self.reasoning_effort.clone()),
                );
            }
        }
        payload
    }

    /// Pre-warms DNS, TCP, and TLS for remote HTTPS endpoints without sending credentials or data.
    pub async fn warm(&self) -> bool {
        self.pool.warm(&self.base_url).await
    }

    /// Streams a chat completion, invoking `on_delta` for each non-empty text delta as it arrives.
    pub async fn stream<F>(
        &mut self,
        messages: &[Message],
        images: &[Frame],
        max_tokens: u32,
        on_delta: F,
    ) -> Result<StreamOutcome, OpenAICompatError>
    where
        F: FnMut(&str),
    {
        self.stream_with_cancel(messages, images, &[], max_tokens, None, on_delta)
            .await
    }

    /// Streams a chat completion with cooperative cancellation (`watch::Receiver<bool>`).
    ///
    /// `tools` is accepted for Freefall `Provider.stream` signature parity and is ignored on the
    /// base OpenAI-compatible line-command transport.
    pub async fn stream_with_cancel<F>(
        &mut self,
        messages: &[Message],
        images: &[Frame],
        _tools: &[ToolSpec],
        max_tokens: u32,
        cancel: Option<watch::Receiver<bool>>,
        mut on_delta: F,
    ) -> Result<StreamOutcome, OpenAICompatError>
    where
        F: FnMut(&str),
    {
        if self.base_url.is_empty() {
            return Err(OpenAICompatError::MissingBaseUrl {
                vendor: self.vendor.clone(),
            });
        }

        let headers = self.headers()?;
        let payload = self.payload(messages, images, max_tokens);
        let url = self.chat_completions_url();
        let vendor = &self.vendor;
        let key_opt = self.api_key.as_deref().filter(|k| !k.is_empty());
        let extra_secrets: &[&str] = key_opt.as_slice();

        let mut timing = StreamTiming::new();
        let mut collected = String::new();

        let sse_req = SseJsonRequest {
            url: &url,
            headers,
            payload: &payload,
            base_url: &self.base_url,
            model_spec: &self.name,
            extra_secrets,
        };

        let result = self
            .pool
            .sse_json(
                sse_req,
                Some(&mut timing),
                cancel,
                None::<fn(&Value) -> bool>,
                |ev, t| {
                    if let Some(timing_ref) = t {
                        apply_chat_completion_event(
                            &ev,
                            vendor,
                            extra_secrets,
                            timing_ref,
                            |text| {
                                collected.push_str(text);
                                on_delta(text);
                            },
                        )
                    } else {
                        Ok(())
                    }
                },
            )
            .await;

        match result {
            Ok(()) => {
                timing.mark_done();
                self.timing = timing.clone();
                Ok(StreamOutcome {
                    text: collected,
                    timing,
                })
            }
            Err(err) => {
                self.timing = timing;
                Err(err)
            }
        }
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn spawn_http_once(
        status_line: &'static str,
        extra_headers: &'static str,
        body: Vec<u8>,
    ) -> (String, tokio::task::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept");
            let mut req_buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut header_end = None;
            let mut content_length = 0usize;
            loop {
                let n = socket.read(&mut tmp).await.expect("read");
                if n == 0 {
                    break;
                }
                req_buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none()
                    && let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    header_end = Some(pos + 4);
                    let hdr_text = String::from_utf8_lossy(&req_buf[..pos]);
                    for line in hdr_text.lines() {
                        if let Some((k, v)) = line.split_once(':')
                            && k.trim().eq_ignore_ascii_case("content-length")
                        {
                            content_length = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                if let Some(end) = header_end
                    && req_buf.len() >= end + content_length
                {
                    break;
                }
            }
            let response = format!(
                "HTTP/1.1 {status_line}\r\n{extra_headers}Content-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            socket
                .write_all(response.as_bytes())
                .await
                .expect("write hdr");
            socket.write_all(&body).await.expect("write body");
            let _ = socket.shutdown().await;
            String::from_utf8_lossy(&req_buf).into_owned()
        });
        (format!("http://127.0.0.1:{}", addr.port()), handle)
    }

    #[test]
    fn loopback_detection_covers_ipv4_ipv6_mapped_and_fqdn() {
        for host in [
            "localhost",
            "LOCALHOST.",
            "localhost.",
            "127.0.0.1",
            "127.9.9.9",
            "::1",
            "[::1]",
            "::ffff:127.0.0.1",
            "[::ffff:127.0.0.1]",
            "::ffff:7f00:1",
        ] {
            assert!(is_loopback_host(host), "expected loopback for {host}");
        }
        for host in [
            "",
            "localhost.example.com",
            "10.0.0.1",
            "::ffff:10.0.0.1",
            "8.8.8.8",
            "example.com.",
        ] {
            assert!(!is_loopback_host(host), "expected non-loopback for {host}");
        }
        assert!(is_loopback_url("http://[::ffff:127.0.0.1]:8080/v1"));
        assert!(is_loopback_url("http://localhost.:11434/v1"));
        assert!(!is_loopback_url("https://localhost.example.com/v1"));
    }

    #[test]
    fn timeout_for_and_origin_extraction() {
        assert_eq!(
            timeout_for("http://127.0.0.1:11434/v1/chat/completions"),
            HttpTimeoutConfig::LOCAL
        );
        assert_eq!(
            timeout_for("http://[::1]:8000/v1"),
            HttpTimeoutConfig::LOCAL
        );
        assert_eq!(
            timeout_for("https://api.openai.com/v1/chat/completions"),
            HttpTimeoutConfig::DEFAULT
        );
        assert_eq!(timeout_for("not-a-url"), HttpTimeoutConfig::DEFAULT);

        assert_eq!(
            url_origin("http://localhost:8080/v1/chat?model=test").unwrap(),
            "http://localhost:8080"
        );
        assert_eq!(
            url_origin("http://[::1]:8080/v1/chat?model=test").unwrap(),
            "http://[::1]:8080"
        );
        assert_eq!(
            url_origin("https://openrouter.ai/api/v1/chat/completions").unwrap(),
            "https://openrouter.ai"
        );
    }

    #[test]
    fn model_space_matches_freefall_rules() {
        assert_eq!(model_space("qwen3-vl:8b"), CoordinateSpace::Norm1000);
        assert_eq!(model_space("qwen/qwen3-vl-8b"), CoordinateSpace::Norm1000);
        assert_eq!(model_space("qwen/qwen3.5-9b"), CoordinateSpace::Norm1000);
        assert_eq!(model_space("holo3:latest"), CoordinateSpace::Norm1000);
        assert_eq!(model_space("org/holo-3.1-7b"), CoordinateSpace::Norm1000);
        assert_eq!(
            model_space("google/gemini-3.1-flash-lite"),
            CoordinateSpace::Norm1000
        );
        assert_eq!(model_space("qwen2.5-vl:7b"), CoordinateSpace::Pixels);
        assert_eq!(model_space("holo-3.bad"), CoordinateSpace::Pixels);
        assert_eq!(model_space("llama3.2-vision"), CoordinateSpace::Pixels);
    }

    #[test]
    fn unit_temperature_only_for_kimi_models() {
        let msgs = vec![Message::system("sys"), Message::user("do it")];
        let frame = Frame::jpeg(b"jpg".to_vec(), 4, 2, 0.0);

        let p1 = build_payload("kimi-k2.5", &msgs, std::slice::from_ref(&frame), 256);
        assert_eq!(p1["temperature"], json!(1));

        let p2 = build_payload(
            "moonshotai/kimi-k2.7-code-highspeed",
            &msgs,
            std::slice::from_ref(&frame),
            256,
        );
        assert_eq!(p2["temperature"], json!(1));

        let p3 = build_payload("qwen/qwen3.5-9b", &msgs, &[frame], 256);
        assert_eq!(p3["temperature"], json!(0.2));
    }

    #[test]
    fn build_payload_attaches_images_to_last_user_or_appends_user() {
        let frame = Frame::jpeg(b"\xff\xd8jpg".to_vec(), 320, 200, 0.0);

        // Existing trailing user message gets image_url before text.
        let p = build_payload(
            "llava",
            &[Message::system("sys"), Message::user("click Apply")],
            std::slice::from_ref(&frame),
            128,
        );
        let parts = p["messages"][1]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["type"], "image_url");
        assert!(
            parts[0]["image_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/jpeg;base64,")
        );
        assert_eq!(parts[1], json!({ "type": "text", "text": "click Apply" }));
        assert_eq!(p["stream"], json!(true));
        assert_eq!(p["stream_options"], json!({ "include_usage": true }));

        // No trailing user message -> appends a user message with only image parts.
        let p2 = build_payload("llava", &[Message::system("sys")], &[frame], 128);
        assert_eq!(p2["messages"].as_array().unwrap().len(), 2);
        assert_eq!(p2["messages"][1]["role"], "user");
        assert_eq!(p2["messages"][1]["content"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn ollama_detection_and_thinking_policy() {
        assert!(is_ollama("ollama", "http://192.168.1.4:11434/v1"));
        assert!(is_ollama("openai-compatible", "http://127.0.0.1:11434/v1"));
        assert!(is_ollama("openai-compatible", "http://localhost:11434/v1"));
        assert!(is_ollama("openai-compatible", "http://[::1]:11434/v1"));
        assert!(!is_ollama("openai-compatible", "http://127.0.0.1:8000/v1"));
        assert!(!is_ollama("lmstudio", "http://localhost:1234/v1"));
        assert!(!is_ollama(
            "openai-compatible",
            "https://example.com:11434/v1"
        ));

        // Default Ollama config disables thinking even when reasoning_effort is set.
        let mut cfg = OpenAICompatConfig {
            reasoning_effort: "high".to_string(),
            ..Default::default()
        };
        let p = create("qwen3-vl:8b", &cfg, "ollama");
        let body = p.payload(&[Message::user("hi")], &[], 10);
        assert_eq!(body["reasoning_effort"], "none");
        assert_eq!(body["think"], json!(false));

        // Keeping Ollama thinking on lets configured reasoning_effort through.
        cfg.ollama_think = OllamaThinkPolicy::All;
        cfg.reasoning_effort = "low".to_string();
        let p_on = create("qwen3-vl:8b", &cfg, "ollama");
        let body_on = p_on.payload(&[Message::user("hi")], &[], 10);
        assert_eq!(body_on["reasoning_effort"], "low");
        assert!(body_on.get("think").is_none());

        // Per-model allowlist keeps thinking on only for listed models.
        cfg.ollama_think = OllamaThinkPolicy::Models(vec!["qwen3-vl:8b".to_string()]);
        cfg.reasoning_effort.clear();
        let listed = create("qwen3-vl:8b", &cfg, "ollama").payload(&[Message::user("hi")], &[], 10);
        assert!(listed.get("think").is_none());
        assert!(listed.get("reasoning_effort").is_none());
        let unlisted = create("gemma4:4b", &cfg, "ollama").payload(&[Message::user("hi")], &[], 10);
        assert_eq!(unlisted["think"], json!(false));
        assert_eq!(unlisted["reasoning_effort"], "none");
    }

    #[test]
    fn create_isolates_ollama_key_from_openai_compatible_key() {
        let mut cfg = OpenAICompatConfig::default();
        cfg.api_keys.insert(
            "openai-compatible".to_string(),
            "generic-compat-secret-key".to_string(),
        );

        // Ollama must NOT receive OPENAI_COMPATIBLE_API_KEY.
        let ollama = create("qwen2.5vl:7b", &cfg, "ollama");
        assert!(!ollama.has_api_key());
        assert!(ollama.headers().unwrap().get(AUTHORIZATION).is_none());

        // lmstudio falls back to openai-compatible key.
        let lmstudio = create("qwen", &cfg, "lmstudio");
        assert_eq!(
            lmstudio.headers().unwrap().get(AUTHORIZATION).unwrap(),
            "Bearer generic-compat-secret-key"
        );

        // OLLAMA_API_KEY reaches ollama only.
        cfg.api_keys.clear();
        cfg.api_keys
            .insert("ollama".to_string(), "ollama-dedicated-secret".to_string());
        let ollama_auth = create("qwen2.5vl:7b", &cfg, "ollama");
        assert_eq!(
            ollama_auth.headers().unwrap().get(AUTHORIZATION).unwrap(),
            "Bearer ollama-dedicated-secret"
        );
        let vllm = create("m", &cfg, "vllm");
        assert!(vllm.headers().unwrap().get(AUTHORIZATION).is_none());
    }

    #[test]
    fn reasoning_effort_reaches_compatible_servers_only_when_configured() {
        let cfg = OpenAICompatConfig::default();
        for vendor in ["openai-compatible", "lmstudio", "vllm"] {
            let body = create("m", &cfg, vendor).payload(&[Message::user("hi")], &[], 10);
            assert!(body.get("reasoning_effort").is_none(), "{vendor}");
            assert!(body.get("think").is_none(), "{vendor}");
        }

        let cfg_eff = OpenAICompatConfig {
            reasoning_effort: " none ".to_string(),
            ..Default::default()
        };
        for vendor in ["openai-compatible", "lmstudio", "vllm"] {
            let body = create("m", &cfg_eff, vendor).payload(&[Message::user("hi")], &[], 10);
            assert_eq!(body["reasoning_effort"], "none", "{vendor}");
            assert!(body.get("think").is_none(), "{vendor}");
        }
    }

    #[test]
    fn sse_parser_edge_cases_match_freefall_suite() {
        // Comments alone -> NoStreamEvents.
        let mut p = OpenAICompatSseParser::default();
        assert!(p.push_chunk(b": keepalive\n\n").unwrap().is_empty());
        let err = p
            .finish("example.invalid", "text/event-stream; charset=utf-8")
            .unwrap_err();
        assert!(matches!(
            err,
            OpenAICompatError::NoStreamEvents { ref host, ref content_type }
            if host == "example.invalid" && content_type == "text/event-stream"
        ));

        // Empty [DONE] stream finishes cleanly without text.
        let mut p = OpenAICompatSseParser::default();
        let evs = p.push_chunk(b"data: [DONE]\n\n").unwrap();
        assert_eq!(evs, vec![OpenAICompatStreamEvent::Done]);
        assert!(
            p.finish("example.invalid", "text/event-stream")
                .unwrap()
                .is_empty()
        );

        // Multiline JSON with comments, CRLF, nested data, and trailing events after [DONE].
        let body = concat!(
            "event: message\r\n",
            "data: {\"choices\": [\r\n",
            ": keepalive\r\n",
            "data: {\"delta\": {\"content\": \"hello\"}}\r\n",
            "data:]}\r\n\r\n",
            "data: [DONE]\r\n\r\n",
            "data: {\"choices\": [{\"delta\": {\"content\": \"ignored\"}}]}\r\n\r\n",
        );
        let mut p = OpenAICompatSseParser::default();
        let mut texts = Vec::new();
        // Feed 1 byte at a time to stress split-CRLF and chunk boundaries.
        for b in body.as_bytes() {
            for ev in p.push_chunk(std::slice::from_ref(b)).unwrap() {
                if let OpenAICompatStreamEvent::TextDelta(t) = ev {
                    texts.push(t);
                }
            }
        }
        p.finish("example.invalid", "text/event-stream").unwrap();
        assert_eq!(texts, vec!["hello"]);

        // Blank line discards incomplete JSON; EOF keeps last multi-line event without trailing LF.
        let body2 = b"data: {\"choices\":\n\ndata: {\"choices\":\ndata: [{\"delta\": {\"content\": \"last\"}}]}";
        let mut p = OpenAICompatSseParser::default();
        let mut evs = p.push_chunk(body2).unwrap();
        evs.extend(p.finish("example.invalid", "text/event-stream").unwrap());
        assert_eq!(
            evs,
            vec![OpenAICompatStreamEvent::TextDelta("last".to_string())]
        );

        // Single-line events without blank separators.
        let body3 = concat!(
            "data: {\"choices\": [{\"delta\": {\"content\": \"one\"}}]}\n",
            "data: {\"choices\": [{\"delta\": {\"content\": \"two\"}}]}\n",
            "data: [DONE]\n",
        );
        let mut p = OpenAICompatSseParser::default();
        let evs = p.push_chunk(body3.as_bytes()).unwrap();
        assert_eq!(
            evs,
            vec![
                OpenAICompatStreamEvent::TextDelta("one".to_string()),
                OpenAICompatStreamEvent::TextDelta("two".to_string()),
                OpenAICompatStreamEvent::Done,
            ]
        );

        // Bad non-JSON line does not hide the next complete JSON object.
        let body4 =
            b"data: not-json\ndata: {\"choices\": [{\"delta\": {\"content\": \"ok\"}}]}\n\n";
        let mut p = OpenAICompatSseParser::default();
        let evs = p.push_chunk(body4).unwrap();
        assert_eq!(
            evs,
            vec![OpenAICompatStreamEvent::TextDelta("ok".to_string())]
        );
    }

    #[test]
    fn usage_cost_and_truncation_tracking() {
        let cases: &[(Value, Option<f64>)] = &[
            (json!(0.000412), Some(0.000412)),
            (json!(0), Some(0.0)),
            (json!(null), None),
            (json!("0.01"), None),
            (json!(-1), None),
            (json!(true), None),
        ];
        for (cost_val, expected) in cases {
            let ev = json!({
                "choices": [{ "delta": { "content": "hi" }, "finish_reason": "length" }],
                "usage": { "prompt_tokens": 110, "completion_tokens": 14, "cost": cost_val },
            });
            let line = format!("data: {ev}\n\ndata: [DONE]\n\n");
            let mut p = OpenAICompatSseParser::default();
            p.push_chunk(line.as_bytes()).unwrap();
            assert_eq!(p.timing.input_tokens, Some(110));
            assert_eq!(p.timing.output_tokens, Some(14));
            assert!(p.timing.truncated);
            assert_eq!(p.timing.cost_usd, *expected, "cost_val={cost_val}");
        }
    }

    #[test]
    fn safe_error_text_scrubs_secrets_and_drops_extra_fields() {
        let body = br#"{"error":{"message":"invalid key sk-proj-0123456789abcdef0123456789","code":"invalid_api_key"},"user_id":"secret_acct_999"}"#;
        let msg = safe_error_text(body, MAX_HTTP_ERROR_CHARS);
        assert!(!msg.contains("sk-proj-0123456789abcdef0123456789"));
        assert!(!msg.contains("secret_acct_999"));
        assert!(msg.contains("(invalid_api_key)"));

        // Nested array error shape (Gemini/proxy style).
        let arr_body = br#"[{"error":{"message":"quota exceeded","status":429}}]"#;
        let arr_msg = safe_error_text(arr_body, MAX_HTTP_ERROR_CHARS);
        assert_eq!(arr_msg, "quota exceeded (429)");
    }

    #[test]
    fn retry_after_blip_delay_and_unreadable_reply() {
        assert_eq!(
            parse_retry_after(Some("2.5")),
            Some(Duration::from_millis(2500))
        );
        assert_eq!(parse_retry_after(Some("0")), Some(Duration::ZERO));
        assert_eq!(parse_retry_after(Some("-1")), None);
        assert_eq!(
            parse_retry_after(Some("Wed, 21 Oct 2026 07:28:00 GMT")),
            None
        );

        let e429 = OpenAICompatError::HttpStatus {
            status: 429,
            host: "api.example".to_string(),
            message: "slow down".to_string(),
            retry_after: Some(Duration::from_secs(30)),
        };
        assert_eq!(e429.blip_delay(), Some(BLIP_MAX_WAIT));
        assert_eq!(
            e429.next_step(),
            Some("Wait a minute or pick another model.")
        );

        let e401 = OpenAICompatError::HttpStatus {
            status: 401,
            host: "api.example".to_string(),
            message: "bad key".to_string(),
            retry_after: None,
        };
        assert_eq!(e401.blip_delay(), None);
        assert!(e401.next_step().unwrap().contains("Re-enter the key"));

        let xml_err = OpenAICompatError::ApiError {
            vendor: "ollama".to_string(),
            message: "XML syntax error on line 3: unexpected EOF".to_string(),
        };
        assert!(xml_err.is_unreadable_reply());
    }

    #[test]
    fn debug_never_leaks_api_key() {
        let secret = "super-secret-provider-token-987654";
        let provider = OpenAICompatibleProvider::new(
            "qwen3-vl:8b",
            Some(secret.to_string()),
            "http://127.0.0.1:11434/v1",
        );
        let rendered = format!("{provider:?}");
        assert!(!rendered.contains(secret));
        assert!(rendered.contains("<redacted>"));
    }

    #[tokio::test]
    async fn end_to_end_loopback_sse_stream_and_404_hint() {
        let sse_body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"click 10 \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"20\\n\"}}],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":5,\"cost\":0.001}}\n\n",
            "data: [DONE]\n\n",
        );
        let (base, handle) = spawn_http_once(
            "200 OK",
            "Content-Type: text/event-stream\r\n",
            sse_body.as_bytes().to_vec(),
        )
        .await;

        let mut provider = OpenAICompatibleProvider::new(
            "qwen3-vl:8b",
            Some("tok-test-1234567890".to_string()),
            format!("{base}/v1"),
        )
        .with_vendor("ollama")
        .with_think_off(true);

        let mut chunks = Vec::new();
        let outcome = provider
            .stream(&[Message::user("click it")], &[], 64, |delta| {
                chunks.push(delta.to_string());
            })
            .await
            .expect("stream succeeds");

        let raw_req = handle.await.expect("server join");
        assert!(raw_req.starts_with("POST /v1/chat/completions HTTP/1.1"));
        assert!(
            raw_req
                .to_ascii_lowercase()
                .contains("authorization: bearer tok-test-1234567890")
        );
        assert_eq!(chunks, vec!["click 10 ", "20\n"]);
        assert_eq!(outcome.text, "click 10 20\n");
        assert_eq!(outcome.timing.input_tokens, Some(12));
        assert_eq!(outcome.timing.output_tokens, Some(5));
        assert_eq!(outcome.timing.cost_usd, Some(0.001));
        assert!(outcome.timing.headers_at.is_some());
        assert!(outcome.timing.first_token_at.is_some());
        assert!(outcome.timing.done_at.is_some());

        // HTTP 404 appends model_not_found_hint with vendor and model_spec.
        let (base404, handle404) = spawn_http_once(
            "404 Not Found",
            "Content-Type: application/json\r\n",
            br#"{"error":{"message":"model not found"}}"#.to_vec(),
        )
        .await;
        let mut p404 = OpenAICompatibleProvider::new("missing:7b", None, format!("{base404}/v1"))
            .with_vendor("ollama");
        let err = p404
            .stream(&[Message::user("hi")], &[], 16, |_| {})
            .await
            .unwrap_err();
        let _ = handle404.await;
        let rendered = err.to_string();
        assert_eq!(err.status(), Some(404));
        assert!(rendered.contains("ollama:missing:7b"));
        assert!(rendered.contains("provider = \"ollama:<model name>\""));
    }

    #[tokio::test]
    async fn post_json_validates_objects_and_warm_skips_loopback() {
        let (base, handle) = spawn_http_once(
            "200 OK",
            "Content-Type: application/json\r\n",
            br#"{"ok":true}"#.to_vec(),
        )
        .await;
        let pool = HttpClientPool::new();
        let val = pool
            .post_json(
                &format!("{base}/v1/chat"),
                HeaderMap::new(),
                &json!({"q": 1}),
                &base,
                None,
            )
            .await
            .expect("post_json ok");
        let _ = handle.await;
        assert_eq!(val, json!({"ok": true}));

        // Reject invalid HTML response.
        let (base_bad, handle_bad) = spawn_http_once(
            "200 OK",
            "Content-Type: text/html\r\n",
            b"<html>bad gateway</html>".to_vec(),
        )
        .await;
        let err = pool
            .post_json(
                &format!("{base_bad}/v1/test"),
                HeaderMap::new(),
                &json!({}),
                &base_bad,
                None,
            )
            .await
            .unwrap_err();
        let _ = handle_bad.await;
        assert!(matches!(err, OpenAICompatError::InvalidJson { .. }));

        // warm() skips loopback and non-HTTPS URLs without touching the network.
        assert!(!pool.warm("").await);
        assert!(!pool.warm("http://127.0.0.1:11434/v1").await);
        assert!(!pool.warm("https://localhost:8443/v1").await);
        assert!(!pool.warm("http://api.example.com/v1").await);

        pool.close_all().await;
        assert!(pool.is_empty().await);
    }

    #[tokio::test]
    async fn cooperative_cancellation_aborts_before_request() {
        let (tx, rx) = watch::channel(true);
        let _keep = tx;
        let mut provider = OpenAICompatibleProvider::new("test", None, "http://127.0.0.1:9/v1");
        let err = provider
            .stream_with_cancel(&[Message::user("hi")], &[], &[], 32, Some(rx), |_| {})
            .await
            .unwrap_err();
        assert!(matches!(err, OpenAICompatError::Cancelled));
    }

    #[tokio::test]
    async fn sse_json_is_last_stops_early_and_post_json_rejects_non_object() {
        let sse_body = concat!(
            "data: {\"seq\":1}\n\n",
            "data: {\"seq\":2,\"final\":true}\n\n",
            "data: {\"seq\":3}\n\n",
        );
        let (base, handle) = spawn_http_once(
            "200 OK",
            "Content-Type: text/event-stream\r\n",
            sse_body.as_bytes().to_vec(),
        )
        .await;
        let pool = HttpClientPool::new();
        let mut timing = StreamTiming::new();
        let mut seen = Vec::new();
        let url = format!("{base}/v1/stream");
        let payload = json!({});
        pool.sse_json(
            SseJsonRequest {
                url: &url,
                headers: HeaderMap::new(),
                payload: &payload,
                base_url: &base,
                model_spec: "",
                extra_secrets: &[],
            },
            Some(&mut timing),
            None,
            Some(|ev: &Value| ev.get("final").and_then(Value::as_bool) == Some(true)),
            |ev, _| {
                seen.push(ev["seq"].as_u64().unwrap());
                Ok(())
            },
        )
        .await
        .expect("sse_json early stop ok");
        let _ = handle.await;
        assert_eq!(seen, vec![1, 2]);
        assert!(timing.headers_at.is_some());

        // Non-object JSON array triggers UnexpectedResponse.
        let (base_arr, handle_arr) = spawn_http_once(
            "200 OK",
            "Content-Type: application/json\r\n",
            b"[1, 2, 3]".to_vec(),
        )
        .await;
        let err = pool
            .post_json(
                &format!("{base_arr}/v1/list"),
                HeaderMap::new(),
                &json!({}),
                &base_arr,
                None,
            )
            .await
            .unwrap_err();
        let _ = handle_arr.await;
        assert!(matches!(err, OpenAICompatError::UnexpectedResponse { .. }));
    }
}
