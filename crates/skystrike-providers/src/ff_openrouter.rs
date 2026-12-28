//! Pure-Rust OpenRouter multimodal vision SSE streaming adapter.
//!
//! Clean-room Rust implementation of Freefall's `providers/openrouter.py` together with its
//! inherited `providers/openai_compatible.py`, `providers/_http.py`, `providers/base.py`, and
//! `commands.py::model_space` semantics:
//! - Default `reasoning: {"enabled": false}` for lowest first-token latency.
//! - Automatic single-shot retry on HTTP 400 `"Reasoning is mandatory"` with
//!   `reasoning: {"effort": "low", "exclude": true}` and `max_tokens + REASONING_HEADROOM`,
//!   remembered in `reasoning_required` for all subsequent turns.
//! - Never retries after any text delta has been yielded, on non-400 status codes, on unrelated
//!   400 messages, or on a second refusal.
//! - Sends `x-title: Freefall`, `authorization: Bearer <key>` (marked sensitive), and
//!   `usage: {"include": true}` on every chat completions request.
//! - Uses `temperature: 1` for Moonshot Kimi models (`kimi-*`) and `0.2` for all other models.
//! - Incremental, zero-buffering SSE framing with multi-line JSON reassembly, `data: [DONE]`
//!   termination, and background tail-drain (`HttpKeepAlivePool::finish_later`) to recycle warm
//!   TLS sockets.
//! - Credential-redacted HTTP and SSE error extraction, `Retry-After` / blip backoff helpers,
//!   cooperative cancellation (`tokio::sync::watch`), TLS pre-warming, and public `/models`
//!   discovery (no API key required).

use std::fmt;
use std::time::{Duration, Instant};

use base64::Engine;
use reqwest::header::{
    AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue, RETRY_AFTER,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use skyproto::transport::{
    HTTP_KEEPALIVE_SECS, HTTP_LOCAL_READ_TIMEOUT_SECS, HTTP_REMOTE_READ_TIMEOUT_SECS,
    HttpKeepAlivePool, is_loopback_url, url_origin,
};
use thiserror::Error;
use tokio::sync::watch;

use crate::ProviderError;
use crate::router::redact_provider_text;

/// Provider vendor identifier for OpenRouter.
pub const VENDOR: &str = "openrouter";
/// Default OpenRouter OpenAI-compatible REST base URL.
pub const DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/v1";
/// Default visible output token budget when not explicitly specified.
pub const DEFAULT_MAX_TOKENS: u32 = 800;

/// Reasoning tokens a mandatory-reasoning model may spend at effort `"low"` on top of the
/// turn's own `max_tokens`. Billed only when used.
pub const REASONING_HEADROOM: u32 = 2048;
/// Reasoning effort level used when OpenRouter refuses `reasoning: {"enabled": false}`.
pub const MANDATORY_REASONING_EFFORT: &str = "low";

/// Value sent in the `x-title` header on OpenRouter requests.
pub const OPENROUTER_TITLE: &str = "Freefall";
/// Default `User-Agent` header sent on OpenRouter HTTP requests.
pub const USER_AGENT: &str = "skystrike-freefall/0.4";

/// Default sampling temperature for OpenAI-compatible vision requests.
pub const DEFAULT_TEMPERATURE: f64 = 0.2;
/// Required unit sampling temperature for Moonshot Kimi models (`kimi-*`).
pub const UNIT_TEMPERATURE: u32 = 1;

/// Default retry delay for transient HTTP/network blips.
pub const BLIP_WAIT: Duration = Duration::from_secs(1);
/// Maximum retry delay honored from a server `Retry-After` header.
pub const BLIP_MAX_WAIT: Duration = Duration::from_secs(5);

/// Maximum character length of scrubbed HTTP error messages.
pub const MAX_ERROR_BODY_CHARS: usize = 400;
/// Maximum character length of scrubbed inline SSE error messages.
pub const MAX_STREAM_ERROR_CHARS: usize = 200;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const WARM_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_SSE_LINE_BYTES: usize = 4 * 1024 * 1024;
const HEADER_X_TITLE: HeaderName = HeaderName::from_static("x-title");

/// Coordinate convention used by a model family when emitting click coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CoordinateSpace {
    /// Screenshot pixel coordinates.
    Pixels,
    /// Normalized `0..=1000` grid coordinates.
    Norm1000,
}

impl CoordinateSpace {
    /// Returns the wire/display label matching Freefall's `commands.py`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pixels => "pixels",
            Self::Norm1000 => "norm1000",
        }
    }
}

/// Determines the coordinate convention by model id for multi-vendor gateways like OpenRouter.
///
/// Matches Freefall's `commands.py::model_space`:
/// - `qwen3-vl`, `qwen3.5`, and `holo3` / `holo-3` (with optional `.N` minor) at the leaf model
///   name followed by end-of-string, `:`, or `-` use `Norm1000`.
/// - Any model containing `"gemini"` (case-insensitive) uses `Norm1000`.
/// - Everything else (including `qwen2.5-vl`) uses `Pixels`.
pub fn model_space(model: &str) -> CoordinateSpace {
    let leaf = model.rsplit('/').next().unwrap_or(model);
    if has_norm1000_name_prefix(leaf) || contains_ascii_case_insensitive(model, b"gemini") {
        CoordinateSpace::Norm1000
    } else {
        CoordinateSpace::Pixels
    }
}

fn strip_ascii_prefix_ignore_case<'a>(s: &'a str, prefix: &[u8]) -> Option<&'a str> {
    let bytes = s.as_bytes();
    if bytes.len() >= prefix.len() && bytes[..prefix.len()].eq_ignore_ascii_case(prefix) {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

fn contains_ascii_case_insensitive(haystack: &str, needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack
        .as_bytes()
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

fn has_norm1000_name_prefix(name: &str) -> bool {
    let rest = if let Some(after) = strip_ascii_prefix_ignore_case(name, b"qwen3-vl")
        .or_else(|| strip_ascii_prefix_ignore_case(name, b"qwen3.5"))
    {
        after
    } else if let Some(after_holo) = strip_ascii_prefix_ignore_case(name, b"holo-3")
        .or_else(|| strip_ascii_prefix_ignore_case(name, b"holo3"))
    {
        if let Some(after_dot) = after_holo.strip_prefix('.') {
            let digits = after_dot.bytes().take_while(|b| b.is_ascii_digit()).count();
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
/// HTTP 400 `"only 1 is allowed"` to any temperature other than `1`.
pub fn requires_unit_temperature(model: &str) -> bool {
    let leaf = model.rsplit('/').next().unwrap_or(model);
    strip_ascii_prefix_ignore_case(leaf, b"kimi-").is_some()
}

/// Chat participant role in an OpenRouter Chat Completions conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    /// Returns the wire-format role string expected by `/chat/completions`.
    pub fn as_str(self) -> &'static str {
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
    /// Creates a new chat message with the given role and text content.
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
        base64::engine::general_purpose::STANDARD.encode(&self.bytes)
    }

    /// Returns a `data:<mime>;base64,...` URI suitable for OpenAI-compatible `image_url.url`.
    pub fn data_url(&self) -> String {
        let b64_len = self.bytes.len().div_ceil(3).saturating_mul(4);
        let mut out = String::with_capacity(13 + self.mime.len() + b64_len);
        out.push_str("data:");
        out.push_str(&self.mime);
        out.push_str(";base64,");
        base64::engine::general_purpose::STANDARD.encode_string(&self.bytes, &mut out);
        out
    }
}

/// Optional function/tool description matching Freefall's `ToolSpec`.
///
/// The line-command protocol ignores tools on OpenRouter's Chat Completions adapter, but the
/// type is kept on `stream_with_cancel` for interface parity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// OpenRouter `reasoning` request field policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningPolicy {
    /// Default low-latency policy: `{"enabled": false}`.
    Disabled,
    /// Fallback for models that reject disabling reasoning: `{"effort": "low", "exclude": true}`.
    MandatoryLow,
}

impl ReasoningPolicy {
    /// Serializes the policy to the JSON object sent under `"reasoning"`.
    pub fn to_json(self) -> Value {
        match self {
            Self::Disabled => json!({ "enabled": false }),
            Self::MandatoryLow => json!({
                "effort": MANDATORY_REASONING_EFFORT,
                "exclude": true,
            }),
        }
    }

    /// Returns the effective `max_tokens` budget for this policy.
    pub fn effective_max_tokens(self, requested: u32) -> u32 {
        match self {
            Self::Disabled => requested,
            Self::MandatoryLow => requested.saturating_add(REASONING_HEADROOM),
        }
    }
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
    /// Dollars OpenRouter itself billed for this request (`usage.cost`); never estimated.
    pub cost_usd: Option<f64>,
    /// True when `choice.finish_reason == "length"` (the last line may be cut mid-command).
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

    /// Records when response headers arrived (transport setup done).
    pub fn mark_headers(&mut self) {
        if self.headers_at.is_none() {
            self.headers_at = Some(Instant::now());
        }
    }

    /// Records when the first non-empty text delta arrived.
    pub fn mark_token(&mut self) {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
    }

    /// Records when the stream completed.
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

/// Structured event emitted by [`OpenRouterSseParser`] as SSE frames arrive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenRouterStreamEvent {
    /// Non-empty assistant text delta (`choices[].delta.content`).
    TextDelta(String),
    /// End-of-stream marker (`data: [DONE]`).
    Done,
}

/// Final outcome of a completed OpenRouter streaming request.
#[derive(Debug, Clone)]
pub struct StreamOutcome {
    pub text: String,
    pub timing: StreamTiming,
    /// True when this call hit HTTP 400 `"Reasoning is mandatory"` and retried at effort `"low"`.
    pub retried_for_mandatory_reasoning: bool,
}

/// Errors produced by the OpenRouter streaming adapter, SSE parser, or model discovery call.
#[derive(Debug, Error)]
pub enum OpenRouterError {
    #[error("no OpenRouter API key (set OPENROUTER_API_KEY)")]
    MissingApiKey,

    #[error("no base URL for {VENDOR}")]
    MissingBaseUrl,

    #[error("invalid HTTP header value: {0}")]
    InvalidHeader(String),

    #[error("openrouter stream cancelled by caller")]
    Cancelled,

    #[error("HTTP {status} from {host}: {message}")]
    HttpStatus {
        status: u16,
        host: String,
        message: String,
        retry_after: Option<Duration>,
    },

    #[error("{VENDOR} error: {message}")]
    ApiError { message: String },

    #[error("{host} sent no stream events (reply type {content_type})")]
    NoStreamEvents { host: String, content_type: String },

    #[error("invalid JSON from {host}")]
    InvalidJson { host: String },

    #[error("unexpected response from {host}")]
    UnexpectedResponse { host: String },

    #[error("openrouter transport error: {0}")]
    Transport(String),
}

impl OpenRouterError {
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

    /// Returns `true` when OpenRouter answered HTTP 400 refusing `reasoning: {"enabled": false}`.
    pub fn is_reasoning_mandatory(&self) -> bool {
        is_reasoning_mandatory(self)
    }

    /// Returns the recommended retry delay for transient HTTP/network blips, or `None` when the
    /// failure is permanent (e.g. auth failure, HTTP 400, missing model, cancelled).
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
            } => Some("Re-enter the key in Settings > Models (or check OPENROUTER_API_KEY)."),
            Self::HttpStatus { status: 429, .. } => Some("Wait a minute or pick another model."),
            Self::HttpStatus { status, .. } if is_blip_status(*status) => {
                Some("Try again in a minute or pick another model.")
            }
            Self::Transport(_) => Some("Check your connection or proxy, then try again."),
            _ => None,
        }
    }
}

impl From<OpenRouterError> for ProviderError {
    fn from(err: OpenRouterError) -> Self {
        match err {
            OpenRouterError::MissingApiKey
            | OpenRouterError::MissingBaseUrl
            | OpenRouterError::InvalidHeader(_) => ProviderError::Config(err.to_string()),
            other => ProviderError::Transport(other.to_string()),
        }
    }
}

/// Returns `true` for HTTP statuses treated as transient blips (`429, 500, 502, 503, 504`).
pub fn is_blip_status(status: u16) -> bool {
    matches!(status, 429 | 500 | 502 | 503 | 504)
}

/// Returns `true` when an error represents OpenRouter refusing `reasoning: {"enabled": false}`.
///
/// Mirrors `openrouter.py::reasoning_mandatory`: requires an `HTTP 400 from ...` error whose text
/// contains `"reasoning is mandatory"` (case-insensitive). HTTP 500s and mid-stream SSE error
/// events are never treated as retryable mandatory-reasoning refusals.
pub fn is_reasoning_mandatory(err: &OpenRouterError) -> bool {
    match err {
        OpenRouterError::HttpStatus { status: 400, .. } => {
            reasoning_mandatory_message(&err.to_string())
        }
        _ => false,
    }
}

/// String-level predicate matching `openrouter.py::reasoning_mandatory`.
pub fn reasoning_mandatory_message(text: &str) -> bool {
    text.starts_with("HTTP 400 from ")
        && contains_ascii_case_insensitive(text, b"reasoning is mandatory")
}

/// Parses a `Retry-After` header in delta-seconds form (HTTP dates are ignored).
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

/// Scrubs recognized key prefixes and an optional literal API key from diagnostic text.
pub fn redact_with_key(text: &str, api_key: &str) -> String {
    let mut scrubbed = redact_provider_text(text);
    let trimmed = api_key.trim();
    if !trimmed.is_empty() && scrubbed.contains(trimmed) {
        scrubbed = scrubbed.replace(trimmed, "[REDACTED_KEY]");
    }
    scrubbed
}

/// Truncates a string to at most `max_chars` Unicode scalar values.
fn truncate_chars(text: &str, max_chars: usize) -> String {
    match text.char_indices().nth(max_chars) {
        Some((idx, _)) => text[..idx].to_string(),
        None => text.to_string(),
    }
}

/// Extracts a concise, credential-scrubbed error message from an HTTP error body.
///
/// Mirrors `_http.py::_safe_error_text`: scrubs secrets before truncating so a key is never left
/// half-visible at the boundary, and appends ` (<code>)` when present and not already included.
pub fn safe_error_text(body: &[u8], limit: usize) -> String {
    safe_error_text_with_key(body, limit, "")
}

/// Like [`safe_error_text`], additionally scrubbing any literal occurrence of `api_key`.
pub fn safe_error_text_with_key(body: &[u8], limit: usize, api_key: &str) -> String {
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
                    .or_else(|| map.get("type"))
                    .or_else(|| map.get("status"))
                    .and_then(value_to_nonempty_display)
                    .unwrap_or_else(|| err.to_string());
                if let Some(code) = map
                    .get("code")
                    .or_else(|| map.get("status"))
                    .and_then(code_to_string)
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
    truncate_chars(&redact_with_key(&text, api_key), limit)
}

fn value_to_nonempty_display(v: &Value) -> Option<String> {
    match v {
        Value::Null => None,
        Value::String(s) if s.is_empty() => None,
        Value::String(s) => Some(s.clone()),
        Value::Bool(b) => Some(b.to_string()),
        Value::Number(n) => Some(n.to_string()),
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

/// Appended to HTTP 404 errors to identify the requested model id.
pub fn model_not_found_hint(model_spec: &str) -> String {
    let vendor = model_spec.split(':').next().unwrap_or(VENDOR);
    format!(
        " Freefall asked this server for the model \"{model_spec}\", from the `provider` setting. \
         Pick a model the server has: in the app, Settings > Models; in ~/.config/freefall/config.toml, \
         provider = \"{vendor}:<model name>\"."
    )
}

/// Extracts the host portion of a URL for diagnostic error messages.
pub fn extract_host(url: &str) -> String {
    if let Ok(parsed) = reqwest::Url::parse(url)
        && let Some(host) = parsed.host_str()
    {
        return host.to_string();
    }
    let origin = url_origin(url);
    let without_scheme = origin
        .split_once("://")
        .map_or(origin.as_str(), |(_, rest)| rest);
    without_scheme
        .split(':')
        .next()
        .unwrap_or(without_scheme)
        .to_string()
}

/// Builds the base OpenAI-compatible `/chat/completions` JSON request payload.
///
/// Mirrors `openai_compatible.py::build_payload`:
/// - Images are encoded as `image_url` data URLs and prepended before the last `user` message's
///   text part (appending a new `user` message if the conversation does not end with one).
/// - Uses `temperature: 1` for Kimi models (`kimi-*`), otherwise `0.2`.
/// - Requests streaming usage chunks via `stream_options: {"include_usage": true}`.
pub fn build_base_payload(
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
            .and_then(Value::as_object)
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            == Some("user");
        if !last_is_user {
            let mut user_msg = Map::with_capacity(2);
            user_msg.insert("role".to_string(), Value::String("user".to_string()));
            user_msg.insert("content".to_string(), Value::String(String::new()));
            out.push(Value::Object(user_msg));
        }
        if let Some(last) = out.last_mut().and_then(Value::as_object_mut) {
            let existing_text = match last.remove("content") {
                Some(Value::String(s)) => s,
                _ => String::new(),
            };
            let mut parts: Vec<Value> =
                Vec::with_capacity(images.len() + usize::from(!existing_text.is_empty()));
            for frame in images {
                parts.push(json!({
                    "type": "image_url",
                    "image_url": {
                        "url": frame.data_url(),
                    }
                }));
            }
            if !existing_text.is_empty() {
                parts.push(json!({
                    "type": "text",
                    "text": existing_text,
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

/// Builds the full OpenRouter `/chat/completions` payload with `reasoning` and `usage` fields.
///
/// Mirrors `OpenRouterProvider.payload`:
/// - When `reasoning_required` is `false`: sends `reasoning: {"enabled": false}` and the exact
///   requested `max_tokens`.
/// - When `reasoning_required` is `true`: sends `reasoning: {"effort": "low", "exclude": true}`
///   and raises `max_tokens` by [`REASONING_HEADROOM`] (saturating on `u32::MAX`).
/// - Always sets `usage: {"include": true}`.
pub fn build_openrouter_payload(
    model: &str,
    messages: &[Message],
    images: &[Frame],
    max_tokens: u32,
    reasoning_required: bool,
) -> Value {
    let policy = if reasoning_required {
        ReasoningPolicy::MandatoryLow
    } else {
        ReasoningPolicy::Disabled
    };
    let effective_max = policy.effective_max_tokens(max_tokens);
    let mut payload = build_base_payload(model, messages, images, effective_max);
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("reasoning".to_string(), policy.to_json());
        obj.insert("usage".to_string(), json!({ "include": true }));
    }
    payload
}

/// Builds HTTP headers for OpenRouter requests (`content-type`, sensitive `authorization`, and
/// `x-title: Freefall`).
pub fn build_headers(api_key: &str) -> Result<HeaderMap, OpenRouterError> {
    let trimmed = api_key.trim();
    if trimmed.is_empty() {
        return Err(OpenRouterError::MissingApiKey);
    }
    let mut headers = HeaderMap::with_capacity(3);
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    let mut auth = HeaderValue::from_str(&format!("Bearer {trimmed}")).map_err(|_| {
        OpenRouterError::InvalidHeader("authorization contains invalid bytes".into())
    })?;
    auth.set_sensitive(true);
    headers.insert(AUTHORIZATION, auth);
    headers.insert(HEADER_X_TITLE, HeaderValue::from_static(OPENROUTER_TITLE));
    Ok(headers)
}

/// Builds a keep-alive `reqwest::Client` tuned for OpenRouter or local compatible endpoints.
///
/// Mirrors `_http.py::client`:
/// - `120 s` idle pool keep-alive expiry.
/// - `300 s` read timeout and `no_proxy()` on loopback targets; `60 s` read timeout elsewhere.
pub fn build_http_client(base_url: &str) -> Result<reqwest::Client, OpenRouterError> {
    let loopback = is_loopback_url(base_url);
    let read_timeout = if loopback {
        Duration::from_secs(HTTP_LOCAL_READ_TIMEOUT_SECS)
    } else {
        Duration::from_secs(HTTP_REMOTE_READ_TIMEOUT_SECS)
    };
    let mut builder = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(CONNECT_TIMEOUT)
        .read_timeout(read_timeout)
        .pool_idle_timeout(Duration::from_secs(HTTP_KEEPALIVE_SECS))
        .pool_max_idle_per_host(10)
        .tcp_nodelay(true);
    if loopback {
        builder = builder.no_proxy();
    }
    builder
        .build()
        .map_err(|e| OpenRouterError::Transport(redact_provider_text(&e.to_string())))
}

/// Incremental, zero-buffering SSE `data:` JSON object parser.
///
/// Matches `_http.py::_sse_data` and `sse_json`:
/// - Handles `\r\n`, `\n`, and `\r` line boundaries split arbitrarily across TCP chunks.
/// - Emits complete JSON objects immediately (even when a server omits blank lines between them).
/// - Buffers multi-line JSON objects split across multiple `data:` lines when decoding fails at
///   EOF, flushing on the next blank line, `data: [DONE]`, or stream end.
/// - Stops cleanly on `data: [DONE]` so callers can tail-drain the connection back to the pool.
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

    /// Returns `true` once a `data: [DONE]` marker has been observed.
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Returns `true` if at least one non-empty `data:` payload has been seen.
    pub fn saw_data(&self) -> bool {
        self.saw_data
    }

    /// Feeds raw bytes from the HTTP response body and returns any complete JSON object events.
    pub fn push_chunk(&mut self, chunk: &[u8]) -> Result<Vec<Value>, OpenRouterError> {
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
            let rest = &chunk[pos..];
            if let Some(rel) = rest.iter().position(|&b| b == b'\r' || b == b'\n') {
                let seg = &rest[..rel];
                if seg.len() > MAX_SSE_LINE_BYTES - self.line_buf.len() {
                    return Err(OpenRouterError::Transport(format!(
                        "SSE line exceeded {MAX_SSE_LINE_BYTES} bytes"
                    )));
                }
                if rest[rel] == b'\r' {
                    self.saw_cr = true;
                }
                if self.line_buf.is_empty() {
                    let line = String::from_utf8_lossy(seg);
                    self.process_line(&line, &mut events);
                } else {
                    self.line_buf.extend_from_slice(seg);
                    self.process_buffered_line(&mut events);
                }
                pos += rel + 1;
            } else {
                if rest.len() > MAX_SSE_LINE_BYTES - self.line_buf.len() {
                    return Err(OpenRouterError::Transport(format!(
                        "SSE line exceeded {MAX_SSE_LINE_BYTES} bytes"
                    )));
                }
                self.line_buf.extend_from_slice(rest);
                break;
            }
        }
        Ok(events)
    }

    /// Flushes any trailing partial line and pending multi-line event at EOF.
    ///
    /// Returns [`OpenRouterError::NoStreamEvents`] if the stream carried no `data:` payloads at all.
    pub fn finish(
        &mut self,
        host: &str,
        content_type: &str,
    ) -> Result<Vec<Value>, OpenRouterError> {
        let mut events = Vec::new();
        if !self.done && !self.line_buf.is_empty() {
            self.process_buffered_line(&mut events);
        }
        if !self.done {
            if !self.saw_data {
                let kind = content_type.split(';').next().unwrap_or("").trim();
                return Err(OpenRouterError::NoStreamEvents {
                    host: host.to_string(),
                    content_type: if kind.is_empty() {
                        "no content type".to_string()
                    } else {
                        kind.to_string()
                    },
                });
            }
            self.flush_pending(&mut events);
        }
        Ok(events)
    }

    fn process_buffered_line(&mut self, events: &mut Vec<Value>) {
        let mut bytes = std::mem::take(&mut self.line_buf);
        {
            let line = String::from_utf8_lossy(&bytes);
            self.process_line(&line, events);
        }
        bytes.clear();
        self.line_buf = bytes;
    }

    fn process_line(&mut self, line: &str, events: &mut Vec<Value>) {
        if line.is_empty() {
            self.flush_pending(events);
            return;
        }
        let Some(rest) = line.strip_prefix("data:") else {
            return;
        };
        let data = rest.trim();
        if data.is_empty() {
            return;
        }
        self.saw_data = true;
        if data == "[DONE]" {
            self.flush_pending(events);
            self.done = true;
            return;
        }
        if !self.pending.is_empty() {
            self.pending.push(data.to_string());
            return;
        }
        match serde_json::from_str::<Value>(data) {
            Ok(Value::Object(map)) => events.push(Value::Object(map)),
            Ok(_) => {}
            Err(err) if err.is_eof() => {
                self.pending.push(data.to_string());
            }
            Err(_) => {}
        }
    }

    fn flush_pending(&mut self, events: &mut Vec<Value>) {
        if self.pending.is_empty() {
            return;
        }
        let raw = self.pending.join("\n");
        self.pending.clear();
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&raw) {
            events.push(Value::Object(map));
        }
    }
}

/// Stateful OpenAI-compatible/OpenRouter SSE parser tracking text deltas, timing, token usage,
/// provider-reported `usage.cost`, truncation (`finish_reason == "length"`), and inline errors.
#[derive(Debug)]
pub struct OpenRouterSseParser {
    framing: SseJsonParser,
    pub timing: StreamTiming,
    api_key: String,
}

impl Default for OpenRouterSseParser {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenRouterSseParser {
    /// Creates a new parser anchored at `Instant::now()`.
    pub fn new() -> Self {
        Self::with_api_key("")
    }

    /// Creates a new parser that also scrubs literal occurrences of `api_key` from inline errors.
    pub fn with_api_key(api_key: impl Into<String>) -> Self {
        Self {
            framing: SseJsonParser::new(),
            timing: StreamTiming::new(),
            api_key: api_key.into(),
        }
    }

    /// Returns `true` once `data: [DONE]` has been parsed.
    pub fn is_done(&self) -> bool {
        self.framing.is_done()
    }

    /// Processes a chunk of SSE bytes, appending ordered [`OpenRouterStreamEvent`] items into
    /// `out` as each SSE JSON event is handled.
    ///
    /// Unlike [`Self::push_chunk`], any text deltas parsed before an inline SSE error in the same
    /// chunk are preserved in `out` when `Err` is returned.
    pub fn push_chunk_into(
        &mut self,
        chunk: &[u8],
        out: &mut Vec<OpenRouterStreamEvent>,
    ) -> Result<(), OpenRouterError> {
        let json_events = self.framing.push_chunk(chunk)?;
        for ev in json_events {
            self.handle_json_event(&ev, out)?;
        }
        if self.framing.is_done() {
            self.timing.mark_done();
            out.push(OpenRouterStreamEvent::Done);
        }
        Ok(())
    }

    /// Processes a chunk of SSE bytes into ordered [`OpenRouterStreamEvent`] items.
    pub fn push_chunk(
        &mut self,
        chunk: &[u8],
    ) -> Result<Vec<OpenRouterStreamEvent>, OpenRouterError> {
        let mut out = Vec::new();
        self.push_chunk_into(chunk, &mut out)?;
        Ok(out)
    }

    /// Finalizes the stream at EOF, appending any remaining events into `out` and updating
    /// `timing.done_at`.
    pub fn finish_into(
        &mut self,
        host: &str,
        content_type: &str,
        out: &mut Vec<OpenRouterStreamEvent>,
    ) -> Result<(), OpenRouterError> {
        let was_done = self.framing.is_done();
        let json_events = self.framing.finish(host, content_type)?;
        for ev in json_events {
            self.handle_json_event(&ev, out)?;
        }
        if self.framing.is_done() && !was_done {
            out.push(OpenRouterStreamEvent::Done);
        }
        self.timing.mark_done();
        Ok(())
    }

    /// Finalizes the stream at EOF and updates `timing.done_at`.
    pub fn finish(
        &mut self,
        host: &str,
        content_type: &str,
    ) -> Result<Vec<OpenRouterStreamEvent>, OpenRouterError> {
        let mut out = Vec::new();
        self.finish_into(host, content_type, &mut out)?;
        Ok(out)
    }

    /// Handles a single decoded JSON SSE object event.
    pub fn handle_json_event(
        &mut self,
        ev: &Value,
        out: &mut Vec<OpenRouterStreamEvent>,
    ) -> Result<(), OpenRouterError> {
        if let Some(err) = ev.get("error").filter(|v| !v.is_null()) {
            let raw_msg = match err {
                Value::Object(map) => map
                    .get("message")
                    .and_then(value_to_nonempty_display)
                    .unwrap_or_default(),
                other => value_to_display(other),
            };
            let message = truncate_chars(
                &redact_with_key(&raw_msg, &self.api_key),
                MAX_STREAM_ERROR_CHARS,
            );
            return Err(OpenRouterError::ApiError { message });
        }

        if let Some(choices) = ev.get("choices").and_then(Value::as_array) {
            for choice in choices {
                if let Some(text) = choice
                    .get("delta")
                    .and_then(|d| d.get("content"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    self.timing.mark_token();
                    out.push(OpenRouterStreamEvent::TextDelta(text.to_string()));
                }
                if choice.get("finish_reason").and_then(Value::as_str) == Some("length") {
                    self.timing.truncated = true;
                }
            }
        }

        if let Some(usage) = ev.get("usage").and_then(Value::as_object) {
            if let Some(prompt_tokens) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                self.timing.input_tokens = Some(prompt_tokens);
            }
            if let Some(completion_tokens) = usage.get("completion_tokens").and_then(Value::as_u64)
            {
                self.timing.output_tokens = Some(completion_tokens);
            }
            if let Some(cost) = usage
                .get("cost")
                .and_then(Value::as_f64)
                .filter(|&c| c.is_finite() && c >= 0.0)
            {
                self.timing.cost_usd = Some(cost);
            }
        }

        Ok(())
    }
}

/// Parses an OpenRouter `/models` JSON response body into the `data` list.
///
/// Mirrors `openrouter.py::list_models`: returns an empty list if `data` is missing or not an
/// array; returns [`OpenRouterError::InvalidJson`] or [`OpenRouterError::UnexpectedResponse`] for
/// malformed or non-object bodies.
pub fn parse_models_response(body: &[u8], host: &str) -> Result<Vec<Value>, OpenRouterError> {
    let mut data: Value =
        serde_json::from_slice(body).map_err(|_| OpenRouterError::InvalidJson {
            host: host.to_string(),
        })?;
    let Some(obj) = data.as_object_mut() else {
        return Err(OpenRouterError::UnexpectedResponse {
            host: host.to_string(),
        });
    };
    Ok(match obj.remove("data") {
        Some(Value::Array(items)) => items,
        _ => Vec::new(),
    })
}

/// Fetches OpenRouter's public `/models` catalog using a freshly built keep-alive client.
/// No API key is required.
pub async fn list_models(base_url: &str) -> Result<Vec<Value>, OpenRouterError> {
    let base = if base_url.trim().is_empty() {
        DEFAULT_BASE_URL
    } else {
        base_url.trim()
    };
    let client = build_http_client(base)?;
    list_models_with_client(&client, base).await
}

/// Fetches OpenRouter's public `/models` catalog using the provided `reqwest::Client`.
pub async fn list_models_with_client(
    client: &reqwest::Client,
    base_url: &str,
) -> Result<Vec<Value>, OpenRouterError> {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(OpenRouterError::MissingBaseUrl);
    }
    let url = format!("{trimmed}/models");
    let host = extract_host(&url);
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| OpenRouterError::Transport(redact_provider_text(&e.to_string())))?;
    let status = resp.status().as_u16();
    let retry_after = parse_retry_after(
        resp.headers()
            .get(RETRY_AFTER)
            .and_then(|v| v.to_str().ok()),
    );
    let body = resp
        .bytes()
        .await
        .map_err(|e| OpenRouterError::Transport(redact_provider_text(&e.to_string())))?;
    if status >= 400 {
        return Err(OpenRouterError::HttpStatus {
            status,
            host,
            message: safe_error_text(&body, MAX_ERROR_BODY_CHARS),
            retry_after,
        });
    }
    parse_models_response(&body, &host)
}

/// OpenRouter multimodal vision streaming adapter.
///
/// Holds sticky `reasoning_required` state across turns: once OpenRouter rejects
/// `reasoning: {"enabled": false}` with HTTP 400 `"Reasoning is mandatory"`, the provider retries
/// that request once at `effort: "low"` (excluded, with [`REASONING_HEADROOM`] added to
/// `max_tokens`) and sends that policy directly on every subsequent turn.
#[derive(Clone)]
pub struct OpenRouterProvider {
    vendor: String,
    model: String,
    name: String,
    api_key: String,
    base_url: String,
    reasoning_required: bool,
    coordinate_space: CoordinateSpace,
    timing: StreamTiming,
    client: Option<reqwest::Client>,
}

impl fmt::Debug for OpenRouterProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenRouterProvider")
            .field("vendor", &self.vendor)
            .field("model", &self.model)
            .field("name", &self.name)
            .field(
                "api_key",
                &if self.api_key.is_empty() {
                    "<empty>"
                } else {
                    "<redacted>"
                },
            )
            .field("base_url", &self.base_url)
            .field("reasoning_required", &self.reasoning_required)
            .field("coordinate_space", &self.coordinate_space)
            .finish()
    }
}

impl OpenRouterProvider {
    /// Creates a new OpenRouter provider adapter.
    pub fn new(
        model: impl Into<String>,
        api_key: impl Into<String>,
        base_url: impl Into<String>,
    ) -> Self {
        let model = model.into();
        let vendor = VENDOR.to_string();
        let name = format!("{vendor}:{model}");
        let coordinate_space = model_space(&model);
        let base_url = base_url.into().trim().trim_end_matches('/').to_string();
        Self {
            vendor,
            model,
            name,
            api_key: api_key.into(),
            base_url,
            reasoning_required: false,
            coordinate_space,
            timing: StreamTiming::new(),
            client: None,
        }
    }

    /// Creates a new OpenRouter provider pointing at [`DEFAULT_BASE_URL`].
    pub fn with_default_base_url(model: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self::new(model, api_key, DEFAULT_BASE_URL)
    }

    /// Injects a shared or test `reqwest::Client` (reusing its connection pool).
    pub fn with_client(mut self, client: reqwest::Client) -> Self {
        self.client = Some(client);
        self
    }

    /// Always `true`: OpenRouter routes vision models using `image_url` data URLs.
    pub fn supports_images(&self) -> bool {
        true
    }

    /// Always `false`: this adapter speaks text + image Chat Completions only.
    pub fn supports_audio_in(&self) -> bool {
        false
    }

    /// Vendor name (`"openrouter"`).
    pub fn vendor(&self) -> &str {
        &self.vendor
    }

    /// Raw model identifier (e.g. `"google/gemini-3.8-flash"`).
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Qualified provider spec (`"openrouter:<model>"`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Configured base URL with any trailing slash stripped.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Whether OpenRouter previously required reasoning for this model.
    pub fn reasoning_required(&self) -> bool {
        self.reasoning_required
    }

    /// Overrides the sticky `reasoning_required` flag.
    pub fn set_reasoning_required(&mut self, required: bool) {
        self.reasoning_required = required;
    }

    /// Coordinate convention inferred from the model identifier.
    pub fn coordinate_space(&self) -> CoordinateSpace {
        self.coordinate_space
    }

    /// Timing and usage telemetry recorded during the most recent stream call.
    pub fn timing(&self) -> &StreamTiming {
        &self.timing
    }

    /// Returns `true` when a non-empty API key is configured.
    pub fn has_api_key(&self) -> bool {
        !self.api_key.trim().is_empty()
    }

    /// Full `/chat/completions` endpoint URL.
    pub fn chat_completions_url(&self) -> String {
        format!("{}/chat/completions", self.base_url)
    }

    /// Full `/models` endpoint URL.
    pub fn models_url(&self) -> String {
        format!("{}/models", self.base_url)
    }

    /// Builds request headers (`content-type`, sensitive `authorization`, and `x-title: Freefall`).
    pub fn headers(&self) -> Result<HeaderMap, OpenRouterError> {
        build_headers(&self.api_key)
    }

    /// Builds the `/chat/completions` payload for this model's current reasoning state.
    pub fn payload(&self, messages: &[Message], images: &[Frame], max_tokens: u32) -> Value {
        build_openrouter_payload(
            &self.model,
            messages,
            images,
            max_tokens,
            self.reasoning_required,
        )
    }

    /// Pre-warms DNS, TCP, and TLS for remote HTTPS origins via a lightweight `HEAD` request
    /// without transmitting any prompt, key, or screenshot data.
    pub async fn warm(&self) -> bool {
        if self.base_url.is_empty()
            || strip_ascii_prefix_ignore_case(&self.base_url, b"https://").is_none()
            || is_loopback_url(&self.base_url)
        {
            return false;
        }
        let Ok(client) = self.ensure_client() else {
            return false;
        };
        let root = format!("{}/", url_origin(&self.base_url));
        tokio::time::timeout(WARM_TIMEOUT, client.head(root).send())
            .await
            .is_ok()
    }

    /// Fetches OpenRouter's public `/models` list using this provider's base URL and pooled client.
    pub async fn list_models(&self) -> Result<Vec<Value>, OpenRouterError> {
        let client = self.ensure_client()?;
        list_models_with_client(&client, &self.base_url).await
    }

    /// Streams a chat completion, invoking `on_delta` for each non-empty text chunk as it arrives.
    ///
    /// Automatically retries once with `reasoning: {"effort": "low", "exclude": true}` and
    /// `max_tokens + REASONING_HEADROOM` if OpenRouter answers HTTP 400 `"Reasoning is mandatory"`
    /// before any text was emitted, and remembers that requirement for later turns.
    pub async fn stream<F>(
        &mut self,
        messages: &[Message],
        images: &[Frame],
        max_tokens: u32,
        on_delta: F,
    ) -> Result<StreamOutcome, OpenRouterError>
    where
        F: FnMut(&str),
    {
        self.stream_with_cancel(messages, images, &[], max_tokens, None, on_delta)
            .await
    }

    /// Streams a chat completion with cooperative cancellation (`watch::Receiver<bool>`).
    ///
    /// `tools` is accepted for Freefall `Provider.stream` signature parity and is not sent on
    /// OpenRouter's line-command Chat Completions transport.
    pub async fn stream_with_cancel<F>(
        &mut self,
        messages: &[Message],
        images: &[Frame],
        _tools: &[ToolSpec],
        max_tokens: u32,
        cancel: Option<watch::Receiver<bool>>,
        mut on_delta: F,
    ) -> Result<StreamOutcome, OpenRouterError>
    where
        F: FnMut(&str),
    {
        let first_attempt = self
            .stream_once(messages, images, max_tokens, cancel.clone(), &mut on_delta)
            .await;
        match first_attempt {
            Ok((text, timing)) => {
                self.timing = timing.clone();
                Ok(StreamOutcome {
                    text,
                    timing,
                    retried_for_mandatory_reasoning: false,
                })
            }
            Err(boxed) => {
                let (err, emitted_any, timing) = *boxed;
                self.timing = timing;
                // Only retry when reasoning was not already enabled, zero text was yielded, and
                // OpenRouter returned an HTTP 400 refusing `reasoning: {"enabled": false}`.
                if self.reasoning_required || emitted_any || !is_reasoning_mandatory(&err) {
                    return Err(err);
                }
                self.reasoning_required = true;
                tracing::warn!(
                    "openrouter: {} refused reasoning off; asking once more with low reasoning effort",
                    self.model
                );
                match self
                    .stream_once(messages, images, max_tokens, cancel, &mut on_delta)
                    .await
                {
                    Ok((text, timing)) => {
                        self.timing = timing.clone();
                        Ok(StreamOutcome {
                            text,
                            timing,
                            retried_for_mandatory_reasoning: true,
                        })
                    }
                    Err(boxed_retry) => {
                        let (retry_err, _, timing) = *boxed_retry;
                        self.timing = timing;
                        Err(retry_err)
                    }
                }
            }
        }
    }

    fn ensure_client(&self) -> Result<reqwest::Client, OpenRouterError> {
        if let Some(ref existing) = self.client {
            return Ok(existing.clone());
        }
        build_http_client(&self.base_url)
    }

    async fn stream_once<F>(
        &mut self,
        messages: &[Message],
        images: &[Frame],
        max_tokens: u32,
        mut cancel: Option<watch::Receiver<bool>>,
        on_delta: &mut F,
    ) -> Result<(String, StreamTiming), Box<(OpenRouterError, bool, StreamTiming)>>
    where
        F: FnMut(&str),
    {
        let mut timing = StreamTiming::new();
        if self.base_url.is_empty() {
            return Err(Box::new((OpenRouterError::MissingBaseUrl, false, timing)));
        }
        if is_cancelled(&cancel) {
            return Err(Box::new((OpenRouterError::Cancelled, false, timing)));
        }
        let headers = match self.headers() {
            Ok(h) => h,
            Err(e) => return Err(Box::new((e, false, timing))),
        };
        let client = match self.ensure_client() {
            Ok(c) => c,
            Err(e) => return Err(Box::new((e, false, timing))),
        };
        if self.client.is_none() {
            self.client = Some(client.clone());
        }

        let url = self.chat_completions_url();
        let host = extract_host(&url);
        let payload = self.payload(messages, images, max_tokens);

        let send_fut = client.post(&url).headers(headers).json(&payload).send();
        let mut resp = match await_with_cancel(send_fut, &mut cancel).await {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                let msg = redact_with_key(&e.to_string(), &self.api_key);
                return Err(Box::new((OpenRouterError::Transport(msg), false, timing)));
            }
            Err(e) => return Err(Box::new((e, false, timing))),
        };
        timing.mark_headers();

        let status = resp.status().as_u16();
        let content_type = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let retry_after = parse_retry_after(
            resp.headers()
                .get(RETRY_AFTER)
                .and_then(|v| v.to_str().ok()),
        );

        if status >= 400 {
            let body = match await_with_cancel(resp.bytes(), &mut cancel).await {
                Ok(Ok(b)) => b,
                Ok(Err(e)) => {
                    let msg = redact_with_key(&e.to_string(), &self.api_key);
                    return Err(Box::new((OpenRouterError::Transport(msg), false, timing)));
                }
                Err(e) => return Err(Box::new((e, false, timing))),
            };
            let mut message = safe_error_text_with_key(&body, MAX_ERROR_BODY_CHARS, &self.api_key);
            if status == 404 {
                message.push_str(&model_not_found_hint(&self.name));
            }
            return Err(Box::new((
                OpenRouterError::HttpStatus {
                    status,
                    host,
                    message,
                    retry_after,
                },
                false,
                timing,
            )));
        }

        let mut parser = OpenRouterSseParser::with_api_key(&self.api_key);
        parser.timing = timing;
        let mut accumulated = String::new();
        let mut emitted_any = false;

        let mut events = Vec::new();
        loop {
            let next_chunk = await_with_cancel(resp.chunk(), &mut cancel).await;
            let maybe_bytes = match next_chunk {
                Ok(Ok(bytes)) => bytes,
                Ok(Err(e)) => {
                    let msg = redact_with_key(&e.to_string(), &self.api_key);
                    return Err(Box::new((
                        OpenRouterError::Transport(msg),
                        emitted_any,
                        parser.timing,
                    )));
                }
                Err(e) => return Err(Box::new((e, emitted_any, parser.timing))),
            };

            let Some(bytes) = maybe_bytes else {
                break;
            };
            events.clear();
            let push_res = parser.push_chunk_into(&bytes, &mut events);
            for ev in events.drain(..) {
                match ev {
                    OpenRouterStreamEvent::TextDelta(delta) => {
                        emitted_any = true;
                        accumulated.push_str(&delta);
                        on_delta(&delta);
                    }
                    OpenRouterStreamEvent::Done => {
                        // Recycle the warm keep-alive socket off the caller's critical path.
                        HttpKeepAlivePool::finish_later(resp);
                        return Ok((accumulated, parser.timing));
                    }
                }
            }
            if let Err(e) = push_res {
                return Err(Box::new((e, emitted_any, parser.timing)));
            }
        }

        events.clear();
        let finish_res = parser.finish_into(&host, &content_type, &mut events);
        for ev in events.drain(..) {
            if let OpenRouterStreamEvent::TextDelta(delta) = ev {
                emitted_any = true;
                accumulated.push_str(&delta);
                on_delta(&delta);
            }
        }
        match finish_res {
            Ok(()) => Ok((accumulated, parser.timing)),
            Err(e) => Err(Box::new((e, emitted_any, parser.timing))),
        }
    }
}

fn is_cancelled(cancel: &Option<watch::Receiver<bool>>) -> bool {
    cancel.as_ref().is_some_and(|rx| *rx.borrow())
}

async fn await_with_cancel<F, T>(
    fut: F,
    cancel: &mut Option<watch::Receiver<bool>>,
) -> Result<T, OpenRouterError>
where
    F: std::future::Future<Output = T>,
{
    let Some(rx) = cancel.as_mut() else {
        return Ok(fut.await);
    };
    if *rx.borrow() {
        return Err(OpenRouterError::Cancelled);
    }
    tokio::pin!(fut);
    loop {
        tokio::select! {
            biased;
            changed = rx.changed() => {
                match changed {
                    Ok(()) if *rx.borrow() => return Err(OpenRouterError::Cancelled),
                    Ok(()) => continue,
                    Err(_) => return Ok(fut.await),
                }
            }
            val = &mut fut => return Ok(val),
        }
    }
}

/// Factory matching Freefall's `openrouter.create(model, config)`.
/// Falls back to [`DEFAULT_BASE_URL`] when `base_url` is blank.
pub fn create(
    model: impl Into<String>,
    api_key: impl Into<String>,
    base_url: impl Into<String>,
) -> OpenRouterProvider {
    let base = base_url.into();
    let effective_base = if base.trim().is_empty() {
        DEFAULT_BASE_URL.to_string()
    } else {
        base
    };
    OpenRouterProvider::new(model, api_key, effective_base)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[derive(Clone, Debug)]
    struct MockReply {
        status: u16,
        content_type: &'static str,
        body: String,
    }

    #[derive(Clone, Debug)]
    struct CapturedRequest {
        method: String,
        path: String,
        headers: Vec<(String, String)>,
        body: String,
    }

    fn sse_response(events: &[Value]) -> MockReply {
        let mut body = String::new();
        for ev in events {
            body.push_str("data: ");
            body.push_str(&ev.to_string());
            body.push_str("\n\n");
        }
        body.push_str("data: [DONE]\n\n");
        MockReply {
            status: 200,
            content_type: "text/event-stream",
            body,
        }
    }

    fn mandatory_400() -> MockReply {
        MockReply {
            status: 400,
            content_type: "application/json",
            body: json!({
                "error": {
                    "message": "Reasoning is mandatory for this endpoint and cannot be disabled.",
                    "code": 400
                }
            })
            .to_string(),
        }
    }

    async fn read_http_request(socket: &mut tokio::net::TcpStream) -> CapturedRequest {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let header_end = loop {
            let n = socket.read(&mut tmp).await.expect("read request");
            assert!(n > 0, "unexpected EOF reading HTTP request headers");
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let header_text = String::from_utf8_lossy(&buf[..header_end]).into_owned();
        let mut lines = header_text.split("\r\n");
        let start = lines.next().unwrap_or("");
        let mut start_parts = start.split_whitespace();
        let method = start_parts.next().unwrap_or("").to_string();
        let path = start_parts.next().unwrap_or("").to_string();

        let mut headers = Vec::new();
        let mut content_length = 0usize;
        for line in lines {
            if line.is_empty() {
                continue;
            }
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim().to_string();
                if key == "content-length" {
                    content_length = val.parse().unwrap_or(0);
                }
                headers.push((key, val));
            }
        }

        let mut body_bytes = buf[header_end..].to_vec();
        while body_bytes.len() < content_length {
            let n = socket.read(&mut tmp).await.expect("read body");
            if n == 0 {
                break;
            }
            body_bytes.extend_from_slice(&tmp[..n]);
        }
        body_bytes.truncate(content_length);

        CapturedRequest {
            method,
            path,
            headers,
            body: String::from_utf8_lossy(&body_bytes).into_owned(),
        }
    }

    async fn spawn_mock_server(
        replies: Vec<MockReply>,
    ) -> (
        String,
        Arc<Mutex<Vec<CapturedRequest>>>,
        tokio::task::JoinHandle<()>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let base_url = format!("http://{addr}/api/v1");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_bg = Arc::clone(&seen);

        let handle = tokio::spawn(async move {
            for reply in replies {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let req = read_http_request(&mut socket).await;
                seen_bg.lock().unwrap().push(req);
                let reason = match reply.status {
                    200 => "OK",
                    400 => "Bad Request",
                    404 => "Not Found",
                    429 => "Too Many Requests",
                    500 => "Internal Server Error",
                    _ => "Status",
                };
                let resp = format!(
                    "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    reply.status,
                    reason,
                    reply.content_type,
                    reply.body.len(),
                    reply.body
                );
                let _ = socket.write_all(resp.as_bytes()).await;
                let _ = socket.flush().await;
            }
        });

        (base_url, seen, handle)
    }

    #[test]
    fn model_space_matches_freefall_rules() {
        assert_eq!(
            model_space("google/gemini-3.8-flash"),
            CoordinateSpace::Norm1000
        );
        assert_eq!(
            model_space("google/gemini-4-neon"),
            CoordinateSpace::Norm1000
        );
        assert_eq!(
            model_space("qwen/qwen3-vl-72b-instruct"),
            CoordinateSpace::Norm1000
        );
        assert_eq!(model_space("qwen/qwen3.5:32b"), CoordinateSpace::Norm1000);
        assert_eq!(model_space("hcompany/holo-3.1"), CoordinateSpace::Norm1000);
        assert_eq!(model_space("holo3-preview"), CoordinateSpace::Norm1000);
        assert_eq!(
            model_space("qwen/qwen2.5-vl-72b-instruct"),
            CoordinateSpace::Pixels
        );
        assert_eq!(model_space("holo3.foo"), CoordinateSpace::Pixels);
        assert_eq!(
            model_space("anthropic/claude-sonnet-4"),
            CoordinateSpace::Pixels
        );
    }

    #[test]
    fn kimi_models_require_unit_temperature() {
        assert!(requires_unit_temperature("moonshotai/kimi-k2.5"));
        assert!(requires_unit_temperature("KIMI-k2"));
        assert!(!requires_unit_temperature("google/gemini-3.1-flash-lite"));
        assert!(!requires_unit_temperature("openai/gpt-4o"));

        let kimi_payload = build_openrouter_payload(
            "moonshotai/kimi-k2.5",
            &[Message::user("hi")],
            &[],
            500,
            false,
        );
        assert_eq!(kimi_payload["temperature"], json!(1));
        assert_eq!(kimi_payload["reasoning"], json!({ "enabled": false }));
        assert_eq!(kimi_payload["usage"], json!({ "include": true }));
        assert_eq!(
            kimi_payload["stream_options"],
            json!({ "include_usage": true })
        );
        assert_eq!(kimi_payload["max_tokens"], json!(500));

        let other_payload = build_openrouter_payload(
            "google/gemini-3.1-flash-lite",
            &[Message::user("hi")],
            &[],
            500,
            true,
        );
        assert_eq!(other_payload["temperature"], json!(0.2));
        assert_eq!(
            other_payload["reasoning"],
            json!({ "effort": "low", "exclude": true })
        );
        assert_eq!(other_payload["max_tokens"], json!(500 + REASONING_HEADROOM));
    }

    #[test]
    fn multimodal_payload_prepends_images_before_user_text() {
        let frame = Frame::jpeg(vec![1, 2, 3], 1280, 720, 1.5);
        let payload = build_base_payload(
            "qwen/qwen2.5-vl-72b-instruct",
            &[Message::system("sys"), Message::user("click play")],
            std::slice::from_ref(&frame),
            800,
        );
        let msgs = payload["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0], json!({ "role": "system", "content": "sys" }));
        let parts = msgs[1]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(
            parts[0],
            json!({ "type": "image_url", "image_url": { "url": frame.data_url() } })
        );
        assert_eq!(parts[1], json!({ "type": "text", "text": "click play" }));

        // Appends a synthetic user turn when conversation does not end with one.
        let synthetic = build_base_payload(
            "qwen/qwen2.5-vl-72b-instruct",
            &[Message::assistant("ok")],
            &[frame],
            800,
        );
        let syn_msgs = synthetic["messages"].as_array().unwrap();
        assert_eq!(syn_msgs.len(), 2);
        assert_eq!(syn_msgs[1]["role"], "user");
        assert_eq!(syn_msgs[1]["content"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn headers_require_key_and_set_freefall_title() {
        assert!(matches!(
            build_headers("   "),
            Err(OpenRouterError::MissingApiKey)
        ));
        let headers = build_headers("sk-or-test-key").unwrap();
        assert_eq!(headers.get(CONTENT_TYPE).unwrap(), "application/json");
        assert_eq!(headers.get(HEADER_X_TITLE).unwrap(), "Freefall");
        let auth = headers.get(AUTHORIZATION).unwrap();
        assert_eq!(auth, "Bearer sk-or-test-key");
        assert!(auth.is_sensitive());

        let provider = OpenRouterProvider::with_default_base_url("test/model", "sk-or-secret");
        let dbg = format!("{provider:?}");
        assert!(!dbg.contains("sk-or-secret"));
        assert!(dbg.contains("<redacted>"));
    }

    #[test]
    fn reasoning_mandatory_predicate_matches_only_400() {
        let m400 = OpenRouterError::HttpStatus {
            status: 400,
            host: "openrouter.ai".into(),
            message: "Reasoning is mandatory for this endpoint.".into(),
            retry_after: None,
        };
        assert!(is_reasoning_mandatory(&m400));

        let other_400 = OpenRouterError::HttpStatus {
            status: 400,
            host: "openrouter.ai".into(),
            message: "max_tokens is too large".into(),
            retry_after: None,
        };
        assert!(!is_reasoning_mandatory(&other_400));

        let m500 = OpenRouterError::HttpStatus {
            status: 500,
            host: "openrouter.ai".into(),
            message: "Reasoning is mandatory for this endpoint.".into(),
            retry_after: None,
        };
        assert!(!is_reasoning_mandatory(&m500));

        let sse_err = OpenRouterError::ApiError {
            message: "Reasoning is mandatory for this endpoint.".into(),
        };
        assert!(!is_reasoning_mandatory(&sse_err));
    }

    #[test]
    fn safe_error_text_and_retry_after_and_blip_delay() {
        let body = json!({
            "error": {
                "message": "bad key sk-or-1234567890abcdef",
                "code": 401
            }
        })
        .to_string();
        let scrubbed = safe_error_text(body.as_bytes(), 400);
        assert!(!scrubbed.contains("sk-or-1234567890abcdef"));
        assert!(scrubbed.contains("[REDACTED_KEY]"));
        assert!(scrubbed.contains("(401)"));

        let err_429 = OpenRouterError::HttpStatus {
            status: 429,
            host: "openrouter.ai".into(),
            message: "rate limited".into(),
            retry_after: Some(Duration::from_secs(12)),
        };
        assert_eq!(err_429.blip_delay(), Some(BLIP_MAX_WAIT));
        assert!(err_429.next_step().is_some());

        let err_400 = OpenRouterError::HttpStatus {
            status: 400,
            host: "openrouter.ai".into(),
            message: "bad request".into(),
            retry_after: None,
        };
        assert_eq!(err_400.blip_delay(), None);
        assert_eq!(
            parse_retry_after(Some("2.5")),
            Some(Duration::from_secs_f64(2.5))
        );
        assert_eq!(parse_retry_after(Some("-1")), None);
        assert_eq!(
            parse_retry_after(Some("Wed, 21 Oct 2015 07:28:00 GMT")),
            None
        );
    }

    #[test]
    fn sse_parser_handles_chunk_splits_multiline_usage_cost_and_truncation() {
        let mut parser = OpenRouterSseParser::with_api_key("sk-or-secret");
        let stream = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"click \"}}]}\r\n\r\n",
            "data: {\"choices\":[\n",
            "data: {\"delta\":{\"content\":\"10 20\"},\"finish_reason\":\"length\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1100,\"completion_tokens\":140,\"cost\":0.0042}}\n\n",
            "data: [DONE]\n\n"
        );
        let mut events = Vec::new();
        for chunk in stream.as_bytes().chunks(7) {
            events.extend(parser.push_chunk(chunk).unwrap());
        }
        assert_eq!(
            events,
            vec![
                OpenRouterStreamEvent::TextDelta("click ".into()),
                OpenRouterStreamEvent::TextDelta("10 20".into()),
                OpenRouterStreamEvent::Done,
            ]
        );
        assert!(parser.timing.truncated);
        assert_eq!(parser.timing.input_tokens, Some(1100));
        assert_eq!(parser.timing.output_tokens, Some(140));
        assert_eq!(parser.timing.cost_usd, Some(0.0042));
        assert!(parser.timing.first_token_at.is_some());
        assert!(parser.timing.done_at.is_some());

        let mut empty = OpenRouterSseParser::new();
        assert!(matches!(
            empty.finish("openrouter.ai", "text/html; charset=utf-8"),
            Err(OpenRouterError::NoStreamEvents { host, content_type })
                if host == "openrouter.ai" && content_type == "text/html"
        ));
    }

    #[test]
    fn sse_parser_ignores_boolean_or_negative_cost_and_scrubs_errors() {
        let mut parser = OpenRouterSseParser::with_api_key("my-raw-key-value");
        let mut out = Vec::new();
        parser
            .handle_json_event(&json!({"choices": [], "usage": {"cost": true}}), &mut out)
            .unwrap();
        assert_eq!(parser.timing.cost_usd, None);
        parser
            .handle_json_event(&json!({"choices": [], "usage": {"cost": -0.5}}), &mut out)
            .unwrap();
        assert_eq!(parser.timing.cost_usd, None);

        let err = parser
            .handle_json_event(
                &json!({"error": {"message": "leaked my-raw-key-value and sk-or-abc"}}),
                &mut out,
            )
            .unwrap_err();
        let text = err.to_string();
        assert!(!text.contains("my-raw-key-value"));
        assert!(!text.contains("sk-or-abc"));
    }

    #[test]
    fn parse_models_response_validates_shape() {
        let ok = parse_models_response(br#"{"data":[{"id":"a/b"}]}"#, "openrouter.ai").unwrap();
        assert_eq!(ok.len(), 1);
        assert_eq!(ok[0]["id"], "a/b");

        let empty = parse_models_response(br#"{"data":"nope"}"#, "openrouter.ai").unwrap();
        assert!(empty.is_empty());

        assert!(matches!(
            parse_models_response(b"not-json", "openrouter.ai"),
            Err(OpenRouterError::InvalidJson { .. })
        ));
        assert!(matches!(
            parse_models_response(b"[]", "openrouter.ai"),
            Err(OpenRouterError::UnexpectedResponse { .. })
        ));
    }

    #[tokio::test]
    async fn stream_reasoning_off_by_default() {
        let (base_url, seen, server) = spawn_mock_server(vec![sse_response(&[
            json!({"choices": [{"delta": {"content": "click 1 2"}}]}),
            json!({"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 12, "cost": 0.001}}),
        ])])
        .await;

        let mut provider = create("google/gemini-3.1-flash-lite", "sk-or-test", base_url);
        let mut deltas = Vec::new();
        let outcome = provider
            .stream(&[Message::user("go")], &[], 600, |d| {
                deltas.push(d.to_string())
            })
            .await
            .expect("stream succeeds");
        server.await.unwrap();

        assert_eq!(outcome.text, "click 1 2");
        assert_eq!(deltas, vec!["click 1 2"]);
        assert!(!outcome.retried_for_mandatory_reasoning);
        assert!(!provider.reasoning_required());
        assert_eq!(outcome.timing.input_tokens, Some(50));
        assert_eq!(outcome.timing.output_tokens, Some(12));
        assert_eq!(outcome.timing.cost_usd, Some(0.001));

        let reqs = seen.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].path, "/api/v1/chat/completions");
        assert!(
            reqs[0]
                .headers
                .iter()
                .any(|(k, v)| k == "x-title" && v == "Freefall")
        );
        assert!(
            reqs[0]
                .headers
                .iter()
                .any(|(k, v)| k == "authorization" && v == "Bearer sk-or-test")
        );
        let body: Value = serde_json::from_str(&reqs[0].body).unwrap();
        assert_eq!(body["reasoning"], json!({ "enabled": false }));
        assert_eq!(body["usage"], json!({ "include": true }));
        assert_eq!(body["max_tokens"], json!(600));
    }

    #[tokio::test]
    async fn stream_mandatory_reasoning_retries_once_and_sticks() {
        let (base_url, seen, server) = spawn_mock_server(vec![
            mandatory_400(),
            sse_response(&[
                json!({"choices": [{"delta": {"content": "click 745 560"}}]}),
                json!({"choices": [], "usage": {"prompt_tokens": 1100, "completion_tokens": 140}}),
            ]),
            sse_response(&[json!({"choices": [{"delta": {"content": "done ok"}}]})]),
        ])
        .await;

        let mut provider =
            OpenRouterProvider::new("google/gemini-3.8-flash", "sk-or-test", base_url);
        let first = provider
            .stream(&[Message::user("go")], &[], 600, |_| {})
            .await
            .expect("retry succeeds");
        assert_eq!(first.text, "click 745 560");
        assert!(first.retried_for_mandatory_reasoning);
        assert!(provider.reasoning_required());
        assert_eq!(provider.timing().output_tokens, Some(140));

        // Subsequent turn goes straight to mandatory low reasoning effort.
        let second = provider
            .stream(&[Message::user("next")], &[], 600, |_| {})
            .await
            .expect("second turn succeeds");
        server.await.unwrap();
        assert_eq!(second.text, "done ok");
        assert!(!second.retried_for_mandatory_reasoning);

        let reqs = seen.lock().unwrap();
        assert_eq!(reqs.len(), 3);
        let b0: Value = serde_json::from_str(&reqs[0].body).unwrap();
        let b1: Value = serde_json::from_str(&reqs[1].body).unwrap();
        let b2: Value = serde_json::from_str(&reqs[2].body).unwrap();
        assert_eq!(b0["reasoning"], json!({ "enabled": false }));
        assert_eq!(b0["max_tokens"], json!(600));
        assert_eq!(b1["reasoning"], json!({ "effort": "low", "exclude": true }));
        assert_eq!(b1["max_tokens"], json!(600 + REASONING_HEADROOM));
        assert_eq!(b2["reasoning"], json!({ "effort": "low", "exclude": true }));
        assert_eq!(b2["max_tokens"], json!(600 + REASONING_HEADROOM));
    }

    #[tokio::test]
    async fn stream_does_not_loop_on_second_mandatory_refusal_or_retry_500_or_late_error() {
        // Second mandatory refusal returns error without looping.
        let (base_url, seen, server) =
            spawn_mock_server(vec![mandatory_400(), mandatory_400()]).await;
        let mut p = OpenRouterProvider::new("test/model", "sk-or-test", base_url);
        let err = p
            .stream(&[Message::user("go")], &[], 600, |_| {})
            .await
            .unwrap_err();
        server.await.unwrap();
        assert!(err.is_reasoning_mandatory());
        assert!(p.reasoning_required());
        assert_eq!(seen.lock().unwrap().len(), 2);

        // HTTP 500 mentioning mandatory reasoning is never retried.
        let (base_url, seen, server) = spawn_mock_server(vec![MockReply {
            status: 500,
            content_type: "application/json",
            body: json!({"error": {"message": "Reasoning is mandatory"}}).to_string(),
        }])
        .await;
        let mut p = OpenRouterProvider::new("test/model", "sk-or-test", base_url);
        assert!(
            p.stream(&[Message::user("go")], &[], 600, |_| {})
                .await
                .is_err()
        );
        server.await.unwrap();
        assert!(!p.reasoning_required());
        assert_eq!(seen.lock().unwrap().len(), 1);

        // Inline SSE error after text was already emitted is never retried.
        let late_body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"click 1\"}}]}\n\n",
            "data: {\"error\":{\"message\":\"Reasoning is mandatory for this endpoint.\"}}\n\n"
        );
        let (base_url, seen, server) = spawn_mock_server(vec![MockReply {
            status: 200,
            content_type: "text/event-stream",
            body: late_body.to_string(),
        }])
        .await;
        let mut p = OpenRouterProvider::new("test/model", "sk-or-test", base_url);
        let mut emitted = String::new();
        let err = p
            .stream(&[Message::user("go")], &[], 600, |d| emitted.push_str(d))
            .await
            .unwrap_err();
        server.await.unwrap();
        assert_eq!(emitted, "click 1");
        assert!(matches!(err, OpenRouterError::ApiError { .. }));
        assert!(!p.reasoning_required());
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn list_models_fetches_public_catalog_without_auth_header() {
        let (base_url, seen, server) = spawn_mock_server(vec![MockReply {
            status: 200,
            content_type: "application/json",
            body: json!({"data": [{"id": "google/gemini-3.8-flash"}]}).to_string(),
        }])
        .await;

        let models = list_models(&base_url).await.expect("list_models succeeds");
        server.await.unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0]["id"], "google/gemini-3.8-flash");

        let reqs = seen.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].method, "GET");
        assert_eq!(reqs[0].path, "/api/v1/models");
        assert!(!reqs[0].headers.iter().any(|(k, _)| k == "authorization"));
    }

    #[tokio::test]
    async fn stream_respects_pre_cancelled_watch_receiver() {
        let mut provider = OpenRouterProvider::with_default_base_url("test/model", "sk-or-test");
        let (_tx, rx) = watch::channel(true);
        let err = provider
            .stream_with_cancel(&[Message::user("go")], &[], &[], 600, Some(rx), |_| {})
            .await
            .unwrap_err();
        assert!(matches!(err, OpenRouterError::Cancelled));
    }
}
