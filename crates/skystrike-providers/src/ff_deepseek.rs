//! Pure-Rust DeepSeek Chat Completions (OpenAI-format) streaming planner adapter.
//!
//! Clean-room Rust implementation of Freefall's `providers/deepseek.py` and the
//! inherited `providers/openai_compatible.py`, `providers/_http.py`, and
//! `providers/base.py` semantics:
//! - Uses `norm1000` (0..=1000 normalized grid) by default because `deepseek-flash`
//!   lands accurately on targets in `norm1000` (whereas raw pixels often miss vertically).
//! - Explicitly sets `"thinking": {"type": "disabled"}` so default high-effort thinking
//!   does not delay the first command line or exhaust `max_tokens` before any command.
//! - Notes that `deepseek:deepseek-flash` always names the newest Flash vision model,
//!   while `deepseek-v4-pro` is text-only and cannot plan from screenshots.
//! - Streams SSE `data:` chunks incrementally without buffering the full reply, with
//!   multi-line JSON reassembly, `usage` + `cost` tracking, `finish_reason == "length"`
//!   truncation detection, inline error redaction, cooperative cancellation, TLS pre-warm,
//!   and background tail drain (`SSE_DRAIN_MS`) for keep-alive socket reuse.

use std::fmt;
use std::time::{Duration, Instant};

use base64::Engine;
use futures_util::StreamExt;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use skyproto::transport::{
    HTTP_KEEPALIVE_SECS, HTTP_LOCAL_READ_TIMEOUT_SECS, HTTP_REMOTE_READ_TIMEOUT_SECS, SSE_DRAIN_MS,
    is_loopback_url, url_origin,
};
use thiserror::Error;
use tokio::sync::watch;

use crate::ProviderError;
use crate::router::redact_provider_text;

/// Canonical Freefall vendor identifier for DeepSeek.
pub const VENDOR: &str = "deepseek";
/// Environment variable holding the DeepSeek API key.
pub const API_KEY_ENV: &str = "DEEPSEEK_API_KEY";
/// Default DeepSeek API base URL (Chat Completions lives at `{base_url}/chat/completions`).
pub const DEFAULT_BASE_URL: &str = "https://api.deepseek.com";
/// Default vision-capable DeepSeek planner model alias.
pub const DEFAULT_MODEL: &str = "deepseek-flash";
/// Text-only DeepSeek model that cannot plan directly from screen frames.
pub const TEXT_ONLY_MODEL: &str = "deepseek-v4-pro";
/// Default maximum completion tokens when not explicitly specified.
pub const DEFAULT_MAX_TOKENS: u32 = 800;
/// Default sampling temperature for OpenAI-compatible Chat Completions payloads.
pub const DEFAULT_TEMPERATURE: f64 = 0.2;
/// Normalized grid extent used by [`CoordinateSpace::Norm1000`].
pub const COORDINATE_GRID: u32 = 1000;

/// Default User-Agent header sent on DeepSeek HTTP requests.
pub const USER_AGENT: &str = "skystrike-freefall/0.4";
/// Default retry delay for transient HTTP/network blips.
pub const BLIP_WAIT: Duration = Duration::from_secs(1);
/// Maximum retry delay honored from a server `Retry-After` header.
pub const BLIP_MAX_WAIT: Duration = Duration::from_secs(5);

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const WARM_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_ERROR_BODY_CHARS: usize = 400;
const MAX_SSE_ERROR_CHARS: usize = 200;
const MAX_SSE_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Coordinate system in which a planner model emits screen positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CoordinateSpace {
    /// Raw screenshot pixel coordinates.
    Pixels,
    /// Normalized 0..=1000 grid over screenshot width and height.
    Norm1000,
}

impl CoordinateSpace {
    /// Returns the Freefall wire identifier (`"pixels"` or `"norm1000"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pixels => "pixels",
            Self::Norm1000 => "norm1000",
        }
    }
}

/// Converts a coordinate on the 0..=1000 grid into `[0, size - 1]` pixels,
/// matching `freefall.commands.grid_to_px`.
pub fn grid_to_px(value: i32, size: i32) -> i32 {
    if size <= 1 {
        return 0;
    }
    let v = value.clamp(0, (COORDINATE_GRID - 1) as i32) as f64;
    let px = (v / COORDINATE_GRID as f64 * size as f64).floor() as i32;
    px.clamp(0, size - 1)
}

/// Converts a width or height on the 0..=1000 grid into pixels (at least 1),
/// matching `freefall.commands.grid_len_to_px`.
pub fn grid_len_to_px(value: i32, size: i32) -> i32 {
    if size <= 0 {
        return 1;
    }
    let v = value.clamp(0, COORDINATE_GRID as i32) as f64;
    let px = (v / COORDINATE_GRID as f64 * size as f64).round() as i32;
    px.max(1)
}

/// Returns `true` when the given DeepSeek model supports screenshot image inputs.
///
/// `deepseek:deepseek-flash` always resolves to the newest Flash model (reads images).
/// `deepseek-v4-pro` is text-only and cannot plan from the screen.
pub fn is_vision_model(model: &str) -> bool {
    let leaf = model_leaf(model);
    !leaf.eq_ignore_ascii_case(TEXT_ONLY_MODEL)
        && !starts_with_ignore_ascii_case(leaf, "deepseek-v4-pro-")
}

/// Returns `true` when the model requires `temperature: 1` (e.g. Moonshot `kimi-*`).
pub fn requires_unit_temperature(model: &str) -> bool {
    starts_with_ignore_ascii_case(model_leaf(model), "kimi-")
}

fn model_leaf(model: &str) -> &str {
    model.trim().rsplit('/').next().unwrap_or(model)
}

fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.as_bytes()
        .get(..prefix.len())
        .is_some_and(|b| b.eq_ignore_ascii_case(prefix.as_bytes()))
}

/// Chat participant role in an OpenAI-compatible Chat Completions conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    /// Returns the wire-format role string expected by `/chat/completions`.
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub bytes: Vec<u8>,
    pub mime_type: String,
}

impl Frame {
    /// Creates a frame with explicit raw bytes and MIME media type.
    pub fn new(bytes: Vec<u8>, mime_type: impl Into<String>) -> Self {
        Self {
            bytes,
            mime_type: mime_type.into(),
        }
    }

    /// Creates a PNG frame.
    pub fn png(bytes: Vec<u8>) -> Self {
        Self::new(bytes, "image/png")
    }

    /// Creates a JPEG frame.
    pub fn jpeg(bytes: Vec<u8>) -> Self {
        Self::new(bytes, "image/jpeg")
    }

    /// Creates a WebP frame.
    pub fn webp(bytes: Vec<u8>) -> Self {
        Self::new(bytes, "image/webp")
    }

    /// Returns the base64 `data:<mime>;base64,...` URL matching `Frame.data_url()`.
    pub fn data_url(&self) -> String {
        let b64_len = self.bytes.len().div_ceil(3).saturating_mul(4);
        let mut url = String::with_capacity(
            "data:".len() + self.mime_type.len() + ";base64,".len() + b64_len,
        );
        url.push_str("data:");
        url.push_str(&self.mime_type);
        url.push_str(";base64,");
        base64::engine::general_purpose::STANDARD.encode_string(&self.bytes, &mut url);
        url
    }
}

/// Tool specification accepted by the provider contract (DeepSeek planner uses line commands).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// Wall-clock timing and usage metrics for a single streamed request.
#[derive(Debug, Clone)]
pub struct StreamTiming {
    pub request_start: Instant,
    pub headers_at: Option<Instant>,
    pub first_token_at: Option<Instant>,
    pub done_at: Option<Instant>,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    /// Provider-reported dollar cost when present (`usage.cost`). Never estimated locally.
    pub cost_usd: Option<f64>,
    pub finish_reason: Option<String>,
    /// True when `finish_reason == "length"` (reply hit `max_tokens`; last line may be partial).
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
            finish_reason: None,
            truncated: false,
        }
    }

    /// Records the moment response headers arrived (transport setup done).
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

    /// Time from request start to response headers.
    pub fn ttfb(&self) -> Option<Duration> {
        self.headers_at
            .map(|t| t.saturating_duration_since(self.request_start))
    }

    /// Time from request start to the first non-empty text delta.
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

/// Structured event emitted incrementally by [`DeepSeekSseParser`].
#[derive(Debug, Clone, PartialEq)]
pub enum DeepSeekStreamEvent {
    /// Non-empty assistant text delta (`choices[].delta.content`).
    TextDelta(String),
    /// Non-empty reasoning delta (`choices[].delta.reasoning_content`), never mixed into command text.
    ReasoningDelta(String),
    /// Completion finish reason reported by the server (e.g. `"stop"`, `"length"`).
    FinishReason(String),
    /// Token usage and optional provider-reported cost from `usage`.
    Usage {
        input_tokens: Option<u64>,
        output_tokens: Option<u64>,
        cost_usd: Option<f64>,
    },
    /// Terminal `data: [DONE]` sentinel.
    Done,
}

/// Final outcome of a completed DeepSeek streaming request.
#[derive(Debug, Clone)]
pub struct StreamOutcome {
    pub text: String,
    pub timing: StreamTiming,
}

/// Errors produced by the DeepSeek streaming adapter and SSE parser.
#[derive(Debug, Error)]
pub enum DeepSeekError {
    #[error("no DeepSeek API key (set DEEPSEEK_API_KEY)")]
    MissingApiKey,

    #[error("no base URL for deepseek")]
    MissingBaseUrl,

    #[error("invalid DeepSeek base URL: {0}")]
    InvalidBaseUrl(String),

    #[error("invalid HTTP header value: {0}")]
    InvalidHeader(String),

    #[error("DeepSeek stream cancelled by caller")]
    Cancelled,

    #[error("HTTP {status} from {host}: {message}")]
    HttpStatus {
        status: u16,
        host: String,
        message: String,
        retry_after: Option<Duration>,
    },

    #[error("DeepSeek transport error: {0}")]
    Transport(String),

    #[error("{host} sent no stream events (reply type {content_type})")]
    NoStreamEvents { host: String, content_type: String },

    #[error("deepseek error: {message}")]
    ApiError { message: String },

    #[error("SSE line exceeded maximum length of {max_bytes} bytes")]
    LineTooLong { max_bytes: usize },
}

impl DeepSeekError {
    /// Returns the HTTP status code when this error originated from an HTTP response.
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

    /// Returns the retry delay for transient HTTP/network blips, or `None` for permanent failures.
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

    /// One-sentence actionable hint for the user, matching `freefall.providers.base.next_step`.
    pub fn next_step(&self) -> Option<&'static str> {
        match self {
            Self::MissingApiKey => {
                Some("Set DEEPSEEK_API_KEY or enter a DeepSeek key in Settings > Models.")
            }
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
}

impl From<DeepSeekError> for ProviderError {
    fn from(err: DeepSeekError) -> Self {
        match err {
            DeepSeekError::MissingApiKey
            | DeepSeekError::MissingBaseUrl
            | DeepSeekError::InvalidBaseUrl(_)
            | DeepSeekError::InvalidHeader(_) => Self::Config(err.to_string()),
            other => Self::Transport(other.to_string()),
        }
    }
}

/// Returns `true` when `status` is a transient retryable model blip (429/500/502/503/504).
pub const fn is_blip_status(status: u16) -> bool {
    matches!(status, 429 | 500 | 502 | 503 | 504)
}

/// Parses a numeric `Retry-After` header value (delta seconds; HTTP dates are ignored).
pub fn parse_retry_after(value: Option<&str>) -> Option<Duration> {
    let raw = value?.trim();
    if raw.is_empty() {
        return None;
    }
    let secs: f64 = raw.parse().ok()?;
    if secs >= 0.0 && secs.is_finite() {
        Some(Duration::from_secs_f64(secs))
    } else {
        None
    }
}

/// Extracts a safe, credential-redacted error message from an HTTP error body.
///
/// Drops echoed account fields when JSON is structured, appends `(code)` after the message
/// when absent, redacts secret shapes before truncating to 400 characters.
pub fn safe_error_text(body: &[u8]) -> String {
    safe_error_text_limit(body, MAX_ERROR_BODY_CHARS)
}

fn safe_error_text_limit(body: &[u8], limit: usize) -> String {
    let raw = String::from_utf8_lossy(body);
    let text = if let Ok(value) = serde_json::from_str::<Value>(&raw) {
        let mut err = value.get("error").unwrap_or(&value);
        if let Some(first) = err.as_array().and_then(|arr| arr.first())
            && first.is_object()
        {
            err = first.get("error").unwrap_or(first);
        }
        if let Some(obj) = err.as_object() {
            let msg = obj
                .get("message")
                .or_else(|| obj.get("type"))
                .or_else(|| obj.get("status"))
                .and_then(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .or_else(|| Some(v.to_string()))
                })
                .unwrap_or_else(|| err.to_string());
            let code = obj
                .get("code")
                .or_else(|| obj.get("status"))
                .and_then(|v| match v {
                    Value::String(s) if !s.is_empty() => Some(s.clone()),
                    Value::Number(n) => Some(n.to_string()),
                    _ => None,
                });
            match code {
                Some(c) if !msg.contains(&c) => format!("{msg} ({c})"),
                _ => msg,
            }
        } else if let Some(s) = err.as_str() {
            s.to_owned()
        } else {
            err.to_string()
        }
    } else {
        raw.into_owned()
    };
    // Scrub before slicing so a key prefix is never left half-visible at the boundary.
    let redacted = redact_provider_text(&text);
    truncate_chars(&redacted, limit)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

/// Hint appended after HTTP 404 responses so users can correct a mismatched model spec.
pub fn model_not_found_hint(model_spec: &str) -> String {
    let vendor = model_spec.split(':').next().unwrap_or(VENDOR);
    format!(
        " Freefall asked this server for the model \"{model_spec}\", from the `provider` setting. \
Pick a model the server has: in the app, Settings > Models; in ~/.config/freefall/config.toml, \
provider = \"{vendor}:<model name>\"."
    )
}

/// Validates a DeepSeek base URL against credential leakage and cleartext rules
/// matching `freefall.config.check_base_url`. Never echoes the raw URL in errors.
pub fn validate_base_url(base_url: &str, allow_cleartext: bool) -> Result<String, DeepSeekError> {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(DeepSeekError::MissingBaseUrl);
    }
    let parsed = reqwest::Url::parse(trimmed).map_err(|_| {
        DeepSeekError::InvalidBaseUrl(format!("base URL for '{VENDOR}' is not a valid URL"))
    })?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(DeepSeekError::InvalidBaseUrl(format!(
            "base URL for '{VENDOR}' must not contain credentials"
        )));
    }
    let scheme = parsed.scheme();
    if scheme != "http" && scheme != "https" {
        return Err(DeepSeekError::InvalidBaseUrl(format!(
            "base URL for '{VENDOR}' must be an http:// or https:// URL"
        )));
    }
    let host = parsed.host_str().ok_or_else(|| {
        DeepSeekError::InvalidBaseUrl(format!(
            "base URL for '{VENDOR}' must be an http:// or https:// URL"
        ))
    })?;
    if scheme == "http" && !is_loopback_url(trimmed) && !allow_cleartext {
        return Err(DeepSeekError::InvalidBaseUrl(format!(
            "base URL for '{VENDOR}' uses cleartext http:// to '{host}', which would send keys \
and screenshots unencrypted; use https://, an SSH tunnel to a local port, or allow cleartext explicitly"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Builds the base HTTP headers for DeepSeek Chat Completions requests.
///
/// Mirrors `DeepSeekProvider.headers()`: fails immediately when the API key is missing
/// or blank rather than sending an unauthenticated request.
pub fn build_headers(api_key: Option<&str>) -> Result<HeaderMap, DeepSeekError> {
    let key = api_key
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .ok_or(DeepSeekError::MissingApiKey)?;
    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    let bearer = format!("Bearer {key}");
    let auth_value = HeaderValue::from_str(&bearer).map_err(|_| {
        DeepSeekError::InvalidHeader("authorization header contains invalid bytes".into())
    })?;
    headers.insert(AUTHORIZATION, auth_value);
    Ok(headers)
}

/// Builds the OpenAI-compatible Chat Completions streaming payload, matching
/// `openai_compatible.build_payload`.
pub fn build_base_payload(
    model: &str,
    messages: &[Message],
    images: &[Frame],
    max_tokens: u32,
) -> Value {
    let mut out: Vec<Value> = Vec::with_capacity(messages.len() + usize::from(!images.is_empty()));
    for m in messages {
        out.push(json!({
            "role": m.role.as_str(),
            "content": m.content,
        }));
    }

    if !images.is_empty() {
        let needs_user = out
            .last()
            .and_then(|v| v.get("role"))
            .and_then(Value::as_str)
            != Some("user");
        if needs_user {
            out.push(json!({
                "role": "user",
                "content": "",
            }));
        }
        let last = out.last_mut().expect("non-empty message list");
        let text = last
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let mut parts: Vec<Value> =
            Vec::with_capacity(images.len() + usize::from(!text.is_empty()));
        for f in images {
            parts.push(json!({
                "type": "image_url",
                "image_url": {
                    "url": f.data_url(),
                }
            }));
        }
        if !text.is_empty() {
            parts.push(json!({
                "type": "text",
                "text": text,
            }));
        }
        last["content"] = Value::Array(parts);
    }

    let temperature = if requires_unit_temperature(model) {
        json!(1)
    } else {
        json!(DEFAULT_TEMPERATURE)
    };

    json!({
        "model": model,
        "messages": out,
        "stream": true,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream_options": {
            "include_usage": true,
        }
    })
}

/// Builds the DeepSeek Chat Completions payload with `"thinking": {"type": "disabled"}`.
///
/// Thinking is enabled by default at high effort on DeepSeek, which would delay the first
/// command line and can consume `max_tokens` before any command is emitted.
pub fn build_deepseek_payload(
    model: &str,
    messages: &[Message],
    images: &[Frame],
    max_tokens: u32,
) -> Value {
    let mut payload = build_base_payload(model, messages, images, max_tokens);
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("thinking".to_owned(), json!({ "type": "disabled" }));
    }
    payload
}

/// Incremental zero-buffering SSE framing and multi-line JSON object reassembler,
/// matching `freefall.providers._http.sse_json` and `_sse_data`.
#[derive(Debug, Default)]
pub struct SseJsonParser {
    line_buf: Vec<u8>,
    pending_data: Vec<String>,
    saw_data: bool,
    done: bool,
}

/// One framed step from [`SseJsonParser`].
#[derive(Debug, Clone, PartialEq)]
pub enum SseJsonFrame {
    /// A parsed SSE JSON object event.
    Event(Value),
    /// The terminal `data: [DONE]` marker; no further events should be parsed.
    Done,
}

impl SseJsonParser {
    /// Creates a new incremental SSE JSON parser.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if at least one non-empty `data:` field was observed.
    pub fn saw_data(&self) -> bool {
        self.saw_data
    }

    /// Returns `true` if `data: [DONE]` has already been processed.
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Feeds raw chunk bytes and emits any complete JSON events or `[DONE]` immediately.
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Result<Vec<SseJsonFrame>, DeepSeekError> {
        let mut out = Vec::new();
        if self.done {
            return Ok(out);
        }
        let mut rest = chunk;
        while !rest.is_empty() {
            if let Some(pos) = rest.iter().position(|&b| b == b'\n') {
                let segment = &rest[..pos];
                if segment.len() > MAX_SSE_LINE_BYTES.saturating_sub(self.line_buf.len()) {
                    return Err(DeepSeekError::LineTooLong {
                        max_bytes: MAX_SSE_LINE_BYTES,
                    });
                }
                self.line_buf.extend_from_slice(segment);
                if self.line_buf.last() == Some(&b'\r') {
                    self.line_buf.pop();
                }
                let mut line_buf = std::mem::take(&mut self.line_buf);
                let line = String::from_utf8_lossy(&line_buf);
                self.process_line(&line, &mut out);
                drop(line);
                line_buf.clear();
                self.line_buf = line_buf;
                if self.done {
                    break;
                }
                rest = &rest[pos + 1..];
            } else {
                if rest.len() > MAX_SSE_LINE_BYTES.saturating_sub(self.line_buf.len()) {
                    return Err(DeepSeekError::LineTooLong {
                        max_bytes: MAX_SSE_LINE_BYTES,
                    });
                }
                self.line_buf.extend_from_slice(rest);
                break;
            }
        }
        Ok(out)
    }

    /// Flushes any trailing line and buffered multi-line JSON at EOF, validating that
    /// at least one `data:` event was received unless the stream already ended with `[DONE]`.
    pub fn finish(
        &mut self,
        host: &str,
        content_type: &str,
    ) -> Result<Vec<SseJsonFrame>, DeepSeekError> {
        let mut out = Vec::new();
        if !self.done && !self.line_buf.is_empty() {
            if self.line_buf.last() == Some(&b'\r') {
                self.line_buf.pop();
            }
            let mut line_buf = std::mem::take(&mut self.line_buf);
            let line = String::from_utf8_lossy(&line_buf);
            self.process_line(&line, &mut out);
            drop(line);
            line_buf.clear();
            self.line_buf = line_buf;
        }
        if !self.done {
            if !self.saw_data {
                let kind = content_type
                    .split(';')
                    .next()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("no content type");
                return Err(DeepSeekError::NoStreamEvents {
                    host: host.to_owned(),
                    content_type: kind.to_owned(),
                });
            }
            self.flush_pending(&mut out);
        }
        Ok(out)
    }

    fn process_line(&mut self, line: &str, out: &mut Vec<SseJsonFrame>) {
        if line.is_empty() {
            self.flush_pending(out);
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
            self.flush_pending(out);
            self.done = true;
            out.push(SseJsonFrame::Done);
            return;
        }
        if !self.pending_data.is_empty() {
            self.pending_data.push(data.to_owned());
            return;
        }
        match serde_json::from_str::<Value>(data) {
            Ok(Value::Object(map)) => {
                out.push(SseJsonFrame::Event(Value::Object(map)));
            }
            Ok(_) => {}
            Err(err) if err.is_eof() => {
                self.pending_data.push(data.to_owned());
            }
            Err(_) => {}
        }
    }

    fn flush_pending(&mut self, out: &mut Vec<SseJsonFrame>) {
        if self.pending_data.is_empty() {
            return;
        }
        let raw = self.pending_data.join("\n");
        self.pending_data.clear();
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&raw) {
            out.push(SseJsonFrame::Event(Value::Object(map)));
        }
    }
}

/// Stateful OpenAI-compatible Chat Completions SSE parser used by [`DeepSeekProvider`].
#[derive(Debug)]
pub struct DeepSeekSseParser {
    framing: SseJsonParser,
    pub timing: StreamTiming,
}

impl Default for DeepSeekSseParser {
    fn default() -> Self {
        Self::new()
    }
}

impl DeepSeekSseParser {
    /// Creates a new parser with a fresh [`StreamTiming`] anchored at `Instant::now()`.
    pub fn new() -> Self {
        Self {
            framing: SseJsonParser::new(),
            timing: StreamTiming::new(),
        }
    }

    /// Returns `true` when `data: [DONE]` has been processed.
    pub fn is_done(&self) -> bool {
        self.framing.is_done()
    }

    /// Feeds raw SSE bytes and returns decoded [`DeepSeekStreamEvent`] values in arrival order.
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Result<Vec<DeepSeekStreamEvent>, DeepSeekError> {
        let frames = self.framing.push_bytes(chunk)?;
        self.handle_frames(frames)
    }

    /// Flushes remaining buffered SSE data at EOF and marks completion timing.
    pub fn finish(
        &mut self,
        host: &str,
        content_type: &str,
    ) -> Result<Vec<DeepSeekStreamEvent>, DeepSeekError> {
        let frames = self.framing.finish(host, content_type)?;
        let events = self.handle_frames(frames)?;
        self.timing.mark_done();
        Ok(events)
    }

    /// Processes a single already-parsed JSON event object.
    pub fn handle_event(
        &mut self,
        ev: &Map<String, Value>,
    ) -> Result<Vec<DeepSeekStreamEvent>, DeepSeekError> {
        let mut out = Vec::new();
        if let Some(err) = ev.get("error") {
            let msg = match err {
                Value::Object(obj) => obj
                    .get("message")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .or_else(|| obj.get("message").map(Value::to_string))
                    .unwrap_or_default(),
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            let redacted = truncate_chars(&redact_provider_text(&msg), MAX_SSE_ERROR_CHARS);
            return Err(DeepSeekError::ApiError { message: redacted });
        }

        if let Some(choices) = ev.get("choices").and_then(Value::as_array) {
            for choice in choices {
                if let Some(delta) = choice.get("delta").and_then(Value::as_object) {
                    if let Some(reasoning) = delta.get("reasoning_content").and_then(Value::as_str)
                        && !reasoning.is_empty()
                    {
                        out.push(DeepSeekStreamEvent::ReasoningDelta(reasoning.to_owned()));
                    }
                    if let Some(text) = delta.get("content").and_then(Value::as_str)
                        && !text.is_empty()
                    {
                        self.timing.mark_token();
                        out.push(DeepSeekStreamEvent::TextDelta(text.to_owned()));
                    }
                }
                if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str)
                    && !reason.is_empty()
                {
                    if reason == "length" {
                        self.timing.truncated = true;
                    }
                    self.timing.finish_reason = Some(reason.to_owned());
                    out.push(DeepSeekStreamEvent::FinishReason(reason.to_owned()));
                }
            }
        }

        if let Some(usage) = ev.get("usage").and_then(Value::as_object) {
            let input_tokens = usage.get("prompt_tokens").and_then(Value::as_u64);
            let output_tokens = usage.get("completion_tokens").and_then(Value::as_u64);
            let cost_usd = usage.get("cost").and_then(|v| {
                // Reject booleans explicitly (serde_json already distinguishes them from numbers).
                v.as_f64().filter(|c| c.is_finite() && *c >= 0.0)
            });
            if input_tokens.is_some() {
                self.timing.input_tokens = input_tokens;
            }
            if output_tokens.is_some() {
                self.timing.output_tokens = output_tokens;
            }
            if cost_usd.is_some() {
                self.timing.cost_usd = cost_usd;
            }
            out.push(DeepSeekStreamEvent::Usage {
                input_tokens,
                output_tokens,
                cost_usd,
            });
        }

        Ok(out)
    }

    fn handle_frames(
        &mut self,
        frames: Vec<SseJsonFrame>,
    ) -> Result<Vec<DeepSeekStreamEvent>, DeepSeekError> {
        let mut events = Vec::with_capacity(frames.len());
        for frame in frames {
            match frame {
                SseJsonFrame::Event(Value::Object(map)) => {
                    events.extend(self.handle_event(&map)?);
                }
                SseJsonFrame::Event(_) => {}
                SseJsonFrame::Done => {
                    self.timing.mark_done();
                    events.push(DeepSeekStreamEvent::Done);
                }
            }
        }
        Ok(events)
    }
}

/// Minimal config lookup contract mirroring `freefall.config.Config` for [`create`].
pub trait DeepSeekConfig {
    /// Returns the configured API key for `vendor`, if any.
    fn api_key(&self, vendor: &str) -> Option<String>;
    /// Returns the configured base URL for `vendor`.
    fn base_url(&self, vendor: &str) -> String;
}

/// DeepSeek Chat Completions streaming planner adapter.
///
/// Always configures [`CoordinateSpace::Norm1000`] and disables default thinking so
/// command lines stream immediately and land accurately on target controls.
#[derive(Clone)]
pub struct DeepSeekProvider {
    model: String,
    name: String,
    api_key: Option<String>,
    base_url: String,
    coordinate_space: CoordinateSpace,
    allow_cleartext: bool,
    client: Option<reqwest::Client>,
    timing: StreamTiming,
}

impl fmt::Debug for DeepSeekProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeepSeekProvider")
            .field("vendor", &VENDOR)
            .field("model", &self.model)
            .field("name", &self.name)
            .field(
                "api_key",
                &self
                    .api_key
                    .as_deref()
                    .filter(|k| !k.trim().is_empty())
                    .map(|_| "<redacted>")
                    .unwrap_or("<unset>"),
            )
            .field("base_url", &self.base_url)
            .field("coordinate_space", &self.coordinate_space)
            .field("allow_cleartext", &self.allow_cleartext)
            .finish()
    }
}

impl DeepSeekProvider {
    /// Constructs a new DeepSeek provider adapter using `norm1000` coordinate space.
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
    ) -> Self {
        let model = model.into();
        let name = format!("{VENDOR}:{model}");
        let base_url = base_url.into().trim().trim_end_matches('/').to_owned();
        Self {
            model,
            name,
            api_key,
            base_url,
            coordinate_space: CoordinateSpace::Norm1000,
            allow_cleartext: false,
            client: None,
            timing: StreamTiming::new(),
        }
    }

    /// Creates a provider using the canonical default base URL (`https://api.deepseek.com`).
    pub fn with_default_base_url(model: impl Into<String>, api_key: Option<String>) -> Self {
        Self::new(model, api_key, DEFAULT_BASE_URL)
    }

    /// Allows cleartext `http://` to non-loopback hosts (default `false`).
    pub fn with_allow_cleartext(mut self, allow: bool) -> Self {
        self.allow_cleartext = allow;
        self
    }

    /// Returns the vendor identifier (`"deepseek"`).
    pub const fn vendor(&self) -> &'static str {
        VENDOR
    }

    /// Returns the configured model identifier (e.g. `"deepseek-flash"`).
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Returns the canonical provider spec string (`"deepseek:<model>"`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the normalized base URL without trailing slash.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Returns the coordinate space used by DeepSeek (`CoordinateSpace::Norm1000`).
    pub const fn coordinate_space(&self) -> CoordinateSpace {
        self.coordinate_space
    }

    /// Returns whether the configured model accepts screen images.
    /// (`deepseek-v4-pro` is text-only; `deepseek-flash` reads images.)
    pub fn supports_images(&self) -> bool {
        is_vision_model(&self.model)
    }

    /// DeepSeek Chat Completions does not accept direct audio input.
    pub const fn supports_audio_in(&self) -> bool {
        false
    }

    /// Returns `true` when a non-empty API key is configured.
    pub fn has_api_key(&self) -> bool {
        self.api_key
            .as_deref()
            .is_some_and(|k| !k.trim().is_empty())
    }

    /// Returns the timing record from the most recent `stream()` call.
    pub fn timing(&self) -> &StreamTiming {
        &self.timing
    }

    /// Returns the full Chat Completions endpoint URL (`{base_url}/chat/completions`).
    pub fn endpoint_url(&self) -> Result<String, DeepSeekError> {
        let base = validate_base_url(&self.base_url, self.allow_cleartext)?;
        Ok(format!("{base}/chat/completions"))
    }

    /// Builds authenticated HTTP headers, failing with [`DeepSeekError::MissingApiKey`]
    /// if no API key is configured.
    pub fn headers(&self) -> Result<HeaderMap, DeepSeekError> {
        build_headers(self.api_key.as_deref())
    }

    /// Builds the DeepSeek Chat Completions JSON request payload with thinking disabled.
    pub fn payload(&self, messages: &[Message], images: &[Frame], max_tokens: u32) -> Value {
        build_deepseek_payload(&self.model, messages, images, max_tokens)
    }

    /// Returns (and lazily initializes) the pooled `reqwest::Client` configured with
    /// Freefall keep-alive and loopback/remote timeout policies.
    pub fn http_client(&mut self) -> Result<reqwest::Client, DeepSeekError> {
        if let Some(ref c) = self.client {
            return Ok(c.clone());
        }
        let client = build_http_client(&self.base_url)?;
        self.client = Some(client.clone());
        Ok(client)
    }

    /// Opens the pooled TLS connection with a lightweight `HEAD` to the server origin.
    ///
    /// Skips loopback and non-HTTPS URLs, never sends credentials or screen data, and
    /// ignores transient failures (the real request reports its own errors).
    pub async fn warm(&mut self) -> bool {
        let Ok(parsed) = reqwest::Url::parse(&self.base_url) else {
            return false;
        };
        if parsed.scheme() != "https" || is_loopback_url(&self.base_url) {
            return false;
        }
        let Ok(client) = self.http_client() else {
            return false;
        };
        let origin = url_origin(&self.base_url);
        let root = format!("{origin}/");
        client.head(root).timeout(WARM_TIMEOUT).send().await.is_ok()
    }

    /// Streams a Chat Completions turn, invoking `on_delta` for each non-empty text chunk
    /// as soon as it arrives without buffering the complete reply.
    pub async fn stream<F>(
        &mut self,
        messages: &[Message],
        images: &[Frame],
        max_tokens: u32,
        cancel: Option<&watch::Receiver<bool>>,
        mut on_delta: F,
    ) -> Result<StreamOutcome, DeepSeekError>
    where
        F: FnMut(&str),
    {
        if is_cancelled(cancel) {
            return Err(DeepSeekError::Cancelled);
        }
        let endpoint = self.endpoint_url()?;
        let headers = self.headers()?;
        let payload = self.payload(messages, images, max_tokens);
        let client = self.http_client()?;
        let host = reqwest::Url::parse(&endpoint)
            .ok()
            .and_then(|u| u.host_str().map(str::to_owned))
            .unwrap_or_else(|| VENDOR.to_owned());

        let mut parser = DeepSeekSseParser::new();
        self.timing = parser.timing.clone();

        let response = client
            .post(&endpoint)
            .headers(headers)
            .json(&payload)
            .send()
            .await
            .map_err(|e| DeepSeekError::Transport(redact_provider_text(&e.to_string())))?;

        parser.timing.mark_headers();
        let status = response.status();
        let content_type = response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_owned();

        if !status.is_success() {
            let retry_after = parse_retry_after(
                response
                    .headers()
                    .get("retry-after")
                    .and_then(|v| v.to_str().ok()),
            );
            let body = response
                .bytes()
                .await
                .map_err(|e| DeepSeekError::Transport(redact_provider_text(&e.to_string())))?;
            let mut message = safe_error_text(&body);
            if status.as_u16() == 404 {
                message.push_str(&model_not_found_hint(&self.name));
            }
            self.timing = parser.timing.clone();
            return Err(DeepSeekError::HttpStatus {
                status: status.as_u16(),
                host,
                message,
                retry_after,
            });
        }

        let mut byte_stream = response.bytes_stream();
        let mut collected = String::new();
        let mut saw_done = false;

        loop {
            if is_cancelled(cancel) {
                self.timing = parser.timing.clone();
                return Err(DeepSeekError::Cancelled);
            }
            let next_chunk = match cancel {
                Some(rx) => {
                    let mut rx_clone = rx.clone();
                    tokio::select! {
                        biased;
                        changed = rx_clone.changed() => {
                            if changed.is_ok() && *rx_clone.borrow() {
                                self.timing = parser.timing.clone();
                                return Err(DeepSeekError::Cancelled);
                            }
                            continue;
                        }
                        item = byte_stream.next() => item,
                    }
                }
                None => byte_stream.next().await,
            };

            let Some(chunk_res) = next_chunk else {
                break;
            };
            let chunk = chunk_res
                .map_err(|e| DeepSeekError::Transport(redact_provider_text(&e.to_string())))?;
            let events = match parser.push_bytes(&chunk) {
                Ok(ev) => ev,
                Err(err) => {
                    self.timing = parser.timing.clone();
                    return Err(err);
                }
            };
            for ev in events {
                match ev {
                    DeepSeekStreamEvent::TextDelta(delta) => {
                        on_delta(&delta);
                        collected.push_str(&delta);
                    }
                    DeepSeekStreamEvent::Done => {
                        saw_done = true;
                    }
                    DeepSeekStreamEvent::ReasoningDelta(_)
                    | DeepSeekStreamEvent::FinishReason(_)
                    | DeepSeekStreamEvent::Usage { .. } => {}
                }
            }
            if saw_done {
                drain_tail_in_background(byte_stream);
                break;
            }
        }

        if !saw_done {
            let tail_events = match parser.finish(&host, &content_type) {
                Ok(ev) => ev,
                Err(err) => {
                    self.timing = parser.timing.clone();
                    return Err(err);
                }
            };
            for ev in tail_events {
                if let DeepSeekStreamEvent::TextDelta(delta) = ev {
                    on_delta(&delta);
                    collected.push_str(&delta);
                }
            }
        }

        parser.timing.mark_done();
        self.timing = parser.timing.clone();
        Ok(StreamOutcome {
            text: collected,
            timing: self.timing.clone(),
        })
    }

    /// Convenience wrapper around [`Self::stream`] that collects the full reply text.
    pub async fn stream_collect(
        &mut self,
        messages: &[Message],
        images: &[Frame],
        max_tokens: u32,
        cancel: Option<&watch::Receiver<bool>>,
    ) -> Result<StreamOutcome, DeepSeekError> {
        self.stream(messages, images, max_tokens, cancel, |_| {})
            .await
    }
}

/// Factory function matching `freefall.providers.deepseek.create(model, config)`.
pub fn create<C: DeepSeekConfig>(model: impl Into<String>, config: &C) -> DeepSeekProvider {
    DeepSeekProvider::new(model, config.api_key(VENDOR), config.base_url(VENDOR))
}

fn is_cancelled(cancel: Option<&watch::Receiver<bool>>) -> bool {
    cancel.is_some_and(|rx| *rx.borrow())
}

fn build_http_client(base_url: &str) -> Result<reqwest::Client, DeepSeekError> {
    let is_local = is_loopback_url(base_url);
    let read_timeout = Duration::from_secs(if is_local {
        HTTP_LOCAL_READ_TIMEOUT_SECS
    } else {
        HTTP_REMOTE_READ_TIMEOUT_SECS
    });
    let mut builder = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(CONNECT_TIMEOUT)
        .read_timeout(read_timeout)
        .pool_idle_timeout(Duration::from_secs(HTTP_KEEPALIVE_SECS))
        .redirect(reqwest::redirect::Policy::none());
    if is_local {
        builder = builder.no_proxy();
    }
    builder
        .build()
        .map_err(|e| DeepSeekError::Transport(redact_provider_text(&e.to_string())))
}

fn drain_tail_in_background<S, B>(mut stream: S)
where
    S: futures_util::Stream<Item = Result<B, reqwest::Error>> + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let _ = tokio::time::timeout(Duration::from_millis(SSE_DRAIN_MS), async {
            while let Some(Ok(_)) = stream.next().await {}
        })
        .await;
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    struct MockConfig {
        key: Option<String>,
        base_url: String,
    }

    impl DeepSeekConfig for MockConfig {
        fn api_key(&self, vendor: &str) -> Option<String> {
            assert_eq!(vendor, "deepseek");
            self.key.clone()
        }

        fn base_url(&self, vendor: &str) -> String {
            assert_eq!(vendor, "deepseek");
            self.base_url.clone()
        }
    }

    #[test]
    fn provider_defaults_and_norm1000_space() {
        let p = DeepSeekProvider::with_default_base_url(DEFAULT_MODEL, Some("sk-test".into()));
        assert_eq!(p.vendor(), "deepseek");
        assert_eq!(p.model(), "deepseek-flash");
        assert_eq!(p.name(), "deepseek:deepseek-flash");
        assert_eq!(p.base_url(), "https://api.deepseek.com");
        assert_eq!(p.coordinate_space(), CoordinateSpace::Norm1000);
        assert_eq!(p.coordinate_space().as_str(), "norm1000");
        assert!(p.supports_images());
        assert!(!p.supports_audio_in());
        assert!(p.has_api_key());
        assert_eq!(
            p.endpoint_url().unwrap(),
            "https://api.deepseek.com/chat/completions"
        );

        let text_only = DeepSeekProvider::with_default_base_url(TEXT_ONLY_MODEL, None);
        assert!(!text_only.supports_images());
        assert!(!text_only.has_api_key());
    }

    #[test]
    fn debug_redacts_api_key() {
        let secret = "sk-deepseek-super-secret-value";
        let p = DeepSeekProvider::with_default_base_url(DEFAULT_MODEL, Some(secret.into()));
        let rendered = format!("{p:?}");
        assert!(!rendered.contains(secret));
        assert!(rendered.contains("<redacted>"));

        let unset = DeepSeekProvider::with_default_base_url(DEFAULT_MODEL, None);
        assert!(format!("{unset:?}").contains("<unset>"));
    }

    #[test]
    fn headers_require_non_empty_key() {
        for key in [None, Some(""), Some("   ")] {
            let err = build_headers(key).unwrap_err();
            assert!(matches!(err, DeepSeekError::MissingApiKey));
            assert_eq!(
                err.to_string(),
                "no DeepSeek API key (set DEEPSEEK_API_KEY)"
            );
        }

        let headers = build_headers(Some("  sk-12345  ")).unwrap();
        assert_eq!(
            headers.get(CONTENT_TYPE).and_then(|v| v.to_str().ok()),
            Some("application/json")
        );
        assert_eq!(
            headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok()),
            Some("Bearer sk-12345")
        );
        assert!(matches!(
            build_headers(Some("bad\nkey")).unwrap_err(),
            DeepSeekError::InvalidHeader(_)
        ));
    }

    #[test]
    fn payload_disables_thinking_and_omits_reasoning_effort() {
        let messages = vec![Message::system("You plan."), Message::user("Click Save")];
        let payload = build_deepseek_payload(DEFAULT_MODEL, &messages, &[], 512);
        assert_eq!(payload["model"], "deepseek-flash");
        assert_eq!(payload["stream"], true);
        assert_eq!(payload["max_tokens"], 512);
        assert_eq!(payload["temperature"], 0.2);
        assert_eq!(payload["stream_options"]["include_usage"], true);
        assert_eq!(payload["thinking"], json!({ "type": "disabled" }));
        assert!(payload.get("reasoning_effort").is_none());
        assert!(payload.get("think").is_none());
    }

    #[test]
    fn payload_handles_images_and_kimi_temperature() {
        let frames = vec![Frame::png(vec![1, 2, 3])];
        let messages = vec![Message::user("Find the button")];
        let p = build_deepseek_payload("moonshotai/kimi-k2.5", &messages, &frames, 800);
        assert_eq!(p["temperature"], 1);
        let content = p["messages"][0]["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["type"], "image_url");
        assert_eq!(content[0]["image_url"]["url"], "data:image/png;base64,AQID");
        assert_eq!(
            content[1],
            json!({ "type": "text", "text": "Find the button" })
        );

        // Empty message list gets a synthetic user turn.
        let synthetic = build_deepseek_payload(DEFAULT_MODEL, &[], &frames, 800);
        assert_eq!(synthetic["messages"].as_array().unwrap().len(), 1);
        assert_eq!(synthetic["messages"][0]["role"], "user");
        assert_eq!(
            synthetic["messages"][0]["content"]
                .as_array()
                .unwrap()
                .len(),
            1
        );

        // Trailing assistant turn appends a new user turn for frames.
        let trailing_assistant = vec![Message::assistant("ok")];
        let p2 = build_deepseek_payload(DEFAULT_MODEL, &trailing_assistant, &frames, 800);
        assert_eq!(p2["messages"].as_array().unwrap().len(), 2);
        assert_eq!(p2["messages"][1]["role"], "user");
    }

    #[test]
    fn grid_conversion_matches_freefall_rules() {
        assert_eq!(grid_to_px(0, 1920), 0);
        assert_eq!(grid_to_px(500, 1000), 500);
        assert_eq!(grid_to_px(1000, 1920), 1918);
        assert_eq!(grid_to_px(-50, 1920), 0);
        assert_eq!(grid_to_px(500, 1), 0);
        assert_eq!(grid_len_to_px(0, 1920), 1);
        assert_eq!(grid_len_to_px(500, 1920), 960);
        assert_eq!(grid_len_to_px(1200, 1000), 1000);
    }

    #[test]
    fn validate_base_url_enforces_security_rules() {
        assert_eq!(
            validate_base_url("https://api.deepseek.com/", false).unwrap(),
            "https://api.deepseek.com"
        );
        assert_eq!(
            validate_base_url("http://127.0.0.1:8080/v1", false).unwrap(),
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(
            validate_base_url("http://localhost:11434/v1", false).unwrap(),
            "http://localhost:11434/v1"
        );
        assert!(matches!(
            validate_base_url("", false),
            Err(DeepSeekError::MissingBaseUrl)
        ));
        let cred_err = validate_base_url("https://user:secret@api.deepseek.com", false)
            .unwrap_err()
            .to_string();
        assert!(!cred_err.contains("secret"));
        assert!(cred_err.contains("credentials"));
        assert!(validate_base_url("ftp://api.deepseek.com", false).is_err());
        assert!(validate_base_url("http://api.deepseek.com", false).is_err());
        assert!(validate_base_url("http://api.deepseek.com", true).is_ok());
    }

    #[test]
    fn sse_json_parser_handles_fragmentation_multiline_and_done() {
        let mut p = SseJsonParser::new();
        let part1 = b": keepalive\r\ndata: {\"a\": 1}\r\n\r\ndata: {\"b\":\r\n";
        let ev1 = p.push_bytes(part1).unwrap();
        assert_eq!(ev1, vec![SseJsonFrame::Event(json!({ "a": 1 }))]);

        let part2 = b"data: 2}\r\n\r\ndata:   \r\ndata: [DONE]\r\ndata: {\"ignored\": 3}\r\n";
        let ev2 = p.push_bytes(part2).unwrap();
        assert_eq!(
            ev2,
            vec![SseJsonFrame::Event(json!({ "b": 2 })), SseJsonFrame::Done,]
        );
        assert!(p.is_done());
        assert!(p.saw_data());
        assert!(
            p.finish("api.deepseek.com", "text/event-stream")
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn sse_json_parser_rejects_empty_stream_and_flushes_eof() {
        let mut empty = SseJsonParser::new();
        let err = empty
            .finish("api.deepseek.com", "text/html; charset=utf-8")
            .unwrap_err();
        assert_eq!(
            err.to_string(),
            "api.deepseek.com sent no stream events (reply type text/html)"
        );

        let mut no_nl = SseJsonParser::new();
        assert!(no_nl.push_bytes(b"data: {\"x\": 42}").unwrap().is_empty());
        assert_eq!(
            no_nl
                .finish("api.deepseek.com", "text/event-stream")
                .unwrap(),
            vec![SseJsonFrame::Event(json!({ "x": 42 }))]
        );
    }

    #[test]
    fn deepseek_sse_parser_streams_text_usage_truncation_and_errors() {
        let mut p = DeepSeekSseParser::new();
        let chunk = concat!(
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hmm\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"click 500 \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"300\"},\"finish_reason\":\"length\"}]}\n\n",
            "data: {\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":9,\"cost\":0.004}}\n\n",
            "data: [DONE]\n\n"
        );
        let events = p.push_bytes(chunk.as_bytes()).unwrap();
        assert_eq!(
            events,
            vec![
                DeepSeekStreamEvent::ReasoningDelta("hmm".into()),
                DeepSeekStreamEvent::TextDelta("click 500 ".into()),
                DeepSeekStreamEvent::TextDelta("300".into()),
                DeepSeekStreamEvent::FinishReason("length".into()),
                DeepSeekStreamEvent::Usage {
                    input_tokens: Some(120),
                    output_tokens: Some(9),
                    cost_usd: Some(0.004),
                },
                DeepSeekStreamEvent::Done,
            ]
        );
        assert!(p.timing.first_token_at.is_some());
        assert!(p.timing.done_at.is_some());
        assert!(p.timing.truncated);
        assert_eq!(p.timing.input_tokens, Some(120));
        assert_eq!(p.timing.output_tokens, Some(9));
        assert_eq!(p.timing.cost_usd, Some(0.004));

        // Inline SSE error is redacted and capped at 200 chars.
        let mut err_parser = DeepSeekSseParser::new();
        let bad =
            "data: {\"error\":{\"message\":\"Bad key sk-1234567890abcdef1234567890abcdef\"}}\n\n";
        let err = err_parser.push_bytes(bad.as_bytes()).unwrap_err();
        assert!(matches!(err, DeepSeekError::ApiError { .. }));
        assert!(!err.to_string().contains("sk-1234567890abcdef"));
    }

    #[test]
    fn usage_ignores_boolean_and_negative_cost() {
        let mut p = DeepSeekSseParser::new();
        let ev = json!({ "usage": { "prompt_tokens": 10, "completion_tokens": 2, "cost": true } });
        p.handle_event(ev.as_object().unwrap()).unwrap();
        assert_eq!(p.timing.cost_usd, None);

        let ev_neg = json!({ "usage": { "cost": -1.5 } });
        p.handle_event(ev_neg.as_object().unwrap()).unwrap();
        assert_eq!(p.timing.cost_usd, None);
    }

    #[test]
    fn safe_error_text_and_retry_helpers() {
        let body = br#"{"error":{"message":"Incorrect API key sk-or-v1-9988776655443322","code":"invalid_api_key"}}"#;
        let safe = safe_error_text(body);
        assert!(!safe.contains("9988776655443322"));
        assert!(safe.contains("(invalid_api_key)"));

        let hint = model_not_found_hint("deepseek:deepseek-missing");
        assert!(hint.contains("deepseek:deepseek-missing"));
        assert!(hint.contains("provider = \"deepseek:<model name>\""));

        assert_eq!(
            parse_retry_after(Some("2.5")),
            Some(Duration::from_secs_f64(2.5))
        );
        assert_eq!(parse_retry_after(Some("-1")), None);
        assert_eq!(
            parse_retry_after(Some("Wed, 21 Oct 2026 07:28:00 GMT")),
            None
        );

        let err_429 = DeepSeekError::HttpStatus {
            status: 429,
            host: "api.deepseek.com".into(),
            message: "rate limit".into(),
            retry_after: Some(Duration::from_secs(30)),
        };
        assert_eq!(err_429.blip_delay(), Some(BLIP_MAX_WAIT));
        assert!(err_429.next_step().unwrap().contains("Wait a minute"));

        let err_401 = DeepSeekError::HttpStatus {
            status: 401,
            host: "api.deepseek.com".into(),
            message: "unauthorized".into(),
            retry_after: None,
        };
        assert_eq!(err_401.blip_delay(), None);
        assert!(err_401.next_step().unwrap().contains("Re-enter the key"));
    }

    #[test]
    fn create_factory_and_provider_error_conversion() {
        let cfg = MockConfig {
            key: Some("sk-cfg".into()),
            base_url: "https://api.deepseek.com".into(),
        };
        let p = create("deepseek-flash", &cfg);
        assert_eq!(p.name(), "deepseek:deepseek-flash");
        assert_eq!(p.coordinate_space(), CoordinateSpace::Norm1000);
        assert!(p.has_api_key());

        assert!(matches!(
            ProviderError::from(DeepSeekError::MissingApiKey),
            ProviderError::Config(_)
        ));
        assert!(matches!(
            ProviderError::from(DeepSeekError::Transport("boom".into())),
            ProviderError::Transport(_)
        ));
    }

    #[tokio::test]
    async fn stream_end_to_end_against_loopback_mock_server() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut req_buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let header_end = loop {
                let n = socket.read(&mut tmp).await.unwrap();
                assert!(n > 0, "unexpected EOF reading request headers");
                req_buf.extend_from_slice(&tmp[..n]);
                if let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos + 4;
                }
            };
            let head = String::from_utf8_lossy(&req_buf[..header_end]).into_owned();
            let content_len = head
                .lines()
                .find_map(|line| {
                    let (k, v) = line.split_once(':')?;
                    k.eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            while req_buf.len() < header_end + content_len {
                let n = socket.read(&mut tmp).await.unwrap();
                assert!(n > 0, "unexpected EOF reading request body");
                req_buf.extend_from_slice(&tmp[..n]);
            }
            let body_json: Value =
                serde_json::from_slice(&req_buf[header_end..header_end + content_len]).unwrap();
            assert!(head.starts_with("POST /chat/completions HTTP/1.1"));
            assert!(
                head.to_ascii_lowercase()
                    .contains("authorization: bearer sk-loopback")
            );
            assert_eq!(body_json["thinking"], json!({ "type": "disabled" }));
            assert_eq!(body_json["stream"], true);
            assert_eq!(body_json["stream_options"]["include_usage"], true);

            let body = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"move 200 \"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"400\"},\"finish_reason\":\"stop\"}]}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":55,\"completion_tokens\":4}}\n\n",
                "data: [DONE]\n\n"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            socket.flush().await.unwrap();
        });

        let mut provider = DeepSeekProvider::new(
            DEFAULT_MODEL,
            Some("sk-loopback".into()),
            format!("http://{addr}"),
        );
        let mut deltas = Vec::new();
        let outcome = provider
            .stream(&[Message::user("Move pointer")], &[], 400, None, |d| {
                deltas.push(d.to_owned())
            })
            .await
            .unwrap();
        server.await.unwrap();

        assert_eq!(deltas, vec!["move 200 ", "400"]);
        assert_eq!(outcome.text, "move 200 400");
        assert_eq!(outcome.timing.input_tokens, Some(55));
        assert_eq!(outcome.timing.output_tokens, Some(4));
        assert!(!outcome.timing.truncated);
        assert!(outcome.timing.headers_at.is_some());
        assert!(outcome.timing.first_token_at.is_some());
        assert!(outcome.timing.done_at.is_some());
    }

    #[tokio::test]
    async fn stream_handles_404_hint_and_cancellation() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut req_buf = vec![0u8; 4096];
            let _ = socket.read(&mut req_buf).await.unwrap();
            let body = r#"{"error":{"message":"Model not found","code":"model_not_found"}}"#;
            let resp = format!(
                "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            socket.flush().await.unwrap();
        });

        let mut provider = DeepSeekProvider::new(
            "missing-model",
            Some("sk-loopback".into()),
            format!("http://{addr}"),
        );
        let err = provider
            .stream_collect(&[Message::user("hi")], &[], 100, None)
            .await
            .unwrap_err();
        server.await.unwrap();
        assert_eq!(err.status(), Some(404));
        assert!(err.to_string().contains("deepseek:missing-model"));

        let (_tx, rx) = watch::channel(true);
        let cancel_err = provider
            .stream_collect(&[Message::user("hi")], &[], 100, Some(&rx))
            .await
            .unwrap_err();
        assert!(matches!(cancel_err, DeepSeekError::Cancelled));
    }
}
