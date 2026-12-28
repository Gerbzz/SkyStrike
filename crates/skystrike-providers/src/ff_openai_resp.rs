//! Pure-Rust OpenAI Responses API multimodal SSE streaming adapter.
//!
//! Clean-room Rust implementation of Freefall's `providers/openai_responses.py` and shared
//! HTTP/timing/redaction semantics (`providers/_http.py`, `providers/base.py`):
//! - Multimodal input builder (`input_text` followed by `data:<mime>;base64,...` `input_image` parts
//!   attached to the final `user` turn, inserting an empty `user` turn if needed).
//! - Function tool serialization (`{"type": "function", "name", "description", "parameters"}`).
//! - Strict line-oriented OpenAI Responses SSE parser (`OpenAIResponsesSseParser`) handling
//!   chunked UTF-8 byte streams, `\r\n`/`\n` endings, `response.output_text.delta`,
//!   `response.completed` (with `input_tokens`/`output_tokens` usage), `data: [DONE]`,
//!   error/failed/incomplete/refusal events with scrubbed error reasons, invalid JSON / missing
//!   type / non-text delta / missing response object validation, no-event content-type reporting,
//!   and premature EOF detection.
//! - Credential-redacted HTTP error extraction (`limit = 200`), URL-free transport error labels,
//!   `Retry-After` / transient blip classification, cooperative cancellation
//!   (`tokio::sync::watch`), TLS pre-warming, and bounded background tail-drain (`SSE_DRAIN_MS`)
//!   to return warm keep-alive connections to the pool.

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

/// Default OpenAI Responses API base URL.
pub const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
/// Default OpenAI model used by Freefall's OpenAI Responses adapter.
pub const DEFAULT_MODEL: &str = "gpt-6-luna";
/// Default output token limit when not explicitly specified.
pub const DEFAULT_MAX_TOKENS: u32 = 800;

/// Default User-Agent header sent on OpenAI Responses HTTP requests.
pub const USER_AGENT: &str = "skystrike-freefall/0.4";

/// Default retry delay for transient HTTP/network blips.
pub const BLIP_WAIT: Duration = Duration::from_secs(1);
/// Maximum retry delay honored from a server `Retry-After` header.
pub const BLIP_MAX_WAIT: Duration = Duration::from_secs(5);

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const WARM_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_ERROR_BODY_CHARS: usize = 200;
const MAX_SSE_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Chat participant role in an OpenAI Responses conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    /// Returns the wire-format role string expected by the OpenAI Responses API.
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

    /// Returns a `data:<mime>;base64,...` URI for `input_image` parts.
    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.mime, self.base64_data())
    }
}

/// Optional function tool specification sent in the `tools` array.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    #[serde(default = "empty_object")]
    pub parameters: Value,
}

fn empty_object() -> Value {
    Value::Object(Map::new())
}

impl ToolSpec {
    /// Creates a new function tool specification.
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }

    /// Serializes this tool into the OpenAI Responses function-tool JSON shape:
    /// `{"type": "function", "name": ..., "description": ..., "parameters": ...}`.
    pub fn to_openai_function_json(&self) -> Value {
        json!({
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        })
    }
}

/// Monotonic wall-clock marks and token usage telemetry for one streamed request.
#[derive(Debug, Clone)]
pub struct StreamTiming {
    pub request_start: Instant,
    pub headers_at: Option<Instant>,
    pub first_token_at: Option<Instant>,
    pub done_at: Option<Instant>,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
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
        }
    }

    /// Records the moment response headers arrived (transport setup complete).
    pub fn mark_headers(&mut self) {
        if self.headers_at.is_none() {
            self.headers_at = Some(Instant::now());
        }
    }

    /// Records the moment the first text delta arrived.
    pub fn mark_token(&mut self) {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
    }

    /// Records the moment `response.completed` or `data: [DONE]` arrived.
    pub fn mark_done(&mut self) {
        self.done_at = Some(Instant::now());
    }

    /// Time from request start to response headers.
    pub fn ttfb(&self) -> Option<Duration> {
        self.headers_at
            .map(|t| t.saturating_duration_since(self.request_start))
    }

    /// Time from request start to the first text delta.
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

/// Structured event emitted by [`OpenAIResponsesSseParser`] as SSE lines arrive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenAIResponsesEvent {
    /// Assistant output text delta (`response.output_text.delta`).
    TextDelta(String),
    /// Stream completed cleanly via `response.completed` (usage recorded in [`StreamTiming`]).
    Completed,
    /// Stream completed cleanly via the `data: [DONE]` sentinel.
    Done,
}

/// Final outcome of a completed OpenAI Responses streaming request.
#[derive(Debug, Clone)]
pub struct StreamOutcome {
    pub text: String,
    pub timing: StreamTiming,
}

/// Errors produced by the OpenAI Responses streaming adapter and SSE parser.
#[derive(Debug, Error)]
pub enum OpenAIResponsesError {
    #[error("no OpenAI API key (set OPENAI_API_KEY)")]
    MissingApiKey,

    #[error("invalid HTTP header value: {0}")]
    InvalidHeader(String),

    #[error("OpenAI Responses stream cancelled by caller")]
    Cancelled,

    #[error("{}", format_http_status_error(*status, host, message))]
    HttpStatus {
        status: u16,
        host: String,
        message: String,
        retry_after: Option<Duration>,
    },

    #[error("OpenAI Responses: {0}")]
    Transport(String),

    #[error("{host} sent a reply that is not valid JSON")]
    InvalidJson { host: String },

    #[error("{host} sent a stream event with no type")]
    MissingEventType { host: String },

    #[error("{host} sent a text delta that is not text")]
    InvalidTextDelta { host: String },

    #[error("{host} sent a completed event with no response object")]
    InvalidCompleted { host: String },

    #[error("OpenAI Responses: {kind}{reason}")]
    StreamError { kind: String, reason: String },

    #[error("{host} sent no stream events (reply type {content_type})")]
    NoStreamEvents { host: String, content_type: String },

    #[error("Responses stream ended prematurely")]
    PrematureEof,
}

fn format_http_status_error(status: u16, host: &str, message: &str) -> String {
    if message.is_empty() {
        format!("HTTP {status} from {host}")
    } else {
        format!("HTTP {status} from {host}: {message}")
    }
}

impl OpenAIResponsesError {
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

    /// Returns the recommended retry delay for transient HTTP/network blips, or `None`
    /// when the failure is permanent (e.g. bad key, invalid request, missing model, cancelled).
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

    /// Returns a concise, user-actionable recovery hint matching Freefall's `next_step`.
    pub fn next_step(&self) -> Option<&'static str> {
        match self {
            Self::MissingApiKey => {
                Some("Re-enter the key in Settings > Models (or check OPENAI_API_KEY).")
            }
            Self::HttpStatus { status, .. } if matches!(*status, 401 | 403) => {
                Some("Re-enter the key in Settings > Models (or check OPENAI_API_KEY).")
            }
            Self::HttpStatus { status: 429, .. } => Some("Wait a minute or pick another model."),
            Self::HttpStatus { status, .. } if is_blip_status(*status) => {
                Some("Try again in a minute or pick another model.")
            }
            Self::Transport(_) => Some("Check your connection or proxy, then try again."),
            _ => None,
        }
    }
}

impl From<OpenAIResponsesError> for ProviderError {
    fn from(err: OpenAIResponsesError) -> Self {
        match err {
            OpenAIResponsesError::MissingApiKey | OpenAIResponsesError::InvalidHeader(_) => {
                ProviderError::Config(err.to_string())
            }
            other => ProviderError::Transport(other.to_string()),
        }
    }
}

/// Returns `true` for HTTP status codes treated as retryable transient server blips.
pub fn is_blip_status(status: u16) -> bool {
    matches!(status, 429 | 500 | 502 | 503 | 504)
}

/// Parses a numeric `Retry-After` header (delta-seconds form; HTTP dates are ignored).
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

/// Serializes a visual [`Frame`] into an OpenAI Responses `input_image` content part.
pub fn image_part(frame: &Frame) -> Value {
    json!({
        "type": "input_image",
        "image_url": frame.data_url(),
    })
}

/// Converts chat messages and optional image frames into the OpenAI Responses `input` array.
///
/// Matches Freefall's `inputs(messages, images)`:
/// - Each message becomes `{"role": role, "content": content}`.
/// - When `images` is non-empty and the last item is missing or not a `user` turn, an empty
///   `user` item is appended.
/// - The final `user` item's `content` becomes an array containing `input_text` (when non-empty)
///   followed by one `input_image` part per frame.
pub fn build_inputs(messages: &[Message], images: &[Frame]) -> Vec<Value> {
    let mut items: Vec<Value> = messages
        .iter()
        .map(|m| {
            json!({
                "role": m.role.as_str(),
                "content": m.content,
            })
        })
        .collect();

    if !images.is_empty() {
        let needs_user_turn = items
            .last()
            .and_then(|item| item.get("role"))
            .and_then(Value::as_str)
            != Some("user");
        if needs_user_turn {
            items.push(json!({
                "role": "user",
                "content": "",
            }));
        }

        if let Some(last_obj) = items.last_mut().and_then(Value::as_object_mut) {
            let text = last_obj
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("");
            let mut parts = Vec::with_capacity(usize::from(!text.is_empty()) + images.len());
            if !text.is_empty() {
                parts.push(json!({
                    "type": "input_text",
                    "text": text,
                }));
            }
            for frame in images {
                parts.push(image_part(frame));
            }
            last_obj.insert("content".to_string(), Value::Array(parts));
        }
    }

    items
}

/// Builds the OpenAI Responses API streaming JSON payload.
///
/// Always sets `"stream": true` and `"store": false`, and omits `"tools"` when empty.
pub fn build_payload(
    model: &str,
    messages: &[Message],
    images: &[Frame],
    tools: &[ToolSpec],
    max_tokens: u32,
) -> Value {
    let mut body = Map::new();
    body.insert("model".to_string(), Value::String(model.to_string()));
    body.insert(
        "input".to_string(),
        Value::Array(build_inputs(messages, images)),
    );
    body.insert("stream".to_string(), Value::Bool(true));
    body.insert("store".to_string(), Value::Bool(false));
    body.insert("max_output_tokens".to_string(), Value::from(max_tokens));

    if !tools.is_empty() {
        let tool_defs: Vec<Value> = tools
            .iter()
            .map(ToolSpec::to_openai_function_json)
            .collect();
        body.insert("tools".to_string(), Value::Array(tool_defs));
    }

    Value::Object(body)
}

/// Extracts a concise, credential-scrubbed error message from an HTTP error response body.
///
/// Scrubs credentials *before* truncating to `limit` characters so secret prefixes are never
/// left half-visible at the boundary.
pub fn safe_error_text(body: &[u8], limit: usize) -> String {
    let decoded = String::from_utf8_lossy(body);
    let mut text = decoded.into_owned();

    if let Ok(data) = serde_json::from_str::<Value>(&text) {
        let mut err = match &data {
            Value::Object(map) => map.get("error").unwrap_or(&data),
            _ => &data,
        };
        if let Value::Array(arr) = err
            && let Some(first @ Value::Object(first_map)) = arr.first()
        {
            err = first_map.get("error").unwrap_or(first);
        }

        if let Value::Object(map) = err {
            let primary = map
                .get("message")
                .or_else(|| map.get("type"))
                .or_else(|| map.get("status"))
                .map(json_scalar_to_string)
                .unwrap_or_else(|| err.to_string());
            let mut formatted = primary;
            let code = map.get("code").or_else(|| map.get("status"));
            if let Some(code_val) = code
                && matches!(code_val, Value::String(_) | Value::Number(_))
            {
                let code_str = json_scalar_to_string(code_val);
                if !code_str.is_empty() && !formatted.contains(&code_str) {
                    // Append code after message so `invalid_api_key: ...` does not trip key redaction.
                    formatted = format!("{formatted} ({code_str})");
                }
            }
            text = formatted;
        } else {
            text = json_scalar_to_string(err);
        }
    }

    let redacted = redact_provider_text(&text);
    redacted.chars().take(limit).collect()
}

/// Extracts a scrubbed `": <message>"` suffix from an error/failed/incomplete SSE event,
/// or `""` when no error/incomplete detail object is present.
pub fn event_reason(event: &Value) -> String {
    let obj = match event.as_object() {
        Some(obj) => obj,
        None => return String::new(),
    };

    let err_obj = obj.get("error").and_then(Value::as_object).or_else(|| {
        let resp = obj.get("response").and_then(Value::as_object)?;
        let resp_err = resp
            .get("error")
            .and_then(Value::as_object)
            .filter(|m| !m.is_empty());
        resp_err.or_else(|| resp.get("incomplete_details").and_then(Value::as_object))
    });

    let Some(err_map) = err_obj else {
        return String::new();
    };
    let wrapped = json!({ "error": Value::Object(err_map.clone()) });
    let bytes = serde_json::to_vec(&wrapped).unwrap_or_default();
    let text = safe_error_text(&bytes, MAX_ERROR_BODY_CHARS);
    if text.is_empty() {
        String::new()
    } else {
        format!(": {text}")
    }
}

fn json_scalar_to_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Null => "null".to_string(),
        other => other.to_string(),
    }
}

/// Extracts the host portion of a URL for safe error messages without leaking path or query.
fn url_host(url: &str) -> String {
    let after_scheme = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
    let authority = after_scheme.split('/').next().unwrap_or(after_scheme);
    let authority = authority.split('?').next().unwrap_or(authority);
    let authority = authority.split('#').next().unwrap_or(authority);
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, h)| h)
        .unwrap_or(authority);
    if let Some(rest) = host_port.strip_prefix('[') {
        rest.split(']').next().unwrap_or(host_port).to_string()
    } else {
        host_port.split(':').next().unwrap_or(host_port).to_string()
    }
}

/// Maps a `reqwest::Error` to a short exception-class name without exposing the endpoint URL.
fn transport_error_kind(err: &reqwest::Error) -> &'static str {
    if err.is_timeout() {
        "TimeoutError"
    } else if err.is_connect() {
        "ConnectError"
    } else if err.is_decode() {
        "DecodeError"
    } else if err.is_body() {
        "BodyError"
    } else if err.is_builder() {
        "BuilderError"
    } else if err.is_redirect() {
        "RedirectError"
    } else if err.is_request() {
        "RequestError"
    } else {
        "HTTPError"
    }
}

/// Stateful, zero-buffering SSE parser for the OpenAI Responses API event protocol.
///
/// Mirrors `OpenAIResponses.stream` line-by-line:
/// - Only lines beginning with `data:` are inspected.
/// - `data: [DONE]` finishes the stream cleanly.
/// - Every other `data:` payload must be a valid JSON object containing a string `"type"`.
/// - `response.output_text.delta` requires a string `"delta"` and emits [`OpenAIResponsesEvent::TextDelta`].
/// - `response.completed` requires an object `"response"`, records `usage.input_tokens` and
///   `usage.output_tokens`, and finishes the stream cleanly.
/// - `error`, `response.failed`, `response.incomplete`, and `response.refusal.done` immediately
///   return [`OpenAIResponsesError::StreamError`] with a scrubbed reason suffix.
#[derive(Debug)]
pub struct OpenAIResponsesSseParser {
    host: String,
    line_buf: Vec<u8>,
    timing: StreamTiming,
    saw_event: bool,
    finished: bool,
}

impl OpenAIResponsesSseParser {
    /// Creates a new parser anchored to `host` (used in error messages) with a fresh [`StreamTiming`].
    pub fn new(host: impl Into<String>) -> Self {
        Self {
            host: host.into(),
            line_buf: Vec::new(),
            timing: StreamTiming::new(),
            saw_event: false,
            finished: false,
        }
    }

    /// Marks the moment HTTP response headers were received.
    pub fn mark_headers(&mut self) {
        self.timing.mark_headers();
    }

    /// Returns a shared reference to the live [`StreamTiming`].
    pub fn timing(&self) -> &StreamTiming {
        &self.timing
    }

    /// Returns `true` if at least one JSON stream event has been parsed.
    pub fn saw_event(&self) -> bool {
        self.saw_event
    }

    /// Returns `true` once `response.completed` or `data: [DONE]` has been processed.
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Feeds a raw byte chunk from the HTTP response body and returns all decoded events.
    pub fn push_bytes(
        &mut self,
        chunk: &[u8],
    ) -> Result<Vec<OpenAIResponsesEvent>, OpenAIResponsesError> {
        if self.finished {
            return Ok(Vec::new());
        }
        let mut events = Vec::new();
        let mut start = 0;

        for (i, &b) in chunk.iter().enumerate() {
            if b == b'\n' {
                self.append_line_slice(&chunk[start..i]);
                let line = self.take_line();
                self.process_line(&line, &mut events)?;
                start = i + 1;
                if self.finished {
                    return Ok(events);
                }
            }
        }

        if start < chunk.len() {
            self.append_line_slice(&chunk[start..]);
        }
        Ok(events)
    }

    /// Finalizes the stream at EOF, validating that events arrived and completion occurred.
    pub fn finish(
        mut self,
        content_type: &str,
    ) -> Result<(Vec<OpenAIResponsesEvent>, StreamTiming), OpenAIResponsesError> {
        let mut trailing = Vec::new();
        if !self.finished && !self.line_buf.is_empty() {
            let line = self.take_line();
            self.process_line(&line, &mut trailing)?;
        }

        if !self.finished {
            if !self.saw_event {
                let kind = content_type
                    .split(';')
                    .next()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("no content type");
                return Err(OpenAIResponsesError::NoStreamEvents {
                    host: self.host,
                    content_type: kind.to_string(),
                });
            }
            return Err(OpenAIResponsesError::PrematureEof);
        }

        Ok((trailing, self.timing))
    }

    fn append_line_slice(&mut self, slice: &[u8]) {
        if self.line_buf.len() >= MAX_SSE_LINE_BYTES {
            return;
        }
        let remaining = MAX_SSE_LINE_BYTES - self.line_buf.len();
        let to_take = slice.len().min(remaining);
        self.line_buf.extend_from_slice(&slice[..to_take]);
    }

    fn take_line(&mut self) -> String {
        if self.line_buf.last() == Some(&b'\r') {
            self.line_buf.pop();
        }
        let s = String::from_utf8_lossy(&self.line_buf).into_owned();
        self.line_buf.clear();
        s
    }

    fn process_line(
        &mut self,
        line: &str,
        out: &mut Vec<OpenAIResponsesEvent>,
    ) -> Result<(), OpenAIResponsesError> {
        let Some(rest) = line.strip_prefix("data:") else {
            return Ok(());
        };
        let data = rest.trim();
        if data == "[DONE]" {
            self.timing.mark_done();
            self.finished = true;
            out.push(OpenAIResponsesEvent::Done);
            return Ok(());
        }

        let event: Value =
            serde_json::from_str(data).map_err(|_| OpenAIResponsesError::InvalidJson {
                host: self.host.clone(),
            })?;
        self.saw_event = true;

        let kind = event
            .as_object()
            .and_then(|o| o.get("type"))
            .and_then(Value::as_str)
            .ok_or_else(|| OpenAIResponsesError::MissingEventType {
                host: self.host.clone(),
            })?;

        match kind {
            "response.output_text.delta" => {
                let delta = event.get("delta").and_then(Value::as_str).ok_or_else(|| {
                    OpenAIResponsesError::InvalidTextDelta {
                        host: self.host.clone(),
                    }
                })?;
                if !delta.is_empty() {
                    self.timing.mark_token();
                }
                out.push(OpenAIResponsesEvent::TextDelta(delta.to_string()));
            }
            "response.completed" => {
                let done = event
                    .get("response")
                    .and_then(Value::as_object)
                    .ok_or_else(|| OpenAIResponsesError::InvalidCompleted {
                        host: self.host.clone(),
                    })?;
                self.timing.mark_done();
                if let Some(usage) = done.get("usage").and_then(Value::as_object) {
                    self.timing.input_tokens = usage.get("input_tokens").and_then(Value::as_u64);
                    self.timing.output_tokens = usage.get("output_tokens").and_then(Value::as_u64);
                }
                self.finished = true;
                out.push(OpenAIResponsesEvent::Completed);
            }
            "error" | "response.failed" | "response.incomplete" | "response.refusal.done" => {
                return Err(OpenAIResponsesError::StreamError {
                    kind: kind.to_string(),
                    reason: event_reason(&event),
                });
            }
            _ => {
                // Forward-compatible event types (e.g. response.created, response.in_progress, etc.)
            }
        }
        Ok(())
    }
}

/// Builds a keep-alive `reqwest::Client` matching Freefall's pooling, loopback proxy bypass,
/// redirect prohibition, and read-timeout rules.
pub fn build_http_client(base_url: &str) -> Result<reqwest::Client, OpenAIResponsesError> {
    let local = is_loopback_url(base_url);
    let read_secs = if local {
        HTTP_LOCAL_READ_TIMEOUT_SECS
    } else {
        HTTP_REMOTE_READ_TIMEOUT_SECS
    };
    let mut builder = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(CONNECT_TIMEOUT)
        .read_timeout(Duration::from_secs(read_secs))
        .pool_idle_timeout(Duration::from_secs(HTTP_KEEPALIVE_SECS))
        .redirect(reqwest::redirect::Policy::none());
    if local {
        builder = builder.no_proxy();
    }
    builder
        .build()
        .map_err(|e| OpenAIResponsesError::Transport(transport_error_kind(&e).to_string()))
}

/// Pure-Rust OpenAI Responses API multimodal streaming provider.
#[derive(Clone)]
pub struct OpenAIResponsesProvider {
    model: String,
    name: String,
    api_key: Option<String>,
    base_url: String,
    client: reqwest::Client,
}

impl fmt::Debug for OpenAIResponsesProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAIResponsesProvider")
            .field("model", &self.model)
            .field("name", &self.name)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("base_url", &self.base_url)
            .finish()
    }
}

impl OpenAIResponsesProvider {
    /// OpenAI Responses API accepts `input_image` data URLs.
    pub const SUPPORTS_IMAGES: bool = true;
    /// OpenAI Responses text-command adapter does not accept raw audio input.
    pub const SUPPORTS_AUDIO_IN: bool = false;

    /// Creates a new provider with a pooled keep-alive `reqwest::Client`.
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
    ) -> Result<Self, OpenAIResponsesError> {
        let base_url = base_url.into();
        let client = build_http_client(&base_url)?;
        Ok(Self::with_client(model, api_key, base_url, client))
    }

    /// Creates a new provider using the default model (`gpt-6-luna`) and OpenAI base URL.
    pub fn with_defaults(api_key: Option<String>) -> Result<Self, OpenAIResponsesError> {
        Self::new(DEFAULT_MODEL, api_key, DEFAULT_BASE_URL)
    }

    /// Creates a new provider using a caller-supplied `reqwest::Client`.
    pub fn with_client(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
        client: reqwest::Client,
    ) -> Self {
        let model = model.into();
        let name = format!("openai:{model}");
        let cleaned_key = api_key
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty());
        Self {
            model,
            name,
            api_key: cleaned_key,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            client,
        }
    }

    /// Model identifier (e.g. `"gpt-6-luna"`).
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Provider-qualified model name (e.g. `"openai:gpt-6-luna"`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Base URL without a trailing slash (e.g. `"https://api.openai.com/v1"`).
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Pre-warms the pooled TLS connection via an unauthenticated `HEAD` to the server origin.
    ///
    /// Loopback and non-HTTPS URLs are skipped and return `false`.
    pub async fn warm(&self) -> bool {
        if !self.base_url.starts_with("https://") || is_loopback_url(&self.base_url) {
            return false;
        }
        let origin = url_origin(&self.base_url);
        matches!(
            tokio::time::timeout(WARM_TIMEOUT, self.client.head(format!("{origin}/")).send()).await,
            Ok(Ok(_))
        )
    }

    /// Streams plain text deltas from `/responses` as soon as they arrive, invoking `on_delta`
    /// for every non-empty `response.output_text.delta` chunk.
    ///
    /// If `cancel` becomes `true` while streaming, the HTTP response stream is dropped
    /// immediately without draining and `Err(OpenAIResponsesError::Cancelled)` is returned.
    pub async fn stream_text<F>(
        &self,
        messages: &[Message],
        images: &[Frame],
        tools: &[ToolSpec],
        max_tokens: u32,
        cancel: Option<watch::Receiver<bool>>,
        mut on_delta: F,
    ) -> Result<StreamOutcome, OpenAIResponsesError>
    where
        F: FnMut(&str),
    {
        self.stream_events(messages, images, tools, max_tokens, cancel, |ev| {
            if let OpenAIResponsesEvent::TextDelta(text) = ev
                && !text.is_empty()
            {
                on_delta(&text);
            }
        })
        .await
    }

    /// Streams full structured [`OpenAIResponsesEvent`] values from `/responses`.
    pub async fn stream_events<F>(
        &self,
        messages: &[Message],
        images: &[Frame],
        tools: &[ToolSpec],
        max_tokens: u32,
        mut cancel: Option<watch::Receiver<bool>>,
        mut on_event: F,
    ) -> Result<StreamOutcome, OpenAIResponsesError>
    where
        F: FnMut(OpenAIResponsesEvent),
    {
        let api_key = self
            .api_key
            .as_deref()
            .ok_or(OpenAIResponsesError::MissingApiKey)?;

        if is_cancelled(&cancel) {
            return Err(OpenAIResponsesError::Cancelled);
        }

        let headers = build_request_headers(api_key)?;
        let payload = build_payload(&self.model, messages, images, tools, max_tokens);
        let url = format!("{}/responses", self.base_url);
        let host = url_host(&self.base_url);

        let mut parser = OpenAIResponsesSseParser::new(host.clone());
        let send_fut = self
            .client
            .post(&url)
            .headers(headers)
            .json(&payload)
            .send();

        let resp = match &mut cancel {
            Some(rx) => {
                tokio::select! {
                    biased;
                    _ = wait_for_cancel(rx) => return Err(OpenAIResponsesError::Cancelled),
                    res = send_fut => res,
                }
            }
            None => send_fut.await,
        }
        .map_err(|e| OpenAIResponsesError::Transport(transport_error_kind(&e).to_string()))?;

        parser.mark_headers();
        let status = resp.status();
        let content_type = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();

        if !status.is_success() {
            let retry_after = parse_retry_after(
                resp.headers()
                    .get("retry-after")
                    .and_then(|v| v.to_str().ok()),
            );
            let body = resp.bytes().await.map_err(|e| {
                OpenAIResponsesError::Transport(transport_error_kind(&e).to_string())
            })?;
            let message = safe_error_text(&body, MAX_ERROR_BODY_CHARS);
            return Err(OpenAIResponsesError::HttpStatus {
                status: status.as_u16(),
                host,
                message,
                retry_after,
            });
        }

        let mut body_stream = resp.bytes_stream();
        let mut full_text = String::new();

        loop {
            let next_chunk = match &mut cancel {
                Some(rx) => {
                    tokio::select! {
                        biased;
                        _ = wait_for_cancel(rx) => {
                            // Drop immediately without draining so caller cancellation stops at once.
                            drop(body_stream);
                            return Err(OpenAIResponsesError::Cancelled);
                        }
                        item = body_stream.next() => item,
                    }
                }
                None => body_stream.next().await,
            };

            let Some(chunk_res) = next_chunk else {
                break;
            };
            let chunk = chunk_res.map_err(|e| {
                OpenAIResponsesError::Transport(transport_error_kind(&e).to_string())
            })?;

            let events = parser.push_bytes(&chunk)?;
            for ev in events {
                if let OpenAIResponsesEvent::TextDelta(ref text) = ev {
                    full_text.push_str(text);
                }
                let is_terminal = matches!(
                    ev,
                    OpenAIResponsesEvent::Completed | OpenAIResponsesEvent::Done
                );
                on_event(ev);
                if is_terminal {
                    // Hand off remaining HTTP tail bytes to a bounded background drain so the
                    // keep-alive socket returns to the pool without delaying the caller.
                    spawn_background_drain(body_stream);
                    let (_, timing) = parser.finish(&content_type)?;
                    return Ok(StreamOutcome {
                        text: full_text,
                        timing,
                    });
                }
            }
        }

        let (trailing, timing) = parser.finish(&content_type)?;
        for ev in trailing {
            if let OpenAIResponsesEvent::TextDelta(ref text) = ev {
                full_text.push_str(text);
            }
            on_event(ev);
        }

        Ok(StreamOutcome {
            text: full_text,
            timing,
        })
    }
}

fn build_request_headers(api_key: &str) -> Result<HeaderMap, OpenAIResponsesError> {
    let mut headers = HeaderMap::new();
    let mut auth_val = HeaderValue::from_str(&format!("Bearer {api_key}")).map_err(|_| {
        OpenAIResponsesError::InvalidHeader("Authorization header contains invalid bytes".into())
    })?;
    auth_val.set_sensitive(true);
    headers.insert(AUTHORIZATION, auth_val);
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    Ok(headers)
}

fn is_cancelled(cancel: &Option<watch::Receiver<bool>>) -> bool {
    cancel.as_ref().is_some_and(|rx| *rx.borrow())
}

async fn wait_for_cancel(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
    // Sender dropped without signalling cancellation: never resolve as cancelled.
    std::future::pending::<()>().await;
}

fn spawn_background_drain<S, T, E>(mut stream: S)
where
    S: futures_util::Stream<Item = Result<T, E>> + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let _ = tokio::time::timeout(Duration::from_millis(SSE_DRAIN_MS), async {
            while let Some(res) = stream.next().await {
                if res.is_err() {
                    break;
                }
            }
        })
        .await;
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn sample_frame(bytes: &[u8]) -> Frame {
        Frame::jpeg(bytes.to_vec(), 1280, 720, 1.5)
    }

    #[test]
    fn image_part_uses_data_url() {
        let frame = sample_frame(&[0xFF, 0xD8, 0xFF]);
        let part = image_part(&frame);
        assert_eq!(part["type"], "input_image");
        assert_eq!(part["image_url"], "data:image/jpeg;base64,/9j/");
    }

    #[test]
    fn build_inputs_text_only() {
        let msgs = vec![
            Message::system("You control the desktop."),
            Message::user("Open Settings"),
        ];
        let items = build_inputs(&msgs, &[]);
        assert_eq!(items.len(), 2);
        assert_eq!(
            items[0],
            json!({"role": "system", "content": "You control the desktop."})
        );
        assert_eq!(
            items[1],
            json!({"role": "user", "content": "Open Settings"})
        );
    }

    #[test]
    fn build_inputs_attaches_text_before_images_on_last_user() {
        let msgs = vec![
            Message::system("sys"),
            Message::user("first"),
            Message::assistant("ok"),
            Message::user("click the icon"),
        ];
        let frames = vec![sample_frame(b"img1"), sample_frame(b"img2")];
        let items = build_inputs(&msgs, &frames);
        assert_eq!(items.len(), 4);
        assert_eq!(items[1]["content"], "first");
        let content = items[3]["content"].as_array().expect("content array");
        assert_eq!(content.len(), 3);
        assert_eq!(
            content[0],
            json!({"type": "input_text", "text": "click the icon"})
        );
        assert_eq!(content[1]["type"], "input_image");
        assert_eq!(content[2]["type"], "input_image");
    }

    #[test]
    fn build_inputs_inserts_user_turn_when_missing_or_assistant_last() {
        let frames = vec![sample_frame(b"abc")];
        let from_empty = build_inputs(&[], &frames);
        assert_eq!(from_empty.len(), 1);
        assert_eq!(from_empty[0]["role"], "user");
        let parts = from_empty[0]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0]["type"], "input_image");

        let from_assistant = build_inputs(&[Message::assistant("prev")], &frames);
        assert_eq!(from_assistant.len(), 2);
        assert_eq!(from_assistant[1]["role"], "user");
        let parts2 = from_assistant[1]["content"].as_array().unwrap();
        assert_eq!(parts2.len(), 1);
        assert_eq!(parts2[0]["type"], "input_image");
    }

    #[test]
    fn build_inputs_omits_empty_text_part_when_images_present() {
        let msgs = vec![Message::user("")];
        let frames = vec![sample_frame(b"x")];
        let items = build_inputs(&msgs, &frames);
        let parts = items[0]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0]["type"], "input_image");
    }

    #[test]
    fn build_payload_sets_expected_fields_and_tools() {
        let msgs = vec![Message::user("hi")];
        let without_tools = build_payload("gpt-6-luna", &msgs, &[], &[], 512);
        assert_eq!(without_tools["model"], "gpt-6-luna");
        assert_eq!(without_tools["stream"], true);
        assert_eq!(without_tools["store"], false);
        assert_eq!(without_tools["max_output_tokens"], 512);
        assert!(without_tools.get("tools").is_none());

        let tool = ToolSpec::new(
            "click",
            "Click at coordinates",
            json!({"type": "object", "properties": {"x": {"type": "number"}}}),
        );
        let with_tools = build_payload("gpt-6-luna", &msgs, &[], &[tool], 800);
        let tools = with_tools["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["name"], "click");
        assert_eq!(tools[0]["description"], "Click at coordinates");
        assert_eq!(tools[0]["parameters"]["type"], "object");
    }

    #[test]
    fn sse_parser_streams_deltas_and_completed_usage() {
        let mut parser = OpenAIResponsesSseParser::new("api.openai.com");
        parser.mark_headers();

        let chunk1 = b"event: response.created\r\n\
data: {\"type\":\"response.created\"}\r\n\r\n\
data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hel";
        let chunk2 = b"lo \"}\n\
data: {\"type\":\"response.output_text.delta\",\"delta\":\"world\"}\n\
data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":42,\"output_tokens\":9}}}\n";

        let ev1 = parser.push_bytes(chunk1).expect("chunk1 ok");
        assert!(ev1.is_empty());
        assert!(parser.saw_event());
        assert!(!parser.is_finished());

        let ev2 = parser.push_bytes(chunk2).expect("chunk2 ok");
        assert_eq!(
            ev2,
            vec![
                OpenAIResponsesEvent::TextDelta("Hello ".to_string()),
                OpenAIResponsesEvent::TextDelta("world".to_string()),
                OpenAIResponsesEvent::Completed,
            ]
        );
        assert!(parser.is_finished());

        let (trailing, timing) = parser.finish("text/event-stream").expect("finish ok");
        assert!(trailing.is_empty());
        assert_eq!(timing.input_tokens, Some(42));
        assert_eq!(timing.output_tokens, Some(9));
        assert!(timing.headers_at.is_some());
        assert!(timing.first_token_at.is_some());
        assert!(timing.done_at.is_some());
    }

    #[test]
    fn sse_parser_accepts_done_sentinel() {
        let mut parser = OpenAIResponsesSseParser::new("api.openai.com");
        let events = parser
            .push_bytes(
                b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\ndata: [DONE]\n",
            )
            .expect("done ok");
        assert_eq!(
            events,
            vec![
                OpenAIResponsesEvent::TextDelta("ok".to_string()),
                OpenAIResponsesEvent::Done,
            ]
        );
        assert!(parser.is_finished());
        let (_, timing) = parser.finish("text/event-stream").expect("finish ok");
        assert!(timing.done_at.is_some());
    }

    #[test]
    fn sse_parser_handles_done_without_trailing_newline() {
        let mut parser = OpenAIResponsesSseParser::new("api.openai.com");
        let events = parser
            .push_bytes(
                b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\ndata: [DONE]",
            )
            .expect("push ok");
        assert_eq!(
            events,
            vec![OpenAIResponsesEvent::TextDelta("hi".to_string())]
        );
        let (trailing, timing) = parser.finish("text/event-stream").expect("finish ok");
        assert_eq!(trailing, vec![OpenAIResponsesEvent::Done]);
        assert!(timing.done_at.is_some());
    }

    #[test]
    fn sse_parser_rejects_invalid_json_and_schema_violations() {
        let mut p1 = OpenAIResponsesSseParser::new("example.com");
        let err = p1.push_bytes(b"data: {not json}\n").unwrap_err();
        assert_eq!(
            err.to_string(),
            "example.com sent a reply that is not valid JSON"
        );

        let mut p2 = OpenAIResponsesSseParser::new("example.com");
        let err = p2.push_bytes(b"data: {\"delta\":\"x\"}\n").unwrap_err();
        assert_eq!(
            err.to_string(),
            "example.com sent a stream event with no type"
        );

        let mut p3 = OpenAIResponsesSseParser::new("example.com");
        let err = p3
            .push_bytes(b"data: {\"type\":\"response.output_text.delta\",\"delta\":123}\n")
            .unwrap_err();
        assert_eq!(
            err.to_string(),
            "example.com sent a text delta that is not text"
        );

        let mut p4 = OpenAIResponsesSseParser::new("example.com");
        let err = p4
            .push_bytes(b"data: {\"type\":\"response.completed\",\"response\":\"nope\"}\n")
            .unwrap_err();
        assert_eq!(
            err.to_string(),
            "example.com sent a completed event with no response object"
        );
    }

    #[test]
    fn sse_parser_propagates_terminal_error_events() {
        for (kind, payload, expect_fragment) in [
            (
                "error",
                r#"{"type":"error","error":{"code":"server_error","message":"boom"}}"#,
                "boom (server_error)",
            ),
            (
                "response.failed",
                r#"{"type":"response.failed","response":{"error":{"code":"rate_limit","message":"slow down"}}}"#,
                "slow down (rate_limit)",
            ),
            (
                "response.incomplete",
                r#"{"type":"response.incomplete","response":{"error":{},"incomplete_details":{"reason":"max_output_tokens"}}}"#,
                "max_output_tokens",
            ),
            (
                "response.refusal.done",
                r#"{"type":"response.refusal.done"}"#,
                "OpenAI Responses: response.refusal.done",
            ),
        ] {
            let mut parser = OpenAIResponsesSseParser::new("api.openai.com");
            let line = format!("data: {payload}\n");
            let err = parser.push_bytes(line.as_bytes()).unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains(kind), "expected {kind} in {msg}");
            assert!(
                msg.contains(expect_fragment),
                "expected {expect_fragment} in {msg}"
            );
        }
    }

    #[test]
    fn sse_parser_reports_no_events_and_premature_eof() {
        let p_empty = OpenAIResponsesSseParser::new("api.openai.com");
        let err = p_empty.finish("text/html; charset=utf-8").unwrap_err();
        assert_eq!(
            err.to_string(),
            "api.openai.com sent no stream events (reply type text/html)"
        );

        let p_no_ct = OpenAIResponsesSseParser::new("api.openai.com");
        let err = p_no_ct.finish("").unwrap_err();
        assert_eq!(
            err.to_string(),
            "api.openai.com sent no stream events (reply type no content type)"
        );

        let mut p_trunc = OpenAIResponsesSseParser::new("api.openai.com");
        p_trunc
            .push_bytes(b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"half\"}\n")
            .expect("ok");
        let err = p_trunc.finish("text/event-stream").unwrap_err();
        assert_eq!(err.to_string(), "Responses stream ended prematurely");
    }

    #[test]
    fn safe_error_text_scrubs_before_truncating_and_appends_code() {
        let body =
            br#"{"error":{"message":"Incorrect API key provided","code":"invalid_api_key"}}"#;
        assert_eq!(
            safe_error_text(body, 200),
            "Incorrect API key provided (invalid_api_key)"
        );

        let secret_body =
            br#"{"error":{"message":"bad key sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890"}}"#;
        let scrubbed = safe_error_text(secret_body, 200);
        assert!(
            !scrubbed.contains("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
            "leaked: {scrubbed}"
        );

        let long_body = format!("{{\"error\":{{\"message\":\"{}\"}}}}", "a".repeat(300));
        assert_eq!(
            safe_error_text(long_body.as_bytes(), 200).chars().count(),
            200
        );
    }

    #[test]
    fn retry_after_and_blip_classification() {
        assert_eq!(
            parse_retry_after(Some("2.5")),
            Some(Duration::from_secs_f64(2.5))
        );
        assert_eq!(parse_retry_after(Some(" 0 ")), Some(Duration::from_secs(0)));
        assert_eq!(parse_retry_after(Some("-1")), None);
        assert_eq!(parse_retry_after(Some("NaN")), None);
        assert_eq!(
            parse_retry_after(Some("Wed, 21 Oct 2015 07:28:00 GMT")),
            None
        );
        assert_eq!(parse_retry_after(None), None);

        let rate_limited = OpenAIResponsesError::HttpStatus {
            status: 429,
            host: "api.openai.com".into(),
            message: "slow down".into(),
            retry_after: Some(Duration::from_secs(30)),
        };
        assert_eq!(rate_limited.status(), Some(429));
        assert_eq!(rate_limited.blip_delay(), Some(BLIP_MAX_WAIT));
        assert_eq!(
            rate_limited.next_step(),
            Some("Wait a minute or pick another model.")
        );

        let unauth = OpenAIResponsesError::HttpStatus {
            status: 401,
            host: "api.openai.com".into(),
            message: String::new(),
            retry_after: None,
        };
        assert_eq!(unauth.to_string(), "HTTP 401 from api.openai.com");
        assert_eq!(unauth.blip_delay(), None);
        assert!(unauth.next_step().unwrap().contains("OPENAI_API_KEY"));

        let net = OpenAIResponsesError::Transport("TimeoutError".into());
        assert_eq!(net.blip_delay(), Some(BLIP_WAIT));
        assert_eq!(
            net.next_step(),
            Some("Check your connection or proxy, then try again.")
        );
    }

    #[test]
    fn url_host_strips_scheme_userinfo_port_path_and_query() {
        assert_eq!(url_host("https://api.openai.com/v1"), "api.openai.com");
        assert_eq!(
            url_host("http://user:pass@127.0.0.1:8080/v1?x=1"),
            "127.0.0.1"
        );
        assert_eq!(url_host("http://[::1]:8080/v1"), "::1");
    }

    #[test]
    fn provider_debug_redacts_api_key_and_trims_base_url() {
        let provider = OpenAIResponsesProvider::new(
            "gpt-6-luna",
            Some("  sk-test-secret-value  ".into()),
            "https://api.openai.com/v1///",
        )
        .expect("build provider");
        assert_eq!(provider.model(), "gpt-6-luna");
        assert_eq!(provider.name(), "openai:gpt-6-luna");
        assert_eq!(provider.base_url(), "https://api.openai.com/v1");
        let dbg = format!("{provider:?}");
        assert!(!dbg.contains("sk-test-secret-value"));
        assert!(dbg.contains("[REDACTED]"));
    }

    #[tokio::test]
    async fn warm_skips_loopback_and_http() {
        let local = OpenAIResponsesProvider::new("m", None, "http://127.0.0.1:9999/v1").unwrap();
        assert!(!local.warm().await);
        let local_https =
            OpenAIResponsesProvider::new("m", None, "https://127.0.0.1:9999/v1").unwrap();
        assert!(!local_https.warm().await);
        let plain_http = OpenAIResponsesProvider::new("m", None, "http://example.com/v1").unwrap();
        assert!(!plain_http.warm().await);
    }

    #[tokio::test]
    async fn stream_text_requires_api_key() {
        let provider = OpenAIResponsesProvider::new("gpt-6-luna", None, "http://127.0.0.1:1/v1")
            .expect("provider");
        let err = provider
            .stream_text(&[Message::user("hi")], &[], &[], 100, None, |_| {})
            .await
            .unwrap_err();
        assert!(matches!(err, OpenAIResponsesError::MissingApiKey));
    }

    #[tokio::test]
    async fn stream_text_end_to_end_against_mock_server() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let mut req_buf = vec![0u8; 4096];
            let n = sock.read(&mut req_buf).await.expect("read");
            let req = String::from_utf8_lossy(&req_buf[..n]).into_owned();
            assert!(req.starts_with("POST /v1/responses "));
            assert!(
                req.to_ascii_lowercase()
                    .contains("authorization: bearer sk-mock")
            );

            let body = concat!(
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"click \"}\n",
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"10 20\"}\n",
                "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":11,\"output_tokens\":4}}}\n",
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.expect("write");
            sock.flush().await.expect("flush");
        });

        let provider = OpenAIResponsesProvider::new(
            "gpt-6-luna",
            Some("sk-mock".into()),
            format!("http://{addr}/v1"),
        )
        .expect("provider");

        let mut chunks = Vec::new();
        let outcome = provider
            .stream_text(
                &[Message::user("click button")],
                &[sample_frame(b"jpegbytes")],
                &[],
                256,
                None,
                |d| chunks.push(d.to_string()),
            )
            .await
            .expect("stream ok");

        assert_eq!(chunks, vec!["click ", "10 20"]);
        assert_eq!(outcome.text, "click 10 20");
        assert_eq!(outcome.timing.input_tokens, Some(11));
        assert_eq!(outcome.timing.output_tokens, Some(4));
        server.await.expect("server join");
    }

    #[tokio::test]
    async fn stream_text_surfaces_http_error_and_retry_after() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let mut req_buf = vec![0u8; 2048];
            let _ = sock.read(&mut req_buf).await;
            let body = r#"{"error":{"message":"Rate limit hit","code":"rate_limit_exceeded"}}"#;
            let resp = format!(
                "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nRetry-After: 3\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.expect("write");
        });

        let provider = OpenAIResponsesProvider::new(
            "gpt-6-luna",
            Some("sk-mock".into()),
            format!("http://{addr}/v1"),
        )
        .expect("provider");

        let err = provider
            .stream_text(&[Message::user("hi")], &[], &[], 128, None, |_| {})
            .await
            .unwrap_err();
        assert_eq!(err.status(), Some(429));
        assert_eq!(err.retry_after(), Some(Duration::from_secs(3)));
        assert_eq!(err.blip_delay(), Some(Duration::from_secs(3)));
        assert!(
            err.to_string()
                .contains("Rate limit hit (rate_limit_exceeded)")
        );
        server.await.expect("server join");
    }

    #[tokio::test]
    async fn stream_text_respects_pre_cancelled_signal() {
        let (_tx, rx) = watch::channel(true);
        let provider = OpenAIResponsesProvider::new(
            "gpt-6-luna",
            Some("sk-mock".into()),
            "http://127.0.0.1:1/v1",
        )
        .expect("provider");
        let err = provider
            .stream_text(&[Message::user("hi")], &[], &[], 64, Some(rx), |_| {})
            .await
            .unwrap_err();
        assert!(matches!(err, OpenAIResponsesError::Cancelled));
    }
}
