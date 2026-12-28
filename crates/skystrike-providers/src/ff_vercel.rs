//! Pure-Rust Vercel AI Gateway multimodal Chat Completions streaming adapter.
//!
//! Clean-room Rust rewrite of Freefall's `providers/vercel.py` (building on its
//! `OpenAICompatibleProvider` base in `providers/openai_compatible.py`, shared
//! HTTP/SSE helpers in `providers/_http.py`, error classification in
//! `providers/base.py`, and command quoting/model-space helpers in `commands.py`):
//!
//! - Single key (`AI_GATEWAY_API_KEY`) targeting `https://ai-gateway.vercel.sh/v1`
//!   (or a configured override) via OpenAI-compatible `/chat/completions` SSE.
//! - Multimodal vision payload builder encoding frames as `image_url` data URIs
//!   before the last user turn's text, with unit temperature (`1`) for Moonshot
//!   `kimi-*` models and `0.2` otherwise.
//! - OpenAI function-tool serialization (`tool_choice: "auto"`), streamed
//!   `delta.tool_calls` accumulation by index, and deterministic conversion back
//!   into single Freefall command lines (`tool_call_line`) emitted as
//!   `"\n<command>\n"` so tool calls pass through the same parser and safety gate
//!   as plain text.
//! - Incremental, zero-buffering SSE framing with multi-line JSON reassembly,
//!   split-`\r\n` safety, `[DONE]` handling, background socket draining via
//!   [`HttpKeepAlivePool::finish_later`], cooperative cancellation
//!   (`tokio::sync::watch`), `StreamTiming` telemetry, and credential redaction
//!   before truncation.

use std::collections::BTreeMap;
use std::fmt;
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use skyproto::transport::HttpKeepAlivePool;
use thiserror::Error;
use tokio::sync::watch;

use crate::ProviderError;
use crate::router::redact_provider_text;

/// Default Vercel AI Gateway OpenAI-compatible base URL.
pub const BASE_URL: &str = "https://ai-gateway.vercel.sh/v1";
/// Environment variable name holding the Vercel AI Gateway API key.
pub const KEY_ENV: &str = "AI_GATEWAY_API_KEY";
/// Canonical vendor identifier used in model specs (`vercel:<provider/model>`).
pub const VENDOR: &str = "vercel";
/// Default output token limit when callers omit `max_tokens`.
pub const DEFAULT_MAX_TOKENS: u32 = 800;
/// Whether this adapter accepts image frames.
pub const SUPPORTS_IMAGES: bool = true;
/// Whether this adapter accepts raw audio input.
pub const SUPPORTS_AUDIO_IN: bool = false;
/// Tool argument names that already carry a full command line when passed alone.
pub const LINE_ARGS: [&str; 2] = ["line", "command"];

/// Default wait before retrying a transient HTTP/network blip.
pub const BLIP_WAIT: Duration = Duration::from_secs(1);
/// Maximum `Retry-After` delay honored for transient blips.
pub const BLIP_MAX_WAIT: Duration = Duration::from_secs(5);

const MAX_STREAM_ERROR_CHARS: usize = 200;
const MAX_HTTP_ERROR_CHARS: usize = 400;
const MAX_SSE_LINE_BYTES: usize = 4 * 1024 * 1024;
const REDACTED_MARK: &str = "[redacted]";

/// Coordinate grid convention expected for a given model id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CoordinateSpace {
    /// Screenshot pixel coordinates.
    Pixels,
    /// Normalized `0..=1000` grid coordinates (e.g. Gemini, Qwen3-VL, Qwen3.5, Holo3).
    Norm1000,
}

impl CoordinateSpace {
    /// Returns the wire/config string (`"pixels"` or `"norm1000"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pixels => "pixels",
            Self::Norm1000 => "norm1000",
        }
    }
}

/// Chat participant role in an OpenAI-compatible Chat Completions request.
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

    /// Returns a `data:<mime>;base64,...` URI for OpenAI `image_url` parts.
    pub fn data_url(&self) -> String {
        let b64_len = self.bytes.len().div_ceil(3) * 4;
        let mut out = String::with_capacity(13 + self.mime.len() + b64_len);
        out.push_str("data:");
        out.push_str(&self.mime);
        out.push_str(";base64,");
        BASE64_STANDARD.encode_string(&self.bytes, &mut out);
        out
    }
}

/// Optional function/tool definition forwarded to the gateway as an OpenAI function tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    #[serde(default)]
    pub parameters: Value,
    /// Optional explicit declaration order for top-level keys of `parameters.properties`.
    ///
    /// Because `serde_json` in this workspace uses a sorted `BTreeMap`, supplying
    /// `property_order` (directly via [`Self::with_property_order`] or automatically via
    /// [`Self::from_raw_schema_json`]) preserves exact Python-parity positional ordering in
    /// [`tool_call_line`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub property_order: Vec<String>,
}

impl ToolSpec {
    /// Creates a new tool specification with a parsed JSON Schema `parameters` value.
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
            property_order: Vec::new(),
        }
    }

    /// Parses a raw JSON Schema string into `parameters` and extracts the declaration order
    /// of its top-level `"properties"` keys.
    pub fn from_raw_schema_json(
        name: impl Into<String>,
        description: impl Into<String>,
        raw_schema_json: &str,
    ) -> Result<Self, serde_json::Error> {
        let parameters: Value = serde_json::from_str(raw_schema_json)?;
        let property_order = extract_schema_property_order(raw_schema_json);
        Ok(Self {
            name: name.into(),
            description: description.into(),
            parameters,
            property_order,
        })
    }

    /// Sets the explicit top-level parameter declaration order used by [`tool_call_line`].
    pub fn with_property_order<I, S>(mut self, order: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.property_order = order.into_iter().map(Into::into).collect();
        self
    }

    /// Returns the OpenAI Chat Completions function-tool object shape.
    pub fn to_openai_function_json(&self) -> Value {
        let parameters = if is_falsy_parameters(&self.parameters) {
            json!({ "type": "object", "properties": {} })
        } else {
            self.parameters.clone()
        };
        json!({
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            }
        })
    }

    fn declared_property_keys(&self) -> Vec<String> {
        if !self.property_order.is_empty() {
            return self.property_order.clone();
        }
        self.parameters
            .get("properties")
            .and_then(Value::as_object)
            .map(|props| props.keys().cloned().collect())
            .unwrap_or_default()
    }
}

/// Monotonic wall-clock marks, token usage, and truncation telemetry for one streamed turn.
#[derive(Debug, Clone)]
pub struct StreamTiming {
    pub request_start: Instant,
    pub headers_at: Option<Instant>,
    pub first_token_at: Option<Instant>,
    pub done_at: Option<Instant>,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub cost_usd: Option<f64>,
    /// True when a choice reported `finish_reason == "length"`.
    pub truncated: bool,
}

impl Default for StreamTiming {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamTiming {
    /// Creates a new timing record anchored at `Instant::now()`.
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

    /// Records when HTTP response headers arrived (only on the first call).
    pub fn mark_headers(&mut self) {
        if self.headers_at.is_none() {
            self.headers_at = Some(Instant::now());
        }
    }

    /// Records when the first non-empty text or tool-call delta arrived (only on the first call).
    pub fn mark_token(&mut self) {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
    }

    /// Records when the stream finished.
    pub fn mark_done(&mut self) {
        self.done_at = Some(Instant::now());
    }

    /// Elapsed time from request start to response headers.
    pub fn ttfb(&self) -> Option<Duration> {
        self.headers_at
            .map(|t| t.saturating_duration_since(self.request_start))
    }

    /// Elapsed time from request start to the first emitted token/command delta.
    pub fn ttft(&self) -> Option<Duration> {
        self.first_token_at
            .map(|t| t.saturating_duration_since(self.request_start))
    }

    /// Total elapsed time from request start until completion.
    pub fn total_duration(&self) -> Option<Duration> {
        self.done_at
            .map(|t| t.saturating_duration_since(self.request_start))
    }
}

/// Completed streamed tool call converted into a single Freefall command line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccumulatedToolCall {
    pub index: usize,
    pub name: String,
    pub arguments: String,
    pub command_line: String,
}

/// Final outcome of a completed Vercel AI Gateway streaming request.
#[derive(Debug, Clone)]
pub struct StreamOutcome {
    /// Concatenated text deltas followed by any `"\n<command_line>\n"` tool-call lines.
    pub text: String,
    /// Timing, token usage, cost, and truncation metadata.
    pub timing: StreamTiming,
    /// Accumulated tool calls in sorted index order.
    pub tool_calls: Vec<AccumulatedToolCall>,
}

/// Errors produced by the Vercel AI Gateway adapter and SSE parser.
#[derive(Debug, Error)]
pub enum VercelError {
    #[error("no Vercel AI Gateway key (set {KEY_ENV})")]
    MissingApiKey,

    #[error("no base URL for {VENDOR}")]
    MissingBaseUrl,

    #[error("invalid HTTP header value: {0}")]
    InvalidHeader(String),

    #[error("vercel stream cancelled by caller")]
    Cancelled,

    #[error("HTTP {status} from {host}: {message}")]
    HttpStatus {
        status: u16,
        host: String,
        message: String,
        retry_after: Option<Duration>,
    },

    #[error("vercel transport error: {0}")]
    Transport(String),

    #[error("{host} sent no stream events (reply type {content_type})")]
    NoStreamEvents { host: String, content_type: String },

    #[error("vercel error: {message}")]
    ApiError { message: String },
}

impl VercelError {
    /// Returns the HTTP status code when this error originated from an HTTP error response.
    pub fn status(&self) -> Option<u16> {
        match self {
            Self::HttpStatus { status, .. } => Some(*status),
            _ => None,
        }
    }

    /// Returns the parsed `Retry-After` delay when supplied by the gateway.
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::HttpStatus { retry_after, .. } => *retry_after,
            _ => None,
        }
    }

    /// Recommended retry delay for transient HTTP/network blips, or `None` for permanent failures.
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

    /// One-sentence user-actionable recovery hint matching Freefall's `base.next_step`.
    pub fn next_step(&self) -> Option<&'static str> {
        match self {
            Self::MissingApiKey => Some(
                "Re-enter the key in Settings > Models (or check the key variable for the command line).",
            ),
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

impl From<VercelError> for ProviderError {
    fn from(err: VercelError) -> Self {
        match err {
            VercelError::MissingApiKey
            | VercelError::MissingBaseUrl
            | VercelError::InvalidHeader(_) => ProviderError::Config(err.to_string()),
            other => ProviderError::Transport(other.to_string()),
        }
    }
}

/// Returns `true` for transient HTTP statuses worth retrying once (`429`, `500`, `502`, `503`, `504`).
pub const fn is_blip_status(status: u16) -> bool {
    matches!(status, 429 | 500 | 502 | 503 | 504)
}

/// Parses delta-seconds `Retry-After` values (ignoring HTTP-date strings and invalid values).
pub fn parse_retry_after(value: Option<&str>) -> Option<Duration> {
    let raw = value?.trim();
    if raw.is_empty() {
        return None;
    }
    let secs: f64 = raw.parse().ok()?;
    if secs.is_finite() && secs >= 0.0 {
        Duration::try_from_secs_f64(secs).ok()
    } else {
        None
    }
}

/// Double-quotes a string using the escapes understood by Freefall's command parser.
pub fn quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

/// Formats a single JSON argument value for [`tool_call_line`].
///
/// Booleans render bare (`true`/`false`), integers and whole floats render bare
/// (`120`, `120.0` -> `120`, `-0.0` -> `0`), fractional floats render bare, and
/// strings (or compound JSON values) are double-quoted via [`quote`].
pub fn format_arg(value: &Value) -> String {
    match value {
        Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(u) = n.as_u64() {
                u.to_string()
            } else if let Some(f) = n.as_f64() {
                if f.is_finite() && f.fract() == 0.0 {
                    if f == 0.0 {
                        "0".to_string()
                    } else {
                        format!("{f:.0}")
                    }
                } else {
                    f.to_string()
                }
            } else {
                n.to_string()
            }
        }
        Value::String(s) => quote(s),
        other => quote(&other.to_string()),
    }
}

/// Converts a function/tool call into a single Freefall command line.
///
/// If `arguments` decodes to a single-key JSON object whose sole key is `"line"`
/// or `"command"` with a string value, that trimmed string is returned verbatim.
/// Otherwise emits `<name> <arg1> <arg2> ...` ordered by the matching tool spec's
/// declared `properties` followed by any extra argument keys. Null argument values
/// are omitted.
pub fn tool_call_line(name: &str, arguments: &str, tools: &[ToolSpec]) -> String {
    let verb = name.trim();
    let trimmed_args = arguments.trim();
    let args: Map<String, Value> = if trimmed_args.is_empty() {
        Map::new()
    } else {
        match serde_json::from_str::<Value>(trimmed_args) {
            Ok(Value::Object(map)) => map,
            _ => Map::new(),
        }
    };

    for key in LINE_ARGS {
        if args.len() == 1
            && let Some(Value::String(line)) = args.get(key)
        {
            return line.trim().to_string();
        }
    }

    let mut order: Vec<String> = tools
        .iter()
        .find(|t| t.name == verb)
        .map(ToolSpec::declared_property_keys)
        .unwrap_or_default();

    if !args.is_empty() {
        let mut idx = 0;
        for key in extract_object_keys(trimmed_args, &mut idx) {
            if !order.contains(&key) {
                order.push(key);
            }
        }
        for key in args.keys() {
            if !order.contains(key) {
                order.push(key.clone());
            }
        }
    }

    let mut out = String::with_capacity(verb.len() + order.len() * 8);
    out.push_str(verb);
    for key in &order {
        if let Some(val) = args.get(key)
            && !val.is_null()
        {
            out.push(' ');
            out.push_str(&format_arg(val));
        }
    }
    out
}

/// Returns `true` for Moonshot Kimi models that reject any temperature other than `1`.
pub fn requires_unit_temperature(model: &str) -> bool {
    let leaf = model.rsplit('/').next().unwrap_or(model);
    leaf.as_bytes()
        .get(..5)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"kimi-"))
}

/// Infers the coordinate grid convention for a multi-vendor model identifier.
///
/// Mirrors Freefall's `commands.model_space`: `qwen3-vl`, `qwen3.5`, `holo3` /
/// `holo-3(.x)` leaf names and any model containing `"gemini"` use `norm1000`;
/// everything else uses `pixels`.
pub fn model_space(model: &str) -> CoordinateSpace {
    let lower = model.to_ascii_lowercase();
    let leaf = lower.rsplit('/').next().unwrap_or(&lower);
    if matches_norm1000_prefix(leaf) || lower.contains("gemini") {
        CoordinateSpace::Norm1000
    } else {
        CoordinateSpace::Pixels
    }
}

/// Builds the base OpenAI Chat Completions streaming payload (without `tools`).
///
/// Image frames are attached as `image_url` data-URI parts before the last user
/// message's text. If `messages` is empty or does not end with a `user` message,
/// a new `user` message is appended to host the frames.
pub fn build_openai_payload(
    model: &str,
    messages: &[Message],
    images: &[Frame],
    max_tokens: u32,
) -> Value {
    let mut out: Vec<Value> = messages
        .iter()
        .map(|m| json!({ "role": m.role.as_str(), "content": m.content }))
        .collect();

    if !images.is_empty() {
        let ends_with_user = out
            .last()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            == Some("user");
        if !ends_with_user {
            out.push(json!({ "role": "user", "content": "" }));
        }
        if let Some(Value::Object(last)) = out.last_mut() {
            let existing_text = last.remove("content");
            let mut parts: Vec<Value> = Vec::with_capacity(images.len() + 1);
            for f in images {
                parts.push(json!({ "type": "image_url", "image_url": { "url": f.data_url() } }));
            }
            if let Some(Value::String(text)) = existing_text
                && !text.is_empty()
            {
                parts.push(json!({ "type": "text", "text": text }));
            }
            last.insert("content".to_string(), Value::Array(parts));
        }
    }

    let temperature = if requires_unit_temperature(model) {
        json!(1)
    } else {
        json!(0.2)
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

/// Builds the 404 model-not-found guidance matching Freefall's `_http.model_not_found_hint`.
pub fn model_not_found_hint(model_spec: &str) -> String {
    let vendor = model_spec.split(':').next().unwrap_or(VENDOR);
    format!(
        " Freefall asked this server for the model \"{model_spec}\", from the `provider` setting. \
         Pick a model the server has: in the app, Settings > Models; in ~/.config/freefall/config.toml, \
         provider = \"{vendor}:<model name>\"."
    )
}

/// Extracts and redacts a concise error message from a raw HTTP error body.
///
/// Redaction always runs before truncation so a key is never left half-visible at
/// the cut boundary.
pub fn safe_error_text(body: &[u8], limit: usize) -> String {
    let decoded = String::from_utf8_lossy(body);
    let mut text = decoded.into_owned();
    if let Ok(data) = serde_json::from_str::<Value>(&text) {
        let mut err = match &data {
            Value::Object(map) => map.get("error").unwrap_or(&data),
            other => other,
        };
        if let Value::Array(items) = err
            && let Some(first) = items.first()
            && let Some(first_obj) = first.as_object()
        {
            err = first_obj.get("error").unwrap_or(first);
        }
        if let Some(obj) = err.as_object() {
            let msg = obj
                .get("message")
                .or_else(|| obj.get("type"))
                .or_else(|| obj.get("status"))
                .filter(|v| !v.is_null())
                .map(value_to_display)
                .unwrap_or_else(|| err.to_string());
            text = msg;
            if let Some(code_val) = obj.get("code").or_else(|| obj.get("status"))
                && matches!(code_val, Value::String(_) | Value::Number(_))
            {
                let code_str = value_to_display(code_val);
                if !code_str.is_empty() && !text.contains(&code_str) {
                    text = format!("{text} ({code_str})");
                }
            }
        } else {
            text = value_to_display(err);
        }
    }
    redact_and_truncate(&text, limit)
}

/// Incremental, zero-buffering SSE `data:` JSON object parser.
///
/// Mirrors Freefall's `_http._sse_data` and `_http.sse_json`:
/// - Handles `\n`, `\r\n` (even when split across chunk boundaries), and lone `\r`.
/// - Joins multi-line JSON payloads split across consecutive `data:` lines.
/// - Stops yielding after `data: [DONE]` and exposes [`Self::is_done`].
/// - Ignores non-object JSON values, malformed non-EOF fragments, SSE comments,
///   and non-`data:` fields (`event:`, `id:`, `retry:`).
#[derive(Debug, Default)]
pub struct SseJsonParser {
    line_buf: Vec<u8>,
    pending_data: Vec<String>,
    saw_data: bool,
    done: bool,
    last_was_cr: bool,
}

impl SseJsonParser {
    /// Creates a new empty SSE JSON parser.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if at least one non-empty `data:` line was observed.
    pub fn saw_data(&self) -> bool {
        self.saw_data
    }

    /// Returns `true` after `data: [DONE]` has been processed.
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Feeds the next raw network byte chunk and returns any completed JSON object events.
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Result<Vec<Value>, VercelError> {
        let mut events = Vec::new();
        if self.done {
            return Ok(events);
        }

        let mut rest = chunk;
        while !rest.is_empty() && !self.done {
            if self.last_was_cr {
                self.last_was_cr = false;
                if rest[0] == b'\n' {
                    rest = &rest[1..];
                    continue;
                }
            }
            match rest.iter().position(|&b| b == b'\r' || b == b'\n') {
                Some(pos) => {
                    if self.line_buf.len().saturating_add(pos) > MAX_SSE_LINE_BYTES {
                        return Err(VercelError::Transport(format!(
                            "SSE line exceeded {MAX_SSE_LINE_BYTES} bytes"
                        )));
                    }
                    self.line_buf.extend_from_slice(&rest[..pos]);
                    let delim = rest[pos];
                    rest = &rest[pos + 1..];
                    if delim == b'\r' {
                        self.last_was_cr = true;
                    }
                    if let Some(ev) = self.flush_line() {
                        events.push(ev);
                    }
                }
                None => {
                    if self.line_buf.len().saturating_add(rest.len()) > MAX_SSE_LINE_BYTES {
                        return Err(VercelError::Transport(format!(
                            "SSE line exceeded {MAX_SSE_LINE_BYTES} bytes"
                        )));
                    }
                    self.line_buf.extend_from_slice(rest);
                    break;
                }
            }
        }
        Ok(events)
    }

    /// Flushes any trailing line (if the stream lacked a final newline) and any pending
    /// multi-line JSON buffer at EOF.
    pub fn finish(&mut self) -> Vec<Value> {
        let mut events = Vec::new();
        if !self.done
            && !self.line_buf.is_empty()
            && let Some(ev) = self.flush_line()
        {
            events.push(ev);
        }
        if !self.pending_data.is_empty()
            && let Some(ev) = self.flush_pending()
        {
            events.push(ev);
        }
        events
    }

    fn flush_line(&mut self) -> Option<Value> {
        let mut buf = std::mem::take(&mut self.line_buf);
        let result = match std::str::from_utf8(&buf) {
            Ok(s) => self.process_line(s),
            Err(_) => {
                let raw = String::from_utf8_lossy(&buf);
                self.process_line(&raw)
            }
        };
        buf.clear();
        self.line_buf = buf;
        result
    }

    fn process_line(&mut self, line: &str) -> Option<Value> {
        if self.done {
            return None;
        }
        if line.is_empty() {
            return self.flush_pending();
        }
        let rest = line.strip_prefix("data:")?;
        let data = rest.trim();
        if data.is_empty() {
            return None;
        }
        self.saw_data = true;
        if data == "[DONE]" {
            self.done = true;
            return self.flush_pending();
        }
        if !self.pending_data.is_empty() {
            self.pending_data.push(data.to_string());
            return None;
        }
        match serde_json::from_str::<Value>(data) {
            Ok(Value::Object(obj)) => Some(Value::Object(obj)),
            Ok(_) => None,
            Err(err) if err.is_eof() => {
                self.pending_data.push(data.to_string());
                None
            }
            Err(_) => None,
        }
    }

    fn flush_pending(&mut self) -> Option<Value> {
        if self.pending_data.is_empty() {
            return None;
        }
        let joined = self.pending_data.join("\n");
        self.pending_data.clear();
        match serde_json::from_str::<Value>(&joined) {
            Ok(Value::Object(obj)) => Some(Value::Object(obj)),
            _ => None,
        }
    }
}

#[derive(Debug, Default, Clone)]
struct ToolCallSlot {
    name: String,
    arguments: String,
}

/// Stateful Vercel Chat Completions SSE event processor.
///
/// Yields text deltas immediately as they arrive while accumulating streamed
/// `delta.tool_calls` fragments by index. On [`Self::finish`], accumulated tool
/// calls with non-empty names are converted to `"\n<command_line>\n"` deltas in
/// sorted index order.
#[derive(Debug)]
pub struct VercelSseParser {
    calls: BTreeMap<usize, ToolCallSlot>,
    pub timing: StreamTiming,
    finished: bool,
}

impl Default for VercelSseParser {
    fn default() -> Self {
        Self::new()
    }
}

impl VercelSseParser {
    /// Creates a new parser anchored at `Instant::now()`.
    pub fn new() -> Self {
        Self::with_timing(StreamTiming::new())
    }

    /// Creates a new parser reusing an existing [`StreamTiming`] (preserving `request_start`
    /// and `headers_at`).
    pub fn with_timing(timing: StreamTiming) -> Self {
        Self {
            calls: BTreeMap::new(),
            timing,
            finished: false,
        }
    }

    /// Processes a single decoded SSE JSON object event and returns any text deltas
    /// that should be yielded immediately.
    pub fn process_event(&mut self, ev: &Value) -> Result<Vec<String>, VercelError> {
        let Some(obj) = ev.as_object() else {
            return Ok(Vec::new());
        };

        // Treat non-null "error" payloads as terminal API errors.
        if let Some(err) = obj.get("error")
            && !err.is_null()
        {
            let raw_msg = match err {
                Value::Object(err_obj) => err_obj
                    .get("message")
                    .filter(|v| !v.is_null())
                    .map(value_to_display)
                    .unwrap_or_default(),
                other => value_to_display(other),
            };
            let message = redact_and_truncate(&raw_msg, MAX_STREAM_ERROR_CHARS);
            return Err(VercelError::ApiError { message });
        }

        let mut emitted = Vec::new();
        if let Some(choices) = obj.get("choices").and_then(Value::as_array) {
            for choice in choices {
                let Some(choice_obj) = choice.as_object() else {
                    continue;
                };
                if let Some(delta) = choice_obj.get("delta").and_then(Value::as_object) {
                    if let Some(text) = delta.get("content").and_then(Value::as_str)
                        && !text.is_empty()
                    {
                        self.timing.mark_token();
                        emitted.push(text.to_string());
                    }
                    if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
                        for tc in tool_calls {
                            let Some(tc_obj) = tc.as_object() else {
                                continue;
                            };
                            let fallback = self.calls.len();
                            let index = parse_tool_call_index(tc_obj.get("index"), fallback);
                            let slot = self.calls.entry(index).or_default();
                            if let Some(func) = tc_obj.get("function").and_then(Value::as_object) {
                                if let Some(name_part) = func.get("name").and_then(Value::as_str) {
                                    slot.name.push_str(name_part);
                                }
                                if let Some(arg_part) =
                                    func.get("arguments").and_then(Value::as_str)
                                {
                                    slot.arguments.push_str(arg_part);
                                }
                            }
                        }
                    }
                }
                if choice_obj.get("finish_reason").and_then(Value::as_str) == Some("length") {
                    self.timing.truncated = true;
                }
            }
        }

        if let Some(usage) = obj.get("usage").and_then(Value::as_object) {
            if let Some(prompt) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                self.timing.input_tokens = Some(prompt);
            }
            if let Some(completion) = usage.get("completion_tokens").and_then(Value::as_u64) {
                self.timing.output_tokens = Some(completion);
            }
            if let Some(cost) = usage.get("cost").and_then(Value::as_f64)
                && cost.is_finite()
                && cost >= 0.0
            {
                self.timing.cost_usd = Some(cost);
            }
        }

        Ok(emitted)
    }

    /// Finalizes the stream: converts every accumulated tool call with a non-empty name
    /// into a `"\n<command_line>\n"` delta (in sorted index order) and marks `done_at`.
    pub fn finish(&mut self, tools: &[ToolSpec]) -> (Vec<String>, Vec<AccumulatedToolCall>) {
        if self.finished {
            return (Vec::new(), Vec::new());
        }
        self.finished = true;

        let mut deltas = Vec::new();
        let mut completed = Vec::new();
        for (&index, slot) in &self.calls {
            if slot.name.is_empty() {
                continue;
            }
            self.timing.mark_token();
            let command_line = tool_call_line(&slot.name, &slot.arguments, tools);
            deltas.push(format!("\n{command_line}\n"));
            completed.push(AccumulatedToolCall {
                index,
                name: slot.name.clone(),
                arguments: slot.arguments.clone(),
                command_line,
            });
        }
        self.timing.mark_done();
        (deltas, completed)
    }
}

/// Vercel AI Gateway multimodal Chat Completions streaming provider.
#[derive(Clone)]
pub struct VercelProvider {
    pub model: String,
    pub name: String,
    api_key: Option<String>,
    pub base_url: String,
    pub coordinate_space: CoordinateSpace,
    pub timing: StreamTiming,
    pool: HttpKeepAlivePool,
}

impl fmt::Debug for VercelProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VercelProvider")
            .field("model", &self.model)
            .field("name", &self.name)
            .field(
                "has_api_key",
                &self.api_key.as_ref().is_some_and(|k| !k.is_empty()),
            )
            .field("base_url", &self.base_url)
            .field("coordinate_space", &self.coordinate_space)
            .field("timing", &self.timing)
            .finish()
    }
}

impl VercelProvider {
    /// Constructs a provider with an explicit API key and base URL (preserving empty `base_url`
    /// so [`Self::stream`] reports [`VercelError::MissingBaseUrl`]).
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
    ) -> Self {
        Self::with_pool(model, api_key, base_url, HttpKeepAlivePool::new())
    }

    /// Constructs a provider sharing an existing [`HttpKeepAlivePool`].
    pub fn with_pool(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
        pool: HttpKeepAlivePool,
    ) -> Self {
        let model = model.into();
        let name = format!("{VENDOR}:{model}");
        let coordinate_space = model_space(&model);
        let base_url = base_url.into().trim_end_matches('/').to_string();
        Self {
            model,
            name,
            api_key,
            base_url,
            coordinate_space,
            timing: StreamTiming::new(),
            pool,
        }
    }

    /// Returns the vendor identifier (`"vercel"`).
    pub const fn vendor(&self) -> &'static str {
        VENDOR
    }

    /// Returns `true` (frames travel as `image_url` data URIs).
    pub const fn supports_images(&self) -> bool {
        SUPPORTS_IMAGES
    }

    /// Returns `false` (audio input is not supported on this endpoint).
    pub const fn supports_audio_in(&self) -> bool {
        SUPPORTS_AUDIO_IN
    }

    /// Builds HTTP request headers for Vercel AI Gateway.
    ///
    /// Fails with [`VercelError::MissingApiKey`] when no key is configured, and never
    /// echoes key material inside header validation errors.
    pub fn headers(&self) -> Result<HeaderMap, VercelError> {
        let key = self
            .api_key
            .as_deref()
            .filter(|k| !k.is_empty())
            .ok_or(VercelError::MissingApiKey)?;
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let auth_value = HeaderValue::from_str(&format!("Bearer {key}"))
            .map_err(|_| VercelError::InvalidHeader("invalid authorization header value".into()))?;
        headers.insert(AUTHORIZATION, auth_value);
        Ok(headers)
    }

    /// Builds the base Chat Completions payload (without `tools`, `think`, or `reasoning_effort`).
    pub fn payload(&self, messages: &[Message], images: &[Frame], max_tokens: u32) -> Value {
        build_openai_payload(&self.model, messages, images, max_tokens)
    }

    /// Builds the complete Vercel AI Gateway request JSON, adding OpenAI function tools
    /// and `tool_choice: "auto"` when `tools` is non-empty.
    pub fn request(
        &self,
        messages: &[Message],
        images: &[Frame],
        tools: &[ToolSpec],
        max_tokens: u32,
    ) -> Value {
        let mut body = self.payload(messages, images, max_tokens);
        if !tools.is_empty()
            && let Some(obj) = body.as_object_mut()
        {
            let wire_tools: Vec<Value> = tools
                .iter()
                .map(ToolSpec::to_openai_function_json)
                .collect();
            obj.insert("tools".to_string(), Value::Array(wire_tools));
            obj.insert("tool_choice".to_string(), json!("auto"));
        }
        body
    }

    /// Pre-warms DNS/TCP/TLS for the configured remote HTTPS gateway origin.
    pub async fn warm(&self) -> bool {
        self.pool.warm(&self.base_url).await
    }

    /// Streams a Chat Completions turn, invoking `on_delta` immediately for each text delta
    /// and then once per accumulated tool call (`"\n<command_line>\n"`).
    ///
    /// On `data: [DONE]`, the HTTP response is handed to [`HttpKeepAlivePool::finish_later`]
    /// so the warm TLS socket returns to the connection pool without blocking the caller.
    /// Cancellation drops the response immediately and returns [`VercelError::Cancelled`].
    #[allow(clippy::too_many_arguments)]
    pub async fn stream<F>(
        &mut self,
        messages: &[Message],
        images: &[Frame],
        tools: &[ToolSpec],
        max_tokens: u32,
        mut cancel: Option<watch::Receiver<bool>>,
        mut on_delta: F,
    ) -> Result<StreamOutcome, VercelError>
    where
        F: FnMut(&str),
    {
        if self.base_url.trim().is_empty() {
            return Err(VercelError::MissingBaseUrl);
        }
        let headers = self.headers()?;
        if is_cancelled(&cancel) {
            return Err(VercelError::Cancelled);
        }

        let url = format!("{}/chat/completions", self.base_url.trim_end_matches('/'));
        let host = extract_host(&url);
        let payload = self.request(messages, images, tools, max_tokens);

        let mut timing = StreamTiming::new();
        self.timing = timing.clone();

        let client = self.pool.client_for(&self.base_url).await.map_err(|e| {
            VercelError::Transport(redact_and_truncate(&e.to_string(), MAX_HTTP_ERROR_CHARS))
        })?;

        let send_fut = client.post(&url).headers(headers).json(&payload).send();
        let mut resp = tokio::select! {
            biased;
            () = wait_cancelled(&mut cancel) => return Err(VercelError::Cancelled),
            res = send_fut => res.map_err(|e| {
                VercelError::Transport(redact_and_truncate(&e.to_string(), MAX_HTTP_ERROR_CHARS))
            })?,
        };

        timing.mark_headers();
        self.timing = timing.clone();

        let status = resp.status().as_u16();
        if status >= 400 {
            let retry_after = parse_retry_after(
                resp.headers()
                    .get("retry-after")
                    .and_then(|v| v.to_str().ok()),
            );
            let body = tokio::select! {
                biased;
                () = wait_cancelled(&mut cancel) => return Err(VercelError::Cancelled),
                res = resp.bytes() => res.map_err(|e| {
                    VercelError::Transport(redact_and_truncate(&e.to_string(), MAX_HTTP_ERROR_CHARS))
                })?,
            };
            let mut message = safe_error_text(&body, MAX_HTTP_ERROR_CHARS);
            if status == 404 && !self.name.is_empty() {
                message.push_str(&model_not_found_hint(&self.name));
            }
            return Err(VercelError::HttpStatus {
                status,
                host,
                message,
                retry_after,
            });
        }

        let content_type = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.split(';').next())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("no content type")
            .to_string();

        let mut sse = SseJsonParser::new();
        let mut event_parser = VercelSseParser::with_timing(timing);
        let mut full_text = String::new();
        let mut handed_off = false;

        loop {
            let next_chunk = tokio::select! {
                biased;
                () = wait_cancelled(&mut cancel) => {
                    self.timing = event_parser.timing;
                    return Err(VercelError::Cancelled);
                }
                res = resp.chunk() => res.map_err(|e| {
                    VercelError::Transport(redact_and_truncate(&e.to_string(), MAX_HTTP_ERROR_CHARS))
                })?,
            };

            let Some(chunk) = next_chunk else {
                break;
            };

            let events = match sse.push_bytes(&chunk) {
                Ok(ev) => ev,
                Err(err) => {
                    self.timing = event_parser.timing;
                    return Err(err);
                }
            };
            for ev in events {
                match event_parser.process_event(&ev) {
                    Ok(deltas) => {
                        for delta in deltas {
                            on_delta(&delta);
                            full_text.push_str(&delta);
                        }
                    }
                    Err(err) => {
                        self.timing = event_parser.timing;
                        return Err(err);
                    }
                }
            }

            if sse.is_done() {
                handed_off = true;
                HttpKeepAlivePool::finish_later(resp);
                break;
            }
        }

        if !handed_off {
            for ev in sse.finish() {
                match event_parser.process_event(&ev) {
                    Ok(deltas) => {
                        for delta in deltas {
                            on_delta(&delta);
                            full_text.push_str(&delta);
                        }
                    }
                    Err(err) => {
                        self.timing = event_parser.timing;
                        return Err(err);
                    }
                }
            }
        }

        if !sse.saw_data() {
            self.timing = event_parser.timing;
            return Err(VercelError::NoStreamEvents { host, content_type });
        }

        let (tool_deltas, tool_calls) = event_parser.finish(tools);
        for delta in tool_deltas {
            on_delta(&delta);
            full_text.push_str(&delta);
        }
        self.timing = event_parser.timing.clone();

        Ok(StreamOutcome {
            text: full_text,
            timing: event_parser.timing,
            tool_calls,
        })
    }

    /// Streams a turn to completion and returns the accumulated [`StreamOutcome`].
    pub async fn stream_collect(
        &mut self,
        messages: &[Message],
        images: &[Frame],
        tools: &[ToolSpec],
        max_tokens: u32,
        cancel: Option<watch::Receiver<bool>>,
    ) -> Result<StreamOutcome, VercelError> {
        self.stream(messages, images, tools, max_tokens, cancel, |_| {})
            .await
    }
}

/// Factory matching Freefall's `vercel.create(model, config)`.
///
/// Uses `base_url_override` when non-empty, otherwise falls back to [`BASE_URL`].
pub fn create(
    model: impl Into<String>,
    api_key: Option<String>,
    base_url_override: Option<&str>,
) -> VercelProvider {
    let base_url = base_url_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(BASE_URL);
    VercelProvider::new(model, api_key, base_url)
}

fn is_falsy_parameters(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Bool(b) => !*b,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(m) => m.is_empty(),
    }
}

fn value_to_display(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Null => "None".to_string(),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        other => other.to_string(),
    }
}

fn parse_tool_call_index(val: Option<&Value>, fallback: usize) -> usize {
    match val {
        Some(Value::Number(n)) => n
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .unwrap_or(fallback),
        Some(Value::String(s)) => s.trim().parse::<usize>().unwrap_or(fallback),
        _ => fallback,
    }
}

fn matches_norm1000_prefix(leaf: &str) -> bool {
    for prefix in ["qwen3-vl", "qwen3.5"] {
        if let Some(rest) = leaf.strip_prefix(prefix)
            && is_model_boundary(rest)
        {
            return true;
        }
    }
    let holo_rest = leaf
        .strip_prefix("holo-3")
        .or_else(|| leaf.strip_prefix("holo3"));
    if let Some(rest) = holo_rest {
        if is_model_boundary(rest) {
            return true;
        }
        if let Some(after_dot) = rest.strip_prefix('.') {
            let digits_end = after_dot
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(after_dot.len());
            if digits_end > 0 && is_model_boundary(&after_dot[digits_end..]) {
                return true;
            }
        }
    }
    false
}

fn is_model_boundary(rest: &str) -> bool {
    rest.is_empty() || rest.starts_with(':') || rest.starts_with('-')
}

fn extract_host(url: &str) -> String {
    let trimmed = url.trim();
    let without_scheme = trimmed.split_once("://").map_or(trimmed, |(_, rest)| rest);
    let authority = without_scheme.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, hp)| hp);
    if host_port.starts_with('[') {
        host_port
            .split(']')
            .next()
            .unwrap_or("")
            .trim_start_matches('[')
            .to_string()
    } else {
        host_port.split(':').next().unwrap_or("").to_string()
    }
}

fn redact_and_truncate(text: &str, limit: usize) -> String {
    let scrubbed = redact_bearer_and_url_creds(&redact_provider_text(text));
    if scrubbed.chars().count() <= limit {
        scrubbed
    } else {
        scrubbed.chars().take(limit).collect()
    }
}

fn redact_bearer_and_url_creds(text: &str) -> String {
    let mut out = scrub_auth_scheme(text, "Bearer");
    out = scrub_auth_scheme(&out, "Basic");
    if out.contains("://") {
        out = scrub_url_userinfo(&out);
    }
    out
}

fn scrub_auth_scheme(text: &str, scheme: &str) -> String {
    let lower = text.to_ascii_lowercase();
    let needle = scheme.to_ascii_lowercase();
    let mut result = String::with_capacity(text.len());
    let mut cursor = 0;

    while let Some(rel) = lower[cursor..].find(&needle) {
        let start = cursor + rel;
        let prev_is_word = text[..start]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        let after_scheme = start + scheme.len();
        if prev_is_word {
            result.push_str(&text[cursor..after_scheme]);
            cursor = after_scheme;
            continue;
        }
        let ws_len = text[after_scheme..]
            .bytes()
            .take_while(|b| b.is_ascii_whitespace())
            .count();
        let tok_start = after_scheme + ws_len;
        let tok_len = text[tok_start..]
            .bytes()
            .take_while(|b| {
                b.is_ascii_alphanumeric()
                    || matches!(b, b'.' | b'_' | b'~' | b'+' | b'/' | b'=' | b'-')
            })
            .count();
        if ws_len > 0 && tok_len >= 6 {
            result.push_str(&text[cursor..tok_start]);
            result.push_str(REDACTED_MARK);
            cursor = tok_start + tok_len;
        } else {
            result.push_str(&text[cursor..after_scheme]);
            cursor = after_scheme;
        }
    }
    result.push_str(&text[cursor..]);
    result
}

fn scrub_url_userinfo(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for chunk in text.split_inclusive(char::is_whitespace) {
        let trimmed_end = chunk.trim_end_matches(char::is_whitespace);
        let ws_tail = &chunk[trimmed_end.len()..];
        if let Some(scheme_pos) = trimmed_end.find("://") {
            let after_scheme = scheme_pos + 3;
            let auth_end = trimmed_end[after_scheme..]
                .find(['/', '?', '#'])
                .map_or(trimmed_end.len(), |i| after_scheme + i);
            if let Some(at_rel) = trimmed_end[after_scheme..auth_end].rfind('@') {
                let at_pos = after_scheme + at_rel;
                out.push_str(&trimmed_end[..after_scheme]);
                out.push_str(REDACTED_MARK);
                out.push_str(&trimmed_end[at_pos..]);
                out.push_str(ws_tail);
                continue;
            }
        }
        out.push_str(chunk);
    }
    out
}

fn is_cancelled(cancel: &Option<watch::Receiver<bool>>) -> bool {
    cancel.as_ref().is_some_and(|rx| *rx.borrow())
}

async fn wait_cancelled(cancel: &mut Option<watch::Receiver<bool>>) {
    match cancel {
        Some(rx) => {
            while !*rx.borrow() {
                if rx.changed().await.is_err() {
                    std::future::pending::<()>().await;
                }
            }
        }
        None => std::future::pending::<()>().await,
    }
}

/// Extracts top-level keys of the `"properties"` object from a raw JSON Schema string in
/// source declaration order (without requiring `serde_json/preserve_order`).
fn extract_schema_property_order(raw: &str) -> Vec<String> {
    let bytes = raw.as_bytes();
    let mut idx = 0;
    skip_ws(bytes, &mut idx);
    if bytes.get(idx) != Some(&b'{') {
        return Vec::new();
    }
    idx += 1;
    loop {
        skip_ws(bytes, &mut idx);
        match bytes.get(idx) {
            Some(b'}') | None => return Vec::new(),
            Some(b',') => {
                idx += 1;
                continue;
            }
            Some(b'"') => {
                let Some(key) = parse_json_string(raw, &mut idx) else {
                    return Vec::new();
                };
                skip_ws(bytes, &mut idx);
                if bytes.get(idx) != Some(&b':') {
                    return Vec::new();
                }
                idx += 1;
                skip_ws(bytes, &mut idx);
                if key == "properties" {
                    return extract_object_keys(raw, &mut idx);
                }
                if !skip_json_value(raw, &mut idx) {
                    return Vec::new();
                }
            }
            _ => return Vec::new(),
        }
    }
}

fn extract_object_keys(raw: &str, idx: &mut usize) -> Vec<String> {
    let bytes = raw.as_bytes();
    let mut keys = Vec::new();
    skip_ws(bytes, idx);
    if bytes.get(*idx) != Some(&b'{') {
        return keys;
    }
    *idx += 1;
    loop {
        skip_ws(bytes, idx);
        match bytes.get(*idx) {
            Some(b'}') | None => return keys,
            Some(b',') => {
                *idx += 1;
            }
            Some(b'"') => {
                let Some(key) = parse_json_string(raw, idx) else {
                    return keys;
                };
                keys.push(key);
                skip_ws(bytes, idx);
                if bytes.get(*idx) != Some(&b':') {
                    return keys;
                }
                *idx += 1;
                if !skip_json_value(raw, idx) {
                    return keys;
                }
            }
            _ => return keys,
        }
    }
}

fn skip_ws(bytes: &[u8], idx: &mut usize) {
    while *idx < bytes.len() && bytes[*idx].is_ascii_whitespace() {
        *idx += 1;
    }
}

fn parse_json_string(raw: &str, idx: &mut usize) -> Option<String> {
    let bytes = raw.as_bytes();
    if bytes.get(*idx) != Some(&b'"') {
        return None;
    }
    let start = *idx;
    *idx += 1;
    while *idx < bytes.len() {
        match bytes[*idx] {
            b'\\' => *idx += 2,
            b'"' => {
                *idx += 1;
                return serde_json::from_str::<String>(&raw[start..*idx]).ok();
            }
            _ => *idx += 1,
        }
    }
    None
}

fn skip_json_value(raw: &str, idx: &mut usize) -> bool {
    let bytes = raw.as_bytes();
    skip_ws(bytes, idx);
    match bytes.get(*idx) {
        Some(b'"') => parse_json_string(raw, idx).is_some(),
        Some(b'{') | Some(b'[') => {
            let mut depth = 0usize;
            while *idx < bytes.len() {
                match bytes[*idx] {
                    b'"' => {
                        if parse_json_string(raw, idx).is_none() {
                            return false;
                        }
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        *idx += 1;
                    }
                    b'}' | b']' => {
                        depth -= 1;
                        *idx += 1;
                        if depth == 0 {
                            return true;
                        }
                    }
                    _ => *idx += 1,
                }
            }
            false
        }
        Some(_) => {
            while *idx < bytes.len()
                && !matches!(bytes[*idx], b',' | b'}' | b']')
                && !bytes[*idx].is_ascii_whitespace()
            {
                *idx += 1;
            }
            true
        }
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn quote_and_format_arg_match_freefall_grammar() {
        assert_eq!(quote("hello"), "\"hello\"");
        assert_eq!(quote("a\\b\"c\nd\te"), "\"a\\\\b\\\"c\\nd\\te\"");
        assert_eq!(format_arg(&json!(true)), "true");
        assert_eq!(format_arg(&json!(false)), "false");
        assert_eq!(format_arg(&json!(42)), "42");
        assert_eq!(format_arg(&json!(120.0)), "120");
        assert_eq!(format_arg(&json!(-0.0)), "0");
        assert_eq!(format_arg(&json!(3.25)), "3.25");
        assert_eq!(format_arg(&json!("Send now")), "\"Send now\"");
        assert_eq!(format_arg(&json!([1, 2])), "\"[1,2]\"");
    }

    #[test]
    fn tool_call_line_respects_declared_order_and_line_shortcuts() {
        let raw_schema = r#"{
            "type": "object",
            "properties": {
                "x": { "type": "number" },
                "y": { "type": "number" },
                "button": { "type": "string" }
            }
        }"#;
        let click = ToolSpec::from_raw_schema_json("click", "Click point", raw_schema).unwrap();
        assert_eq!(click.property_order, vec!["x", "y", "button"]);
        let tools = [click];

        assert_eq!(
            tool_call_line(
                " click ",
                r#"{"button":"right","y":340.0,"x":120,"extra":"ok","ignored":null}"#,
                &tools
            ),
            "click 120 340 \"right\" \"ok\""
        );

        assert_eq!(
            tool_call_line("act", r#"{"line":"  click 10 20  "}"#, &tools),
            "click 10 20"
        );
        assert_eq!(
            tool_call_line("act", r#"{"command":"press cmd+k"}"#, &tools),
            "press cmd+k"
        );
        // Shortcut only triggers when line/command is the sole argument.
        assert_eq!(
            tool_call_line("act", r#"{"line":"click 10 20","extra":1}"#, &tools),
            "act \"click 10 20\" 1"
        );
        // Malformed or non-object JSON arguments fall back to bare verb.
        assert_eq!(tool_call_line("clear", "{not-json", &tools), "clear");
        assert_eq!(tool_call_line("clear", "[1,2,3]", &tools), "clear");
        assert_eq!(tool_call_line("clear", "   ", &tools), "clear");
    }

    #[test]
    fn model_space_and_unit_temperature_classification() {
        assert!(requires_unit_temperature("kimi-k2.5"));
        assert!(requires_unit_temperature("moonshotai/Kimi-K2.5"));
        assert!(!requires_unit_temperature("openai/gpt-4o"));

        assert_eq!(
            model_space("google/gemini-3.1-flash-lite"),
            CoordinateSpace::Norm1000
        );
        assert_eq!(model_space("qwen/qwen3-vl-235b"), CoordinateSpace::Norm1000);
        assert_eq!(model_space("qwen/qwen3.5:7b"), CoordinateSpace::Norm1000);
        assert_eq!(model_space("hcompany/holo-3.1"), CoordinateSpace::Norm1000);
        assert_eq!(model_space("holo3"), CoordinateSpace::Norm1000);
        assert_eq!(model_space("qwen/qwen2.5-vl-72b"), CoordinateSpace::Pixels);
        assert_eq!(
            model_space("anthropic/claude-sonnet-4"),
            CoordinateSpace::Pixels
        );
    }

    #[test]
    fn payload_and_request_builder_attach_images_and_tools() {
        let provider = create(
            "google/gemini-3.1-flash-lite",
            Some("vck_testkey1234567890".into()),
            None,
        );
        assert_eq!(provider.vendor(), "vercel");
        assert_eq!(provider.name, "vercel:google/gemini-3.1-flash-lite");
        assert_eq!(provider.base_url, BASE_URL);
        assert!(provider.supports_images());
        assert!(!provider.supports_audio_in());
        assert_eq!(provider.coordinate_space, CoordinateSpace::Norm1000);

        let msgs = vec![
            Message::system("Drive the app."),
            Message::user("Open settings."),
        ];
        let frames = vec![Frame::jpeg(vec![0xFF, 0xD8, 0xFF], 1280, 720, 1.0)];
        let tool = ToolSpec::new("clear", "Clear overlay", json!({}));

        let req = provider.request(&msgs, &frames, &[tool], 512);
        assert_eq!(req["model"], "google/gemini-3.1-flash-lite");
        assert_eq!(req["stream"], true);
        assert_eq!(req["max_tokens"], 512);
        assert_eq!(req["temperature"], 0.2);
        assert_eq!(req["stream_options"]["include_usage"], true);
        assert_eq!(req["tool_choice"], "auto");
        assert_eq!(req["tools"][0]["type"], "function");
        assert_eq!(req["tools"][0]["function"]["name"], "clear");
        assert_eq!(
            req["tools"][0]["function"]["parameters"],
            json!({ "type": "object", "properties": {} })
        );
        assert!(req.get("think").is_none());
        assert!(req.get("reasoning_effort").is_none());

        let parts = req["messages"][1]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["type"], "image_url");
        assert!(
            parts[0]["image_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/jpeg;base64,")
        );
        assert_eq!(
            parts[1],
            json!({ "type": "text", "text": "Open settings." })
        );

        // Trailing assistant message appends a new user message to host frames.
        let trailing_assistant = vec![Message::assistant("Done.")];
        let payload =
            build_openai_payload("moonshotai/kimi-k2.5", &trailing_assistant, &frames, 256);
        assert_eq!(payload["temperature"], 1);
        assert_eq!(payload["messages"].as_array().unwrap().len(), 2);
        assert_eq!(payload["messages"][1]["role"], "user");
        assert_eq!(
            payload["messages"][1]["content"].as_array().unwrap().len(),
            1
        );
    }

    #[test]
    fn headers_require_key_and_debug_hides_secret() {
        let missing = VercelProvider::new("openai/gpt-4o", None, BASE_URL);
        assert!(matches!(missing.headers(), Err(VercelError::MissingApiKey)));

        let empty = VercelProvider::new("openai/gpt-4o", Some(String::new()), BASE_URL);
        assert!(matches!(empty.headers(), Err(VercelError::MissingApiKey)));

        let secret = "vck_SuperSecretKey1234567890";
        let ok = VercelProvider::new("openai/gpt-4o", Some(secret.into()), BASE_URL);
        let debug_text = format!("{ok:?}");
        assert!(!debug_text.contains(secret));
        assert!(debug_text.contains("has_api_key: true"));

        let headers = ok.headers().unwrap();
        assert_eq!(headers.get(CONTENT_TYPE).unwrap(), "application/json");
        assert_eq!(
            headers.get(AUTHORIZATION).unwrap().to_str().unwrap(),
            format!("Bearer {secret}")
        );

        let bad_key = VercelProvider::new("openai/gpt-4o", Some("vck_bad\nkey".into()), BASE_URL);
        let err = bad_key.headers().unwrap_err();
        assert!(!err.to_string().contains("bad"));
    }

    #[test]
    fn sse_json_parser_handles_split_crlf_multiline_json_and_done() {
        let mut parser = SseJsonParser::new();
        let e1 = parser.push_bytes(b": keepalive\r").unwrap();
        assert!(e1.is_empty());
        let e2 = parser
            .push_bytes(b"\nevent: ping\ndata: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}\r\n")
            .unwrap();
        assert!(e2.is_empty());
        let e3 = parser.push_bytes(b"data: ]}\n\n").unwrap();
        assert_eq!(e3.len(), 1);
        assert_eq!(e3[0]["choices"][0]["delta"]["content"], "hi");

        // Non-object JSON and malformed non-EOF lines are ignored; [DONE] terminates cleanly.
        let e4 = parser
            .push_bytes(b"data: [1,2,3]\ndata: {bad\ndata: [DONE]\ndata: {\"late\":true}\n")
            .unwrap();
        assert!(e4.is_empty());
        assert!(parser.saw_data());
        assert!(parser.is_done());
        assert!(parser.finish().is_empty());
    }

    #[test]
    fn vercel_sse_parser_interleaves_text_and_accumulates_sorted_tool_calls() {
        let tools = [ToolSpec::new(
            "click",
            "Click",
            json!({ "type": "object", "properties": { "x": {}, "y": {} } }),
        )
        .with_property_order(["x", "y"])];
        let mut parser = VercelSseParser::new();

        let d1 = parser
            .process_event(&json!({
                "choices": [{
                    "delta": {
                        "content": "thinking ",
                        "tool_calls": [
                            { "index": 1, "function": { "name": "say", "arguments": "{\"text\":\"do" } },
                            { "index": 0, "function": { "name": "cl", "arguments": "{\"x\":12" } }
                        ]
                    }
                }]
            }))
            .unwrap();
        assert_eq!(d1, vec!["thinking "]);

        let d2 = parser
            .process_event(&json!({
                "choices": [{
                    "delta": {
                        "tool_calls": [
                            { "index": 0, "function": { "name": "ick", "arguments": "0,\"y\":340}" } },
                            { "index": 1, "function": { "name": "", "arguments": "ne\"}" } }
                        ]
                    },
                    "finish_reason": "length"
                }],
                "usage": { "prompt_tokens": 111, "completion_tokens": 22, "cost": 0.004 }
            }))
            .unwrap();
        assert!(d2.is_empty());

        let (tool_deltas, calls) = parser.finish(&tools);
        assert_eq!(tool_deltas, vec!["\nclick 120 340\n", "\nsay \"done\"\n"]);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].index, 0);
        assert_eq!(calls[0].command_line, "click 120 340");
        assert_eq!(calls[1].index, 1);
        assert_eq!(calls[1].command_line, "say \"done\"");
        assert!(parser.timing.truncated);
        assert_eq!(parser.timing.input_tokens, Some(111));
        assert_eq!(parser.timing.output_tokens, Some(22));
        assert_eq!(parser.timing.cost_usd, Some(0.004));
        assert!(parser.timing.first_token_at.is_some());
        assert!(parser.timing.done_at.is_some());
    }

    #[test]
    fn redaction_and_error_classification_helpers() {
        let raw_err = json!({
            "error": {
                "message": "bad key vck_abcdefghijklmnop1234 with Bearer tok_9876543210 and https://alice:pw@proxy.local/v1",
                "code": "invalid_api_key"
            }
        });
        let safe = safe_error_text(raw_err.to_string().as_bytes(), 400);
        assert!(!safe.contains("vck_abcdefghijklmnop1234"));
        assert!(!safe.contains("tok_9876543210"));
        assert!(!safe.contains("alice:pw"));
        assert!(safe.contains("(invalid_api_key)"));

        let mut parser = VercelSseParser::new();
        let err = parser
            .process_event(&json!({
                "error": { "message": format!("boom vck_secret9876543210 {}", "x".repeat(260)) }
            }))
            .unwrap_err();
        let msg = err.to_string();
        assert!(!msg.contains("vck_secret9876543210"));
        assert!(msg.starts_with("vercel error: "));
        assert!(msg.strip_prefix("vercel error: ").unwrap().chars().count() <= 200);

        assert_eq!(
            parse_retry_after(Some("2.5")),
            Some(Duration::from_millis(2500))
        );
        assert_eq!(
            parse_retry_after(Some("Wed, 21 Oct 2015 07:28:00 GMT")),
            None
        );
        assert_eq!(parse_retry_after(Some("-1")), None);

        let e429 = VercelError::HttpStatus {
            status: 429,
            host: "ai-gateway.vercel.sh".into(),
            message: "slow down".into(),
            retry_after: Some(Duration::from_secs(12)),
        };
        assert_eq!(e429.blip_delay(), Some(BLIP_MAX_WAIT));
        assert!(e429.next_step().unwrap().contains("Wait a minute"));

        let e401 = VercelError::HttpStatus {
            status: 401,
            host: "ai-gateway.vercel.sh".into(),
            message: "unauthorized".into(),
            retry_after: None,
        };
        assert_eq!(e401.blip_delay(), None);
        assert!(e401.next_step().unwrap().contains("Settings > Models"));

        assert_eq!(extract_host("https://user:pw@[::1]:8443/v1?x=1"), "::1");
        assert_eq!(
            extract_host("https://ai-gateway.vercel.sh/v1/chat/completions"),
            "ai-gateway.vercel.sh"
        );
    }

    async fn spawn_mock_http_server(
        raw_response: String,
    ) -> (String, tokio::task::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 8192];
            let n = socket.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]).into_owned();
            socket.write_all(raw_response.as_bytes()).await.unwrap();
            socket.flush().await.unwrap();
            req
        });
        (format!("http://{addr}/v1"), handle)
    }

    #[tokio::test]
    async fn end_to_end_stream_text_and_tool_call() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"ok \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"click\",\"arguments\":\"{\\\"x\\\":5,\\\"y\\\":9}\"}}]}}]}\n\n",
            "data: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":4}}\n\n",
            "data: [DONE]\n\n"
        );
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let (base_url, server) = spawn_mock_http_server(response).await;
        let mut provider =
            VercelProvider::new("openai/gpt-4o", Some("vck_test1234567890".into()), base_url);
        let tools = [ToolSpec::new(
            "click",
            "Click",
            json!({ "type": "object", "properties": { "x": {}, "y": {} } }),
        )
        .with_property_order(["x", "y"])];

        let mut seen = Vec::new();
        let outcome = provider
            .stream(&[Message::user("go")], &[], &tools, 128, None, |d| {
                seen.push(d.to_string())
            })
            .await
            .unwrap();

        let req = server.await.unwrap();
        assert!(req.contains("POST /v1/chat/completions HTTP/1.1"));
        assert!(
            req.to_ascii_lowercase()
                .contains("authorization: bearer vck_test1234567890")
        );
        assert_eq!(seen, vec!["ok ", "\nclick 5 9\n"]);
        assert_eq!(outcome.text, "ok \nclick 5 9\n");
        assert_eq!(outcome.timing.input_tokens, Some(10));
        assert_eq!(outcome.timing.output_tokens, Some(4));
        assert_eq!(outcome.tool_calls[0].command_line, "click 5 9");
    }

    #[tokio::test]
    async fn end_to_end_404_adds_model_hint_and_empty_stream_errors() {
        let err_body = r#"{"error":{"message":"model not found"}}"#;
        let resp_404 = format!(
            "HTTP/1.1 404 Not Found\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
            err_body.len(),
            err_body
        );
        let (url_404, s404) = spawn_mock_http_server(resp_404).await;
        let mut p1 =
            VercelProvider::new("google/missing", Some("vck_test1234567890".into()), url_404);
        let err = p1
            .stream_collect(&[Message::user("hi")], &[], &[], 64, None)
            .await
            .unwrap_err();
        let _ = s404.await;
        assert_eq!(err.status(), Some(404));
        assert!(err.to_string().contains("vercel:google/missing"));

        let resp_empty = "HTTP/1.1 200 OK\r\ncontent-type: text/html; charset=utf-8\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_string();
        let (url_empty, sempty) = spawn_mock_http_server(resp_empty).await;
        let mut p2 = VercelProvider::new(
            "openai/gpt-4o",
            Some("vck_test1234567890".into()),
            url_empty,
        );
        let err2 = p2
            .stream_collect(&[Message::user("hi")], &[], &[], 64, None)
            .await
            .unwrap_err();
        let _ = sempty.await;
        assert!(matches!(
            err2,
            VercelError::NoStreamEvents { ref content_type, .. } if content_type == "text/html"
        ));
    }
}
