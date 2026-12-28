//! Pure-Rust Anthropic Messages API multimodal vision + computer-use SSE streaming adapter.
//!
//! Clean-room Rust implementation of Freefall's `providers/anthropic.py` and shared SSE/HTTP
//! transport semantics (`providers/_http.py`, `providers/base.py`):
//! - Claude 5+ automatic thinking-headroom budget calculation (`output_budget`).
//! - Multimodal vision payload builder (base64 image blocks prepended before the last user turn).
//! - Optional Anthropic computer-use tool definition + `anthropic-beta` header support.
//! - Incremental, zero-buffering SSE framing & multi-line JSON reassembly (`SseJsonParser`).
//! - Full Anthropic Messages SSE state machine (`AnthropicSseParser`) with token/timing tracking,
//!   truncation detection (`stop_reason == "max_tokens"`), API error propagation, and premature-EOF
//!   rejection.
//! - Credential-redacted HTTP error extraction, `Retry-After` / blip backoff classification,
//!   cooperative cancellation (`tokio::sync::watch`), TLS pre-warming, and background tail-drain
//!   (`SSE_DRAIN_MS`) to return warm keep-alive sockets to the connection pool.

use std::fmt;
use std::time::{Duration, Instant};

use base64::Engine;
use futures_util::StreamExt;
use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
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

/// Anthropic Messages API version header (`anthropic-version`).
pub const API_VERSION: &str = "2023-06-01";
/// Default Anthropic Messages API base URL.
pub const DEFAULT_BASE_URL: &str = "https://api.anthropic.com/v1";
/// Default visible output token budget when not explicitly specified.
pub const DEFAULT_MAX_TOKENS: u32 = 800;

/// Extra output-token headroom added for Claude 5+ models, which count internal thinking
/// against `max_tokens` and may think without being asked. Unused headroom costs nothing.
pub const THINKING_HEADROOM: u32 = 2048;
/// Upper bound on Claude 5 output tokens so automatic headroom never exceeds the server cap.
pub const MAX_OUTPUT_CAP: u32 = 128_000;

/// Anthropic beta header value for the 2025-01-24 computer-use tool schema.
pub const COMPUTER_USE_BETA_20250124: &str = "computer-use-2025-01-24";
/// Anthropic computer-use tool type identifier for the 2025-01-24 schema.
pub const COMPUTER_USE_TOOL_TYPE_20250124: &str = "computer_20250124";

/// Default User-Agent header sent on Anthropic HTTP requests.
pub const USER_AGENT: &str = "skystrike-freefall/0.4";

/// Default retry delay for transient HTTP/network blips.
pub const BLIP_WAIT: Duration = Duration::from_secs(1);
/// Maximum retry delay honored from a server `Retry-After` header.
pub const BLIP_MAX_WAIT: Duration = Duration::from_secs(5);

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const WARM_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_ERROR_BODY_CHARS: usize = 400;
const MAX_SSE_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Chat participant role in an Anthropic Messages conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    /// Returns the wire-format role string expected by the Anthropic Messages API.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

/// One plain-text chat message; visual frames travel separately in `Frame`.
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

    /// Returns a `data:<mime>;base64,...` URI for diagnostics or compatible adapters.
    pub fn data_url(&self) -> String {
        let b64_len = self.bytes.len().div_ceil(3) * 4;
        let mut url = String::with_capacity(5 + self.mime.len() + 8 + b64_len);
        url.push_str("data:");
        url.push_str(&self.mime);
        url.push_str(";base64,");
        base64::engine::general_purpose::STANDARD.encode_string(&self.bytes, &mut url);
        url
    }
}

/// Optional custom tool definition for Anthropic tool use.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

impl ToolSpec {
    /// Serializes this tool into the JSON object shape expected by Anthropic `tools`.
    pub fn to_anthropic_json(&self) -> Value {
        json!({
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        })
    }
}

/// Configuration for Anthropic's native computer-use tool (`computer_20250124`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputerUseToolSpec {
    pub display_width_px: u32,
    pub display_height_px: u32,
    pub display_number: Option<u32>,
    pub beta_header: String,
    pub tool_type: String,
}

impl ComputerUseToolSpec {
    /// Creates a `computer_20250124` computer-use tool specification for the given display geometry.
    pub fn new(display_width_px: u32, display_height_px: u32) -> Self {
        Self {
            display_width_px,
            display_height_px,
            display_number: None,
            beta_header: COMPUTER_USE_BETA_20250124.to_string(),
            tool_type: COMPUTER_USE_TOOL_TYPE_20250124.to_string(),
        }
    }

    /// Sets the optional X11/multi-monitor display index.
    pub fn with_display_number(mut self, display_number: u32) -> Self {
        self.display_number = Some(display_number);
        self
    }

    /// Serializes this specification into an Anthropic `tools` entry.
    pub fn to_anthropic_json(&self) -> Value {
        let mut obj = Map::with_capacity(4 + usize::from(self.display_number.is_some()));
        obj.insert("type".to_string(), Value::String(self.tool_type.clone()));
        obj.insert("name".to_string(), Value::String("computer".to_string()));
        obj.insert(
            "display_width_px".to_string(),
            Value::from(self.display_width_px),
        );
        obj.insert(
            "display_height_px".to_string(),
            Value::from(self.display_height_px),
        );
        if let Some(num) = self.display_number {
            obj.insert("display_number".to_string(), Value::from(num));
        }
        Value::Object(obj)
    }
}

/// Monotonic wall-clock marks and token/truncation telemetry for one streamed request.
#[derive(Debug, Clone)]
pub struct StreamTiming {
    pub request_start: Instant,
    pub headers_at: Option<Instant>,
    pub first_token_at: Option<Instant>,
    pub done_at: Option<Instant>,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub stop_reason: Option<String>,
    /// True when `delta.stop_reason == "max_tokens"` (the final command line may be cut).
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
            stop_reason: None,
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

    /// Records the moment `message_stop` arrived.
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

    /// Total wall-clock duration from request start to `message_stop`.
    pub fn total_duration(&self) -> Option<Duration> {
        self.done_at
            .map(|t| t.saturating_duration_since(self.request_start))
    }
}

/// Completed Anthropic tool-use block accumulated during a streamed turn.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolUseCall {
    pub id: String,
    pub name: String,
    pub input_json: String,
}

impl ToolUseCall {
    /// Parses the accumulated `input_json` buffer into a `serde_json::Value`.
    pub fn parsed_input(&self) -> Result<Value, serde_json::Error> {
        if self.input_json.trim().is_empty() {
            Ok(Value::Object(Map::new()))
        } else {
            serde_json::from_str(&self.input_json)
        }
    }
}

/// Structured event emitted by [`AnthropicSseParser`] as SSE frames arrive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnthropicStreamEvent {
    /// Non-empty assistant text delta (`content_block_delta` with `delta.type == "text_delta"`).
    TextDelta(String),
    /// Internal thinking delta (`thinking_delta`), ignored by plain-text command parsers.
    ThinkingDelta(String),
    /// Start of a `tool_use` content block (e.g. Anthropic computer-use action).
    ToolUseStart {
        index: usize,
        id: String,
        name: String,
    },
    /// Incremental JSON argument fragment (`input_json_delta`) for an active `tool_use` block.
    ToolInputDelta { index: usize, partial_json: String },
    /// End of a content block (`content_block_stop`).
    ContentBlockStop { index: usize },
    /// Final `message_stop` marker indicating a clean end of stream.
    MessageStop,
}

/// Final outcome of a completed Anthropic streaming request.
#[derive(Debug, Clone)]
pub struct StreamOutcome {
    pub text: String,
    pub timing: StreamTiming,
    pub tool_calls: Vec<ToolUseCall>,
}

/// Errors produced by the Anthropic streaming adapter and SSE parser.
#[derive(Debug, Error)]
pub enum AnthropicError {
    #[error("no Anthropic API key (set ANTHROPIC_API_KEY)")]
    MissingApiKey,

    #[error("invalid HTTP header value: {0}")]
    InvalidHeader(String),

    #[error("Anthropic stream cancelled by caller")]
    Cancelled,

    #[error("HTTP {status} from {host}: {message}")]
    HttpStatus {
        status: u16,
        host: String,
        message: String,
        retry_after: Option<Duration>,
    },

    #[error("Anthropic transport error: {0}")]
    Transport(String),

    #[error("{host} sent no stream events (reply type {content_type})")]
    NoStreamEvents { host: String, content_type: String },

    #[error("Anthropic sent an invalid content block delta: {0}")]
    InvalidDelta(String),

    #[error("Anthropic error: {error_type}")]
    ApiError {
        error_type: String,
        message: Option<String>,
    },

    #[error("Anthropic stream ended before message_stop")]
    PrematureEof,
}

impl AnthropicError {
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
                Some("Re-enter the key in Settings > Models (or check ANTHROPIC_API_KEY).")
            }
            Self::HttpStatus { status, .. } if matches!(*status, 401 | 403) => {
                Some("Re-enter the key in Settings > Models (or check ANTHROPIC_API_KEY).")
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

impl From<AnthropicError> for ProviderError {
    fn from(err: AnthropicError) -> Self {
        match err {
            AnthropicError::MissingApiKey | AnthropicError::InvalidHeader(_) => {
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

/// Parses the major Claude generation number from a model identifier using the exact
/// `claude-(?:[a-z]+-)?(\d+)` rule without requiring an external regex crate.
///
/// Examples:
/// - `"claude-haiku-5-5"` -> `Some(5)`
/// - `"claude-3-5-haiku-20241022"` -> `Some(3)`
/// - `"claude-sonnet-4-20250514"` -> `Some(4)`
/// - `"claude-next"` -> `None`
/// - `"other-model"` -> `None`
pub fn parse_claude_generation(model: &str) -> Option<u32> {
    let bytes = model.as_bytes();
    let needle = b"claude-";
    let mut start = 0;

    while let Some(rel) = model[start..].find("claude-") {
        let idx = start + rel + needle.len();
        let mut cursor = idx;

        // Optional `[a-z]+-` family segment (e.g. `haiku-`, `sonnet-`, `opus-`, `fable-`).
        let alpha_start = cursor;
        while cursor < bytes.len() && bytes[cursor].is_ascii_lowercase() {
            cursor += 1;
        }
        if cursor > alpha_start && cursor < bytes.len() && bytes[cursor] == b'-' {
            cursor += 1;
        } else {
            // Reset if we did not see `[a-z]+-`.
            cursor = idx;
        }

        let digit_start = cursor;
        while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
            cursor += 1;
        }
        if cursor > digit_start
            && let Ok(gen_num) = model[digit_start..cursor].parse::<u32>()
        {
            return Some(gen_num);
        }

        start = start + rel + 1;
    }

    None
}

/// Computes `max_tokens` for a reply of `max_tokens` visible tokens.
///
/// Claude 4 and older think only when asked, and non-Claude models behind a compatible server
/// may have lower output caps: both receive the caller's exact `max_tokens`.
/// Claude 5+ models (and unrecognized `claude*` names) receive [`THINKING_HEADROOM`] extra
/// tokens, capped at [`MAX_OUTPUT_CAP`] unless the caller already requested more.
pub fn output_budget(model: &str, max_tokens: u32) -> u32 {
    if !model.contains("claude") {
        return max_tokens;
    }
    if matches!(parse_claude_generation(model), Some(gen_num) if gen_num < 5) {
        return max_tokens;
    }
    max_tokens.max(
        max_tokens
            .saturating_add(THINKING_HEADROOM)
            .min(MAX_OUTPUT_CAP),
    )
}

/// Builds the Anthropic Messages API streaming JSON payload for plain text + vision frames.
///
/// - System messages are joined with `"\n\n"` into the top-level `"system"` field (omitted if empty).
/// - Non-system messages become `{"role": ..., "content": [{"type": "text", "text": ...}]}`.
/// - When `images` is non-empty, base64 image blocks are prepended *before* the text blocks
///   of the last `"user"` turn (creating a trailing `"user"` turn if needed), matching Anthropic's
///   multimodal vision guidance.
pub fn build_payload(
    model: &str,
    messages: &[Message],
    images: &[Frame],
    max_tokens: u32,
) -> Value {
    build_payload_with_options(model, messages, images, &[], None, max_tokens)
}

/// Builds the Anthropic Messages API streaming JSON payload with optional custom tools
/// and/or an Anthropic computer-use tool specification.
pub fn build_payload_with_options(
    model: &str,
    messages: &[Message],
    images: &[Frame],
    tools: &[ToolSpec],
    computer_use: Option<&ComputerUseToolSpec>,
    max_tokens: u32,
) -> Value {
    let mut system = String::new();
    let mut has_system = false;
    let mut convo: Vec<Value> =
        Vec::with_capacity(messages.len() + usize::from(!images.is_empty()));
    for m in messages {
        if m.role == Role::System {
            if has_system {
                system.push_str("\n\n");
            }
            system.push_str(&m.content);
            has_system = true;
            continue;
        }
        convo.push(json!({
            "role": m.role.as_str(),
            "content": [{ "type": "text", "text": m.content }],
        }));
    }

    if !images.is_empty() {
        let needs_user_turn = convo
            .last()
            .and_then(|msg| msg.get("role"))
            .and_then(Value::as_str)
            != Some("user");
        if needs_user_turn {
            convo.push(json!({
                "role": "user",
                "content": [],
            }));
        }

        let mut blocks: Vec<Value> = Vec::with_capacity(images.len() + 1);
        blocks.extend(images.iter().map(|f| {
            json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": f.mime,
                    "data": f.base64_data(),
                }
            })
        }));

        if let Some(last_content) = convo
            .last_mut()
            .and_then(|msg| msg.get_mut("content"))
            .and_then(Value::as_array_mut)
        {
            blocks.append(last_content);
            *last_content = blocks;
        }
    }

    let has_tools = !tools.is_empty() || computer_use.is_some();
    let mut payload =
        Map::with_capacity(4 + usize::from(!system.is_empty()) + usize::from(has_tools));
    payload.insert("model".to_string(), Value::String(model.to_string()));
    payload.insert(
        "max_tokens".to_string(),
        Value::from(output_budget(model, max_tokens)),
    );
    payload.insert("messages".to_string(), Value::Array(convo));
    payload.insert("stream".to_string(), Value::Bool(true));

    if !system.is_empty() {
        payload.insert("system".to_string(), Value::String(system));
    }

    if has_tools {
        let mut tool_defs: Vec<Value> =
            Vec::with_capacity(tools.len() + usize::from(computer_use.is_some()));
        tool_defs.extend(tools.iter().map(ToolSpec::to_anthropic_json));
        if let Some(cu) = computer_use {
            tool_defs.push(cu.to_anthropic_json());
        }
        payload.insert("tools".to_string(), Value::Array(tool_defs));
    }

    Value::Object(payload)
}

/// Extracts a concise, credential-scrubbed error message from an HTTP error response body.
///
/// Drops echoed account IDs and extra fields while preserving any server error code, and
/// redacts secret-like tokens *before* truncating to 400 characters so keys are never left
/// half-visible at the boundary.
pub fn safe_error_text(body: &[u8]) -> String {
    let decoded = String::from_utf8_lossy(body);
    let text = if let Ok(data) = serde_json::from_str::<Value>(&decoded) {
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
            let mut formatted = map
                .get("message")
                .or_else(|| map.get("type"))
                .or_else(|| map.get("status"))
                .map(json_scalar_to_string)
                .unwrap_or_else(|| err.to_string());
            let code = map.get("code").or_else(|| map.get("status"));
            if let Some(code_val) = code
                && matches!(code_val, Value::String(_) | Value::Number(_))
            {
                let code_str = json_scalar_to_string(code_val);
                if !code_str.is_empty() && !formatted.contains(&code_str) {
                    // Append code after message so `invalid_api_key: ...` doesn't trip key redaction.
                    formatted.push_str(" (");
                    formatted.push_str(&code_str);
                    formatted.push(')');
                }
            }
            formatted
        } else {
            json_scalar_to_string(err)
        }
    } else {
        decoded.into_owned()
    };

    let redacted = redact_provider_text(&text);
    redacted.chars().take(MAX_ERROR_BODY_CHARS).collect()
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

/// Builds the 404 model-not-found guidance hint matching Freefall's `_http.py`.
pub fn model_not_found_hint(model_spec: &str) -> String {
    let vendor = model_spec.split(':').next().unwrap_or(model_spec);
    format!(
        " Freefall asked this server for the model \"{model_spec}\", from the `provider` setting. \
         Pick a model the server has: in the app, Settings > Models; in ~/.config/freefall/config.toml, \
         provider = \"{vendor}:<model name>\"."
    )
}

/// Extracts the host portion of a URL for safe error messages without pulling in a URL crate.
fn url_host(url: &str) -> String {
    let after_scheme = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
    let authority = after_scheme.split('/').next().unwrap_or(after_scheme);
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

/// Incremental SSE `data:` JSON object parser handling chunked UTF-8 streams, `\r\n` / `\n`
/// line endings, comments, single-line events without blank separators, multi-line JSON
/// objects split across `data:` lines, and `data: [DONE]`.
#[derive(Debug, Default)]
pub struct SseJsonParser {
    line_buf: Vec<u8>,
    pending_data: Vec<String>,
    saw_data: bool,
    done: bool,
}

impl SseJsonParser {
    /// Creates a fresh SSE JSON parser.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if at least one non-empty `data:` line was observed.
    pub fn saw_data(&self) -> bool {
        self.saw_data
    }

    /// Returns `true` once `data: [DONE]` has been processed.
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Feeds a raw byte chunk from an HTTP response body, returning every complete JSON
    /// object decoded from this chunk.
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Vec<Value> {
        if self.done {
            return Vec::new();
        }
        let mut events = Vec::new();
        let mut start = 0;

        for (i, &b) in chunk.iter().enumerate() {
            if b == b'\n' {
                if self.line_buf.is_empty() {
                    let mut raw = &chunk[start..i];
                    if raw.len() > MAX_SSE_LINE_BYTES {
                        raw = &raw[..MAX_SSE_LINE_BYTES];
                    }
                    if raw.last() == Some(&b'\r') {
                        raw = &raw[..raw.len() - 1];
                    }
                    let line = String::from_utf8_lossy(raw);
                    self.process_line(&line, &mut events);
                } else {
                    self.append_line_slice(&chunk[start..i]);
                    let line = self.take_line();
                    self.process_line(&line, &mut events);
                }
                start = i + 1;
                if self.done {
                    return events;
                }
            }
        }

        if start < chunk.len() {
            self.append_line_slice(&chunk[start..]);
        }
        events
    }

    /// Flushes any trailing line and pending multi-line `data:` buffer at EOF.
    pub fn finish(&mut self) -> Vec<Value> {
        if self.done {
            return Vec::new();
        }
        let mut events = Vec::new();
        if !self.line_buf.is_empty() {
            let line = self.take_line();
            self.process_line(&line, &mut events);
        }
        if !self.done {
            self.flush_pending(&mut events);
        }
        events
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

    fn process_line(&mut self, line: &str, out: &mut Vec<Value>) {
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
            return;
        }

        if !self.pending_data.is_empty() {
            self.pending_data.push(data.to_string());
            return;
        }

        // Fast path: single-line JSON object (supports servers omitting blank-line separators).
        match serde_json::from_str::<Value>(data) {
            Ok(Value::Object(map)) => out.push(Value::Object(map)),
            Ok(_) => {}
            Err(err) if err.is_eof() => {
                // Only an incomplete JSON line can continue across subsequent `data:` lines.
                self.pending_data.push(data.to_string());
            }
            Err(_) => {
                // Malformed non-EOF line is discarded so it cannot hide the next complete object.
            }
        }
    }

    fn flush_pending(&mut self, out: &mut Vec<Value>) {
        if self.pending_data.is_empty() {
            return;
        }
        let raw = self.pending_data.join("\n");
        self.pending_data.clear();
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&raw) {
            out.push(Value::Object(map));
        }
    }
}

/// Stateful parser for the Anthropic Messages SSE event protocol.
#[derive(Debug)]
pub struct AnthropicSseParser {
    sse: SseJsonParser,
    timing: StreamTiming,
    finished: bool,
    active_tools: Vec<(usize, ToolUseCall)>,
    completed_tools: Vec<ToolUseCall>,
}

impl Default for AnthropicSseParser {
    fn default() -> Self {
        Self::new()
    }
}

impl AnthropicSseParser {
    /// Creates a new Anthropic SSE state machine with a fresh [`StreamTiming`].
    pub fn new() -> Self {
        Self {
            sse: SseJsonParser::new(),
            timing: StreamTiming::new(),
            finished: false,
            active_tools: Vec::new(),
            completed_tools: Vec::new(),
        }
    }

    /// Marks the time response headers were received.
    pub fn mark_headers(&mut self) {
        self.timing.mark_headers();
    }

    /// Returns a shared reference to the live [`StreamTiming`].
    pub fn timing(&self) -> &StreamTiming {
        &self.timing
    }

    /// Returns `true` once `message_stop` has been received.
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Feeds a chunk of SSE response bytes and returns all decoded Anthropic events.
    pub fn push_bytes(
        &mut self,
        chunk: &[u8],
    ) -> Result<Vec<AnthropicStreamEvent>, AnthropicError> {
        if self.finished {
            return Ok(Vec::new());
        }
        let json_events = self.sse.push_bytes(chunk);
        self.handle_json_events(json_events)
    }

    /// Finalizes the stream at EOF, validating that events arrived and `message_stop` was seen.
    pub fn finish(
        mut self,
        host: &str,
        content_type: &str,
    ) -> Result<(Vec<AnthropicStreamEvent>, StreamTiming, Vec<ToolUseCall>), AnthropicError> {
        let trailing = if self.finished {
            Vec::new()
        } else {
            let json_events = self.sse.finish();
            self.handle_json_events(json_events)?
        };

        if !self.finished {
            if !self.sse.saw_data() {
                let kind = content_type
                    .split(';')
                    .next()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("no content type");
                return Err(AnthropicError::NoStreamEvents {
                    host: host.to_string(),
                    content_type: kind.to_string(),
                });
            }
            return Err(AnthropicError::PrematureEof);
        }

        // Flush any unclosed tool_use blocks (defensive; normally closed by content_block_stop).
        for (_, call) in self.active_tools.drain(..) {
            self.completed_tools.push(call);
        }

        Ok((trailing, self.timing, self.completed_tools))
    }

    fn handle_json_events(
        &mut self,
        json_events: Vec<Value>,
    ) -> Result<Vec<AnthropicStreamEvent>, AnthropicError> {
        let mut out = Vec::with_capacity(json_events.len());
        for ev in json_events {
            if self.finished {
                break;
            }
            let Some(kind) = ev.get("type").and_then(Value::as_str) else {
                continue;
            };
            match kind {
                "content_block_start" => {
                    let index = ev.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    if let Some(block) = ev.get("content_block").and_then(Value::as_object)
                        && block.get("type").and_then(Value::as_str) == Some("tool_use")
                    {
                        let id = block
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        let name = block
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        self.active_tools.push((
                            index,
                            ToolUseCall {
                                id: id.clone(),
                                name: name.clone(),
                                input_json: String::new(),
                            },
                        ));
                        out.push(AnthropicStreamEvent::ToolUseStart { index, id, name });
                    }
                }
                "content_block_delta" => {
                    let delta = ev.get("delta").and_then(Value::as_object).ok_or_else(|| {
                        AnthropicError::InvalidDelta("missing delta object".into())
                    })?;
                    let delta_type = delta.get("type").and_then(Value::as_str).unwrap_or("");
                    match delta_type {
                        "text_delta" => {
                            let text =
                                delta.get("text").and_then(Value::as_str).ok_or_else(|| {
                                    AnthropicError::InvalidDelta(
                                        "text_delta missing string text".into(),
                                    )
                                })?;
                            if !text.is_empty() {
                                self.timing.mark_token();
                                out.push(AnthropicStreamEvent::TextDelta(text.to_string()));
                            }
                        }
                        "thinking_delta" => {
                            if let Some(thinking) = delta.get("thinking").and_then(Value::as_str)
                                && !thinking.is_empty()
                            {
                                out.push(AnthropicStreamEvent::ThinkingDelta(thinking.to_string()));
                            }
                        }
                        "input_json_delta" => {
                            let index =
                                ev.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                            if let Some(partial) = delta.get("partial_json").and_then(Value::as_str)
                            {
                                if let Some((_, call)) =
                                    self.active_tools.iter_mut().find(|(i, _)| *i == index)
                                {
                                    call.input_json.push_str(partial);
                                }
                                if !partial.is_empty() {
                                    out.push(AnthropicStreamEvent::ToolInputDelta {
                                        index,
                                        partial_json: partial.to_string(),
                                    });
                                }
                            }
                        }
                        _ => {
                            // e.g. `signature_delta` or future delta types are safely ignored.
                        }
                    }
                }
                "content_block_stop" => {
                    let index = ev.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    if let Some(pos) = self.active_tools.iter().position(|(i, _)| *i == index) {
                        let (_, call) = self.active_tools.remove(pos);
                        self.completed_tools.push(call);
                    }
                    out.push(AnthropicStreamEvent::ContentBlockStop { index });
                }
                "message_start" => {
                    if let Some(input_tokens) = ev
                        .get("message")
                        .and_then(|m| m.get("usage"))
                        .and_then(|u| u.get("input_tokens"))
                        .and_then(Value::as_u64)
                    {
                        self.timing.input_tokens = Some(input_tokens);
                    }
                }
                "message_delta" => {
                    if let Some(output_tokens) = ev
                        .get("usage")
                        .and_then(|u| u.get("output_tokens"))
                        .and_then(Value::as_u64)
                    {
                        self.timing.output_tokens = Some(output_tokens);
                    }
                    if let Some(stop_reason) = ev
                        .get("delta")
                        .and_then(|d| d.get("stop_reason"))
                        .and_then(Value::as_str)
                    {
                        self.timing.stop_reason = Some(stop_reason.to_string());
                        if stop_reason == "max_tokens" {
                            self.timing.truncated = true;
                        }
                    }
                }
                "error" => {
                    let err_obj = ev.get("error").and_then(Value::as_object);
                    let error_type = err_obj
                        .and_then(|e| e.get("type"))
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                        .to_string();
                    let message = err_obj
                        .and_then(|e| e.get("message"))
                        .and_then(Value::as_str)
                        .map(redact_provider_text);
                    return Err(AnthropicError::ApiError {
                        error_type,
                        message,
                    });
                }
                "message_stop" => {
                    self.timing.mark_done();
                    self.finished = true;
                    out.push(AnthropicStreamEvent::MessageStop);
                    break;
                }
                _ => {
                    // `ping` and forward-compatible event types are ignored.
                }
            }
        }
        Ok(out)
    }
}

/// Builds a keep-alive `reqwest::Client` matching Freefall's pooling, loopback proxy bypass,
/// redirect prohibition, and read-timeout rules.
pub fn build_http_client(base_url: &str) -> Result<reqwest::Client, AnthropicError> {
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
        .map_err(|e| AnthropicError::Transport(redact_provider_text(&e.to_string())))
}

/// Pure-Rust Anthropic Messages API streaming provider (multimodal vision + optional computer-use).
#[derive(Clone)]
pub struct AnthropicProvider {
    model: String,
    name: String,
    api_key: Option<String>,
    base_url: String,
    client: reqwest::Client,
    computer_use: Option<ComputerUseToolSpec>,
}

impl fmt::Debug for AnthropicProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnthropicProvider")
            .field("model", &self.model)
            .field("name", &self.name)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("base_url", &self.base_url)
            .field("computer_use", &self.computer_use)
            .finish()
    }
}

impl AnthropicProvider {
    /// Anthropic Messages API supports base64 image blocks.
    pub const SUPPORTS_IMAGES: bool = true;
    /// Anthropic Messages API does not accept raw audio input blocks.
    pub const SUPPORTS_AUDIO_IN: bool = false;

    /// Creates a new Anthropic provider with a pooled keep-alive `reqwest::Client`.
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
    ) -> Result<Self, AnthropicError> {
        let base_url = base_url.into();
        let client = build_http_client(&base_url)?;
        Ok(Self::with_client(model, api_key, base_url, client))
    }

    /// Creates a new Anthropic provider using a caller-supplied `reqwest::Client`.
    pub fn with_client(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
        client: reqwest::Client,
    ) -> Self {
        let model = model.into();
        let name = format!("anthropic:{model}");
        let cleaned_key = api_key
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty());
        Self {
            model,
            name,
            api_key: cleaned_key,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            client,
            computer_use: None,
        }
    }

    /// Attaches an Anthropic computer-use tool definition and `anthropic-beta` header to requests.
    pub fn with_computer_use(mut self, spec: ComputerUseToolSpec) -> Self {
        self.computer_use = Some(spec);
        self
    }

    /// Model identifier (e.g. `"claude-haiku-5-5"`).
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Provider-qualified model spec (e.g. `"anthropic:claude-haiku-5-5"`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Base URL without a trailing slash (e.g. `"https://api.anthropic.com/v1"`).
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

    /// Streams plain text deltas from `/messages` as soon as they arrive, invoking `on_delta`
    /// for every non-empty `text_delta` chunk.
    ///
    /// If `cancel` becomes `true` while streaming, the HTTP response is dropped immediately
    /// (closing the stream without draining) and `Err(AnthropicError::Cancelled)` is returned.
    pub async fn stream_text<F>(
        &self,
        messages: &[Message],
        images: &[Frame],
        tools: &[ToolSpec],
        max_tokens: u32,
        cancel: Option<watch::Receiver<bool>>,
        mut on_delta: F,
    ) -> Result<StreamOutcome, AnthropicError>
    where
        F: FnMut(&str),
    {
        self.stream_events(messages, images, tools, max_tokens, cancel, |ev| {
            if let AnthropicStreamEvent::TextDelta(text) = ev {
                on_delta(&text);
            }
        })
        .await
    }

    /// Streams full structured [`AnthropicStreamEvent`] values from `/messages`.
    pub async fn stream_events<F>(
        &self,
        messages: &[Message],
        images: &[Frame],
        tools: &[ToolSpec],
        max_tokens: u32,
        mut cancel: Option<watch::Receiver<bool>>,
        mut on_event: F,
    ) -> Result<StreamOutcome, AnthropicError>
    where
        F: FnMut(AnthropicStreamEvent),
    {
        let api_key = self
            .api_key
            .as_deref()
            .ok_or(AnthropicError::MissingApiKey)?;

        if is_cancelled(&cancel) {
            return Err(AnthropicError::Cancelled);
        }

        let headers = build_request_headers(api_key, self.computer_use.as_ref())?;
        let payload = build_payload_with_options(
            &self.model,
            messages,
            images,
            tools,
            self.computer_use.as_ref(),
            max_tokens,
        );
        let url = format!("{}/messages", self.base_url);
        let host = url_host(&url);

        let mut parser = AnthropicSseParser::new();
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
                    _ = wait_for_cancel(rx) => return Err(AnthropicError::Cancelled),
                    res = send_fut => res,
                }
            }
            None => send_fut.await,
        }
        .map_err(|e| AnthropicError::Transport(redact_provider_text(&e.to_string())))?;

        parser.mark_headers();
        let status = resp.status();
        let content_type = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();

        if status.as_u16() >= 400 {
            let retry_after = parse_retry_after(
                resp.headers()
                    .get("retry-after")
                    .and_then(|v| v.to_str().ok()),
            );
            let body = resp
                .bytes()
                .await
                .map_err(|e| AnthropicError::Transport(redact_provider_text(&e.to_string())))?;
            let mut message = safe_error_text(&body);
            if status.as_u16() == 404 {
                message.push_str(&model_not_found_hint(&self.name));
            }
            return Err(AnthropicError::HttpStatus {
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
                            // Drop body_stream immediately without draining so an Esc/cancel stops at once.
                            drop(body_stream);
                            return Err(AnthropicError::Cancelled);
                        }
                        item = body_stream.next() => item,
                    }
                }
                None => body_stream.next().await,
            };

            let Some(chunk_res) = next_chunk else {
                break;
            };
            let chunk = chunk_res
                .map_err(|e| AnthropicError::Transport(redact_provider_text(&e.to_string())))?;

            let events = parser.push_bytes(&chunk)?;
            for ev in events {
                if let AnthropicStreamEvent::TextDelta(ref text) = ev {
                    full_text.push_str(text);
                }
                let is_stop = matches!(ev, AnthropicStreamEvent::MessageStop);
                on_event(ev);
                if is_stop {
                    // Hand off any remaining chunked-encoding trailer to a bounded background drain
                    // so the warm keep-alive TLS socket returns to the pool without delaying the caller.
                    spawn_background_drain(body_stream);
                    let (_, timing, tool_calls) = parser.finish(&host, &content_type)?;
                    return Ok(StreamOutcome {
                        text: full_text,
                        timing,
                        tool_calls,
                    });
                }
            }
        }

        let (trailing, timing, tool_calls) = parser.finish(&host, &content_type)?;
        for ev in trailing {
            if let AnthropicStreamEvent::TextDelta(ref text) = ev {
                full_text.push_str(text);
            }
            on_event(ev);
        }

        Ok(StreamOutcome {
            text: full_text,
            timing,
            tool_calls,
        })
    }
}

fn build_request_headers(
    api_key: &str,
    computer_use: Option<&ComputerUseToolSpec>,
) -> Result<HeaderMap, AnthropicError> {
    let mut headers = HeaderMap::with_capacity(3 + usize::from(computer_use.is_some()));
    let mut key_val = HeaderValue::from_str(api_key)
        .map_err(|_| AnthropicError::InvalidHeader("x-api-key contains invalid bytes".into()))?;
    key_val.set_sensitive(true);
    headers.insert(HeaderName::from_static("x-api-key"), key_val);
    headers.insert(
        HeaderName::from_static("anthropic-version"),
        HeaderValue::from_static(API_VERSION),
    );
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));

    if let Some(cu) = computer_use {
        let beta_val = HeaderValue::from_str(&cu.beta_header).map_err(|_| {
            AnthropicError::InvalidHeader("anthropic-beta contains invalid bytes".into())
        })?;
        headers.insert(HeaderName::from_static("anthropic-beta"), beta_val);
    }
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
            while let Some(item) = stream.next().await {
                if item.is_err() {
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

    #[test]
    fn output_budget_matches_claude_generation_rules() {
        let cases = [
            ("claude-haiku-5-5", true),
            ("claude-haiku-5-5-20261001", true),
            ("claude-sonnet-5", true),
            ("claude-opus-5-6", true),
            ("claude-fable-5-2", true),
            ("claude-next", true),
            ("claude-haiku-4-5-20251001", false),
            ("claude-sonnet-4-20250514", false),
            ("claude-opus-4-8", false),
            ("claude-3-5-haiku-20241022", false),
            ("other-model", false),
        ];

        for (model, expects_headroom) in cases {
            let expected = 600
                + if expects_headroom {
                    THINKING_HEADROOM
                } else {
                    0
                };
            assert_eq!(
                output_budget(model, 600),
                expected,
                "model {model} should have budget {expected}"
            );
        }
    }

    #[test]
    fn output_budget_respects_cap_and_caller_override() {
        assert_eq!(output_budget("claude-opus-5-6", 127_000), MAX_OUTPUT_CAP);
        assert_eq!(output_budget("claude-opus-5-6", 200_000), 200_000);
    }

    #[test]
    fn build_payload_places_images_before_last_user_text_and_joins_system() {
        let msgs = vec![
            Message::system("rule one"),
            Message::system("rule two"),
            Message::user("click the button"),
        ];
        let frame = Frame::jpeg(b"jpg-bytes".to_vec(), 1280, 720, 1.5);
        let payload = build_payload("claude-haiku-5-5", &msgs, std::slice::from_ref(&frame), 600);

        assert_eq!(payload["model"], "claude-haiku-5-5");
        assert_eq!(payload["max_tokens"], 600 + THINKING_HEADROOM);
        assert_eq!(payload["stream"], true);
        assert_eq!(payload["system"], "rule one\n\nrule two");

        let content = payload["messages"][0]["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["type"], "image");
        assert_eq!(content[0]["source"]["type"], "base64");
        assert_eq!(content[0]["source"]["media_type"], "image/jpeg");
        assert_eq!(content[0]["source"]["data"], frame.base64_data());
        assert_eq!(content[1]["type"], "text");
        assert_eq!(content[1]["text"], "click the button");
    }

    #[test]
    fn build_payload_synthesizes_user_turn_when_last_message_is_assistant() {
        let msgs = vec![Message::assistant("ready")];
        let frame = Frame::jpeg(b"img".to_vec(), 100, 100, 0.0);
        let payload = build_payload("claude-sonnet-4-20250514", &msgs, &[frame], 500);

        assert_eq!(payload["max_tokens"], 500);
        assert!(payload.get("system").is_none());
        let messages = payload["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1]["role"], "user");
        assert_eq!(messages[1]["content"][0]["type"], "image");
    }

    #[test]
    fn build_payload_with_computer_use_and_tools() {
        let msgs = vec![Message::user("open settings")];
        let tool = ToolSpec {
            name: "ping".into(),
            description: "health check".into(),
            input_schema: json!({"type": "object", "properties": {}}),
        };
        let cu = ComputerUseToolSpec::new(1920, 1080).with_display_number(1);
        let payload =
            build_payload_with_options("claude-sonnet-5", &msgs, &[], &[tool], Some(&cu), 800);

        let tools = payload["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0]["name"], "ping");
        assert_eq!(tools[1]["type"], COMPUTER_USE_TOOL_TYPE_20250124);
        assert_eq!(tools[1]["name"], "computer");
        assert_eq!(tools[1]["display_width_px"], 1920);
        assert_eq!(tools[1]["display_height_px"], 1080);
        assert_eq!(tools[1]["display_number"], 1);
    }

    #[test]
    fn sse_parser_handles_multiline_comments_done_and_bad_lines() {
        let mut parser = SseJsonParser::new();
        let stream = concat!(
            "event: message\r\n",
            "data: {\"type\": \"content_block_delta\",\r\n",
            ": keepalive\r\n",
            "data: \"delta\": {\"type\": \"text_delta\", \"text\": \"hello\"}}\r\n\r\n",
            "data: not-json\n",
            "data: {\"type\": \"content_block_delta\", \"delta\": {\"type\": \"text_delta\", \"text\": \" world\"}}\n",
            "data: [DONE]\r\n\r\n",
            "data: {\"type\": \"content_block_delta\", \"delta\": {\"type\": \"text_delta\", \"text\": \"ignored\"}}\r\n\r\n"
        );
        // Feed 7 bytes at a time to exercise arbitrary chunk boundaries.
        let mut events = Vec::new();
        for chunk in stream.as_bytes().chunks(7) {
            events.extend(parser.push_bytes(chunk));
        }
        events.extend(parser.finish());

        assert!(parser.saw_data());
        assert!(parser.is_done());
        assert_eq!(events.len(), 2);
        assert_eq!(events[0]["delta"]["text"], "hello");
        assert_eq!(events[1]["delta"]["text"], " world");
    }

    #[test]
    fn sse_parser_discards_incomplete_on_blank_line_and_keeps_eof_object() {
        let mut parser = SseJsonParser::new();
        let body = "data: {\"broken\":\n\ndata: {\"type\":\ndata: \"message_stop\"}";
        let mut events = parser.push_bytes(body.as_bytes());
        events.extend(parser.finish());
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["type"], "message_stop");
    }

    #[test]
    fn anthropic_parser_tracks_thinking_usage_truncation_and_tools() {
        let events = vec![
            json!({"type": "message_start", "message": {"usage": {"input_tokens": 1800}}}),
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm"}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}}),
            json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "click 640 300\n"}}),
            json!({"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "computer"}}),
            json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"action\":"}}),
            json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "\"screenshot\"}"}}),
            json!({"type": "content_block_stop", "index": 2}),
            json!({"type": "message_delta", "delta": {"stop_reason": "max_tokens"}, "usage": {"output_tokens": 2050}}),
            json!({"type": "message_stop"}),
        ];
        let body: String = events
            .iter()
            .map(|e| format!("data: {}\n\n", serde_json::to_string(e).unwrap()))
            .collect();

        let mut parser = AnthropicSseParser::new();
        let mut emitted = parser.push_bytes(body.as_bytes()).unwrap();
        let (trailing, timing, tools) = parser
            .finish("api.anthropic.com", "text/event-stream")
            .unwrap();
        emitted.extend(trailing);

        let text: String = emitted
            .iter()
            .filter_map(|e| match e {
                AnthropicStreamEvent::TextDelta(t) => Some(t.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "click 640 300\n");
        assert_eq!(timing.input_tokens, Some(1800));
        assert_eq!(timing.output_tokens, Some(2050));
        assert_eq!(timing.stop_reason.as_deref(), Some("max_tokens"));
        assert!(timing.truncated);
        assert!(timing.first_token_at.is_some());
        assert!(timing.done_at.is_some());
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].id, "toolu_1");
        assert_eq!(tools[0].name, "computer");
        assert_eq!(
            tools[0].parsed_input().unwrap(),
            json!({"action": "screenshot"})
        );
    }

    #[test]
    fn anthropic_parser_rejects_comments_only_premature_eof_and_api_errors() {
        let mut p1 = AnthropicSseParser::new();
        p1.push_bytes(b": keepalive\n\n").unwrap();
        let err = p1.finish("example.invalid", "text/event-stream; charset=utf-8");
        assert!(matches!(err, Err(AnthropicError::NoStreamEvents { .. })));

        let mut p2 = AnthropicSseParser::new();
        p2.push_bytes(b"data: {\"type\": \"content_block_delta\", \"delta\": {\"type\": \"text_delta\", \"text\": \"hi\"}}\n\n")
            .unwrap();
        let err = p2.finish("example.invalid", "text/event-stream");
        assert!(matches!(err, Err(AnthropicError::PrematureEof)));

        let mut p3 = AnthropicSseParser::new();
        let err = p3.push_bytes(
            b"data: {\"type\": \"error\", \"error\": {\"type\": \"overloaded_error\", \"message\": \"busy\"}}\n\n",
        );
        assert!(matches!(
            err,
            Err(AnthropicError::ApiError { ref error_type, .. }) if error_type == "overloaded_error"
        ));

        let mut p4 = AnthropicSseParser::new();
        let err = p4.push_bytes(
            b"data: {\"type\": \"content_block_delta\", \"delta\": \"not-an-object\"}\n\n",
        );
        assert!(matches!(err, Err(AnthropicError::InvalidDelta(_))));
    }

    #[test]
    fn safe_error_text_redacts_secrets_and_preserves_code() {
        let raw = br#"{"error":{"type":"authentication_error","message":"invalid key sk-ant-api03-secretvalue1234567890","code":"invalid_api_key"}}"#;
        let sanitized = safe_error_text(raw);
        assert!(!sanitized.contains("sk-ant-api03-secretvalue"));
        assert!(sanitized.contains("(invalid_api_key)"));
    }

    #[test]
    fn retry_after_and_blip_delay_rules() {
        assert_eq!(
            parse_retry_after(Some("2.5")),
            Some(Duration::from_millis(2500))
        );
        assert_eq!(parse_retry_after(Some("-1")), None);
        assert_eq!(
            parse_retry_after(Some("Wed, 21 Oct 2026 07:28:00 GMT")),
            None
        );

        let err_429 = AnthropicError::HttpStatus {
            status: 429,
            host: "api.anthropic.com".into(),
            message: "rate limited".into(),
            retry_after: Some(Duration::from_secs(30)),
        };
        assert_eq!(err_429.blip_delay(), Some(BLIP_MAX_WAIT));

        let err_401 = AnthropicError::HttpStatus {
            status: 401,
            host: "api.anthropic.com".into(),
            message: "unauthorized".into(),
            retry_after: None,
        };
        assert_eq!(err_401.blip_delay(), None);
        assert!(err_401.next_step().unwrap().contains("Re-enter"));
    }

    #[test]
    fn debug_impl_redacts_api_key() {
        let provider = AnthropicProvider::new(
            "claude-haiku-5-5",
            Some("sk-ant-super-secret".into()),
            DEFAULT_BASE_URL,
        )
        .unwrap();
        let dbg = format!("{provider:?}");
        assert!(!dbg.contains("sk-ant-super-secret"));
        assert!(dbg.contains("[REDACTED]"));
    }

    async fn spawn_mock_http_server(response: String) -> (String, tokio::task::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 64 * 1024];
            let n = socket.read(&mut buf).await.unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).into_owned();
            let _ = socket.write_all(response.as_bytes()).await;
            let _ = socket.shutdown().await;
            req
        });
        (format!("http://{addr}"), handle)
    }

    #[tokio::test]
    async fn end_to_end_stream_text_over_loopback_http() {
        let sse_body = concat!(
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":12}}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"click 1 \"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"2\\n\"}}\n\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":4}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n"
        );
        let http_resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            sse_body.len(),
            sse_body
        );
        let (base_url, req_handle) = spawn_mock_http_server(http_resp).await;

        let provider =
            AnthropicProvider::new("claude-haiku-5-5", Some("test-key".into()), base_url).unwrap();
        let msgs = vec![Message::system("sys"), Message::user("do it")];
        let frames = vec![Frame::jpeg(b"jpg".to_vec(), 4, 2, 0.0)];

        let mut chunks = Vec::new();
        let outcome = provider
            .stream_text(&msgs, &frames, &[], 50, None, |delta| {
                chunks.push(delta.to_string());
            })
            .await
            .unwrap();

        assert_eq!(chunks, vec!["click 1 ", "2\n"]);
        assert_eq!(outcome.text, "click 1 2\n");
        assert_eq!(outcome.timing.input_tokens, Some(12));
        assert_eq!(outcome.timing.output_tokens, Some(4));
        assert!(!outcome.timing.truncated);
        assert!(outcome.timing.headers_at.is_some());
        assert!(outcome.timing.first_token_at.is_some());
        assert!(outcome.timing.done_at.is_some());

        let raw_req = req_handle.await.unwrap();
        assert!(raw_req.starts_with("POST /messages HTTP/1.1"));
        assert!(raw_req.to_ascii_lowercase().contains("x-api-key: test-key"));
        assert!(
            raw_req
                .to_ascii_lowercase()
                .contains("anthropic-version: 2023-06-01")
        );
    }

    #[tokio::test]
    async fn end_to_end_404_includes_model_not_found_hint_and_missing_key_fails_fast() {
        let missing = AnthropicProvider::new("claude-haiku-5-5", None, DEFAULT_BASE_URL).unwrap();
        let err = missing
            .stream_text(&[Message::user("hi")], &[], &[], 50, None, |_| {})
            .await
            .unwrap_err();
        assert!(matches!(err, AnthropicError::MissingApiKey));

        let err_body = r#"{"error":{"type":"not_found_error","message":"model not found"}}"#;
        let http_resp = format!(
            "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            err_body.len(),
            err_body
        );
        let (base_url, _) = spawn_mock_http_server(http_resp).await;
        let provider =
            AnthropicProvider::new("claude-missing", Some("test-key".into()), base_url).unwrap();
        let err = provider
            .stream_text(&[Message::user("hi")], &[], &[], 50, None, |_| {})
            .await
            .unwrap_err();
        match err {
            AnthropicError::HttpStatus {
                status, message, ..
            } => {
                assert_eq!(status, 404);
                assert!(message.contains("anthropic:claude-missing"));
            }
            other => panic!("expected HttpStatus 404, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn end_to_end_cancellation_aborts_stream_immediately() {
        let (tx, rx) = watch::channel(true);
        let _keep = tx;
        let provider = AnthropicProvider::new(
            "claude-haiku-5-5",
            Some("test-key".into()),
            DEFAULT_BASE_URL,
        )
        .unwrap();
        let err = provider
            .stream_text(&[Message::user("hi")], &[], &[], 50, Some(rx), |_| {})
            .await
            .unwrap_err();
        assert!(matches!(err, AnthropicError::Cancelled));
    }
}
