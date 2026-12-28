//! Pure-Rust Google Gemini `streamGenerateContent` (SSE) multimodal HTTP streaming adapter.
//!
//! Clean-room Rust implementation of Freefall's `providers/gemini.py` and shared HTTP/SSE/timing
//! semantics (`providers/_http.py`, `providers/base.py`):
//! - Model-family default thinking configuration (`default_thinking`) across Gemini 2.x Flash
//!   (`thinkingBudget: 0`), Gemini 3.x Flash (`thinkingLevel: minimal`, or `low` on 3.8+),
//!   Gemini 4+ (`thinkingLevel: low`, omitted for `live`/`image`/`tts`/`embedding`/`decision`),
//!   and Pro/other defaults.
//! - Automatic thinking-token output headroom (`output_budget`) capped at `MAX_OUTPUT_CAP`
//!   whenever a model may think, and zero headroom when thinking is off or minimal.
//! - Multimodal payload builder (`build_payload`) placing `inline_data` frames before the last
//!   `user` turn, joining `system` messages into `systemInstruction`, and mapping `assistant`
//!   roles to Gemini's `"model"` role.
//! - Incremental, zero-buffering SSE JSON framing (`SseJsonParser`) and Gemini SSE event
//!   state machine (`GeminiSseParser`) filtering `thought: true` parts, tracking `usageMetadata`
//!   and `finishReason == "MAX_TOKENS"` truncation, and scrubbing inline stream errors via
//!   `crate::ff_redact::redact_provider_text` before cutting at `ERROR_TEXT_LIMIT`.
//! - Single-shot HTTP 400 thinking-rejection fallback (`is_thinking_rejection`,
//!   `drop_thinking_for_retry`) that reuses encoded frames for the retry and persists
//!   `thinking = None` once a non-blank fallback reply succeeds.
//! - Credential-redacted HTTP error extraction, `Retry-After` / blip backoff classification,
//!   cooperative cancellation (`tokio::sync::watch`), TLS pre-warming, and bounded background
//!   tail-drain (`SSE_DRAIN_MS`) for keep-alive socket reuse.

use std::borrow::Cow;
use std::fmt;
use std::sync::{Arc, Mutex};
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
use crate::ff_redact::redact_provider_text;

/// Canonical Freefall vendor identifier for Gemini.
pub const VENDOR: &str = "gemini";
/// Primary environment variable holding the Gemini API key.
pub const API_KEY_ENV: &str = "GEMINI_API_KEY";
/// Default Gemini Generative Language REST base URL.
pub const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
/// Default visible output token budget when not explicitly specified.
pub const DEFAULT_MAX_TOKENS: u32 = 800;
/// Default sampling temperature sent in `generationConfig.temperature`.
pub const DEFAULT_TEMPERATURE: f64 = 0.2;
/// Coordinate space used by Gemini planner models (`0..=1000` normalized grid).
pub const COORDINATE_SPACE: &str = "norm1000";
/// Normalized grid resolution used by [`COORDINATE_SPACE`].
pub const COORDINATE_GRID: u32 = 1000;

/// Maximum length (in Unicode scalar values) of scrubbed provider error messages.
/// Scrubbing always runs *before* cutting so secrets are never left half-visible.
pub const ERROR_TEXT_LIMIT: usize = 400;

/// Extra output-token headroom granted when a model may emit thinking tokens.
///
/// Gemini counts thinking tokens against `maxOutputTokens`; unused headroom costs nothing.
pub const THINKING_HEADROOM: u32 = 2048;

/// Lowest output cap among current Gemini models (`gemini-4-argon` and `gemini-4-carbon`),
/// used to cap automatic thinking headroom without reducing an explicit larger caller budget.
pub const MAX_OUTPUT_CAP: u32 = 32768;

/// Default User-Agent header sent on Gemini HTTP requests.
pub const USER_AGENT: &str = "skystrike-freefall/0.4";

/// Default retry delay for transient HTTP/network blips.
pub const BLIP_WAIT: Duration = Duration::from_secs(1);
/// Maximum retry delay honored from a server `Retry-After` header.
pub const BLIP_MAX_WAIT: Duration = Duration::from_secs(5);

/// Google's generic message when a field value is refused without naming which one.
/// Because `thinkingConfig` is the only model-specific field sent, this is treated as a
/// thinking rejection on HTTP 400.
const GENERIC_INVALID_ARGUMENT: &str = "request contains an invalid argument";
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const WARM_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_SSE_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Chat participant role in a Gemini planner conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    /// Returns the Gemini `contents[].role` wire string (`"model"` for assistant, `"user"` otherwise).
    pub const fn as_gemini_role(self) -> &'static str {
        match self {
            Self::Assistant => "model",
            Self::System | Self::User => "user",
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

    /// Returns a `data:<mime>;base64,...` URI for diagnostics or compatible adapters.
    pub fn data_url(&self) -> String {
        let encoded_len = self.bytes.len().div_ceil(3).saturating_mul(4);
        let mut out = String::with_capacity(13 + self.mime.len() + encoded_len);
        out.push_str("data:");
        out.push_str(&self.mime);
        out.push_str(";base64,");
        base64::engine::general_purpose::STANDARD.encode_string(&self.bytes, &mut out);
        out
    }
}

/// Optional tool specification accepted by the provider streaming signature.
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
    /// Creates a new tool specification.
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }
}

/// Gemini `generationConfig.thinkingConfig` payload representation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThinkingConfig {
    /// `{"thinkingLevel": "<level>"}` (Gemini 3.x Flash / 3.8+ / 4.x).
    Level(String),
    /// `{"thinkingBudget": <tokens>}` (Gemini 2.x Flash).
    Budget(u32),
    /// Forward-compatible custom key/value map serialized directly as `thinkingConfig`.
    Custom(Map<String, Value>),
}

impl ThinkingConfig {
    /// Constructs a `thinkingLevel` configuration (e.g. `"minimal"` or `"low"`).
    pub fn level(level: impl Into<String>) -> Self {
        Self::Level(level.into())
    }

    /// Constructs a `thinkingBudget` configuration (e.g. `0`).
    pub fn budget(tokens: u32) -> Self {
        Self::Budget(tokens)
    }

    /// Returns `true` when this configuration explicitly disables thinking (`thinkingBudget == 0`)
    /// or sets it to `"minimal"` (`thinkingLevel == "minimal"`).
    pub fn is_zero_or_minimal(&self) -> bool {
        match self {
            Self::Level(level) => level == "minimal",
            Self::Budget(budget) => *budget == 0,
            Self::Custom(map) => {
                map.get("thinkingBudget").and_then(Value::as_u64) == Some(0)
                    || map.get("thinkingLevel").and_then(Value::as_str) == Some("minimal")
            }
        }
    }

    /// Returns `true` if a custom config map is empty and should be omitted like Python's falsy `{}`.
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Custom(map) if map.is_empty())
    }

    /// Serializes this configuration into the JSON object expected at `generationConfig.thinkingConfig`.
    pub fn to_json(&self) -> Value {
        match self {
            Self::Level(level) => json!({ "thinkingLevel": level }),
            Self::Budget(budget) => json!({ "thinkingBudget": budget }),
            Self::Custom(map) => Value::Object(map.clone()),
        }
    }
}

/// Initial thinking configuration mode passed to [`GeminiProvider`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ThinkingMode {
    /// Choose the lowest-latency setting from the model name via [`default_thinking`].
    #[default]
    Auto,
    /// Omit `thinkingConfig` completely (let the model use its own default).
    None,
    /// Send an explicit [`ThinkingConfig`].
    Explicit(ThinkingConfig),
}

impl ThinkingMode {
    /// Resolves this mode into the concrete `Option<ThinkingConfig>` for `model`.
    pub fn resolve(self, model: &str) -> Option<ThinkingConfig> {
        match self {
            Self::Auto => default_thinking(model),
            Self::None => None,
            Self::Explicit(cfg) if cfg.is_empty() => None,
            Self::Explicit(cfg) => Some(cfg),
        }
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
    pub thoughts_tokens: Option<u64>,
    pub finish_reason: Option<String>,
    pub block_reason: Option<String>,
    /// True when any candidate reported `finishReason == "MAX_TOKENS"`.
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
            thoughts_tokens: None,
            finish_reason: None,
            block_reason: None,
            truncated: false,
        }
    }

    /// Records the moment response headers arrived (transport setup complete).
    pub fn mark_headers(&mut self) {
        if self.headers_at.is_none() {
            self.headers_at = Some(Instant::now());
        }
    }

    /// Records the moment the first non-empty visible text delta arrived.
    pub fn mark_token(&mut self) {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
    }

    /// Records the moment the stream finished cleanly.
    pub fn mark_done(&mut self) {
        self.done_at = Some(Instant::now());
    }

    /// Time from request start to response headers.
    pub fn ttfb(&self) -> Option<Duration> {
        self.headers_at
            .map(|t| t.saturating_duration_since(self.request_start))
    }

    /// Time from request start to the first non-empty visible text delta.
    pub fn ttft(&self) -> Option<Duration> {
        self.first_token_at
            .map(|t| t.saturating_duration_since(self.request_start))
    }

    /// Total wall-clock duration from request start to stream completion.
    pub fn total_duration(&self) -> Option<Duration> {
        self.done_at
            .map(|t| t.saturating_duration_since(self.request_start))
    }
}

/// Structured event emitted by [`GeminiSseParser`] as SSE frames arrive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GeminiStreamEvent {
    /// Visible assistant text delta (`part.text` where `part.thought` is not `true`).
    TextDelta(String),
    /// Internal thinking delta (`part.text` where `part.thought == true`).
    ThoughtDelta(String),
    /// Server-reported finish reason for a candidate (e.g. `"STOP"`, `"MAX_TOKENS"`).
    FinishReason(String),
    /// Server-reported prompt block reason from `promptFeedback.blockReason`.
    PromptBlocked(String),
}

/// Final outcome of a completed Gemini streaming request.
#[derive(Debug, Clone)]
pub struct StreamOutcome {
    pub text: String,
    pub timing: StreamTiming,
    /// `true` when the initial request was rejected with a thinking-config HTTP 400
    /// and succeeded on the automatic single-shot retry without `thinkingConfig`.
    pub retried_without_thinking: bool,
}

/// Errors produced by the Gemini HTTP SSE adapter and parser.
#[derive(Debug, Error)]
pub enum GeminiError {
    #[error("no Gemini API key (set GEMINI_API_KEY)")]
    MissingApiKey,

    #[error("invalid HTTP header value: {0}")]
    InvalidHeader(String),

    #[error("Gemini stream cancelled by caller")]
    Cancelled,

    #[error("HTTP {status} from {host}: {message}")]
    HttpStatus {
        status: u16,
        host: String,
        message: String,
        retry_after: Option<Duration>,
    },

    #[error("Gemini transport error: {0}")]
    Transport(String),

    #[error("{host} sent no stream events (reply type {content_type})")]
    NoStreamEvents { host: String, content_type: String },

    #[error("Gemini error: {message}")]
    StreamError { message: String },
}

impl GeminiError {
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

    /// Returns `true` when this error is an HTTP 400 rejecting the `thinkingConfig` setting.
    pub fn is_thinking_rejection(&self) -> bool {
        is_thinking_rejection(self)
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
                Some("Re-enter the key in Settings > Models (or check GEMINI_API_KEY).")
            }
            Self::HttpStatus { status, .. } if matches!(*status, 401 | 403) => {
                Some("Re-enter the key in Settings > Models (or check GEMINI_API_KEY).")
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

impl From<GeminiError> for ProviderError {
    fn from(err: GeminiError) -> Self {
        match err {
            GeminiError::MissingApiKey | GeminiError::InvalidHeader(_) => {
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

/// Parses the `(major, minor)` version pair from a Gemini model name matching
/// `gemini-(\d+)(?:\.(\d+))?` without requiring an external regex crate.
///
/// Examples:
/// - `"gemini-2.5-flash"` -> `Some((2, 5))`
/// - `"gemini-3.8-flash"` -> `Some((3, 8))`
/// - `"gemini-4-carbon"` -> `Some((4, 0))`
/// - `"gemini-robotics-er-2-preview"` -> `None`
pub fn parse_gemini_version(model: &str) -> Option<(u32, u32)> {
    let bytes = model.as_bytes();
    let needle = "gemini-";
    let mut start = 0;

    while let Some(rel) = model[start..].find(needle) {
        let major_start = start + rel + needle.len();
        let mut cursor = major_start;
        while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
            cursor += 1;
        }
        if cursor > major_start
            && let Ok(major) = model[major_start..cursor].parse::<u32>()
        {
            let mut minor = 0;
            if cursor < bytes.len() && bytes[cursor] == b'.' {
                let minor_start = cursor + 1;
                let mut minor_end = minor_start;
                while minor_end < bytes.len() && bytes[minor_end].is_ascii_digit() {
                    minor_end += 1;
                }
                if minor_end > minor_start
                    && let Ok(parsed_minor) = model[minor_start..minor_end].parse::<u32>()
                {
                    minor = parsed_minor;
                }
            }
            return Some((major, minor));
        }
        start = start + rel + 1;
    }

    None
}

/// Lowest-latency `thinkingConfig` for a control loop.
///
/// - Gemini 4+ models: `thinkingLevel: "low"`, except specialized `live`, `image`, `tts`,
///   `embedding`, and `decision` models which keep defaults (`None`).
/// - Non-Flash Gemini 2/3 models (Pro, robotics, etc.): keep defaults (`None`).
/// - Gemini 2.x Flash (and unrecognized `*flash*` names): `thinkingBudget: 0`.
/// - Gemini 3.8+ Flash: `thinkingLevel: "low"`.
/// - Other Gemini 3.x Flash: `thinkingLevel: "minimal"`.
pub fn default_thinking(model: &str) -> Option<ThinkingConfig> {
    let (major, minor) = parse_gemini_version(model).unwrap_or((2, 0));
    if major >= 4 {
        if ["live", "image", "tts", "embedding", "decision"]
            .iter()
            .any(|tag| model.contains(tag))
        {
            return None;
        }
        return Some(ThinkingConfig::level("low"));
    }
    if !model.contains("flash") {
        return None;
    }
    if major < 3 {
        return Some(ThinkingConfig::budget(0));
    }
    if major == 3 && minor >= 8 {
        return Some(ThinkingConfig::level("low"));
    }
    Some(ThinkingConfig::level("minimal"))
}

/// Computes `generationConfig.maxOutputTokens` for a turn of `max_tokens` visible tokens.
///
/// No headroom is added when thinking is explicitly off (`thinkingBudget == 0`) or minimal
/// (`thinkingLevel == "minimal"`). Otherwise the model may emit thinking tokens (at the
/// requested level or its own default), so [`THINKING_HEADROOM`] is added up to
/// [`MAX_OUTPUT_CAP`] without ever lowering an explicit caller budget above the cap.
pub fn output_budget(max_tokens: u32, thinking: Option<&ThinkingConfig>) -> u32 {
    if thinking.is_some_and(ThinkingConfig::is_zero_or_minimal) {
        return max_tokens;
    }
    max_tokens.max(
        max_tokens
            .saturating_add(THINKING_HEADROOM)
            .min(MAX_OUTPUT_CAP),
    )
}

/// Formats `STATUS: message` for an error object Gemini sends inside a stream (or Live session),
/// scrubbed of API keys/tokens and cut to [`ERROR_TEXT_LIMIT`] characters.
pub fn stream_error_text(err: &Value) -> String {
    stream_error_text_with_secrets(err, &[])
}

/// Like [`stream_error_text`], also scrubbing any caller-supplied secret strings before truncation.
pub fn stream_error_text_with_secrets(err: &Value, extra_secrets: &[&str]) -> String {
    let text = match err {
        Value::Object(map) => {
            let status = truthy_json_string(map.get("status"))
                .or_else(|| truthy_json_string(map.get("code")))
                .unwrap_or_else(|| "unknown".to_string());
            let message = truthy_json_string(map.get("message"))
                .map(|s| s.trim().to_string())
                .unwrap_or_default();
            if !message.is_empty() && !message.contains(&status) {
                format!("{status}: {message}")
            } else if !message.is_empty() {
                message
            } else {
                status
            }
        }
        other => json_scalar_to_string(other),
    };
    let scrubbed = redact_provider_text(&text, extra_secrets);
    truncate_chars(scrubbed, ERROR_TEXT_LIMIT)
}

fn truncate_chars(mut s: String, limit: usize) -> String {
    if let Some((idx, _)) = s.char_indices().nth(limit) {
        s.truncate(idx);
    }
    s
}

/// Returns `true` when an error is an HTTP 400 rejecting the thinking setting: its message
/// mentions thinking (`thinkingLevel`, `thinkingBudget`, `thinking_config`, ...) or ends with
/// Google's generic invalid-argument message (`"request contains an invalid argument"`).
///
/// Bad keys, unsupported regions, invalid MIME types, or non-400 errors return `false`.
pub fn is_thinking_rejection(err: &GeminiError) -> bool {
    is_thinking_rejection_text(&err.to_string())
}

/// Text-level equivalent of [`is_thinking_rejection`], matching `freefall.providers.gemini.is_thinking_rejection`.
pub fn is_thinking_rejection_text(text: &str) -> bool {
    if !text.contains("HTTP 400") {
        return false;
    }
    let stripped = strip_trailing_paren_suffix(text);
    if stripped
        .as_bytes()
        .windows(5)
        .any(|w| w.eq_ignore_ascii_case(b"think"))
    {
        return true;
    }
    let tail = stripped.trim_end().trim_end_matches('.');
    let needle = GENERIC_INVALID_ARGUMENT.as_bytes();
    tail.len() >= needle.len()
        && tail.as_bytes()[tail.len() - needle.len()..].eq_ignore_ascii_case(needle)
}

fn strip_trailing_paren_suffix(s: &str) -> &str {
    let trimmed = s.trim_end();
    if let Some(without_close) = trimmed.strip_suffix(')')
        && let Some(open_idx) = without_close.rfind('(')
    {
        let inside = &without_close[open_idx + 1..];
        if !inside.contains('(') && !inside.contains(')') {
            return without_close[..open_idx].trim_end();
        }
    }
    trimmed
}

/// Drops `generationConfig.thinkingConfig` from `payload` for a single-shot HTTP 400 retry,
/// reusing the already-encoded image frames for the turn.
///
/// Returns `true` only when `err` is an actual HTTP 400 response (`HTTP 400 from ...`) AND
/// `thinkingConfig` was present and removed.
pub fn drop_thinking_for_retry(payload: &mut Value, err: &GeminiError) -> bool {
    if !matches!(err, GeminiError::HttpStatus { status: 400, .. }) {
        return false;
    }
    payload
        .get_mut("generationConfig")
        .and_then(Value::as_object_mut)
        .and_then(|gen_cfg| gen_cfg.remove("thinkingConfig"))
        .is_some()
}

/// Builds the Gemini `streamGenerateContent` JSON request payload.
///
/// - System messages are joined with `"\n\n"` into `systemInstruction.parts[0].text` (omitted if empty).
/// - Non-system messages are converted into `contents` with `assistant` mapped to `"model"` and
///   `user` mapped to `"user"`.
/// - When `images` is non-empty, `inline_data` (`mime_type` + base64 `data`) parts are prepended
///   before the text parts of the final `"user"` turn, appending a new `"user"` turn if needed.
/// - `generationConfig` contains `maxOutputTokens` (via [`output_budget`]), `temperature: 0.2`,
///   and `thinkingConfig` when `thinking` is `Some` and non-empty.
pub fn build_payload(
    messages: &[Message],
    images: &[Frame],
    max_tokens: u32,
    thinking: Option<&ThinkingConfig>,
) -> Value {
    let mut system = String::new();
    let mut has_system = false;
    let mut contents: Vec<Value> =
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
        contents.push(json!({
            "role": m.role.as_gemini_role(),
            "parts": [{ "text": m.content }],
        }));
    }

    if !images.is_empty() {
        let needs_user_turn = contents
            .last()
            .and_then(|msg| msg.get("role"))
            .and_then(Value::as_str)
            != Some("user");
        if needs_user_turn {
            contents.push(json!({
                "role": "user",
                "parts": [],
            }));
        }

        if let Some(last_parts) = contents
            .last_mut()
            .and_then(|msg| msg.get_mut("parts"))
            .and_then(Value::as_array_mut)
        {
            let mut image_parts = Vec::with_capacity(images.len() + last_parts.len());
            for f in images {
                image_parts.push(json!({
                    "inline_data": {
                        "mime_type": f.mime,
                        "data": f.base64_data(),
                    }
                }));
            }
            image_parts.append(last_parts);
            *last_parts = image_parts;
        }
    }

    let effective_thinking = thinking.filter(|t| !t.is_empty());
    let mut gen_cfg = Map::new();
    gen_cfg.insert(
        "maxOutputTokens".to_string(),
        Value::from(output_budget(max_tokens, effective_thinking)),
    );
    gen_cfg.insert("temperature".to_string(), json!(DEFAULT_TEMPERATURE));
    if let Some(t) = effective_thinking {
        gen_cfg.insert("thinkingConfig".to_string(), t.to_json());
    }

    let mut payload = Map::new();
    payload.insert("contents".to_string(), Value::Array(contents));
    payload.insert("generationConfig".to_string(), Value::Object(gen_cfg));
    if !system.is_empty() {
        payload.insert(
            "systemInstruction".to_string(),
            json!({ "parts": [{ "text": system }] }),
        );
    }

    Value::Object(payload)
}

/// Extracts a concise, credential-scrubbed error message from an HTTP error response body.
///
/// Drops echoed account IDs and extra fields while preserving any error code, and scrubs
/// secrets via [`redact_provider_text`] *before* truncating to [`ERROR_TEXT_LIMIT`] characters.
pub fn safe_error_text(body: &[u8]) -> String {
    safe_error_text_with_secrets(body, &[])
}

/// Like [`safe_error_text`], also scrubbing any caller-supplied secret strings before truncation.
pub fn safe_error_text_with_secrets(body: &[u8], extra_secrets: &[&str]) -> String {
    let mut text = String::from_utf8_lossy(body);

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
            let primary = truthy_json_string(map.get("message"))
                .or_else(|| truthy_json_string(map.get("type")))
                .or_else(|| truthy_json_string(map.get("status")))
                .unwrap_or_else(|| err.to_string());
            let mut formatted = primary;
            let code = map
                .get("code")
                .filter(|v| is_truthy_json(v))
                .or_else(|| map.get("status").filter(|v| is_truthy_json(v)));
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
            text = Cow::Owned(formatted);
        } else {
            text = Cow::Owned(json_scalar_to_string(err));
        }
    }

    let scrubbed = redact_provider_text(&text, extra_secrets);
    truncate_chars(scrubbed, ERROR_TEXT_LIMIT)
}

fn is_truthy_json(v: &Value) -> bool {
    match v {
        Value::Null | Value::Bool(false) => false,
        Value::Bool(true) => true,
        Value::Number(n) => {
            !(n.as_i64() == Some(0) || n.as_u64() == Some(0) || n.as_f64() == Some(0.0))
        }
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(m) => !m.is_empty(),
    }
}

fn truthy_json_string(v: Option<&Value>) -> Option<String> {
    match v? {
        Value::Null | Value::Bool(false) => None,
        Value::Bool(true) => Some("True".to_string()),
        Value::Number(n) => {
            if n.as_i64() == Some(0) || n.as_u64() == Some(0) || n.as_f64() == Some(0.0) {
                None
            } else {
                Some(n.to_string())
            }
        }
        Value::String(s) => {
            if s.is_empty() {
                None
            } else {
                Some(s.clone())
            }
        }
        Value::Array(a) if a.is_empty() => None,
        Value::Object(m) if m.is_empty() => None,
        other => Some(other.to_string()),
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
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or(after_scheme);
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
/// line endings, SSE comments, single-line events without blank separators, multi-line JSON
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
                let slice = &chunk[start..i];
                if self.line_buf.is_empty() {
                    let capped = &slice[..slice.len().min(MAX_SSE_LINE_BYTES)];
                    let trimmed = capped.strip_suffix(b"\r").unwrap_or(capped);
                    let line = String::from_utf8_lossy(trimmed);
                    process_sse_line(
                        &mut self.pending_data,
                        &mut self.saw_data,
                        &mut self.done,
                        &line,
                        &mut events,
                    );
                } else {
                    self.append_line_slice(slice);
                    if self.line_buf.last() == Some(&b'\r') {
                        self.line_buf.pop();
                    }
                    let line = String::from_utf8_lossy(&self.line_buf);
                    process_sse_line(
                        &mut self.pending_data,
                        &mut self.saw_data,
                        &mut self.done,
                        &line,
                        &mut events,
                    );
                    self.line_buf.clear();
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
            if self.line_buf.last() == Some(&b'\r') {
                self.line_buf.pop();
            }
            let line = String::from_utf8_lossy(&self.line_buf);
            process_sse_line(
                &mut self.pending_data,
                &mut self.saw_data,
                &mut self.done,
                &line,
                &mut events,
            );
            self.line_buf.clear();
        }
        if !self.done {
            flush_pending_sse_data(&mut self.pending_data, &mut events);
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
}

fn process_sse_line(
    pending_data: &mut Vec<String>,
    saw_data: &mut bool,
    done: &mut bool,
    line: &str,
    out: &mut Vec<Value>,
) {
    if line.is_empty() {
        flush_pending_sse_data(pending_data, out);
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
        flush_pending_sse_data(pending_data, out);
        *done = true;
        return;
    }

    if !pending_data.is_empty() {
        pending_data.push(data.to_string());
        return;
    }

    // Fast path: single-line JSON object (supports servers omitting blank-line separators).
    match serde_json::from_str::<Value>(data) {
        Ok(Value::Object(map)) => out.push(Value::Object(map)),
        Ok(_) => {}
        Err(err) if err.is_eof() => {
            // Only an incomplete JSON line can continue across subsequent `data:` lines.
            pending_data.push(data.to_string());
        }
        Err(_) => {
            // Malformed non-EOF line is discarded so it cannot hide the next complete object.
        }
    }
}

fn flush_pending_sse_data(pending_data: &mut Vec<String>, out: &mut Vec<Value>) {
    if pending_data.is_empty() {
        return;
    }
    let raw = pending_data.join("\n");
    pending_data.clear();
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&raw) {
        out.push(Value::Object(map));
    }
}

/// Stateful parser for Google Gemini `streamGenerateContent?alt=sse` event streams.
#[derive(Debug)]
pub struct GeminiSseParser {
    sse: SseJsonParser,
    timing: StreamTiming,
    extra_secrets: Vec<String>,
}

impl Default for GeminiSseParser {
    fn default() -> Self {
        Self::new()
    }
}

impl GeminiSseParser {
    /// Creates a new Gemini SSE parser with a fresh [`StreamTiming`].
    pub fn new() -> Self {
        Self {
            sse: SseJsonParser::new(),
            timing: StreamTiming::new(),
            extra_secrets: Vec::new(),
        }
    }

    /// Creates a new Gemini SSE parser that also scrubs `extra_secrets` from inline stream errors.
    pub fn with_secrets(extra_secrets: Vec<String>) -> Self {
        Self {
            sse: SseJsonParser::new(),
            timing: StreamTiming::new(),
            extra_secrets,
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

    /// Returns `true` once `data: [DONE]` has been seen.
    pub fn is_done(&self) -> bool {
        self.sse.is_done()
    }

    /// Feeds a raw byte chunk from the SSE response stream and returns all decoded Gemini events.
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Result<Vec<GeminiStreamEvent>, GeminiError> {
        let json_events = self.sse.push_bytes(chunk);
        self.handle_json_events(json_events)
    }

    /// Finalizes the stream at EOF, validating that at least one SSE `data:` event arrived.
    ///
    /// Note that valid JSON SSE events containing no visible text (e.g. `promptFeedback` safety
    /// blocks, thought-only replies, or empty candidates) succeed cleanly with empty text, matching
    /// Freefall's contract where the planner loop handles empty replies without retrying.
    pub fn finish(
        mut self,
        host: &str,
        content_type: &str,
    ) -> Result<(Vec<GeminiStreamEvent>, StreamTiming), GeminiError> {
        let trailing = {
            let json_events = self.sse.finish();
            self.handle_json_events(json_events)?
        };

        if !self.sse.saw_data() {
            let kind = content_type
                .split(';')
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("no content type");
            return Err(GeminiError::NoStreamEvents {
                host: host.to_string(),
                content_type: kind.to_string(),
            });
        }

        self.timing.mark_done();
        Ok((trailing, self.timing))
    }

    fn handle_json_events(
        &mut self,
        json_events: Vec<Value>,
    ) -> Result<Vec<GeminiStreamEvent>, GeminiError> {
        let mut out = Vec::with_capacity(json_events.len());

        for mut ev in json_events {
            if let Some(err_val) = ev.get("error") {
                let secret_refs: Vec<&str> =
                    self.extra_secrets.iter().map(String::as_str).collect();
                return Err(GeminiError::StreamError {
                    message: stream_error_text_with_secrets(err_val, &secret_refs),
                });
            }

            let Some(ev_map) = ev.as_object_mut() else {
                continue;
            };

            if let Some(Value::String(block_reason)) = ev_map
                .get_mut("promptFeedback")
                .and_then(Value::as_object_mut)
                .and_then(|pf| pf.remove("blockReason"))
                && !block_reason.is_empty()
            {
                self.timing.block_reason = Some(block_reason.clone());
                out.push(GeminiStreamEvent::PromptBlocked(block_reason));
            }

            if let Some(Value::Array(candidates)) = ev_map.remove("candidates") {
                for mut cand in candidates {
                    let Some(cand_map) = cand.as_object_mut() else {
                        continue;
                    };
                    if let Some(Value::Array(parts)) = cand_map
                        .get_mut("content")
                        .and_then(Value::as_object_mut)
                        .and_then(|c| c.remove("parts"))
                    {
                        for mut part in parts {
                            let Some(part_map) = part.as_object_mut() else {
                                continue;
                            };
                            let is_thought = part_map
                                .get("thought")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            if let Some(Value::String(text)) = part_map.remove("text")
                                && !text.is_empty()
                            {
                                if is_thought {
                                    out.push(GeminiStreamEvent::ThoughtDelta(text));
                                } else {
                                    self.timing.mark_token();
                                    out.push(GeminiStreamEvent::TextDelta(text));
                                }
                            }
                        }
                    }

                    if let Some(Value::String(finish_reason)) = cand_map.remove("finishReason")
                        && !finish_reason.is_empty()
                    {
                        if finish_reason == "MAX_TOKENS" {
                            self.timing.truncated = true;
                        }
                        self.timing.finish_reason = Some(finish_reason.clone());
                        out.push(GeminiStreamEvent::FinishReason(finish_reason));
                    }
                }
            }

            if let Some(usage) = ev_map.get("usageMetadata").and_then(Value::as_object) {
                if let Some(prompt_tokens) = usage.get("promptTokenCount").and_then(Value::as_u64) {
                    self.timing.input_tokens = Some(prompt_tokens);
                }
                if let Some(cand_tokens) = usage.get("candidatesTokenCount").and_then(Value::as_u64)
                {
                    self.timing.output_tokens = Some(cand_tokens);
                }
                if let Some(thought_tokens) =
                    usage.get("thoughtsTokenCount").and_then(Value::as_u64)
                {
                    self.timing.thoughts_tokens = Some(thought_tokens);
                }
            }
        }

        Ok(out)
    }
}

/// Builds a keep-alive `reqwest::Client` matching Freefall's pooling, loopback proxy bypass,
/// redirect prohibition, and read-timeout rules.
pub fn build_http_client(base_url: &str) -> Result<reqwest::Client, GeminiError> {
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
        .map_err(|e| GeminiError::Transport(redact_provider_text(&e.to_string(), &[])))
}

/// Pure-Rust Google Gemini `streamGenerateContent` (SSE) streaming provider.
#[derive(Clone)]
pub struct GeminiProvider {
    model: String,
    name: String,
    api_key: Option<String>,
    base_url: String,
    thinking: Arc<Mutex<Option<ThinkingConfig>>>,
    client: reqwest::Client,
}

impl fmt::Debug for GeminiProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeminiProvider")
            .field("model", &self.model)
            .field("name", &self.name)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("base_url", &self.base_url)
            .field("thinking", &self.thinking())
            .finish()
    }
}

impl GeminiProvider {
    /// Gemini `streamGenerateContent` supports inline base64 image parts.
    pub const SUPPORTS_IMAGES: bool = true;
    /// Gemini `streamGenerateContent` supports inline audio parts (MVP streams text only).
    pub const SUPPORTS_AUDIO_IN: bool = true;
    /// Gemini writes points on a 0..=1000 normalized grid regardless of prompt phrasing.
    pub const COORDINATE_SPACE: &'static str = COORDINATE_SPACE;

    /// Creates a new Gemini provider with [`ThinkingMode::Auto`] and a pooled keep-alive client.
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
    ) -> Result<Self, GeminiError> {
        Self::with_thinking(model, api_key, base_url, ThinkingMode::Auto)
    }

    /// Creates a new Gemini provider with an explicit [`ThinkingMode`] and a pooled keep-alive client.
    pub fn with_thinking(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
        thinking: ThinkingMode,
    ) -> Result<Self, GeminiError> {
        let base_url = base_url.into();
        let client = build_http_client(&base_url)?;
        Ok(Self::with_client(
            model, api_key, base_url, thinking, client,
        ))
    }

    /// Creates a new Gemini provider using a caller-supplied `reqwest::Client`.
    pub fn with_client(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
        thinking: ThinkingMode,
        client: reqwest::Client,
    ) -> Self {
        let raw_model = model.into();
        let model = raw_model
            .strip_prefix("models/")
            .unwrap_or(&raw_model)
            .to_string();
        let name = format!("gemini:{model}");
        let cleaned_key = api_key
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty());
        let resolved_thinking = thinking.resolve(&model);
        Self {
            model,
            name,
            api_key: cleaned_key,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            thinking: Arc::new(Mutex::new(resolved_thinking)),
            client,
        }
    }

    /// Normalized model identifier with any leading `"models/"` stripped.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Provider-qualified model spec (e.g. `"gemini:gemini-3.1-flash-lite"`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Base URL without a trailing slash (e.g. `"https://generativelanguage.googleapis.com/v1beta"`).
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Coordinate space emitted by Gemini models (`"norm1000"`).
    pub const fn coordinate_space(&self) -> &'static str {
        Self::COORDINATE_SPACE
    }

    /// Current active `thinkingConfig` (automatically cleared to `None` after a confirmed
    /// HTTP 400 thinking-rejection fallback).
    pub fn thinking(&self) -> Option<ThinkingConfig> {
        self.thinking
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Overrides the active `thinkingConfig` for subsequent turns.
    pub fn set_thinking(&self, thinking: Option<ThinkingConfig>) {
        let mut guard = self.thinking.lock().unwrap_or_else(|e| e.into_inner());
        *guard = thinking.filter(|t| !t.is_empty());
    }

    /// Full `streamGenerateContent?alt=sse` endpoint URL (never contains the API key).
    pub fn stream_url(&self) -> String {
        format!(
            "{}/models/{}:streamGenerateContent?alt=sse",
            self.base_url, self.model
        )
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

    /// Streams visible plain-text deltas as soon as they arrive, invoking `on_delta` for every
    /// non-empty, non-thought text part.
    ///
    /// If the first request returns an HTTP 400 rejecting `thinkingConfig`, drops `thinkingConfig`
    /// once and retries with the same encoded frames. If the retry yields non-blank text, clears
    /// `self.thinking()` to `None` for subsequent turns.
    pub async fn stream_text<F>(
        &self,
        messages: &[Message],
        images: &[Frame],
        tools: &[ToolSpec],
        max_tokens: u32,
        cancel: Option<watch::Receiver<bool>>,
        mut on_delta: F,
    ) -> Result<StreamOutcome, GeminiError>
    where
        F: FnMut(&str),
    {
        self.stream_events(messages, images, tools, max_tokens, cancel, |ev| {
            if let GeminiStreamEvent::TextDelta(text) = ev {
                on_delta(&text);
            }
        })
        .await
    }

    /// Streams structured [`GeminiStreamEvent`] values from `streamGenerateContent?alt=sse`.
    pub async fn stream_events<F>(
        &self,
        messages: &[Message],
        images: &[Frame],
        _tools: &[ToolSpec],
        max_tokens: u32,
        mut cancel: Option<watch::Receiver<bool>>,
        mut on_event: F,
    ) -> Result<StreamOutcome, GeminiError>
    where
        F: FnMut(GeminiStreamEvent),
    {
        let api_key = self.api_key.as_deref().ok_or(GeminiError::MissingApiKey)?;
        let secrets = [api_key];

        if is_cancelled(&cancel) {
            return Err(GeminiError::Cancelled);
        }

        let headers = build_request_headers(api_key)?;
        let url = self.stream_url();
        let host = url_host(&url);
        let initial_thinking = self.thinking();
        let mut payload = build_payload(messages, images, max_tokens, initial_thinking.as_ref());
        let mut retried = false;

        loop {
            if is_cancelled(&cancel) {
                return Err(GeminiError::Cancelled);
            }

            let mut parser = GeminiSseParser::with_secrets(vec![api_key.to_string()]);
            let mut yielded = false;
            let mut full_text = String::new();

            let send_fut = self
                .client
                .post(&url)
                .headers(headers.clone())
                .json(&payload)
                .send();

            let resp = match &mut cancel {
                Some(rx) => {
                    tokio::select! {
                        biased;
                        _ = wait_for_cancel(rx) => return Err(GeminiError::Cancelled),
                        res = send_fut => res,
                    }
                }
                None => send_fut.await,
            }
            .map_err(|e| GeminiError::Transport(redact_provider_text(&e.to_string(), &secrets)))?;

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
                let body_fut = resp.bytes();
                let body = match &mut cancel {
                    Some(rx) => {
                        tokio::select! {
                            biased;
                            _ = wait_for_cancel(rx) => return Err(GeminiError::Cancelled),
                            res = body_fut => res,
                        }
                    }
                    None => body_fut.await,
                }
                .map_err(|e| {
                    GeminiError::Transport(redact_provider_text(&e.to_string(), &secrets))
                })?;

                let mut message = safe_error_text_with_secrets(&body, &secrets);
                if status.as_u16() == 404 {
                    message.push_str(&model_not_found_hint(&self.name));
                }
                let err = GeminiError::HttpStatus {
                    status: status.as_u16(),
                    host: host.clone(),
                    message,
                    retry_after,
                };
                if !yielded
                    && !retried
                    && is_thinking_rejection(&err)
                    && drop_thinking_for_retry(&mut payload, &err)
                {
                    retried = true;
                    continue;
                }
                return Err(err);
            }

            let mut body_stream = resp.bytes_stream();

            loop {
                let next_chunk = match &mut cancel {
                    Some(rx) => {
                        tokio::select! {
                            biased;
                            _ = wait_for_cancel(rx) => {
                                // Drop body_stream immediately without draining so Esc/cancel stops at once.
                                drop(body_stream);
                                return Err(GeminiError::Cancelled);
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
                    GeminiError::Transport(redact_provider_text(&e.to_string(), &secrets))
                })?;

                let events = parser.push_bytes(&chunk)?;
                for ev in events {
                    if let GeminiStreamEvent::TextDelta(ref text) = ev {
                        // Any output rules out retrying the first request; only a non-blank
                        // reply confirms the fallback without thinkingConfig.
                        if !yielded {
                            yielded = !retried || !text.chars().all(char::is_whitespace);
                        }
                        full_text.push_str(text);
                    }
                    on_event(ev);
                }

                if parser.is_done() {
                    spawn_background_drain(body_stream);
                    break;
                }
            }

            let (trailing, timing) = parser.finish(&host, &content_type)?;
            for ev in trailing {
                if let GeminiStreamEvent::TextDelta(ref text) = ev {
                    if !yielded {
                        yielded = !retried || !text.chars().all(char::is_whitespace);
                    }
                    full_text.push_str(text);
                }
                on_event(ev);
            }

            // Only persist the fallback when the retry produced a non-blank visible reply.
            if retried && yielded {
                self.set_thinking(None);
            }

            return Ok(StreamOutcome {
                text: full_text,
                timing,
                retried_without_thinking: retried,
            });
        }
    }
}

/// Factory helper matching Freefall's `gemini.create(model, config)`.
///
/// Defaults `base_url` to [`DEFAULT_BASE_URL`] when `None` or blank.
pub fn create(
    model: impl Into<String>,
    api_key: Option<String>,
    base_url: Option<&str>,
) -> Result<GeminiProvider, GeminiError> {
    let url = base_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_BASE_URL);
    GeminiProvider::new(model, api_key, url)
}

fn build_request_headers(api_key: &str) -> Result<HeaderMap, GeminiError> {
    let mut headers = HeaderMap::new();
    let mut key_val = HeaderValue::from_str(api_key)
        .map_err(|_| GeminiError::InvalidHeader("x-goog-api-key contains invalid bytes".into()))?;
    key_val.set_sensitive(true);
    headers.insert(HeaderName::from_static("x-goog-api-key"), key_val);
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

    const TEST_KEY: &str = "AIzaFAKEfakeFAKEfakeFAKEfakeFAKEfake1234";

    fn sample_frame() -> Frame {
        Frame::jpeg(vec![0xff, 0xd8, 0xff, 0xd9], 1280, 800, 1.0)
    }

    fn sse_body(events: &[Value]) -> String {
        let mut body = String::new();
        for ev in events {
            body.push_str("data: ");
            body.push_str(&serde_json::to_string(ev).unwrap());
            body.push_str("\r\n\r\n");
        }
        body
    }

    fn http_response(status: &str, content_type: &str, extra_headers: &str, body: &str) -> String {
        format!(
            "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\n{extra_headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    #[derive(Debug, Clone)]
    struct RecordedRequest {
        request_line: String,
        headers: String,
        body: Value,
    }

    async fn spawn_mock_server(
        responses: Vec<String>,
    ) -> (String, Arc<Mutex<Vec<RecordedRequest>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_bg = Arc::clone(&recorded);

        tokio::spawn(async move {
            let mut idx = 0usize;
            while idx < responses.len() {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut header_end = None;
                let mut content_length = 0usize;

                loop {
                    let n = socket.read(&mut tmp).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none()
                        && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        header_end = Some(pos + 4);
                        let hdr_text = String::from_utf8_lossy(&buf[..pos]);
                        for line in hdr_text.lines() {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("content-length")
                            {
                                content_length = v.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                    if let Some(end) = header_end
                        && buf.len() >= end + content_length
                    {
                        break;
                    }
                }

                let end = header_end.unwrap_or(buf.len());
                let head = String::from_utf8_lossy(&buf[..end]).into_owned();
                let request_line = head.lines().next().unwrap_or("").to_string();
                let body_bytes = &buf[end..buf.len().min(end + content_length)];
                let body = serde_json::from_slice(body_bytes).unwrap_or(Value::Null);

                recorded_bg.lock().unwrap().push(RecordedRequest {
                    request_line,
                    headers: head,
                    body,
                });

                let resp = &responses[idx];
                let _ = socket.write_all(resp.as_bytes()).await;
                let _ = socket.shutdown().await;
                idx += 1;
            }
        });

        (format!("http://127.0.0.1:{}/v1beta", addr.port()), recorded)
    }

    #[test]
    fn default_thinking_matches_gemini_model_matrix() {
        assert_eq!(
            default_thinking("gemini-2.5-flash"),
            Some(ThinkingConfig::budget(0))
        );
        assert_eq!(
            default_thinking("gemini-2.0-flash-exp"),
            Some(ThinkingConfig::budget(0))
        );
        assert_eq!(default_thinking("gemini-2.5-pro"), None);
        assert_eq!(
            default_thinking("gemini-3.1-flash-lite"),
            Some(ThinkingConfig::level("minimal"))
        );
        assert_eq!(
            default_thinking("gemini-3.5-flash-lite"),
            Some(ThinkingConfig::level("minimal"))
        );
        assert_eq!(
            default_thinking("gemini-3.8-flash"),
            Some(ThinkingConfig::level("low"))
        );
        assert_eq!(
            default_thinking("gemini-3.10-flash"),
            Some(ThinkingConfig::level("low"))
        );
        assert_eq!(default_thinking("gemini-3.5-pro"), None);
        assert_eq!(
            default_thinking("gemini-4-carbon"),
            Some(ThinkingConfig::level("low"))
        );
        assert_eq!(
            default_thinking("gemini-4-hydrogen"),
            Some(ThinkingConfig::level("low"))
        );
        for specialized in [
            "gemini-4-live",
            "gemini-4-image",
            "gemini-4-tts",
            "gemini-4-embedding",
            "gemini-4-decision",
        ] {
            assert_eq!(
                default_thinking(specialized),
                None,
                "specialized Gemini 4 model {specialized} should keep default thinking"
            );
        }
        assert_eq!(default_thinking("gemini-robotics-er-2-preview"), None);
    }

    #[test]
    fn output_budget_matches_thinking_headroom_and_cap_rules() {
        for model in ["gemini-4-carbon", "gemini-4-hydrogen", "gemini-3.8-flash"] {
            let thinking = default_thinking(model);
            assert_eq!(thinking, Some(ThinkingConfig::level("low")));
            assert_eq!(
                output_budget(600, thinking.as_ref()),
                600 + THINKING_HEADROOM
            );
        }
        // No thinking config: model may think at its own default -> gets headroom.
        assert_eq!(
            output_budget(
                600,
                default_thinking("gemini-robotics-er-2-preview").as_ref()
            ),
            600 + THINKING_HEADROOM
        );
        // Minimal or zero-budget thinking gets no headroom.
        for model in [
            "gemini-3.1-flash-lite",
            "gemini-3.5-flash-lite",
            "gemini-2.5-flash",
        ] {
            let thinking = default_thinking(model);
            assert_eq!(output_budget(600, thinking.as_ref()), 600);
        }
        // Capped at MAX_OUTPUT_CAP, never lowered below an explicit caller max_tokens.
        assert_eq!(
            output_budget(MAX_OUTPUT_CAP - 10, Some(&ThinkingConfig::level("low"))),
            MAX_OUTPUT_CAP
        );
        assert_eq!(
            output_budget(MAX_OUTPUT_CAP + 100, None),
            MAX_OUTPUT_CAP + 100
        );
    }

    #[test]
    fn build_payload_formats_system_roles_images_and_generation_config() {
        let messages = vec![
            Message::system("Rule 1"),
            Message::system("Rule 2"),
            Message::user("first"),
            Message::assistant("click 1 2"),
            Message::user("second"),
        ];
        let frame = sample_frame();
        let thinking = default_thinking("gemini-3.1-flash-lite");
        let payload = build_payload(
            &messages,
            std::slice::from_ref(&frame),
            600,
            thinking.as_ref(),
        );

        assert_eq!(
            payload["systemInstruction"]["parts"][0]["text"],
            "Rule 1\n\nRule 2"
        );
        assert_eq!(payload["generationConfig"]["maxOutputTokens"], 600);
        assert_eq!(payload["generationConfig"]["temperature"], 0.2);
        assert_eq!(
            payload["generationConfig"]["thinkingConfig"],
            json!({ "thinkingLevel": "minimal" })
        );

        let contents = payload["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 3);
        assert_eq!(contents[0]["role"], "user");
        assert_eq!(contents[1]["role"], "model");
        assert_eq!(contents[2]["role"], "user");
        let last_parts = contents[2]["parts"].as_array().unwrap();
        assert_eq!(last_parts.len(), 2);
        assert_eq!(last_parts[0]["inline_data"]["mime_type"], "image/jpeg");
        assert_eq!(last_parts[0]["inline_data"]["data"], frame.base64_data());
        assert_eq!(last_parts[1]["text"], "second");
    }

    #[test]
    fn build_payload_appends_user_turn_for_images_when_last_turn_is_model() {
        let messages = vec![Message::assistant("done")];
        let payload = build_payload(&messages, &[sample_frame()], 800, None);
        let contents = payload["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 2);
        assert_eq!(contents[0]["role"], "model");
        assert_eq!(contents[1]["role"], "user");
        assert_eq!(
            contents[1]["parts"][0]["inline_data"]["mime_type"],
            "image/jpeg"
        );
        assert!(payload.get("systemInstruction").is_none());
        assert!(payload["generationConfig"].get("thinkingConfig").is_none());
        assert_eq!(
            payload["generationConfig"]["maxOutputTokens"],
            800 + THINKING_HEADROOM
        );
    }

    #[test]
    fn stream_error_text_shapes_and_redaction() {
        assert_eq!(
            stream_error_text(&json!({ "status": "INTERNAL", "message": "boom" })),
            "INTERNAL: boom"
        );
        assert_eq!(stream_error_text(&json!({ "code": 503 })), "503");
        assert_eq!(
            stream_error_text(&json!({
                "status": "UNAVAILABLE",
                "message": "UNAVAILABLE: try later"
            })),
            "UNAVAILABLE: try later"
        );
        assert_eq!(stream_error_text(&json!({})), "unknown");
        assert_eq!(stream_error_text(&json!("plain text")), "plain text");

        let long = stream_error_text(&json!({ "status": "X", "message": "m".repeat(2000) }));
        assert_eq!(long.chars().count(), ERROR_TEXT_LIMIT);

        let scrubbed = stream_error_text(&json!({
            "code": 500,
            "status": "INTERNAL",
            "message": format!("Internal error for key {TEST_KEY}; retry later")
        }));
        assert!(scrubbed.starts_with("INTERNAL: Internal error for key "));
        assert!(scrubbed.contains("retry later"));
        assert!(!scrubbed.contains(TEST_KEY));
        assert!(scrubbed.contains("[redacted]"));
    }

    #[test]
    fn is_thinking_rejection_detects_only_thinking_or_generic_400() {
        assert!(is_thinking_rejection_text(
            "HTTP 400 from h: 400: thinkingLevel is invalid"
        ));
        assert!(is_thinking_rejection_text(
            "HTTP 400 from h: Invalid value at 'generation_config.thinking_config.thinking_budget' (400)"
        ));
        assert!(is_thinking_rejection_text(
            "HTTP 400 from h: Request contains an invalid argument. (400)"
        ));
        assert!(!is_thinking_rejection_text(
            "HTTP 404 from h: 404: thinking model not found"
        ));
        assert!(!is_thinking_rejection_text(
            "HTTP 400 from h: API key not valid. Please pass a valid API key. (400)"
        ));
        assert!(!is_thinking_rejection_text(
            "HTTP 400 from h: Unsupported MIME type: image/heic (400)"
        ));
        assert!(!is_thinking_rejection_text("Gemini sent an empty reply"));
    }

    #[test]
    fn sse_json_parser_handles_multiline_crlf_comments_and_done() {
        let mut parser = SseJsonParser::new();
        let raw = concat!(
            ": keepalive\r\n",
            "data: {\"a\": 1}\r\n",
            "data: {\"b\":\r\n",
            "data: 2}\r\n\r\n",
            "data: [DONE]\r\n",
            "data: {\"ignored\": true}\r\n",
        );
        let mut events = Vec::new();
        for chunk in raw.as_bytes().chunks(7) {
            events.extend(parser.push_bytes(chunk));
        }
        events.extend(parser.finish());

        assert!(parser.saw_data());
        assert!(parser.is_done());
        assert_eq!(events, vec![json!({ "a": 1 }), json!({ "b": 2 })]);
    }

    #[test]
    fn provider_constructor_strips_models_prefix_and_redacts_debug() {
        let provider = create("models/gemini-3.1-flash-lite", Some(TEST_KEY.into()), None).unwrap();
        assert_eq!(provider.model(), "gemini-3.1-flash-lite");
        assert_eq!(provider.name(), "gemini:gemini-3.1-flash-lite");
        assert_eq!(provider.base_url(), DEFAULT_BASE_URL);
        assert_eq!(provider.coordinate_space(), "norm1000");
        assert_eq!(provider.thinking(), Some(ThinkingConfig::level("minimal")));
        assert_eq!(
            provider.stream_url(),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite:streamGenerateContent?alt=sse"
        );
        let debug = format!("{provider:?}");
        assert!(!debug.contains(TEST_KEY));
        assert!(debug.contains("[REDACTED]"));
    }

    #[test]
    fn error_helpers_cover_retry_after_blip_delay_and_next_step() {
        assert_eq!(
            parse_retry_after(Some("2.5")),
            Some(Duration::from_millis(2500))
        );
        assert_eq!(parse_retry_after(Some("0")), Some(Duration::ZERO));
        assert_eq!(parse_retry_after(Some("-1")), None);
        assert_eq!(
            parse_retry_after(Some("Wed, 21 Oct 2015 07:28:00 GMT")),
            None
        );

        let err_429 = GeminiError::HttpStatus {
            status: 429,
            host: "generativelanguage.googleapis.com".into(),
            message: "quota exceeded".into(),
            retry_after: Some(Duration::from_secs(12)),
        };
        assert_eq!(err_429.status(), Some(429));
        assert_eq!(err_429.blip_delay(), Some(BLIP_MAX_WAIT));
        assert_eq!(
            err_429.next_step(),
            Some("Wait a minute or pick another model.")
        );

        let err_403 = GeminiError::HttpStatus {
            status: 403,
            host: "generativelanguage.googleapis.com".into(),
            message: "denied".into(),
            retry_after: None,
        };
        assert_eq!(err_403.blip_delay(), None);
        assert!(err_403.next_step().unwrap().contains("GEMINI_API_KEY"));

        let converted: ProviderError = GeminiError::MissingApiKey.into();
        assert!(matches!(converted, ProviderError::Config(_)));
    }

    #[tokio::test]
    async fn stream_filters_thoughts_tracks_usage_and_sends_key_in_header_only() {
        let body = sse_body(&[
            json!({
                "candidates": [{
                    "content": { "parts": [{ "text": "internal thought", "thought": true }] }
                }]
            }),
            json!({
                "candidates": [{
                    "content": { "parts": [{ "text": "click " }, { "text": "1 2" }] },
                    "finishReason": "STOP"
                }],
                "usageMetadata": {
                    "promptTokenCount": 420,
                    "candidatesTokenCount": 12,
                    "thoughtsTokenCount": 55
                }
            }),
        ]);
        let (base_url, recorded) = spawn_mock_server(vec![http_response(
            "200 OK",
            "text/event-stream",
            "",
            &body,
        )])
        .await;

        let provider =
            GeminiProvider::new("gemini-3.1-flash-lite", Some(TEST_KEY.into()), &base_url).unwrap();

        let mut chunks = Vec::new();
        let outcome = provider
            .stream_text(
                &[Message::user("click OK")],
                &[sample_frame()],
                &[],
                800,
                None,
                |delta| chunks.push(delta.to_string()),
            )
            .await
            .unwrap();

        assert_eq!(chunks, vec!["click ", "1 2"]);
        assert_eq!(outcome.text, "click 1 2");
        assert!(!outcome.retried_without_thinking);
        assert!(outcome.timing.headers_at.is_some());
        assert!(outcome.timing.first_token_at.is_some());
        assert!(outcome.timing.done_at.is_some());
        assert_eq!(outcome.timing.input_tokens, Some(420));
        assert_eq!(outcome.timing.output_tokens, Some(12));
        assert_eq!(outcome.timing.thoughts_tokens, Some(55));
        assert!(!outcome.timing.truncated);

        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert!(reqs[0].request_line.starts_with(
            "POST /v1beta/models/gemini-3.1-flash-lite:streamGenerateContent?alt=sse "
        ));
        assert!(!reqs[0].request_line.contains(TEST_KEY));
        assert!(reqs[0].headers.to_ascii_lowercase().contains(&format!(
            "x-goog-api-key: {}",
            TEST_KEY.to_ascii_lowercase()
        )));
        assert_eq!(
            reqs[0].body["generationConfig"]["thinkingConfig"],
            json!({ "thinkingLevel": "minimal" })
        );
    }

    #[tokio::test]
    async fn empty_and_blocked_replies_yield_nothing_and_do_not_retry() {
        let cases = vec![
            vec![json!({ "promptFeedback": { "blockReason": "SAFETY" } })],
            vec![json!({
                "candidates": [{
                    "content": { "parts": [{ "text": "x", "thought": true }] },
                    "finishReason": "MAX_TOKENS"
                }]
            })],
            vec![json!({ "candidates": [{ "finishReason": "RECITATION" }] })],
            vec![json!({ "candidates": [{ "content": { "parts": [] }, "finishReason": "STOP" }] })],
            vec![json!({ "usageMetadata": { "promptTokenCount": 3 } })],
        ];

        for events in cases {
            let body = sse_body(&events);
            let (base_url, recorded) = spawn_mock_server(vec![http_response(
                "200 OK",
                "text/event-stream",
                "",
                &body,
            )])
            .await;

            let provider =
                GeminiProvider::new("gemini-3.1-flash-lite", Some(TEST_KEY.into()), &base_url)
                    .unwrap();
            let outcome = provider
                .stream_text(
                    &[Message::user("click OK")],
                    &[sample_frame()],
                    &[],
                    800,
                    None,
                    |_| {},
                )
                .await
                .unwrap();

            assert_eq!(outcome.text, "");
            assert!(!outcome.retried_without_thinking);
            assert_eq!(recorded.lock().unwrap().len(), 1);
        }
    }

    #[tokio::test]
    async fn inline_stream_error_is_redacted_and_not_retried() {
        let body = sse_body(&[json!({
            "error": {
                "code": 500,
                "status": "INTERNAL",
                "message": format!("Internal error for key {TEST_KEY}; retry later")
            }
        })]);
        let (base_url, recorded) = spawn_mock_server(vec![http_response(
            "200 OK",
            "text/event-stream",
            "",
            &body,
        )])
        .await;

        let provider =
            GeminiProvider::new("gemini-3.1-flash-lite", Some(TEST_KEY.into()), &base_url).unwrap();
        let err = provider
            .stream_text(
                &[Message::user("click OK")],
                &[sample_frame()],
                &[],
                800,
                None,
                |_| {},
            )
            .await
            .unwrap_err();

        let msg = err.to_string();
        assert!(msg.starts_with("Gemini error: INTERNAL: Internal error for key "));
        assert!(msg.contains("retry later"));
        assert!(!msg.contains(TEST_KEY));
        assert!(msg.contains("[redacted]"));
        assert_eq!(recorded.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn thinking_400_retries_once_without_thinking_and_persists_fallback() {
        let err_messages = [
            "Thinking level MINIMAL is not supported for this model.",
            "Invalid value at 'generation_config.thinking_config.thinking_budget'",
            "Request contains an invalid argument.",
        ];

        for message in err_messages {
            let err_body = serde_json::to_string(&json!({
                "error": {
                    "code": 400,
                    "status": "INVALID_ARGUMENT",
                    "message": message
                }
            }))
            .unwrap();
            let ok_body = sse_body(&[json!({
                "candidates": [{
                    "content": { "parts": [{ "text": "click 1 2" }] }
                }]
            })]);
            let (base_url, recorded) = spawn_mock_server(vec![
                http_response("400 Bad Request", "application/json", "", &err_body),
                http_response("200 OK", "text/event-stream", "", &ok_body),
            ])
            .await;

            let provider =
                GeminiProvider::new("gemini-3.1-flash-lite", Some(TEST_KEY.into()), &base_url)
                    .unwrap();
            let outcome = provider
                .stream_text(
                    &[Message::user("click OK")],
                    &[sample_frame()],
                    &[],
                    800,
                    None,
                    |_| {},
                )
                .await
                .unwrap();

            assert_eq!(outcome.text, "click 1 2");
            assert!(outcome.retried_without_thinking);
            assert_eq!(provider.thinking(), None);

            let reqs = recorded.lock().unwrap();
            assert_eq!(reqs.len(), 2);
            assert_eq!(
                reqs[0].body["generationConfig"]["thinkingConfig"],
                json!({ "thinkingLevel": "minimal" })
            );
            assert!(
                reqs[1].body["generationConfig"]
                    .get("thinkingConfig")
                    .is_none()
            );
            // Encoded image frames are reused on retry.
            assert_eq!(reqs[0].body["contents"], reqs[1].body["contents"]);
        }
    }

    #[tokio::test]
    async fn non_thinking_400_is_not_retried_and_keeps_thinking() {
        let cases = [
            (
                "INVALID_ARGUMENT",
                "API key not valid. Please pass a valid API key.",
            ),
            (
                "FAILED_PRECONDITION",
                "User location is not supported for the API use.",
            ),
            ("INVALID_ARGUMENT", "Unsupported MIME type: image/heic"),
        ];

        for (status, message) in cases {
            let err_body = serde_json::to_string(&json!({
                "error": {
                    "code": 400,
                    "status": status,
                    "message": message
                }
            }))
            .unwrap();
            let (base_url, recorded) = spawn_mock_server(vec![http_response(
                "400 Bad Request",
                "application/json",
                "",
                &err_body,
            )])
            .await;

            let provider =
                GeminiProvider::new("gemini-3.1-flash-lite", Some(TEST_KEY.into()), &base_url)
                    .unwrap();
            let err = provider
                .stream_text(
                    &[Message::user("click OK")],
                    &[sample_frame()],
                    &[],
                    800,
                    None,
                    |_| {},
                )
                .await
                .unwrap_err();

            assert!(err.to_string().contains(message));
            assert_eq!(recorded.lock().unwrap().len(), 1);
            assert_eq!(provider.thinking(), Some(ThinkingConfig::level("minimal")));
        }
    }

    #[tokio::test]
    async fn thinking_400_retries_at_most_once() {
        let err_body = serde_json::to_string(&json!({
            "error": {
                "code": 400,
                "status": "INVALID_ARGUMENT",
                "message": "thinking is not supported by this model"
            }
        }))
        .unwrap();
        let (base_url, recorded) = spawn_mock_server(vec![
            http_response("400 Bad Request", "application/json", "", &err_body),
            http_response("400 Bad Request", "application/json", "", &err_body),
        ])
        .await;

        let provider =
            GeminiProvider::new("gemini-3.1-flash-lite", Some(TEST_KEY.into()), &base_url).unwrap();
        let err = provider
            .stream_text(
                &[Message::user("click OK")],
                &[sample_frame()],
                &[],
                800,
                None,
                |_| {},
            )
            .await
            .unwrap_err();

        assert_eq!(err.status(), Some(400));
        assert_eq!(recorded.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn whitespace_only_fallback_does_not_clear_thinking() {
        let err_body = serde_json::to_string(&json!({
            "error": {
                "code": 400,
                "status": "INVALID_ARGUMENT",
                "message": "Thinking level MINIMAL is not supported."
            }
        }))
        .unwrap();
        let blank_body = sse_body(&[json!({
            "candidates": [{
                "content": { "parts": [{ "text": "   \n" }] },
                "finishReason": "MAX_TOKENS"
            }]
        })]);
        let (base_url, recorded) = spawn_mock_server(vec![
            http_response("400 Bad Request", "application/json", "", &err_body),
            http_response("200 OK", "text/event-stream", "", &blank_body),
        ])
        .await;

        let provider =
            GeminiProvider::new("gemini-3.1-flash-lite", Some(TEST_KEY.into()), &base_url).unwrap();
        let outcome = provider
            .stream_text(
                &[Message::user("click OK")],
                &[sample_frame()],
                &[],
                800,
                None,
                |_| {},
            )
            .await
            .unwrap();

        assert!(outcome.retried_without_thinking);
        assert!(outcome.timing.truncated);
        assert_eq!(recorded.lock().unwrap().len(), 2);
        // Whitespace-only reply does NOT confirm the fallback.
        assert_eq!(provider.thinking(), Some(ThinkingConfig::level("minimal")));
    }

    #[tokio::test]
    async fn missing_api_key_and_no_stream_events_and_404_hint_and_cancellation() {
        let missing = GeminiProvider::new("gemini-3.1-flash-lite", None, DEFAULT_BASE_URL).unwrap();
        let err = missing
            .stream_text(&[Message::user("hi")], &[], &[], 800, None, |_| {})
            .await
            .unwrap_err();
        assert!(matches!(err, GeminiError::MissingApiKey));
        assert!(err.to_string().contains("GEMINI_API_KEY"));

        // Cancelled before sending.
        let (tx, rx) = watch::channel(true);
        let _keep_tx = tx;
        let with_key = GeminiProvider::new(
            "gemini-3.1-flash-lite",
            Some(TEST_KEY.into()),
            DEFAULT_BASE_URL,
        )
        .unwrap();
        let cancel_err = with_key
            .stream_text(&[Message::user("hi")], &[], &[], 800, Some(rx), |_| {})
            .await
            .unwrap_err();
        assert!(matches!(cancel_err, GeminiError::Cancelled));

        // 200 OK with no SSE `data:` lines reports NoStreamEvents with reply content-type.
        let (empty_url, _) = spawn_mock_server(vec![http_response(
            "200 OK",
            "text/html; charset=utf-8",
            "",
            "<html>empty</html>",
        )])
        .await;
        let empty_provider =
            GeminiProvider::new("gemini-3.1-flash-lite", Some(TEST_KEY.into()), &empty_url)
                .unwrap();
        let empty_err = empty_provider
            .stream_text(&[Message::user("hi")], &[], &[], 800, None, |_| {})
            .await
            .unwrap_err();
        assert!(matches!(
            empty_err,
            GeminiError::NoStreamEvents { ref content_type, .. } if content_type == "text/html"
        ));

        // 404 response appends model_not_found_hint.
        let not_found_body = serde_json::to_string(&json!({
            "error": { "code": 404, "status": "NOT_FOUND", "message": "model not found" }
        }))
        .unwrap();
        let (url_404, _) = spawn_mock_server(vec![http_response(
            "404 Not Found",
            "application/json",
            "",
            &not_found_body,
        )])
        .await;
        let p404 =
            GeminiProvider::new("gemini-99-unknown", Some(TEST_KEY.into()), &url_404).unwrap();
        let err_404 = p404
            .stream_text(&[Message::user("hi")], &[], &[], 800, None, |_| {})
            .await
            .unwrap_err();
        assert_eq!(err_404.status(), Some(404));
        assert!(err_404.to_string().contains("gemini:gemini-99-unknown"));
        assert!(err_404.to_string().contains("Settings > Models"));
    }
}
