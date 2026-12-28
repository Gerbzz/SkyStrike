//! OpenSky DeepSeek Chat Completions & Model Discovery adapter.
//!
//! Clean-room Rust 2024 port of OpenSky's `opensky/app/deepseek.js`, including its
//! inherited `WhisperGateway` (16 kHz local Whisper speech transcription) and
//! `ChatCompletions` streaming/tool-call semantics:
//! - Model discovery against `GET https://api.deepseek.com/models` with strict
//!   no-redirect policy (`redirect: "error"`), 8-second timeout, Bearer auth,
//!   model-ID validation (`^[~a-zA-Z0-9._:/-]{1,160}$`), and strict array-only
//!   `input_modalities` `"image"` capability filtering.
//! - Chat Completions against `POST https://api.deepseek.com/chat/completions`
//!   with `stream: true` and `thinking: { type: "disabled" }` (disabling DeepSeek's
//!   default thinking mode so assistant replies do not require `reasoning_content`
//!   round-trips unless the server still returns `reasoning_content`, in which case
//!   rolling history preserves it).
//! - DeepSeek API key validation rejecting keys belonging to other OpenSky
//!   providers (`OpenRouter`, `Vercel AI Gateway`, `TrustedRouter`, `OpenAI`,
//!   `Google`) and rejecting control/header-injection characters.
//! - Resilient SSE streaming (`: keep-alive` comments, split tool-call argument
//!   deltas, usage on final content chunk, explicit `finish_reason` commitment)
//!   plus non-SSE JSON fallback via [`crate::os_chat_stream`].
//! - Multi-round desktop vision session (`DeepSeekSession`) with cooperative
//!   cancellation, one-shot recoverable `InvalidPlan` correction counting toward
//!   the 20-round cap, duplicate tool-call ID rejection, repeat-loop guard, and
//!   clean turn interruption.

use std::collections::HashSet;
use std::error::Error as StdError;
use std::future::Future;
use std::io::ErrorKind;
use std::pin::Pin;
use std::sync::OnceLock;
use std::time::Duration;

use futures_util::{Stream, StreamExt, stream};
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use reqwest::redirect::Policy;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use thiserror::Error;

use crate::ProviderError;
use crate::os_chat_stream::{
    AssistantMessage, CancelHandle, CancelSignal, ChatStreamError, ConversationHistory,
    DEFAULT_REQUEST_TIMEOUT, DEFAULT_TOOL_NAME, DESKTOP_AS_TEXT_HINT, INTERRUPTED_HISTORY_MARKER,
    MAX_STREAM_BYTES, NetworkFailureKind, ONE_AT_A_TIME_TOOL_RESULT, RepeatGuard, StepFingerprint,
    ToolCall, UNSURE_COMPLETION_MESSAGE, build_correction_prompt, build_vision_user_message,
    detect_desktop_plan_as_text, format_network_failure, is_event_stream_content_type,
    parse_whole_message, read_arguments, read_sse_stream, validate_tool_calls,
};

/// Canonical DeepSeek API base URL.
pub const BASE_URL: &str = "https://api.deepseek.com";

/// DeepSeek model catalogue endpoint (`GET`).
pub const MODELS_ENDPOINT: &str = "https://api.deepseek.com/models";

/// DeepSeek Chat Completions endpoint (`POST`).
pub const CHAT_COMPLETIONS_ENDPOINT: &str = "https://api.deepseek.com/chat/completions";

/// OpenSky provider identifier for DeepSeek.
pub const PROVIDER_ID: &str = "deepseek";

/// User-facing provider label (`DeepSeek.label` in OpenSky).
pub const PROVIDER_LABEL: &str = "DeepSeek";

/// Default DeepSeek vision model (`defaults.deepseek` in OpenSky).
pub const DEFAULT_MODEL: &str = "deepseek-flash";

/// Environment variable checked for the DeepSeek API key.
pub const API_KEY_ENV: &str = "DEEPSEEK_API_KEY";

/// Encrypted credential storage slot name in OpenSky settings.
pub const KEY_SLOT: &str = "deepseekSecret";

/// API key console URL shown in OpenSky onboarding.
pub const KEY_PAGE_URL: &str = "https://platform.deepseek.com/api_keys";

/// DeepSeek uses SSE streaming by default (`static stream = true`).
pub const STREAM_ENABLED: bool = true;

/// Local Whisper transcription PCM sample rate inherited from `WhisperGateway` (`16 kHz`).
pub const WHISPER_SAMPLE_RATE: u32 = 16_000;

/// Timeout for `GET /models` catalogue fetches (`8 s`).
pub const MODEL_LIST_TIMEOUT: Duration = Duration::from_secs(8);

/// Default per-request timeout for `/chat/completions` (`90 s`).
pub const REQUEST_TIMEOUT: Duration = DEFAULT_REQUEST_TIMEOUT;

/// Maximum model action-observation rounds per user request (`commands.maxRounds`).
pub const MAX_ROUNDS: usize = 20;

/// Maximum desktop steps permitted in a single tool call (`commands.maxSteps`).
pub const MAX_STEPS_PER_ROUND: usize = 8;

/// Maximum length of a valid DeepSeek model identifier (`providers.validModel`).
pub const MAX_MODEL_ID_LEN: usize = 160;

/// User-facing error when `/models` cannot be fetched or parsed.
pub const MODEL_LIST_UNAVAILABLE_MESSAGE: &str = "DeepSeek model list unavailable.";

/// User-facing pause message when a request exhausts [`MAX_ROUNDS`].
pub const LONG_PAUSE_MESSAGE: &str =
    "Paused · This is taking a while. Check the screen, then carry on if it’s going well.";

/// Maximum response body accepted from `GET /models` (`4 MiB`).
const MAX_MODEL_LIST_BYTES: usize = 4 * 1024 * 1024;

/// Allowed desktop actions used by [`default_desktop_tool`] and [`validate_basic_steps`].
const DESKTOP_ACTIONS: &[&str] = &[
    "open",
    "move",
    "click",
    "double_click",
    "right_click",
    "scroll",
    "press",
    "type",
    "label",
    "box",
    "line",
    "copy_region",
    "record",
    "wait",
];

/// Allowed side-effect classifications for desktop tool steps.
const STEP_EFFECTS: &[&str] = &["none", "pay", "delete", "send", "move", "run", "agree"];

/// Errors returned by OpenSky's DeepSeek client, model discovery, or turn runner.
///
/// Messages are intentionally sanitized and never quote raw Authorization headers,
/// API keys, or unredacted transport details.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DeepSeekError {
    /// Failed to fetch or decode the DeepSeek `/models` list.
    #[error("{MODEL_LIST_UNAVAILABLE_MESSAGE}")]
    ModelListUnavailable,

    /// Supplied API key is empty, malformed, or belongs to a different provider.
    #[error("{0}")]
    InvalidApiKey(String),

    /// Supplied model identifier failed [`valid_deepseek_model_id`].
    #[error("Invalid DeepSeek model identifier: {0}")]
    InvalidModel(String),

    /// Configured endpoint URL or HTTP client could not be constructed.
    #[error("Invalid DeepSeek endpoint: {0}")]
    InvalidEndpoint(String),

    /// Provider returned a non-2xx HTTP status mapped to OpenSky's DeepSeek message.
    #[error("{message}")]
    HttpStatus { status: u16, message: String },

    /// Sanitized network, TLS certificate, DNS, timeout, or early-EOF failure.
    #[error("{message}")]
    Network {
        kind: NetworkFailureKind,
        message: String,
    },

    /// Streaming, JSON decoding, or tool-call protocol error from [`crate::os_chat_stream`].
    #[error("{0}")]
    Stream(#[from] ChatStreamError),

    /// The provider returned an empty response with no message choice.
    #[error("No response from {PROVIDER_LABEL}.")]
    NoResponse,

    /// The turn reached [`MAX_ROUNDS`] without completing.
    #[error("{LONG_PAUSE_MESSAGE}")]
    LongPause,

    /// Operation attempted on a closed [`DeepSeekSession`].
    #[error("DeepSeek session is closed.")]
    SessionClosed,

    /// The in-flight request or turn was cancelled cooperatively.
    #[error("The DeepSeek request was aborted.")]
    Aborted,

    /// Desktop action execution or frame capture failed with a user-facing message.
    #[error("{0}")]
    ActionFailed(String),
}

impl DeepSeekError {
    /// Builds a sanitized network failure error naming [`PROVIDER_LABEL`].
    pub fn network(kind: NetworkFailureKind) -> Self {
        Self::Network {
            kind,
            message: format_network_failure(kind, PROVIDER_LABEL),
        }
    }

    /// Maps an HTTP status code to OpenSky's DeepSeek-labeled error message.
    pub fn from_http_status(status: u16) -> Self {
        match ChatStreamError::from_http_status(status, PROVIDER_LABEL) {
            ChatStreamError::HttpStatus { status, message } => Self::HttpStatus { status, message },
            other => Self::Stream(other),
        }
    }

    /// Formats a user-facing error message matching `ChatCompletions.fail` semantics.
    pub fn user_message(&self) -> String {
        match self {
            Self::Stream(err) => err.provider_message(PROVIDER_LABEL),
            other => other.to_string(),
        }
    }

    /// Returns `true` if this error represents cooperative cancellation.
    pub fn is_aborted(&self) -> bool {
        matches!(self, Self::Aborted | Self::Stream(ChatStreamError::Aborted))
    }
}

impl From<DeepSeekError> for ProviderError {
    fn from(err: DeepSeekError) -> Self {
        match err {
            DeepSeekError::InvalidApiKey(_)
            | DeepSeekError::InvalidModel(_)
            | DeepSeekError::InvalidEndpoint(_) => Self::Config(err.user_message()),
            DeepSeekError::LongPause | DeepSeekError::SessionClosed => {
                Self::PolicyRejected(err.user_message())
            }
            other => Self::Transport(other.user_message()),
        }
    }
}

/// One vision-capable DeepSeek model returned by `GET /models`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DeepSeekModel {
    pub id: String,
}

/// DeepSeek thinking mode request option (`{ "type": "disabled" }`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThinkingConfig {
    #[serde(rename = "type")]
    pub kind: String,
}

impl ThinkingConfig {
    /// Disables DeepSeek's default thinking mode so replies do not require
    /// `reasoning_content` round-trips across turns.
    pub fn disabled() -> Self {
        Self {
            kind: "disabled".to_string(),
        }
    }
}

impl Default for ThinkingConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

/// Local Whisper transcription settings inherited from OpenSky's `WhisperGateway`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhisperVoiceConfig {
    /// Audio input sample rate in Hz (`16_000` for Whisper).
    pub sample_rate: u32,
    /// Uses local speech-to-text transcription rather than sending raw audio to DeepSeek.
    pub local_transcription: bool,
    /// Optional BCP-47 / ISO language hint forwarded to local Whisper.
    pub language: Option<String>,
}

impl Default for WhisperVoiceConfig {
    fn default() -> Self {
        Self {
            sample_rate: WHISPER_SAMPLE_RATE,
            local_transcription: true,
            language: None,
        }
    }
}

/// Returns `true` when `id` is a valid DeepSeek model identifier matching OpenSky's
/// `validModel("deepseek", id)` rule: `/^[~a-zA-Z0-9._:/-]{1,160}$/`.
pub fn valid_deepseek_model_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_MODEL_ID_LEN {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'~' | b'.' | b'_' | b':' | b'/' | b'-'))
}

/// Returns `true` iff `list` is a JSON array containing a string equal to `capability`.
///
/// Mirrors OpenSky's `hasCapability(list, name)`: rejects plain strings (such as
/// `"image"`), objects, numbers, and nulls so one malformed catalogue entry never
/// misclassifies or hides valid models.
pub fn has_capability(list: Option<&Value>, capability: &str) -> bool {
    match list {
        Some(Value::Array(items)) => items.iter().any(|item| item.as_str() == Some(capability)),
        _ => false,
    }
}

/// Validates a DeepSeek API key against OpenSky's cross-provider key prefix guards
/// (`providers.js` `saveConfig`) and HTTP header safety rules.
pub fn validate_deepseek_key(key: &str) -> Result<(), DeepSeekError> {
    if key.is_empty() {
        return Err(DeepSeekError::InvalidApiKey(
            "Enter your DeepSeek API key.".to_string(),
        ));
    }
    if key.starts_with("sk-tr-v1-") {
        return Err(DeepSeekError::InvalidApiKey(
            "Choose TrustedRouter for this key.".to_string(),
        ));
    }
    if key.starts_with("vck_") || key.starts_with("vck-") {
        return Err(DeepSeekError::InvalidApiKey(
            "Choose Vercel AI Gateway for this key.".to_string(),
        ));
    }
    if key.starts_with("sk-or-") {
        return Err(DeepSeekError::InvalidApiKey(
            "Choose OpenRouter for this key.".to_string(),
        ));
    }
    if key.starts_with("sk-proj-") {
        return Err(DeepSeekError::InvalidApiKey(
            "Choose OpenAI for this key.".to_string(),
        ));
    }
    if key.starts_with("AIza") || key.starts_with("AQ.") {
        return Err(DeepSeekError::InvalidApiKey(
            "Choose Google for this key.".to_string(),
        ));
    }
    if key.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(DeepSeekError::InvalidApiKey(format!(
            "Check your {PROVIDER_LABEL} API key."
        )));
    }
    Ok(())
}

/// Parses and filters a DeepSeek `/models` JSON payload, keeping only valid model IDs
/// that explicitly declare `"image"` in their `input_modalities` array, sorted by ID.
pub fn parse_deepseek_models(payload: &Value) -> Result<Vec<DeepSeekModel>, DeepSeekError> {
    let Some(data) = payload.get("data").and_then(Value::as_array) else {
        return Err(DeepSeekError::ModelListUnavailable);
    };

    let mut models: Vec<DeepSeekModel> = data
        .iter()
        .filter_map(|entry| {
            let obj = entry.as_object()?;
            let id = obj.get("id")?.as_str()?;
            if !valid_deepseek_model_id(id) {
                return None;
            }
            if !has_capability(obj.get("input_modalities"), "image") {
                return None;
            }
            Some(DeepSeekModel { id: id.to_string() })
        })
        .collect();

    // Locale-like case-insensitive sort with exact byte tie-breaker (matches JS localeCompare
    // for ASCII model IDs).
    models.sort_by(|a, b| {
        a.id.as_bytes()
            .iter()
            .map(u8::to_ascii_lowercase)
            .cmp(b.id.as_bytes().iter().map(u8::to_ascii_lowercase))
            .then_with(|| a.id.cmp(&b.id))
    });

    Ok(models)
}

/// Builds DeepSeek's request-level options object, merging any inherited/extra options
/// with `"thinking": { "type": "disabled" }` (`DeepSeek.prototype.options`).
pub fn deepseek_request_options(base_options: Option<&Map<String, Value>>) -> Map<String, Value> {
    let mut merged = base_options.cloned().unwrap_or_default();
    merged.insert("thinking".to_string(), json!({ "type": "disabled" }));
    merged
}

/// Builds the default OpenSky `desktop` function tool definition for Chat Completions.
pub fn default_desktop_tool() -> Value {
    static DEFAULT_DESKTOP_TOOL: OnceLock<Value> = OnceLock::new();
    DEFAULT_DESKTOP_TOOL
        .get_or_init(|| {
            json!({
                "type": "function",
                "function": {
                    "name": DEFAULT_TOOL_NAME,
                    "description": format!(
                        "Perform 1–{MAX_STEPS_PER_ROUND} ordered actions per call, including waits. All positions and dimensions use 0 to 1000 on each axis. For copy_region give x, y, w and h of the requested image. To copy text, use the app's Copy command. Inspect the new screen before the next batch."
                    ),
                    "parameters": {
                        "type": "object",
                        "required": ["steps"],
                        "properties": {
                            "steps": {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": MAX_STEPS_PER_ROUND,
                                "items": {
                                    "type": "object",
                                    "required": ["action", "effect"],
                                    "properties": {
                                        "action": { "type": "string", "enum": DESKTOP_ACTIONS },
                                        "x": { "type": "number", "minimum": 0, "maximum": 1000 },
                                        "y": { "type": "number", "minimum": 0, "maximum": 1000 },
                                        "w": { "type": "number", "minimum": 0, "maximum": 1000 },
                                        "h": { "type": "number", "minimum": 0, "maximum": 1000 },
                                        "text": { "type": "string" },
                                        "dy": { "type": "integer", "minimum": -3000, "maximum": 3000 },
                                        "seconds": { "type": "number" },
                                        "effect": { "type": "string", "enum": STEP_EFFECTS }
                                    }
                                }
                            }
                        }
                    }
                }
            })
        })
        .clone()
}

/// Builds a DeepSeek Chat Completions request body matching `ChatCompletions.payload`
/// merged with `DeepSeek.options`.
///
/// - Includes `"stream": true` when `stream` is `true` (omitted when `false`).
/// - Includes `"tools": [tool]` unless `dialogue` is `true`.
/// - Merges [`deepseek_request_options`] (`"thinking": { "type": "disabled" }`).
/// - Does not set `"parallel_tool_calls"`.
pub fn build_chat_payload(
    model: &str,
    stream: bool,
    messages: &[Value],
    dialogue: bool,
    desktop_tool: Option<&Value>,
    extra_options: Option<&Map<String, Value>>,
) -> Value {
    let capacity =
        3 + usize::from(stream) + usize::from(!dialogue) + extra_options.map_or(0, Map::len);
    let mut body = Map::with_capacity(capacity);
    body.insert("model".to_string(), Value::String(model.to_string()));
    if stream {
        body.insert("stream".to_string(), Value::Bool(true));
    }
    body.insert("messages".to_string(), Value::Array(messages.to_vec()));
    if !dialogue {
        let tool = desktop_tool.cloned().unwrap_or_else(default_desktop_tool);
        body.insert("tools".to_string(), Value::Array(vec![tool]));
    }
    if let Some(extra) = extra_options {
        for (k, v) in extra {
            body.insert(k.clone(), v.clone());
        }
    }
    body.insert("thinking".to_string(), json!({ "type": "disabled" }));
    Value::Object(body)
}

/// HTTP method supported by [`DeepSeekTransport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpMethod {
    Get,
    Post,
}

/// Outbound HTTP request descriptor passed to [`DeepSeekTransport::send`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransportRequest {
    pub method: HttpMethod,
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Option<Vec<u8>>,
    pub timeout: Duration,
    /// When `true`, redirects must be rejected (`redirect: "error"`).
    pub reject_redirects: bool,
}

/// Byte stream type returned by [`TransportBody::Stream`].
pub type TransportByteStream = Pin<Box<dyn Stream<Item = Result<Vec<u8>, String>> + Send>>;

/// Response body returned by [`DeepSeekTransport::send`].
pub enum TransportBody {
    /// Complete buffered body (JSON responses, tests, or small payloads).
    Bytes(Vec<u8>),
    /// Incremental async byte stream (SSE `text/event-stream` responses).
    Stream(TransportByteStream),
}

/// HTTP response returned by [`DeepSeekTransport::send`].
pub struct TransportResponse {
    pub status: u16,
    pub content_type: Option<String>,
    pub body: TransportBody,
}

impl TransportResponse {
    /// Constructs an HTTP 200 `application/json` response from a [`Value`].
    pub fn json(value: &Value) -> Self {
        Self {
            status: 200,
            content_type: Some("application/json".to_string()),
            body: TransportBody::Bytes(serde_json::to_vec(value).unwrap_or_default()),
        }
    }

    /// Constructs a non-streaming status-only response (e.g. 401/402/429/500).
    pub fn status_only(status: u16) -> Self {
        Self {
            status,
            content_type: None,
            body: TransportBody::Bytes(Vec::new()),
        }
    }

    /// Constructs an HTTP 200 `text/event-stream` response backed by raw SSE bytes.
    pub fn sse_bytes(bytes: impl Into<Vec<u8>>) -> Self {
        Self {
            status: 200,
            content_type: Some("text/event-stream".to_string()),
            body: TransportBody::Bytes(bytes.into()),
        }
    }

    /// Constructs an HTTP 200 `text/event-stream` response backed by an async byte stream.
    pub fn sse_stream(stream: TransportByteStream) -> Self {
        Self {
            status: 200,
            content_type: Some("text/event-stream".to_string()),
            body: TransportBody::Stream(stream),
        }
    }
}

/// Injectable async HTTP transport used by [`DeepSeekClient`] and [`fetch_deepseek_models_with_transport`].
pub trait DeepSeekTransport: Send + Sync {
    /// Sends `request` with strict timeout, redirect rejection, and cooperative cancellation.
    fn send<'a>(
        &'a self,
        request: TransportRequest,
        cancel: Option<&'a CancelSignal>,
    ) -> Pin<Box<dyn Future<Output = Result<TransportResponse, DeepSeekError>> + Send + 'a>>;
}

/// Builds a hardened `reqwest::Client` that never follows HTTP redirects (`Policy::none()`),
/// preventing Bearer API key leakage across redirect hops.
pub fn build_http_client() -> Result<reqwest::Client, DeepSeekError> {
    reqwest::Client::builder()
        .redirect(Policy::none())
        .build()
        .map_err(|_| DeepSeekError::InvalidEndpoint("could not initialize HTTP client".to_string()))
}

/// Classifies a `reqwest::Error` into OpenSky's sanitized [`NetworkFailureKind`]
/// without ever exposing raw error strings or request headers.
pub fn classify_reqwest_error(err: &reqwest::Error) -> NetworkFailureKind {
    if err.is_timeout() {
        return NetworkFailureKind::Timeout;
    }

    // Walk the source chain to classify TLS certificate, DNS, connection-refused,
    // and unreachable/timeout transport causes.
    let mut current: Option<&(dyn StdError + 'static)> = Some(err);
    while let Some(source) = current {
        if let Some(io_err) = source.downcast_ref::<std::io::Error>() {
            match io_err.kind() {
                ErrorKind::ConnectionRefused => return NetworkFailureKind::ConnectionRefused,
                ErrorKind::TimedOut => return NetworkFailureKind::Unreachable,
                ErrorKind::HostUnreachable
                | ErrorKind::NetworkUnreachable
                | ErrorKind::NetworkDown => return NetworkFailureKind::Unreachable,
                ErrorKind::UnexpectedEof | ErrorKind::ConnectionReset | ErrorKind::BrokenPipe => {
                    return NetworkFailureKind::IncompleteResponse;
                }
                _ => {}
            }
        }

        let lower = source.to_string().to_ascii_lowercase();
        if lower.contains("certificate")
            || lower.contains("cert_")
            || lower.contains("unknownissuer")
            || lower.contains("invalidcertificate")
            || lower.contains("badcertificate")
            || lower.contains("self-signed")
            || lower.contains("self signed")
        {
            return NetworkFailureKind::UntrustedCertificate;
        }
        if lower.contains("dns error")
            || lower.contains("failed to lookup address")
            || lower.contains("no such host")
            || lower.contains("enotfound")
            || lower.contains("eai_again")
            || lower.contains("name or service not known")
        {
            return NetworkFailureKind::DnsResolution;
        }
        if lower.contains("connection refused") || lower.contains("econnrefused") {
            return NetworkFailureKind::ConnectionRefused;
        }
        if lower.contains("network is unreachable")
            || lower.contains("host is unreachable")
            || lower.contains("enetunreach")
            || lower.contains("ehostunreach")
            || lower.contains("enetdown")
            || lower.contains("timed out")
        {
            return NetworkFailureKind::Unreachable;
        }

        current = source.source();
    }

    if err.is_connect() {
        return NetworkFailureKind::Unreachable;
    }

    NetworkFailureKind::Other
}

/// Default [`DeepSeekTransport`] backed by `reqwest::Client` with `redirect::Policy::none()`.
#[derive(Debug, Clone)]
pub struct ReqwestDeepSeekTransport {
    client: reqwest::Client,
}

impl ReqwestDeepSeekTransport {
    /// Creates a new transport with strict no-redirect policy.
    pub fn new() -> Result<Self, DeepSeekError> {
        Ok(Self {
            client: build_http_client()?,
        })
    }

    /// Wraps an existing `reqwest::Client`. Callers must ensure the client uses
    /// `redirect::Policy::none()` to preserve OpenSky's `redirect: "error"` guarantee.
    pub fn from_client(client: reqwest::Client) -> Self {
        Self { client }
    }
}

impl DeepSeekTransport for ReqwestDeepSeekTransport {
    fn send<'a>(
        &'a self,
        request: TransportRequest,
        cancel: Option<&'a CancelSignal>,
    ) -> Pin<Box<dyn Future<Output = Result<TransportResponse, DeepSeekError>> + Send + 'a>> {
        Box::pin(async move {
            if cancel.is_some_and(CancelSignal::is_cancelled) {
                return Err(DeepSeekError::Aborted);
            }

            let mut header_map = HeaderMap::with_capacity(request.headers.len());
            for (name, value) in &request.headers {
                let header_name = reqwest::header::HeaderName::from_bytes(name.as_bytes())
                    .map_err(|_| DeepSeekError::network(NetworkFailureKind::Other))?;
                let header_value = HeaderValue::from_str(value).map_err(|_| {
                    // Never echo the invalid header value (may contain an API key with newline).
                    DeepSeekError::network(NetworkFailureKind::Other)
                })?;
                header_map.insert(header_name, header_value);
            }

            let mut builder = match request.method {
                HttpMethod::Get => self.client.get(&request.url),
                HttpMethod::Post => self.client.post(&request.url),
            };
            builder = builder.headers(header_map).timeout(request.timeout);
            if let Some(body) = request.body {
                builder = builder.body(body);
            }

            let send_future = builder.send();
            let response_res = match cancel {
                Some(sig) => {
                    tokio::select! {
                        biased;
                        _ = sig.cancelled() => return Err(DeepSeekError::Aborted),
                        res = send_future => res,
                    }
                }
                None => send_future.await,
            };

            let response = response_res.map_err(|err| {
                if cancel.is_some_and(CancelSignal::is_cancelled) {
                    DeepSeekError::Aborted
                } else {
                    DeepSeekError::network(classify_reqwest_error(&err))
                }
            })?;

            let status = response.status().as_u16();
            let content_type = response
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .map(ToString::to_string);

            // Reject 3xx responses when `reject_redirects` is requested (`redirect: "error"`).
            if request.reject_redirects && (300..400).contains(&status) {
                return Err(DeepSeekError::network(NetworkFailureKind::Other));
            }

            let byte_stream: TransportByteStream = Box::pin(response.bytes_stream().map(|item| {
                item.map(|chunk| chunk.to_vec())
                    .map_err(|_| "stream read error".to_string())
            }));

            Ok(TransportResponse {
                status,
                content_type,
                body: TransportBody::Stream(byte_stream),
            })
        })
    }
}

/// Fetches vision-capable DeepSeek models using the default `reqwest` transport
/// (`deepseekModels(key)` in `opensky/app/deepseek.js`).
///
/// Returns `Ok(Vec::new())` immediately without sending any request when `api_key` is empty.
pub async fn fetch_deepseek_models(api_key: &str) -> Result<Vec<DeepSeekModel>, DeepSeekError> {
    if api_key.is_empty() {
        return Ok(Vec::new());
    }
    let transport = ReqwestDeepSeekTransport::new()?;
    fetch_deepseek_models_with_transport(api_key, &transport, MODELS_ENDPOINT, MODEL_LIST_TIMEOUT)
        .await
}

/// Fetches vision-capable DeepSeek models using a custom [`DeepSeekTransport`].
///
/// Returns `Ok(Vec::new())` immediately without invoking `transport` when `api_key` is empty.
pub async fn fetch_deepseek_models_with_transport<T: DeepSeekTransport + ?Sized>(
    api_key: &str,
    transport: &T,
    models_url: &str,
    timeout: Duration,
) -> Result<Vec<DeepSeekModel>, DeepSeekError> {
    if api_key.is_empty() {
        return Ok(Vec::new());
    }

    let request = TransportRequest {
        method: HttpMethod::Get,
        url: models_url.to_string(),
        headers: vec![(
            AUTHORIZATION.as_str().to_string(),
            format!("Bearer {api_key}"),
        )],
        body: None,
        timeout,
        reject_redirects: true,
    };

    let response = transport
        .send(request, None)
        .await
        .map_err(|_| DeepSeekError::ModelListUnavailable)?;

    if !(200..=299).contains(&response.status) {
        return Err(DeepSeekError::ModelListUnavailable);
    }

    let bytes = read_body_bytes(response.body, None, Some(timeout), MAX_MODEL_LIST_BYTES)
        .await
        .map_err(|_| DeepSeekError::ModelListUnavailable)?;

    let value: Value =
        serde_json::from_slice(&bytes).map_err(|_| DeepSeekError::ModelListUnavailable)?;
    parse_deepseek_models(&value)
}

/// Configuration for [`DeepSeekClient`] and [`DeepSeekSession`].
#[derive(Debug, Clone)]
pub struct DeepSeekConfig {
    pub api_key: String,
    pub model: String,
    pub base_url: String,
    pub system_prompt: String,
    pub preferences: String,
    pub stream: bool,
    pub request_timeout: Duration,
    pub model_list_timeout: Duration,
    pub max_rounds: usize,
    pub max_steps: usize,
    pub extra_options: Map<String, Value>,
    pub voice: WhisperVoiceConfig,
}

impl DeepSeekConfig {
    /// Creates a default OpenSky DeepSeek configuration for `api_key`.
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
            model: DEFAULT_MODEL.to_string(),
            base_url: BASE_URL.to_string(),
            system_prompt: String::new(),
            preferences: String::new(),
            stream: STREAM_ENABLED,
            request_timeout: REQUEST_TIMEOUT,
            model_list_timeout: MODEL_LIST_TIMEOUT,
            max_rounds: MAX_ROUNDS,
            max_steps: MAX_STEPS_PER_ROUND,
            extra_options: Map::new(),
            voice: WhisperVoiceConfig::default(),
        }
    }

    /// Overrides the model identifier (defaults to [`DEFAULT_MODEL`]).
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Overrides the base API URL (defaults to [`BASE_URL`]).
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    /// Sets the system prompt prepended to non-dialogue turns.
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = prompt.into();
        self
    }

    /// Sets user preferences appended to the system prompt.
    pub fn with_preferences(mut self, preferences: impl Into<String>) -> Self {
        self.preferences = preferences.into();
        self
    }

    /// Returns `{base_url}/models`.
    pub fn models_endpoint(&self) -> String {
        format!("{}/models", self.base_url.trim_end_matches('/'))
    }

    /// Returns `{base_url}/chat/completions`.
    pub fn chat_completions_endpoint(&self) -> String {
        format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
    }
}

/// Stateless DeepSeek Chat Completions and model discovery client (`DeepSeek` in OpenSky).
#[derive(Debug, Clone)]
pub struct DeepSeekClient<T = ReqwestDeepSeekTransport> {
    config: DeepSeekConfig,
    transport: T,
}

impl DeepSeekClient<ReqwestDeepSeekTransport> {
    /// Constructs a DeepSeek client backed by [`ReqwestDeepSeekTransport`].
    pub fn new(config: DeepSeekConfig) -> Result<Self, DeepSeekError> {
        let transport = ReqwestDeepSeekTransport::new()?;
        Ok(Self { config, transport })
    }
}

impl<T: DeepSeekTransport> DeepSeekClient<T> {
    /// Constructs a DeepSeek client backed by a custom [`DeepSeekTransport`].
    pub fn with_transport(config: DeepSeekConfig, transport: T) -> Self {
        Self { config, transport }
    }

    /// Returns the client's configuration.
    pub fn config(&self) -> &DeepSeekConfig {
        &self.config
    }

    /// Returns a reference to the underlying transport.
    pub fn transport(&self) -> &T {
        &self.transport
    }

    /// Returns the user-facing provider label (`"DeepSeek"`).
    pub const fn label(&self) -> &'static str {
        PROVIDER_LABEL
    }

    /// Returns whether SSE streaming is enabled (`true` by default).
    pub fn stream_enabled(&self) -> bool {
        self.config.stream
    }

    /// Returns the local Whisper audio sample rate (`16_000` Hz, inherited from `WhisperGateway`).
    pub fn voice_sample_rate(&self) -> u32 {
        self.config.voice.sample_rate
    }

    /// Returns the configured `/models` endpoint URL.
    pub fn models_endpoint(&self) -> String {
        self.config.models_endpoint()
    }

    /// Returns the configured `/chat/completions` endpoint URL.
    pub fn chat_completions_endpoint(&self) -> String {
        self.config.chat_completions_endpoint()
    }

    /// Returns the merged DeepSeek request options (`{ ...extra, thinking: { type: "disabled" } }`).
    pub fn options(&self) -> Map<String, Value> {
        deepseek_request_options(Some(&self.config.extra_options))
    }

    /// Builds the JSON payload for a DeepSeek `/chat/completions` request.
    pub fn build_payload(
        &self,
        messages: &[Value],
        dialogue: bool,
        desktop_tool: Option<&Value>,
    ) -> Value {
        build_chat_payload(
            &self.config.model,
            self.config.stream,
            messages,
            dialogue,
            desktop_tool,
            Some(&self.config.extra_options),
        )
    }

    /// Fetches vision-capable models from DeepSeek `/models`.
    pub async fn list_models(&self) -> Result<Vec<DeepSeekModel>, DeepSeekError> {
        fetch_deepseek_models_with_transport(
            &self.config.api_key,
            &self.transport,
            &self.models_endpoint(),
            self.config.model_list_timeout,
        )
        .await
    }

    /// Sends one `/chat/completions` request and reads either an SSE stream or a whole-JSON
    /// fallback response, invoking `on_text` with cumulative assistant text as it arrives.
    pub async fn send_chat_completion<F>(
        &self,
        messages: &[Value],
        dialogue: bool,
        desktop_tool: Option<&Value>,
        cancel: Option<&CancelSignal>,
        mut on_text: F,
    ) -> Result<Option<AssistantMessage>, DeepSeekError>
    where
        F: FnMut(&str),
    {
        if cancel.is_some_and(CancelSignal::is_cancelled) {
            return Err(DeepSeekError::Aborted);
        }

        let payload = self.build_payload(messages, dialogue, desktop_tool);
        let body = serde_json::to_vec(&payload)
            .map_err(|_| DeepSeekError::network(NetworkFailureKind::Other))?;

        let mut headers = Vec::with_capacity(2);
        if !self.config.api_key.is_empty() {
            headers.push((
                AUTHORIZATION.as_str().to_string(),
                format!("Bearer {}", self.config.api_key),
            ));
        }
        headers.push((
            CONTENT_TYPE.as_str().to_string(),
            "application/json".to_string(),
        ));

        let request = TransportRequest {
            method: HttpMethod::Post,
            url: self.chat_completions_endpoint(),
            headers,
            body: Some(body),
            timeout: self.config.request_timeout,
            reject_redirects: true,
        };

        let response = self.transport.send(request, cancel).await?;
        if cancel.is_some_and(CancelSignal::is_cancelled) {
            return Err(DeepSeekError::Aborted);
        }

        if !(200..=299).contains(&response.status) {
            return Err(DeepSeekError::from_http_status(response.status));
        }

        if is_event_stream_content_type(response.content_type.as_deref()) {
            let mut byte_stream: TransportByteStream = match response.body {
                TransportBody::Bytes(bytes) => {
                    Box::pin(stream::iter(vec![Ok::<Vec<u8>, String>(bytes)]))
                }
                TransportBody::Stream(s) => s,
            };
            let result = read_sse_stream(
                &mut byte_stream,
                cancel,
                Some(self.config.request_timeout),
                &mut on_text,
            )
            .await;

            return match result {
                Ok(msg) => Ok(Some(msg)),
                Err(ChatStreamError::Aborted) => Err(DeepSeekError::Aborted),
                Err(ChatStreamError::Timeout) => {
                    Err(DeepSeekError::network(NetworkFailureKind::Timeout))
                }
                Err(ChatStreamError::IncompleteResponse) => Err(DeepSeekError::network(
                    NetworkFailureKind::IncompleteResponse,
                )),
                Err(other) => Err(DeepSeekError::Stream(other)),
            };
        }

        // Non-SSE JSON fallback.
        let raw = read_body_bytes(
            response.body,
            cancel,
            Some(self.config.request_timeout),
            MAX_STREAM_BYTES,
        )
        .await?;

        let value: Value = serde_json::from_slice(&raw).map_err(|_| {
            DeepSeekError::Stream(ChatStreamError::InvalidProviderResponse {
                label: PROVIDER_LABEL.to_string(),
            })
        })?;

        parse_whole_message(&value).map_err(DeepSeekError::Stream)
    }
}

/// Screen capture result supplied to [`DeepSeekSession::ask_turn`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameObservation {
    /// Screenshot data URI (`data:image/jpeg;base64,...` or `data:image/png;base64,...`).
    pub image_data_url: String,
    /// Optional supplemental textual hint attached alongside the screenshot.
    pub hint: Option<String>,
    /// Optional mode prompt replacing `"Updated screen after your actions."` on rounds > 0.
    pub mode_prompt: Option<String>,
    /// `true` when operating inside a zoomed close-up requiring a single-step batch.
    pub single_step_zoom: bool,
}

impl FrameObservation {
    /// Creates a plain screenshot observation with no extra hint or zoom mode.
    pub fn new(image_data_url: impl Into<String>) -> Self {
        Self {
            image_data_url: image_data_url.into(),
            hint: None,
            mode_prompt: None,
            single_step_zoom: false,
        }
    }
}

/// Result of validating a tool call's `steps` argument in [`DeepSeekTurnHooks::validate_steps`].
#[derive(Debug, Clone, PartialEq)]
pub enum ToolValidationOutcome {
    /// Plan is valid and ready to execute (or observe read-only when `read_only_box` is `true`).
    Execute {
        steps: Vec<Value>,
        fingerprints: Vec<StepFingerprint>,
        read_only_box: bool,
    },
    /// Plan is malformed and eligible for a single correction round (`InvalidPlan`).
    RecoverableInvalidPlan { message: String, hint: String },
    /// Plan or environment error is non-recoverable and terminates the turn immediately.
    Fatal(String),
}

/// Result of a completed [`DeepSeekSession`] turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnOutcome {
    pub answer: String,
    pub rounds: usize,
    pub acted: bool,
    pub desktop_as_text_hint_added: bool,
}

/// Host callbacks driving a multi-round [`DeepSeekSession`] turn.
pub trait DeepSeekTurnHooks: Send {
    /// Arms screen/target binding and input baseline before capturing a fresh screen.
    fn arm(&mut self) {}

    /// Reports live user-facing status (`"Looking…"`, `"Thinking…"`, or partial text).
    fn status(&mut self, _text: &str) {}

    /// Captures the current screen observation for round `round`.
    fn capture_frame<'a>(
        &'a mut self,
        round: usize,
    ) -> Pin<Box<dyn Future<Output = Result<FrameObservation, DeepSeekError>> + Send + 'a>>;

    /// Validates the parsed `steps` field of the first `desktop` tool call.
    fn validate_steps(
        &mut self,
        steps: Option<&Value>,
        single_step_zoom: bool,
        max_steps: usize,
    ) -> ToolValidationOutcome {
        validate_basic_steps(steps, if single_step_zoom { 1 } else { max_steps })
    }

    /// Executes validated desktop steps and returns the tool result text (defaults to `"Executed"`
    /// when empty).
    fn execute_steps<'a>(
        &'a mut self,
        steps: Vec<Value>,
    ) -> Pin<Box<dyn Future<Output = Result<String, DeepSeekError>> + Send + 'a>>;

    /// Invoked when the active turn is interrupted/cancelled.
    fn on_cancel(&mut self) {}
}

/// Built-in OpenSky desktop step validator covering batch-size bounds (`1..=max_steps`),
/// allowed actions, scroll bounds (`-3000..=3000`), basic shortcut validation, and step
/// fingerprinting for [`RepeatGuard`].
pub fn validate_basic_steps(steps: Option<&Value>, max_steps: usize) -> ToolValidationOutcome {
    let Some(arr) = steps.and_then(Value::as_array) else {
        return ToolValidationOutcome::RecoverableInvalidPlan {
            message: format!("Expected 1–{max_steps} actions"),
            hint: String::new(),
        };
    };
    if arr.is_empty() || arr.len() > max_steps {
        return ToolValidationOutcome::RecoverableInvalidPlan {
            message: format!("Expected 1–{max_steps} actions"),
            hint: String::new(),
        };
    }

    let mut fingerprints = Vec::with_capacity(arr.len());
    for step in arr {
        let Some(obj) = step.as_object() else {
            return ToolValidationOutcome::RecoverableInvalidPlan {
                message: "Unsupported action".to_string(),
                hint: "Use only the actions that the tool lists.".to_string(),
            };
        };
        let Some(action) = obj.get("action").and_then(Value::as_str) else {
            return ToolValidationOutcome::RecoverableInvalidPlan {
                message: "Unsupported action".to_string(),
                hint: "Use only the actions that the tool lists.".to_string(),
            };
        };
        if !DESKTOP_ACTIONS.contains(&action) {
            return ToolValidationOutcome::RecoverableInvalidPlan {
                message: "Unsupported action".to_string(),
                hint: "Use only the actions that the tool lists.".to_string(),
            };
        }

        if action == "scroll" {
            let valid_dy = obj
                .get("dy")
                .and_then(Value::as_i64)
                .is_some_and(|dy| (-3000..=3000).contains(&dy));
            if !valid_dy {
                return ToolValidationOutcome::RecoverableInvalidPlan {
                    message: "Invalid scroll amount".to_string(),
                    hint: "Scroll by an integer from -3000 to 3000.".to_string(),
                };
            }
        }

        let text_str = obj.get("text").and_then(Value::as_str);
        if action == "press" && !is_basic_supported_shortcut(text_str.unwrap_or("")) {
            return ToolValidationOutcome::RecoverableInvalidPlan {
                message: "Unsupported shortcut".to_string(),
                hint: "Use press for one key or chord such as down, enter, primary+l or primary+c."
                    .to_string(),
            };
        }

        let signature = step_signature(obj, action, text_str.unwrap_or_default());
        fingerprints.push(StepFingerprint {
            action: action.to_string(),
            text: text_str.map(ToString::to_string),
            signature,
        });
    }

    ToolValidationOutcome::Execute {
        steps: arr.clone(),
        fingerprints,
        read_only_box: false,
    }
}

fn is_basic_supported_shortcut(shortcut: &str) -> bool {
    let trimmed = shortcut.trim();
    if trimmed.is_empty() {
        return false;
    }
    let mut parts = [""; 5];
    let mut len = 0usize;
    for part in trimmed.split('+') {
        if len == parts.len() {
            return false;
        }
        parts[len] = part.trim();
        len += 1;
    }
    if len == 0 {
        return false;
    }
    let (modifiers, key) = (&parts[..len - 1], parts[len - 1]);
    let mods_ok = modifiers.iter().all(|m| {
        m.eq_ignore_ascii_case("primary")
            || m.eq_ignore_ascii_case("ctrl")
            || m.eq_ignore_ascii_case("alt")
            || m.eq_ignore_ascii_case("shift")
            || m.eq_ignore_ascii_case("meta")
    });
    if !mods_ok {
        return false;
    }
    if key.len() == 1 {
        let b = key.as_bytes()[0].to_ascii_lowercase();
        return b.is_ascii_lowercase()
            || b.is_ascii_digit()
            || matches!(b, b',' | b'.' | b'/' | b'=' | b'[' | b']' | b'-');
    }
    key.eq_ignore_ascii_case("space")
        || key.eq_ignore_ascii_case("enter")
        || key.eq_ignore_ascii_case("tab")
        || key.eq_ignore_ascii_case("escape")
        || key.eq_ignore_ascii_case("backspace")
        || key.eq_ignore_ascii_case("delete")
        || key.eq_ignore_ascii_case("home")
        || key.eq_ignore_ascii_case("end")
        || key.eq_ignore_ascii_case("left")
        || key.eq_ignore_ascii_case("right")
        || key.eq_ignore_ascii_case("up")
        || key.eq_ignore_ascii_case("down")
        || key.eq_ignore_ascii_case("pageup")
        || key.eq_ignore_ascii_case("pagedown")
}

fn step_signature(obj: &Map<String, Value>, action: &str, text: &str) -> String {
    let x = obj.get("x").and_then(Value::as_i64).unwrap_or_default();
    let y = obj.get("y").and_then(Value::as_i64).unwrap_or_default();
    let dy = obj.get("dy").and_then(Value::as_i64).unwrap_or_default();
    // Bucket coordinates to 25-unit cells to mirror OpenSky's `repeats` tolerance.
    format!("{action}:{}:{}:{dy}:{text}", x / 25, y / 25)
}

/// Stateful DeepSeek conversation and multi-round desktop turn session
/// (`DeepSeek extends WhisperGateway extends ChatCompletions`).
#[derive(Debug)]
pub struct DeepSeekSession<T = ReqwestDeepSeekTransport> {
    client: DeepSeekClient<T>,
    history: ConversationHistory,
    unfinished: Option<String>,
    closed: bool,
    active_cancel: Option<CancelHandle>,
}

impl DeepSeekSession<ReqwestDeepSeekTransport> {
    /// Creates a new DeepSeek session backed by [`ReqwestDeepSeekTransport`].
    pub fn new(config: DeepSeekConfig) -> Result<Self, DeepSeekError> {
        Ok(Self::from_client(DeepSeekClient::new(config)?))
    }
}

impl<T: DeepSeekTransport> DeepSeekSession<T> {
    /// Creates a new DeepSeek session wrapping an existing [`DeepSeekClient`].
    pub fn from_client(client: DeepSeekClient<T>) -> Self {
        Self {
            client,
            history: ConversationHistory::new(),
            unfinished: None,
            closed: false,
            active_cancel: None,
        }
    }

    /// Returns the underlying [`DeepSeekClient`].
    pub fn client(&self) -> &DeepSeekClient<T> {
        &self.client
    }

    /// Returns the rolling conversation history (capped at 8 messages, preserving
    /// `reasoning_content` once any reply carries reasoning).
    pub fn history(&self) -> &ConversationHistory {
        &self.history
    }

    /// Returns mutable access to the rolling conversation history.
    pub fn history_mut(&mut self) -> &mut ConversationHistory {
        &mut self.history
    }

    /// Returns `true` if [`Self::close`] has been called.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Returns the currently unfinished prompt, if any.
    pub fn unfinished_prompt(&self) -> Option<&str> {
        self.unfinished.as_deref()
    }

    /// Interrupts any active turn, records the interrupted marker in history when a turn
    /// was unfinished, and leaves the session ready for a follow-up request.
    pub fn interrupt(&mut self) {
        if let Some(prompt) = self.unfinished.take() {
            self.history
                .remember(Some(&prompt), INTERRUPTED_HISTORY_MARKER, None);
        }
        if let Some(handle) = self.active_cancel.take() {
            handle.cancel();
        }
    }

    /// Permanently closes the session, cancelling any active turn and clearing history.
    pub fn close(&mut self) {
        self.closed = true;
        if let Some(handle) = self.active_cancel.take() {
            handle.cancel();
        }
        self.history.clear();
        self.unfinished = None;
    }

    /// Runs a multi-round DeepSeek turn with the provided `hooks`.
    pub async fn ask_turn(
        &mut self,
        prompt: &str,
        dialogue: bool,
        desktop_tool: Option<&Value>,
        hooks: &mut dyn DeepSeekTurnHooks,
    ) -> Result<Option<TurnOutcome>, DeepSeekError> {
        self.ask_turn_with_cancel(prompt, dialogue, desktop_tool, None, hooks)
            .await
    }

    /// Runs a multi-round DeepSeek turn with an optional external [`CancelSignal`] so callers
    /// can interrupt an in-flight turn concurrently without holding `&mut self`.
    ///
    /// Returns `Ok(None)` when the session is closed or when the turn is cooperatively aborted
    /// (recording [`INTERRUPTED_HISTORY_MARKER`] into history so follow-up turns stay usable
    /// without leaking partial tool calls).
    pub async fn ask_turn_with_cancel(
        &mut self,
        prompt: &str,
        dialogue: bool,
        desktop_tool: Option<&Value>,
        external_cancel: Option<&CancelSignal>,
        hooks: &mut dyn DeepSeekTurnHooks,
    ) -> Result<Option<TurnOutcome>, DeepSeekError> {
        if self.closed {
            return Ok(None);
        }

        if let Some(prev) = self.active_cancel.take() {
            prev.cancel();
        }
        let (cancel_handle, internal_signal) = CancelHandle::pair();
        self.active_cancel = Some(cancel_handle);

        let effective_signal = external_cancel.unwrap_or(&internal_signal);
        let is_aborted = |sig: &CancelSignal| sig.is_cancelled() || internal_signal.is_cancelled();

        let mut messages = Vec::with_capacity(self.history.messages().len() + 2);
        let system_content = if self.client.config.preferences.is_empty() {
            self.client.config.system_prompt.clone()
        } else if self.client.config.system_prompt.is_empty() {
            self.client.config.preferences.clone()
        } else {
            format!(
                "{}\n{}",
                self.client.config.system_prompt, self.client.config.preferences
            )
        };
        messages.push(json!({
            "role": "system",
            "content": system_content,
        }));
        messages.extend(self.history.messages().iter().cloned());
        if dialogue {
            messages.push(json!({
                "role": "user",
                "content": prompt,
            }));
        }

        self.unfinished = Some(prompt.to_string());
        let mut seen_tool_ids: HashSet<String> = HashSet::new();
        let mut repeat_guard = RepeatGuard::new();
        let mut correction_round: Option<usize> = None;
        let mut single_step_zoom = false;
        let mut acted = false;
        let max_rounds = self.client.config.max_rounds;
        let max_steps = self.client.config.max_steps;

        for round in 0..max_rounds {
            let is_correction = correction_round == Some(round);
            if !is_correction {
                hooks.arm();
            }
            if !dialogue && !is_correction {
                hooks.status("Looking…");
                let frame = match hooks.capture_frame(round).await {
                    Ok(frame) => frame,
                    Err(err) => {
                        if is_aborted(effective_signal) || err.is_aborted() {
                            self.finish_interrupted(hooks);
                            return Ok(None);
                        }
                        self.unfinished = None;
                        self.active_cancel = None;
                        return Err(err);
                    }
                };
                if is_aborted(effective_signal) {
                    self.finish_interrupted(hooks);
                    return Ok(None);
                }
                single_step_zoom = frame.single_step_zoom;
                messages.push(build_vision_user_message(
                    round,
                    Some(prompt),
                    None,
                    frame.mode_prompt.as_deref(),
                    frame.hint.as_deref(),
                    &frame.image_data_url,
                ));
            }

            hooks.status("Thinking…");
            let response_res = self
                .client
                .send_chat_completion(
                    &messages,
                    dialogue,
                    desktop_tool,
                    Some(effective_signal),
                    |partial| {
                        if !is_aborted(effective_signal) {
                            hooks.status(partial);
                        }
                    },
                )
                .await;

            if is_aborted(effective_signal) {
                self.finish_interrupted(hooks);
                return Ok(None);
            }

            let step_outcome = match response_res {
                Ok(Some(message)) => {
                    if message
                        .reasoning_content
                        .as_deref()
                        .is_some_and(|r| !r.is_empty())
                    {
                        self.history.mark_thinking();
                    }
                    self.evaluate_assistant_message(
                        message,
                        &mut seen_tool_ids,
                        dialogue,
                        single_step_zoom,
                        max_steps,
                        acted,
                        is_correction,
                        hooks,
                    )
                }
                Ok(None) => Err(DeepSeekError::NoResponse),
                Err(err) => Err(err),
            };

            match step_outcome {
                Ok(RoundDecision::Answer {
                    mut text,
                    reasoning_content,
                }) => {
                    self.unfinished = None;
                    self.active_cancel = None;
                    self.history
                        .remember(Some(prompt), &text, reasoning_content.as_deref());
                    let hint_added = !dialogue && detect_desktop_plan_as_text(&text);
                    if hint_added {
                        text.push_str("\n\n");
                        text.push_str(DESKTOP_AS_TEXT_HINT);
                    }
                    return Ok(Some(TurnOutcome {
                        answer: text,
                        rounds: round + 1,
                        acted,
                        desktop_as_text_hint_added: hint_added,
                    }));
                }
                Ok(RoundDecision::CannotTell) => {
                    self.unfinished = None;
                    self.active_cancel = None;
                    self.history
                        .remember(Some(prompt), UNSURE_COMPLETION_MESSAGE, None);
                    return Ok(Some(TurnOutcome {
                        answer: UNSURE_COMPLETION_MESSAGE.to_string(),
                        rounds: round + 1,
                        acted,
                        desktop_as_text_hint_added: false,
                    }));
                }
                Ok(RoundDecision::Execute {
                    message,
                    calls,
                    steps,
                    fingerprints,
                    read_only_box,
                }) => {
                    if repeat_guard.should_bail(&fingerprints) {
                        self.unfinished = None;
                        self.active_cancel = None;
                        self.history
                            .remember(Some(prompt), UNSURE_COMPLETION_MESSAGE, None);
                        return Ok(Some(TurnOutcome {
                            answer: UNSURE_COMPLETION_MESSAGE.to_string(),
                            rounds: round + 1,
                            acted,
                            desktop_as_text_hint_added: false,
                        }));
                    }

                    let exec_result = if read_only_box {
                        "Read only. No input sent.".to_string()
                    } else {
                        match hooks.execute_steps(steps).await {
                            Ok(res) => res,
                            Err(err) => {
                                if is_aborted(effective_signal) || err.is_aborted() {
                                    self.finish_interrupted(hooks);
                                    return Ok(None);
                                }
                                self.unfinished = None;
                                self.active_cancel = None;
                                return Err(err);
                            }
                        }
                    };

                    if is_aborted(effective_signal) {
                        self.finish_interrupted(hooks);
                        return Ok(None);
                    }

                    if !read_only_box {
                        acted = true;
                    }
                    repeat_guard.record(fingerprints);

                    // Drop earlier screenshot/hint parts from the user message so old frames are
                    // not resent on subsequent rounds (`messages.at(-1).content.splice(1)`).
                    if let Some(content) = messages
                        .last_mut()
                        .and_then(|msg| msg.get_mut("content"))
                        .and_then(Value::as_array_mut)
                    {
                        content.truncate(1);
                    }

                    let assistant_json = serde_json::to_value(&message)
                        .map_err(|_| DeepSeekError::Stream(ChatStreamError::InvalidResponse))?;
                    messages.push(assistant_json);
                    if let Some(first_call) = calls.first() {
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": first_call.id,
                            "content": if exec_result.is_empty() { "Executed" } else { exec_result.as_str() },
                        }));
                    }
                    for extra_call in calls.iter().skip(1) {
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": extra_call.id,
                            "content": ONE_AT_A_TIME_TOOL_RESULT,
                        }));
                    }
                }
                Err(DeepSeekError::Stream(stream_err))
                    if !dialogue && !is_correction && stream_err.is_recoverable_plan() =>
                {
                    if let Some(correction_text) =
                        build_correction_prompt(&stream_err, single_step_zoom, max_steps)
                    {
                        // Allow one correction on the original screen binding; discard the rejected call.
                        correction_round = Some(round + 1);
                        if let Some(content) = messages
                            .last_mut()
                            .and_then(|msg| msg.get_mut("content"))
                            .and_then(Value::as_array_mut)
                        {
                            content.push(json!({
                                "type": "text",
                                "text": correction_text,
                            }));
                        }
                    } else {
                        self.unfinished = None;
                        self.active_cancel = None;
                        return Err(DeepSeekError::Stream(stream_err));
                    }
                }
                Err(err) => {
                    if is_aborted(effective_signal) || err.is_aborted() {
                        self.finish_interrupted(hooks);
                        return Ok(None);
                    }
                    self.unfinished = None;
                    self.active_cancel = None;
                    return Err(err);
                }
            }
        }

        self.unfinished = None;
        self.active_cancel = None;
        Err(DeepSeekError::LongPause)
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_assistant_message(
        &self,
        message: AssistantMessage,
        seen_tool_ids: &mut HashSet<String>,
        dialogue: bool,
        single_step_zoom: bool,
        max_steps: usize,
        acted: bool,
        is_correction: bool,
        hooks: &mut dyn DeepSeekTurnHooks,
    ) -> Result<RoundDecision, DeepSeekError> {
        let calls =
            validate_tool_calls(&message, seen_tool_ids, DEFAULT_TOOL_NAME, PROVIDER_LABEL)?
                .to_vec();

        if let Some(first_call) = calls.first() {
            if dialogue {
                return Err(DeepSeekError::Stream(ChatStreamError::wrong_call(None)));
            }
            let args = read_arguments(first_call).ok_or_else(|| {
                DeepSeekError::Stream(ChatStreamError::wrong_call(Some(&format!(
                    "Invalid tool arguments from {PROVIDER_LABEL}."
                ))))
            })?;
            match hooks.validate_steps(args.get("steps"), single_step_zoom, max_steps) {
                ToolValidationOutcome::Execute {
                    steps,
                    fingerprints,
                    read_only_box,
                } => Ok(RoundDecision::Execute {
                    message,
                    calls,
                    steps,
                    fingerprints,
                    read_only_box,
                }),
                ToolValidationOutcome::RecoverableInvalidPlan { message, hint } => {
                    Err(DeepSeekError::Stream(ChatStreamError::InvalidPlan {
                        message,
                        hint,
                    }))
                }
                ToolValidationOutcome::Fatal(msg) => Err(DeepSeekError::ActionFailed(msg)),
            }
        } else if let Some(answer) = message.non_empty_content() {
            let text = answer.to_string();
            Ok(RoundDecision::Answer {
                text,
                reasoning_content: message.reasoning_content,
            })
        } else if acted && is_correction {
            Ok(RoundDecision::CannotTell)
        } else {
            Err(DeepSeekError::Stream(ChatStreamError::no_answer()))
        }
    }

    fn finish_interrupted(&mut self, hooks: &mut dyn DeepSeekTurnHooks) {
        self.interrupt();
        hooks.on_cancel();
    }
}

enum RoundDecision {
    Answer {
        text: String,
        reasoning_content: Option<String>,
    },
    CannotTell,
    Execute {
        message: AssistantMessage,
        calls: Vec<ToolCall>,
        steps: Vec<Value>,
        fingerprints: Vec<StepFingerprint>,
        read_only_box: bool,
    },
}

async fn read_body_bytes(
    body: TransportBody,
    cancel: Option<&CancelSignal>,
    timeout: Option<Duration>,
    max_bytes: usize,
) -> Result<Vec<u8>, DeepSeekError> {
    let work = async move {
        match body {
            TransportBody::Bytes(bytes) => {
                if bytes.len() > max_bytes {
                    return Err(DeepSeekError::Stream(ChatStreamError::TooLarge));
                }
                Ok(bytes)
            }
            TransportBody::Stream(mut stream) => {
                let mut out = Vec::new();
                loop {
                    if cancel.is_some_and(CancelSignal::is_cancelled) {
                        return Err(DeepSeekError::Aborted);
                    }
                    let next = match cancel {
                        Some(sig) => {
                            tokio::select! {
                                biased;
                                _ = sig.cancelled() => return Err(DeepSeekError::Aborted),
                                item = stream.next() => item,
                            }
                        }
                        None => stream.next().await,
                    };
                    let Some(item) = next else {
                        break;
                    };
                    let chunk = item.map_err(|_| {
                        DeepSeekError::Stream(ChatStreamError::InvalidProviderResponse {
                            label: PROVIDER_LABEL.to_string(),
                        })
                    })?;
                    if out.len().saturating_add(chunk.len()) > max_bytes {
                        return Err(DeepSeekError::Stream(ChatStreamError::TooLarge));
                    }
                    out.extend_from_slice(&chunk);
                }
                if cancel.is_some_and(CancelSignal::is_cancelled) {
                    return Err(DeepSeekError::Aborted);
                }
                Ok(out)
            }
        }
    };

    match timeout {
        Some(limit) => match tokio::time::timeout(limit, work).await {
            Ok(res) => res,
            Err(_) => {
                if cancel.is_some_and(CancelSignal::is_cancelled) {
                    Err(DeepSeekError::Aborted)
                } else {
                    Err(DeepSeekError::network(NetworkFailureKind::Timeout))
                }
            }
        },
        None => work.await,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    use tokio::sync::{Notify, mpsc};

    use super::*;

    type HandlerFn =
        Box<dyn Fn(TransportRequest) -> Result<TransportResponse, DeepSeekError> + Send + Sync>;

    struct MockTransport {
        requests: Arc<Mutex<Vec<TransportRequest>>>,
        handler: HandlerFn,
    }

    impl MockTransport {
        fn new<F>(handler: F) -> (Self, Arc<Mutex<Vec<TransportRequest>>>)
        where
            F: Fn(TransportRequest) -> Result<TransportResponse, DeepSeekError>
                + Send
                + Sync
                + 'static,
        {
            let requests = Arc::new(Mutex::new(Vec::new()));
            let transport = Self {
                requests: Arc::clone(&requests),
                handler: Box::new(handler),
            };
            (transport, requests)
        }

        fn from_responses(
            responses: Vec<Result<TransportResponse, DeepSeekError>>,
        ) -> (Self, Arc<Mutex<Vec<TransportRequest>>>) {
            let queue = Arc::new(Mutex::new(VecDeque::from(responses)));
            Self::new(move |_| {
                queue
                    .lock()
                    .expect("queue lock")
                    .pop_front()
                    .unwrap_or_else(|| Ok(TransportResponse::json(&reply_text("Done"))))
            })
        }
    }

    impl DeepSeekTransport for MockTransport {
        fn send<'a>(
            &'a self,
            request: TransportRequest,
            cancel: Option<&'a CancelSignal>,
        ) -> Pin<Box<dyn Future<Output = Result<TransportResponse, DeepSeekError>> + Send + 'a>>
        {
            let recorded = request.clone();
            Box::pin(async move {
                if cancel.is_some_and(CancelSignal::is_cancelled) {
                    return Err(DeepSeekError::Aborted);
                }
                self.requests.lock().expect("requests lock").push(recorded);
                (self.handler)(request)
            })
        }
    }

    fn reply_text(content: &str) -> Value {
        json!({
            "choices": [{
                "message": { "content": content }
            }]
        })
    }

    fn reply_desktop(id: &str, steps: Value) -> Value {
        let args = json!({ "steps": steps }).to_string();
        json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": id,
                        "type": "function",
                        "function": {
                            "name": "desktop",
                            "arguments": args
                        }
                    }]
                }
            }]
        })
    }

    fn deepseek_tool_sse_parts() -> (String, String) {
        let mut pending = String::new();
        pending.push_str(": keep-alive\n\n");
        let events = [
            json!({
                "choices": [{
                    "index": 0,
                    "delta": { "role": "assistant", "content": "" },
                    "finish_reason": null
                }]
            }),
            json!({
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "id": "call_0",
                            "type": "function",
                            "function": {
                                "name": "desktop",
                                "arguments": "{\"steps\": [{\"action\""
                            }
                        }]
                    },
                    "finish_reason": null
                }]
            }),
            json!({
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "function": {
                                "arguments": ": \"click\", \"x\": 867, \"y\": 844, \"effect\": \"none\"}]}"
                            }
                        }]
                    },
                    "finish_reason": null
                }]
            }),
        ];
        for ev in events {
            pending.push_str(&format!("data: {ev}\n\n"));
        }
        let finish_event = json!({
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "tool_calls"
            }],
            "usage": { "prompt_tokens": 1253 }
        });
        let finish = format!("data: {finish_event}\n\n");
        (pending, finish)
    }

    #[derive(Default)]
    struct TestHooks {
        arms: usize,
        frames: usize,
        actions: Vec<(String, Vec<Value>)>,
        statuses: Vec<String>,
        cancelled: usize,
        fail_execute: Option<String>,
    }

    impl DeepSeekTurnHooks for TestHooks {
        fn arm(&mut self) {
            self.arms += 1;
        }

        fn status(&mut self, text: &str) {
            self.statuses.push(text.to_string());
        }

        fn capture_frame<'a>(
            &'a mut self,
            _round: usize,
        ) -> Pin<Box<dyn Future<Output = Result<FrameObservation, DeepSeekError>> + Send + 'a>>
        {
            self.frames += 1;
            let frame = format!("frame-{}", self.frames);
            Box::pin(async move { Ok(FrameObservation::new(frame)) })
        }

        fn execute_steps<'a>(
            &'a mut self,
            steps: Vec<Value>,
        ) -> Pin<Box<dyn Future<Output = Result<String, DeepSeekError>> + Send + 'a>> {
            let current_frame = format!("frame-{}", self.frames);
            if let Some(msg) = self.fail_execute.clone() {
                return Box::pin(async move { Err(DeepSeekError::ActionFailed(msg)) });
            }
            self.actions.push((current_frame, steps));
            Box::pin(async move { Ok("Executed".to_string()) })
        }

        fn on_cancel(&mut self) {
            self.cancelled += 1;
        }
    }

    #[test]
    fn validates_model_ids_and_array_capabilities() {
        assert!(valid_deepseek_model_id("deepseek-flash"));
        assert!(valid_deepseek_model_id("deepseek-a-vision"));
        assert!(valid_deepseek_model_id("org/model:v1.2_~beta"));
        assert!(!valid_deepseek_model_id(""));
        assert!(!valid_deepseek_model_id("bad id"));
        assert!(!valid_deepseek_model_id("bad\nid"));
        assert!(!valid_deepseek_model_id(&"a".repeat(MAX_MODEL_ID_LEN + 1)));

        assert!(has_capability(Some(&json!(["text", "image"])), "image"));
        assert!(!has_capability(Some(&json!("image")), "image"));
        assert!(!has_capability(Some(&json!({})), "image"));
        assert!(!has_capability(None, "image"));
    }

    #[test]
    fn validates_deepseek_keys_and_rejects_other_providers() {
        assert!(validate_deepseek_key("sk-0123456789abcdef").is_ok());

        for (key, expected) in [
            ("", "Enter your DeepSeek API key."),
            ("sk-or-v1-abc", "Choose OpenRouter for this key."),
            ("vck_abc", "Choose Vercel AI Gateway for this key."),
            ("vck-abc", "Choose Vercel AI Gateway for this key."),
            ("sk-tr-v1-abc", "Choose TrustedRouter for this key."),
            ("AIzaSyExample", "Choose Google for this key."),
            ("AQ.Example", "Choose Google for this key."),
            ("sk-proj-abc", "Choose OpenAI for this key."),
            ("sk-bad\r\nheader", "Check your DeepSeek API key."),
        ] {
            let err = validate_deepseek_key(key).expect_err("expected key rejection");
            assert_eq!(err.to_string(), expected, "key={key:?}");
        }
    }

    #[tokio::test]
    async fn model_list_keeps_only_image_models_and_sends_key() {
        let payload = json!({
            "data": [
                null,
                { "id": 17, "input_modalities": ["image"] },
                { "id": "bad id", "input_modalities": ["image"] },
                { "id": "wrong-input", "input_modalities": "image" },
                { "id": "deepseek-v4-pro", "input_modalities": ["text"] },
                { "id": "deepseek-flash", "input_modalities": ["text", "image"] },
                { "id": "broken", "input_modalities": {} },
                { "id": "deepseek-chat" },
                { "id": "deepseek-a-vision", "input_modalities": ["image", "text"] }
            ]
        });

        let (transport, requests) =
            MockTransport::from_responses(vec![Ok(TransportResponse::json(&payload))]);
        let models = fetch_deepseek_models_with_transport(
            "sk-deepseek",
            &transport,
            MODELS_ENDPOINT,
            MODEL_LIST_TIMEOUT,
        )
        .await
        .expect("model list");

        assert_eq!(
            models,
            vec![
                DeepSeekModel {
                    id: "deepseek-a-vision".to_string()
                },
                DeepSeekModel {
                    id: "deepseek-flash".to_string()
                },
            ]
        );

        {
            let recorded = requests.lock().expect("lock");
            assert_eq!(recorded.len(), 1);
            assert_eq!(recorded[0].method, HttpMethod::Get);
            assert_eq!(recorded[0].url, MODELS_ENDPOINT);
            assert!(recorded[0].reject_redirects);
            assert_eq!(recorded[0].timeout, MODEL_LIST_TIMEOUT);
            assert!(recorded[0].headers.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("authorization") && v == "Bearer sk-deepseek"
            }));
        }

        // Non-2xx produces DeepSeek model list unavailable.
        let (bad_transport, _) =
            MockTransport::from_responses(vec![Ok(TransportResponse::status_only(401))]);
        let err = fetch_deepseek_models_with_transport(
            "bad",
            &bad_transport,
            MODELS_ENDPOINT,
            MODEL_LIST_TIMEOUT,
        )
        .await
        .expect_err("expected 401 failure");
        assert_eq!(err, DeepSeekError::ModelListUnavailable);

        // Empty key returns [] without invoking transport.
        let (empty_transport, empty_reqs) =
            MockTransport::from_responses(vec![Ok(TransportResponse::status_only(500))]);
        let empty = fetch_deepseek_models_with_transport(
            "",
            &empty_transport,
            MODELS_ENDPOINT,
            MODEL_LIST_TIMEOUT,
        )
        .await
        .expect("empty key returns empty list");
        assert!(empty.is_empty());
        assert!(empty_reqs.lock().expect("lock").is_empty());
    }

    #[tokio::test]
    async fn deepseek_sends_model_image_and_tool_with_thinking_disabled() {
        let (transport, requests) = MockTransport::from_responses(vec![Ok(
            TransportResponse::json(&reply_text("A browser window")),
        )]);
        let client = DeepSeekClient::with_transport(DeepSeekConfig::new("sk-deepseek"), transport);
        assert_eq!(client.label(), "DeepSeek");
        assert_eq!(client.voice_sample_rate(), WHISPER_SAMPLE_RATE);
        assert!(client.stream_enabled());

        let mut session = DeepSeekSession::from_client(client);
        let mut hooks = TestHooks::default();
        let outcome = session
            .ask_turn("What is on my screen?", false, None, &mut hooks)
            .await
            .expect("turn ok")
            .expect("completed");

        assert_eq!(outcome.answer, "A browser window");
        assert_eq!(outcome.rounds, 1);

        let recorded = requests.lock().expect("lock");
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].url, CHAT_COMPLETIONS_ENDPOINT);
        assert!(recorded[0].reject_redirects);
        assert!(
            recorded[0]
                .headers
                .iter()
                .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v == "Bearer sk-deepseek")
        );

        let body: Value =
            serde_json::from_slice(recorded[0].body.as_deref().expect("body")).expect("json");
        assert_eq!(body["model"], "deepseek-flash");
        assert_eq!(body["stream"], true);
        assert_eq!(body["thinking"], json!({ "type": "disabled" }));
        assert!(body.get("parallel_tool_calls").is_none());
        assert_eq!(body["tools"][0]["function"]["name"], "desktop");
        let last_msg = body["messages"]
            .as_array()
            .and_then(|arr| arr.last())
            .expect("last message");
        assert_eq!(last_msg["content"][1]["type"], "image_url");
    }

    #[tokio::test]
    async fn streamed_tool_call_runs_once_after_stream_completes() {
        let (pending, finish) = deepseek_tool_sse_parts();
        let full_sse = format!("{pending}{finish}data: [DONE]\n\n");

        let (transport, _) = MockTransport::from_responses(vec![
            Ok(TransportResponse::sse_bytes(full_sse)),
            Ok(TransportResponse::json(&reply_text("Saved"))),
        ]);
        let client = DeepSeekClient::with_transport(DeepSeekConfig::new("sk-deepseek"), transport);
        let mut session = DeepSeekSession::from_client(client);
        let mut hooks = TestHooks::default();

        let outcome = session
            .ask_turn("Click Save", false, None, &mut hooks)
            .await
            .expect("turn ok")
            .expect("completed");

        assert_eq!(outcome.answer, "Saved");
        assert!(outcome.acted);
        assert_eq!(hooks.actions.len(), 1);
        assert_eq!(
            hooks.actions[0].1,
            vec![json!({
                "action": "click",
                "x": 867,
                "y": 844,
                "effect": "none"
            })]
        );
    }

    #[tokio::test]
    async fn streamed_click_without_finish_reason_sends_no_input() {
        let (pending, _finish) = deepseek_tool_sse_parts();
        let (transport, _) =
            MockTransport::from_responses(vec![Ok(TransportResponse::sse_bytes(pending))]);
        let client = DeepSeekClient::with_transport(DeepSeekConfig::new("sk-deepseek"), transport);
        let mut session = DeepSeekSession::from_client(client);
        let mut hooks = TestHooks::default();

        let err = session
            .ask_turn("Click Save", false, None, &mut hooks)
            .await
            .expect_err("expected incomplete response");

        assert!(hooks.actions.is_empty());
        assert!(err.user_message().contains("DeepSeek ended early"));
    }

    #[tokio::test]
    async fn interrupting_queued_click_discards_it_and_leaves_next_turn_usable() {
        let (pending, finish) = deepseek_tool_sse_parts();
        let (tx, rx) = mpsc::channel::<Result<Vec<u8>, String>>(4);
        let pulled_pending = Arc::new(Notify::new());
        let pulled_clone = Arc::clone(&pulled_pending);

        tx.send(Ok(pending.into_bytes()))
            .await
            .expect("send pending");

        let sse_stream: TransportByteStream = Box::pin(stream::unfold(
            (rx, pulled_clone, false),
            |(mut rx, notify, notified)| async move {
                let item = rx.recv().await?;
                if !notified {
                    notify.notify_one();
                }
                Some((item, (rx, notify, true)))
            },
        ));

        let (transport, requests) = MockTransport::from_responses(vec![
            Ok(TransportResponse::sse_stream(sse_stream)),
            Ok(TransportResponse::json(&reply_text("A blank page"))),
        ]);
        let client = DeepSeekClient::with_transport(DeepSeekConfig::new("sk-deepseek"), transport);
        let mut session = DeepSeekSession::from_client(client);
        let mut hooks = TestHooks::default();

        let (cancel_handle, cancel_signal) = CancelHandle::pair();
        let cancel_task = tokio::spawn(async move {
            pulled_pending.notified().await;
            // Enqueue finish chunk and immediately interrupt before it can execute.
            let _ = tx.send(Ok(finish.into_bytes())).await;
            cancel_handle.cancel();
        });

        let first = session
            .ask_turn_with_cancel("Click Save", false, None, Some(&cancel_signal), &mut hooks)
            .await
            .expect("aborted cleanly");
        cancel_task.await.expect("cancel task");
        assert!(first.is_none());
        assert!(hooks.actions.is_empty());
        assert_eq!(hooks.cancelled, 1);

        // Next turn succeeds cleanly and includes the interrupted marker without partial tool_calls.
        let second = session
            .ask_turn("Describe the page", false, None, &mut hooks)
            .await
            .expect("second turn ok")
            .expect("second turn completed");
        assert_eq!(second.answer, "A blank page");
        assert!(hooks.actions.is_empty());

        let recorded = requests.lock().expect("lock");
        assert_eq!(recorded.len(), 2);
        let second_body: Value =
            serde_json::from_slice(recorded[1].body.as_deref().expect("body")).expect("json");
        let second_text = second_body.to_string();
        assert!(!second_text.contains("tool_calls"));
        assert!(!second_text.contains("call_0"));
        let roles: Vec<&str> = second_body["messages"]
            .as_array()
            .expect("messages")
            .iter()
            .filter_map(|m| m.get("role").and_then(Value::as_str))
            .collect();
        assert_eq!(roles, vec!["system", "user", "assistant", "user"]);
        let interrupted_msg = second_body["messages"][2]["content"]
            .as_str()
            .expect("interrupted content");
        assert!(interrupted_msg.contains("interrupted"));
        assert!(interrupted_msg.contains("only if the next request"));
    }

    #[tokio::test]
    async fn corrects_batch_size_once_on_original_screen() {
        let step = json!({ "action": "scroll", "dy": 90, "effect": "none" });
        let too_many: Vec<Value> = (0..9).map(|_| step.clone()).collect();

        for invalid in [Value::Array(vec![]), Value::Array(too_many)] {
            let (transport, requests) = MockTransport::from_responses(vec![
                Ok(TransportResponse::json(&reply_desktop("bad", invalid))),
                Ok(TransportResponse::json(&reply_desktop(
                    "fixed",
                    Value::Array(vec![step.clone()]),
                ))),
                Ok(TransportResponse::json(&reply_text("Done"))),
            ]);
            let client =
                DeepSeekClient::with_transport(DeepSeekConfig::new("sk-deepseek"), transport);
            let mut session = DeepSeekSession::from_client(client);
            let mut hooks = TestHooks::default();

            let outcome = session
                .ask_turn("Scroll down", false, None, &mut hooks)
                .await
                .expect("turn ok")
                .expect("completed");

            assert_eq!(outcome.answer, "Done");
            assert_eq!(hooks.frames, 2);
            assert_eq!(hooks.arms, 2);
            assert_eq!(
                hooks.actions,
                vec![("frame-1".to_string(), vec![step.clone()])]
            );

            let recorded = requests.lock().expect("lock");
            assert_eq!(recorded.len(), 3);
            let body0: Value =
                serde_json::from_slice(recorded[0].body.as_deref().unwrap()).unwrap();
            let body1: Value =
                serde_json::from_slice(recorded[1].body.as_deref().unwrap()).unwrap();
            let body2: Value =
                serde_json::from_slice(recorded[2].body.as_deref().unwrap()).unwrap();

            let c0 = body0["messages"].as_array().unwrap().last().unwrap()["content"]
                .as_array()
                .unwrap();
            let c1 = body1["messages"].as_array().unwrap().last().unwrap()["content"]
                .as_array()
                .unwrap();
            assert_eq!(&c1[..c1.len() - 1], c0.as_slice());
            assert!(
                c1.last().unwrap()["text"]
                    .as_str()
                    .unwrap()
                    .contains("1 to 8")
            );
            assert_eq!(
                body2["messages"].as_array().unwrap().last().unwrap()["content"]
                    .as_array()
                    .unwrap()
                    .last()
                    .unwrap()["image_url"]["url"],
                "frame-2"
            );
        }
    }

    #[tokio::test]
    async fn enforces_single_correction_and_rejects_duplicate_tool_ids() {
        let cases: Vec<(Value, &str, &str)> = vec![
            (json!([]), "new", "Expected 1–8 actions"),
            (json!([]), "first", "Duplicate tool request"),
            (
                json!([{ "action": "scroll", "effect": "none", "dy": 4000 }]),
                "new",
                "Invalid scroll amount",
            ),
            (json!("[]"), "new", "Expected 1–8 actions"),
            (
                json!([{ "action": "press", "effect": "none", "text": "f5" }]),
                "new",
                "Unsupported shortcut",
            ),
        ];

        for (bad_steps, second_id, expected_substr) in cases {
            let (transport, requests) = MockTransport::from_responses(vec![
                Ok(TransportResponse::json(&reply_desktop(
                    "first",
                    bad_steps.clone(),
                ))),
                Ok(TransportResponse::json(&reply_desktop(
                    second_id, bad_steps,
                ))),
            ]);
            let client =
                DeepSeekClient::with_transport(DeepSeekConfig::new("sk-deepseek"), transport);
            let mut session = DeepSeekSession::from_client(client);
            let mut hooks = TestHooks::default();

            let err = session
                .ask_turn("Scroll down", false, None, &mut hooks)
                .await
                .expect_err("expected failure on second bad call");
            assert_eq!(requests.lock().expect("lock").len(), 2);
            assert!(
                err.user_message().contains(expected_substr),
                "expected {:?} in {:?}",
                expected_substr,
                err.user_message()
            );
        }
    }

    #[tokio::test]
    async fn counts_correction_toward_20_round_limit() {
        let counter = Arc::new(Mutex::new(0usize));
        let counter_clone = Arc::clone(&counter);
        let (transport, _) = MockTransport::new(move |_| {
            let mut n = counter_clone.lock().expect("lock");
            *n += 1;
            let call_num = *n;
            let steps = if call_num == 2 {
                json!([])
            } else {
                json!([{ "action": "wait", "effect": "none" }])
            };
            Ok(TransportResponse::json(&reply_desktop(
                &format!("call-{call_num}"),
                steps,
            )))
        });

        let client = DeepSeekClient::with_transport(DeepSeekConfig::new("sk-deepseek"), transport);
        let mut session = DeepSeekSession::from_client(client);
        let mut hooks = TestHooks::default();

        let err = session
            .ask_turn("Wait for the page", false, None, &mut hooks)
            .await
            .expect_err("expected long pause");

        assert_eq!(err, DeepSeekError::LongPause);
        assert_eq!(*counter.lock().expect("lock"), 20);
        assert_eq!(hooks.actions.len(), 19);
    }

    #[tokio::test]
    async fn http_failures_name_deepseek() {
        for (status, expected) in [
            (401, "Check your DeepSeek API key."),
            (402, "DeepSeek needs more credits."),
            (429, "DeepSeek rate limit reached. Try again shortly."),
            (500, "DeepSeek returned 500."),
        ] {
            let (transport, _) =
                MockTransport::from_responses(vec![Ok(TransportResponse::status_only(status))]);
            let client =
                DeepSeekClient::with_transport(DeepSeekConfig::new("sk-deepseek"), transport);
            let mut session = DeepSeekSession::from_client(client);
            let mut hooks = TestHooks::default();

            let err = session
                .ask_turn("What is this?", false, None, &mut hooks)
                .await
                .expect_err("expected http failure");
            assert_eq!(err.user_message(), expected);
        }
    }

    #[tokio::test]
    async fn preserves_reasoning_content_in_history_when_model_thinks() {
        let first_reply = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "First answer",
                    "reasoning_content": "Internal thought"
                }
            }]
        });
        let (transport, requests) = MockTransport::from_responses(vec![
            Ok(TransportResponse::json(&first_reply)),
            Ok(TransportResponse::json(&reply_text("Second answer"))),
        ]);
        let client = DeepSeekClient::with_transport(DeepSeekConfig::new("sk-deepseek"), transport);
        let mut session = DeepSeekSession::from_client(client);
        let mut hooks = TestHooks::default();

        session
            .ask_turn("One", true, None, &mut hooks)
            .await
            .expect("first turn");
        session
            .ask_turn("Two", true, None, &mut hooks)
            .await
            .expect("second turn");

        let recorded = requests.lock().expect("lock");
        let second_body: Value =
            serde_json::from_slice(recorded[1].body.as_deref().unwrap()).unwrap();
        assert_eq!(
            second_body["messages"][2]["reasoning_content"],
            "Internal thought"
        );
        // Dialogue mode omits `tools`.
        assert!(second_body.get("tools").is_none());
    }

    #[tokio::test]
    async fn target_change_during_correction_aborts_with_action_error() {
        let (transport, requests) = MockTransport::from_responses(vec![
            Ok(TransportResponse::json(&reply_desktop("bad", json!([])))),
            Ok(TransportResponse::json(&reply_desktop(
                "late",
                json!([{ "action": "click", "x": 5, "y": 10, "effect": "none" }]),
            ))),
        ]);
        let client = DeepSeekClient::with_transport(DeepSeekConfig::new("sk-deepseek"), transport);
        let mut session = DeepSeekSession::from_client(client);
        let mut hooks = TestHooks {
            fail_execute: Some("Paused · The target changed. Ask again.".to_string()),
            ..TestHooks::default()
        };

        let err = session
            .ask_turn("Click the button", false, None, &mut hooks)
            .await
            .expect_err("expected target change failure");
        assert_eq!(requests.lock().expect("lock").len(), 2);
        assert_eq!(
            err.user_message(),
            "Paused · The target changed. Ask again."
        );
    }
}
