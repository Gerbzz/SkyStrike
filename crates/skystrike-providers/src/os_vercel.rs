//! Pure-Rust Vercel AI Gateway, Custom Gateway, and Whisper-backed Chat Completions
//! adapter ported from OpenSky (`opensky/app/vercel.js`).
//!
//! Covers:
//! - Public catalog discovery (`gateway_models` / `gateway_models_with_transport`) against
//!   `https://ai-gateway.vercel.sh/v1/models` with **no** `Authorization` header,
//!   redirects disabled (`redirect::Policy::none()`), an 8 s timeout, and strict
//!   filtering for valid vision + text-output + tool-capable non-batch language models.
//! - [`WhisperGateway`]: shared base for Chat Completions providers that transcribe
//!   16 kHz mono PCM speech through a local Whisper service without ever leaking API
//!   keys to loopback speech endpoints or into raw transport error messages.
//! - [`VercelGateway`]: streaming Vercel AI Gateway adapter (`AI_GATEWAY_API_KEY`,
//!   `https://ai-gateway.vercel.sh/v1/chat/completions`, key-prefix checks).
//! - [`CustomGateway`]: OpenAI-compatible gateway adapter backed by
//!   [`crate::os_gateway_url::normalize_base_url`] and
//!   [`crate::os_gateway_url::chat_completions_path`] (Azure OpenAI resource roots
//!   resolve to `/openai/v1/chat/completions` while preserving credential binding to
//!   the normalized root) with optional API key authentication.

use std::cmp::Ordering;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use reqwest::redirect::Policy;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

use crate::ProviderError;
use crate::os_chat_stream::{
    AssistantMessage, CancelSignal, ChatStreamError, ConversationHistory, DEFAULT_REQUEST_TIMEOUT,
    NetworkFailureKind, format_network_failure, read_reqwest_response,
};
use crate::os_gateway_url::{GatewayUrlError, chat_completions_path, normalize_base_url};

/// Base URL for the Vercel AI Gateway OpenAI-compatible API.
pub const VERCEL_BASE_URL: &str = "https://ai-gateway.vercel.sh/v1";

/// Public catalog endpoint listing models served by Vercel AI Gateway.
pub const VERCEL_MODELS_ENDPOINT: &str = "https://ai-gateway.vercel.sh/v1/models";

/// Chat Completions endpoint for Vercel AI Gateway.
pub const VERCEL_CHAT_ENDPOINT: &str = "https://ai-gateway.vercel.sh/v1/chat/completions";

/// User-facing label for Vercel AI Gateway.
pub const VERCEL_LABEL: &str = "Vercel AI Gateway";

/// User-facing label for custom OpenAI-compatible gateways.
pub const CUSTOM_GATEWAY_LABEL: &str = "Custom gateway";

/// Default model identifier for Vercel AI Gateway.
pub const VERCEL_DEFAULT_MODEL: &str = "openai/gpt-6.1-terra";

/// Environment variable supplying a Vercel AI Gateway API key.
pub const VERCEL_API_KEY_ENV: &str = "AI_GATEWAY_API_KEY";

/// Environment variable supplying a custom gateway API key.
pub const CUSTOM_API_KEY_ENV: &str = "OPENSKY_CUSTOM_API_KEY";

/// Environment variable supplying a custom gateway base URL.
pub const CUSTOM_BASE_URL_ENV: &str = "OPENSKY_CUSTOM_BASE_URL";

/// Expected PCM sample rate for local Whisper transcription (`16 kHz`).
pub const WHISPER_SAMPLE_RATE: u32 = 16_000;

/// Timeout enforced when fetching the public Vercel AI Gateway model catalog (`8 s`).
pub const CATALOG_TIMEOUT: Duration = Duration::from_secs(8);

/// Maximum body size accepted when reading the public model catalog (`8 MiB`).
pub const MAX_CATALOG_BYTES: usize = 8 * 1024 * 1024;

/// Maximum model identifier length for Vercel and other hosted providers.
pub const MAX_MODEL_ID_LEN: usize = 160;

/// Maximum model identifier length for custom OpenAI-compatible gateways.
pub const MAX_CUSTOM_MODEL_ID_LEN: usize = 256;

/// Errors returned by Vercel AI Gateway catalog discovery and gateway operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum VercelGatewayError {
    /// Non-2xx response or unreadable catalog payload from Vercel AI Gateway.
    #[error("Vercel AI Gateway model list unavailable.")]
    CatalogUnavailable,

    /// Response exceeded [`MAX_CATALOG_BYTES`].
    #[error("Vercel AI Gateway model list was too large.")]
    CatalogTooLarge,

    /// API key contained characters invalid for an HTTP header (e.g. CR/LF).
    /// Deliberately omits the raw key value.
    #[error("Invalid {label} API key format.")]
    InvalidApiKey { label: String },

    /// Supplied key belongs to a different provider or has an unsupported prefix.
    #[error("{0}")]
    RejectedApiKey(&'static str),

    /// Invalid custom gateway base URL.
    #[error(transparent)]
    InvalidBaseUrl(#[from] GatewayUrlError),

    /// HTTP client construction failure.
    #[error("Could not initialize HTTP client for {label}.")]
    ClientInit { label: String },

    /// Sanitized network/transport error safe to show to end users.
    #[error("{message}")]
    Network {
        kind: NetworkFailureKind,
        message: String,
    },

    /// Streaming, SSE, HTTP-status, or response validation failure.
    #[error(transparent)]
    Stream(#[from] ChatStreamError),

    /// Request cancelled by caller.
    #[error("The request was cancelled.")]
    Aborted,

    /// Local Whisper transcription failed or was unavailable.
    #[error("{0}")]
    Voice(String),
}

impl VercelGatewayError {
    /// Builds a sanitized network error using [`format_network_failure`].
    pub fn network(kind: NetworkFailureKind, label: &str) -> Self {
        Self::Network {
            kind,
            message: format_network_failure(kind, label),
        }
    }

    /// Maps an HTTP status code to the actionable error message used by OpenSky gateways.
    pub fn from_http_status(status: u16, label: &str) -> Self {
        Self::Stream(ChatStreamError::from_http_status(status, label))
    }
}

impl From<VercelGatewayError> for ProviderError {
    fn from(err: VercelGatewayError) -> Self {
        match err {
            VercelGatewayError::InvalidApiKey { .. } | VercelGatewayError::RejectedApiKey(_) => {
                Self::Config(err.to_string())
            }
            VercelGatewayError::InvalidBaseUrl(inner) => inner.into(),
            other => Self::Transport(other.to_string()),
        }
    }
}

/// One model entry returned by the Vercel AI Gateway public catalog.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GatewayModel {
    pub id: String,
}

/// Returns `true` if `list` is a JSON array containing the exact string `name`.
///
/// Mirrors OpenSky's `hasCapability`: strings also support substring search in JS,
/// so non-array JSON values (including strings and objects) are always rejected.
pub fn has_capability(list: Option<&Value>, name: &str) -> bool {
    match list.and_then(Value::as_array) {
        Some(items) => items.iter().any(|item| item.as_str() == Some(name)),
        None => false,
    }
}

/// Returns `true` if `id` ends with a batch-only suffix (`-batch`, `:batch`, or `/batch`).
pub fn is_batch_model_id(id: &str) -> bool {
    id.ends_with("-batch") || id.ends_with(":batch") || id.ends_with("/batch")
}

/// Validates a Vercel AI Gateway model identifier (`^[~a-zA-Z0-9._:/-]{1,160}$`).
pub fn valid_vercel_model_id(model: &str) -> bool {
    if model.is_empty() || model.len() > MAX_MODEL_ID_LEN {
        return false;
    }
    model
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'~' | b'.' | b'_' | b':' | b'/' | b'-'))
}

/// Validates a custom OpenAI-compatible gateway model identifier.
///
/// Mirrors OpenSky's `validModel("custom", model)`: must be non-empty after trimming,
/// at most 256 Unicode scalar values, and contain no Unicode control characters.
pub fn valid_custom_model_id(model: &str) -> bool {
    if model.trim().is_empty() {
        return false;
    }
    let mut len = 0usize;
    for ch in model.chars() {
        if ch.is_control() {
            return false;
        }
        len += 1;
        if len > MAX_CUSTOM_MODEL_ID_LEN {
            return false;
        }
    }
    len > 0
}

/// Returns `true` if `key` carries Vercel AI Gateway's key prefix (`vck_` or `vck-`).
pub fn is_vercel_key_prefix(key: &str) -> bool {
    key.starts_with("vck_") || key.starts_with("vck-")
}

/// Validates that `key` is acceptable for Vercel AI Gateway (rejecting empty keys and
/// obvious OpenAI/OpenRouter/Google/Vercel-platform token prefixes).
pub fn validate_vercel_key(key: &str) -> Result<(), VercelGatewayError> {
    if key.is_empty() {
        return Err(VercelGatewayError::RejectedApiKey(
            "Enter your Vercel AI Gateway API key.",
        ));
    }
    if key.starts_with("sk-")
        || key.starts_with("AIza")
        || key.starts_with("AQ.")
        || key.starts_with("vcp_")
    {
        return Err(VercelGatewayError::RejectedApiKey(
            "Use a Vercel AI Gateway API key.",
        ));
    }
    Ok(())
}

/// Locale-style comparison matching JS `String.prototype.localeCompare` ordering for
/// ASCII model IDs (case-insensitive primary order, lowercase before uppercase tie-break).
fn compare_model_id(a: &str, b: &str) -> Ordering {
    let mut case_tie = Ordering::Equal;
    for (ca, cb) in a.chars().zip(b.chars()) {
        let la = ca.to_ascii_lowercase();
        let lb = cb.to_ascii_lowercase();
        if la != lb {
            return la.cmp(&lb);
        }
        if case_tie.is_eq() && ca != cb {
            // In JS `en` localeCompare, lowercase sorts before uppercase ('a' < 'A').
            case_tie = cb.cmp(&ca);
        }
    }
    a.len().cmp(&b.len()).then(case_tie)
}

/// Filters raw Vercel `/v1/models` `data` entries to vision + text-output + tool-capable
/// non-batch language models, returning sorted [`GatewayModel`] records.
pub fn filter_gateway_models(data: &[Value]) -> Vec<GatewayModel> {
    let mut models: Vec<GatewayModel> = data
        .iter()
        .filter_map(|entry| {
            let obj = entry.as_object()?;
            let id = obj.get("id")?.as_str()?;
            if !valid_vercel_model_id(id) {
                return None;
            }
            if obj.get("type").and_then(Value::as_str) != Some("language") {
                return None;
            }
            let modalities = obj.get("modalities").and_then(Value::as_object)?;
            if !has_capability(modalities.get("input"), "image")
                || !has_capability(modalities.get("output"), "text")
            {
                return None;
            }
            let supports_tools = match obj.get("supported_parameters") {
                None | Some(Value::Null) => has_capability(obj.get("tags"), "tool-use"),
                Some(params) => has_capability(Some(params), "tools"),
            };
            if !supports_tools || is_batch_model_id(id) {
                return None;
            }
            Some(GatewayModel { id: id.to_string() })
        })
        .collect();
    models.sort_by(|a, b| compare_model_id(&a.id, &b.id));
    models
}

/// Parses a JSON response body from `/v1/models` into filtered [`GatewayModel`] entries.
pub fn parse_gateway_models_response(
    body: &Value,
) -> Result<Vec<GatewayModel>, VercelGatewayError> {
    let data = body
        .get("data")
        .and_then(Value::as_array)
        .ok_or(VercelGatewayError::CatalogUnavailable)?;
    Ok(filter_gateway_models(data))
}

/// Request descriptor handed to a [`CatalogTransport`] implementation.
#[derive(Debug, Clone)]
pub struct CatalogRequest {
    pub url: String,
    pub timeout: Duration,
    /// Always `false` for public catalog fetches so redirects cannot exfiltrate or reroute.
    pub allow_redirects: bool,
    /// Always empty for Vercel's public catalog so no API credentials are ever sent.
    pub headers: HeaderMap,
}

/// Response returned by a [`CatalogTransport`] implementation.
#[derive(Debug, Clone)]
pub struct CatalogResponse {
    pub status: u16,
    pub body: Vec<u8>,
}

/// Boxed `Send` future returned by async transport traits in this module.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Transport abstraction for fetching the public Vercel AI Gateway model catalog.
pub trait CatalogTransport: Send + Sync {
    /// Executes the catalog GET request without following redirects.
    fn get_catalog<'a>(
        &'a self,
        request: CatalogRequest,
    ) -> BoxFuture<'a, Result<CatalogResponse, VercelGatewayError>>;
}

/// Default `reqwest`-backed [`CatalogTransport`] enforcing no redirects and bounded body reads.
#[derive(Debug, Default, Clone, Copy)]
pub struct ReqwestCatalogTransport;

impl CatalogTransport for ReqwestCatalogTransport {
    fn get_catalog<'a>(
        &'a self,
        request: CatalogRequest,
    ) -> BoxFuture<'a, Result<CatalogResponse, VercelGatewayError>> {
        Box::pin(async move {
            let client = build_gateway_http_client(request.timeout, VERCEL_LABEL)?;
            let mut builder = client.get(&request.url);
            if !request.headers.is_empty() {
                builder = builder.headers(request.headers);
            }
            let response = builder.send().await.map_err(|err| {
                VercelGatewayError::network(classify_reqwest_error(&err), VERCEL_LABEL)
            })?;
            let status = response.status().as_u16();
            if !(200..300).contains(&status) {
                return Err(VercelGatewayError::CatalogUnavailable);
            }
            let body = read_bounded_body(response, MAX_CATALOG_BYTES).await?;
            Ok(CatalogResponse { status, body })
        })
    }
}

/// Fetches and filters the public Vercel AI Gateway model catalog using a custom transport.
///
/// Guarantees:
/// - Requests `https://ai-gateway.vercel.sh/v1/models`
/// - Enforces [`CATALOG_TIMEOUT`] (8 s)
/// - Disables redirects (`allow_redirects = false`)
/// - Sends no `Authorization` or custom headers
pub async fn gateway_models_with_transport<T: CatalogTransport>(
    transport: &T,
) -> Result<Vec<GatewayModel>, VercelGatewayError> {
    let request = CatalogRequest {
        url: VERCEL_MODELS_ENDPOINT.to_string(),
        timeout: CATALOG_TIMEOUT,
        allow_redirects: false,
        headers: HeaderMap::new(),
    };
    let response = transport.get_catalog(request).await?;
    if !(200..300).contains(&response.status) {
        return Err(VercelGatewayError::CatalogUnavailable);
    }
    if response.body.len() > MAX_CATALOG_BYTES {
        return Err(VercelGatewayError::CatalogTooLarge);
    }
    let json: Value = serde_json::from_slice(&response.body)
        .map_err(|_| VercelGatewayError::CatalogUnavailable)?;
    parse_gateway_models_response(&json)
}

/// Fetches and filters the public Vercel AI Gateway model catalog over HTTPS.
pub async fn gateway_models() -> Result<Vec<GatewayModel>, VercelGatewayError> {
    gateway_models_with_transport(&ReqwestCatalogTransport).await
}

/// Local Whisper transcription transport used by [`WhisperGateway`].
pub trait WhisperTransport: Send + Sync {
    /// Verifies that the local Whisper server is reachable and ready.
    fn check_ready<'a>(
        &'a self,
        signal: Option<&'a CancelSignal>,
    ) -> BoxFuture<'a, Result<(), VercelGatewayError>>;

    /// Transcribes mono 16 kHz WAV bytes locally using the configured language token.
    ///
    /// Implementations must never attach hosted provider API keys or follow redirects.
    fn transcribe<'a>(
        &'a self,
        wav_bytes: &'a [u8],
        language: &'a str,
        signal: Option<&'a CancelSignal>,
    ) -> BoxFuture<'a, Result<String, VercelGatewayError>>;
}

/// Optional callback matching OpenSky's `complete(text, shortcuts, language)` heuristic,
/// determining whether a partial local transcript is already a complete built-in command.
pub trait SpeechCompletionHook: Send + Sync {
    /// Returns `true` when `text` can execute after a short pause without waiting for AI.
    fn is_complete(&self, text: &str, language: &str) -> bool;
}

/// Output of a local Whisper transcription turn on a [`WhisperGateway`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalTranscript {
    /// Cleaned transcript text produced by local Whisper.
    pub text: String,
    /// Whether the supplied [`SpeechCompletionHook`] classified the text as a complete built-in command.
    pub complete_builtin: bool,
}

/// Shared base configuration and turn helpers for Chat Completions gateways that use
/// local 16 kHz Whisper speech recognition.
///
/// Mirrors OpenSky's `WhisperGateway` (extending `ChatCompletions`):
/// - Audio is transcribed strictly locally at [`WHISPER_SAMPLE_RATE`] (16 kHz) with zero
///   API key headers.
/// - Text requests authenticate with an optional `Authorization: Bearer <key>` header.
/// - Redirects are disabled on all HTTP clients.
/// - Errors are sanitized through [`format_network_failure`] and
///   [`ChatStreamError::from_http_status`] so credentials never leak.
pub struct WhisperGateway {
    api_key: Option<String>,
    endpoint: String,
    label: String,
    model: String,
    stream: bool,
    sample_rate: u32,
    language: String,
    preferences: String,
    timeout: Duration,
    history: ConversationHistory,
}

impl fmt::Debug for WhisperGateway {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WhisperGateway")
            .field("endpoint", &self.endpoint)
            .field("label", &self.label)
            .field("model", &self.model)
            .field("stream", &self.stream)
            .field("sample_rate", &self.sample_rate)
            .field("language", &self.language)
            .field("has_api_key", &self.api_key.is_some())
            .field("timeout", &self.timeout)
            .field("history_len", &self.history.messages().len())
            .finish()
    }
}

impl WhisperGateway {
    /// Creates a new Whisper-backed Chat Completions gateway.
    ///
    /// Empty `api_key` strings are normalized to `None` so no blank `Authorization`
    /// header is ever transmitted.
    pub fn new(
        endpoint: impl Into<String>,
        label: impl Into<String>,
        model: impl Into<String>,
        api_key: Option<String>,
    ) -> Self {
        Self {
            api_key: normalize_optional_key(api_key),
            endpoint: endpoint.into(),
            label: label.into(),
            model: model.into(),
            stream: false,
            sample_rate: WHISPER_SAMPLE_RATE,
            language: "en".to_string(),
            preferences: String::new(),
            timeout: DEFAULT_REQUEST_TIMEOUT,
            history: ConversationHistory::new(),
        }
    }

    /// Enables or disables SSE streaming in generated Chat Completions payloads.
    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    /// Sets the BCP-47 / language code passed to local Whisper transcription.
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = language.into();
        self
    }

    /// Sets user system preferences appended to instructions.
    pub fn with_preferences(mut self, preferences: impl Into<String>) -> Self {
        self.preferences = preferences.into();
        self
    }

    /// Overrides the per-request timeout (defaults to [`DEFAULT_REQUEST_TIMEOUT`], 90 s).
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Returns the Chat Completions endpoint URL.
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Returns the user-facing provider label.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Returns the configured model identifier.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Returns whether SSE streaming is enabled for requests.
    pub fn stream(&self) -> bool {
        self.stream
    }

    /// Returns the audio sample rate expected by local Whisper (`16000` Hz).
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Returns the active language code.
    pub fn language(&self) -> &str {
        &self.language
    }

    /// Returns the configured user preferences text.
    pub fn preferences(&self) -> &str {
        &self.preferences
    }

    /// Returns the configured per-request timeout.
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Returns `true` if a non-empty API key is configured.
    pub fn has_api_key(&self) -> bool {
        self.api_key.is_some()
    }

    /// Returns the configured API key, if present.
    pub fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }

    /// Returns the rolling conversation history.
    pub fn history(&self) -> &ConversationHistory {
        &self.history
    }

    /// Returns a mutable reference to the rolling conversation history.
    pub fn history_mut(&mut self) -> &mut ConversationHistory {
        &mut self.history
    }

    /// Records a completed user/assistant turn, marking reasoning mode when the reply
    /// included `reasoning_content` (required by reasoning gateways on follow-up turns).
    pub fn remember_message(&mut self, user_text: Option<&str>, message: &AssistantMessage) {
        if message
            .reasoning_content
            .as_deref()
            .is_some_and(|s| !s.is_empty())
        {
            self.history.mark_thinking();
        }
        let answer = message.content.as_deref().unwrap_or_default();
        self.history
            .remember(user_text, answer, message.reasoning_content.as_deref());
    }

    /// Clears conversation history when closing the session.
    pub fn close(&mut self) {
        self.history.clear();
    }

    /// Headers sent to local Whisper (always empty — never sends provider API keys).
    pub fn voice_headers(&self) -> HeaderMap {
        HeaderMap::new()
    }

    /// Builds HTTP headers for a Chat Completions request.
    ///
    /// Rejects API keys containing CR/LF or invalid HTTP header characters without
    /// echoing the secret in the error message.
    pub fn build_chat_headers(&self) -> Result<HeaderMap, VercelGatewayError> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        if let Some(key) = &self.api_key {
            let value = format!("Bearer {key}");
            let header =
                HeaderValue::from_str(&value).map_err(|_| VercelGatewayError::InvalidApiKey {
                    label: self.label.clone(),
                })?;
            headers.insert(AUTHORIZATION, header);
        }
        Ok(headers)
    }

    /// Builds the JSON body for a Chat Completions request.
    ///
    /// Sets `"stream": true` only when `self.stream` is enabled and omits `"tools"`
    /// when `tools` is `None` (dialogue mode).
    pub fn build_chat_payload(&self, messages: &[Value], tools: Option<&[Value]>) -> Value {
        let mut body = Map::new();
        body.insert("model".to_string(), Value::String(self.model.clone()));
        if self.stream {
            body.insert("stream".to_string(), Value::Bool(true));
        }
        body.insert("messages".to_string(), Value::Array(messages.to_vec()));
        if let Some(tool_list) = tools {
            body.insert("tools".to_string(), Value::Array(tool_list.to_vec()));
        }
        Value::Object(body)
    }

    /// Builds a sanitized user-facing error message for a network failure kind.
    pub fn format_network_error(&self, kind: NetworkFailureKind) -> String {
        format_network_failure(kind, &self.label)
    }

    /// Checks whether local Whisper is ready for voice input.
    pub async fn voice_ready<T: WhisperTransport>(
        &self,
        transport: &T,
        signal: Option<&CancelSignal>,
    ) -> Result<(), VercelGatewayError> {
        if signal.is_some_and(CancelSignal::is_cancelled) {
            return Err(VercelGatewayError::Aborted);
        }
        transport.check_ready(signal).await
    }

    /// Transcribes mono 16 kHz WAV audio locally via Whisper and evaluates the optional
    /// built-in completion hook.
    pub async fn transcribe<T: WhisperTransport>(
        &self,
        transport: &T,
        wav_bytes: &[u8],
        signal: Option<&CancelSignal>,
        completion: Option<&dyn SpeechCompletionHook>,
    ) -> Result<LocalTranscript, VercelGatewayError> {
        if signal.is_some_and(CancelSignal::is_cancelled) {
            return Err(VercelGatewayError::Aborted);
        }
        let text = transport
            .transcribe(wav_bytes, &self.language, signal)
            .await?;
        if signal.is_some_and(CancelSignal::is_cancelled) {
            return Err(VercelGatewayError::Aborted);
        }
        let complete_builtin =
            completion.is_some_and(|hook| hook.is_complete(&text, &self.language));
        Ok(LocalTranscript {
            text,
            complete_builtin,
        })
    }

    /// Reads either an SSE stream or a JSON Chat Completions response using
    /// [`read_reqwest_response`].
    pub async fn read_chat_response<F>(
        &self,
        response: reqwest::Response,
        signal: Option<&CancelSignal>,
        on_partial: F,
    ) -> Result<Option<AssistantMessage>, VercelGatewayError>
    where
        F: FnMut(&str),
    {
        read_reqwest_response(
            response,
            signal,
            Some(self.timeout),
            &self.label,
            on_partial,
        )
        .await
        .map_err(VercelGatewayError::from)
    }

    /// Sends a single Chat Completions request with redirects disabled and reads the reply.
    pub async fn send_chat_turn<F>(
        &self,
        client: &reqwest::Client,
        messages: &[Value],
        tools: Option<&[Value]>,
        signal: Option<&CancelSignal>,
        on_partial: F,
    ) -> Result<Option<AssistantMessage>, VercelGatewayError>
    where
        F: FnMut(&str),
    {
        if signal.is_some_and(CancelSignal::is_cancelled) {
            return Err(VercelGatewayError::Aborted);
        }
        let headers = self.build_chat_headers()?;
        let body = self.build_chat_payload(messages, tools);

        let send_fut = client
            .post(&self.endpoint)
            .headers(headers)
            .timeout(self.timeout)
            .json(&body)
            .send();

        let response = match signal {
            Some(sig) => {
                tokio::select! {
                    biased;
                    _ = sig.cancelled() => return Err(VercelGatewayError::Aborted),
                    res = send_fut => res,
                }
            }
            None => send_fut.await,
        }
        .map_err(|err| VercelGatewayError::network(classify_reqwest_error(&err), &self.label))?;

        let status = response.status().as_u16();
        if !(200..300).contains(&status) {
            return Err(VercelGatewayError::from_http_status(status, &self.label));
        }
        self.read_chat_response(response, signal, on_partial).await
    }
}

/// Vercel AI Gateway client (`class Vercel extends WhisperGateway`).
#[derive(Debug)]
pub struct VercelGateway {
    inner: WhisperGateway,
}

impl VercelGateway {
    /// Whether Vercel AI Gateway enables SSE streaming by default (`true`).
    pub const STREAM: bool = true;
    /// Canonical user-facing provider label.
    pub const LABEL: &'static str = VERCEL_LABEL;
    /// Canonical Chat Completions endpoint URL.
    pub const ENDPOINT: &'static str = VERCEL_CHAT_ENDPOINT;
    /// Audio sample rate expected by local Whisper (`16000` Hz).
    pub const RATE: u32 = WHISPER_SAMPLE_RATE;

    /// Constructs a new [`VercelGateway`] targeting [`VERCEL_CHAT_ENDPOINT`] with streaming enabled.
    pub fn new(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        let key = api_key.into();
        let inner = WhisperGateway::new(VERCEL_CHAT_ENDPOINT, VERCEL_LABEL, model, Some(key))
            .with_stream(Self::STREAM);
        Self { inner }
    }

    /// Constructs a [`VercelGateway`] using [`VERCEL_DEFAULT_MODEL`].
    pub fn with_default_model(api_key: impl Into<String>) -> Self {
        Self::new(api_key, VERCEL_DEFAULT_MODEL)
    }

    /// Sets the language code used by local Whisper transcription.
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.inner = self.inner.with_language(language);
        self
    }

    /// Sets user system preferences appended to instructions.
    pub fn with_preferences(mut self, preferences: impl Into<String>) -> Self {
        self.inner = self.inner.with_preferences(preferences);
        self
    }

    /// Overrides the per-request timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.inner = self.inner.with_timeout(timeout);
        self
    }

    /// Returns a reference to the underlying [`WhisperGateway`].
    pub fn gateway(&self) -> &WhisperGateway {
        &self.inner
    }

    /// Returns a mutable reference to the underlying [`WhisperGateway`].
    pub fn gateway_mut(&mut self) -> &mut WhisperGateway {
        &mut self.inner
    }

    /// Consumes this wrapper and returns the underlying [`WhisperGateway`].
    pub fn into_gateway(self) -> WhisperGateway {
        self.inner
    }

    /// Returns the Chat Completions endpoint (`https://ai-gateway.vercel.sh/v1/chat/completions`).
    pub fn endpoint(&self) -> &str {
        self.inner.endpoint()
    }

    /// Returns the label (`"Vercel AI Gateway"`).
    pub fn label(&self) -> &str {
        self.inner.label()
    }

    /// Returns the configured model identifier.
    pub fn model(&self) -> &str {
        self.inner.model()
    }

    /// Returns whether SSE streaming is enabled (`true`).
    pub fn stream(&self) -> bool {
        self.inner.stream()
    }

    /// Returns the Whisper audio sample rate (`16000`).
    pub fn sample_rate(&self) -> u32 {
        self.inner.sample_rate()
    }

    /// Checks whether local Whisper is ready.
    pub async fn voice_ready<T: WhisperTransport>(
        &self,
        transport: &T,
        signal: Option<&CancelSignal>,
    ) -> Result<(), VercelGatewayError> {
        self.inner.voice_ready(transport, signal).await
    }

    /// Fetches and filters the public Vercel AI Gateway model catalog.
    pub async fn models() -> Result<Vec<GatewayModel>, VercelGatewayError> {
        gateway_models().await
    }

    /// Fetches and filters the public catalog using a custom transport.
    pub async fn models_with_transport<T: CatalogTransport>(
        transport: &T,
    ) -> Result<Vec<GatewayModel>, VercelGatewayError> {
        gateway_models_with_transport(transport).await
    }
}

/// Custom OpenAI-compatible gateway client (`class CustomGateway extends WhisperGateway`).
#[derive(Debug)]
pub struct CustomGateway {
    base_url: String,
    inner: WhisperGateway,
}

impl CustomGateway {
    /// Whether custom gateways enable SSE streaming by default (`false`).
    pub const STREAM: bool = false;
    /// Canonical user-facing provider label.
    pub const LABEL: &'static str = CUSTOM_GATEWAY_LABEL;
    /// Audio sample rate expected by local Whisper (`16000` Hz).
    pub const RATE: u32 = WHISPER_SAMPLE_RATE;

    /// Normalizes `base_url` via [`normalize_base_url`] and resolves the Chat Completions
    /// endpoint via [`chat_completions_path`] (supporting Azure OpenAI resource roots).
    ///
    /// `api_key` is optional; passing `None` or an empty string omits the `Authorization`
    /// header (useful for loopback/private servers).
    pub fn new(
        base_url: &str,
        api_key: Option<String>,
        model: impl Into<String>,
    ) -> Result<Self, GatewayUrlError> {
        let root = normalize_base_url(base_url)?;
        let endpoint = format!("{root}{}", chat_completions_path(&root));
        let inner = WhisperGateway::new(endpoint, CUSTOM_GATEWAY_LABEL, model, api_key)
            .with_stream(Self::STREAM);
        Ok(Self {
            base_url: root,
            inner,
        })
    }

    /// Sets the language code used by local Whisper transcription.
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.inner = self.inner.with_language(language);
        self
    }

    /// Sets user system preferences appended to instructions.
    pub fn with_preferences(mut self, preferences: impl Into<String>) -> Self {
        self.inner = self.inner.with_preferences(preferences);
        self
    }

    /// Overrides the per-request timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.inner = self.inner.with_timeout(timeout);
        self
    }

    /// Returns the normalized root base URL used for credential binding.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Returns the resolved Chat Completions endpoint URL.
    pub fn endpoint(&self) -> &str {
        self.inner.endpoint()
    }

    /// Returns the label (`"Custom gateway"`).
    pub fn label(&self) -> &str {
        self.inner.label()
    }

    /// Returns the configured model identifier.
    pub fn model(&self) -> &str {
        self.inner.model()
    }

    /// Returns whether SSE streaming is enabled (`false` by default).
    pub fn stream(&self) -> bool {
        self.inner.stream()
    }

    /// Returns the Whisper audio sample rate (`16000`).
    pub fn sample_rate(&self) -> u32 {
        self.inner.sample_rate()
    }

    /// Returns a reference to the underlying [`WhisperGateway`].
    pub fn gateway(&self) -> &WhisperGateway {
        &self.inner
    }

    /// Returns a mutable reference to the underlying [`WhisperGateway`].
    pub fn gateway_mut(&mut self) -> &mut WhisperGateway {
        &mut self.inner
    }

    /// Consumes this wrapper and returns the underlying [`WhisperGateway`].
    pub fn into_gateway(self) -> WhisperGateway {
        self.inner
    }

    /// Checks whether local Whisper is ready.
    pub async fn voice_ready<T: WhisperTransport>(
        &self,
        transport: &T,
        signal: Option<&CancelSignal>,
    ) -> Result<(), VercelGatewayError> {
        self.inner.voice_ready(transport, signal).await
    }
}

/// Builds a `reqwest::Client` configured with `redirect::Policy::none()` and `timeout`.
pub fn build_gateway_http_client(
    timeout: Duration,
    label: &str,
) -> Result<reqwest::Client, VercelGatewayError> {
    reqwest::Client::builder()
        .redirect(Policy::none())
        .timeout(timeout)
        .build()
        .map_err(|_| VercelGatewayError::ClientInit {
            label: label.to_string(),
        })
}

/// Classifies a `reqwest::Error` into a safe [`NetworkFailureKind`] without exposing raw details.
pub fn classify_reqwest_error(err: &reqwest::Error) -> NetworkFailureKind {
    if err.is_timeout() {
        NetworkFailureKind::Timeout
    } else if err.is_connect() {
        NetworkFailureKind::Unreachable
    } else if err.is_body() || err.is_decode() {
        NetworkFailureKind::IncompleteResponse
    } else {
        NetworkFailureKind::Other
    }
}

fn normalize_optional_key(api_key: Option<String>) -> Option<String> {
    api_key.filter(|k| !k.is_empty())
}

async fn read_bounded_body(
    mut response: reqwest::Response,
    max_bytes: usize,
) -> Result<Vec<u8>, VercelGatewayError> {
    let mut body = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| VercelGatewayError::CatalogUnavailable)?
    {
        if body.len().saturating_add(chunk.len()) > max_bytes {
            return Err(VercelGatewayError::CatalogTooLarge);
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::os_chat_stream::CancelHandle;
    use serde_json::json;
    use std::sync::{Arc, Mutex};

    struct MockCatalog {
        captured: Arc<Mutex<Option<CatalogRequest>>>,
        response: Result<CatalogResponse, VercelGatewayError>,
    }

    impl CatalogTransport for MockCatalog {
        fn get_catalog<'a>(
            &'a self,
            request: CatalogRequest,
        ) -> BoxFuture<'a, Result<CatalogResponse, VercelGatewayError>> {
            *self.captured.lock().unwrap() = Some(request);
            let res = self.response.clone();
            Box::pin(async move { res })
        }
    }

    struct MockWhisper {
        ready_result: Result<(), VercelGatewayError>,
        transcript: Result<String, VercelGatewayError>,
        seen_lang: Arc<Mutex<Option<String>>>,
        cancel_on_transcribe: Option<CancelHandle>,
    }

    impl WhisperTransport for MockWhisper {
        fn check_ready<'a>(
            &'a self,
            _signal: Option<&'a CancelSignal>,
        ) -> BoxFuture<'a, Result<(), VercelGatewayError>> {
            let res = self.ready_result.clone();
            Box::pin(async move { res })
        }

        fn transcribe<'a>(
            &'a self,
            _wav_bytes: &'a [u8],
            language: &'a str,
            _signal: Option<&'a CancelSignal>,
        ) -> BoxFuture<'a, Result<String, VercelGatewayError>> {
            *self.seen_lang.lock().unwrap() = Some(language.to_string());
            if let Some(handle) = &self.cancel_on_transcribe {
                handle.cancel();
            }
            let res = self.transcript.clone();
            Box::pin(async move { res })
        }
    }

    struct ScrollBuiltinHook;

    impl SpeechCompletionHook for ScrollBuiltinHook {
        fn is_complete(&self, text: &str, _language: &str) -> bool {
            text.trim().eq_ignore_ascii_case("scroll down")
        }
    }

    #[tokio::test]
    async fn public_catalog_filters_models_and_sends_no_key_or_redirects() {
        let captured = Arc::new(Mutex::new(None));
        let payload = json!({
            "data": [
                null,
                { "id": 17, "type": "language", "modalities": { "input": ["text", "image"], "output": ["text"] }, "tags": ["tool-use"] },
                { "id": "bad id", "type": "language", "modalities": { "input": ["text", "image"], "output": ["text"] }, "tags": ["tool-use"] },
                { "id": "wrong-input", "type": "language", "modalities": { "input": "image", "output": ["text"] }, "tags": ["tool-use"] },
                { "id": "wrong-output", "type": "language", "modalities": { "input": ["image"], "output": "text" }, "tags": ["tool-use"] },
                { "id": "wrong-tools", "type": "language", "modalities": { "input": ["text", "image"], "output": ["text"] }, "supported_parameters": "tools", "tags": ["tool-use"] },
                { "id": "wrong-tags", "type": "language", "modalities": { "input": ["text", "image"], "output": ["text"] }, "tags": "tool-use" },
                { "id": "a/vision-batch", "type": "language", "modalities": { "input": ["text", "image"], "output": ["text"] }, "tags": ["tool-use"] },
                { "id": "a/vision:batch", "type": "language", "modalities": { "input": ["text", "image"], "output": ["text"] }, "tags": ["tool-use"] },
                { "id": "a/vision/batch", "type": "language", "modalities": { "input": ["text", "image"], "output": ["text"] }, "tags": ["tool-use"] },
                { "id": "b/nontool", "type": "language", "modalities": { "input": ["text", "image"], "output": ["text"] }, "supported_parameters": [], "tags": ["tool-use"] },
                { "id": "c/text", "type": "language", "modalities": { "input": ["text"], "output": ["text"] }, "tags": ["tool-use"] },
                { "id": "c/embedding", "type": "embedding", "modalities": { "input": ["text", "image"], "output": ["text"] }, "tags": ["tool-use"] },
                { "id": "d/vision", "type": "language", "modalities": { "input": ["text", "image"], "output": ["text"] }, "tags": ["tool-use"] },
                { "id": "broken", "type": "language", "modalities": { "input": ["text", "image"], "output": ["text"] }, "tags": {} },
                { "id": "a/camera", "type": "language", "modalities": { "input": ["text", "image"], "output": ["text"] }, "supported_parameters": ["tools"] },
                { "id": "A/Beta", "type": "language", "modalities": { "input": ["text", "image"], "output": ["text"] }, "supported_parameters": ["tools"] },
                { "id": "a/beta", "type": "language", "modalities": { "input": ["text", "image"], "output": ["text"] }, "supported_parameters": ["tools"] }
            ]
        });

        let transport = MockCatalog {
            captured: Arc::clone(&captured),
            response: Ok(CatalogResponse {
                status: 200,
                body: serde_json::to_vec(&payload).unwrap(),
            }),
        };

        let models = gateway_models_with_transport(&transport).await.unwrap();
        assert_eq!(
            models,
            vec![
                GatewayModel {
                    id: "a/beta".to_string(),
                },
                GatewayModel {
                    id: "A/Beta".to_string(),
                },
                GatewayModel {
                    id: "a/camera".to_string(),
                },
                GatewayModel {
                    id: "d/vision".to_string(),
                },
            ]
        );

        let req = captured.lock().unwrap().clone().unwrap();
        assert_eq!(req.url, "https://ai-gateway.vercel.sh/v1/models");
        assert_eq!(req.timeout, Duration::from_secs(8));
        assert!(!req.allow_redirects);
        assert!(req.headers.is_empty());
        assert!(!req.headers.contains_key(AUTHORIZATION));
    }

    #[tokio::test]
    async fn catalog_rejects_non_ok_status_and_malformed_json() {
        for response in [
            CatalogResponse {
                status: 503,
                body: b"unavailable".to_vec(),
            },
            CatalogResponse {
                status: 200,
                body: b"{not-json".to_vec(),
            },
            CatalogResponse {
                status: 200,
                body: br#"{"data":"nope"}"#.to_vec(),
            },
        ] {
            let transport = MockCatalog {
                captured: Arc::new(Mutex::new(None)),
                response: Ok(response),
            };
            let err = gateway_models_with_transport(&transport).await.unwrap_err();
            assert_eq!(err, VercelGatewayError::CatalogUnavailable);
            assert_eq!(err.to_string(), "Vercel AI Gateway model list unavailable.");
        }
    }

    #[test]
    fn vercel_gateway_defaults_headers_payload_and_redacted_debug() {
        let gw = VercelGateway::with_default_model("vck_super_secret");
        assert_eq!(gw.label(), "Vercel AI Gateway");
        assert_eq!(
            gw.endpoint(),
            "https://ai-gateway.vercel.sh/v1/chat/completions"
        );
        assert_eq!(gw.model(), "openai/gpt-6.1-terra");
        assert!(gw.stream());
        assert_eq!(gw.sample_rate(), 16_000);

        let debug = format!("{gw:?}");
        assert!(!debug.contains("vck_super_secret"));
        assert!(debug.contains("has_api_key: true"));

        assert!(gw.gateway().voice_headers().is_empty());

        let headers = gw.gateway().build_chat_headers().unwrap();
        assert_eq!(headers.get(CONTENT_TYPE).unwrap(), "application/json");
        assert_eq!(
            headers.get(AUTHORIZATION).unwrap(),
            "Bearer vck_super_secret"
        );

        let payload = gw.gateway().build_chat_payload(
            &[json!({ "role": "user", "content": "hi" })],
            Some(&[json!({ "type": "function", "function": { "name": "desktop" } })]),
        );
        assert_eq!(payload["model"], "openai/gpt-6.1-terra");
        assert_eq!(payload["stream"], true);
        assert_eq!(payload["tools"][0]["function"]["name"], "desktop");

        let dialogue = gw
            .gateway()
            .build_chat_payload(&[json!({ "role": "user", "content": "hi" })], None);
        assert!(dialogue.get("tools").is_none());
    }

    #[test]
    fn invalid_header_key_never_leaks_secret() {
        let secret = "vck_bad\r\nInjected: yes";
        let gw = VercelGateway::with_default_model(secret);
        let err = gw.gateway().build_chat_headers().unwrap_err();
        assert_eq!(err.to_string(), "Invalid Vercel AI Gateway API key format.");
        assert!(!err.to_string().contains("vck_bad"));
    }

    #[test]
    fn vercel_key_prefix_and_validation_rules() {
        assert!(is_vercel_key_prefix("vck_example"));
        assert!(is_vercel_key_prefix("vck-example"));
        assert!(!is_vercel_key_prefix("sk-or-example"));

        assert!(validate_vercel_key("vck_example").is_ok());
        assert!(validate_vercel_key("").is_err());
        for bad in ["sk-proj-123", "sk-or-123", "AIza123", "AQ.123", "vcp_123"] {
            assert_eq!(
                validate_vercel_key(bad),
                Err(VercelGatewayError::RejectedApiKey(
                    "Use a Vercel AI Gateway API key."
                ))
            );
        }
    }

    #[test]
    fn custom_gateway_normalizes_urls_azure_roots_and_optional_key() {
        let azure = "https://example.openai.azure.com";
        for (input, expected_base, expected_endpoint) in [
            (
                format!("{azure}/"),
                azure.to_string(),
                format!("{azure}/openai/v1/chat/completions"),
            ),
            (
                format!("{azure}/openai/v1/chat/completions"),
                format!("{azure}/openai/v1"),
                format!("{azure}/openai/v1/chat/completions"),
            ),
            (
                format!("{azure}/team/v1"),
                format!("{azure}/team/v1"),
                format!("{azure}/team/v1/chat/completions"),
            ),
            (
                format!("{azure}.example.org"),
                format!("{azure}.example.org"),
                format!("{azure}.example.org/chat/completions"),
            ),
            (
                "https://GATEWAY.example.com:443/team/v1/".to_string(),
                "https://gateway.example.com/team/v1".to_string(),
                "https://gateway.example.com/team/v1/chat/completions".to_string(),
            ),
        ] {
            let gw = CustomGateway::new(&input, Some(String::new()), "@org/vision+local").unwrap();
            assert_eq!(gw.base_url(), expected_base);
            assert_eq!(gw.endpoint(), expected_endpoint);
            assert_eq!(gw.label(), "Custom gateway");
            assert!(!gw.stream());
            assert_eq!(gw.sample_rate(), 16_000);
            assert!(!gw.gateway().has_api_key());
            assert!(
                !gw.gateway()
                    .build_chat_headers()
                    .unwrap()
                    .contains_key(AUTHORIZATION)
            );
        }

        let authed = CustomGateway::new(
            "http://127.0.0.1:8081/v1/",
            Some("sk-local".into()),
            "vision/model",
        )
        .unwrap();
        assert_eq!(
            authed.endpoint(),
            "http://127.0.0.1:8081/v1/chat/completions"
        );
        assert_eq!(
            authed
                .gateway()
                .build_chat_headers()
                .unwrap()
                .get(AUTHORIZATION)
                .unwrap(),
            "Bearer sk-local"
        );

        let payload = authed
            .gateway()
            .build_chat_payload(&[json!({ "role": "user", "content": "look" })], None);
        assert!(payload.get("stream").is_none());

        assert!(CustomGateway::new("file:///tmp/model", None, "vision/model").is_err());
        assert!(CustomGateway::new("http://203.0.113.9:8000", None, "vision/model").is_err());
    }

    #[test]
    fn model_id_validators_match_opensky_rules() {
        assert!(valid_vercel_model_id("openai/gpt-6.1-terra"));
        assert!(valid_vercel_model_id("~provider:model_1.0-rc"));
        assert!(!valid_vercel_model_id(""));
        assert!(!valid_vercel_model_id("bad id"));
        assert!(!valid_vercel_model_id(&"a".repeat(161)));

        assert!(valid_custom_model_id("@org/model+vision"));
        assert!(!valid_custom_model_id("   "));
        assert!(!valid_custom_model_id("bad\nmodel"));
        assert!(!valid_custom_model_id(&"x".repeat(257)));
    }

    #[test]
    fn http_status_error_mapping_matches_opensky() {
        assert_eq!(
            VercelGatewayError::from_http_status(401, VERCEL_LABEL).to_string(),
            "Check your Vercel AI Gateway API key."
        );
        assert_eq!(
            VercelGatewayError::from_http_status(402, VERCEL_LABEL).to_string(),
            "Vercel AI Gateway needs more credits."
        );
        assert_eq!(
            VercelGatewayError::from_http_status(429, VERCEL_LABEL).to_string(),
            "Vercel AI Gateway rate limit reached. Try again shortly."
        );
        assert_eq!(
            VercelGatewayError::from_http_status(404, VERCEL_LABEL).to_string(),
            "Vercel AI Gateway returned 404. Check model availability."
        );
        assert_eq!(
            VercelGatewayError::from_http_status(502, VERCEL_LABEL).to_string(),
            "Vercel AI Gateway returned 502."
        );
    }

    #[tokio::test]
    async fn whisper_gateway_transcribes_locally_and_respects_cancellation() {
        let seen_lang = Arc::new(Mutex::new(None));
        let mock = MockWhisper {
            ready_result: Ok(()),
            transcript: Ok("Scroll down".to_string()),
            seen_lang: Arc::clone(&seen_lang),
            cancel_on_transcribe: None,
        };
        let gw = VercelGateway::with_default_model("vck_key").with_language("es");
        gw.voice_ready(&mock, None).await.unwrap();
        let out = gw
            .gateway()
            .transcribe(&mock, b"audio", None, Some(&ScrollBuiltinHook))
            .await
            .unwrap();
        assert_eq!(out.text, "Scroll down");
        assert!(out.complete_builtin);
        assert_eq!(seen_lang.lock().unwrap().as_deref(), Some("es"));

        let (handle, signal) = CancelHandle::pair();
        let cancel_mock = MockWhisper {
            ready_result: Ok(()),
            transcript: Ok("Scroll down".to_string()),
            seen_lang: Arc::new(Mutex::new(None)),
            cancel_on_transcribe: Some(handle),
        };
        let err = gw
            .gateway()
            .transcribe(&cancel_mock, b"audio", Some(&signal), None)
            .await
            .unwrap_err();
        assert_eq!(err, VercelGatewayError::Aborted);
    }

    #[test]
    fn remember_message_tracks_reasoning_mode_and_clears_on_close() {
        let mut gw = VercelGateway::with_default_model("vck_key");
        gw.gateway_mut().remember_message(
            Some("What is this?"),
            &AssistantMessage {
                role: "assistant".to_string(),
                content: Some("A browser.".to_string()),
                reasoning: None,
                reasoning_content: Some("I see tabs.".to_string()),
                reasoning_details: None,
                tool_calls: None,
            },
        );
        let msgs = gw.gateway().history().messages();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[1]["reasoning_content"], "I see tabs.");

        gw.gateway_mut().close();
        assert!(gw.gateway().history().messages().is_empty());
    }
}
