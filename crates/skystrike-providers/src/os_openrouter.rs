//! Pure-Rust OpenRouter provider adapter ported from OpenSky (`opensky/app/openrouter.js`).
//!
//! Covers:
//! - Public OpenRouter `/models` catalog fetching (`catalog`, `fetch_catalog`) with strict
//!   no-redirect transport and `8 s` timeout, plus `routerModels` filtering and sorting
//!   (`filter_router_models`, `is_valid_openrouter_model`, `has_capability`).
//! - Per-model low-latency reasoning options (`quick_options`, `uses_low_reasoning`).
//! - [`OpenRouter`] for models with native audio input (`24 kHz`), enforcing `audio_enabled`
//!   in `voice_ready()`.
//! - [`OpenRouterText`] (mirroring `WhisperGateway` from `opensky/app/vercel.js`) for local
//!   speech-to-text (`16 kHz`), working with any vision-capable OpenRouter model.
//! - Shared `X-Title: Opensky` headers, streaming chat-completions payload builder, sanitized
//!   HTTP status error messages, and redacted `Debug` implementations that never expose API keys.

use std::fmt;
use std::future::Future;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use thiserror::Error;

use crate::ProviderError;
use crate::os_chat_stream::ConversationHistory;
use crate::os_connections::{HttpMethod, HttpRequest, HttpTransport, ReqwestTransport};

/// Display label shared by [`OpenRouter`] and [`OpenRouterText`].
pub const PROVIDER_LABEL: &str = "OpenRouter";

/// Public OpenRouter model catalog endpoint (no API key required).
pub const MODELS_URL: &str = "https://openrouter.ai/api/v1/models";

/// OpenRouter OpenAI-compatible chat completions endpoint.
pub const CHAT_COMPLETIONS_ENDPOINT: &str = "https://openrouter.ai/api/v1/chat/completions";

/// Custom attribution header name sent on OpenRouter chat requests.
pub const TITLE_HEADER_NAME: &str = "X-Title";

/// Custom attribution header value matching OpenSky (`"Opensky"`).
pub const TITLE_HEADER_VALUE: &str = "Opensky";

/// OpenRouter chat completions stream responses via SSE.
pub const STREAMING_ENABLED: bool = true;

/// PCM input sample rate expected by [`OpenRouter`] native audio models (`24 kHz`).
pub const NATIVE_AUDIO_SAMPLE_RATE: u32 = 24_000;

/// PCM input sample rate expected by [`OpenRouterText`] via local Whisper (`16 kHz`).
pub const LOCAL_STT_SAMPLE_RATE: u32 = 16_000;

/// Request timeout applied when fetching the OpenRouter model catalog (`8 s`).
pub const CATALOG_TIMEOUT: Duration = Duration::from_secs(8);

/// Maximum allowed length for an OpenRouter model identifier (`providers.js::validModel`).
pub const MAX_MODEL_ID_LEN: usize = 160;

/// Exact model IDs configured with `reasoning: { effort: "low" }` for fast single-click turns.
pub const LOW_REASONING_MODELS: &[&str] = &["google/gemini-3.5-flash", "google/gemini-4-neon"];

/// Model ID prefix configured with `reasoning: { effort: "low" }` for fast single-click turns.
pub const LOW_REASONING_PREFIX: &str = "openai/gpt-6";

/// Error message returned when the OpenRouter `/models` endpoint responds with a non-2xx status.
pub const CATALOG_UNAVAILABLE_MESSAGE: &str = "OpenRouter model list unavailable.";

/// Error message returned when [`OpenRouter::voice_ready`] is called without audio input enabled.
pub const AUDIO_MODEL_REQUIRED_MESSAGE: &str =
    "Choose an OpenRouter model with audio input in Settings.";

/// Errors returned by OpenRouter catalog discovery, configuration, and voice readiness checks.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum OpenRouterError {
    /// OpenRouter `/models` returned a non-2xx HTTP status.
    #[error("{CATALOG_UNAVAILABLE_MESSAGE}")]
    CatalogUnavailable,

    /// OpenRouter `/models` body was not valid JSON or lacked a `data` array.
    #[error("OpenRouter model list response was invalid.")]
    InvalidCatalogPayload,

    /// Native audio mode was selected for a model without audio input enabled.
    #[error("{AUDIO_MODEL_REQUIRED_MESSAGE}")]
    AudioModelRequired,

    /// Local Whisper readiness check failed for [`OpenRouterText`].
    #[error("{0}")]
    WhisperUnavailable(String),

    /// An API key contained CR/LF characters that could corrupt or echo request headers.
    #[error("Invalid OpenRouter API key header.")]
    InvalidApiKey,

    /// Low-level HTTP transport failure (network error, timeout, or rejected redirect).
    #[error("OpenRouter request failed: {0}")]
    Transport(String),

    /// Non-2xx HTTP status returned from chat completions, mapped to a sanitized message.
    #[error("{message}")]
    HttpStatus { status: u16, message: String },
}

impl From<OpenRouterError> for ProviderError {
    fn from(err: OpenRouterError) -> Self {
        match err {
            OpenRouterError::AudioModelRequired | OpenRouterError::InvalidApiKey => {
                Self::Config(err.to_string())
            }
            OpenRouterError::CatalogUnavailable
            | OpenRouterError::InvalidCatalogPayload
            | OpenRouterError::WhisperUnavailable(_)
            | OpenRouterError::Transport(_)
            | OpenRouterError::HttpStatus { .. } => Self::Transport(err.to_string()),
        }
    }
}

/// Filtered OpenRouter catalog entry suitable for desktop vision tool-calling.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouterModel {
    /// Model identifier (for example `"openai/gpt-6.1-terra"`).
    pub id: String,
    /// `true` when `architecture.input_modalities` includes `"audio"`.
    pub audio: bool,
}

/// Voice input pipeline used by an OpenRouter provider variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceMode {
    /// Audio WAV payloads are sent directly to an audio-capable OpenRouter model (`24 kHz`).
    NativeAudio,
    /// Speech is transcribed locally by Whisper (`16 kHz`) before sending text to OpenRouter.
    LocalWhisper,
}

/// Validates an OpenRouter model identifier against OpenSky's `validModel("openrouter", model)`
/// rule: `/^[~a-zA-Z0-9._:/-]{1,160}$/`.
pub fn is_valid_openrouter_model(model: &str) -> bool {
    if model.is_empty() || model.len() > MAX_MODEL_ID_LEN {
        return false;
    }
    model
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'~' | b'.' | b'_' | b':' | b'/' | b'-'))
}

/// Returns `true` only when `list` is a JSON array containing the exact string `name`.
///
/// Mirrors `providers.js::hasCapability`: strings and objects never match, so a malformed
/// catalog entry cannot masquerade as a supported capability or hide other valid entries.
pub fn has_capability(list: Option<&Value>, name: &str) -> bool {
    match list {
        Some(Value::Array(items)) => items.iter().any(|item| item.as_str() == Some(name)),
        _ => false,
    }
}

/// Filters and sorts an OpenRouter `/models` `data` array using OpenSky's `routerModels` rules:
/// - `id` passes [`is_valid_openrouter_model`] and does not end with `":batch"`.
/// - `architecture.input_modalities` is an array containing `"image"`.
/// - `supported_parameters` is an array containing `"tools"`.
/// - Sorted with audio-capable models first, then lexicographically by `id`
///   (case-insensitive ASCII primary key with exact byte-order tie-breaker).
pub fn filter_router_models(data: &Value) -> Result<Vec<RouterModel>, OpenRouterError> {
    let entries = data
        .as_array()
        .ok_or(OpenRouterError::InvalidCatalogPayload)?;

    let mut models: Vec<RouterModel> = entries
        .iter()
        .filter_map(|entry| {
            let id = entry.get("id").and_then(Value::as_str)?;
            if !is_valid_openrouter_model(id) || id.ends_with(":batch") {
                return None;
            }
            let input_modalities = entry
                .get("architecture")
                .and_then(|arch| arch.get("input_modalities"));
            let supported_parameters = entry.get("supported_parameters");

            if !has_capability(input_modalities, "image")
                || !has_capability(supported_parameters, "tools")
            {
                return None;
            }

            Some(RouterModel {
                id: id.to_string(),
                audio: has_capability(input_modalities, "audio"),
            })
        })
        .collect();

    models.sort_by(|a, b| {
        b.audio
            .cmp(&a.audio)
            .then_with(|| a.id.to_ascii_lowercase().cmp(&b.id.to_ascii_lowercase()))
            .then_with(|| a.id.cmp(&b.id))
    });

    Ok(models)
}

/// Returns `true` when `model` should receive `{ "reasoning": { "effort": "low" } }`.
///
/// Short answers matter more than long thinking for one click at a time.
pub fn uses_low_reasoning(model: &str) -> bool {
    LOW_REASONING_MODELS.contains(&model) || model.starts_with(LOW_REASONING_PREFIX)
}

/// Builds OpenRouter-specific request body options matching `quick(model)` in `openrouter.js`.
pub fn quick_options(model: &str) -> Map<String, Value> {
    let mut opts = Map::new();
    if uses_low_reasoning(model) {
        opts.insert("reasoning".to_string(), json!({ "effort": "low" }));
    }
    opts
}

/// Builds the HTTP `GET` request used by [`catalog`].
pub fn build_catalog_request() -> HttpRequest {
    HttpRequest {
        method: HttpMethod::Get,
        url: MODELS_URL.to_string(),
        headers: Vec::new(),
        body: None,
        timeout: CATALOG_TIMEOUT,
    }
}

/// Fetches and filters the OpenRouter model catalog using a pluggable [`HttpTransport`].
pub async fn catalog<T: HttpTransport>(transport: &T) -> Result<Vec<RouterModel>, OpenRouterError> {
    let response = transport
        .send(build_catalog_request())
        .await
        .map_err(|err| OpenRouterError::Transport(err.message))?;

    if !(200..300).contains(&response.status) {
        return Err(OpenRouterError::CatalogUnavailable);
    }

    let parsed: Value = serde_json::from_slice(&response.body)
        .map_err(|_| OpenRouterError::InvalidCatalogPayload)?;
    let data = parsed
        .get("data")
        .ok_or(OpenRouterError::InvalidCatalogPayload)?;
    filter_router_models(data)
}

/// Fetches the OpenRouter model catalog using the default no-redirect `reqwest` transport.
pub async fn fetch_catalog() -> Result<Vec<RouterModel>, OpenRouterError> {
    let transport =
        ReqwestTransport::new().map_err(|err| OpenRouterError::Transport(err.to_string()))?;
    catalog(&transport).await
}

/// Maps an OpenRouter HTTP error status to the sanitized user-facing message used by OpenSky's
/// `ChatCompletions`.
pub fn format_http_status_error(status: u16) -> String {
    match status {
        401 => format!("Check your {PROVIDER_LABEL} API key."),
        402 => format!("{PROVIDER_LABEL} needs more credits."),
        429 => format!("{PROVIDER_LABEL} rate limit reached. Try again shortly."),
        s if s < 500 => format!("{PROVIDER_LABEL} returned {s}. Check model availability."),
        s => format!("{PROVIDER_LABEL} returned {s}."),
    }
}

/// Constructs an [`OpenRouterError::HttpStatus`] from a non-2xx HTTP status code.
pub fn http_status_error(status: u16) -> OpenRouterError {
    OpenRouterError::HttpStatus {
        status,
        message: format_http_status_error(status),
    }
}

/// Builds request headers for OpenRouter chat-completions calls.
///
/// Omits `Authorization` when `api_key` is `None` or empty, always sets `Content-Type` and
/// `X-Title: Opensky`, and rejects keys containing CR/LF characters.
pub fn build_headers(api_key: Option<&str>) -> Result<Vec<(String, String)>, OpenRouterError> {
    let mut headers = Vec::with_capacity(3);
    if let Some(key) = api_key.filter(|k| !k.is_empty()) {
        if key.bytes().any(|b| b == b'\r' || b == b'\n') {
            return Err(OpenRouterError::InvalidApiKey);
        }
        headers.push(("Authorization".to_string(), format!("Bearer {key}")));
    }
    headers.push(("Content-Type".to_string(), "application/json".to_string()));
    headers.push((
        TITLE_HEADER_NAME.to_string(),
        TITLE_HEADER_VALUE.to_string(),
    ));
    Ok(headers)
}

/// Wraps a tool name, description, and JSON Schema parameters in the OpenAI function-tool shape.
pub fn wrap_function_tool(name: &str, description: &str, parameters: Value) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        }
    })
}

/// Builds the JSON payload sent to `https://openrouter.ai/api/v1/chat/completions`.
///
/// Sets `stream: true`, omits `tools` during dialogue-only turns (matching `ChatCompletions`),
/// and merges [`quick_options`] at the top level with spread precedence.
pub fn build_chat_payload(
    model: &str,
    messages: &[Value],
    dialogue: bool,
    desktop_tool: Option<&Value>,
) -> Value {
    let mut body = Map::new();
    body.insert("model".to_string(), Value::String(model.to_string()));
    if STREAMING_ENABLED {
        body.insert("stream".to_string(), Value::Bool(true));
    }
    body.insert("messages".to_string(), Value::Array(messages.to_vec()));
    if !dialogue && let Some(tool) = desktop_tool {
        body.insert("tools".to_string(), Value::Array(vec![tool.clone()]));
    }
    for (k, v) in quick_options(model) {
        body.insert(k, v);
    }
    Value::Object(body)
}

/// Builds an outbound `POST` [`HttpRequest`] targeting OpenRouter's chat completions endpoint.
pub fn build_chat_request(
    api_key: Option<&str>,
    model: &str,
    messages: &[Value],
    dialogue: bool,
    desktop_tool: Option<&Value>,
    timeout: Duration,
) -> Result<HttpRequest, OpenRouterError> {
    let headers = build_headers(api_key)?;
    let payload = build_chat_payload(model, messages, dialogue, desktop_tool);
    let body = serde_json::to_string(&payload)
        .map_err(|err| OpenRouterError::Transport(err.to_string()))?;
    Ok(HttpRequest {
        method: HttpMethod::Post,
        url: CHAT_COMPLETIONS_ENDPOINT.to_string(),
        headers,
        body: Some(body),
        timeout,
    })
}

/// OpenRouter client configuration for models with native audio input (`24 kHz`).
///
/// Direct Rust counterpart of `class OpenRouter extends ChatCompletions` in
/// `opensky/app/openrouter.js`.
#[derive(Clone)]
pub struct OpenRouter {
    api_key: Option<String>,
    model: String,
    audio_enabled: bool,
    history: ConversationHistory,
    closed: bool,
}

impl fmt::Debug for OpenRouter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenRouter")
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("model", &self.model)
            .field("audio_enabled", &self.audio_enabled)
            .field("history_len", &self.history.messages().len())
            .field("closed", &self.closed)
            .finish()
    }
}

impl OpenRouter {
    /// Whether this provider streams chat-completions responses (`true`).
    pub const STREAM: bool = STREAMING_ENABLED;
    /// Display label (`"OpenRouter"`).
    pub const LABEL: &'static str = PROVIDER_LABEL;
    /// Chat completions endpoint URL.
    pub const ENDPOINT: &'static str = CHAT_COMPLETIONS_ENDPOINT;
    /// Attribution header pair (`("X-Title", "Opensky")`).
    pub const HEADER_TITLE: (&'static str, &'static str) = (TITLE_HEADER_NAME, TITLE_HEADER_VALUE);
    /// Native audio input sample rate (`24 kHz`).
    pub const SAMPLE_RATE: u32 = NATIVE_AUDIO_SAMPLE_RATE;

    /// Creates a new native-audio [`OpenRouter`] provider handle.
    pub fn new(api_key: Option<String>, model: impl Into<String>, audio_enabled: bool) -> Self {
        Self {
            api_key,
            model: model.into(),
            audio_enabled,
            history: ConversationHistory::new(),
            closed: false,
        }
    }

    /// Returns the selected OpenRouter model identifier.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Returns whether the selected model supports direct audio input.
    pub fn audio_enabled(&self) -> bool {
        self.audio_enabled
    }

    /// Returns the provider display label (`"OpenRouter"`).
    pub fn label(&self) -> &'static str {
        Self::LABEL
    }

    /// Returns the chat completions endpoint URL.
    pub fn endpoint(&self) -> &'static str {
        Self::ENDPOINT
    }

    /// Returns whether streaming is enabled (`true`).
    pub fn stream(&self) -> bool {
        Self::STREAM
    }

    /// Returns the expected PCM input sample rate (`24_000` Hz).
    pub fn sample_rate(&self) -> u32 {
        Self::SAMPLE_RATE
    }

    /// Returns [`VoiceMode::NativeAudio`].
    pub fn voice_mode(&self) -> VoiceMode {
        VoiceMode::NativeAudio
    }

    /// Returns model-specific request options (`quick(this.model)`).
    pub fn options(&self) -> Map<String, Value> {
        quick_options(&self.model)
    }

    /// Builds chat-completions HTTP headers including `Authorization` and `X-Title: Opensky`.
    pub fn headers(&self) -> Result<Vec<(String, String)>, OpenRouterError> {
        build_headers(self.api_key.as_deref())
    }

    /// Builds the chat-completions request JSON payload for this model.
    pub fn payload(
        &self,
        messages: &[Value],
        dialogue: bool,
        desktop_tool: Option<&Value>,
    ) -> Value {
        build_chat_payload(&self.model, messages, dialogue, desktop_tool)
    }

    /// Builds a complete `POST` [`HttpRequest`] for this provider.
    pub fn build_request(
        &self,
        messages: &[Value],
        dialogue: bool,
        desktop_tool: Option<&Value>,
        timeout: Duration,
    ) -> Result<HttpRequest, OpenRouterError> {
        build_chat_request(
            self.api_key.as_deref(),
            &self.model,
            messages,
            dialogue,
            desktop_tool,
            timeout,
        )
    }

    /// Verifies that the selected OpenRouter model accepts direct audio input.
    pub fn voice_ready(&self) -> Result<(), OpenRouterError> {
        if !self.audio_enabled {
            return Err(OpenRouterError::AudioModelRequired);
        }
        Ok(())
    }

    /// Returns the rolling conversation history.
    pub fn history(&self) -> &ConversationHistory {
        &self.history
    }

    /// Returns a mutable reference to the rolling conversation history.
    pub fn history_mut(&mut self) -> &mut ConversationHistory {
        &mut self.history
    }

    /// Marks the session closed and clears stored conversation history.
    pub fn close(&mut self) {
        self.closed = true;
        self.history.clear();
    }

    /// Returns `true` after [`Self::close`] has been called.
    pub fn is_closed(&self) -> bool {
        self.closed
    }
}

/// OpenRouter client configuration using local Whisper speech-to-text (`16 kHz`).
///
/// Works with every model that can see the screen, not only models that hear audio.
/// Direct Rust counterpart of `class OpenRouterText extends WhisperGateway` in
/// `opensky/app/openrouter.js`.
#[derive(Clone)]
pub struct OpenRouterText {
    api_key: Option<String>,
    model: String,
    history: ConversationHistory,
    closed: bool,
}

impl fmt::Debug for OpenRouterText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenRouterText")
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("model", &self.model)
            .field("history_len", &self.history.messages().len())
            .field("closed", &self.closed)
            .finish()
    }
}

impl OpenRouterText {
    /// Whether this provider streams chat-completions responses (`true`).
    pub const STREAM: bool = STREAMING_ENABLED;
    /// Display label (`"OpenRouter"`).
    pub const LABEL: &'static str = PROVIDER_LABEL;
    /// Chat completions endpoint URL.
    pub const ENDPOINT: &'static str = CHAT_COMPLETIONS_ENDPOINT;
    /// Attribution header pair (`("X-Title", "Opensky")`).
    pub const HEADER_TITLE: (&'static str, &'static str) = (TITLE_HEADER_NAME, TITLE_HEADER_VALUE);
    /// Local Whisper PCM input sample rate (`16 kHz`).
    pub const SAMPLE_RATE: u32 = LOCAL_STT_SAMPLE_RATE;

    /// Creates a new local-STT [`OpenRouterText`] provider handle.
    pub fn new(api_key: Option<String>, model: impl Into<String>) -> Self {
        Self {
            api_key,
            model: model.into(),
            history: ConversationHistory::new(),
            closed: false,
        }
    }

    /// Returns the selected OpenRouter model identifier.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Returns the provider display label (`"OpenRouter"`).
    pub fn label(&self) -> &'static str {
        Self::LABEL
    }

    /// Returns the chat completions endpoint URL.
    pub fn endpoint(&self) -> &'static str {
        Self::ENDPOINT
    }

    /// Returns whether streaming is enabled (`true`).
    pub fn stream(&self) -> bool {
        Self::STREAM
    }

    /// Returns the expected PCM input sample rate (`16_000` Hz for local Whisper).
    pub fn sample_rate(&self) -> u32 {
        Self::SAMPLE_RATE
    }

    /// Returns [`VoiceMode::LocalWhisper`].
    pub fn voice_mode(&self) -> VoiceMode {
        VoiceMode::LocalWhisper
    }

    /// Returns model-specific request options (`quick(this.model)`).
    pub fn options(&self) -> Map<String, Value> {
        quick_options(&self.model)
    }

    /// Builds chat-completions HTTP headers including `Authorization` and `X-Title: Opensky`.
    pub fn headers(&self) -> Result<Vec<(String, String)>, OpenRouterError> {
        build_headers(self.api_key.as_deref())
    }

    /// Builds the chat-completions request JSON payload for this model.
    pub fn payload(
        &self,
        messages: &[Value],
        dialogue: bool,
        desktop_tool: Option<&Value>,
    ) -> Value {
        build_chat_payload(&self.model, messages, dialogue, desktop_tool)
    }

    /// Builds a complete `POST` [`HttpRequest`] for this provider.
    pub fn build_request(
        &self,
        messages: &[Value],
        dialogue: bool,
        desktop_tool: Option<&Value>,
        timeout: Duration,
    ) -> Result<HttpRequest, OpenRouterError> {
        build_chat_request(
            self.api_key.as_deref(),
            &self.model,
            messages,
            dialogue,
            desktop_tool,
            timeout,
        )
    }

    /// Checks readiness of the local Whisper speech-to-text backend, mirroring
    /// `WhisperGateway.voiceReady()`.
    pub async fn voice_ready<F, Fut>(&self, check_whisper: F) -> Result<(), OpenRouterError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(), String>>,
    {
        check_whisper()
            .await
            .map_err(OpenRouterError::WhisperUnavailable)
    }

    /// Returns the rolling conversation history.
    pub fn history(&self) -> &ConversationHistory {
        &self.history
    }

    /// Returns a mutable reference to the rolling conversation history.
    pub fn history_mut(&mut self) -> &mut ConversationHistory {
        &mut self.history
    }

    /// Marks the session closed and clears stored conversation history.
    pub fn close(&mut self) {
        self.closed = true;
        self.history.clear();
    }

    /// Returns `true` after [`Self::close`] has been called.
    pub fn is_closed(&self) -> bool {
        self.closed
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::os_connections::{HttpResponse, TransportError, TransportFuture};

    struct MockTransport {
        handler: Box<dyn Fn(HttpRequest) -> Result<HttpResponse, TransportError> + Send + Sync>,
        seen: Arc<Mutex<Vec<HttpRequest>>>,
    }

    impl MockTransport {
        fn new(
            handler: impl Fn(HttpRequest) -> Result<HttpResponse, TransportError>
            + Send
            + Sync
            + 'static,
        ) -> Self {
            Self {
                handler: Box::new(handler),
                seen: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn requests(&self) -> Vec<HttpRequest> {
            self.seen.lock().unwrap().clone()
        }
    }

    impl HttpTransport for MockTransport {
        fn send(&self, request: HttpRequest) -> TransportFuture<'_> {
            self.seen.lock().unwrap().push(request.clone());
            let result = (self.handler)(request);
            Box::pin(async move { result })
        }
    }

    fn router_entry(id: Value, input_modalities: Value, supported_parameters: Value) -> Value {
        json!({
            "id": id,
            "architecture": { "input_modalities": input_modalities },
            "supported_parameters": supported_parameters,
        })
    }

    #[test]
    fn valid_openrouter_model_matches_opensky_regex() {
        assert!(is_valid_openrouter_model("openai/gpt-6.1-terra"));
        assert!(is_valid_openrouter_model("google/gemini-3.5-flash:free"));
        assert!(is_valid_openrouter_model("~vendor/model_v1-rc.2"));
        assert!(!is_valid_openrouter_model(""));
        assert!(!is_valid_openrouter_model("bad id"));
        assert!(!is_valid_openrouter_model("org/model+vision"));
        assert!(!is_valid_openrouter_model("org/model\n"));
        assert!(is_valid_openrouter_model(&"a".repeat(MAX_MODEL_ID_LEN)));
        assert!(!is_valid_openrouter_model(
            &"a".repeat(MAX_MODEL_ID_LEN + 1)
        ));
    }

    #[test]
    fn has_capability_requires_exact_array_element() {
        let arr = json!(["text", "image", "audio"]);
        assert!(has_capability(Some(&arr), "image"));
        assert!(has_capability(Some(&arr), "audio"));
        assert!(!has_capability(Some(&arr), "video"));

        let str_val = json!("image");
        assert!(!has_capability(Some(&str_val), "image"));

        let obj_val = json!({ "image": true });
        assert!(!has_capability(Some(&obj_val), "image"));
        assert!(!has_capability(None, "image"));
    }

    #[test]
    fn filter_router_models_drops_invalid_and_sorts_audio_first() {
        // Mirrors onboarding.test.js plus sorting checks.
        let data = json!([
            null,
            router_entry(Value::Null, json!(["audio", "image"]), json!(["tools"])),
            router_entry(json!("bad id"), json!(["audio", "image"]), json!(["tools"])),
            router_entry(json!("wrong-input"), json!("image"), json!(["tools"])),
            router_entry(
                json!("wrong-tools"),
                json!(["audio", "image"]),
                json!("tools")
            ),
            router_entry(json!("broken"), json!(["audio", "image"]), json!({})),
            router_entry(
                json!("abc:batch"),
                json!(["audio", "image"]),
                json!(["tools"])
            ),
            router_entry(json!("no-tools"), json!(["audio", "image"]), json!([])),
            router_entry(
                json!("no-image"),
                json!(["text", "audio"]),
                json!(["tools"])
            ),
            router_entry(
                json!("z-vision"),
                json!(["text", "image"]),
                json!(["tools"])
            ),
            router_entry(json!("a-vision"), json!(["image"]), json!(["tools"])),
            router_entry(
                json!("z-audio"),
                json!(["audio", "image"]),
                json!(["tools"])
            ),
            router_entry(json!("abc"), json!(["audio", "image"]), json!(["tools"])),
            router_entry(json!("B-vision"), json!(["image"]), json!(["tools"])),
        ]);

        let filtered = filter_router_models(&data).unwrap();
        assert_eq!(
            filtered,
            vec![
                RouterModel {
                    id: "abc".to_string(),
                    audio: true,
                },
                RouterModel {
                    id: "z-audio".to_string(),
                    audio: true,
                },
                RouterModel {
                    id: "a-vision".to_string(),
                    audio: false,
                },
                RouterModel {
                    id: "B-vision".to_string(),
                    audio: false,
                },
                RouterModel {
                    id: "z-vision".to_string(),
                    audio: false,
                },
            ]
        );
    }

    #[test]
    fn filter_router_models_rejects_non_array_data() {
        assert_eq!(
            filter_router_models(&json!({ "not": "an array" })),
            Err(OpenRouterError::InvalidCatalogPayload)
        );
    }

    #[test]
    fn quick_options_enables_low_reasoning_for_targeted_models() {
        assert_eq!(
            quick_options("google/gemini-3.5-flash").get("reasoning"),
            Some(&json!({ "effort": "low" }))
        );
        assert_eq!(
            quick_options("google/gemini-4-neon").get("reasoning"),
            Some(&json!({ "effort": "low" }))
        );
        assert_eq!(
            quick_options("openai/gpt-6.1-terra").get("reasoning"),
            Some(&json!({ "effort": "low" }))
        );
        assert_eq!(
            quick_options("openai/gpt-6").get("reasoning"),
            Some(&json!({ "effort": "low" }))
        );
        assert!(quick_options("anthropic/claude-haiku-5.5").is_empty());
        assert!(quick_options("google/gemini-2.5-pro").is_empty());
        assert!(quick_options("openai/gpt-5").is_empty());
    }

    #[test]
    fn headers_include_x_title_and_redact_keys_in_debug() {
        let headers = build_headers(Some("sk-or-secret")).unwrap();
        assert_eq!(
            headers,
            vec![
                (
                    "Authorization".to_string(),
                    "Bearer sk-or-secret".to_string()
                ),
                ("Content-Type".to_string(), "application/json".to_string()),
                ("X-Title".to_string(), "Opensky".to_string()),
            ]
        );

        let anon = build_headers(Some("")).unwrap();
        assert!(!anon.iter().any(|(k, _)| k == "Authorization"));
        assert!(anon.iter().any(|(k, v)| k == "X-Title" && v == "Opensky"));

        assert_eq!(
            build_headers(Some("sk-or-bad\r\ninjected")),
            Err(OpenRouterError::InvalidApiKey)
        );

        let native = OpenRouter::new(Some("sk-or-super-secret".into()), "vision", true);
        let text = OpenRouterText::new(Some("sk-or-super-secret".into()), "vision");
        assert!(!format!("{native:?}").contains("sk-or-super-secret"));
        assert!(!format!("{text:?}").contains("sk-or-super-secret"));
        assert!(format!("{native:?}").contains("[REDACTED]"));
        assert!(format!("{text:?}").contains("[REDACTED]"));
    }

    #[test]
    fn openrouter_and_openrouter_text_statics_and_payloads() {
        let native = OpenRouter::new(Some("demo".into()), "openai/gpt-6.1-terra", true);
        let text = OpenRouterText::new(Some("demo".into()), "google/gemini-4-neon");

        assert_eq!(OpenRouter::LABEL, "OpenRouter");
        assert_eq!(OpenRouterText::LABEL, "OpenRouter");
        assert_eq!(OpenRouter::ENDPOINT, CHAT_COMPLETIONS_ENDPOINT);
        assert_eq!(OpenRouterText::ENDPOINT, CHAT_COMPLETIONS_ENDPOINT);
        assert_eq!(OpenRouter::HEADER_TITLE, ("X-Title", "Opensky"));
        assert_eq!(OpenRouterText::HEADER_TITLE, ("X-Title", "Opensky"));
        assert!(native.stream());
        assert!(text.stream());
        assert_eq!(native.sample_rate(), 24_000);
        assert_eq!(text.sample_rate(), 16_000);
        assert_eq!(native.voice_mode(), VoiceMode::NativeAudio);
        assert_eq!(text.voice_mode(), VoiceMode::LocalWhisper);
        assert!(native.voice_ready().is_ok());

        let silent = OpenRouter::new(Some("demo".into()), "vision", false);
        assert_eq!(
            silent.voice_ready(),
            Err(OpenRouterError::AudioModelRequired)
        );
        assert_eq!(
            silent.voice_ready().unwrap_err().to_string(),
            AUDIO_MODEL_REQUIRED_MESSAGE
        );

        let tool = wrap_function_tool(
            "desktop",
            "Control the screen",
            json!({ "type": "object", "properties": { "steps": { "type": "array" } } }),
        );
        let messages = vec![json!({ "role": "user", "content": "Open mail" })];

        let action_payload = native.payload(&messages, false, Some(&tool));
        assert_eq!(action_payload["model"], "openai/gpt-6.1-terra");
        assert_eq!(action_payload["stream"], true);
        assert_eq!(action_payload["reasoning"], json!({ "effort": "low" }));
        assert_eq!(action_payload["tools"], json!([tool]));

        let dialogue_payload = text.payload(&messages, true, Some(&tool));
        assert_eq!(dialogue_payload["model"], "google/gemini-4-neon");
        assert_eq!(dialogue_payload["stream"], true);
        assert_eq!(dialogue_payload["reasoning"], json!({ "effort": "low" }));
        assert!(dialogue_payload.get("tools").is_none());

        let req = native
            .build_request(&messages, false, Some(&tool), Duration::from_secs(90))
            .unwrap();
        assert_eq!(req.method, HttpMethod::Post);
        assert_eq!(req.url, CHAT_COMPLETIONS_ENDPOINT);
        assert!(
            req.headers
                .iter()
                .any(|(k, v)| k == "Authorization" && v == "Bearer demo")
        );
        assert!(
            req.headers
                .iter()
                .any(|(k, v)| k == "X-Title" && v == "Opensky")
        );
        assert_eq!(req.timeout, Duration::from_secs(90));
    }

    #[test]
    fn http_status_error_messages_match_chat_completions() {
        assert_eq!(
            format_http_status_error(401),
            "Check your OpenRouter API key."
        );
        assert_eq!(
            format_http_status_error(402),
            "OpenRouter needs more credits."
        );
        assert_eq!(
            format_http_status_error(429),
            "OpenRouter rate limit reached. Try again shortly."
        );
        assert_eq!(
            format_http_status_error(404),
            "OpenRouter returned 404. Check model availability."
        );
        assert_eq!(format_http_status_error(503), "OpenRouter returned 503.");
        assert_eq!(
            http_status_error(401).to_string(),
            "Check your OpenRouter API key."
        );
    }

    #[test]
    fn close_clears_conversation_history() {
        let mut native = OpenRouter::new(Some("demo".into()), "vision", true);
        native
            .history_mut()
            .remember(Some("hello"), "hi there", None);
        assert_eq!(native.history().messages().len(), 2);
        assert!(!native.is_closed());
        native.close();
        assert!(native.is_closed());
        assert!(native.history().messages().is_empty());

        let mut text = OpenRouterText::new(Some("demo".into()), "vision");
        text.history_mut().remember(Some("hello"), "hi there", None);
        assert_eq!(text.history().messages().len(), 2);
        text.close();
        assert!(text.is_closed());
        assert!(text.history().messages().is_empty());
    }

    #[tokio::test]
    async fn catalog_fetches_with_expected_url_and_timeout() {
        let body = json!({
            "data": [
                router_entry(json!("vision/a"), json!(["image"]), json!(["tools"])),
                router_entry(json!("audio/b"), json!(["image", "audio"]), json!(["tools"])),
                router_entry(json!("audio/b:batch"), json!(["image", "audio"]), json!(["tools"])),
            ]
        });
        let transport = MockTransport::new(move |_| {
            Ok(HttpResponse {
                status: 200,
                body: serde_json::to_vec(&body).unwrap(),
            })
        });

        let models = catalog(&transport).await.unwrap();
        assert_eq!(
            models,
            vec![
                RouterModel {
                    id: "audio/b".to_string(),
                    audio: true,
                },
                RouterModel {
                    id: "vision/a".to_string(),
                    audio: false,
                },
            ]
        );

        let seen = transport.requests();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].method, HttpMethod::Get);
        assert_eq!(seen[0].url, MODELS_URL);
        assert_eq!(seen[0].timeout, Duration::from_secs(8));
        assert!(seen[0].headers.is_empty());
    }

    #[tokio::test]
    async fn catalog_reports_unavailable_invalid_and_transport_errors() {
        let http_503 = MockTransport::new(|_| {
            Ok(HttpResponse {
                status: 503,
                body: Vec::new(),
            })
        });
        assert_eq!(
            catalog(&http_503).await,
            Err(OpenRouterError::CatalogUnavailable)
        );

        let redirect = MockTransport::new(|_| {
            Ok(HttpResponse {
                status: 302,
                body: Vec::new(),
            })
        });
        assert_eq!(
            catalog(&redirect).await,
            Err(OpenRouterError::CatalogUnavailable)
        );

        let bad_json = MockTransport::new(|_| {
            Ok(HttpResponse {
                status: 200,
                body: b"not-json".to_vec(),
            })
        });
        assert_eq!(
            catalog(&bad_json).await,
            Err(OpenRouterError::InvalidCatalogPayload)
        );

        let missing_data = MockTransport::new(|_| {
            Ok(HttpResponse {
                status: 200,
                body: br#"{"items":[]}"#.to_vec(),
            })
        });
        assert_eq!(
            catalog(&missing_data).await,
            Err(OpenRouterError::InvalidCatalogPayload)
        );

        let net_err = MockTransport::new(|_| Err(TransportError::network("connection reset")));
        assert_eq!(
            catalog(&net_err).await,
            Err(OpenRouterError::Transport("connection reset".to_string()))
        );
    }

    #[tokio::test]
    async fn openrouter_text_voice_ready_delegates_to_whisper_probe() {
        let text = OpenRouterText::new(Some("demo".into()), "vision/a");
        assert!(text.voice_ready(|| async { Ok(()) }).await.is_ok());
        assert_eq!(
            text.voice_ready(|| async { Err("Whisper model missing.".to_string()) })
                .await,
            Err(OpenRouterError::WhisperUnavailable(
                "Whisper model missing.".to_string()
            ))
        );
    }
}
