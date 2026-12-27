//! OpenSky TrustedRouter public catalog discovery and streaming client.
//!
//! Pure-Rust clean-room port of OpenSky's `opensky/app/trustedrouter.js` together
//! with the model-validation and capability-filtering subset it imports from
//! `opensky/app/providers.js` (`validModel`, `hasCapability`, `routerModels`) and
//! the gateway metadata inherited from `WhisperGateway` in `opensky/app/vercel.js`:
//!
//! - Credential-free `GET https://api.trustedrouter.com/v1/models` with an 8 s
//!   timeout and redirect refusal (`redirect: "error"`).
//! - Strict model-ID validation (`/^[~a-zA-Z0-9._:/-]{1,160}$/`), `:batch`
//!   exclusion, array-typed capability checks (`input_modalities` includes
//!   `"image"`, `output_modalities` includes `"text"`, `supported_parameters`
//!   includes `"tools"`), deduplication, and deterministic locale-style sorting.
//! - [`TrustedRouter`] streaming `/v1/chat/completions` client reusing
//!   [`crate::os_chat_stream`] with a separate sensitive bearer key
//!   (`TRUSTEDROUTER_API_KEY`, prefix `sk-tr-v1-`), redirect refusal, and
//!   redacted `Debug` / error output.

use std::collections::BTreeSet;
use std::fmt;
use std::time::Duration;

use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use reqwest::redirect::Policy;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use crate::ProviderError;
use crate::os_chat_stream::{
    AssistantMessage, CancelSignal, ChatStreamError, DEFAULT_REQUEST_TIMEOUT,
    build_vision_user_message, read_reqwest_response,
};

/// Base OpenAI-compatible REST URL for TrustedRouter.
pub const BASE_URL: &str = "https://api.trustedrouter.com/v1";

/// Public model catalogue endpoint (queried without credentials).
pub const MODELS_URL: &str = "https://api.trustedrouter.com/v1/models";

/// Chat Completions streaming endpoint for TrustedRouter.
pub const CHAT_COMPLETIONS_URL: &str = "https://api.trustedrouter.com/v1/chat/completions";

/// Canonical provider identifier used in OpenSky preferences.
pub const PROVIDER_ID: &str = "trustedrouter";

/// Human-readable provider label matching `TrustedRouter.label`.
pub const PROVIDER_LABEL: &str = "TrustedRouter";

/// Environment variable holding a TrustedRouter API key.
pub const KEY_ENV: &str = "TRUSTEDROUTER_API_KEY";

/// API key prefix identifying TrustedRouter credentials.
pub const KEY_PREFIX: &str = "sk-tr-v1-";

/// Default model identifier configured for TrustedRouter in OpenSky.
pub const DEFAULT_MODEL: &str = "anthropic/claude-haiku-5.5";

/// Whether TrustedRouter uses SSE streaming (`TrustedRouter.stream = true`).
pub const STREAM: bool = true;

/// Local Whisper PCM sample rate inherited from `WhisperGateway.rate`.
pub const AUDIO_SAMPLE_RATE_HZ: u32 = 16_000;

/// Request timeout for public model list discovery (`AbortSignal.timeout(8000)`).
pub const MODELS_TIMEOUT: Duration = Duration::from_secs(8);

/// Maximum allowed length (in ASCII bytes/chars) for a TrustedRouter model ID.
pub const MAX_MODEL_ID_LEN: usize = 160;

/// Maximum response body accepted from the public `/models` catalogue (4 MiB).
pub const MAX_CATALOG_BYTES: usize = 4 * 1024 * 1024;

/// User-facing error text thrown when the public model list cannot be read.
pub const UNAVAILABLE_MESSAGE: &str = "TrustedRouter model list unavailable.";

/// One compatible model entry returned by [`trusted_router_models_from_response`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TrustedRouterModel {
    pub id: String,
}

impl TrustedRouterModel {
    /// Creates a new model entry with the given identifier.
    pub fn new(id: impl Into<String>) -> Self {
        Self { id: id.into() }
    }
}

/// Errors produced by TrustedRouter model discovery or streaming calls.
///
/// Error messages never include raw API keys, raw HTTP response bodies, or
/// underlying transport details that could echo request headers.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TrustedRouterError {
    /// Public model catalogue fetch, redirect check, status check, or JSON validation failed.
    #[error("{UNAVAILABLE_MESSAGE}")]
    Unavailable,

    /// Supplied API key was empty or whitespace-only.
    #[error("TrustedRouter API key is missing.")]
    MissingApiKey,

    /// Supplied API key contained characters rejected by HTTP header validation.
    #[error("Invalid TrustedRouter request header.")]
    InvalidHeader,

    /// Failed to construct the no-redirect `reqwest::Client`.
    #[error("Could not initialize TrustedRouter HTTP client.")]
    ClientInit,

    /// Network or redirect error before a valid HTTP response was received.
    #[error("TrustedRouter request failed. Check your network and API key.")]
    RequestFailed,

    /// Streaming or non-streaming response handling error from [`crate::os_chat_stream`].
    #[error("{0}")]
    Stream(#[from] ChatStreamError),
}

impl From<TrustedRouterError> for ProviderError {
    fn from(err: TrustedRouterError) -> Self {
        match err {
            TrustedRouterError::MissingApiKey
            | TrustedRouterError::InvalidHeader
            | TrustedRouterError::ClientInit => ProviderError::Config(err.to_string()),
            other => ProviderError::Transport(other.to_string()),
        }
    }
}

/// Returns `true` if `id` matches OpenSky's model-ID regex `/^[~a-zA-Z0-9._:/-]{1,160}$/`.
pub fn is_valid_model_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    (1..=MAX_MODEL_ID_LEN).contains(&bytes.len())
        && bytes.iter().all(|&b| {
            b.is_ascii_alphanumeric() || matches!(b, b'~' | b'.' | b'_' | b':' | b'/' | b'-')
        })
}

/// Returns `true` when `list` is a JSON array containing the exact string `name`.
///
/// Mirrors OpenSky's `providers.hasCapability`: strings are explicitly rejected
/// even though JavaScript strings also expose `.includes()`.
pub fn has_capability(list: Option<&Value>, name: &str) -> bool {
    list.and_then(Value::as_array)
        .is_some_and(|items| items.iter().any(|item| item.as_str() == Some(name)))
}

/// Filters, deduplicates, and sorts raw catalogue entries using TrustedRouter's
/// compatibility rules (`trustedRouterModels` + `routerModels`).
///
/// An entry is kept only when:
/// - it is a JSON object with a string `id` matching [`is_valid_model_id`]
/// - `id` does not end with `":batch"`
/// - `architecture.input_modalities` is a JSON array containing `"image"`
/// - `architecture.output_modalities` is a JSON array containing `"text"`
/// - `supported_parameters` is a JSON array containing `"tools"`
///
/// Malformed entries (such as `null` or entries with non-array fields) are skipped.
pub fn filter_trusted_router_models(entries: &[Value]) -> Vec<TrustedRouterModel> {
    let mut ids = BTreeSet::new();
    for entry in entries {
        let Some(obj) = entry.as_object() else {
            continue;
        };
        let Some(id) = obj.get("id").and_then(Value::as_str) else {
            continue;
        };
        if !is_valid_model_id(id) || id.ends_with(":batch") {
            continue;
        }
        let Some(architecture) = obj.get("architecture").and_then(Value::as_object) else {
            continue;
        };
        let input_modalities = architecture.get("input_modalities");
        let output_modalities = architecture.get("output_modalities");
        let supported_parameters = obj.get("supported_parameters");

        if has_capability(input_modalities, "image")
            && has_capability(output_modalities, "text")
            && has_capability(supported_parameters, "tools")
        {
            ids.insert(id.to_string());
        }
    }

    let mut models: Vec<TrustedRouterModel> =
        ids.into_iter().map(TrustedRouterModel::new).collect();
    models.sort_by(|a, b| cmp_model_ids(&a.id, &b.id));
    models
}

/// Parses a decoded `/models` JSON payload, returning [`TrustedRouterError::Unavailable`]
/// if `data` is missing or not a JSON array.
pub fn parse_trusted_router_models_value(
    payload: &Value,
) -> Result<Vec<TrustedRouterModel>, TrustedRouterError> {
    let data = payload
        .get("data")
        .and_then(Value::as_array)
        .ok_or(TrustedRouterError::Unavailable)?;
    Ok(filter_trusted_router_models(data))
}

/// Validates an HTTP status code and raw JSON response body from `/models`.
pub fn trusted_router_models_from_response(
    status: u16,
    body: &[u8],
) -> Result<Vec<TrustedRouterModel>, TrustedRouterError> {
    if !(200..300).contains(&status) {
        return Err(TrustedRouterError::Unavailable);
    }
    let payload: Value =
        serde_json::from_slice(body).map_err(|_| TrustedRouterError::Unavailable)?;
    parse_trusted_router_models_value(&payload)
}

/// Returns a redirect policy that rejects every HTTP redirect (`redirect: "error"`).
pub fn no_redirect_policy() -> Policy {
    Policy::custom(|attempt| attempt.error("redirects are not allowed"))
}

/// Builds a `reqwest::Client` configured to refuse all redirects.
pub fn build_http_client(connect_timeout: Duration) -> Result<reqwest::Client, TrustedRouterError> {
    reqwest::Client::builder()
        .redirect(no_redirect_policy())
        .connect_timeout(connect_timeout)
        .build()
        .map_err(|_| TrustedRouterError::ClientInit)
}

/// Fetches the public TrustedRouter model catalogue without credentials.
pub async fn fetch_trusted_router_models() -> Result<Vec<TrustedRouterModel>, TrustedRouterError> {
    let client = build_http_client(MODELS_TIMEOUT)?;
    fetch_trusted_router_models_at(MODELS_URL, &client).await
}

/// Fetches the public TrustedRouter model catalogue using a caller-supplied client.
///
/// The caller's client should be configured with [`no_redirect_policy`] to match
/// OpenSky's `redirect: "error"` guarantee.
pub async fn fetch_trusted_router_models_with_client(
    client: &reqwest::Client,
) -> Result<Vec<TrustedRouterModel>, TrustedRouterError> {
    fetch_trusted_router_models_at(MODELS_URL, client).await
}

/// Fetches a TrustedRouter-compatible `/models` catalogue from `models_url` without
/// sending credentials, enforcing [`MODELS_TIMEOUT`] and [`MAX_CATALOG_BYTES`].
pub async fn fetch_trusted_router_models_at(
    models_url: &str,
    client: &reqwest::Client,
) -> Result<Vec<TrustedRouterModel>, TrustedRouterError> {
    let response = client
        .get(models_url)
        .timeout(MODELS_TIMEOUT)
        .send()
        .await
        .map_err(|_| TrustedRouterError::Unavailable)?;
    let status = response.status().as_u16();
    if !response.status().is_success() {
        return Err(TrustedRouterError::Unavailable);
    }
    let body = read_bounded_body(response, MAX_CATALOG_BYTES).await?;
    trusted_router_models_from_response(status, &body)
}

/// OpenSky-compatible streaming client for TrustedRouter (`class TrustedRouter extends WhisperGateway`).
#[derive(Clone)]
pub struct TrustedRouter {
    api_key: String,
    model: String,
    endpoint: String,
    request_timeout: Duration,
    client: reqwest::Client,
}

impl fmt::Debug for TrustedRouter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TrustedRouter")
            .field("label", &PROVIDER_LABEL)
            .field("stream", &STREAM)
            .field("sample_rate_hz", &AUDIO_SAMPLE_RATE_HZ)
            .field("model", &self.model)
            .field("endpoint", &self.endpoint)
            .field("request_timeout", &self.request_timeout)
            .field("api_key", &"[REDACTED]")
            .finish()
    }
}

impl TrustedRouter {
    /// Creates a new TrustedRouter client with a dedicated no-redirect HTTP client.
    pub fn new(
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Result<Self, TrustedRouterError> {
        let client = build_http_client(Duration::from_secs(10))?;
        Self::with_client(api_key, model, client)
    }

    /// Creates a new TrustedRouter client using a caller-supplied `reqwest::Client`.
    pub fn with_client(
        api_key: impl Into<String>,
        model: impl Into<String>,
        client: reqwest::Client,
    ) -> Result<Self, TrustedRouterError> {
        let api_key = api_key.into();
        if api_key.trim().is_empty() {
            return Err(TrustedRouterError::MissingApiKey);
        }
        Ok(Self {
            api_key,
            model: model.into(),
            endpoint: CHAT_COMPLETIONS_URL.to_string(),
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            client,
        })
    }

    /// Overrides the chat-completions endpoint URL (primarily for tests).
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = endpoint.into();
        self
    }

    /// Overrides the per-request streaming timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = timeout;
        self
    }

    /// Returns the provider display label (`"TrustedRouter"`).
    pub const fn label(&self) -> &'static str {
        PROVIDER_LABEL
    }

    /// Returns whether this client streams SSE responses (`true`).
    pub const fn stream(&self) -> bool {
        STREAM
    }

    /// Returns the Whisper local audio sample rate (`16_000` Hz).
    pub const fn sample_rate_hz(&self) -> u32 {
        AUDIO_SAMPLE_RATE_HZ
    }

    /// Returns the configured Chat Completions endpoint URL.
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Returns the configured model identifier.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Builds HTTP headers with `Content-Type: application/json` and a sensitive
    /// `Authorization: Bearer <key>` header.
    pub fn build_headers(&self) -> Result<HeaderMap, TrustedRouterError> {
        if self.api_key.trim().is_empty() {
            return Err(TrustedRouterError::MissingApiKey);
        }
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let mut auth = HeaderValue::from_str(&format!("Bearer {}", self.api_key))
            .map_err(|_| TrustedRouterError::InvalidHeader)?;
        auth.set_sensitive(true);
        headers.insert(AUTHORIZATION, auth);
        Ok(headers)
    }

    /// Builds a streaming Chat Completions request body.
    pub fn build_request_body(&self, messages: Vec<Value>, tools: Option<&[Value]>) -> Value {
        let mut body = json!({
            "model": self.model,
            "messages": messages,
            "stream": STREAM,
        });
        if let Some(tool_defs) = tools
            && !tool_defs.is_empty()
            && let Some(obj) = body.as_object_mut()
        {
            obj.insert("tools".to_string(), Value::Array(tool_defs.to_vec()));
        }
        body
    }

    /// Builds a single-round multimodal vision request body using
    /// [`build_vision_user_message`].
    pub fn build_vision_request_body(
        &self,
        system_prompt: &str,
        text_prompt: &str,
        image_data_url: &str,
        hint: Option<&str>,
        tools: &[Value],
    ) -> Value {
        let user_message =
            build_vision_user_message(0, Some(text_prompt), None, None, hint, image_data_url);
        let messages = vec![
            json!({
                "role": "system",
                "content": system_prompt,
            }),
            user_message,
        ];
        self.build_request_body(messages, Some(tools))
    }

    /// Sends a streaming Chat Completions request and parses the SSE or JSON response
    /// via [`read_reqwest_response`].
    pub async fn send_chat_stream<F>(
        &self,
        messages: Vec<Value>,
        tools: Option<&[Value]>,
        cancel: Option<&CancelSignal>,
        on_text: F,
    ) -> Result<Option<AssistantMessage>, TrustedRouterError>
    where
        F: FnMut(&str),
    {
        if cancel.is_some_and(CancelSignal::is_cancelled) {
            return Err(TrustedRouterError::Stream(ChatStreamError::Aborted));
        }

        let headers = self.build_headers()?;
        let body = self.build_request_body(messages, tools);
        let request = self
            .client
            .post(&self.endpoint)
            .headers(headers)
            .json(&body);

        let send_fut = request.send();
        let response = match cancel {
            Some(sig) => {
                tokio::select! {
                    biased;
                    _ = sig.cancelled() => return Err(TrustedRouterError::Stream(ChatStreamError::Aborted)),
                    res = send_fut => res,
                }
            }
            None => send_fut.await,
        }
        .map_err(|err| {
            if err.is_timeout() {
                TrustedRouterError::Stream(ChatStreamError::Timeout)
            } else {
                TrustedRouterError::RequestFailed
            }
        })?;

        let msg = read_reqwest_response(
            response,
            cancel,
            Some(self.request_timeout),
            PROVIDER_LABEL,
            on_text,
        )
        .await?;
        Ok(msg)
    }

    /// Sends a multimodal screen-inspection request with a `system` prompt, user text,
    /// `image_url` data URI, optional hint, and OpenAI function tool definitions.
    #[allow(clippy::too_many_arguments)]
    pub async fn ask_screen<F>(
        &self,
        system_prompt: &str,
        text_prompt: &str,
        image_data_url: &str,
        hint: Option<&str>,
        tools: &[Value],
        cancel: Option<&CancelSignal>,
        on_text: F,
    ) -> Result<Option<AssistantMessage>, TrustedRouterError>
    where
        F: FnMut(&str),
    {
        let user_message =
            build_vision_user_message(0, Some(text_prompt), None, None, hint, image_data_url);
        let messages = vec![
            json!({
                "role": "system",
                "content": system_prompt,
            }),
            user_message,
        ];
        self.send_chat_stream(messages, Some(tools), cancel, on_text)
            .await
    }
}

async fn read_bounded_body(
    mut response: reqwest::Response,
    max_bytes: usize,
) -> Result<Vec<u8>, TrustedRouterError> {
    if let Some(len) = response.content_length()
        && len > max_bytes as u64
    {
        return Err(TrustedRouterError::Unavailable);
    }
    let mut body = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| TrustedRouterError::Unavailable)?
    {
        if body.len().saturating_add(chunk.len()) > max_bytes {
            return Err(TrustedRouterError::Unavailable);
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

fn cmp_model_ids(a: &str, b: &str) -> std::cmp::Ordering {
    a.bytes()
        .map(|byte| byte.to_ascii_lowercase())
        .cmp(b.bytes().map(|byte| byte.to_ascii_lowercase()))
        .then_with(|| a.cmp(b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn vision_entry(id: &str, input: &[&str], output: &[&str], parameters: &[&str]) -> Value {
        json!({
            "id": id,
            "architecture": {
                "input_modalities": input,
                "output_modalities": output,
            },
            "supported_parameters": parameters,
        })
    }

    fn loopback_no_redirect_client() -> reqwest::Client {
        reqwest::Client::builder()
            .redirect(no_redirect_policy())
            .no_proxy()
            .build()
            .expect("client builds")
    }

    async fn spawn_one_shot_server(
        response_bytes: Vec<u8>,
    ) -> (String, tokio::task::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept");
            let mut buf = Vec::new();
            let mut tmp = [0u8; 2048];
            let header_end = loop {
                let n = socket.read(&mut tmp).await.expect("read request");
                if n == 0 {
                    break buf.len();
                }
                buf.extend_from_slice(&tmp[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos + 4;
                }
            };
            let header_str = String::from_utf8_lossy(&buf[..header_end]).to_string();
            let content_length = header_str
                .lines()
                .find_map(|line| {
                    let (name, val) = line.split_once(':')?;
                    if name.eq_ignore_ascii_case("content-length") {
                        val.trim().parse::<usize>().ok()
                    } else {
                        None
                    }
                })
                .unwrap_or(0);
            while buf.len() < header_end + content_length {
                let n = socket.read(&mut tmp).await.expect("read body");
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
            }
            socket
                .write_all(&response_bytes)
                .await
                .expect("write response");
            let _ = socket.shutdown().await;
            String::from_utf8_lossy(&buf).to_string()
        });
        (format!("http://{addr}"), handle)
    }

    #[test]
    fn valid_model_id_accepts_and_rejects_boundary_cases() {
        assert!(is_valid_model_id(DEFAULT_MODEL));
        assert!(is_valid_model_id("vendor/model-1.0_alpha:free~test"));
        assert!(is_valid_model_id(&"a".repeat(MAX_MODEL_ID_LEN)));

        assert!(!is_valid_model_id(""));
        assert!(!is_valid_model_id(&"a".repeat(MAX_MODEL_ID_LEN + 1)));
        assert!(!is_valid_model_id("bad id"));
        assert!(!is_valid_model_id("@org/model+vision"));
        assert!(!is_valid_model_id("vendor/model?foo=1"));
        assert!(!is_valid_model_id("vendor/modël"));
    }

    #[test]
    fn has_capability_requires_json_array() {
        assert!(has_capability(Some(&json!(["text", "image"])), "image"));
        assert!(!has_capability(Some(&json!(["text", "image"])), "audio"));
        assert!(!has_capability(Some(&json!("image")), "image"));
        assert!(!has_capability(Some(&json!({"image": true})), "image"));
        assert!(!has_capability(None, "image"));
    }

    #[test]
    fn catalog_filters_deduplicates_and_sorts_without_credentials() {
        let payload = json!({
            "data": [
                vision_entry(DEFAULT_MODEL, &["text", "image"], &["text"], &["tools"]),
                vision_entry(DEFAULT_MODEL, &["text", "image"], &["text"], &["tools"]),
                vision_entry("vendor/text-only", &["text"], &["text"], &["tools"]),
                vision_entry("vendor/image-output", &["image"], &["image"], &["tools"]),
                vision_entry("vendor/no-tools", &["image"], &["text"], &[]),
                vision_entry("vendor/batch:batch", &["text", "image"], &["text"], &["tools"]),
                vision_entry("bad id", &["text", "image"], &["text"], &["tools"]),
                {
                    "id": "vendor/string-modalities",
                    "architecture": {
                        "input_modalities": "image",
                        "output_modalities": "text"
                    },
                    "supported_parameters": "tools"
                },
                {
                    "id": "vendor/missing-params",
                    "architecture": {
                        "input_modalities": ["image"],
                        "output_modalities": ["text"]
                    }
                },
                Value::Null,
            ]
        });
        let body = serde_json::to_vec(&payload).expect("serialize payload");
        let models = trusted_router_models_from_response(200, &body).expect("catalog parses");
        assert_eq!(models, vec![TrustedRouterModel::new(DEFAULT_MODEL)]);
        assert_eq!(
            serde_json::to_value(&models).expect("serialize models"),
            json!([{ "id": DEFAULT_MODEL }])
        );
    }

    #[test]
    fn catalog_sorting_is_case_insensitive_and_deterministic() {
        let entries = vec![
            vision_entry("openai/gpt-6.1-terra", &["image"], &["text"], &["tools"]),
            vision_entry("Anthropic/claude-haiku", &["image"], &["text"], &["tools"]),
            vision_entry(
                "google/gemini-4",
                &["image", "audio"],
                &["text"],
                &["tools"],
            ),
        ];
        let models = filter_trusted_router_models(&entries);
        let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(
            ids,
            vec![
                "Anthropic/claude-haiku",
                "google/gemini-4",
                "openai/gpt-6.1-terra",
            ]
        );
    }

    #[test]
    fn catalog_rejects_non_2xx_invalid_json_and_non_array_data() {
        assert_eq!(
            trusted_router_models_from_response(503, b""),
            Err(TrustedRouterError::Unavailable)
        );
        assert_eq!(
            trusted_router_models_from_response(200, br#"{"data":{}}"#),
            Err(TrustedRouterError::Unavailable)
        );
        assert_eq!(
            trusted_router_models_from_response(200, br#"{}"#),
            Err(TrustedRouterError::Unavailable)
        );
        assert_eq!(
            trusted_router_models_from_response(200, b"not-json"),
            Err(TrustedRouterError::Unavailable)
        );
        assert_eq!(
            TrustedRouterError::Unavailable.to_string(),
            "TrustedRouter model list unavailable."
        );
    }

    #[test]
    fn metadata_headers_and_redacted_debug() {
        let client = TrustedRouter::new("synthetic-trustedrouter", DEFAULT_MODEL)
            .expect("client constructs");
        assert_eq!(client.label(), "TrustedRouter");
        assert!(client.stream());
        assert_eq!(client.sample_rate_hz(), 16_000);
        assert_eq!(client.endpoint(), CHAT_COMPLETIONS_URL);
        assert_eq!(client.model(), DEFAULT_MODEL);

        let debug_text = format!("{client:?}");
        assert!(!debug_text.contains("synthetic-trustedrouter"));
        assert!(debug_text.contains("[REDACTED]"));

        let headers = client.build_headers().expect("headers build");
        assert_eq!(
            headers.get(CONTENT_TYPE).and_then(|v| v.to_str().ok()),
            Some("application/json")
        );
        let auth = headers.get(AUTHORIZATION).expect("auth header present");
        assert!(auth.is_sensitive());
        assert_eq!(auth.to_str().ok(), Some("Bearer synthetic-trustedrouter"));

        assert_eq!(
            TrustedRouter::new("   ", DEFAULT_MODEL).unwrap_err(),
            TrustedRouterError::MissingApiKey
        );
        let bad = TrustedRouter::new("bad\nkey", DEFAULT_MODEL).expect("client builds");
        assert_eq!(
            bad.build_headers().unwrap_err(),
            TrustedRouterError::InvalidHeader
        );
    }

    #[test]
    fn build_vision_request_body_sets_stream_tools_and_image() {
        let client = TrustedRouter::new("synthetic-key", DEFAULT_MODEL).expect("client");
        let tools = vec![json!({
            "type": "function",
            "function": { "name": "desktop", "parameters": { "type": "object" } }
        })];
        let body = client.build_vision_request_body(
            "system rules",
            "What is on my screen?",
            "data:image/jpeg;base64,AA==",
            None,
            &tools,
        );
        assert_eq!(body["model"], DEFAULT_MODEL);
        assert_eq!(body["stream"], true);
        assert_eq!(body["tools"][0]["function"]["name"], "desktop");
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][1]["content"][0]["type"], "text");
        assert_eq!(body["messages"][1]["content"][1]["type"], "image_url");
    }

    #[test]
    fn error_converts_to_provider_error_variants() {
        assert!(matches!(
            ProviderError::from(TrustedRouterError::MissingApiKey),
            ProviderError::Config(_)
        ));
        assert!(matches!(
            ProviderError::from(TrustedRouterError::InvalidHeader),
            ProviderError::Config(_)
        ));
        assert!(matches!(
            ProviderError::from(TrustedRouterError::Unavailable),
            ProviderError::Transport(_)
        ));
        assert!(matches!(
            ProviderError::from(TrustedRouterError::RequestFailed),
            ProviderError::Transport(_)
        ));
    }

    #[tokio::test]
    async fn fetch_models_success_and_omits_auth() {
        let body = serde_json::to_string(&json!({
            "data": [
                vision_entry(DEFAULT_MODEL, &["text", "image"], &["text"], &["tools"]),
                vision_entry("vendor/text-only", &["text"], &["text"], &["tools"]),
            ]
        }))
        .expect("json");
        let raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let (base, handle) = spawn_one_shot_server(raw.into_bytes()).await;
        let client = loopback_no_redirect_client();
        let list = fetch_trusted_router_models_at(&format!("{base}/v1/models"), &client)
            .await
            .expect("models fetched");
        let req = handle.await.expect("server join");
        assert!(req.starts_with("GET /v1/models HTTP/1.1\r\n"));
        assert!(!req.to_ascii_lowercase().contains("\r\nauthorization:"));
        assert_eq!(list, vec![TrustedRouterModel::new(DEFAULT_MODEL)]);
    }

    #[tokio::test]
    async fn fetch_models_refuses_redirects_and_503() {
        let redirect = b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:9/other\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec();
        let (base, handle) = spawn_one_shot_server(redirect).await;
        let client = loopback_no_redirect_client();
        let err = fetch_trusted_router_models_at(&format!("{base}/v1/models"), &client)
            .await
            .unwrap_err();
        let _ = handle.await;
        assert_eq!(err, TrustedRouterError::Unavailable);

        let err_503 =
            b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                .to_vec();
        let (base2, handle2) = spawn_one_shot_server(err_503).await;
        let err2 = fetch_trusted_router_models_at(&format!("{base2}/v1/models"), &client)
            .await
            .unwrap_err();
        let _ = handle2.await;
        assert_eq!(err2, TrustedRouterError::Unavailable);
    }

    #[tokio::test]
    async fn ask_screen_streams_sse_with_bearer_auth() {
        let sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"A browser window\"},\"finish_reason\":\"stop\"}]}\n\n";
        let raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            sse.len(),
            sse
        );
        let (base, handle) = spawn_one_shot_server(raw.into_bytes()).await;
        let client = TrustedRouter::with_client(
            "synthetic-trustedrouter",
            DEFAULT_MODEL,
            loopback_no_redirect_client(),
        )
        .expect("client")
        .with_endpoint(format!("{base}/v1/chat/completions"));
        let tools = vec![json!({
            "type": "function",
            "function": { "name": "desktop", "parameters": { "type": "object" } }
        })];
        let mut streamed = String::new();
        let msg = client
            .ask_screen(
                "system",
                "What is on my screen?",
                "data:image/jpeg;base64,AA==",
                None,
                &tools,
                None,
                |chunk| streamed.push_str(chunk),
            )
            .await
            .expect("stream succeeds")
            .expect("assistant message");
        let req = handle.await.expect("server join");
        assert!(req.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"));
        assert!(
            req.to_ascii_lowercase()
                .contains("\r\nauthorization: bearer synthetic-trustedrouter\r\n")
        );
        let body_str = req.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
        let parsed: Value = serde_json::from_str(body_str).expect("json body");
        assert_eq!(parsed["model"], DEFAULT_MODEL);
        assert_eq!(parsed["stream"], true);
        assert_eq!(parsed["tools"][0]["function"]["name"], "desktop");
        assert_eq!(parsed["messages"][1]["content"][1]["type"], "image_url");
        assert_eq!(streamed, "A browser window");
        assert_eq!(msg.content.as_deref(), Some("A browser window"));
    }

    #[tokio::test]
    async fn ask_screen_refuses_redirect_and_maps_401() {
        let redirect = b"HTTP/1.1 307 Temporary Redirect\r\nLocation: http://127.0.0.1:9/evil\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec();
        let (base, handle) = spawn_one_shot_server(redirect).await;
        let client = TrustedRouter::with_client(
            "synthetic-trustedrouter",
            DEFAULT_MODEL,
            loopback_no_redirect_client(),
        )
        .expect("client")
        .with_endpoint(format!("{base}/v1/chat/completions"));
        let err = client
            .ask_screen(
                "system",
                "hi",
                "data:image/jpeg;base64,AA==",
                None,
                &[],
                None,
                |_| {},
            )
            .await
            .unwrap_err();
        let _ = handle.await;
        assert_eq!(err, TrustedRouterError::RequestFailed);

        let unauth =
            b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec();
        let (base2, handle2) = spawn_one_shot_server(unauth).await;
        let client2 = TrustedRouter::with_client(
            "synthetic-trustedrouter",
            DEFAULT_MODEL,
            loopback_no_redirect_client(),
        )
        .expect("client")
        .with_endpoint(format!("{base2}/v1/chat/completions"));
        let err2 = client2
            .ask_screen(
                "system",
                "hi",
                "data:image/jpeg;base64,AA==",
                None,
                &[],
                None,
                |_| {},
            )
            .await
            .unwrap_err();
        let _ = handle2.await;
        assert!(matches!(
            err2,
            TrustedRouterError::Stream(ChatStreamError::HttpStatus { status: 401, .. })
        ));
    }
}
