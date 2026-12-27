use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use base64::Engine;
use futures_util::SinkExt;
use reqwest::{RequestBuilder, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::{
    client::IntoClientRequest,
    http::{HeaderValue, Request, header::AUTHORIZATION},
};

use crate::ProviderError;
use crate::router::{
    DiscoveredModel, ModelVerificationState, ProviderRoute, http_base, redact_provider_text,
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[must_use = "Never execute a plan unless completed_cleanly is true"]
pub struct StreamCompletionResult {
    pub text: String,
    pub completed_cleanly: bool,
    pub latency_ms: u32,
}

const PROBE_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

/// Builds the OpenAI Realtime WebSocket session update payload (`24 kHz` PCM16 + server VAD).
pub fn openai_realtime_session_config(instructions: &str, voice: &str) -> Value {
    json!({
        "type": "session.update",
        "session": {
            "modalities": ["text", "audio"],
            "instructions": instructions,
            "voice": voice,
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "turn_detection": {
                "type": "server_vad",
                "silence_duration_ms": 270,
                "prefix_padding_ms": 200
            }
        }
    })
}

/// Builds a Gemini Live `BidiGenerateContent` setup message (`16 kHz` in / `24 kHz` out,
/// native `START_OF_ACTIVITY_INTERRUPTS` barge-in).
pub fn gemini_live_setup_payload(model: &str, system_instruction: &str) -> Value {
    json!({
        "setup": {
            "model": format!("models/{model}"),
            "generationConfig": {
                "responseModalities": ["AUDIO", "TEXT"],
                "speechConfig": {
                    "voiceConfig": { "prebuiltVoiceConfig": { "voiceName": "Aoede" } }
                }
            },
            "realtimeInputConfig": {
                "automaticActivityDetection": {
                    "disabled": false,
                    "silenceDurationMs": 260
                },
                "activityHandling": "START_OF_ACTIVITY_INTERRUPTS"
            },
            "systemInstruction": {
                "parts": [{ "text": system_instruction }]
            }
        }
    })
}

/// Encodes a 20 ms `16 kHz` PCM16 audio chunk for Gemini Live `realtimeInput`.
pub fn gemini_live_audio_chunk(pcm16_le: &[u8]) -> Value {
    let b64 = base64::engine::general_purpose::STANDARD.encode(pcm16_le);
    json!({
        "realtimeInput": {
            "mediaChunks": [{
                "mimeType": "audio/pcm;rate=16000",
                "data": b64
            }]
        }
    })
}

/// Shared keep-alive clients. Never redirect a prompt, screenshot or API key.
#[derive(Clone)]
pub struct StreamingProviderClient {
    // Local connections bypass system proxies.
    direct_remote: Arc<OnceLock<Result<reqwest::Client, String>>>,
    direct_local: Arc<OnceLock<Result<reqwest::Client, String>>>,
}

impl Default for StreamingProviderClient {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingProviderClient {
    pub fn new() -> Self {
        Self {
            direct_remote: Arc::default(),
            direct_local: Arc::default(),
        }
    }

    pub async fn prewarm_route(&self, route: ProviderRoute) -> bool {
        let Ok(base) = http_base(route, None) else {
            return false;
        };
        if !base.starts_with("https://") {
            return false;
        }
        let Ok(client) = self.client_for(base) else {
            return false;
        };
        let origin = skyproto::transport::url_origin(base);
        matches!(
            tokio::time::timeout(Duration::from_secs(5), client.head(origin).send()).await,
            Ok(Ok(_))
        )
    }

    fn client_for(&self, url: &str) -> Result<reqwest::Client, ProviderError> {
        let local = skyproto::transport::is_loopback_url(url);
        let cell = if local {
            &self.direct_local
        } else {
            &self.direct_remote
        };
        cell.get_or_init(|| {
            let mut builder = reqwest::Client::builder()
                .connect_timeout(PROBE_TIMEOUT)
                .read_timeout(Duration::from_secs(if local { 300 } else { 60 }))
                .pool_idle_timeout(Duration::from_secs(120))
                .redirect(reqwest::redirect::Policy::none());
            if local {
                builder = builder.no_proxy();
            }
            builder.build().map_err(|e| e.to_string())
        })
        .clone()
        .map_err(ProviderError::Transport)
    }

    fn request(
        &self,
        route: ProviderRoute,
        base_url: Option<&str>,
        api_key: Option<&str>,
        body: Option<&Value>,
    ) -> Result<RequestBuilder, ProviderError> {
        let base = http_base(route, base_url)?;
        let url = match (route, body.is_some()) {
            (ProviderRoute::Ollama, false) => {
                format!("{}/api/tags", base.strip_suffix("/v1").unwrap_or(base))
            }
            (ProviderRoute::Ollama, true) if !base.ends_with("/v1") => {
                format!("{base}/v1/chat/completions")
            }
            (ProviderRoute::Anthropic, true) => format!("{base}/messages"),
            (_, true) => format!("{base}/chat/completions"),
            (_, false) => format!("{base}/models"),
        };
        let client = self.client_for(&url)?;
        let mut req = match body {
            Some(body) => client.post(&url).json(body),
            None => client.get(&url),
        };
        if route == ProviderRoute::Anthropic {
            req = req.header("anthropic-version", "2023-06-01");
        }
        if let Some(key) = api_key.map(str::trim).filter(|key| !key.is_empty()) {
            req = match route {
                ProviderRoute::Anthropic => req.header("x-api-key", secret_header(key)?),
                ProviderRoute::AzureOpenAi => req.header("api-key", secret_header(key)?),
                _ => req.bearer_auth(key),
            };
        }
        Ok(req)
    }

    /// Compatibility path: the existing session queues every callback for execution,
    /// even on error. Deliver the plan atomically only after the stream is complete.
    pub async fn stream_sse_completion<F>(
        &self,
        route: ProviderRoute,
        api_key: Option<&str>,
        model: &str,
        system_prompt: &str,
        user_prompt: &str,
        mut on_delta: F,
    ) -> Result<String, ProviderError>
    where
        F: FnMut(&str),
    {
        let result = self
            .stream_sse_chat_completion(
                route,
                None,
                api_key,
                model,
                system_prompt,
                &[],
                user_prompt,
                |_| {},
            )
            .await?;
        if !result.completed_cleanly {
            return Err(ProviderError::Transport(
                "Incomplete model response. Plan discarded.".into(),
            ));
        }
        on_delta(&result.text);
        Ok(result.text)
    }

    /// Streams preview text only. Parse executable commands from the final text
    /// after checking completed_cleanly. Cancelling the future discards the plan.
    #[allow(clippy::too_many_arguments)]
    pub async fn stream_sse_chat_completion<F>(
        &self,
        route: ProviderRoute,
        base_url: Option<&str>,
        api_key: Option<&str>,
        model: &str,
        system_prompt: &str,
        history: &[ChatMessage],
        user_prompt: &str,
        mut on_delta: F,
    ) -> Result<StreamCompletionResult, ProviderError>
    where
        F: FnMut(&str),
    {
        let start = Instant::now();
        let body = chat_body(route, model, system_prompt, history, user_prompt, true)?;
        let resp = self
            .request(route, base_url, api_key, Some(&body))?
            .send()
            .await
            .map_err(transport_error)?;
        let status = resp.status();
        if !status.is_success() {
            return Err(http_error(status));
        }
        let anthropic = route == ProviderRoute::Anthropic;
        let json_response = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|header| header.to_str().ok())
            .is_some_and(|s| {
                s.split(';')
                    .next()
                    .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("application/json"))
            });
        let (text, completed_cleanly) = if json_response {
            let val = read_json(resp).await?;
            let text = response_text(&val, anthropic)
                .ok_or_else(|| ProviderError::Transport("Missing model response".into()))?;
            let clean = clean_finish(&val, anthropic)?.unwrap_or(true);
            if clean {
                on_delta(&text);
            }
            (if clean { text } else { String::new() }, clean)
        } else {
            read_event_stream(resp, anthropic, &mut on_delta).await?
        };
        Ok(StreamCompletionResult {
            text,
            completed_cleanly,
            latency_ms: start.elapsed().as_millis().min(u32::MAX as u128) as u32,
        })
    }

    /// Discovery never treats the curated fallback as a list of installed models.
    pub async fn discover_models(
        &self,
        route: ProviderRoute,
        base_url: Option<&str>,
        api_key: Option<&str>,
    ) -> Result<Vec<DiscoveredModel>, ProviderError> {
        let resp = self
            .request(route, base_url, api_key, None)?
            .timeout(PROBE_TIMEOUT)
            .send()
            .await
            .map_err(transport_error)?;
        if !resp.status().is_success() {
            return Err(http_error(resp.status()));
        }
        let mut models = parse_models(route, &read_json(resp).await?)?;
        if base_url.is_some_and(|base| !skyproto::transport::is_loopback_url(base)) {
            for model in &mut models {
                model.is_local = false;
            }
        }
        Ok(models)
    }

    /// Tests only the selected model with a constant prompt. No transcript,
    /// desktop state, tools, completion parser, or execution path is involved.
    pub async fn verify_model_connection(
        &self,
        route: ProviderRoute,
        base_url: Option<&str>,
        api_key: Option<&str>,
        model: &str,
    ) -> ModelVerificationState {
        use ModelVerificationState::*;
        if model.trim().is_empty() || http_base(route, base_url).is_err() {
            return Unconfigured;
        }
        if route.env_var_name().is_some() && api_key.is_none_or(|s| s.trim().is_empty()) {
            return AuthFailed("Enter an API key".into());
        }
        let start = Instant::now();
        let probe = async {
            let mut body = chat_body(route, model, "", &[], "Reply with OK.", false)?;
            let mut retried = false;
            loop {
                let resp = self
                    .request(route, base_url, api_key, Some(&body))?
                    .timeout(PROBE_TIMEOUT)
                    .send()
                    .await
                    .map_err(transport_error)?;
                let status = resp.status();
                if matches!(status.as_u16(), 401 | 403 | 404) {
                    return Ok::<_, ProviderError>(failed_probe(status, ""));
                }
                let bytes = read_bytes(resp).await?;
                let raw = String::from_utf8_lossy(&bytes);
                // Newer Chat Completions models reject the legacy token cap.
                if status == StatusCode::BAD_REQUEST
                    && !retried
                    && raw.contains("max_completion_tokens")
                    && let Some(fields) = body.as_object_mut()
                {
                    fields.remove("max_tokens");
                    fields.insert("max_completion_tokens".into(), json!(8));
                    retried = true;
                    continue;
                }
                let val = serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null);
                let anthropic = route == ProviderRoute::Anthropic;
                if !status.is_success()
                    || !matches!(clean_finish(&val, anthropic), Ok(None | Some(true)))
                    || response_text(&val, anthropic).is_none()
                {
                    return Ok(failed_probe(status, &raw));
                }
                if let Some(returned) = val.get("model")
                    && !returned
                        .as_str()
                        .is_some_and(|id| probe_model_matches(route, model, id))
                {
                    return Ok(ModelUnavailable(
                        "Provider replied with a different model".into(),
                    ));
                }
                return Ok(ModelVerificationState::verified(start));
            }
        };
        match tokio::time::timeout(PROBE_TIMEOUT, probe).await {
            Ok(Ok(state)) => state,
            Ok(Err(err)) => Offline(err.to_string()),
            Err(_) => Offline("Connection test timed out".into()),
        }
    }

    /// Connects a full-duplex WebSocket session to OpenAI Realtime or Gemini Live and sends setup.
    pub async fn connect_realtime_ws(
        ws_url: &str,
        bearer_token: Option<&str>,
        setup_message: &Value,
    ) -> Result<
        tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
        ProviderError,
    > {
        skyproto::transport::ensure_crypto_provider();
        let request = realtime_request(ws_url, bearer_token)?;
        let (mut ws, _) = tokio_tungstenite::connect_async(request)
            .await
            .map_err(|e| ProviderError::Transport(redact_provider_text(&e.to_string())))?;
        let text = serde_json::to_string(setup_message)
            .map_err(|e| ProviderError::Transport(e.to_string()))?;
        ws.send(Message::Text(text.into()))
            .await
            .map_err(|e| ProviderError::Transport(e.to_string()))?;
        ws.flush()
            .await
            .map_err(|e| ProviderError::Transport(e.to_string()))?;
        Ok(ws)
    }
}

fn secret_header(value: &str) -> Result<HeaderValue, ProviderError> {
    let mut header = HeaderValue::from_str(value)
        .map_err(|_| ProviderError::Config("Invalid authentication header".into()))?;
    header.set_sensitive(true);
    Ok(header)
}

fn realtime_request(ws_url: &str, token: Option<&str>) -> Result<Request<()>, ProviderError> {
    let url = reqwest::Url::parse(ws_url)
        .map_err(|_| ProviderError::Config("Invalid realtime URL".into()))?;
    if !url.has_host()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
        || !(url.scheme() == "wss"
            || (url.scheme() == "ws"
                && matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"))))
    {
        return Err(ProviderError::Config(
            "Realtime requires WSS or a loopback socket".into(),
        ));
    }
    let mut request = ws_url
        .into_client_request()
        .map_err(|_| ProviderError::Config("Invalid realtime URL".into()))?;
    if let Some(token) = token {
        if token.trim().is_empty() {
            return Err(ProviderError::Config("Empty realtime token".into()));
        }
        request
            .headers_mut()
            .insert(AUTHORIZATION, secret_header(&format!("Bearer {token}"))?);
    }
    Ok(request)
}

fn transport_error(err: reqwest::Error) -> ProviderError {
    ProviderError::Transport(redact_provider_text(&err.without_url().to_string()))
}

fn http_error(status: StatusCode) -> ProviderError {
    ProviderError::Transport(format!("HTTP {status}"))
}

async fn read_bytes(mut resp: reqwest::Response) -> Result<Vec<u8>, ProviderError> {
    let mut bytes = Vec::new();
    while let Some(chunk) = resp.chunk().await.map_err(transport_error)? {
        if bytes.len() + chunk.len() > MAX_RESPONSE_BYTES {
            return Err(ProviderError::Transport(
                "Provider response too large".into(),
            ));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

async fn read_json(resp: reqwest::Response) -> Result<Value, ProviderError> {
    serde_json::from_slice(&read_bytes(resp).await?)
        .map_err(|_| ProviderError::Transport("Invalid JSON response".into()))
}

fn parse_models(
    route: ProviderRoute,
    value: &Value,
) -> Result<Vec<DiscoveredModel>, ProviderError> {
    let (list, id) = if route == ProviderRoute::Ollama {
        ("models", "name")
    } else {
        ("data", "id")
    };
    if !value["error"].is_null() {
        return Err(ProviderError::Transport("Model discovery failed".into()));
    }
    let entries = value[list]
        .as_array()
        .ok_or_else(|| ProviderError::Transport("Missing model list".into()))?;
    let mut models = entries
        .iter()
        .filter_map(|entry| {
            let model_id = entry[id].as_str()?.trim();
            (!model_id.is_empty() && !model_id.chars().any(char::is_control)).then(|| {
                DiscoveredModel {
                    route,
                    model_id: model_id.into(),
                    is_local: route.is_local(),
                    owned_by: entry["owned_by"].as_str().map(String::from),
                }
            })
        })
        .collect::<Vec<_>>();
    models.sort_by(|a, b| {
        a.model_id
            .cmp(&b.model_id)
            .then_with(|| b.owned_by.is_some().cmp(&a.owned_by.is_some()))
    });
    models.dedup_by(|a, b| a.model_id == b.model_id);
    Ok(models)
}

fn chat_body(
    route: ProviderRoute,
    model: &str,
    system: &str,
    history: &[ChatMessage],
    user: &str,
    stream: bool,
) -> Result<Value, ProviderError> {
    if model.trim().is_empty() {
        return Err(ProviderError::Config("Choose a model".into()));
    }
    let anthropic = route == ProviderRoute::Anthropic;
    let mut messages = Vec::with_capacity(history.len() + 2);
    if !anthropic && !system.is_empty() {
        messages.push(json!({"role":"system","content":system}));
    }
    for message in history {
        if !matches!(message.role.as_str(), "assistant" | "user") {
            return Err(ProviderError::Config(
                "History must contain user or assistant messages".into(),
            ));
        }
        messages.push(json!(message));
    }
    messages.push(json!({"role":"user","content":user}));
    let mut body = json!({"model":model,"stream":stream,"messages":messages});
    if !stream {
        body["max_tokens"] = json!(8);
        if route == ProviderRoute::DeepSeek {
            body["thinking"] = json!({"type":"disabled"});
        }
        if route == ProviderRoute::Ollama {
            body["reasoning_effort"] = json!("none");
        }
    } else if anthropic {
        body["max_tokens"] = json!(1024);
    }
    if anthropic && !system.is_empty() {
        body["system"] =
            json!([{"type":"text","text":system,"cache_control":{"type":"ephemeral"}}]);
    }
    Ok(body)
}

// Direct endpoints can return a dated snapshot of the requested alias.
// Azure deployment names and gateway aliases need not match a vendor id.
fn probe_model_matches(route: ProviderRoute, requested: &str, returned: &str) -> bool {
    use ProviderRoute::*;
    let returned = returned.trim();
    if returned.is_empty() {
        return false;
    }
    match route {
        AzureOpenAi | OpenRouter | VercelGateway | TrustedRouter | DeepSeek => true,
        Ollama => requested.trim_end_matches(":latest") == returned.trim_end_matches(":latest"),
        Google => requested.trim_start_matches("models/") == returned.trim_start_matches("models/"),
        OpenAi | Anthropic => {
            requested == returned
                || returned
                    .strip_prefix(requested)
                    .and_then(|tail| tail.strip_prefix('-'))
                    .is_some_and(|date| {
                        let compact = date.replace('-', "");
                        compact.len() == 8 && compact.bytes().all(|b| b.is_ascii_digit())
                    })
        }
        LmStudio | Vllm | ChatGptCodex => requested == returned,
    }
}

fn failed_probe(status: StatusCode, body: &str) -> ModelVerificationState {
    use ModelVerificationState::*;
    let lower = body.to_ascii_lowercase();
    if matches!(status.as_u16(), 401 | 403)
        || lower.contains("invalid_api_key")
        || lower.contains("api_key_invalid")
        || lower.contains("invalid api key")
        || lower.contains("authentication_error")
    {
        AuthFailed("API key rejected".into())
    } else if status == StatusCode::NOT_FOUND
        || lower.contains("not_found_error")
        || (lower.contains("model")
            && [
                "not found",
                "not_found",
                "not-found",
                "does not exist",
                "unavailable",
                "unknown model",
                "no such model",
                "model_not_available",
                "not available",
                "doesn't exist",
                "not supported",
                "not a valid model",
            ]
            .iter()
            .any(|needle| lower.contains(needle)))
    {
        ModelUnavailable("Selected model unavailable".into())
    } else if status.is_success() {
        Offline("Provider returned no assistant text".into())
    } else {
        Offline(format!("Connection test failed (HTTP {status})"))
    }
}

fn response_text(val: &Value, anthropic: bool) -> Option<String> {
    let message = if anthropic {
        val
    } else {
        &val["choices"][0]["message"]
    };
    if !val["error"].is_null() || message.get("role").is_some_and(|role| role != "assistant") {
        return None;
    }
    let text = if anthropic {
        val["content"]
            .as_array()?
            .iter()
            .filter(|block| block["type"] == "text")
            .filter_map(|block| block["text"].as_str())
            .collect::<String>()
    } else {
        val.pointer("/choices/0/message/content")?
            .as_str()?
            .to_owned()
    };
    (!text.trim().is_empty()).then_some(text)
}

/// A token budget, refusal or tool handoff is not an executable final answer,
/// even if the transport subsequently delivers its normal end marker.
fn clean_finish(val: &Value, anthropic: bool) -> Result<Option<bool>, ProviderError> {
    let choice = &val["choices"][0];
    if !val.is_object()
        || !val["error"].is_null()
        || val["type"] == "error"
        || !choice["error"].is_null()
    {
        return Err(ProviderError::Transport(
            "Provider reported a completion error".into(),
        ));
    }
    // Only a single text answer is eligible for planning. Never stitch
    // together separate choices or execute text accompanying a tool request.
    if anthropic {
        if val["content_block"]["type"]
            .as_str()
            .is_some_and(is_tool_block)
            || val["content"].as_array().is_some_and(|blocks| {
                blocks
                    .iter()
                    .any(|v| v["type"].as_str().is_some_and(is_tool_block))
            })
            || val["delta"]["type"] == "input_json_delta"
        {
            return Ok(Some(false));
        }
    } else {
        if val["choices"].as_array().is_some_and(|a| a.len() > 1)
            || choice.get("index").is_some_and(|v| v != 0)
        {
            return Err(ProviderError::Transport(
                "Unexpected completion choice".into(),
            ));
        }
        for part in [&choice["message"], &choice["delta"]] {
            if !part["refusal"].is_null()
                || !part["function_call"].is_null()
                || part["tool_calls"]
                    .as_array()
                    .is_some_and(|calls| !calls.is_empty())
            {
                return Ok(Some(false));
            }
        }
    }
    let reason = if anthropic {
        val.pointer("/delta/stop_reason")
            .or_else(|| val.get("stop_reason"))
    } else {
        val.pointer("/choices/0/finish_reason")
    };
    Ok(reason.filter(|r| !r.is_null()).map(|r| {
        if anthropic {
            matches!(r.as_str(), Some("end_turn" | "stop_sequence"))
        } else {
            r == "stop"
        }
    }))
}

fn is_tool_block(kind: &str) -> bool {
    matches!(kind, "tool_use" | "server_tool_use" | "tool_result")
}

#[derive(Default)]
struct EventStream {
    text: String,
    line: Vec<u8>,
    data: String,
    finished: Option<bool>,
    terminal: bool,
    received: usize,
}

fn malformed_event() -> ProviderError {
    ProviderError::Transport("Malformed completion event".into())
}

impl EventStream {
    /// Decode only complete UTF-8 lines. Network chunks can split a scalar,
    /// a CRLF, a JSON object, or the final sentinel.
    fn push(
        &mut self,
        chunk: &[u8],
        anthropic: bool,
        on_delta: &mut impl FnMut(&str),
    ) -> Result<(), ProviderError> {
        self.received += chunk.len();
        if self.received > MAX_RESPONSE_BYTES {
            return Err(ProviderError::Transport("Completion too large".into()));
        }
        for part in chunk.split_inclusive(|b| *b == b'\n') {
            self.line.extend_from_slice(part);
            if !part.ends_with(b"\n") {
                continue;
            }
            let line = std::str::from_utf8(&self.line)
                .map_err(|_| malformed_event())?
                .trim_start_matches('\u{feff}')
                .trim();
            if let Some(data) = line.strip_prefix("data:") {
                if self.terminal {
                    return Err(malformed_event());
                }
                // Some compatible gateways separate complete JSON events by
                // only a newline. Preserve multiline data for split objects.
                if self.data.trim_end().ends_with('}') && data.trim_start().starts_with(['{', '['])
                {
                    let next = data.to_owned();
                    self.dispatch(anthropic, on_delta)?;
                    if self.terminal {
                        return Err(malformed_event());
                    }
                    self.data.push_str(&next);
                    self.line.clear();
                    continue;
                }
                if !self.data.is_empty() {
                    self.data.push('\n');
                }
                self.data.push_str(data.strip_prefix(' ').unwrap_or(data));
            } else if line.is_empty() {
                self.dispatch(anthropic, on_delta)?;
            } else if let Some(kind) = line.strip_prefix("event:") {
                if kind.trim() == "error" {
                    return Err(ProviderError::Transport("Provider stream failed".into()));
                }
            } else if !line.starts_with(':')
                && !line.starts_with("id:")
                && !line.starts_with("retry:")
            {
                return Err(malformed_event());
            }
            self.line.clear();
        }
        Ok(())
    }

    fn dispatch(
        &mut self,
        anthropic: bool,
        on_delta: &mut impl FnMut(&str),
    ) -> Result<(), ProviderError> {
        let data = self.data.trim();
        if data.is_empty() {
            self.data.clear();
            return Ok(());
        }
        if !anthropic && data == "[DONE]" {
            self.terminal = true;
            self.data.clear();
            return Ok(());
        }
        let val: Value = serde_json::from_str(data).map_err(|_| malformed_event())?;
        self.data.clear();
        let finish = clean_finish(&val, anthropic)?;
        if anthropic {
            match val["type"].as_str() {
                Some("message_stop") => self.terminal = true,
                Some(
                    "message_start"
                    | "content_block_start"
                    | "content_block_stop"
                    | "message_delta"
                    | "ping",
                ) => {}
                Some("content_block_delta") if val["delta"].is_object() => {}
                _ => return Err(malformed_event()),
            }
        } else if !val["choices"].is_array() {
            return Err(malformed_event());
        }
        let content = if anthropic {
            val.pointer("/delta/text")
        } else {
            val.pointer("/choices/0/delta/content")
        };
        if let Some(content) = content.filter(|v| !v.is_null()) {
            let delta = content.as_str().ok_or_else(malformed_event)?;
            if !delta.is_empty() {
                if self.finished.is_some() {
                    return Err(malformed_event());
                }
                self.text.push_str(delta);
                on_delta(delta);
            }
        }
        if let Some(clean) = finish {
            self.finished = Some(clean && self.finished.unwrap_or(true));
        }
        Ok(())
    }

    fn complete(
        mut self,
        anthropic: bool,
        on_delta: &mut impl FnMut(&str),
    ) -> Result<(String, bool), ProviderError> {
        // A final event may lack its newline. Bare EOF after deltas (without
        // a finish reason or sentinel) is indistinguishable from truncation.
        if !self.line.is_empty() {
            self.push(b"\n", anthropic, on_delta)?;
        }
        self.dispatch(anthropic, on_delta)?;
        let clean = self.finished != Some(false)
            && (self.terminal || self.finished == Some(true))
            && !self.text.trim().is_empty();
        Ok((if clean { self.text } else { String::new() }, clean))
    }
}

async fn read_event_stream(
    mut resp: reqwest::Response,
    anthropic: bool,
    on_delta: &mut impl FnMut(&str),
) -> Result<(String, bool), ProviderError> {
    let mut stream = EventStream::default();
    // A marker may arrive before an HTTP framing error. Drain the bounded
    // response before publishing any executable text to the caller.
    while let Some(chunk) = resp.chunk().await.map_err(transport_error)? {
        stream.push(&chunk, anthropic, on_delta)?;
    }
    stream.complete(anthropic, on_delta)
}

/// Extracts streamed text deltas from OpenAI Chat Completions, Responses, or Anthropic SSE JSON.
pub fn extract_sse_text_delta(json_payload: &str) -> Option<String> {
    let val: Value = serde_json::from_str(json_payload).ok()?;
    text_delta(&val).map(String::from)
}

fn text_delta(val: &Value) -> Option<&str> {
    if let Some(content) = val
        .pointer("/choices/0/delta/content")
        .and_then(|v| v.as_str())
    {
        return Some(content);
    }
    if let Some(text) = val.pointer("/delta/text").and_then(|v| v.as_str()) {
        return Some(text);
    }
    if val.get("type").and_then(|v| v.as_str()) == Some("response.output_text.delta")
        && let Some(delta) = val.get("delta").and_then(|v| v.as_str())
    {
        return Some(delta);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    // Real loopback HTTP including request paths, headers and framing. Never
    // contacts a configured provider or reads any API keys.
    async fn server(
        code: u16,
        mime: &str,
        body: &str,
    ) -> (String, tokio::task::JoinHandle<String>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1/", listener.local_addr().unwrap());
        let body = body.to_owned();
        let mime = mime.to_owned();
        let request = tokio::spawn(async move { respond(&listener, code, &mime, &body).await });
        (base, request)
    }

    async fn respond(
        listener: &tokio::net::TcpListener,
        code: u16,
        mime: &str,
        body: &str,
    ) -> String {
        let reply = format!(
            "HTTP/1.1 {code} Test\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut data = Vec::new();
        loop {
            let mut buf = [0; 4096];
            let n = socket.read(&mut buf).await.unwrap();
            assert!(n > 0);
            data.extend_from_slice(&buf[..n]);
            if let Some(end) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                let headers = String::from_utf8_lossy(&data[..end]).to_ascii_lowercase();
                let len = headers
                    .lines()
                    .find_map(|h| h.strip_prefix("content-length: "))
                    .map(|n| n.parse().unwrap())
                    .unwrap_or(0usize);
                if data.len() >= end + 4 + len {
                    break;
                }
            }
        }
        socket.write_all(reply.as_bytes()).await.unwrap();
        String::from_utf8(data).unwrap()
    }

    fn request_body(request: &str) -> Value {
        serde_json::from_str(request.split_once("\r\n\r\n").unwrap().1).unwrap()
    }

    #[tokio::test]
    async fn discovers_and_deduplicates_installed_or_remote_models() {
        use ProviderRoute::*;
        let client = StreamingProviderClient::new();
        for &route in ProviderRoute::ALL {
            if route == ChatGptCodex {
                continue;
            }
            let body = if route == Ollama {
                r#"{"models":[{"name":"z"},{"name":"a"},{"name":"a"},{"id":"wrong"}]}"#
            } else {
                r#"{"data":[{"id":"z"},{"id":" a "},{"id":"a","owned_by":"org"},{"id":""}]}"#
            };
            let (base, request) = server(200, "application/json", body).await;
            let list = client
                .discover_models(route, Some(&base), Some("test-token"))
                .await
                .unwrap();
            let req = request.await.unwrap().to_ascii_lowercase();
            assert_eq!(
                list.iter().map(|m| m.model_id.as_str()).collect::<Vec<_>>(),
                ["a", "z"]
            );
            assert_eq!(list[0].is_local, route.is_local());
            assert_eq!(list[0].route, route);
            if route == Ollama {
                assert!(req.starts_with("get /api/tags "));
            } else {
                assert!(req.starts_with("get /v1/models "));
                assert_eq!(list[0].owned_by.as_deref(), Some("org"));
            }
            if route == Anthropic {
                assert!(req.contains("x-api-key: test-token"));
                assert!(req.contains("anthropic-version: 2023-06-01"));
                assert!(!req.contains("authorization:"));
            } else if route == AzureOpenAi {
                assert!(req.contains("api-key: test-token"));
            } else {
                assert!(req.contains("authorization: bearer test-token"));
            }
        }
        assert!(parse_models(Ollama, &json!({"data":[]})).is_err());
        assert!(
            parse_models(Ollama, &json!({"models":[]}))
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn probe_requires_real_text_and_sends_only_a_tiny_prompt() {
        use ModelVerificationState::*;
        use ProviderRoute::*;
        let client = StreamingProviderClient::new();
        for (code, body) in [
            (200, r#"{"choices":[{"message":{"content":"OK"}}]}"#),
            (200, r#"{"content":[{"type":"text","text":"OK"}]}"#),
            (200, "{}"),
            (200, "<html>Welcome</html>"),
            (200, r#"{"choices":[{"message":{"content":""}}]}"#),
            (401, ""),
            (403, ""),
            (404, ""),
            (400, r#"{"error":{"code":"model_not_found"}}"#),
            (503, "unavailable"),
        ] {
            let (base, request) = server(code, "application/json", body).await;
            let route = if body.contains("type") {
                Anthropic
            } else {
                OpenAi
            };
            let state = client
                .verify_model_connection(route, Some(&base), Some("test-token"), "my-model")
                .await;
            let req = request_body(&request.await.unwrap());
            assert_eq!(
                req,
                json!({"messages":[{"role":"user","content":"Reply with OK."}],"stream":false,"model":"my-model","max_tokens":8})
            );
            match code {
                401 | 403 => assert!(matches!(state, AuthFailed(_))),
                400 | 404 => assert!(matches!(state, ModelUnavailable(_))),
                200 if body.contains("OK") => assert!(matches!(
                    state,
                    Verified {
                        verified_at_epoch_s: 1..,
                        ..
                    }
                )),
                _ => assert!(matches!(state, Offline(_))),
            }
        }
        assert_eq!(
            client
                .verify_model_connection(AzureOpenAi, None, Some("x"), "model")
                .await,
            Unconfigured
        );
        assert!(matches!(
            client
                .verify_model_connection(OpenAi, None, None, "model")
                .await,
            AuthFailed(_)
        ));
        assert!(
            client
                .discover_models(AzureOpenAi, None, None)
                .await
                .is_err()
        );
        assert!(
            client
                .stream_sse_chat_completion(AzureOpenAi, None, None, "m", "", &[], "hi", |_| {})
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn verification_retry_changes_only_the_token_cap_name() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let requests = tokio::spawn(async move {
            let first = respond(
                &listener,
                400,
                "application/json",
                r#"{"error":{"message":"Use max_completion_tokens"}}"#,
            )
            .await;
            let second = respond(
                &listener,
                200,
                "application/json",
                r#"{"choices":[{"message":{"role":"assistant","content":"OK"}}]}"#,
            )
            .await;
            (request_body(&first), request_body(&second))
        });
        let state = StreamingProviderClient::new()
            .verify_model_connection(
                ProviderRoute::OpenAi,
                Some(&base),
                Some("key"),
                "gpt-5.4-mini",
            )
            .await;
        assert!(
            matches!(state, ModelVerificationState::Verified { .. }),
            "{state:?}"
        );
        let (mut first, second) = requests.await.unwrap();
        assert_eq!(
            first.as_object_mut().unwrap().remove("max_tokens"),
            Some(json!(8))
        );
        first["max_completion_tokens"] = json!(8);
        assert_eq!(first, second);
    }

    #[tokio::test]
    async fn probes_reject_wrong_models_and_non_assistant_success_bodies() {
        use ModelVerificationState::*;
        use ProviderRoute::*;
        let client = StreamingProviderClient::new();
        for body in [
            json!({"model":"wrong","choices":[{"message":{"content":"OK"}}]}),
            json!({"choices":[{"message":{"role":"user","content":"Reply with OK."}}]}),
            json!({"choices":[{"message":{"content":"OK","refusal":"no"}}]}),
            json!({"choices":[{"message":{"content":"OK"},"finish_reason":"length"}]}),
            json!({"error":{"message":"Model not found"},"choices":[{"message":{"content":"OK"}}]}),
        ] {
            let (base, request) = server(200, "application/json", &body.to_string()).await;
            let state = client
                .verify_model_connection(OpenAi, Some(&base), Some("key"), "my-model")
                .await;
            assert!(
                matches!(state, Offline(_) | ModelUnavailable(_)),
                "{state:?}"
            );
            request.await.unwrap();
        }
        assert!(probe_model_matches(
            OpenAi,
            "gpt-5.4-mini",
            "gpt-5.4-mini-2026-03-17"
        ));
        assert!(!probe_model_matches(OpenAi, "gpt-5.4", "gpt-5.4-mini"));
        assert!(probe_model_matches(
            Anthropic,
            "claude-haiku-4-5",
            "claude-haiku-4-5-20251001"
        ));
        assert!(probe_model_matches(Ollama, "model", "model:latest"));
        assert!(probe_model_matches(
            Google,
            "gemini-3.6-flash",
            "models/gemini-3.6-flash"
        ));
    }

    #[tokio::test]
    async fn streaming_preserves_history_and_detects_truncated_plans() {
        use ProviderRoute::*;
        let client = StreamingProviderClient::new();
        let history = [
            ChatMessage {
                role: "user".into(),
                content: "first".into(),
            },
            ChatMessage {
                role: "assistant".into(),
                content: "reply".into(),
            },
        ];
        for route in [OpenAi, Anthropic] {
            for clean in [true, false] {
                let (delta, end) = if route == Anthropic {
                    (
                        "data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"click #1\"}}\n\n",
                        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                    )
                } else {
                    (
                        "data: {\"choices\":[{\"delta\":{\"content\":\"click #1\"}}]}\r\n\r\n",
                        "data: [DONE]\r\n\r\n",
                    )
                };
                let wire = format!("{delta}{}", if clean { end } else { "" });
                let (base, request) = server(200, "text/event-stream", &wire).await;
                let mut preview = String::new();
                let result = client
                    .stream_sse_chat_completion(
                        route,
                        Some(&base),
                        Some("key"),
                        "abc",
                        "policy",
                        &history,
                        "next",
                        |s| preview.push_str(s),
                    )
                    .await
                    .unwrap();
                assert_eq!(result.completed_cleanly, clean);
                assert_eq!(preview, "click #1");
                assert_eq!(result.text, if clean { preview } else { String::new() });
                let raw = request.await.unwrap();
                let sent = request_body(&raw);
                let msgs = sent["messages"].as_array().unwrap();
                if route == Anthropic {
                    assert!(raw.starts_with("POST /v1/messages "));
                    assert_eq!(sent["system"][0]["text"], "policy");
                    assert_eq!(msgs.len(), 3);
                } else {
                    assert!(raw.starts_with("POST /v1/chat/completions "));
                    assert_eq!(msgs[0]["role"], "system");
                    assert_eq!(msgs.len(), 4);
                }
                assert_eq!(
                    &msgs[msgs.len() - 3..],
                    &[
                        json!(history[0]),
                        json!(history[1]),
                        json!({"role":"user","content":"next"})
                    ]
                );
            }
        }
    }

    #[test]
    fn event_framing_handles_utf8_errors_budget_and_clean_http_eof() {
        let mut s = EventStream::default();
        let wire = "data: {\"choices\":\r\ndata: [{\"delta\":{\"content\":\"世界\"}}]}\r\n\r\n";
        for b in wire.bytes() {
            s.push(&[b], false, &mut |_| {}).unwrap();
        }
        assert_eq!(s.text, "世界");
        s.push(
            b"data: {\"choices\":[{\"finish_reason\":\"stop\"}]}\n",
            false,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(
            s.complete(false, &mut |_| {}).unwrap(),
            ("世界".into(), true)
        );
        for bad in [
            "data: {\"error\":{}}\n\n",
            "data: garbage\n\n",
            "event:error\n",
            "data: {\"choices\":[{\"index\":1,\"delta\":{\"content\":\"a\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":[]}}]}\n\n",
            "data: [DONE]\n\ndata: {\"error\":{}}\n\n",
            "data: {}\n\n",
        ] {
            assert!(
                EventStream::default()
                    .push(bad.as_bytes(), false, &mut |_| {})
                    .is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn an_end_marker_cannot_override_refusal_truncation_or_a_tool_call() {
        for (anthropic, event) in [
            (false, json!({"choices":[{"finish_reason":"length"}]})),
            (false, json!({"choices":[{"delta":{"refusal":"no"}}]})),
            (false, json!({"choices":[{"delta":{"tool_calls":[{}]}}]})),
            (
                true,
                json!({"type":"message_delta","delta":{"stop_reason":"max_tokens"}}),
            ),
            (
                true,
                json!({"type":"content_block_start","content_block":{"type":"tool_use"}}),
            ),
        ] {
            let mut stream = EventStream::default();
            let start = if anthropic {
                json!({"type":"content_block_delta","delta":{"text":"click #1"}})
            } else {
                json!({"choices":[{"delta":{"content":"click #1"}}]})
            };
            let end = if anthropic {
                r#"{"type":"message_stop"}"#
            } else {
                "[DONE]"
            };
            let wire = format!("data: {start}\n\ndata: {event}\n\ndata: {end}\n\n");
            stream
                .push(wire.as_bytes(), anthropic, &mut |_| {})
                .unwrap();
            assert_eq!(
                stream.complete(anthropic, &mut |_| {}).unwrap(),
                (String::new(), false)
            );
        }
    }

    #[test]
    fn websocket_auth_is_attached_and_sensitive() {
        let url = "wss://example.org/realtime";
        let req = realtime_request(url, Some("test-token")).unwrap();
        assert_eq!(req.headers()[AUTHORIZATION], "Bearer test-token");
        assert!(req.headers()[AUTHORIZATION].is_sensitive());
        assert!(
            realtime_request(url, None)
                .unwrap()
                .headers()
                .get(AUTHORIZATION)
                .is_none()
        );
        assert!(realtime_request(url, Some("bad\r\nvalue")).is_err());
        assert!(realtime_request("ws://example.org/realtime", Some("secret")).is_err());
        assert!(realtime_request("ws://127.0.0.1:8000/ws", Some("test-token")).is_ok());
    }

    #[test]
    fn custom_endpoints_cannot_bypass_native_or_credential_boundaries() {
        use ProviderRoute::*;
        for url in [
            "http://provider.example/v1",
            "https://secret@example.org/v1",
            "https://example.org/?key=secret",
            "file:///tmp/test",
        ] {
            assert!(http_base(OpenAi, Some(url)).is_err());
        }
        assert!(http_base(ChatGptCodex, Some("https://example.org/v1")).is_err());
        assert!(http_base(AzureOpenAi, None).is_err());
        assert!(
            http_base(
                AzureOpenAi,
                Some("https://resource.openai.azure.com/openai/v1")
            )
            .is_ok()
        );
    }

    #[tokio::test]
    async fn clean_json_and_sse_eof_require_a_finished_plan() {
        let client = StreamingProviderClient::new();
        for (mime, wire, expected) in [
            (
                "application/json",
                r#"{"choices":[{"message":{"content":"click #1"},"finish_reason":"stop"}]}"#,
                true,
            ),
            (
                "application/json",
                r#"{"choices":[{"message":{"content":"click #1"},"finish_reason":"length"}]}"#,
                false,
            ),
            (
                "text/event-stream",
                "data: {\"choices\":[{\"delta\":{\"content\":\"click #1\"}}]}\n\ndata: [DONE]",
                true,
            ),
            (
                "text/event-stream",
                "data: {\"choices\":[{\"delta\":{\"content\":\"click #1\"}}]}",
                false,
            ),
        ] {
            let (base, request) = server(200, mime, wire).await;
            let result = client
                .stream_sse_chat_completion(
                    ProviderRoute::Ollama,
                    Some(&base),
                    None,
                    "model",
                    "policy",
                    &[],
                    "hello",
                    |_| {},
                )
                .await
                .unwrap();
            assert_eq!(result.completed_cleanly, expected);
            assert_eq!(result.text, if expected { "click #1" } else { "" });
            request.await.unwrap();
        }
    }

    #[tokio::test]
    async fn interrupted_transport_never_returns_a_plan_or_marks_a_probe_verified() {
        let client = StreamingProviderClient::new();
        for verify in [false, true] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut buf = [0; 4096];
                socket.read_exact(&mut buf[..1]).await.unwrap();
                socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 600\r\nContent-Type: text/event-stream\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"click #1\\n\"}}]}\n\ndata: [DONE]\n\n").await.unwrap();
            });
            if verify {
                assert!(matches!(
                    client
                        .verify_model_connection(ProviderRoute::Ollama, Some(&base), None, "model")
                        .await,
                    ModelVerificationState::Offline(_)
                ));
            } else {
                assert!(
                    client
                        .stream_sse_chat_completion(
                            ProviderRoute::Ollama,
                            Some(&base),
                            None,
                            "model",
                            "",
                            &[],
                            "hello",
                            |_| {}
                        )
                        .await
                        .is_err()
                );
            }
            server.await.unwrap();
        }
    }

    #[test]
    fn parses_openai_and_anthropic_sse_deltas() {
        let oa = r#"{"choices":[{"delta":{"content":"click #4\n"}}]}"#;
        assert_eq!(extract_sse_text_delta(oa).as_deref(), Some("click #4\n"));

        let ant =
            r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"done \"ok\""}}"#;
        assert_eq!(extract_sse_text_delta(ant).as_deref(), Some("done \"ok\""));

        let setup = gemini_live_setup_payload("gemini-3.8-live", "Be fast.");
        assert_eq!(
            setup["setup"]["realtimeInputConfig"]["activityHandling"],
            "START_OF_ACTIVITY_INTERRUPTS"
        );
    }
}
