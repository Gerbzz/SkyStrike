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
    DiscoveredModel, ModelLocality, ModelVerificationState, ProviderRoute, cloud_tag, http_base,
    identified, redact_provider_text,
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Real JPEG screenshot attachment passed to multimodal vision providers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionAttachment {
    pub jpeg_bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

impl VisionAttachment {
    pub fn new(jpeg_bytes: Vec<u8>, width: u32, height: u32) -> Self {
        Self {
            jpeg_bytes,
            width,
            height,
        }
    }

    pub fn from_captured(frame: &skystrike_core::CapturedFrame) -> Self {
        Self {
            jpeg_bytes: frame.jpeg_bytes.clone(),
            width: frame.width,
            height: frame.height,
        }
    }

    pub fn is_valid(&self) -> bool {
        !self.jpeg_bytes.is_empty() && self.width > 0 && self.height > 0
    }

    pub fn base64_jpeg(&self) -> String {
        base64::engine::general_purpose::STANDARD.encode(&self.jpeg_bytes)
    }

    pub fn data_url(&self) -> String {
        const PREFIX: &str = "data:image/jpeg;base64,";
        let base64_len = base64::encoded_len(self.jpeg_bytes.len(), true).unwrap_or(0);
        let mut out = String::with_capacity(PREFIX.len().saturating_add(base64_len));
        out.push_str(PREFIX);
        base64::engine::general_purpose::STANDARD.encode_string(&self.jpeg_bytes, &mut out);
        out
    }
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

#[derive(Clone, Debug)]
pub struct DesktopAttempt {
    pub status: u16,
    pub latency_ms: u64,
    pub usage: crate::metering::MeterUsage,
    pub cost: Option<u64>,
}
#[derive(Clone)]
struct DesktopMeter {
    meter: Arc<crate::metering::SessionMeter>,
    route: crate::metering::MeteredRoute,
    emit: Arc<dyn Fn(DesktopAttempt) + Send + Sync>,
}
struct NativeAttempt<'a> {
    sink: &'a DesktopMeter,
    guard: Option<crate::metering::AttemptGuard>,
    started: Instant,
    usage: crate::metering::MeterUsage,
    status: u16,
}
impl Drop for NativeAttempt<'_> {
    fn drop(&mut self) {
        let mut guard = self.guard.take().unwrap();
        if self.usage.input_tokens > 0
            || self.usage.output_tokens > 0
            || (400..500).contains(&self.status)
        {
            guard.observe_usage(self.usage);
        }
        (self.sink.emit)(DesktopAttempt {
            status: self.status,
            latency_ms: self.started.elapsed().as_millis() as u64,
            usage: self.usage,
            cost: guard.settle_now(),
        });
    }
}
/// Shared keep-alive clients. Never redirect a prompt, screenshot or API key.
#[derive(Clone)]
pub struct StreamingProviderClient {
    meter: Option<DesktopMeter>,
    replay: Option<(crate::desktop_replay::DesktopReplay, u32)>,
    effort: Option<crate::ReasoningEffort>,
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
            meter: None,
            replay: None,
            effort: None,
            direct_remote: Arc::default(),
            direct_local: Arc::default(),
        }
    }

    pub fn with_desktop_meter(
        mut self,
        meter: Arc<crate::metering::SessionMeter>,
        route: crate::metering::MeteredRoute,
        emit: impl Fn(DesktopAttempt) + Send + Sync + 'static,
    ) -> Self {
        self.meter = Some(DesktopMeter {
            meter,
            route,
            emit: Arc::new(emit),
        });
        self
    }

    pub fn with_desktop_replay(
        mut self,
        replay: crate::desktop_replay::DesktopReplay,
        action_count: u32,
    ) -> Self {
        self.replay = Some((replay, action_count));
        self
    }

    pub fn with_reasoning_effort(mut self, effort: crate::ReasoningEffort) -> Self {
        self.effort = Some(effort);
        self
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
                .tcp_nodelay(true)
                .tcp_keepalive(Duration::from_secs(30))
                .tcp_keepalive_interval(Duration::from_secs(20))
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
            (ProviderRoute::OpenAi, true) if body.is_some_and(|v| v.get("input").is_some()) => {
                format!("{base}/responses")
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
        on_delta: F,
    ) -> Result<StreamCompletionResult, ProviderError>
    where
        F: FnMut(&str),
    {
        let result = self
            .stream_sse_chat_completion_identified(
                route,
                base_url,
                api_key,
                model,
                system_prompt,
                history,
                user_prompt,
                on_delta,
            )
            .await?;
        if result.completed_cleanly && result.served_model.is_none() {
            return Err(ProviderError::Transport(
                "Missing serving model identity".into(),
            ));
        }
        Ok(StreamCompletionResult {
            text: result.text,
            completed_cleanly: result.completed_cleanly,
            latency_ms: result.latency_ms,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn stream_sse_chat_completion_identified<F>(
        &self,
        route: ProviderRoute,
        base_url: Option<&str>,
        api_key: Option<&str>,
        model: &str,
        system_prompt: &str,
        history: &[ChatMessage],
        user_prompt: &str,
        on_delta: F,
    ) -> Result<identified::StreamCompletionResult, ProviderError>
    where
        F: FnMut(&str),
    {
        self.stream_sse_chat_completion_with_vision(
            route,
            base_url,
            api_key,
            model,
            system_prompt,
            history,
            user_prompt,
            None,
            on_delta,
        )
        .await
    }

    /// Streams a chat completion with an optional real JPEG screenshot attachment:
    /// - OpenAI-compatible / OpenRouter / Ollama / LMStudio / vLLM / Azure / Vercel / TrustedRouter / DeepSeek:
    ///   `image_url` (`data:image/jpeg;base64,...`) content block.
    /// - Anthropic: `image` base64 source block (`media_type: "image/jpeg"`).
    /// - Google: native Gemini `inline_data` (`mime_type: "image/jpeg"`) over `:streamGenerateContent?alt=sse`.
    #[allow(clippy::too_many_arguments)]
    pub async fn stream_sse_chat_completion_with_vision<F>(
        &self,
        route: ProviderRoute,
        base_url: Option<&str>,
        api_key: Option<&str>,
        model: &str,
        system_prompt: &str,
        history: &[ChatMessage],
        user_prompt: &str,
        image: Option<&VisionAttachment>,
        mut on_delta: F,
    ) -> Result<identified::StreamCompletionResult, ProviderError>
    where
        F: FnMut(&str),
    {
        if let Some(frame) = image
            && !frame.is_valid()
        {
            return Err(ProviderError::Config(
                "Empty or invalid screenshot attachment".into(),
            ));
        }
        let start = Instant::now();
        if route == ProviderRoute::Google
            && let Some(frame) = image
        {
            let body = google_generate_content_body(
                model,
                system_prompt,
                history,
                user_prompt,
                frame,
                self.effort,
            )?;
            let resp = self
                .google_generate_request(base_url, api_key, model, &body)?
                .send()
                .await
                .map_err(transport_error)?;
            let status = resp.status();
            if !status.is_success() {
                if status == StatusCode::BAD_REQUEST {
                    let bytes = read_bytes(resp).await?;
                    match failed_probe(status, &String::from_utf8_lossy(&bytes)) {
                        identified::ModelVerificationState::AuthFailed(e)
                        | identified::ModelVerificationState::ModelUnavailable(e) => {
                            return Err(ProviderError::Config(e));
                        }
                        _ => {}
                    }
                }
                return Err(http_error(status));
            }
            let json_response = resp
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|header| header.to_str().ok())
                .is_some_and(|s| {
                    s.split(';')
                        .next()
                        .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("application/json"))
                });
            let (text, completed_cleanly, served_model) = if json_response {
                let val = read_json(resp).await?;
                parse_google_generate_json(&val)?
            } else {
                read_google_generate_stream(resp, &mut on_delta).await?
            };
            if served_model
                .as_deref()
                .is_some_and(|id| !probe_model_matches(route, model, id))
            {
                return Err(ProviderError::Transport(
                    "Missing or unexpected serving model identity".into(),
                ));
            }
            if json_response && completed_cleanly {
                on_delta(&text);
            }
            return Ok(identified::StreamCompletionResult {
                served_model,
                text,
                completed_cleanly,
                latency_ms: start.elapsed().as_millis().min(u32::MAX as u128) as u32,
            });
        }
        let mut body = chat_body_with_vision(
            route,
            model,
            system_prompt,
            history,
            user_prompt,
            image,
            true,
        )?;
        self.apply_effort(&mut body, route, model);
        let resp = self
            .request(route, base_url, api_key, Some(&body))?
            .send()
            .await
            .map_err(transport_error)?;
        let status = resp.status();
        if !status.is_success() {
            // Providers also return invalid-key and unavailable-model details
            // inside 400 responses. Never pass a raw error body to the HUD.
            if status == StatusCode::BAD_REQUEST {
                let bytes = read_bytes(resp).await?;
                match failed_probe(status, &String::from_utf8_lossy(&bytes)) {
                    identified::ModelVerificationState::AuthFailed(e)
                    | identified::ModelVerificationState::ModelUnavailable(e) => {
                        return Err(ProviderError::Config(e));
                    }
                    _ => {}
                }
            }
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
        let (text, completed_cleanly, served_model) = if json_response {
            let val = read_json(resp).await?;
            let text = response_text(&val, anthropic)
                .ok_or_else(|| ProviderError::Transport("Missing model response".into()))?;
            let clean = clean_json_finish(&val, anthropic)?;
            (
                if clean { text } else { String::new() },
                clean,
                response_model(&val, anthropic)?.map(str::to_owned),
            )
        } else {
            read_event_stream(resp, anthropic, &mut on_delta).await?
        };
        if served_model
            .as_deref()
            .is_some_and(|id| !probe_model_matches(route, model, id))
        {
            return Err(ProviderError::Transport(
                "Missing or unexpected serving model identity".into(),
            ));
        }
        if json_response && completed_cleanly {
            on_delta(&text);
        }
        Ok(identified::StreamCompletionResult {
            served_model,
            text,
            completed_cleanly,
            latency_ms: start.elapsed().as_millis().min(u32::MAX as u128) as u32,
        })
    }

    /// Desktop planning is atomic. No partial streamed action can escape before
    /// model identity, completion, and the entire tool batch have been checked.
    #[allow(clippy::too_many_arguments)]
    pub async fn desktop_completion(
        &self,
        route: ProviderRoute,
        base_url: Option<&str>,
        api_key: Option<&str>,
        model: &str,
        system: &str,
        history: &[ChatMessage],
        user: &str,
        image: &VisionAttachment,
        motor: crate::native_tools::MotorTargetMode,
    ) -> Result<identified::StreamCompletionResult, ProviderError> {
        use crate::native_tools::{
            FinishKind, ModelCompatibility, NativeToolCodec, ProviderWireDialect, SchemaCompat,
            SchemaFallbackMode, ToolSchemaProfile, desktop_tool_declarations,
        };
        if !image.is_valid() || route.is_subscription() {
            return Err(ProviderError::Config(
                "Desktop tools require a valid frame and an HTTP model".into(),
            ));
        }
        let started = Instant::now();
        // Ollama's /v1 endpoint speaks OpenAI chat, not its native /api/chat format.
        let dialect = if route == ProviderRoute::Ollama {
            ProviderWireDialect::OpenAiChat
        } else {
            ProviderWireDialect::from_route(
                route,
                route == ProviderRoute::OpenAi && base_url.is_none(),
            )
        };
        let mut compat = ModelCompatibility::detect(dialect, model);
        let mut declarations = desktop_tool_declarations(motor, ToolSchemaProfile::Compact, false);
        declarations.retain(|d| {
            matches!(
                d["name"].as_str(),
                Some(
                    "click"
                        | "window"
                        | "control"
                        | "draw_paths"
                        | "browser"
                        | "text"
                        | "key"
                        | "wait"
                        | "finish"
                        | "inspect"
                        | "annotate"
                        | "move"
                        | "drag"
                        | "scroll"
                )
            )
        });
        let target_hint = if motor == crate::native_tools::MotorTargetMode::Grounded {
            declarations.retain(|d| {
                !matches!(
                    d["name"].as_str(),
                    Some("move" | "drag" | "scroll" | "annotate" | "control" | "draw_paths")
                )
            });
            "Use visible labels in target.query. Never provide pointer coordinates."
        } else {
            "Pointer coordinates are fractions in [0,1]. Only draw_paths uses fitted 0..1000 units."
        };
        let system = format!(
            "{system}\nUse only supplied native functions for desktop actions. {target_hint} Use a standalone finish call for completion. Never mix functions and markup."
        );
        let google = route == ProviderRoute::Google;
        let mut body = if dialect == ProviderWireDialect::OpenAiResponses {
            if history
                .iter()
                .any(|m| !matches!(m.role.as_str(), "assistant" | "user"))
            {
                return Err(ProviderError::Config("Invalid history role".into()));
            }
            let mut input = history
                .iter()
                .map(|m| json!({"role":m.role,"content":m.content}))
                .collect::<Vec<_>>();
            input.push(json!({"role":"user","content":[{"type":"input_text","text":user},{"type":"input_image","image_url":image.data_url()}]}));
            let mut b = json!({"model":model,"instructions":system,"input":input,"max_output_tokens":1024,"stream":false});
            NativeToolCodec::configure_replay_request(
                dialect,
                &mut b,
                self.effort
                    .filter(|_| route.supports_effort(model))
                    .map(crate::native_tools::EffortLevel::from_router_effort),
            );
            b
        } else if google {
            let mut b =
                google_generate_content_body(model, &system, history, user, image, self.effort)?;
            b["generationConfig"]["maxOutputTokens"] = json!(1024);
            b
        } else {
            let mut b =
                chat_body_with_vision(route, model, &system, history, user, Some(image), false)?;
            // Connection probes use tiny output caps. Tool arguments must arrive complete.
            if matches!(route, ProviderRoute::OpenAi | ProviderRoute::AzureOpenAi)
                && route.supports_effort(model)
            {
                b.as_object_mut().unwrap().remove("max_tokens");
                b["max_completion_tokens"] = json!(1024);
            } else {
                b["max_tokens"] = json!(1024);
            }
            self.apply_effort(&mut b, route, model);
            b
        };
        if let Some((replay, count)) = &self.replay {
            replay.apply(route, base_url, model, dialect, &mut body, *count);
        }
        use crate::native_tools::{
            EffortLevel, ModelRetryPolicy, TruncationEffortLadder, UpstreamFailure,
        };
        let mut ladder = TruncationEffortLadder::for_configured(
            self.effort.map(EffortLevel::from_router_effort),
        );
        let mut corrected = 0;
        let mut attempts = 0;
        loop {
            attempts += 1;
            body["tools"] = NativeToolCodec::encode_tools(dialect, &declarations, &compat, false);
            let request = if google {
                self.google_generate_request(base_url, api_key, model, &body)?
            } else {
                self.request(route, base_url, api_key, Some(&body))?
            };
            let mut metered = if let Some(sink) = &self.meter {
                let guard = sink
                    .meter
                    .begin_attempt(
                        sink.route.clone(),
                        crate::metering::UsageOrigin::NativeBrain,
                    )
                    .await
                    .map_err(|e| ProviderError::Config(format!("Session budget: {e}")))?;
                Some(NativeAttempt {
                    sink,
                    guard: Some(guard),
                    started: Instant::now(),
                    status: 599,
                    usage: crate::metering::MeterUsage {
                        images_sent: 1,
                        retries: u64::from(attempts > 1),
                        ..Default::default()
                    },
                })
            } else {
                None
            };
            let response = request.send().await.map_err(transport_error)?;
            let status = response.status();
            if let Some(m) = metered.as_mut() {
                m.status = status.as_u16();
            }
            if !status.is_success() {
                if self.meter.is_some() && attempts < 3 {
                    let failure = UpstreamFailure::Http {
                        status_code: status.as_u16(),
                        retry_after_secs: response
                            .headers()
                            .get("retry-after")
                            .and_then(|s| s.to_str().ok()?.parse().ok()),
                        router_error_header: response
                            .headers()
                            .get("x-router-error")
                            .and_then(|s| s.to_str().ok())
                            .map(String::from),
                    };
                    if let Some(wait) = ModelRetryPolicy::default()
                        .retry_delay_secs(&failure, attempts, started.elapsed().as_secs_f64(), 0.5)
                        .filter(|s| *s <= 10.0)
                    {
                        drop(metered);
                        tokio::time::sleep(std::time::Duration::from_secs_f64(wait)).await;
                        continue;
                    }
                }
                if corrected < 2 && attempts < 3 && matches!(status.as_u16(), 400 | 422) {
                    let error = read_json(response).await?;
                    if let Some(fallback) =
                        SchemaCompat::classify_schema_rejection(status.as_u16(), &error, &compat)
                    {
                        match fallback {
                            SchemaFallbackMode::FlatActions => compat.flat_actions = true,
                            SchemaFallbackMode::OmitPatterns => compat.omit_tool_patterns = true,
                            SchemaFallbackMode::StripAdditionalProperties => {
                                compat.strip_additional_properties = true
                            }
                        }
                        corrected += 1;
                        continue;
                    }
                }
                return Err(http_error(status));
            }
            let payload = read_json(response).await?;
            let served = if google {
                payload["modelVersion"].as_str()
            } else {
                response_model(&payload, route == ProviderRoute::Anthropic)?
            };
            if served.is_none_or(|id| !probe_model_matches(route, model, id)) {
                return Err(ProviderError::Transport(
                    "Missing or unexpected serving model identity".into(),
                ));
            }
            let turn = NativeToolCodec::decode_response(dialect, &payload)?;
            if let Some(m) = metered.as_mut() {
                m.usage.input_tokens = turn.usage.input_tokens;
                m.usage.output_tokens = turn.usage.output_tokens;
                m.usage.cached_input_tokens = turn.usage.cached_input_tokens;
                match turn.finish_kind {
                    Some(FinishKind::Length) => {
                        m.status = 206;
                        if attempts < 3
                            && let Some((effort, note)) = ladder.next_retry()
                        {
                            if let Some(level) = effort {
                                NativeToolCodec::configure_replay_request(
                                    dialect,
                                    &mut body,
                                    Some(level),
                                );
                            }
                            // Never feed back partial arguments. Keep complete tool/result pairs intact.
                            if google {
                                body["contents"].as_array_mut().unwrap().last_mut().unwrap()["parts"].as_array_mut().unwrap().push(json!({"text":note}));
                            } else if dialect == ProviderWireDialect::OpenAiResponses {
                                body["instructions"] = json!(format!("{system}\n{note}"));
                            } else {
                                body["messages"].as_array_mut().unwrap().last_mut().unwrap()["content"].as_array_mut().ok_or_else(||ProviderError::Config("Expected multipart input".into()))?.push(json!({"type":"text","text":note}));
                            }
                            continue;
                        }
                    }
                    Some(FinishKind::Filtered) => m.status = 403,
                    Some(FinishKind::Complete | FinishKind::ToolCalls) => {}
                    _ => m.status = 502,
                }
            }
            let clean = matches!(
                turn.finish_kind,
                Some(FinishKind::Complete | FinishKind::ToolCalls)
            ) && payload.get("error").is_none_or(Value::is_null);
            if clean && let Some((replay, count)) = &self.replay {
                replay.remember(route, base_url, model, dialect, &turn, *count)?;
            }
            let text = if !clean {
                String::new()
            } else if !turn.calls.is_empty() {
                json!({"tool_calls":turn.calls}).to_string()
            } else {
                turn.text
            };
            return Ok(identified::StreamCompletionResult {
                served_model: served.map(str::to_owned),
                completed_cleanly: clean && !text.trim().is_empty(),
                text,
                latency_ms: started.elapsed().as_millis().min(u32::MAX as u128) as u32,
            });
        }
    }

    fn google_generate_request(
        &self,
        base_url: Option<&str>,
        api_key: Option<&str>,
        model: &str,
        body: &Value,
    ) -> Result<RequestBuilder, ProviderError> {
        let base = http_base(ProviderRoute::Google, base_url)?;
        let native_base = base.strip_suffix("/openai").unwrap_or(base);
        let bare_model = model.trim().strip_prefix("models/").unwrap_or(model.trim());
        if bare_model.is_empty()
            || bare_model
                .chars()
                .any(|c| c.is_whitespace() || c.is_control() || matches!(c, '/' | '?' | '#'))
        {
            return Err(ProviderError::Config("Invalid Google model ID".into()));
        }
        let method = if body.get("tools").is_some() {
            "generateContent"
        } else {
            "streamGenerateContent?alt=sse"
        };
        let url = format!("{native_base}/models/{bare_model}:{method}");
        let client = self.client_for(&url)?;
        let mut req = client.post(&url).json(body);
        if let Some(key) = api_key.map(str::trim).filter(|key| !key.is_empty()) {
            req = req.header("x-goog-api-key", secret_header(key)?);
        }
        Ok(req)
    }

    /// Subscription catalogs are local suggestions. Only inference can establish access.
    pub async fn discover_models(
        &self,
        route: ProviderRoute,
        base_url: Option<&str>,
        api_key: Option<&str>,
    ) -> Result<Vec<DiscoveredModel>, ProviderError> {
        Ok(self
            .discover_models_with_locality(route, base_url, api_key)
            .await?
            .into_iter()
            .map(Into::into)
            .collect())
    }

    pub async fn discover_models_with_locality(
        &self,
        route: ProviderRoute,
        base_url: Option<&str>,
        api_key: Option<&str>,
    ) -> Result<Vec<identified::DiscoveredModel>, ProviderError> {
        if route.is_subscription() {
            use crate::cli_agents::{
                discover_antigravity_models, discover_claude_models, discover_codex_models,
                discover_gemini_cli_models,
            };
            let read = match route {
                ProviderRoute::ChatGptCodex => discover_codex_models,
                ProviderRoute::ClaudeCode => discover_claude_models,
                ProviderRoute::GeminiCli => discover_gemini_cli_models,
                ProviderRoute::AntigravityCli => discover_antigravity_models,
                _ => unreachable!(),
            };
            let ids = tokio::task::spawn_blocking(read).await.map_err(|_| {
                ProviderError::Config("Could not read the installed CLI catalog.".into())
            })?;
            return Ok(ids
                .into_iter()
                .map(|model_id| identified::DiscoveredModel {
                    route,
                    model_id,
                    owned_by: None,
                    locality: ModelLocality::Cloud,
                    remote_origin: None,
                })
                .collect());
        }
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
                model.locality = ModelLocality::Cloud;
            }
        }
        Ok(models)
    }

    /// Refresh a selection against its own endpoint before using the result
    /// to decide on disclosure. Errors and unknown aliases fail closed.
    pub async fn refresh_locality(
        &self,
        active: &mut crate::ActiveModelConfig,
        api_key: Option<&str>,
    ) -> Result<ModelLocality, ProviderError> {
        active.locality = ModelLocality::Unknown;
        active.remote_origin = None;
        let route = active
            .route
            .ok_or_else(|| ProviderError::Config("Choose a provider".into()))?;
        let id = active
            .model_id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .ok_or_else(|| ProviderError::Config("Choose a model".into()))?;
        if route == ProviderRoute::Ollama
            && skyproto::transport::is_loopback_url(http_base(route, active.base_url.as_deref())?)
        {
            let models = self
                .discover_models_with_locality(route, active.base_url.as_deref(), api_key)
                .await?;
            if let Some(found) = models
                .into_iter()
                .find(|m| probe_model_matches(route, id, &m.model_id))
            {
                active.locality = found.locality;
                active.remote_origin = found.remote_origin;
            }
            active.locality = active.effective_locality();
        } else {
            active.locality = active.effective_locality();
        }
        Ok(active.locality)
    }

    fn apply_effort(&self, body: &mut Value, route: ProviderRoute, model: &str) {
        if let Some(effort) = self.effort
            && route.supports_effort(model)
        {
            body["reasoning_effort"] = json!(effort.as_str());
        }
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
        self.verify_model_identity(route, base_url, api_key, model)
            .await
            .into()
    }

    pub async fn verify_model_identity(
        &self,
        route: ProviderRoute,
        base_url: Option<&str>,
        api_key: Option<&str>,
        model: &str,
    ) -> identified::ModelVerificationState {
        use identified::ModelVerificationState::*;
        if model.trim().is_empty() || http_base(route, base_url).is_err() {
            return Unconfigured;
        }
        if route.env_var_name().is_some() && api_key.is_none_or(|s| s.trim().is_empty()) {
            return AuthFailed("Enter an API key".into());
        }
        let start = Instant::now();
        let probe = async {
            let mut body = chat_body(route, model, "", &[], "Reply with OK.", false)?;
            self.apply_effort(&mut body, route, model);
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
                    let limit = fields.remove("max_tokens").unwrap_or(json!(512));
                    fields.insert("max_completion_tokens".into(), limit);
                    retried = true;
                    continue;
                }
                let val = serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null);
                let anthropic = route == ProviderRoute::Anthropic;
                if !status.is_success()
                    || !matches!(clean_json_finish(&val, anthropic), Ok(true))
                    || response_text(&val, anthropic).is_none()
                {
                    return Ok(failed_probe(status, &raw));
                }
                let Some(id) = response_model(&val, anthropic)? else {
                    return Ok(identified::ModelVerificationState::verified(start, None));
                };
                if !probe_model_matches(route, model, id) {
                    return Ok(ModelUnavailable(
                        "Missing or unexpected serving model identity".into(),
                    ));
                };
                return Ok(identified::ModelVerificationState::verified(
                    start,
                    Some(id.to_owned()),
                ));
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
        let (mut ws, _) = tokio::time::timeout(
            Duration::from_secs(15),
            tokio_tungstenite::connect_async_with_config(request, None, true),
        )
        .await
        .map_err(|_| ProviderError::Transport("Realtime WebSocket handshake timed out".into()))?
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

fn tag_locality(route: ProviderRoute, id: &str, entry: &Value) -> ModelLocality {
    if !route.is_local() {
        return ModelLocality::Cloud;
    }
    if route != ProviderRoute::Ollama {
        return ModelLocality::Unknown;
    }
    if cloud_tag(id) || entry["model"].as_str().is_some_and(cloud_tag) {
        return ModelLocality::Cloud;
    }
    let mut unknown = entry["size"].as_u64().is_none_or(|bytes| bytes == 0)
        || entry.get("model").is_some_and(|m| {
            m.as_str()
                .is_none_or(|other| !probe_model_matches(route, id, other))
        });
    for metadata in [entry, &entry["details"]] {
        for key in ["remote_model", "remote_host"] {
            let Some(field) = metadata.get(key) else {
                continue;
            };
            let Some(value) = field.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                unknown = true;
                continue;
            };
            if key == "remote_model"
                || !reqwest::Url::parse(value).is_ok_and(|url| {
                    matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"))
                        && url.username().is_empty()
                        && url.password().is_none()
                })
            {
                return ModelLocality::Cloud;
            }
            unknown = true;
        }
    }
    if unknown {
        ModelLocality::Unknown
    } else {
        ModelLocality::Local
    }
}

// Only expose origins to consent UI and storage. A tag URL can include
// credentials, paths or query parameters that must never reach either.
fn remote_origin(entry: &Value) -> Option<String> {
    [entry, &entry["details"]].into_iter().find_map(|metadata| {
        let url = reqwest::Url::parse(metadata["remote_host"].as_str()?.trim()).ok()?;
        (matches!(url.scheme(), "https" | "http") && url.has_host())
            .then(|| url.origin().ascii_serialization())
    })
}

fn parse_models(
    route: ProviderRoute,
    value: &Value,
) -> Result<Vec<identified::DiscoveredModel>, ProviderError> {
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
            let model_id = entry[id]
                .as_str()
                .or_else(|| {
                    (route == ProviderRoute::Ollama)
                        .then(|| entry["model"].as_str())
                        .flatten()
                })?
                .trim();
            (!model_id.is_empty() && !model_id.chars().any(char::is_control)).then(|| {
                identified::DiscoveredModel {
                    route,
                    model_id: model_id.into(),
                    locality: tag_locality(route, model_id, entry),
                    remote_origin: remote_origin(entry),
                    owned_by: entry["owned_by"].as_str().map(String::from),
                }
            })
        })
        .collect::<Vec<_>>();
    // Ollama resolves an untagged name and :latest to the same model.
    // Conflicting discovery rows must both inherit the least-local evidence.
    if route == ProviderRoute::Ollama {
        let mut aliases = std::collections::HashMap::<String, ModelLocality>::new();
        let mut origins = std::collections::HashMap::new();
        for model in &models {
            let id = ollama_alias(&model.model_id).to_owned();
            if let Some(origin) = &model.remote_origin {
                origins
                    .entry(id.clone())
                    .or_insert_with(std::collections::BTreeSet::new)
                    .insert(origin.clone());
            }
            aliases
                .entry(id)
                .and_modify(|v| *v = (*v).max(model.locality))
                .or_insert(model.locality);
        }
        for model in &mut models {
            let alias = ollama_alias(&model.model_id);
            model.locality = aliases[alias];
            model.remote_origin = origins
                .get(alias)
                .map(|hosts| hosts.iter().cloned().collect::<Vec<_>>().join(", "));
        }
    }
    models.sort_by(|a, b| {
        a.model_id
            .cmp(&b.model_id)
            .then_with(|| b.locality.cmp(&a.locality))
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
    chat_body_with_vision(route, model, system, history, user, None, stream)
}

fn chat_body_with_vision(
    route: ProviderRoute,
    model: &str,
    system: &str,
    history: &[ChatMessage],
    user: &str,
    image: Option<&VisionAttachment>,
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
    if let Some(frame) = image {
        if anthropic {
            messages.push(json!({
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": frame.base64_jpeg()
                        }
                    },
                    {
                        "type": "text",
                        "text": user
                    }
                ]
            }));
        } else {
            messages.push(json!({
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": user
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": frame.data_url()
                        }
                    }
                ]
            }));
        }
    } else {
        messages.push(json!({"role":"user","content":user}));
    }
    let mut body = json!({"model":model,"stream":stream,"messages":messages});
    if !stream {
        let name = model
            .rsplit('/')
            .next()
            .unwrap_or(model)
            .to_ascii_lowercase();
        let reasoning = route == ProviderRoute::DeepSeek
            || [
                "gpt-5",
                "gpt-6",
                "o1",
                "o3",
                "o4",
                "qwen3",
                "deepseek-r1",
                "gemini-",
            ]
            .iter()
            .any(|prefix| name.starts_with(prefix))
            || name.contains("reason");
        // Reasoning tokens also consume the completion budget, even for "OK".
        body["max_tokens"] = json!(if reasoning { 512 } else { 32 });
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

fn response_model(val: &Value, anthropic: bool) -> Result<Option<&str>, ProviderError> {
    let mut model = None;
    for value in [
        val.get("model"),
        anthropic.then(|| val.pointer("/message/model")).flatten(),
    ]
    .into_iter()
    .flatten()
    {
        let id = value
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.chars().any(char::is_control))
            .ok_or_else(malformed_event)?;
        if model.is_some_and(|previous| previous != id) {
            return Err(malformed_event());
        }
        model = Some(id);
    }
    Ok(model)
}

// Compare the actual vendor id. An arbitrary deployment or gateway may not
// silently substitute a different model. Only explicit namespaces and dated
// snapshots of an unversioned alias are accepted.
fn ollama_alias(model: &str) -> &str {
    model.strip_suffix(":latest").unwrap_or(model)
}

// For two pieces of serving evidence only vendor namespace spelling may
// differ. Never expand a family alias or discard a version or date here.
pub(crate) fn canonical_cli_model(route: ProviderRoute, id: &str) -> &str {
    let id = id.trim();
    match route {
        ProviderRoute::ClaudeCode => id.strip_prefix("anthropic/").unwrap_or(id),
        ProviderRoute::GeminiCli | ProviderRoute::AntigravityCli => id
            .strip_prefix("models/")
            .or_else(|| id.strip_prefix("google/"))
            .unwrap_or(id),
        _ => id,
    }
}

pub(crate) fn probe_model_matches(route: ProviderRoute, requested: &str, returned: &str) -> bool {
    use ProviderRoute::*;
    let requested = requested.trim();
    let returned = returned.trim();
    if returned.is_empty() || requested.is_empty() {
        return false;
    }
    if route == Ollama {
        return !ollama_alias(requested).is_empty()
            && ollama_alias(requested) == ollama_alias(returned);
    }
    if requested == returned {
        return true;
    }
    // OpenAI-compatible local servers may use arbitrary, case-sensitive names.
    // No provider alias or dated snapshot convention is implied by the protocol.
    if matches!(route, LmStudio | Vllm) {
        return false;
    }
    if route == ClaudeCode && matches!(requested, "sonnet" | "opus" | "haiku" | "fable") {
        return canonical_cli_model(route, returned)
            .strip_prefix(&format!("claude-{requested}-"))
            .is_some_and(|v| {
                v.split('-')
                    .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
            });
    }
    let (requested, returned) = if matches!(route, Google | GeminiCli | AntigravityCli) {
        (
            requested.strip_prefix("models/").unwrap_or(requested),
            returned.strip_prefix("models/").unwrap_or(returned),
        )
    } else {
        (requested, returned)
    };
    let known = |prefix: &str| {
        match route {
            OpenAi | AzureOpenAi | ChatGptCodex => return prefix == "openai",
            Anthropic | ClaudeCode => return prefix == "anthropic",
            DeepSeek => return prefix == "deepseek",
            Google | GeminiCli | AntigravityCli => return prefix == "google",
            _ => {}
        }
        matches!(
            prefix,
            "openai"
                | "anthropic"
                | "google"
                | "deepseek"
                | "meta-llama"
                | "mistralai"
                | "qwen"
                | "x-ai"
        )
    };
    let (requested, returned) = match (requested.split_once('/'), returned.split_once('/')) {
        (Some((p, id)), None) if known(p) => (id, returned),
        (None, Some((p, id))) if known(p) => (requested, id),
        _ => (requested, returned),
    };
    if requested == returned {
        return true;
    }
    let Some(date) = returned
        .strip_prefix(requested)
        .and_then(|s| s.strip_prefix('-'))
    else {
        return false;
    };
    // Never accept an additional date suffix on an explicitly pinned snapshot.
    ![8, 10].iter().any(|&n| {
        requested
            .len()
            .checked_sub(n + 1)
            .and_then(|start| requested.get(start..))
            .and_then(|s| s.strip_prefix('-'))
            .is_some_and(snapshot_date)
    }) && snapshot_date(date)
}

fn snapshot_date(date: &str) -> bool {
    let compact = date.replace('-', "");
    if !(date.len() == 8
        || date.len() == 10 && date.as_bytes()[4] == b'-' && date.as_bytes()[7] == b'-')
        || compact.len() != 8
        || !compact.bytes().all(|b| b.is_ascii_digit())
    {
        return false;
    }
    let year = compact[..4].parse::<u16>().unwrap_or_default();
    let days = match &compact[4..6] {
        "02" if year.is_multiple_of(400)
            || (year.is_multiple_of(4) && !year.is_multiple_of(100)) =>
        {
            29
        }
        "02" => 28,
        "04" | "06" | "09" | "11" => 30,
        "01" | "03" | "05" | "07" | "08" | "10" | "12" => 31,
        _ => return false,
    };
    year >= 2000
        && compact[6..]
            .parse::<u8>()
            .is_ok_and(|d| (1..=days).contains(&d))
}

fn failed_probe(status: StatusCode, body: &str) -> identified::ModelVerificationState {
    use identified::ModelVerificationState::*;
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
        Offline("Provider did not return a complete assistant response".into())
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
        let mut text = String::new();
        for block in val["content"].as_array()? {
            match block["type"].as_str()? {
                "text" => text.push_str(block["text"].as_str()?),
                "thinking" | "redacted_thinking" => {}
                _ => return None,
            }
        }
        text
    } else {
        val.pointer("/choices/0/message/content")?
            .as_str()?
            .to_owned()
    };
    (!text.trim().is_empty()).then_some(text)
}

fn clean_json_finish(val: &Value, anthropic: bool) -> Result<bool, ProviderError> {
    // A delta is only meaningful inside the SSE state machine. JSON
    // Messages responses must carry their own top-level stop reason.
    Ok(clean_finish(val, anthropic)? == Some(true)
        && val.get("delta").is_none()
        && val.pointer("/choices/0/delta").is_none()
        && (!anthropic || val["stop_reason"] == "end_turn"))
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
    for part in [
        val,
        choice,
        &val["message"],
        &val["delta"],
        &choice["message"],
        &choice["delta"],
    ] {
        if part.get("is_error").is_some_and(|v| v != false)
            || part.get("success").is_some_and(|v| v != true)
            || part.get("truncated").is_some_and(|v| v != false)
            || !part["error"].is_null()
            || part
                .get("status")
                .is_some_and(|v| !matches!(v.as_str(), Some("completed" | "success")))
            || !part["incomplete_details"].is_null()
            || ["finish_reason", "finishReason", "stop_reason"]
                .iter()
                .any(|k| {
                    part.get(k).is_some_and(|v| {
                        !v.is_null()
                            && !matches!(v.as_str(), Some("stop" | "end_turn" | "stop_sequence"))
                    })
                })
        {
            return Ok(Some(false));
        }
    }
    // Only a single text answer is eligible for planning. Never stitch
    // together separate choices or execute text accompanying a tool request.
    if anthropic {
        if val.get("role").is_some_and(|r| r != "assistant")
            || val
                .pointer("/message/role")
                .is_some_and(|r| r != "assistant")
            || !val["message"]["error"].is_null()
            || val["content_block"]["type"]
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
        if val["choices"]
            .as_array()
            .is_some_and(|a| a.len() > 1 || a.first().is_some_and(|c| !c.is_object()))
            || choice.get("index").is_some_and(|v| v != 0)
        {
            return Err(ProviderError::Transport(
                "Unexpected completion choice".into(),
            ));
        }
        for part in [&choice["message"], &choice["delta"]] {
            if (!part.is_null() && !part.is_object())
                || part.get("role").is_some_and(|role| role != "assistant")
                || !part["refusal"].is_null()
                || !part["function_call"].is_null()
                || (!part["tool_calls"].is_null()
                    && part["tool_calls"]
                        .as_array()
                        .is_none_or(|calls| !calls.is_empty()))
            {
                return Ok(Some(false));
            }
        }
    }
    if anthropic {
        let mut terminal = None;
        for reason in [
            val.pointer("/delta/stop_reason"),
            val.get("stop_reason"),
            val.pointer("/message/stop_reason"),
        ]
        .into_iter()
        .flatten()
        .filter(|r| !r.is_null())
        {
            if !matches!(reason.as_str(), Some("end_turn" | "stop_sequence")) {
                return Ok(Some(false));
            }
            if terminal
                .replace(reason)
                .is_some_and(|previous| previous != reason)
            {
                return Ok(Some(false));
            }
        }
        Ok(terminal.map(|_| true))
    } else {
        Ok(val
            .pointer("/choices/0/finish_reason")
            .filter(|r| !r.is_null())
            .map(|r| matches!(r.as_str(), Some("stop" | "end_turn"))))
    }
}

fn is_tool_block(kind: &str) -> bool {
    matches!(kind, "tool_use" | "server_tool_use" | "tool_result")
}

#[derive(Default)]
struct EventStream {
    text: String,
    served_model: Option<String>,
    line: Vec<u8>,
    data: String,
    finished: Option<bool>,
    terminal: bool,
    message_started: bool,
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
            } else if let Some(kind) = line.strip_prefix("event:")
                && kind.trim() == "error"
            {
                return Err(ProviderError::Transport("Provider stream failed".into()));
            } else if !line.starts_with(':')
                && !line.starts_with("event:")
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
        if let Some(model) = response_model(&val, anthropic)? {
            if self.served_model.as_deref().is_some_and(|id| id != model) {
                return Err(malformed_event());
            }
            self.served_model = Some(model.to_owned());
        }
        let finish = clean_finish(&val, anthropic)?.map(|clean| {
            clean
                && if anthropic {
                    val["type"] == "message_delta"
                        && matches!(
                            val["delta"]["stop_reason"].as_str(),
                            Some("end_turn" | "stop_sequence")
                        )
                } else {
                    val["choices"][0]["finish_reason"] == "stop"
                }
        });
        let content = if anthropic {
            if val["type"] != "content_block_delta" && val.pointer("/delta/text").is_some() {
                return Err(malformed_event());
            }
            match val["type"].as_str() {
                Some("message_start")
                    if !self.message_started
                        && self.text.is_empty()
                        && val["message"].is_object()
                        && val["message"]
                            .get("content")
                            .is_none_or(|v| v.as_array().is_some_and(Vec::is_empty)) =>
                {
                    self.message_started = true;
                    None
                }
                Some("message_stop") => {
                    self.terminal = true;
                    None
                }
                Some("content_block_start") => match val["content_block"]["type"].as_str() {
                    Some("text") if val["content_block"]["text"].is_string() => {
                        val.pointer("/content_block/text")
                    }
                    Some("thinking" | "redacted_thinking") => None,
                    Some(kind) if is_tool_block(kind) => None,
                    _ => return Err(malformed_event()),
                },
                Some("content_block_delta") if val["delta"].is_object() => {
                    let delta = &val["delta"];
                    match delta.get("type").and_then(Value::as_str) {
                        Some("text_delta") | None
                            if delta["text"].is_string()
                                && delta.get("type").is_none_or(Value::is_string) =>
                        {
                            delta.get("text")
                        }
                        Some(
                            "thinking_delta" | "signature_delta" | "citations_delta"
                            | "input_json_delta",
                        ) if delta.get("text").is_none() => None,
                        _ => return Err(malformed_event()),
                    }
                }
                Some("content_block_stop" | "message_delta" | "ping") => None,
                _ => return Err(malformed_event()),
            }
        } else {
            // A full message mixed into deltas or an empty malformed choice
            // must not leave an executable prefix after a later stop event.
            let choices = val["choices"].as_array().ok_or_else(malformed_event)?;
            if let Some(choice) = choices.first()
                && (choice.get("message").is_some()
                    || choice.get("delta").is_none() && finish.is_none())
            {
                return Err(malformed_event());
            }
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
            self.finished = Some(clean && self.finished.is_none());
        }
        Ok(())
    }

    fn complete(
        mut self,
        anthropic: bool,
        on_delta: &mut impl FnMut(&str),
    ) -> Result<(String, bool, Option<String>), ProviderError> {
        // A final event may lack its newline. Bare EOF after deltas (without
        // an explicit finish reason and, for Messages, message_stop) is incomplete.
        if !self.line.is_empty() {
            self.push(b"\n", anthropic, on_delta)?;
        }
        self.dispatch(anthropic, on_delta)?;
        let clean = self.finished == Some(true)
            && (!anthropic || (self.message_started && self.terminal))
            && !self.text.trim().is_empty();
        Ok((
            if clean { self.text } else { String::new() },
            clean,
            self.served_model,
        ))
    }
}

async fn read_event_stream(
    mut resp: reqwest::Response,
    anthropic: bool,
    on_delta: &mut impl FnMut(&str),
) -> Result<(String, bool, Option<String>), ProviderError> {
    let mut stream = EventStream::default();
    // A marker may arrive before an HTTP framing error. Drain the bounded
    // response before publishing any executable text to the caller.
    while let Some(chunk) = resp.chunk().await.map_err(transport_error)? {
        stream.push(&chunk, anthropic, on_delta)?;
    }
    stream.complete(anthropic, on_delta)
}

fn google_generate_content_body(
    model: &str,
    system: &str,
    history: &[ChatMessage],
    user: &str,
    image: &VisionAttachment,
    effort: Option<crate::ReasoningEffort>,
) -> Result<Value, ProviderError> {
    if model.trim().is_empty() {
        return Err(ProviderError::Config("Choose a model".into()));
    }
    let mut contents = Vec::with_capacity(history.len() + 1);
    for message in history {
        let role = match message.role.as_str() {
            "user" => "user",
            "assistant" => "model",
            _ => {
                return Err(ProviderError::Config(
                    "History must contain user or assistant messages".into(),
                ));
            }
        };
        contents.push(json!({
            "role": role,
            "parts": [{ "text": message.content }]
        }));
    }
    contents.push(json!({
        "role": "user",
        "parts": [
            {
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": image.base64_jpeg()
                }
            },
            {
                "text": user
            }
        ]
    }));
    let mut body = json!({ "contents": contents });
    if !system.is_empty() {
        body["system_instruction"] = json!({
            "parts": [{ "text": system }]
        });
    }
    if effort == Some(crate::ReasoningEffort::Low) {
        body["generationConfig"] = json!({
            "thinkingConfig": { "thinkingBudget": 0 }
        });
    }
    Ok(body)
}

fn parse_google_candidate_chunk(
    val: &Value,
    text: &mut String,
    served_model: &mut Option<String>,
    finished: &mut Option<bool>,
    on_delta: &mut impl FnMut(&str),
) -> Result<(), ProviderError> {
    if !val["error"].is_null() {
        return Err(ProviderError::Transport(
            "Provider reported a completion error".into(),
        ));
    }
    if let Some(model_ver) = val["modelVersion"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.chars().any(char::is_control))
    {
        if served_model
            .as_deref()
            .is_some_and(|prev| prev != model_ver)
        {
            return Err(malformed_event());
        }
        *served_model = Some(model_ver.to_owned());
    }
    let Some(candidates) = val["candidates"].as_array() else {
        return Ok(());
    };
    if candidates.len() > 1 {
        return Err(ProviderError::Transport(
            "Unexpected completion choice".into(),
        ));
    }
    if let Some(cand) = candidates.first() {
        if let Some(parts) = cand.pointer("/content/parts").and_then(Value::as_array) {
            for part in parts {
                if part.get("thought").and_then(Value::as_bool) == Some(true) {
                    continue;
                }
                if !part["functionCall"].is_null() || !part["function_call"].is_null() {
                    *finished = Some(false);
                    return Ok(());
                }
                if let Some(delta) = part["text"].as_str()
                    && !delta.is_empty()
                {
                    if finished.is_some() {
                        return Err(malformed_event());
                    }
                    text.push_str(delta);
                    on_delta(delta);
                }
            }
        }
        if let Some(reason) = cand["finishReason"].as_str() {
            let clean = reason == "STOP";
            *finished = Some(clean && finished.is_none());
        }
    }
    Ok(())
}

fn parse_google_generate_json(
    val: &Value,
) -> Result<(String, bool, Option<String>), ProviderError> {
    let mut text = String::new();
    let mut served_model = None;
    let mut finished = None;
    parse_google_candidate_chunk(
        val,
        &mut text,
        &mut served_model,
        &mut finished,
        &mut |_| {},
    )?;
    let clean = finished == Some(true) && !text.trim().is_empty();
    Ok((
        if clean { text } else { String::new() },
        clean,
        served_model,
    ))
}

async fn read_google_generate_stream(
    mut resp: reqwest::Response,
    on_delta: &mut impl FnMut(&str),
) -> Result<(String, bool, Option<String>), ProviderError> {
    let mut text = String::new();
    let mut served_model = None;
    let mut finished = None;
    let mut line_buf = Vec::new();
    let mut data_buf = String::new();
    let mut received: usize = 0;

    let dispatch = |data_buf: &mut String,
                    text: &mut String,
                    served_model: &mut Option<String>,
                    finished: &mut Option<bool>,
                    on_delta: &mut dyn FnMut(&str)|
     -> Result<(), ProviderError> {
        let data = data_buf.trim();
        if data.is_empty() {
            data_buf.clear();
            return Ok(());
        }
        let val: Value = serde_json::from_str(data).map_err(|_| malformed_event())?;
        data_buf.clear();
        let mut cb = |s: &str| on_delta(s);
        parse_google_candidate_chunk(&val, text, served_model, finished, &mut cb)
    };

    while let Some(chunk) = resp.chunk().await.map_err(transport_error)? {
        received = received.saturating_add(chunk.len());
        if received > MAX_RESPONSE_BYTES {
            return Err(ProviderError::Transport("Completion too large".into()));
        }
        for part in chunk.split_inclusive(|b| *b == b'\n') {
            line_buf.extend_from_slice(part);
            if !part.ends_with(b"\n") {
                continue;
            }
            let line = std::str::from_utf8(&line_buf)
                .map_err(|_| malformed_event())?
                .trim_start_matches('\u{feff}')
                .trim();
            if let Some(data) = line.strip_prefix("data:") {
                if !data_buf.is_empty() {
                    data_buf.push('\n');
                }
                data_buf.push_str(data.strip_prefix(' ').unwrap_or(data));
            } else if line.is_empty() {
                dispatch(
                    &mut data_buf,
                    &mut text,
                    &mut served_model,
                    &mut finished,
                    on_delta,
                )?;
            } else if let Some(kind) = line.strip_prefix("event:")
                && kind.trim() == "error"
            {
                return Err(ProviderError::Transport("Provider stream failed".into()));
            }
            line_buf.clear();
        }
    }
    if !line_buf.is_empty() {
        let line = std::str::from_utf8(&line_buf)
            .map_err(|_| malformed_event())?
            .trim();
        if let Some(data) = line.strip_prefix("data:") {
            if !data_buf.is_empty() {
                data_buf.push('\n');
            }
            data_buf.push_str(data.strip_prefix(' ').unwrap_or(data));
        }
    }
    dispatch(
        &mut data_buf,
        &mut text,
        &mut served_model,
        &mut finished,
        on_delta,
    )?;
    let clean = finished == Some(true) && !text.trim().is_empty();
    Ok((
        if clean { text } else { String::new() },
        clean,
        served_model,
    ))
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

    #[tokio::test]
    async fn planner_and_reviewer_share_one_loopback_connection_but_not_headers() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1/fixture", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            for expected in ["planner", "reviewer"] {
                let mut data = Vec::new();
                while !data.ends_with(b"\r\n\r\n") {
                    let b = socket.read_u8().await.unwrap();
                    data.push(b);
                    assert!(data.len() < 8192);
                }
                let req = String::from_utf8(data).unwrap().to_lowercase();
                assert!(req.contains(&format!("x-test-role: {expected}\r\n")));
                assert_eq!(req.matches("x-test-role:").count(), 1);
                socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nok",
                    )
                    .await
                    .unwrap();
            }
        });
        let base = StreamingProviderClient::new();
        tokio::time::timeout(Duration::from_secs(4), async {
            for role in ["planner", "reviewer"] {
                let client = base
                    .clone()
                    .with_reasoning_effort(crate::ReasoningEffort::Medium);
                let body = client
                    .client_for(&url)
                    .unwrap()
                    .get(&url)
                    .header("x-test-role", role)
                    .send()
                    .await
                    .unwrap()
                    .text()
                    .await
                    .unwrap();
                assert_eq!(body, "ok");
            }
            server.await.unwrap()
        })
        .await
        .unwrap();
    }

    // Real loopback HTTP including request paths, headers and framing. Never
    // contacts a configured provider or reads any API keys.
    #[tokio::test]
    async fn desktop_tool_request_receives_atomic_calls_and_rejects_wrong_model() {
        for (served, finish) in [
            ("fixture", "tool_calls"),
            ("other", "tool_calls"),
            ("fixture", "length"),
        ] {
            let wire = json!({"model":served,"choices":[{"finish_reason":finish,"message":{"role":"assistant","tool_calls":[{"id":"local","type":"function","function":{"name":"wait","arguments":"{\"ms\":100}"}}]}}]});
            let (base, request) = server(200, "application/json", &wire.to_string()).await;
            let r = StreamingProviderClient::new()
                .desktop_completion(
                    ProviderRoute::LmStudio,
                    Some(&base),
                    None,
                    "fixture",
                    "system",
                    &[],
                    "synthetic",
                    &VisionAttachment::new(vec![255, 216, 255, 217], 1, 1),
                    crate::native_tools::MotorTargetMode::Unspecified,
                )
                .await;
            let http = request.await.unwrap();
            assert!(
                http.contains("\"max_tokens\":1024")
                    && http.contains("\"tools\":")
                    && http.contains("\"click\"")
                    && http.contains("\"browser\"")
                    && http.contains("\"activate_tab\"")
                    && http.contains("\"search\"")
                    && http.contains("\"follow\"")
                    && http.contains("\"control\"")
                    && http.contains("\"window\"")
                    && http.contains("\"draw_paths\"")
                    && http.contains("\"stream\":false")
            );
            if served == "other" {
                assert!(r.is_err());
                continue;
            }
            let reply = r.unwrap();
            assert_eq!(reply.completed_cleanly, finish == "tool_calls");
            assert_eq!(reply.text.contains("wait"), reply.completed_cleanly);
        }
    }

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
            if route.is_subscription() {
                continue;
            }
            let body = if route == Ollama {
                r#"{"models":[{"name":"z","size":123},{"name":"a","size":123},{"name":"a","size":123},{"id":"wrong"}]}"#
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
            assert_eq!(list[0].is_local, route == Ollama);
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
            (
                200,
                r#"{"model":"my-model","choices":[{"message":{"content":"OK"},"finish_reason":"stop"}]}"#,
            ),
            (
                200,
                r#"{"model":"my-model","stop_reason":"end_turn","content":[{"type":"text","text":"OK"}]}"#,
            ),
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
                json!({"messages":[{"role":"user","content":"Reply with OK."}],"stream":false,"model":"my-model","max_tokens":32})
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
    async fn native_truncation_discards_partial_tool_and_accounts_both_requests() {
        use crate::metering::{MeterRole, MeteredRoute, SessionMeter};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let worker = tokio::spawn(async move {
            for finish in ["length", "stop"] {
                let wire = json!({"model":"fixture","usage":{"prompt_tokens":13,"completion_tokens":7},"choices":[{"finish_reason":finish,"message":{"role":"assistant","content":if finish=="length"{"partial_bad_call"}else{"done"}}}]});
                let req = respond(&listener, 200, "application/json", &wire.to_string()).await;
                assert!(!req.contains("partial_bad_call"));
            }
        });
        let meter = Arc::new(SessionMeter::new(None));
        let (tx, rx) = std::sync::mpsc::channel();
        let reply = StreamingProviderClient::new()
            .with_desktop_meter(
                meter.clone(),
                MeteredRoute::free_local("fixture", "fixture", MeterRole::Brain),
                move |r| tx.send(r).unwrap(),
            )
            .desktop_completion(
                ProviderRoute::LmStudio,
                Some(&base),
                None,
                "fixture",
                "system",
                &[],
                "synthetic",
                &VisionAttachment::new(vec![255, 216, 255, 217], 1, 1),
                crate::native_tools::MotorTargetMode::Unspecified,
            )
            .await
            .unwrap();
        worker.await.unwrap();
        assert_eq!(reply.text, "done");
        assert_eq!(meter.settled_attempts(), 2);
        let reports = rx.try_iter().collect::<Vec<_>>();
        assert_eq!(reports[0].status, 206);
        assert_eq!(reports[1].usage.retries, 1);
        assert_eq!(
            reports.iter().map(|r| r.usage.output_tokens).sum::<u64>(),
            14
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
                r#"{"model":"gpt-5.4-mini-2026-01-05","choices":[{"message":{"role":"assistant","content":"OK"},"finish_reason":"stop"}]}"#,
            )
            .await;
            (request_body(&first), request_body(&second))
        });
        let state = StreamingProviderClient::new()
            .with_reasoning_effort(crate::ReasoningEffort::High)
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
            Some(json!(512))
        );
        assert_eq!(first["reasoning_effort"], "high");
        first["max_completion_tokens"] = json!(512);
        assert_eq!(first, second);
    }

    #[tokio::test]
    async fn probes_reject_wrong_models_and_non_assistant_success_bodies() {
        use ModelVerificationState::*;
        use ProviderRoute::*;
        let client = StreamingProviderClient::new();
        for body in [
            json!({"model":"wrong","choices":[{"message":{"content":"OK"},"finish_reason":"stop"}]}),
            json!({"model":"my-model","choices":[{"message":{"content":"OK"}}]}),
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
        assert!(!probe_model_matches(
            ClaudeCode,
            "sonnet",
            "claude-sonnet-5-fallback"
        ));
        assert!(probe_model_matches(
            ClaudeCode,
            "sonnet",
            "claude-sonnet-5-6"
        ));
        assert!(probe_model_matches(
            Anthropic,
            "claude-haiku-4-5",
            "claude-haiku-4-5-20251001"
        ));
        assert!(probe_model_matches(Ollama, "model", "model:latest"));
        for route in [LmStudio, Vllm] {
            assert!(probe_model_matches(route, "alpha", "alpha"));
            assert!(!probe_model_matches(route, "alpha", "alpha-2026-01-02"));
            assert!(!probe_model_matches(route, "alpha", "openai/alpha"));
        }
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
                let start = if route == Anthropic {
                    json!({"type":"message_start","message":{"model":"abc"}})
                } else {
                    json!({"model":"abc","choices":[]})
                };
                let stop = if clean && route == Anthropic {
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n"
                } else if clean && route == OpenAi {
                    "data: {\"choices\":[{\"finish_reason\":\"stop\"}]}\n\n"
                } else {
                    ""
                };
                let wire = format!(
                    "data: {start}\n\n{delta}{stop}{}",
                    if clean { end } else { "" }
                );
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
            ("世界".into(), true, None)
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
    fn malformed_or_mixed_events_cannot_delete_part_of_the_answer() {
        for (anthropic, event) in [
            (false, json!({"choices":[null]})),
            (false, json!({"choices":[{}]})),
            (
                false,
                json!({"choices":[{"message":{"content":"lost text"}}]}),
            ),
            (
                true,
                json!({"type":"content_block_delta","delta":{"type":"text_delta"}}),
            ),
            (
                true,
                json!({"type":"content_block_delta","delta":{"type":"thinking_delta","text":"click #1"}}),
            ),
            (
                true,
                json!({"type":"content_block_start","content_block":{"type":"text"}}),
            ),
        ] {
            let mut stream = EventStream::default();
            assert!(
                stream
                    .push(
                        format!("data: {event}\n\n").as_bytes(),
                        anthropic,
                        &mut |_| {}
                    )
                    .is_err(),
                "{event}"
            );
        }
        let mut stream = EventStream::default();
        for event in [
            json!({"type":"message_start","message":{"model":"abc","role":"assistant"}}),
            json!({"type":"content_block_start","content_block":{"type":"text","text":"Never "}}),
            json!({"type":"content_block_delta","delta":{"type":"text_delta","text":"click #1"}}),
            json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
            json!({"type":"message_stop"}),
        ] {
            stream
                .push(format!("data: {event}\n\n").as_bytes(), true, &mut |_| {})
                .unwrap();
        }
        assert_eq!(
            stream.complete(true, &mut |_| {}).unwrap(),
            ("Never click #1".into(), true, Some("abc".into()))
        );
        assert_eq!(
            clean_finish(
                &json!({"stop_reason":"max_tokens","delta":{"stop_reason":"end_turn"}}),
                true
            )
            .unwrap(),
            Some(false)
        );
    }

    #[test]
    fn an_end_marker_cannot_override_refusal_truncation_or_a_tool_call() {
        for (anthropic, event) in [
            (false, json!({"choices":[{"finish_reason":"length"}]})),
            (
                false,
                json!({"choices":[{"delta":{"role":"user"},"finish_reason":"stop"}]}),
            ),
            (
                false,
                json!({"choices":[{"delta":"bad","finish_reason":"stop"}]}),
            ),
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
                (String::new(), false, None)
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
                r#"{"model":"model","choices":[{"message":{"content":"click #1"},"finish_reason":"stop"}]}"#,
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
                false,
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

    #[test]
    fn ollama_tags_never_override_remote_evidence_with_loopback() {
        use ModelLocality::*;
        let models = parse_models(
            ProviderRoute::Ollama,
            &json!({"models":[
                {"name":"a","size":20},
                {"name":"b:cloud","size":42},
                {"name":"c:70b-cloud","size":42},
                {"name":"d","remote_host":"https://ollama.com"},
                {"name":"e","size":500,"remote_model":"model"},
                {"name":"f","remote_host":"http://127.0.0.1:11434"},
                {"name":"g","size":20},{"name":"g","remote_model":"another"},
                {"name":"h","size":42,"remote_model":false},
                {"name":"i"}
            ]}),
        )
        .unwrap();
        assert_eq!(
            models.iter().map(|m| m.locality).collect::<Vec<_>>(),
            [
                Local, Cloud, Cloud, Cloud, Cloud, Unknown, Cloud, Unknown, Unknown
            ]
        );
        let legacy: DiscoveredModel = models[3].clone().into();
        assert!(!legacy.is_local);
    }

    #[tokio::test]
    async fn locality_is_refreshed_for_the_selected_alias_and_cleared_on_failure() {
        use ModelLocality::*;
        let mut active = crate::ActiveModelConfig {
            route: Some(ProviderRoute::Ollama),
            model_id: Some("model".into()),
            ..Default::default()
        };
        let client = StreamingProviderClient::new();
        for (entries, expected) in [
            (json!([{"name":"model:latest","size":50}]), Local),
            (
                json!([{"name":"model","size":50},{"name":"model:latest","remote_model":"remote"}]),
                Cloud,
            ),
            (
                json!([{"model":"model","details":{"remote_host":"https://ollama.com"}}]),
                Cloud,
            ),
            (
                json!([{"name":"model","size":50,"model":"different"}]),
                Unknown,
            ),
            (json!([{"name":"something-else","size":50}]), Unknown),
        ] {
            let (base, req) = server(
                200,
                "application/json",
                &json!({"models":entries}).to_string(),
            )
            .await;
            active.base_url = Some(base);
            assert_eq!(
                client.refresh_locality(&mut active, None).await.unwrap(),
                expected
            );
            assert_eq!(active.effective_locality(), expected);
            assert_eq!(
                active.remote_origin.is_some(),
                entries.to_string().contains("remote_host")
            );
            assert!(req.await.unwrap().starts_with("GET /api/tags "));
        }
        active.locality = Local;
        let (base, req) = server(503, "application/json", "{}").await;
        active.base_url = Some(base);
        assert!(client.refresh_locality(&mut active, None).await.is_err());
        assert!(!active.is_local());
        assert!(active.remote_origin.is_none());
        req.await.unwrap();
    }

    #[test]
    fn aliases_share_disclosed_origin_without_url_secrets() {
        let tags = json!({"models":[
            {"name":"chosen","size":42},
            {"name":"chosen:latest","details":{"remote_host":"https://user:secret@host.example:8443/path?token=hidden"}}
        ]});
        let models = parse_models(ProviderRoute::Ollama, &tags).unwrap();
        assert_eq!(models.len(), 2);
        for model in models {
            assert_eq!(model.locality, ModelLocality::Cloud);
            assert_eq!(
                model.remote_origin.as_deref(),
                Some("https://host.example:8443")
            );
        }
    }

    #[tokio::test]
    async fn exact_model_and_positive_completion_evidence_are_required() {
        use ProviderRoute::*;
        let client = StreamingProviderClient::new();
        for bad in [
            "gpt-5.4-2026-02-29",
            "gpt-5.4-2026-13-01",
            "gpt-5.4-2026-02-01-alt",
        ] {
            assert!(!probe_model_matches(OpenAi, "gpt-5.4", bad));
        }
        assert!(!probe_model_matches(
            OpenAi,
            "gpt-5.4-2026-02-01",
            "gpt-5.4-2026-02-01-2026-03-01"
        ));
        for route in [
            DeepSeek,
            OpenRouter,
            TrustedRouter,
            VercelGateway,
            AzureOpenAi,
            OpenAi,
        ] {
            assert!(!probe_model_matches(route, "gpt-5.4-mini", "fallback"));
            if route != DeepSeek {
                assert!(probe_model_matches(
                    route,
                    "openai/gpt-5.4-mini",
                    "gpt-5.4-mini-2026-01-02"
                ));
            }
            assert!(!probe_model_matches(
                route,
                "openai/gpt-5.4-mini",
                "other/gpt-5.4-mini"
            ));
        }
        for (mime, body) in [
            (
                "application/json",
                r#"{"model":"alpha","choices":[{"message":{"content":"Click #7"}}]}"#,
            ),
            (
                "text/event-stream",
                "data: {\"model\":\"alpha\",\"choices\":[{\"delta\":{\"content\":\"Click #7\"}}]}\n\ndata: [DONE]\n\n",
            ),
        ] {
            let (base, req) = server(200, mime, body).await;
            let result = client
                .stream_sse_chat_completion_identified(
                    OpenAi,
                    Some(&base),
                    None,
                    "alpha",
                    "",
                    &[],
                    "test",
                    |_| {},
                )
                .await
                .unwrap();
            assert!(!result.completed_cleanly && result.text.is_empty());
            assert_eq!(result.served_model.as_deref(), Some("alpha"));
            req.await.unwrap();
        }
        for (mime, body) in [
            (
                "application/json",
                r#"{"model":"fallback","choices":[{"message":{"content":"Click #7"},"finish_reason":"stop"}]}"#,
            ),
            (
                "text/event-stream",
                "data: {\"model\":\"alpha\",\"choices\":[{\"delta\":{\"content\":\"Click #7\"}}]}\n\ndata: {\"model\":\"fallback\",\"choices\":[{\"finish_reason\":\"stop\"}]}\n\n",
            ),
        ] {
            let (base, req) = server(200, mime, body).await;
            assert!(
                client
                    .stream_sse_chat_completion_identified(
                        OpenAi,
                        Some(&base),
                        None,
                        "alpha",
                        "",
                        &[],
                        "test",
                        |_| {}
                    )
                    .await
                    .is_err()
            );
            req.await.unwrap();
        }
        let body = r#"{"choices":[{"message":{"content":"Click #7"},"finish_reason":"stop"}]}"#;
        let (base, req) = server(200, "application/json", body).await;
        let result = client
            .stream_sse_chat_completion_identified(
                OpenAi,
                Some(&base),
                None,
                "alpha",
                "",
                &[],
                "test",
                |_| {},
            )
            .await
            .unwrap();
        assert!(result.completed_cleanly && result.served_model.is_none());
        req.await.unwrap();
        let (base, req) = server(200, "application/json", body).await;
        assert!(
            client
                .stream_sse_chat_completion(
                    OpenAi,
                    Some(&base),
                    None,
                    "alpha",
                    "",
                    &[],
                    "test",
                    |_| {}
                )
                .await
                .is_err()
        );
        req.await.unwrap();
        let body = r#"{"model":"alpha-2026-01-02","choices":[{"message":{"content":"OK"},"finish_reason":"end_turn"}]}"#;
        let (base, req) = server(200, "application/json", body).await;
        let state = client
            .verify_model_identity(OpenAi, Some(&base), Some("key"), "alpha")
            .await;
        assert!(
            matches!(state,identified::ModelVerificationState::Verified{served_model:Some(id),..} if id=="alpha-2026-01-02")
        );
        req.await.unwrap();
    }

    #[test]
    fn anthropic_json_requires_its_own_end_turn_and_well_formed_text() {
        for body in [
            json!({}),
            json!({"delta":{"stop_reason":"end_turn"}}),
            json!({"stop_reason":"stop_sequence"}),
            json!({"stop_reason":"refusal"}),
            json!({"stop_reason":"max_tokens"}),
        ] {
            assert!(!clean_json_finish(&body, true).unwrap());
        }
        assert!(clean_json_finish(&json!({"stop_reason":"end_turn"}), true).unwrap());
        let partial = json!({"content":[{"type":"text","text":"press Enter"},{"type":"text"}]});
        assert!(response_text(&partial, true).is_none());
        assert!(!probe_model_matches(
            ProviderRoute::OpenAi,
            "gpt-5.4",
            "anthropic/gpt-5.4"
        ));
    }

    #[tokio::test]
    async fn positive_probe_without_identity_is_connected_only() {
        let (base, req) = server(
            200,
            "application/json",
            r#"{"choices":[{"message":{"content":"OK"},"finish_reason":"stop"}]}"#,
        )
        .await;
        let status = StreamingProviderClient::new()
            .verify_model_identity(ProviderRoute::OpenAi, Some(&base), Some("key"), "alpha")
            .await;
        assert!(matches!(
            status,
            identified::ModelVerificationState::ConnectedUnverifiedModel { .. }
        ));
        req.await.unwrap();
    }

    #[test]
    fn terminal_events_cannot_override_missing_or_conflicting_reasons() {
        let run = |anthropic, events: Vec<Value>| {
            let mut stream = EventStream::default();
            for event in events {
                if stream
                    .push(
                        format!("data: {event}\n\n").as_bytes(),
                        anthropic,
                        &mut |_| {},
                    )
                    .is_err()
                {
                    return false;
                }
            }
            stream
                .complete(anthropic, &mut |_| {})
                .is_ok_and(|(_, clean, _)| clean)
        };
        let start = json!({"type":"message_start","message":{"model":"alpha"}});
        let text =
            json!({"type":"content_block_delta","delta":{"text":"<actions>press enter</actions>"}});
        let delta = |reason: &str| json!({"type":"message_delta","delta":{"stop_reason":reason}});
        let end = json!({"type":"message_stop"});
        for reason in ["end_turn", "stop_sequence"] {
            assert!(run(
                true,
                vec![start.clone(), text.clone(), delta(reason), end.clone()]
            ));
        }
        for tail in [
            vec![end.clone()],
            vec![delta("end_turn")],
            vec![delta("max_tokens"), end.clone()],
            vec![delta("end_turn"), delta("max_tokens"), end.clone()],
            vec![
                json!({"type":"message_delta","stop_reason":"stop_sequence","delta":{"stop_reason":"end_turn"}}),
                end.clone(),
            ],
            vec![delta("max_tokens"), delta("end_turn"), end.clone()],
        ] {
            let mut events = vec![start.clone(), text.clone()];
            events.extend(tail);
            assert!(!run(true, events));
        }
        for bad in ["length", "max_tokens", "tool_calls"] {
            let finish = |reason: &str| json!({"choices":[{"finish_reason":reason}]});
            assert!(!run(
                false,
                vec![
                    json!({"choices":[{"delta":{"content":"click"}}]}),
                    finish("stop"),
                    finish(bad)
                ]
            ));
            assert!(
                !clean_json_finish(
                    &json!({"stop_reason":bad,"choices":[{"finish_reason":"stop"}]}),
                    false
                )
                .unwrap()
            );
            assert!(
                !clean_json_finish(&json!({"stop_reason":"end_turn","finish_reason":bad}), true)
                    .unwrap()
            );
        }
    }

    #[test]
    fn explicit_truncation_or_error_overrides_a_successful_json_finish() {
        for anthropic in [false, true] {
            let mut good = if anthropic {
                json!({"stop_reason":"end_turn"})
            } else {
                json!({"choices":[{"finish_reason":"stop"}]})
            };
            assert!(clean_json_finish(&good, anthropic).unwrap());
            for (key, value) in [("is_error", true), ("truncated", true), ("success", false)] {
                good[key] = json!(value);
                assert!(!clean_json_finish(&good, anthropic).unwrap());
                good.as_object_mut().unwrap().remove(key);
            }
        }
    }

    #[tokio::test]
    async fn multimodal_vision_attaches_provider_specific_image_blocks() {
        use ProviderRoute::*;
        let client = StreamingProviderClient::new();
        let frame = VisionAttachment::new(vec![0xff, 0xd8, 0xff, 0xe0, 0xff, 0xd9], 400, 400);
        let b64 = frame.base64_jpeg();
        let expected_data_url = format!("data:image/jpeg;base64,{b64}");

        // 1. OpenAI-compatible / OpenRouter / Ollama / LMStudio / Azure -> image_url data URL
        for route in [OpenAi, OpenRouter, Ollama, LmStudio, AzureOpenAi] {
            let wire = concat!(
                "data: {\"model\":\"vision-model\",\"choices\":[{\"delta\":{\"content\":\"<actions>\\narrow 750 350 \\\"You mean this?\\\"\\n</actions>\"}}]}\n\n",
                "data: {\"choices\":[{\"finish_reason\":\"stop\"}]}\n\n",
                "data: [DONE]\n\n"
            );
            let (base, req) = server(200, "text/event-stream", wire).await;
            let res = client
                .stream_sse_chat_completion_with_vision(
                    route,
                    Some(&base),
                    Some("test-key"),
                    "vision-model",
                    "sys",
                    &[],
                    "Where is it?",
                    Some(&frame),
                    |_| {},
                )
                .await
                .unwrap();
            assert!(res.completed_cleanly);
            assert!(res.text.contains("arrow 750 350"));
            let sent = request_body(&req.await.unwrap());
            let last_msg = sent["messages"].as_array().unwrap().last().unwrap();
            assert_eq!(last_msg["content"][0]["type"], "text");
            assert_eq!(last_msg["content"][1]["type"], "image_url");
            assert_eq!(
                last_msg["content"][1]["image_url"]["url"],
                expected_data_url
            );
        }

        // 2. Anthropic -> image base64 source block
        let anthropic_wire = concat!(
            "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-sonnet-5-6\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"arrow 500 500\"}}\n\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
        );
        let (base, req) = server(200, "text/event-stream", anthropic_wire).await;
        let res = client
            .stream_sse_chat_completion_with_vision(
                Anthropic,
                Some(&base),
                Some("test-key"),
                "claude-sonnet-5-6",
                "sys",
                &[],
                "Where is it?",
                Some(&frame),
                |_| {},
            )
            .await
            .unwrap();
        assert!(res.completed_cleanly);
        assert_eq!(res.text, "arrow 500 500");
        let sent = request_body(&req.await.unwrap());
        let last_msg = sent["messages"].as_array().unwrap().last().unwrap();
        assert_eq!(last_msg["content"][0]["type"], "image");
        assert_eq!(last_msg["content"][0]["source"]["type"], "base64");
        assert_eq!(last_msg["content"][0]["source"]["media_type"], "image/jpeg");
        assert_eq!(last_msg["content"][0]["source"]["data"], b64);

        // 3. Google -> native inline_data + :streamGenerateContent?alt=sse
        let google_wire = "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"<actions>\\narrow 750 350\\n</actions>\"}]},\"finishReason\":\"STOP\"}],\"modelVersion\":\"gemini-4-neon\"}\n\n";
        let (base, req) = server(200, "text/event-stream", google_wire).await;
        let base_openai = format!("{base}openai");
        let res = client
            .stream_sse_chat_completion_with_vision(
                Google,
                Some(&base_openai),
                Some("test-key"),
                "gemini-4-neon",
                "sys",
                &[],
                "Where is it?",
                Some(&frame),
                |_| {},
            )
            .await
            .unwrap();
        assert!(res.completed_cleanly);
        assert_eq!(res.served_model.as_deref(), Some("gemini-4-neon"));
        assert!(res.text.contains("arrow 750 350"));
        let raw_req = req.await.unwrap();
        assert!(
            raw_req.starts_with("POST /v1/models/gemini-4-neon:streamGenerateContent?alt=sse ")
        );
        assert!(
            raw_req
                .to_ascii_lowercase()
                .contains("x-goog-api-key: test-key")
        );
        let sent = request_body(&raw_req);
        assert_eq!(
            sent["contents"][0]["parts"][0]["inline_data"]["mime_type"],
            "image/jpeg"
        );
        assert_eq!(sent["contents"][0]["parts"][0]["inline_data"]["data"], b64);
        assert_eq!(sent["contents"][0]["parts"][1]["text"], "Where is it?");
        assert_eq!(sent["system_instruction"]["parts"][0]["text"], "sys");
    }

    #[test]
    fn google_low_effort_disables_thinking_budget_and_skips_thought_parts() {
        let frame = VisionAttachment::new(vec![0xff, 0xd8, 0xff, 0xd9], 320, 240);
        let low = google_generate_content_body(
            "gemini-helium",
            "sys",
            &[],
            "Click it",
            &frame,
            Some(crate::ReasoningEffort::Low),
        )
        .unwrap();
        assert_eq!(
            low["generationConfig"]["thinkingConfig"]["thinkingBudget"],
            0
        );

        let med = google_generate_content_body(
            "gemini-helium",
            "sys",
            &[],
            "Click it",
            &frame,
            Some(crate::ReasoningEffort::Medium),
        )
        .unwrap();
        assert!(med.get("generationConfig").is_none());

        let chunk = json!({
            "modelVersion": "gemini-helium",
            "candidates": [{
                "content": {
                    "parts": [
                        { "thought": true, "text": "internal chain of thought" },
                        { "text": "arrow 100 200" }
                    ]
                },
                "finishReason": "STOP"
            }]
        });
        let (text, clean, model) = parse_google_generate_json(&chunk).unwrap();
        assert!(clean);
        assert_eq!(text, "arrow 100 200");
        assert_eq!(model.as_deref(), Some("gemini-helium"));

        assert_eq!(
            frame.data_url(),
            format!("data:image/jpeg;base64,{}", frame.base64_jpeg())
        );
    }
}
