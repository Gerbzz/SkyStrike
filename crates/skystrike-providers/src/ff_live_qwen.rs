//! Qwen Omni Realtime bidirectional audio, screen-frame, and tool-call session client.
//!
//! Clean-room Rust port of `freefall/src/freefall/live/qwen.py` targeting Alibaba Model Studio
//! (`qwen3.8-omni-flash-realtime` over DashScope Realtime WebSocket).
//!
//! Note: This backend is experimental (mirrors upstream's unverified status against live
//! DashScope credentials). The DashScope Realtime endpoint follows the OpenAI Realtime event
//! shape (`session.update`, `input_audio_buffer.append`, `response.*`), with three key
//! differences handled here:
//! 1. **Screen frames** are appended via `input_image_buffer.append` carrying raw base64 JPEG
//!    bytes (at most 2 fps per DashScope docs, intended after initial audio has been appended),
//!    rather than OpenAI `conversation.item.create` `input_image` items. Crops are never used
//!    (`prefers_crops = false`).
//! 2. **Session configuration** uses flat `modalities` (`["text", "audio"]` or `["text"]`),
//!    `input_audio_format: "pcm16"`, `input_audio_transcription: {"model": "gummy-realtime-v1"}`,
//!    16 kHz mono PCM16LE audio input (no 24 kHz `PlaybackMatch`), and omits `tools` when empty.
//! 3. **Authentication & function calls** use `Authorization: Bearer $DASHSCOPE_API_KEY` against
//!    `wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime` (Singapore; mainland China uses
//!    `dashscope.aliyuncs.com`) and dispatch tool calls on `response.function_call_arguments.done`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use futures_util::stream::{SplitSink, SplitStream};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Map, Value, json};
use tokio::net::TcpStream;
use tokio::sync::Mutex as AsyncMutex;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::header::AUTHORIZATION;
use tokio_tungstenite::tungstenite::http::{HeaderValue, Request};
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

use crate::ProviderError;
use crate::ff_live_openai::parse_server_event;
use crate::router::redact_provider_text;

pub use crate::ff_live_openai::{
    LiveEvent, LiveUsage, RealtimeFrame, RealtimeToolSpec, extract_item_id, resample_pcm16,
    usage_from_value,
};

/// Default Qwen Omni Realtime model on Alibaba Model Studio.
pub const DEFAULT_MODEL: &str = "qwen3.8-omni-flash-realtime";
/// Default DashScope International (Singapore) Realtime API base URL.
pub const DEFAULT_BASE_URL: &str = "https://dashscope-intl.aliyuncs.com/api-ws/v1";
/// DashScope Mainland China Realtime API base URL.
pub const MAINLAND_BASE_URL: &str = "https://dashscope.aliyuncs.com/api-ws/v1";
/// Vendor identifier for Qwen Omni sessions.
pub const DEFAULT_VENDOR: &str = "qwen";
/// Default steady-state screen frame rate (frames per second).
pub const DEFAULT_MAX_FPS: f64 = 1.0;
/// Maximum documented `input_image_buffer.append` cadence on DashScope (frames per second).
pub const MAX_API_FPS: f64 = 2.0;
/// Required PCM16LE mono input audio sample rate for Qwen Omni Realtime (Hz).
pub const AUDIO_RATE_HZ: u32 = 16_000;
/// Qwen Omni streams full frames via `input_image_buffer.append` and never prefers crops.
pub const DEFAULT_PREFERS_CROPS: bool = false;
/// Server event type carrying completed function call arguments on Qwen Omni.
pub const DEFAULT_FUNCTION_CALL_EVENT: &str = "response.function_call_arguments.done";
/// Default DashScope realtime input audio transcription model.
pub const DEFAULT_TRANSCRIBE_MODEL: &str = "gummy-realtime-v1";
/// Default server VAD silence duration in milliseconds (inherited from OpenAI Realtime).
pub const DEFAULT_SILENCE_MS: u32 = crate::ff_live_openai::DEFAULT_SILENCE_MS;
/// Maximum incoming WebSocket message / frame size (16 MiB).
pub const MAX_WS_MESSAGE_BYTES: usize = crate::ff_live_openai::MAX_WS_MESSAGE_BYTES;

type WsStream = WebSocketStream<MaybeTlsStream<TcpStream>>;
type WsSink = SplitSink<WsStream, WsMessage>;
type WsSource = SplitStream<WsStream>;

/// Converts a DashScope HTTP/WS base URL and model name into a validated Realtime WebSocket URL.
///
/// Enforces `wss://` for remote hosts; permits `ws://` only for loopback hosts
/// (`127.0.0.1`, `localhost`, `[::1]`) used in local testing or proxies.
pub fn qwen_ws_url(base_url: &str, model: &str) -> Result<String, ProviderError> {
    let trimmed = base_url.trim().trim_end_matches('/');
    let ws_base = if let Some(rest) = trimmed.strip_prefix("https://") {
        format!("wss://{rest}")
    } else if let Some(rest) = trimmed.strip_prefix("http://") {
        format!("ws://{rest}")
    } else {
        trimmed.to_string()
    };

    let raw = format!("{ws_base}/realtime");
    let mut url = reqwest::Url::parse(&raw)
        .map_err(|_| ProviderError::Config("Invalid Qwen Omni Realtime URL".into()))?;
    url.query_pairs_mut().append_pair("model", model);

    validate_ws_url(&url)?;
    Ok(url.into())
}

fn validate_ws_url(url: &reqwest::Url) -> Result<(), ProviderError> {
    if !url.has_host()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
        || !(url.scheme() == "wss"
            || (url.scheme() == "ws"
                && matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"))))
    {
        return Err(ProviderError::Config(
            "Qwen Omni Realtime requires WSS or a loopback socket".into(),
        ));
    }
    Ok(())
}

/// Builds an authenticated DashScope WebSocket upgrade request with a sensitive
/// `Authorization: Bearer <DASHSCOPE_API_KEY>` header.
pub fn build_qwen_ws_request(ws_url: &str, api_key: &str) -> Result<Request<()>, ProviderError> {
    let parsed = reqwest::Url::parse(ws_url)
        .map_err(|_| ProviderError::Config("Invalid Qwen Omni Realtime URL".into()))?;
    validate_ws_url(&parsed)?;

    if api_key.trim().is_empty() {
        return Err(ProviderError::Config("no qwen API key".into()));
    }

    let mut request = ws_url
        .into_client_request()
        .map_err(|_| ProviderError::Config("Invalid Qwen Omni Realtime URL".into()))?;
    let mut header = HeaderValue::from_str(&format!("Bearer {api_key}"))
        .map_err(|_| ProviderError::Config("Invalid Qwen Authorization header".into()))?;
    header.set_sensitive(true);
    request.headers_mut().insert(AUTHORIZATION, header);
    Ok(request)
}

fn qwen_ws_config() -> WebSocketConfig {
    let mut cfg = WebSocketConfig::default();
    cfg.max_message_size = Some(MAX_WS_MESSAGE_BYTES);
    cfg.max_frame_size = Some(MAX_WS_MESSAGE_BYTES);
    cfg
}

/// Parses one raw JSON server event from Qwen Omni Realtime into zero or more [`LiveEvent`]s,
/// dispatching function calls on [`DEFAULT_FUNCTION_CALL_EVENT`].
pub fn parse_qwen_server_event(ev: &Value) -> Vec<LiveEvent> {
    parse_server_event(ev, DEFAULT_FUNCTION_CALL_EVENT, None, 0.0)
}

/// Builds a Qwen Omni `input_audio_buffer.append` payload, resampling mono PCM16LE audio
/// from `rate` Hz to 16 kHz ([`AUDIO_RATE_HZ`]).
pub fn build_audio_append_payload(pcm: &[u8], rate: u32) -> Value {
    let resampled = resample_pcm16(pcm, rate, AUDIO_RATE_HZ);
    json!({
        "type": "input_audio_buffer.append",
        "audio": BASE64_STANDARD.encode(&resampled),
    })
}

/// Builds a Qwen Omni `input_image_buffer.append` payload containing raw base64 image bytes.
pub fn build_image_append_payload(frame: &RealtimeFrame) -> Value {
    json!({
        "type": "input_image_buffer.append",
        "image": frame.b64(),
    })
}

/// Configuration for [`QwenOmniBackend`].
#[derive(Debug, Clone)]
pub struct QwenOmniConfig {
    pub model: String,
    pub api_key: String,
    pub base_url: String,
    pub silence_ms: u32,
    pub speak: bool,
    pub transcribe: Option<String>,
    pub vendor: String,
    pub function_call_event: String,
}

impl QwenOmniConfig {
    /// Creates a new configuration using the Singapore international endpoint and default model.
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            model: DEFAULT_MODEL.to_string(),
            api_key: api_key.into(),
            base_url: DEFAULT_BASE_URL.to_string(),
            silence_ms: DEFAULT_SILENCE_MS,
            speak: false,
            transcribe: Some(DEFAULT_TRANSCRIBE_MODEL.to_string()),
            vendor: DEFAULT_VENDOR.to_string(),
            function_call_event: DEFAULT_FUNCTION_CALL_EVENT.to_string(),
        }
    }

    /// Sets the target model name; empty strings preserve the current/default model.
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        let m = model.into();
        if !m.is_empty() {
            self.model = m;
        }
        self
    }

    /// Sets the DashScope base URL; empty strings preserve the current/default URL.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        let u = base_url.into();
        if !u.is_empty() {
            self.base_url = u.trim_end_matches('/').to_string();
        }
        self
    }

    /// Switches the base URL to the DashScope Mainland China endpoint ([`MAINLAND_BASE_URL`]).
    pub fn with_mainland_china_endpoint(mut self) -> Self {
        self.base_url = MAINLAND_BASE_URL.to_string();
        self
    }

    /// Sets the server VAD silence threshold in milliseconds.
    pub fn with_silence_ms(mut self, silence_ms: u32) -> Self {
        self.silence_ms = silence_ms;
        self
    }

    /// Enables or disables spoken audio replies (`modalities: ["text", "audio"]` vs `["text"]`).
    pub fn with_speak(mut self, speak: bool) -> Self {
        self.speak = speak;
        self
    }

    /// Overrides or disables the `input_audio_transcription` model.
    pub fn with_transcribe(mut self, transcribe: Option<String>) -> Self {
        self.transcribe = transcribe;
        self
    }

    /// Overrides the server event type treated as a completed function call.
    pub fn with_function_call_event(mut self, event: impl Into<String>) -> Self {
        let e = event.into();
        if !e.is_empty() {
            self.function_call_event = e;
        }
        self
    }
}

/// Event stream reader returned by [`QwenOmniBackend::take_event_reader`] for concurrent
/// full-duplex operation alongside sending audio, frames, and tool results.
pub struct QwenOmniEventReader {
    source: WsSource,
    function_call_event: String,
    epoch: Instant,
    closed: bool,
}

impl QwenOmniEventReader {
    /// Reads the next WebSocket message and returns all decoded [`LiveEvent`]s.
    ///
    /// Returns `None` only after [`LiveEvent::Closed`] has been yielded.
    pub async fn next_events(&mut self) -> Option<Vec<LiveEvent>> {
        if self.closed {
            return None;
        }
        loop {
            match self.source.next().await {
                Some(Ok(WsMessage::Text(text))) => {
                    let Ok(ev) = serde_json::from_str::<Value>(text.as_str()) else {
                        continue;
                    };
                    let now_secs = self.epoch.elapsed().as_secs_f64();
                    let events = parse_server_event(&ev, &self.function_call_event, None, now_secs);
                    if !events.is_empty() {
                        return Some(events);
                    }
                }
                Some(Ok(WsMessage::Binary(bin))) => {
                    let Ok(ev) = serde_json::from_slice::<Value>(&bin) else {
                        continue;
                    };
                    let now_secs = self.epoch.elapsed().as_secs_f64();
                    let events = parse_server_event(&ev, &self.function_call_event, None, now_secs);
                    if !events.is_empty() {
                        return Some(events);
                    }
                }
                Some(Ok(WsMessage::Ping(_)))
                | Some(Ok(WsMessage::Pong(_)))
                | Some(Ok(WsMessage::Frame(_))) => continue,
                Some(Ok(WsMessage::Close(frame))) => {
                    self.closed = true;
                    let code = frame.map(|f| u16::from(f.code)).unwrap_or(1000);
                    return Some(vec![
                        LiveEvent::Error {
                            text: format!("closed ({code})"),
                        },
                        LiveEvent::Closed,
                    ]);
                }
                Some(Err(err)) => {
                    self.closed = true;
                    return Some(vec![
                        LiveEvent::Error {
                            text: format!("closed ({})", redact_provider_text(&err.to_string())),
                        },
                        LiveEvent::Closed,
                    ]);
                }
                None => {
                    self.closed = true;
                    return Some(vec![
                        LiveEvent::Error {
                            text: "closed (1006)".to_string(),
                        },
                        LiveEvent::Closed,
                    ]);
                }
            }
        }
    }
}

/// Persistent always-on Qwen Omni Realtime WebSocket session backend.
///
/// Mirrors `freefall.live.qwen.QwenOmniBackend` (subclass of `OpenAIRealtimeBackend`).
pub struct QwenOmniBackend {
    pub model: String,
    pub name: String,
    pub base_url: String,
    pub silence_ms: u32,
    pub speak: bool,
    pub transcribe: Option<String>,
    pub vendor: String,
    pub function_call_event: String,
    pub max_fps: f64,
    pub audio_rate: u32,
    pub prefers_crops: bool,
    pub reconnects: u64,

    api_key: String,
    sink: Arc<AsyncMutex<Option<WsSink>>>,
    reader: Option<QwenOmniEventReader>,
    frames_sent: AtomicU64,
    audio_sent: AtomicBool,
    epoch: Instant,
}

impl QwenOmniBackend {
    /// Creates a new Qwen Omni backend from `config`. Fails immediately if `api_key` is empty.
    pub fn new(config: QwenOmniConfig) -> Result<Self, ProviderError> {
        if config.api_key.trim().is_empty() {
            return Err(ProviderError::Config(format!(
                "no {} API key",
                config.vendor
            )));
        }
        let name = format!("{}-realtime:{}", config.vendor, config.model);
        Ok(Self {
            model: config.model,
            name,
            base_url: config.base_url.trim_end_matches('/').to_string(),
            silence_ms: config.silence_ms,
            speak: config.speak,
            transcribe: config.transcribe,
            vendor: config.vendor,
            function_call_event: config.function_call_event,
            max_fps: DEFAULT_MAX_FPS,
            audio_rate: AUDIO_RATE_HZ,
            prefers_crops: DEFAULT_PREFERS_CROPS,
            reconnects: 0,
            api_key: config.api_key,
            sink: Arc::new(AsyncMutex::new(None)),
            reader: None,
            frames_sent: AtomicU64::new(0),
            audio_sent: AtomicBool::new(false),
            epoch: Instant::now(),
        })
    }

    /// Returns `true` when input audio transcription is enabled and final user transcripts
    /// arrive asynchronously after tool calls.
    pub fn late_user_transcripts(&self) -> bool {
        self.transcribe.as_deref().is_some_and(|s| !s.is_empty())
    }

    /// Always `false` for Qwen Omni (full frames go to `input_image_buffer.append`).
    pub fn prefers_crops(&self) -> bool {
        self.prefers_crops
    }

    /// Total number of screen frames sent over this backend instance.
    pub fn frames_sent(&self) -> u64 {
        self.frames_sent.load(Ordering::Relaxed)
    }

    /// Returns `true` if at least one non-empty audio chunk has been sent on the current session.
    pub fn has_sent_audio(&self) -> bool {
        self.audio_sent.load(Ordering::Relaxed)
    }

    /// Computes the DashScope Realtime WebSocket endpoint URL for this backend's `base_url`
    /// and `model`.
    pub fn url(&self) -> Result<String, ProviderError> {
        qwen_ws_url(&self.base_url, &self.model)
    }

    /// Builds the Qwen Omni `session.update` payload sent immediately after WebSocket handshake.
    ///
    /// Uses flat `modalities`, `input_audio_format: "pcm16"`, `server_vad`, and
    /// `input_audio_transcription` (defaulting to `gummy-realtime-v1`). Omits `tools` when empty.
    pub fn session_update(&self, system: &str, tools: &[RealtimeToolSpec]) -> Value {
        let modalities = if self.speak {
            json!(["text", "audio"])
        } else {
            json!(["text"])
        };

        let mut session = Map::new();
        session.insert("modalities".to_string(), modalities);
        session.insert("instructions".to_string(), json!(system));
        session.insert("input_audio_format".to_string(), json!("pcm16"));
        session.insert(
            "turn_detection".to_string(),
            json!({
                "type": "server_vad",
                "silence_duration_ms": self.silence_ms,
            }),
        );
        if let Some(ref model) = self.transcribe
            && !model.is_empty()
        {
            session.insert(
                "input_audio_transcription".to_string(),
                json!({ "model": model }),
            );
        }
        if !tools.is_empty() {
            let wire_tools: Vec<Value> =
                tools.iter().map(RealtimeToolSpec::to_wire_value).collect();
            session.insert("tools".to_string(), Value::Array(wire_tools));
        }

        json!({
            "type": "session.update",
            "session": Value::Object(session),
        })
    }

    /// Connects the DashScope WebSocket and sends the initial `session.update`.
    pub async fn connect(
        &mut self,
        system: &str,
        tools: &[RealtimeToolSpec],
    ) -> Result<(), ProviderError> {
        skyproto::transport::ensure_crypto_provider();
        let url = self.url()?;
        let request = build_qwen_ws_request(&url, &self.api_key)?;
        let (ws, _) =
            tokio_tungstenite::connect_async_with_config(request, Some(qwen_ws_config()), false)
                .await
                .map_err(|e| ProviderError::Transport(redact_provider_text(&e.to_string())))?;

        let (sink, source) = ws.split();
        *self.sink.lock().await = Some(sink);
        self.reader = Some(QwenOmniEventReader {
            source,
            function_call_event: self.function_call_event.clone(),
            epoch: self.epoch,
            closed: false,
        });
        self.audio_sent.store(false, Ordering::Relaxed);

        let update = self.session_update(system, tools);
        self.send_json(&update).await
    }

    /// Takes ownership of the event reader for concurrent receive loops.
    pub fn take_event_reader(&mut self) -> Option<QwenOmniEventReader> {
        self.reader.take()
    }

    /// Reads the next batch of decoded events when not using [`Self::take_event_reader`].
    pub async fn next_events(&mut self) -> Result<Option<Vec<LiveEvent>>, ProviderError> {
        let Some(reader) = self.reader.as_mut() else {
            return Err(ProviderError::Transport(
                "Realtime WebSocket reader is not attached".into(),
            ));
        };
        Ok(reader.next_events().await)
    }

    /// Sends an arbitrary JSON command frame over the active WebSocket.
    pub async fn send_json(&self, payload: &Value) -> Result<(), ProviderError> {
        let serialized =
            serde_json::to_string(payload).map_err(|e| ProviderError::Transport(e.to_string()))?;
        let mut guard = self.sink.lock().await;
        let Some(ws) = guard.as_mut() else {
            return Err(ProviderError::Transport(
                "Realtime WebSocket is not connected".into(),
            ));
        };
        ws.send(WsMessage::Text(serialized.into()))
            .await
            .map_err(|e| ProviderError::Transport(redact_provider_text(&e.to_string())))
    }

    /// Resamples mono PCM16LE audio to 16 kHz and appends it via `input_audio_buffer.append`.
    pub async fn send_audio(&self, pcm: &[u8], rate: u32) -> Result<(), ProviderError> {
        let payload = build_audio_append_payload(pcm, rate);
        self.send_json(&payload).await?;
        if !pcm.is_empty() {
            self.audio_sent.store(true, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Appends a raw base64-encoded screen frame via `input_image_buffer.append`.
    ///
    /// Ignores `note` (DashScope image buffer frames carry raw base64 image data only),
    /// increments `frames_sent`, and returns `Ok(true)`.
    pub async fn send_frame(
        &self,
        frame: &RealtimeFrame,
        _note: &str,
    ) -> Result<bool, ProviderError> {
        let payload = build_image_append_payload(frame);
        self.send_json(&payload).await?;
        self.frames_sent.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    /// Sends a user text message and triggers `response.create`.
    pub async fn send_text(&self, text: &str) -> Result<(), ProviderError> {
        self.send_json(&json!({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": text }],
            }
        }))
        .await?;
        self.send_json(&json!({ "type": "response.create" })).await
    }

    /// Sends a `function_call_output` item and triggers `response.create` unless
    /// `result["cancelled"] == true`.
    pub async fn send_tool_result(
        &self,
        call_id: &str,
        _name: &str,
        result: &Value,
    ) -> Result<(), ProviderError> {
        let output =
            serde_json::to_string(result).map_err(|e| ProviderError::Transport(e.to_string()))?;
        self.send_json(&json!({
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": call_id,
                "output": output,
            }
        }))
        .await?;
        // A stopped tool must not start another spoken turn during teardown.
        if result.get("cancelled").and_then(Value::as_bool) != Some(true) {
            self.send_json(&json!({ "type": "response.create" }))
                .await?;
        }
        Ok(())
    }

    /// Closes the WebSocket cleanly and drops the attached event reader.
    pub async fn close(&mut self) {
        self.reader = None;
        self.audio_sent.store(false, Ordering::Relaxed);
        let sink = self.sink.lock().await.take();
        if let Some(mut ws) = sink {
            let _ = ws.close().await;
        }
    }
}

/// Convenience factory mirroring `freefall.live.qwen.create(model, config, **kw)`.
///
/// Falls back to [`DEFAULT_MODEL`] when `model` is `None` or empty, and to [`DEFAULT_BASE_URL`]
/// when `base_url` is `None` or empty.
pub fn create(
    model: Option<&str>,
    api_key: impl Into<String>,
    base_url: Option<&str>,
    speak: bool,
    silence_ms: Option<u32>,
) -> Result<QwenOmniBackend, ProviderError> {
    let mut cfg = QwenOmniConfig::new(api_key).with_speak(speak);
    if let Some(m) = model
        && !m.is_empty()
    {
        cfg = cfg.with_model(m);
    }
    if let Some(u) = base_url
        && !u.is_empty()
    {
        cfg = cfg.with_base_url(u);
    }
    if let Some(ms) = silence_ms {
        cfg = cfg.with_silence_ms(ms);
    }
    QwenOmniBackend::new(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;
    use tokio_tungstenite::tungstenite::handshake::server::{
        ErrorResponse as ServerErrorResponse, Request as ServerRequest, Response as ServerResponse,
    };

    #[test]
    fn defaults_and_create_factory_match_upstream_qwen() {
        let backend = create(None, "sk-dash-test", None, false, None).unwrap();
        assert_eq!(backend.model, DEFAULT_MODEL);
        assert_eq!(backend.base_url, DEFAULT_BASE_URL);
        assert_eq!(backend.vendor, "qwen");
        assert_eq!(backend.name, "qwen-realtime:qwen3.8-omni-flash-realtime");
        assert_eq!(backend.max_fps, 1.0);
        assert_eq!(backend.audio_rate, 16_000);
        assert!(!backend.prefers_crops());
        assert_eq!(
            backend.function_call_event,
            "response.function_call_arguments.done"
        );
        assert_eq!(backend.silence_ms, DEFAULT_SILENCE_MS);
        assert!(!backend.speak);
        assert!(backend.late_user_transcripts());
        assert_eq!(backend.frames_sent(), 0);
        assert!(!backend.has_sent_audio());

        // Empty strings fall back to defaults.
        let fallback = create(Some(""), "sk-dash-test", Some(""), true, Some(450)).unwrap();
        assert_eq!(fallback.model, DEFAULT_MODEL);
        assert_eq!(fallback.base_url, DEFAULT_BASE_URL);
        assert!(fallback.speak);
        assert_eq!(fallback.silence_ms, 450);

        // Mainland China endpoint helper.
        let cn = QwenOmniBackend::new(
            QwenOmniConfig::new("sk-dash-cn")
                .with_model("qwen-omni-custom")
                .with_mainland_china_endpoint(),
        )
        .unwrap();
        assert_eq!(cn.base_url, MAINLAND_BASE_URL);
        assert_eq!(cn.name, "qwen-realtime:qwen-omni-custom");

        // Missing API key errors with vendor name.
        let err = create(None, "   ", None, false, None)
            .err()
            .expect("expected missing API key error");
        assert!(err.to_string().contains("no qwen API key"));
    }

    #[test]
    fn qwen_ws_url_converts_and_validates() {
        let intl = qwen_ws_url(
            "https://dashscope-intl.aliyuncs.com/api-ws/v1/",
            DEFAULT_MODEL,
        )
        .unwrap();
        assert_eq!(
            intl,
            "wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime?model=qwen3.8-omni-flash-realtime"
        );

        let cn = qwen_ws_url(MAINLAND_BASE_URL, DEFAULT_MODEL).unwrap();
        assert_eq!(
            cn,
            "wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model=qwen3.8-omni-flash-realtime"
        );

        let local = qwen_ws_url("http://127.0.0.1:8765/api-ws/v1", "test model").unwrap();
        assert_eq!(
            local,
            "ws://127.0.0.1:8765/api-ws/v1/realtime?model=test+model"
        );

        assert!(
            qwen_ws_url(
                "http://dashscope-intl.aliyuncs.com/api-ws/v1",
                DEFAULT_MODEL
            )
            .is_err()
        );
        assert!(
            qwen_ws_url(
                "https://user:pass@dashscope-intl.aliyuncs.com/api-ws/v1",
                DEFAULT_MODEL
            )
            .is_err()
        );
    }

    #[test]
    fn ws_request_marks_authorization_sensitive_and_rejects_bad_keys() {
        let url = qwen_ws_url(DEFAULT_BASE_URL, DEFAULT_MODEL).unwrap();
        let req = build_qwen_ws_request(&url, "sk-dashscope-secret").unwrap();
        assert_eq!(req.headers()[AUTHORIZATION], "Bearer sk-dashscope-secret");
        assert!(req.headers()[AUTHORIZATION].is_sensitive());

        assert!(build_qwen_ws_request(&url, "   ").is_err());
        assert!(build_qwen_ws_request(&url, "bad\r\nheader").is_err());
    }

    #[test]
    fn session_update_matches_qwen_wire_schema() {
        // Text-only without tools: modalities = ["text"], no "tools" key.
        let text_backend = create(Some("fixture"), "sk-dash", None, false, None).unwrap();
        let upd = text_backend.session_update("Be concise.", &[]);
        assert_eq!(upd["type"], "session.update");
        let s = &upd["session"];
        assert_eq!(s["modalities"], json!(["text"]));
        assert_eq!(s["instructions"], "Be concise.");
        assert_eq!(s["input_audio_format"], "pcm16");
        assert_eq!(
            s["turn_detection"],
            json!({ "type": "server_vad", "silence_duration_ms": 300 })
        );
        assert_eq!(
            s["input_audio_transcription"],
            json!({ "model": "gummy-realtime-v1" })
        );
        assert!(s.get("tools").is_none());
        assert!(s.get("output_modalities").is_none());

        // Speak enabled with tools and custom silence_ms.
        let voice_backend = create(Some("fixture"), "sk-dash", None, true, Some(420)).unwrap();
        let tools = vec![RealtimeToolSpec::new(
            "say",
            "Show a message",
            json!({
                "type": "object",
                "properties": { "text": { "type": "string" } },
                "required": ["text"]
            }),
        )];
        let upd2 = voice_backend.session_update("Help user.", &tools);
        let s2 = &upd2["session"];
        assert_eq!(s2["modalities"], json!(["text", "audio"]));
        assert_eq!(s2["turn_detection"]["silence_duration_ms"], 420);
        assert_eq!(
            s2["tools"],
            json!([{
                "type": "function",
                "name": "say",
                "description": "Show a message",
                "parameters": {
                    "type": "object",
                    "properties": { "text": { "type": "string" } },
                    "required": ["text"]
                }
            }])
        );

        // Explicitly disabling transcription omits input_audio_transcription.
        let no_stt =
            QwenOmniBackend::new(QwenOmniConfig::new("sk-dash").with_transcribe(None)).unwrap();
        assert!(!no_stt.late_user_transcripts());
        let upd3 = no_stt.session_update("sys", &[]);
        assert!(upd3["session"].get("input_audio_transcription").is_none());
    }

    #[test]
    fn audio_and_image_payload_builders_match_dashscope_format() {
        // 10 ms at 24 kHz (240 samples = 480 bytes) -> 10 ms at 16 kHz (160 samples = 320 bytes).
        let mut pcm_24k = Vec::with_capacity(480);
        for i in 0..240i16 {
            pcm_24k.extend_from_slice(&(i * 50).to_le_bytes());
        }
        let audio_msg = build_audio_append_payload(&pcm_24k, 24_000);
        assert_eq!(audio_msg["type"], "input_audio_buffer.append");
        let decoded = BASE64_STANDARD
            .decode(audio_msg["audio"].as_str().unwrap())
            .unwrap();
        assert_eq!(decoded.len(), 320);

        // 16 kHz input passes through verbatim.
        let pcm_16k = vec![0x01u8, 0x02, 0x03, 0x04];
        let audio_same = build_audio_append_payload(&pcm_16k, 16_000);
        assert_eq!(
            BASE64_STANDARD
                .decode(audio_same["audio"].as_str().unwrap())
                .unwrap(),
            pcm_16k
        );

        // Image append uses raw base64 bytes (no data: URL prefix).
        let jpeg = vec![0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10];
        let frame = RealtimeFrame::jpeg(jpeg.clone(), 1280, 720);
        let img_msg = build_image_append_payload(&frame);
        assert_eq!(img_msg["type"], "input_image_buffer.append");
        let img_b64 = img_msg["image"].as_str().unwrap();
        assert!(!img_b64.starts_with("data:"));
        assert_eq!(BASE64_STANDARD.decode(img_b64).unwrap(), jpeg);
    }

    #[test]
    fn parse_qwen_server_event_dispatches_on_arguments_done() {
        // Mirrors freefall/tests/test_live.py::test_qwen_dispatches_on_arguments_done.
        let call = json!({
            "type": "response.function_call_arguments.done",
            "call_id": "c1",
            "name": "say",
            "arguments": "{\"text\":\"hi\"}"
        });
        assert_eq!(
            parse_qwen_server_event(&call),
            vec![LiveEvent::ToolCall {
                call_id: "c1".into(),
                name: "say".into(),
                args: json!({ "text": "hi" }),
            }]
        );

        // Malformed JSON wraps raw arguments under "_raw".
        let bad_call = json!({
            "type": "response.function_call_arguments.done",
            "call_id": "c2",
            "name": "act",
            "arguments": "{broken"
        });
        assert_eq!(
            parse_qwen_server_event(&bad_call),
            vec![LiveEvent::ToolCall {
                call_id: "c2".into(),
                name: "act".into(),
                args: json!({ "_raw": "{broken" }),
            }]
        );

        // OpenAI's response.output_item.done does not trigger Qwen's function_call_event.
        let oa_item = json!({
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "status": "completed",
                "call_id": "c3",
                "name": "say",
                "arguments": "{\"text\":\"ignored\"}"
            }
        });
        assert!(parse_qwen_server_event(&oa_item).is_empty());

        // response.done cancelled emits Interrupted + Usage + TurnComplete.
        let done = json!({
            "type": "response.done",
            "response": {
                "status": "cancelled",
                "usage": { "input_tokens": 12, "output_tokens": 4 }
            }
        });
        assert_eq!(
            parse_qwen_server_event(&done),
            vec![
                LiveEvent::Interrupted,
                LiveEvent::Usage(LiveUsage {
                    in_text: 12,
                    out_text: 4,
                    ..Default::default()
                }),
                LiveEvent::TurnComplete,
            ]
        );
    }

    #[tokio::test]
    async fn disconnected_operations_return_transport_error_without_mutating_counters() {
        let mut backend = create(None, "sk-dash", None, false, None).unwrap();
        let frame = RealtimeFrame::jpeg(vec![0xff, 0xd8], 100, 100);

        assert!(backend.send_audio(&[0u8; 32], 16_000).await.is_err());
        assert!(!backend.has_sent_audio());

        assert!(backend.send_frame(&frame, "ignored").await.is_err());
        assert_eq!(backend.frames_sent(), 0);

        assert!(backend.send_text("hi").await.is_err());
        assert!(
            backend
                .send_tool_result("c1", "say", &json!({"ok": true}))
                .await
                .is_err()
        );
        assert!(backend.next_events().await.is_err());
    }

    #[tokio::test]
    async fn qwen_backend_roundtrip_over_loopback_ws() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_hdr_async(
                stream,
                |req: &ServerRequest,
                 resp: ServerResponse|
                 -> Result<ServerResponse, ServerErrorResponse> {
                    let auth = req
                        .headers()
                        .get(AUTHORIZATION)
                        .and_then(|v| v.to_str().ok());
                    assert_eq!(auth, Some("Bearer sk-dash-loopback"));
                    assert_eq!(
                        req.uri().path_and_query().map(|pq| pq.as_str()),
                        Some("/api-ws/v1/realtime?model=qwen3.8-omni-flash-realtime")
                    );
                    Ok(resp)
                },
            )
            .await
            .unwrap();

            // 1. session.update
            let m1: Value =
                serde_json::from_str(ws.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
            assert_eq!(m1["type"], "session.update");
            assert_eq!(m1["session"]["modalities"], json!(["text", "audio"]));
            assert_eq!(m1["session"]["input_audio_format"], "pcm16");
            assert_eq!(
                m1["session"]["input_audio_transcription"]["model"],
                "gummy-realtime-v1"
            );
            assert_eq!(m1["session"]["tools"][0]["name"], "say");

            // 2. input_audio_buffer.append (24 kHz resampled to 16 kHz)
            let m2: Value =
                serde_json::from_str(ws.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
            assert_eq!(m2["type"], "input_audio_buffer.append");
            let pcm = BASE64_STANDARD
                .decode(m2["audio"].as_str().unwrap())
                .unwrap();
            assert_eq!(pcm.len(), 320);

            // 3. input_image_buffer.append (raw base64 JPEG)
            let m3: Value =
                serde_json::from_str(ws.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
            assert_eq!(m3["type"], "input_image_buffer.append");
            assert_eq!(
                BASE64_STANDARD
                    .decode(m3["image"].as_str().unwrap())
                    .unwrap(),
                vec![0xff, 0xd8, 0xff]
            );

            // 4-5. send_text -> conversation.item.create + response.create
            let m4: Value =
                serde_json::from_str(ws.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
            assert_eq!(m4["type"], "conversation.item.create");
            assert_eq!(m4["item"]["content"][0]["text"], "what is on screen?");
            let m5: Value =
                serde_json::from_str(ws.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
            assert_eq!(m5["type"], "response.create");

            // 6-7. send_tool_result (not cancelled) -> function_call_output + response.create
            let m6: Value =
                serde_json::from_str(ws.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
            assert_eq!(m6["type"], "conversation.item.create");
            assert_eq!(m6["item"]["type"], "function_call_output");
            assert_eq!(m6["item"]["call_id"], "c1");
            let m7: Value =
                serde_json::from_str(ws.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
            assert_eq!(m7["type"], "response.create");

            // 8. send_tool_result (cancelled: true) -> function_call_output ONLY
            let m8: Value =
                serde_json::from_str(ws.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
            assert_eq!(m8["type"], "conversation.item.create");
            assert_eq!(m8["item"]["call_id"], "c2");

            // Server sends tool call, transcript delta, response.done, then closes.
            ws.send(WsMessage::Text(
                json!({
                    "type": "response.function_call_arguments.done",
                    "call_id": "c1",
                    "name": "say",
                    "arguments": "{\"text\":\"done\"}"
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
            ws.send(WsMessage::Text(
                json!({
                    "type": "response.output_text.delta",
                    "delta": "All set."
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
            ws.send(WsMessage::Text(
                json!({
                    "type": "response.done",
                    "response": {
                        "status": "completed",
                        "usage": {
                            "input_token_details": { "audio_tokens": 50, "image_tokens": 80 },
                            "output_token_details": { "text_tokens": 10, "audio_tokens": 20 }
                        }
                    }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
            let _ = ws.close(None).await;
        });

        let base = format!("http://{addr}/api-ws/v1");
        let mut backend = create(None, "sk-dash-loopback", Some(&base), true, Some(300)).unwrap();
        let tools = vec![RealtimeToolSpec::new(
            "say",
            "Display text",
            json!({ "type": "object", "properties": { "text": { "type": "string" } } }),
        )];
        backend.connect("You are helpful.", &tools).await.unwrap();

        // Send 10 ms of 24 kHz audio (480 bytes -> 320 bytes at 16 kHz).
        backend.send_audio(&[0u8; 480], 24_000).await.unwrap();
        assert!(backend.has_sent_audio());

        // Send a frame (even with crop metadata, Qwen sends raw bytes and returns true).
        let frame = RealtimeFrame::jpeg(vec![0xff, 0xd8, 0xff], 640, 360)
            .with_crop(json!([0, 0, 100, 100]));
        assert!(backend.send_frame(&frame, "ignored note").await.unwrap());
        assert_eq!(backend.frames_sent(), 1);
        assert!(!backend.prefers_crops());

        backend.send_text("what is on screen?").await.unwrap();
        backend
            .send_tool_result("c1", "say", &json!({ "ok": true }))
            .await
            .unwrap();
        backend
            .send_tool_result("c2", "say", &json!({ "cancelled": true }))
            .await
            .unwrap();

        let mut reader = backend.take_event_reader().unwrap();
        assert_eq!(
            reader.next_events().await,
            Some(vec![LiveEvent::ToolCall {
                call_id: "c1".into(),
                name: "say".into(),
                args: json!({ "text": "done" }),
            }])
        );
        assert_eq!(
            reader.next_events().await,
            Some(vec![LiveEvent::TranscriptOut {
                text: "All set.".into(),
            }])
        );
        assert_eq!(
            reader.next_events().await,
            Some(vec![
                LiveEvent::Usage(LiveUsage {
                    in_text: 0,
                    in_audio: 50,
                    in_image: 80,
                    out_text: 10,
                    out_audio: 20,
                }),
                LiveEvent::TurnComplete,
            ])
        );
        assert_eq!(
            reader.next_events().await,
            Some(vec![
                LiveEvent::Error {
                    text: "closed (1000)".into(),
                },
                LiveEvent::Closed,
            ])
        );
        assert_eq!(reader.next_events().await, None);

        backend.close().await;
        server.await.unwrap();
    }
}
