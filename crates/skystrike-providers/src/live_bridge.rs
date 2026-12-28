//! Unified real-time bidirectional voice + vision WebSocket bridge.
//!
//! Wires [`crate::ff_live_gemini`] (`BidiGenerateContent`) and [`crate::ff_live_openai`]
//! (OpenAI Realtime) into one non-blocking streaming facade ([`LiveBridgeHandle`] /
//! [`LiveVoiceVisionBridge`]) for low-latency (`~0.8–1.3 s`) live sessions when a
//! Google AI Studio or OpenAI API key is configured.

use std::fmt;
use std::sync::{
    Arc, Mutex as StdMutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Map, Value, json};
use tokio::sync::{Notify, mpsc};
use tokio_tungstenite::tungstenite::{
    Message as WsMessage,
    client::IntoClientRequest,
    http::{HeaderName, HeaderValue},
    protocol::WebSocketConfig,
};

use crate::{
    ProviderError,
    ff_live_gemini::{
        self, DEFAULT_AUDIO_SAMPLE_RATE as GEMINI_AUDIO_RATE_HZ,
        DEFAULT_BASE_URL as GEMINI_DEFAULT_BASE_URL,
        DEFAULT_MEDIA_RESOLUTION as GEMINI_DEFAULT_MEDIA_RESOLUTION,
        DEFAULT_SILENCE_MS as GEMINI_DEFAULT_SILENCE_MS, ERROR_TEXT_LIMIT,
        LiveEvent as GeminiLiveEvent, LiveEventParser, LiveSessionConfig, LiveSessionState,
        MAX_VIDEO_FPS, MediaFrame,
    },
    ff_live_openai::{
        self, AUDIO_RATE_HZ as OPENAI_AUDIO_RATE_HZ, DEFAULT_BASE_URL as OPENAI_DEFAULT_BASE_URL,
        DEFAULT_FUNCTION_CALL_EVENT, DEFAULT_KEEP_IMAGES,
        DEFAULT_SILENCE_MS as OPENAI_DEFAULT_SILENCE_MS, DEFAULT_TRANSCRIBE_MODEL,
        ImageContextBudget, LiveEvent as OpenAiLiveEvent, MAX_WS_MESSAGE_BYTES, PlaybackMatch,
        RealtimeFrame,
    },
    router::ProviderRoute,
};

/// Default Google Gemini Live native-audio/vision model resolved when a non-live
/// Google model ID is active.
pub const DEFAULT_GEMINI_LIVE_MODEL: &str = "gemini-2.5-flash-native-audio-preview-12-2025";

/// Default OpenAI Realtime model resolved when a non-realtime OpenAI model ID is active.
pub const DEFAULT_OPENAI_REALTIME_MODEL: &str = "gpt-realtime";

/// Input microphone sample rate accepted by [`LiveBridgeHandle::send_mic_pcm16`].
pub const MIC_INPUT_SAMPLE_RATE_HZ: u32 = GEMINI_AUDIO_RATE_HZ;

/// Minimum interval between outbound screen frames (`<= 1 fps`).
pub const MIN_VIDEO_FRAME_INTERVAL: Duration = Duration::from_secs(1);

const WS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(15);
const GEMINI_SETUP_TIMEOUT: Duration = Duration::from_secs(15);
const AUDIO_QUEUE_CAPACITY: usize = 128;
const REDACTED: &str = "[redacted]";

/// Bidirectional WebSocket transport powering a live voice + vision session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LiveTransportKind {
    GeminiLive,
    OpenAiRealtime,
}

impl LiveTransportKind {
    /// Human-readable transport name for status pills and diagnostics.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::GeminiLive => "Gemini Live",
            Self::OpenAiRealtime => "OpenAI Realtime",
        }
    }

    /// Default live streaming model used when the configured model is not a live model.
    pub const fn default_model(self) -> &'static str {
        match self {
            Self::GeminiLive => DEFAULT_GEMINI_LIVE_MODEL,
            Self::OpenAiRealtime => DEFAULT_OPENAI_REALTIME_MODEL,
        }
    }
}

impl fmt::Display for LiveTransportKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name())
    }
}

/// Detects whether a provider route + API key supports direct bidirectional live streaming.
///
/// - Returns `Some(LiveTransportKind::GeminiLive)` when `route == ProviderRoute::Google` and
///   `has_api_key` is `true` (for `gemini-*-live*`, native-audio live models, or any Google AI
///   Studio model when Live mode is requested; non-live model IDs resolve via [`resolve_live_model`]).
/// - Returns `Some(LiveTransportKind::OpenAiRealtime)` when `route == ProviderRoute::OpenAi` and
///   `has_api_key` is `true` (non-realtime OpenAI model IDs resolve to `"gpt-realtime"`).
/// - Returns `None` for all other routes (e.g. Antigravity CLI, Ollama) or when `has_api_key` is `false`.
pub fn detect_live_transport(
    route: ProviderRoute,
    model_id: &str,
    has_api_key: bool,
) -> Option<LiveTransportKind> {
    if !has_api_key {
        return None;
    }
    let _ = model_id;
    match route {
        ProviderRoute::Google => Some(LiveTransportKind::GeminiLive),
        ProviderRoute::OpenAi => Some(LiveTransportKind::OpenAiRealtime),
        _ => None,
    }
}

/// Resolves a user-selected model ID to a valid bidirectional live model for `transport`.
///
/// Preserves already-live Gemini models (e.g. `"gemini-3.8-live"`, `"gemini-4-live"`,
/// `"gemini-2.5-flash-native-audio-preview-12-2025"`) and OpenAI Realtime models (e.g.
/// `"gpt-realtime"`, `"gpt-realtime-2.1"`), stripping any leading `"models/"` prefix, and
/// falls back to the transport's default live model otherwise.
pub fn resolve_live_model(transport: LiveTransportKind, model_id: &str) -> String {
    let trimmed = model_id.trim();
    let cleaned = trimmed.strip_prefix("models/").unwrap_or(trimmed).trim();
    if cleaned.is_empty() {
        return transport.default_model().to_string();
    }
    let lower = cleaned.to_ascii_lowercase();
    match transport {
        LiveTransportKind::GeminiLive => {
            if lower.contains("gemini")
                && (lower.contains("live") || lower.contains("native-audio"))
            {
                cleaned.to_string()
            } else {
                DEFAULT_GEMINI_LIVE_MODEL.to_string()
            }
        }
        LiveTransportKind::OpenAiRealtime => {
            if lower.contains("realtime") {
                cleaned.to_string()
            } else {
                DEFAULT_OPENAI_REALTIME_MODEL.to_string()
            }
        }
    }
}

/// Configuration for starting a bidirectional live voice + vision WebSocket bridge.
#[derive(Clone)]
pub struct LiveBridgeConfig {
    pub transport: LiveTransportKind,
    pub api_key: String,
    pub model: String,
    pub base_url: Option<String>,
    pub system_instruction: String,
    pub voice_name: Option<String>,
}

impl fmt::Debug for LiveBridgeConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let key_mask = if self.api_key.trim().is_empty() {
            "[empty]"
        } else {
            REDACTED
        };
        f.debug_struct("LiveBridgeConfig")
            .field("transport", &self.transport)
            .field("api_key", &key_mask)
            .field("model", &self.model)
            .field("base_url", &self.base_url)
            .field("system_instruction_len", &self.system_instruction.len())
            .field("voice_name", &self.voice_name)
            .finish()
    }
}

/// Real-time streaming events emitted by a running live WebSocket session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiveBridgeEvent {
    Connected {
        transport: LiveTransportKind,
        model: String,
    },
    InputTranscript(String),
    TextDelta(String),
    AudioOutPcm24k(Vec<i16>),
    Interrupted,
    TurnComplete {
        latency_ms: u32,
    },
    Error(String),
    Disconnected,
}

/// Type alias exposing the bridge handle under its facade name.
pub type LiveVoiceVisionBridge = LiveBridgeHandle;

#[derive(Debug)]
enum ControlCommand {
    SendText(String),
    Interrupt,
    Close,
}

#[derive(Debug)]
struct PendingVideoFrame {
    jpeg: Vec<u8>,
    width: u32,
    height: u32,
}

/// Non-blocking handle to an active bidirectional voice + vision WebSocket session.
///
/// Shuts down the background WebSocket cleanly when [`Self::close`] is called or when
/// the handle is dropped.
pub struct LiveBridgeHandle {
    transport: LiveTransportKind,
    model: String,
    ctrl_tx: mpsc::UnboundedSender<ControlCommand>,
    audio_tx: mpsc::Sender<Vec<u8>>,
    latest_frame: Arc<StdMutex<Option<PendingVideoFrame>>>,
    frame_notify: Arc<Notify>,
    shutdown_notify: Arc<Notify>,
    connected: Arc<AtomicBool>,
    closed: Arc<AtomicBool>,
}

impl fmt::Debug for LiveBridgeHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveBridgeHandle")
            .field("transport", &self.transport)
            .field("model", &self.model)
            .field("connected", &self.is_connected())
            .field("closed", &self.closed.load(Ordering::Acquire))
            .finish()
    }
}

impl LiveBridgeHandle {
    /// Convenience facade constructor delegating to [`start_live_bridge`].
    pub fn start(cfg: LiveBridgeConfig) -> (Self, mpsc::UnboundedReceiver<LiveBridgeEvent>) {
        start_live_bridge(cfg)
    }

    /// Returns the transport backing this handle.
    pub fn transport(&self) -> LiveTransportKind {
        self.transport
    }

    /// Returns the resolved live model ID used for this session.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Streams a mono 16 kHz PCM16 microphone chunk to the live WebSocket without blocking.
    ///
    /// Returns `false` if the bridge has closed or the audio queue is saturated under backpressure.
    pub fn send_mic_pcm16(&self, samples_16k: &[i16]) -> bool {
        if self.closed.load(Ordering::Acquire) || self.ctrl_tx.is_closed() {
            return false;
        }
        if samples_16k.is_empty() {
            return true;
        }
        let bytes = pcm16_samples_to_le_bytes(samples_16k);
        self.audio_tx.try_send(bytes).is_ok()
    }

    /// Queues the latest JPEG screen frame for transmission at `<= 1 fps` without blocking.
    ///
    /// Newer frames replace any unsent buffered frame so the model always sees the freshest screen.
    /// Returns `false` if the bridge has closed or `jpeg` is empty.
    pub fn send_screen_jpeg(&self, jpeg: Vec<u8>, width: u32, height: u32) -> bool {
        if self.closed.load(Ordering::Acquire) || self.ctrl_tx.is_closed() || jpeg.is_empty() {
            return false;
        }
        {
            let mut slot = self.latest_frame.lock().unwrap_or_else(|e| e.into_inner());
            *slot = Some(PendingVideoFrame {
                jpeg,
                width,
                height,
            });
        }
        self.frame_notify.notify_one();
        true
    }

    /// Sends a user text turn over the live WebSocket without blocking.
    ///
    /// Returns `false` if the bridge has closed or `text` is empty/whitespace.
    pub fn send_text(&self, text: String) -> bool {
        if self.closed.load(Ordering::Acquire) || text.trim().is_empty() {
            return false;
        }
        self.ctrl_tx.send(ControlCommand::SendText(text)).is_ok()
    }

    /// Signals immediate barge-in interruption to cancel any active model reply.
    pub fn interrupt(&self) {
        if !self.closed.load(Ordering::Acquire) {
            let _ = self.ctrl_tx.send(ControlCommand::Interrupt);
        }
    }

    /// Requests a graceful WebSocket shutdown without blocking. Idempotent.
    pub fn close(&self) {
        self.connected.store(false, Ordering::Release);
        if !self.closed.swap(true, Ordering::AcqRel) {
            let _ = self.ctrl_tx.send(ControlCommand::Close);
            self.shutdown_notify.notify_waiters();
        }
    }

    /// Returns `true` while the WebSocket handshake/setup is complete and the session is live.
    pub fn is_connected(&self) -> bool {
        self.connected.load(Ordering::Acquire)
    }
}

impl Drop for LiveBridgeHandle {
    fn drop(&mut self) {
        self.close();
    }
}

/// Converts mono PCM16 samples into little-endian raw bytes.
pub fn pcm16_samples_to_le_bytes(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len().saturating_mul(2));
    for &sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

/// Converts little-endian mono PCM16 bytes into `i16` samples, ignoring any trailing odd byte.
pub fn pcm16_le_bytes_to_samples(bytes: &[u8]) -> Vec<i16> {
    let chunks = bytes.as_chunks::<2>().0;
    let mut out = Vec::with_capacity(chunks.len());
    for &[lo, hi] in chunks {
        out.push(i16::from_le_bytes([lo, hi]));
    }
    out
}

/// Decodes a base64-encoded little-endian PCM16 audio chunk into `i16` samples.
pub fn decode_base64_pcm16_audio(b64: &str) -> Result<Vec<i16>, ProviderError> {
    let raw = BASE64_STANDARD
        .decode(b64.trim())
        .map_err(|e| ProviderError::Transport(format!("invalid base64 audio payload: {e}")))?;
    Ok(pcm16_le_bytes_to_samples(&raw))
}

/// Scrubs API keys, bearer tokens, query key parameters, and known provider key prefixes
/// from any error or diagnostic string before emitting it to callers or UI surfaces.
pub fn redact_live_error(text: &str, api_key: &str) -> String {
    let mut out = ff_live_gemini::redact_key_text(text, api_key);
    let trimmed_key = api_key.trim();
    if trimmed_key.len() >= 4 {
        out = replace_ascii_case_insensitive(&out, trimmed_key, REDACTED);
    }
    out = scrub_bearer_tokens(&out);
    out = scrub_query_keys(&out);
    out.chars().take(ERROR_TEXT_LIMIT).collect()
}

fn replace_ascii_case_insensitive(haystack: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() {
        return haystack.to_string();
    }
    let hay_lower = haystack.to_ascii_lowercase();
    let needle_lower = needle.to_ascii_lowercase();
    let mut out = String::with_capacity(haystack.len());
    let mut last = 0;
    while let Some(rel) = hay_lower[last..].find(&needle_lower) {
        let start = last + rel;
        out.push_str(&haystack[last..start]);
        out.push_str(replacement);
        last = start + needle_lower.len();
    }
    out.push_str(&haystack[last..]);
    out
}

fn scrub_bearer_tokens(input: &str) -> String {
    let mut out = input.to_string();
    let mut search_from = 0;
    while let Some(rel) = out[search_from..].to_ascii_lowercase().find("bearer ") {
        let start = search_from + rel;
        let token_start = start + "bearer ".len();
        let token_end = out[token_start..]
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | ')' | '}' | ';'))
            .map_or(out.len(), |idx| token_start + idx);
        if token_end > token_start && &out[token_start..token_end] != REDACTED {
            out.replace_range(token_start..token_end, REDACTED);
            search_from = token_start + REDACTED.len();
        } else {
            search_from = token_start;
        }
    }
    out
}

fn scrub_query_keys(input: &str) -> String {
    let mut out = input.to_string();
    for marker in ["?key=", "&key=", "?api_key=", "&api_key="] {
        let mut search_from = 0;
        while let Some(rel) = out[search_from..].to_ascii_lowercase().find(marker) {
            let val_start = search_from + rel + marker.len();
            let val_end = out[val_start..]
                .find(|c: char| {
                    c.is_whitespace() || matches!(c, '&' | '#' | '"' | '\'' | ',' | ')' | '}')
                })
                .map_or(out.len(), |idx| val_start + idx);
            if val_end > val_start && &out[val_start..val_end] != REDACTED {
                out.replace_range(val_start..val_end, REDACTED);
                search_from = val_start + REDACTED.len();
            } else {
                search_from = val_start;
            }
        }
    }
    out
}

/// Starts a background bidirectional live voice + vision WebSocket session.
///
/// Spawns a Tokio task connecting to either Google Gemini Live (`BidiGenerateContent`) or
/// OpenAI Realtime, returning a non-blocking [`LiveBridgeHandle`] and an unbounded event stream.
/// Never panics even if called without an active Tokio runtime or with an empty API key.
pub fn start_live_bridge(
    cfg: LiveBridgeConfig,
) -> (LiveBridgeHandle, mpsc::UnboundedReceiver<LiveBridgeEvent>) {
    let resolved_model = resolve_live_model(cfg.transport, &cfg.model);
    let (event_tx, event_rx) = mpsc::unbounded_channel();
    let (ctrl_tx, ctrl_rx) = mpsc::unbounded_channel();
    let (audio_tx, audio_rx) = mpsc::channel(AUDIO_QUEUE_CAPACITY);

    let latest_frame = Arc::new(StdMutex::new(None));
    let frame_notify = Arc::new(Notify::new());
    let shutdown_notify = Arc::new(Notify::new());
    let connected = Arc::new(AtomicBool::new(false));
    let closed = Arc::new(AtomicBool::new(false));

    let handle = LiveBridgeHandle {
        transport: cfg.transport,
        model: resolved_model.clone(),
        ctrl_tx,
        audio_tx,
        latest_frame: Arc::clone(&latest_frame),
        frame_notify: Arc::clone(&frame_notify),
        shutdown_notify: Arc::clone(&shutdown_notify),
        connected: Arc::clone(&connected),
        closed: Arc::clone(&closed),
    };

    if let Ok(rt) = tokio::runtime::Handle::try_current() {
        let ctx = WorkerContext {
            cfg,
            resolved_model,
            event_tx,
            ctrl_rx,
            audio_rx,
            latest_frame,
            frame_notify,
            shutdown_notify,
            connected,
            closed,
        };
        rt.spawn(run_bridge_worker(ctx));
    } else {
        closed.store(true, Ordering::Release);
        let _ = event_tx.send(LiveBridgeEvent::Error(
            "No active Tokio runtime available for live WebSocket bridge".to_string(),
        ));
        let _ = event_tx.send(LiveBridgeEvent::Disconnected);
    }

    (handle, event_rx)
}

struct WorkerContext {
    cfg: LiveBridgeConfig,
    resolved_model: String,
    event_tx: mpsc::UnboundedSender<LiveBridgeEvent>,
    ctrl_rx: mpsc::UnboundedReceiver<ControlCommand>,
    audio_rx: mpsc::Receiver<Vec<u8>>,
    latest_frame: Arc<StdMutex<Option<PendingVideoFrame>>>,
    frame_notify: Arc<Notify>,
    shutdown_notify: Arc<Notify>,
    connected: Arc<AtomicBool>,
    closed: Arc<AtomicBool>,
}

struct DisconnectGuard {
    connected: Arc<AtomicBool>,
    closed: Arc<AtomicBool>,
    event_tx: mpsc::UnboundedSender<LiveBridgeEvent>,
}

impl Drop for DisconnectGuard {
    fn drop(&mut self) {
        self.connected.store(false, Ordering::Release);
        self.closed.store(true, Ordering::Release);
        let _ = self.event_tx.send(LiveBridgeEvent::Disconnected);
    }
}

#[derive(Debug, Clone)]
struct FrameRateLimiter {
    min_interval: Duration,
    last_sent: Option<Instant>,
}

impl FrameRateLimiter {
    fn new(min_interval: Duration) -> Self {
        Self {
            min_interval,
            last_sent: None,
        }
    }

    fn can_send(&self, now: Instant) -> bool {
        match self.last_sent {
            None => true,
            Some(last) => now.saturating_duration_since(last) >= self.min_interval,
        }
    }

    fn mark_sent(&mut self, now: Instant) {
        self.last_sent = Some(now);
    }

    fn next_allowed_at(&self) -> Option<Instant> {
        self.last_sent.map(|last| last + self.min_interval)
    }
}

#[derive(Default)]
struct TurnTracker {
    pending_input: String,
    turn_started_at: Option<Instant>,
}

impl TurnTracker {
    fn on_input_piece(
        &mut self,
        text: &str,
        is_final: bool,
        event_tx: &mpsc::UnboundedSender<LiveBridgeEvent>,
    ) {
        if is_final {
            self.pending_input.clear();
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                self.turn_started_at.get_or_insert_with(Instant::now);
                let _ = event_tx.send(LiveBridgeEvent::InputTranscript(trimmed.to_string()));
            }
        } else if !text.is_empty() {
            self.pending_input.push_str(text);
        }
    }

    fn flush_pending_input(&mut self, event_tx: &mpsc::UnboundedSender<LiveBridgeEvent>) {
        if self.pending_input.is_empty() {
            return;
        }
        let raw = std::mem::take(&mut self.pending_input);
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let _ = event_tx.send(LiveBridgeEvent::InputTranscript(trimmed.to_string()));
        }
    }

    fn on_activity(&mut self, active: bool) {
        if active {
            self.pending_input.clear();
            self.turn_started_at = None;
        } else {
            self.turn_started_at = Some(Instant::now());
        }
    }

    fn on_user_text(&mut self) {
        self.pending_input.clear();
        self.turn_started_at = Some(Instant::now());
    }

    fn on_text_delta(&mut self, text: String, event_tx: &mpsc::UnboundedSender<LiveBridgeEvent>) {
        if text.is_empty() {
            return;
        }
        self.flush_pending_input(event_tx);
        self.turn_started_at.get_or_insert_with(Instant::now);
        let _ = event_tx.send(LiveBridgeEvent::TextDelta(text));
    }

    fn on_audio_bytes(&mut self, bytes: &[u8], event_tx: &mpsc::UnboundedSender<LiveBridgeEvent>) {
        let samples = pcm16_le_bytes_to_samples(bytes);
        if samples.is_empty() {
            return;
        }
        self.flush_pending_input(event_tx);
        self.turn_started_at.get_or_insert_with(Instant::now);
        let _ = event_tx.send(LiveBridgeEvent::AudioOutPcm24k(samples));
    }

    fn on_interrupted(&mut self, event_tx: &mpsc::UnboundedSender<LiveBridgeEvent>) {
        self.turn_started_at = None;
        let _ = event_tx.send(LiveBridgeEvent::Interrupted);
    }

    fn on_turn_complete(&mut self, event_tx: &mpsc::UnboundedSender<LiveBridgeEvent>) {
        self.flush_pending_input(event_tx);
        let latency_ms = self.turn_started_at.take().map_or(0, |started| {
            started.elapsed().as_millis().min(u32::MAX as u128) as u32
        });
        let _ = event_tx.send(LiveBridgeEvent::TurnComplete { latency_ms });
    }
}

fn live_ws_config() -> WebSocketConfig {
    let mut cfg = WebSocketConfig::default();
    cfg.max_message_size = Some(MAX_WS_MESSAGE_BYTES);
    cfg.max_frame_size = Some(MAX_WS_MESSAGE_BYTES);
    cfg
}

fn validate_live_ws_url(ws_url: &str) -> Result<(), ProviderError> {
    let parsed = reqwest::Url::parse(ws_url)
        .map_err(|_| ProviderError::Config("Invalid live WebSocket URL".to_string()))?;
    let is_loopback = matches!(parsed.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
    let scheme_ok = parsed.scheme() == "wss" || (parsed.scheme() == "ws" && is_loopback);
    if !parsed.has_host()
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.fragment().is_some()
        || !scheme_ok
    {
        return Err(ProviderError::Config(
            "Live WebSocket transport requires WSS or a loopback test endpoint".to_string(),
        ));
    }
    Ok(())
}

/// Builds the Gemini Live `setup` payload via [`ff_live_gemini::build_setup_message`],
/// optionally attaching `speechConfig.voiceConfig.prebuiltVoiceConfig.voiceName`.
fn build_gemini_setup_payload(
    model: &str,
    system_instruction: &str,
    voice_name: Option<&str>,
) -> Value {
    let mut live_cfg = LiveSessionConfig::for_live_backend(
        Some(GEMINI_DEFAULT_SILENCE_MS),
        false,
        None,
        Some(GEMINI_DEFAULT_MEDIA_RESOLUTION.to_string()),
    );
    live_cfg.response_modalities = vec!["AUDIO".to_string()];
    live_cfg.output_audio_transcription = true;
    live_cfg.input_audio_transcription = true;
    live_cfg.max_fps = MAX_VIDEO_FPS;

    let mut payload =
        ff_live_gemini::build_setup_message(model, &live_cfg, system_instruction, &[], None, None);

    if let Some(voice) = voice_name.map(str::trim).filter(|s| !s.is_empty())
        && let Some(gen_cfg) = payload
            .get_mut("setup")
            .and_then(|s| s.get_mut("generationConfig"))
            .and_then(Value::as_object_mut)
    {
        gen_cfg.insert(
            "speechConfig".to_string(),
            json!({
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": voice
                    }
                }
            }),
        );
    }

    payload
}

/// Builds the OpenAI Realtime `session.update` payload for bidirectional voice + vision.
fn build_openai_session_update(system_instruction: &str, voice_name: Option<&str>) -> Value {
    let mut audio_in = Map::new();
    audio_in.insert(
        "format".to_string(),
        json!({ "type": "audio/pcm", "rate": OPENAI_AUDIO_RATE_HZ }),
    );
    audio_in.insert(
        "turn_detection".to_string(),
        json!({
            "type": "server_vad",
            "silence_duration_ms": OPENAI_DEFAULT_SILENCE_MS,
            "create_response": true,
            "interrupt_response": true,
        }),
    );
    audio_in.insert(
        "noise_reduction".to_string(),
        json!({ "type": "far_field" }),
    );
    audio_in.insert(
        "transcription".to_string(),
        json!({ "model": DEFAULT_TRANSCRIBE_MODEL }),
    );

    let mut audio_out = Map::new();
    audio_out.insert(
        "format".to_string(),
        json!({ "type": "audio/pcm", "rate": OPENAI_AUDIO_RATE_HZ }),
    );
    if let Some(voice) = voice_name.map(str::trim).filter(|s| !s.is_empty()) {
        audio_out.insert("voice".to_string(), json!(voice));
    }

    json!({
        "type": "session.update",
        "session": {
            "type": "realtime",
            "instructions": system_instruction,
            "output_modalities": ["audio"],
            "audio": {
                "input": Value::Object(audio_in),
                "output": Value::Object(audio_out),
            },
        }
    })
}

async fn run_bridge_worker(ctx: WorkerContext) {
    let _guard = DisconnectGuard {
        connected: Arc::clone(&ctx.connected),
        closed: Arc::clone(&ctx.closed),
        event_tx: ctx.event_tx.clone(),
    };

    if ctx.closed.load(Ordering::Acquire) {
        return;
    }

    if ctx.cfg.api_key.trim().is_empty() {
        let _ = ctx.event_tx.send(LiveBridgeEvent::Error(format!(
            "{} requires a non-empty API key",
            ctx.cfg.transport.display_name()
        )));
        return;
    }

    skyproto::transport::ensure_crypto_provider();

    let api_key = ctx.cfg.api_key.clone();
    let event_tx = ctx.event_tx.clone();
    let res = match ctx.cfg.transport {
        LiveTransportKind::GeminiLive => run_gemini_session(ctx).await,
        LiveTransportKind::OpenAiRealtime => run_openai_session(ctx).await,
    };

    if let Err(err) = res {
        let _ = event_tx.send(LiveBridgeEvent::Error(redact_live_error(
            &err.to_string(),
            &api_key,
        )));
    }
}

async fn send_json_ws<S>(ws_tx: &mut S, payload: &Value, api_key: &str) -> Result<(), ProviderError>
where
    S: futures_util::Sink<WsMessage, Error = tokio_tungstenite::tungstenite::Error> + Unpin,
{
    let serialized = serde_json::to_string(payload)
        .map_err(|e| ProviderError::Transport(format!("failed to serialize live payload: {e}")))?;
    ws_tx
        .send(WsMessage::Text(serialized.into()))
        .await
        .map_err(|e| ProviderError::Transport(redact_live_error(&e.to_string(), api_key)))
}

async fn run_gemini_session(mut ctx: WorkerContext) -> Result<(), ProviderError> {
    let base_url = ctx
        .cfg
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(GEMINI_DEFAULT_BASE_URL);
    let ws_url = ff_live_gemini::build_ws_url(base_url);
    validate_live_ws_url(&ws_url)?;

    let mut request = ws_url
        .into_client_request()
        .map_err(|e| ProviderError::Config(redact_live_error(&e.to_string(), &ctx.cfg.api_key)))?;
    let mut header_value = HeaderValue::from_str(ctx.cfg.api_key.trim())
        .map_err(|_| ProviderError::Config("Invalid Gemini API key header".to_string()))?;
    header_value.set_sensitive(true);
    request
        .headers_mut()
        .insert(HeaderName::from_static("x-goog-api-key"), header_value);

    let ws = tokio::select! {
        biased;
        _ = ctx.shutdown_notify.notified() => return Ok(()),
        conn = tokio::time::timeout(
            WS_HANDSHAKE_TIMEOUT,
            tokio_tungstenite::connect_async_with_config(request, Some(live_ws_config()), true),
        ) => {
            let conn = conn.map_err(|_| {
                ProviderError::Transport("Gemini Live WebSocket handshake timed out".to_string())
            })?;
            let (ws, _) = conn.map_err(|e| {
                ProviderError::Transport(redact_live_error(&e.to_string(), &ctx.cfg.api_key))
            })?;
            ws
        }
    };

    let (mut ws_tx, mut ws_rx) = ws.split();
    let setup_payload = build_gemini_setup_payload(
        &ctx.resolved_model,
        &ctx.cfg.system_instruction,
        ctx.cfg.voice_name.as_deref(),
    );
    send_json_ws(&mut ws_tx, &setup_payload, &ctx.cfg.api_key).await?;

    let epoch = Instant::now();
    let mut session_state = LiveSessionState::default();
    let setup_deadline = tokio::time::Instant::now() + GEMINI_SETUP_TIMEOUT;

    loop {
        if ctx.closed.load(Ordering::Acquire) {
            let _ = ws_tx.send(WsMessage::Close(None)).await;
            return Ok(());
        }
        let next_msg = tokio::select! {
            biased;
            _ = ctx.shutdown_notify.notified() => {
                let _ = ws_tx.send(WsMessage::Close(None)).await;
                return Ok(());
            }
            _ = tokio::time::sleep_until(setup_deadline) => {
                let _ = ws_tx.send(WsMessage::Close(None)).await;
                return Err(ProviderError::Transport(
                    "Gemini Live setupComplete timed out".to_string(),
                ));
            }
            item = ws_rx.next() => item,
        };

        let Some(item) = next_msg else {
            return Err(ProviderError::Transport(
                "Gemini Live WebSocket closed during setup".to_string(),
            ));
        };
        let msg = item.map_err(|e| {
            ProviderError::Transport(redact_live_error(&e.to_string(), &ctx.cfg.api_key))
        })?;
        match msg {
            WsMessage::Text(txt) => {
                let val = ff_live_gemini::decode_ws_text(txt.as_str())?;
                session_state.apply_control_fields(&val, epoch.elapsed().as_secs_f64());
                if let Some(err) = val.get("error") {
                    return Err(ProviderError::Transport(format!(
                        "Gemini Live setup error: {}",
                        ff_live_gemini::stream_error_text(err, &ctx.cfg.api_key)
                    )));
                }
                if val.get("setupComplete").is_some() || val.get("setup_complete").is_some() {
                    break;
                }
            }
            WsMessage::Binary(bin) => {
                let val = ff_live_gemini::decode_ws_message(&bin)?;
                session_state.apply_control_fields(&val, epoch.elapsed().as_secs_f64());
                if let Some(err) = val.get("error") {
                    return Err(ProviderError::Transport(format!(
                        "Gemini Live setup error: {}",
                        ff_live_gemini::stream_error_text(err, &ctx.cfg.api_key)
                    )));
                }
                if val.get("setupComplete").is_some() || val.get("setup_complete").is_some() {
                    break;
                }
            }
            WsMessage::Ping(payload) => {
                let _ = ws_tx.send(WsMessage::Pong(payload)).await;
            }
            WsMessage::Pong(_) | WsMessage::Frame(_) => {}
            WsMessage::Close(frame) => {
                let code = frame.map(|f| u16::from(f.code)).unwrap_or(1006);
                return Err(ProviderError::Transport(format!(
                    "Gemini Live WebSocket closed during setup (code={code})"
                )));
            }
        }
    }

    ctx.connected.store(true, Ordering::Release);
    let _ = ctx.event_tx.send(LiveBridgeEvent::Connected {
        transport: LiveTransportKind::GeminiLive,
        model: ctx.resolved_model.clone(),
    });

    let mut parser = LiveEventParser::new();
    let mut tracker = TurnTracker::default();
    let mut frame_limiter = FrameRateLimiter::new(MIN_VIDEO_FRAME_INTERVAL);

    loop {
        if ctx.closed.load(Ordering::Acquire) {
            let _ = ws_tx.send(WsMessage::Close(None)).await;
            break;
        }

        let has_pending_frame = ctx
            .latest_frame
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some();

        if has_pending_frame && frame_limiter.can_send(Instant::now()) {
            let pending = ctx
                .latest_frame
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            if let Some(frame) = pending {
                frame_limiter.mark_sent(Instant::now());
                let media = MediaFrame::jpeg(frame.jpeg).with_dimensions(frame.width, frame.height);
                let payload = ff_live_gemini::build_video_input_message(&media);
                send_json_ws(&mut ws_tx, &payload, &ctx.cfg.api_key).await?;
            }
            continue;
        }

        let frame_wait_deadline = if has_pending_frame {
            frame_limiter.next_allowed_at()
        } else {
            None
        };

        let sleep_fut = async {
            match frame_wait_deadline {
                Some(deadline) => {
                    tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)).await;
                }
                None => std::future::pending::<()>().await,
            }
        };

        tokio::select! {
            biased;
            _ = ctx.shutdown_notify.notified() => {
                let _ = ws_tx.send(WsMessage::Close(None)).await;
                break;
            }
            ctrl = ctx.ctrl_rx.recv() => {
                match ctrl {
                    Some(ControlCommand::SendText(text)) => {
                        let pending = ctx
                            .latest_frame
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take();
                        if let Some(frame) = pending {
                            frame_limiter.mark_sent(Instant::now());
                            let media = MediaFrame::jpeg(frame.jpeg)
                                .with_dimensions(frame.width, frame.height);
                            let payload = ff_live_gemini::build_video_input_message(&media);
                            send_json_ws(&mut ws_tx, &payload, &ctx.cfg.api_key).await?;
                        }
                        tracker.on_user_text();
                        let payload = ff_live_gemini::build_text_input_message(&text);
                        send_json_ws(&mut ws_tx, &payload, &ctx.cfg.api_key).await?;
                    }
                    Some(ControlCommand::Interrupt) => {
                        tracker.turn_started_at = None;
                        let payload = ff_live_gemini::build_cancel_message(false);
                        send_json_ws(&mut ws_tx, &payload, &ctx.cfg.api_key).await?;
                    }
                    Some(ControlCommand::Close) | None => {
                        let _ = ws_tx.send(WsMessage::Close(None)).await;
                        break;
                    }
                }
            }
            ws_item = ws_rx.next() => {
                match ws_item {
                    Some(Ok(WsMessage::Text(txt))) => {
                        if let Ok(val) = ff_live_gemini::decode_ws_text(txt.as_str()) {
                            session_state.apply_control_fields(&val, epoch.elapsed().as_secs_f64());
                            dispatch_gemini_events(
                                parser.parse_message(&val, &ctx.cfg.api_key),
                                &mut tracker,
                                &ctx.event_tx,
                                &ctx.cfg.api_key,
                            );
                        }
                    }
                    Some(Ok(WsMessage::Binary(bin))) => {
                        if let Ok(val) = ff_live_gemini::decode_ws_message(&bin) {
                            session_state.apply_control_fields(&val, epoch.elapsed().as_secs_f64());
                            dispatch_gemini_events(
                                parser.parse_message(&val, &ctx.cfg.api_key),
                                &mut tracker,
                                &ctx.event_tx,
                                &ctx.cfg.api_key,
                            );
                        }
                    }
                    Some(Ok(WsMessage::Ping(payload))) => {
                        let _ = ws_tx.send(WsMessage::Pong(payload)).await;
                    }
                    Some(Ok(WsMessage::Pong(_) | WsMessage::Frame(_))) => {}
                    Some(Ok(WsMessage::Close(frame))) => {
                        if !ctx.closed.load(Ordering::Acquire) {
                            let code = frame.as_ref().map(|f| u16::from(f.code)).unwrap_or(1000);
                            if code != 1000 && code != 1001 {
                                let reason = frame
                                    .as_ref()
                                    .map(|f| redact_live_error(f.reason.trim(), &ctx.cfg.api_key))
                                    .unwrap_or_default();
                                let detail = if reason.is_empty() {
                                    format!("Gemini Live WebSocket closed (code={code})")
                                } else {
                                    format!("Gemini Live WebSocket closed (code={code}: {reason})")
                                };
                                let _ = ctx.event_tx.send(LiveBridgeEvent::Error(detail));
                            }
                        }
                        break;
                    }
                    Some(Err(err)) => {
                        return Err(ProviderError::Transport(redact_live_error(
                            &err.to_string(),
                            &ctx.cfg.api_key,
                        )));
                    }
                    None => break,
                }
            }
            audio = ctx.audio_rx.recv() => {
                if let Some(pcm_bytes) = audio {
                    let payload =
                        ff_live_gemini::build_audio_input_message(&pcm_bytes, MIC_INPUT_SAMPLE_RATE_HZ);
                    send_json_ws(&mut ws_tx, &payload, &ctx.cfg.api_key).await?;
                }
            }
            _ = ctx.frame_notify.notified(), if !has_pending_frame => {}
            _ = sleep_fut, if frame_wait_deadline.is_some() => {}
        }
    }

    Ok(())
}

fn dispatch_gemini_events(
    events: Vec<GeminiLiveEvent>,
    tracker: &mut TurnTracker,
    event_tx: &mpsc::UnboundedSender<LiveBridgeEvent>,
    api_key: &str,
) {
    for ev in events {
        match ev {
            GeminiLiveEvent::TranscriptIn {
                text,
                final_utterance,
                ..
            } => tracker.on_input_piece(&text, final_utterance, event_tx),
            GeminiLiveEvent::TranscriptOut { text } => tracker.on_text_delta(text, event_tx),
            GeminiLiveEvent::AudioOut { data } => tracker.on_audio_bytes(&data, event_tx),
            GeminiLiveEvent::Interrupted => tracker.on_interrupted(event_tx),
            GeminiLiveEvent::Activity { active } => tracker.on_activity(active),
            GeminiLiveEvent::TurnComplete => tracker.on_turn_complete(event_tx),
            GeminiLiveEvent::Error { text } => {
                let _ = event_tx.send(LiveBridgeEvent::Error(redact_live_error(&text, api_key)));
            }
            GeminiLiveEvent::ToolCall { .. }
            | GeminiLiveEvent::ToolCancel { .. }
            | GeminiLiveEvent::Usage(_)
            | GeminiLiveEvent::Closed => {}
        }
    }
}

async fn run_openai_session(mut ctx: WorkerContext) -> Result<(), ProviderError> {
    let base_url = ctx
        .cfg
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(OPENAI_DEFAULT_BASE_URL);
    let ws_url = ff_live_openai::realtime_ws_url(base_url, &ctx.resolved_model)?;
    let request = ff_live_openai::build_ws_request(&ws_url, ctx.cfg.api_key.trim())?;

    let ws = tokio::select! {
        biased;
        _ = ctx.shutdown_notify.notified() => return Ok(()),
        conn = tokio::time::timeout(
            WS_HANDSHAKE_TIMEOUT,
            tokio_tungstenite::connect_async_with_config(request, Some(live_ws_config()), true),
        ) => {
            let conn = conn.map_err(|_| {
                ProviderError::Transport("OpenAI Realtime WebSocket handshake timed out".to_string())
            })?;
            let (ws, _) = conn.map_err(|e| {
                ProviderError::Transport(redact_live_error(&e.to_string(), &ctx.cfg.api_key))
            })?;
            ws
        }
    };

    let (mut ws_tx, mut ws_rx) = ws.split();
    let update =
        build_openai_session_update(&ctx.cfg.system_instruction, ctx.cfg.voice_name.as_deref());
    send_json_ws(&mut ws_tx, &update, &ctx.cfg.api_key).await?;

    ctx.connected.store(true, Ordering::Release);
    let _ = ctx.event_tx.send(LiveBridgeEvent::Connected {
        transport: LiveTransportKind::OpenAiRealtime,
        model: ctx.resolved_model.clone(),
    });

    let epoch = Instant::now();
    let mut playback = PlaybackMatch::new();
    let mut image_budget = ImageContextBudget::new(DEFAULT_KEEP_IMAGES);
    image_budget.reset_for_new_session();
    let mut tracker = TurnTracker::default();
    let mut frame_limiter = FrameRateLimiter::new(MIN_VIDEO_FRAME_INTERVAL);

    loop {
        if ctx.closed.load(Ordering::Acquire) {
            let _ = ws_tx.send(WsMessage::Close(None)).await;
            break;
        }

        let has_pending_frame = ctx
            .latest_frame
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some();

        if has_pending_frame && frame_limiter.can_send(Instant::now()) {
            let pending = ctx
                .latest_frame
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            if let Some(frame) = pending {
                frame_limiter.mark_sent(Instant::now());
                let rt_frame = RealtimeFrame::jpeg(frame.jpeg, frame.width, frame.height);
                if let Some(payloads) = image_budget.plan_frame(&rt_frame, "") {
                    for payload in payloads {
                        send_json_ws(&mut ws_tx, &payload, &ctx.cfg.api_key).await?;
                    }
                }
            }
            continue;
        }

        let frame_wait_deadline = if has_pending_frame {
            frame_limiter.next_allowed_at()
        } else {
            None
        };

        let sleep_fut = async {
            match frame_wait_deadline {
                Some(deadline) => {
                    tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)).await;
                }
                None => std::future::pending::<()>().await,
            }
        };

        tokio::select! {
            biased;
            _ = ctx.shutdown_notify.notified() => {
                let _ = ws_tx.send(WsMessage::Close(None)).await;
                break;
            }
            ctrl = ctx.ctrl_rx.recv() => {
                match ctrl {
                    Some(ControlCommand::SendText(text)) => {
                        let pending = ctx
                            .latest_frame
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take();
                        if let Some(frame) = pending {
                            frame_limiter.mark_sent(Instant::now());
                            let rt_frame =
                                RealtimeFrame::jpeg(frame.jpeg, frame.width, frame.height);
                            if let Some(payloads) = image_budget.plan_frame(&rt_frame, "") {
                                for payload in payloads {
                                    send_json_ws(&mut ws_tx, &payload, &ctx.cfg.api_key).await?;
                                }
                            }
                        }
                        tracker.on_user_text();
                        let create_item = json!({
                            "type": "conversation.item.create",
                            "item": {
                                "type": "message",
                                "role": "user",
                                "content": [{ "type": "input_text", "text": text }],
                            }
                        });
                        send_json_ws(&mut ws_tx, &create_item, &ctx.cfg.api_key).await?;
                        send_json_ws(&mut ws_tx, &json!({ "type": "response.create" }), &ctx.cfg.api_key)
                            .await?;
                    }
                    Some(ControlCommand::Interrupt) => {
                        playback.clear();
                        tracker.turn_started_at = None;
                        send_json_ws(&mut ws_tx, &json!({ "type": "response.cancel" }), &ctx.cfg.api_key)
                            .await?;
                    }
                    Some(ControlCommand::Close) | None => {
                        let _ = ws_tx.send(WsMessage::Close(None)).await;
                        break;
                    }
                }
            }
            ws_item = ws_rx.next() => {
                match ws_item {
                    Some(Ok(WsMessage::Text(txt))) => {
                        if let Ok(val) = serde_json::from_str::<Value>(txt.as_str()) {
                            let now_secs = epoch.elapsed().as_secs_f64();
                            let events = ff_live_openai::parse_server_event(
                                &val,
                                DEFAULT_FUNCTION_CALL_EVENT,
                                Some(&mut playback),
                                now_secs,
                            );
                            dispatch_openai_events(
                                events,
                                &mut tracker,
                                &ctx.event_tx,
                                &ctx.cfg.api_key,
                            );
                        }
                    }
                    Some(Ok(WsMessage::Binary(bin))) => {
                        if let Ok(val) = serde_json::from_slice::<Value>(&bin) {
                            let now_secs = epoch.elapsed().as_secs_f64();
                            let events = ff_live_openai::parse_server_event(
                                &val,
                                DEFAULT_FUNCTION_CALL_EVENT,
                                Some(&mut playback),
                                now_secs,
                            );
                            dispatch_openai_events(
                                events,
                                &mut tracker,
                                &ctx.event_tx,
                                &ctx.cfg.api_key,
                            );
                        }
                    }
                    Some(Ok(WsMessage::Ping(payload))) => {
                        let _ = ws_tx.send(WsMessage::Pong(payload)).await;
                    }
                    Some(Ok(WsMessage::Pong(_) | WsMessage::Frame(_))) => {}
                    Some(Ok(WsMessage::Close(frame))) => {
                        if !ctx.closed.load(Ordering::Acquire) {
                            let code = frame.as_ref().map(|f| u16::from(f.code)).unwrap_or(1000);
                            if code != 1000 && code != 1001 {
                                let reason = frame
                                    .as_ref()
                                    .map(|f| redact_live_error(f.reason.trim(), &ctx.cfg.api_key))
                                    .unwrap_or_default();
                                let detail = if reason.is_empty() {
                                    format!("OpenAI Realtime WebSocket closed (code={code})")
                                } else {
                                    format!("OpenAI Realtime WebSocket closed (code={code}: {reason})")
                                };
                                let _ = ctx.event_tx.send(LiveBridgeEvent::Error(detail));
                            }
                        }
                        break;
                    }
                    Some(Err(err)) => {
                        return Err(ProviderError::Transport(redact_live_error(
                            &err.to_string(),
                            &ctx.cfg.api_key,
                        )));
                    }
                    None => break,
                }
            }
            audio = ctx.audio_rx.recv() => {
                if let Some(pcm_16k_bytes) = audio {
                    let mut pcm_24k = ff_live_openai::resample_pcm16(
                        &pcm_16k_bytes,
                        MIC_INPUT_SAMPLE_RATE_HZ,
                        OPENAI_AUDIO_RATE_HZ,
                    );
                    let now_secs = epoch.elapsed().as_secs_f64();
                    pcm_24k = playback.filter(&pcm_24k, now_secs);
                    let payload = json!({
                        "type": "input_audio_buffer.append",
                        "audio": BASE64_STANDARD.encode(&pcm_24k),
                    });
                    send_json_ws(&mut ws_tx, &payload, &ctx.cfg.api_key).await?;
                }
            }
            _ = ctx.frame_notify.notified(), if !has_pending_frame => {}
            _ = sleep_fut, if frame_wait_deadline.is_some() => {}
        }
    }

    Ok(())
}

fn dispatch_openai_events(
    events: Vec<OpenAiLiveEvent>,
    tracker: &mut TurnTracker,
    event_tx: &mpsc::UnboundedSender<LiveBridgeEvent>,
    api_key: &str,
) {
    for ev in events {
        match ev {
            OpenAiLiveEvent::TranscriptIn {
                text,
                final_transcript,
                ..
            } => tracker.on_input_piece(&text, final_transcript, event_tx),
            OpenAiLiveEvent::TranscriptOut { text } => tracker.on_text_delta(text, event_tx),
            OpenAiLiveEvent::AudioOut { audio } => tracker.on_audio_bytes(&audio, event_tx),
            OpenAiLiveEvent::Interrupted => tracker.on_interrupted(event_tx),
            OpenAiLiveEvent::Activity { active, .. } => tracker.on_activity(active),
            OpenAiLiveEvent::TurnComplete => tracker.on_turn_complete(event_tx),
            OpenAiLiveEvent::Error { text } => {
                let _ = event_tx.send(LiveBridgeEvent::Error(redact_live_error(&text, api_key)));
            }
            OpenAiLiveEvent::TranscriptFailed { .. }
            | OpenAiLiveEvent::ToolCall { .. }
            | OpenAiLiveEvent::Usage(_)
            | OpenAiLiveEvent::Closed => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;

    #[test]
    fn detect_live_transport_checks_routes_keys_and_models() {
        // Google AI Studio with key -> GeminiLive across live and non-live model IDs.
        assert_eq!(
            detect_live_transport(ProviderRoute::Google, "gemini-3.8-live", true),
            Some(LiveTransportKind::GeminiLive)
        );
        assert_eq!(
            detect_live_transport(
                ProviderRoute::Google,
                "gemini-2.5-flash-native-audio-preview-12-2025",
                true
            ),
            Some(LiveTransportKind::GeminiLive)
        );
        assert_eq!(
            detect_live_transport(ProviderRoute::Google, "gemini-4-neon", true),
            Some(LiveTransportKind::GeminiLive)
        );
        assert_eq!(
            detect_live_transport(ProviderRoute::Google, "", true),
            Some(LiveTransportKind::GeminiLive)
        );
        assert_eq!(
            detect_live_transport(ProviderRoute::Google, "gemini-3.8-live", false),
            None
        );

        // OpenAI with key -> OpenAiRealtime across realtime and non-realtime model IDs.
        assert_eq!(
            detect_live_transport(ProviderRoute::OpenAi, "gpt-realtime", true),
            Some(LiveTransportKind::OpenAiRealtime)
        );
        assert_eq!(
            detect_live_transport(ProviderRoute::OpenAi, "gpt-realtime-2.1", true),
            Some(LiveTransportKind::OpenAiRealtime)
        );
        assert_eq!(
            detect_live_transport(ProviderRoute::OpenAi, "gpt-5.4", true),
            Some(LiveTransportKind::OpenAiRealtime)
        );
        assert_eq!(
            detect_live_transport(ProviderRoute::OpenAi, "gpt-realtime", false),
            None
        );

        // Non-live routes stay None even when has_api_key is true.
        for route in [
            ProviderRoute::AntigravityCli,
            ProviderRoute::Ollama,
            ProviderRoute::LmStudio,
            ProviderRoute::Vllm,
            ProviderRoute::Anthropic,
            ProviderRoute::OpenRouter,
            ProviderRoute::DeepSeek,
            ProviderRoute::VercelGateway,
            ProviderRoute::TrustedRouter,
            ProviderRoute::AzureOpenAi,
            ProviderRoute::ChatGptCodex,
            ProviderRoute::ClaudeCode,
            ProviderRoute::GeminiCli,
        ] {
            assert_eq!(
                detect_live_transport(route, "gemini-3.8-live", true),
                None,
                "route {route:?} must not select direct live WebSocket transport"
            );
        }
    }

    #[test]
    fn resolve_live_model_preserves_live_models_and_defaults_non_live() {
        assert_eq!(
            resolve_live_model(LiveTransportKind::GeminiLive, "gemini-3.8-live"),
            "gemini-3.8-live"
        );
        assert_eq!(
            resolve_live_model(LiveTransportKind::GeminiLive, "models/gemini-4-live"),
            "gemini-4-live"
        );
        assert_eq!(
            resolve_live_model(
                LiveTransportKind::GeminiLive,
                "gemini-2.5-flash-native-audio-preview-12-2025"
            ),
            "gemini-2.5-flash-native-audio-preview-12-2025"
        );
        assert_eq!(
            resolve_live_model(LiveTransportKind::GeminiLive, "gemini-4-neon"),
            DEFAULT_GEMINI_LIVE_MODEL
        );
        assert_eq!(
            resolve_live_model(LiveTransportKind::GeminiLive, ""),
            DEFAULT_GEMINI_LIVE_MODEL
        );

        assert_eq!(
            resolve_live_model(LiveTransportKind::OpenAiRealtime, "gpt-realtime"),
            "gpt-realtime"
        );
        assert_eq!(
            resolve_live_model(LiveTransportKind::OpenAiRealtime, "gpt-realtime-2.1"),
            "gpt-realtime-2.1"
        );
        assert_eq!(
            resolve_live_model(LiveTransportKind::OpenAiRealtime, "gpt-5.4"),
            DEFAULT_OPENAI_REALTIME_MODEL
        );
        assert_eq!(
            resolve_live_model(LiveTransportKind::OpenAiRealtime, ""),
            DEFAULT_OPENAI_REALTIME_MODEL
        );
    }

    #[test]
    fn pcm16_conversion_and_base64_audio_out_decoding_round_trip() {
        let samples: Vec<i16> = vec![i16::MIN, -12_345, -1, 0, 1, 12_345, i16::MAX];
        let bytes = pcm16_samples_to_le_bytes(&samples);
        assert_eq!(bytes.len(), samples.len() * 2);
        assert_eq!(pcm16_le_bytes_to_samples(&bytes), samples);

        // Trailing odd byte is safely ignored without panicking.
        let mut odd = bytes.clone();
        odd.push(0xAA);
        assert_eq!(pcm16_le_bytes_to_samples(&odd), samples);

        // Base64 AudioOut decoding round-trip.
        let encoded = BASE64_STANDARD.encode(&bytes);
        let decoded = decode_base64_pcm16_audio(&format!("  {encoded}\n")).unwrap();
        assert_eq!(decoded, samples);

        // Malformed base64 returns a Transport error cleanly.
        assert!(decode_base64_pcm16_audio("!!!not-valid-base64!!!").is_err());
    }

    #[test]
    fn redact_live_error_scrubs_secrets_headers_queries_and_debug_config() {
        let google_key = "AIzaSyD9876543210SecretKey";
        let raw = format!(
            "HTTP 401 for wss://example.com/ws?key={google_key}&alt=json with Authorization: Bearer sk-proj-999988887777 and {google_key}"
        );
        let scrubbed = redact_live_error(&raw, google_key);
        assert!(
            !scrubbed.contains(google_key),
            "leaked google key: {scrubbed}"
        );
        assert!(
            !scrubbed.contains("sk-proj-999988887777"),
            "leaked openai key: {scrubbed}"
        );
        assert!(scrubbed.contains(REDACTED));

        // Opaque custom key without standard prefix is still scrubbed case-insensitively.
        let custom_key = "CustomOpaqueToken_42";
        let scrubbed_custom =
            redact_live_error("gateway rejected customopaquetoken_42 at edge", custom_key);
        assert!(
            !scrubbed_custom
                .to_ascii_lowercase()
                .contains("customopaquetoken_42")
        );
        assert!(scrubbed_custom.contains(REDACTED));

        // LiveBridgeConfig Debug never prints raw api_key.
        let cfg = LiveBridgeConfig {
            transport: LiveTransportKind::GeminiLive,
            api_key: google_key.to_string(),
            model: "gemini-3.8-live".to_string(),
            base_url: None,
            system_instruction: "Be fast.".to_string(),
            voice_name: Some("Puck".to_string()),
        };
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains(google_key), "Debug leaked api_key: {dbg}");
        assert!(dbg.contains(REDACTED));
    }

    #[test]
    fn frame_rate_limiter_enforces_max_one_fps() {
        let mut limiter = FrameRateLimiter::new(MIN_VIDEO_FRAME_INTERVAL);
        let t0 = Instant::now();
        assert!(limiter.can_send(t0));
        limiter.mark_sent(t0);
        assert!(!limiter.can_send(t0 + Duration::from_millis(250)));
        assert!(!limiter.can_send(t0 + Duration::from_millis(999)));
        assert!(limiter.can_send(t0 + Duration::from_secs(1)));
        assert_eq!(limiter.next_allowed_at(), Some(t0 + Duration::from_secs(1)));
    }

    #[test]
    fn start_live_bridge_without_tokio_runtime_fails_gracefully_without_panics() {
        let cfg = LiveBridgeConfig {
            transport: LiveTransportKind::GeminiLive,
            api_key: "AIzaSyTestNoRuntimeKey".to_string(),
            model: "gemini-4-neon".to_string(),
            base_url: None,
            system_instruction: String::new(),
            voice_name: None,
        };
        let (handle, mut rx) = start_live_bridge(cfg);
        assert!(!handle.is_connected());
        assert_eq!(handle.model(), DEFAULT_GEMINI_LIVE_MODEL);
        assert!(!handle.send_mic_pcm16(&[0, 1, 2]));
        assert!(!handle.send_screen_jpeg(vec![0xFF, 0xD8], 640, 360));
        assert!(!handle.send_text("hello".to_string()));

        let first = rx.try_recv().expect("expected error event");
        assert!(matches!(first, LiveBridgeEvent::Error(_)));
        let second = rx.try_recv().expect("expected disconnected event");
        assert_eq!(second, LiveBridgeEvent::Disconnected);

        handle.interrupt();
        handle.close();
        handle.close();
        drop(handle);
    }

    #[tokio::test]
    async fn empty_api_key_emits_error_and_disconnects_cleanly() {
        let cfg = LiveBridgeConfig {
            transport: LiveTransportKind::OpenAiRealtime,
            api_key: "   ".to_string(),
            model: "gpt-5.4".to_string(),
            base_url: None,
            system_instruction: String::new(),
            voice_name: None,
        };
        let (handle, mut rx) = start_live_bridge(cfg);
        assert_eq!(handle.model(), DEFAULT_OPENAI_REALTIME_MODEL);

        let ev1 = rx.recv().await.expect("error event");
        assert!(matches!(ev1, LiveBridgeEvent::Error(msg) if msg.contains("API key")));
        let ev2 = rx.recv().await.expect("disconnected event");
        assert_eq!(ev2, LiveBridgeEvent::Disconnected);
        assert!(!handle.is_connected());
        handle.close();
    }

    #[tokio::test]
    async fn gemini_live_loopback_streams_audio_video_text_and_closes_cleanly() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let expected_audio_samples: Vec<i16> = vec![1200, -1200, 4096, -4096];
        let expected_audio_b64 =
            BASE64_STANDARD.encode(pcm16_samples_to_le_bytes(&expected_audio_samples));

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(stream).await.unwrap();

            // 1. Expect Gemini setup message with voiceName.
            let setup_msg = ws.next().await.unwrap().unwrap();
            let setup_val: Value = serde_json::from_str(setup_msg.to_text().unwrap()).unwrap();
            assert_eq!(setup_val["setup"]["model"], "models/gemini-3.8-live");
            assert_eq!(
                setup_val["setup"]["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]
                    ["voiceName"],
                "Puck"
            );

            // Acknowledge setupComplete.
            ws.send(WsMessage::Text(
                json!({ "setupComplete": {} }).to_string().into(),
            ))
            .await
            .unwrap();

            // 2. Expect audio, video (1 fps throttled), and text frames in any arrival order.
            let mut saw_audio = false;
            let mut video_count = 0usize;
            let mut saw_text = false;
            let mut saw_cancel = false;

            while !(saw_audio && video_count >= 1 && saw_text) {
                let msg = ws.next().await.unwrap().unwrap();
                let val: Value = serde_json::from_str(msg.to_text().unwrap()).unwrap();
                if let Some(rt) = val.get("realtimeInput") {
                    if let Some(audio) = rt.get("audio") {
                        assert_eq!(audio["mimeType"], "audio/pcm;rate=16000");
                        saw_audio = true;
                    }
                    if let Some(video) = rt.get("video") {
                        assert_eq!(video["mimeType"], "image/jpeg");
                        video_count += 1;
                    }
                    if rt.get("text").and_then(Value::as_str) == Some("Click the blue button") {
                        saw_text = true;
                    }
                }
            }
            assert_eq!(video_count, 1, "second frame within 1s must be throttled");

            // 3. Emit input transcription, audio out, text delta, and turnComplete.
            ws.send(WsMessage::Text(
                json!({
                    "serverContent": {
                        "inputTranscription": { "text": "Click the blue button", "finished": true },
                        "modelTurn": {
                            "parts": [{
                                "inlineData": {
                                    "mimeType": "audio/pcm;rate=24000",
                                    "data": expected_audio_b64
                                }
                            }]
                        },
                        "outputTranscription": { "text": "Clicking now." },
                        "turnComplete": true
                    }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();

            // 4. Wait for interrupt + close.
            while let Some(Ok(msg)) = ws.next().await {
                match msg {
                    WsMessage::Text(txt) => {
                        let val: Value = serde_json::from_str(txt.as_str()).unwrap();
                        if val.get("clientContent").is_some() {
                            saw_cancel = true;
                            ws.send(WsMessage::Text(
                                json!({ "serverContent": { "interrupted": true } })
                                    .to_string()
                                    .into(),
                            ))
                            .await
                            .unwrap();
                        }
                    }
                    WsMessage::Close(_) => break,
                    _ => {}
                }
            }
            assert!(saw_cancel);
        });

        let cfg = LiveBridgeConfig {
            transport: LiveTransportKind::GeminiLive,
            api_key: "AIzaSyLoopbackSecretKey123".to_string(),
            model: "gemini-3.8-live".to_string(),
            base_url: Some(format!("http://{addr}/v1beta")),
            system_instruction: "Guide the user quickly.".to_string(),
            voice_name: Some("Puck".to_string()),
        };

        let (handle, mut rx) = LiveVoiceVisionBridge::start(cfg);
        assert_eq!(handle.transport(), LiveTransportKind::GeminiLive);

        // Wait for Connected.
        let ev = rx.recv().await.unwrap();
        assert_eq!(
            ev,
            LiveBridgeEvent::Connected {
                transport: LiveTransportKind::GeminiLive,
                model: "gemini-3.8-live".to_string(),
            }
        );
        assert!(handle.is_connected());

        assert!(handle.send_mic_pcm16(&[100, -100, 200, -200]));
        assert!(handle.send_screen_jpeg(vec![0xFF, 0xD8, 0xFF, 0xD9], 1280, 720));
        assert!(handle.send_screen_jpeg(vec![0xFF, 0xD8, 0x00, 0xD9], 1280, 720));
        assert!(handle.send_text("Click the blue button".to_string()));

        let mut saw_in = false;
        let mut saw_out_text = false;
        let mut saw_out_audio = false;
        let mut saw_done = false;
        while !saw_done {
            match rx.recv().await.unwrap() {
                LiveBridgeEvent::InputTranscript(t) => {
                    assert_eq!(t, "Click the blue button");
                    saw_in = true;
                }
                LiveBridgeEvent::TextDelta(t) => {
                    assert_eq!(t, "Clicking now.");
                    saw_out_text = true;
                }
                LiveBridgeEvent::AudioOutPcm24k(samples) => {
                    assert_eq!(samples, expected_audio_samples);
                    saw_out_audio = true;
                }
                LiveBridgeEvent::TurnComplete { .. } => {
                    saw_done = true;
                }
                other => panic!("unexpected event before turn complete: {other:?}"),
            }
        }
        assert!(saw_in && saw_out_text && saw_out_audio);

        handle.interrupt();
        let interrupted = rx.recv().await.unwrap();
        assert_eq!(interrupted, LiveBridgeEvent::Interrupted);

        handle.close();
        let disc = rx.recv().await.unwrap();
        assert_eq!(disc, LiveBridgeEvent::Disconnected);
        assert!(!handle.is_connected());

        server.await.unwrap();
    }

    #[tokio::test]
    async fn openai_realtime_loopback_streams_and_shuts_down_on_drop() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let expected_audio_samples: Vec<i16> = vec![-500, 500, 1024, -1024];
        let expected_audio_b64 =
            BASE64_STANDARD.encode(pcm16_samples_to_le_bytes(&expected_audio_samples));

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(stream).await.unwrap();

            // 1. Expect session.update.
            let first = ws.next().await.unwrap().unwrap();
            let update: Value = serde_json::from_str(first.to_text().unwrap()).unwrap();
            assert_eq!(update["type"], "session.update");
            assert_eq!(update["session"]["audio"]["output"]["voice"], "alloy");

            // 2. Expect audio append (24 kHz resampled), image item, user text + response.create.
            let mut saw_audio = false;
            let mut saw_image = false;
            let mut saw_response_create = false;
            while !(saw_audio && saw_image && saw_response_create) {
                let msg = ws.next().await.unwrap().unwrap();
                let val: Value = serde_json::from_str(msg.to_text().unwrap()).unwrap();
                match val.get("type").and_then(Value::as_str) {
                    Some("input_audio_buffer.append") => {
                        let b64 = val["audio"].as_str().unwrap();
                        let decoded = BASE64_STANDARD.decode(b64).unwrap();
                        // 160 samples at 16 kHz -> 240 samples (480 bytes) at 24 kHz.
                        assert_eq!(decoded.len(), 480);
                        saw_audio = true;
                    }
                    Some("conversation.item.create") => {
                        if val["item"]["content"][0]["type"] == "input_image" {
                            saw_image = true;
                        }
                    }
                    Some("response.create") => {
                        saw_response_create = true;
                    }
                    _ => {}
                }
            }

            // 3. Emit transcript, audio delta, text delta, and response.done.
            for frame in [
                json!({
                    "type": "conversation.item.input_audio_transcription.completed",
                    "transcript": "Open Chrome"
                }),
                json!({
                    "type": "response.output_audio_transcript.delta",
                    "delta": "Opening Chrome."
                }),
                json!({
                    "type": "response.output_audio.delta",
                    "delta": expected_audio_b64
                }),
                json!({
                    "type": "response.done",
                    "response": { "status": "completed" }
                }),
            ] {
                ws.send(WsMessage::Text(frame.to_string().into()))
                    .await
                    .unwrap();
            }

            // 4. Expect clean close when handle drops.
            while let Some(Ok(msg)) = ws.next().await {
                if matches!(msg, WsMessage::Close(_)) {
                    break;
                }
            }
        });

        let cfg = LiveBridgeConfig {
            transport: LiveTransportKind::OpenAiRealtime,
            api_key: "sk-loopback-test-secret".to_string(),
            model: "gpt-5.4".to_string(), // Non-realtime model resolves to gpt-realtime.
            base_url: Some(format!("http://{addr}/v1")),
            system_instruction: "Act fast.".to_string(),
            voice_name: Some("alloy".to_string()),
        };

        let (handle, mut rx) = start_live_bridge(cfg);
        assert_eq!(
            rx.recv().await.unwrap(),
            LiveBridgeEvent::Connected {
                transport: LiveTransportKind::OpenAiRealtime,
                model: DEFAULT_OPENAI_REALTIME_MODEL.to_string(),
            }
        );

        assert!(handle.send_mic_pcm16(&vec![42i16; 160]));
        assert!(handle.send_screen_jpeg(vec![0xFF, 0xD8, 0xFF, 0xD9], 1280, 720));
        assert!(handle.send_text("Open Chrome".to_string()));

        assert_eq!(
            rx.recv().await.unwrap(),
            LiveBridgeEvent::InputTranscript("Open Chrome".to_string())
        );
        assert_eq!(
            rx.recv().await.unwrap(),
            LiveBridgeEvent::TextDelta("Opening Chrome.".to_string())
        );
        assert_eq!(
            rx.recv().await.unwrap(),
            LiveBridgeEvent::AudioOutPcm24k(expected_audio_samples)
        );
        assert!(matches!(
            rx.recv().await.unwrap(),
            LiveBridgeEvent::TurnComplete { .. }
        ));

        // Dropping the handle shuts down cleanly without calling close().
        drop(handle);
        assert_eq!(rx.recv().await.unwrap(), LiveBridgeEvent::Disconnected);
        server.await.unwrap();
    }
}
