//! Gemini Live Interactions backend: full-duplex voice (`gemini-live-duplex-1`).
//!
//! Clean-room pure-Rust port of Freefall's `live/interactions.py`.
//!
//! `gemini-live-duplex-1` listens while it talks: it takes the user's voice and
//! the screen at the same time as it speaks, yields when the user talks over it,
//! ignores backchannels ("mm-hm"), and calls tools from a background reasoning
//! model while the voice keeps going ("opening Safari..."). It runs only on the
//! Live Interactions API, not on `BidiGenerateContent`:
//!
//! ```text
//! wss://generativelanguage.googleapis.com/v1beta/interactions/live
//! -> interaction.create {model, store: false, system_instruction, tools, generation_config}
//! <- interaction.created {interaction_id}
//! -> input.audio.append {data}            16 kHz PCM16, without a break
//! -> input.video.append {data, mime_type} JPEG, at most 1 fps
//! <- output.audio.append {data}           24 kHz PCM16, ahead of real time
//! <- output.transcript.start/delta/stop   {source: user|model, text}
//! <- function_call {call_id, name, arguments}
//! -> function_result {call_id, name, result, is_error}
//! <- interaction.requires_reconnection    -> reconnect with interaction.connect {id}
//! ```
//!
//! Protocol facts that shape this module:
//! - The audio stream must never stop: silence is sent as zero PCM (every 100 ms
//!   here) whenever the mic sends nothing, or inference stalls and the session
//!   ends after 60 s idle.
//! - There is no `interrupted` event and no tool-call cancellation on duplex
//!   models: the user's transcript starting is the barge-in signal.
//! - No mid-session text turns on duplex models: [`GeminiInteractionsBackend::send_text`]
//!   cannot reach the model and increments `dropped_text`.
//! - `gemini-live-1` uses the same protocol and does accept text turns and emit
//!   `output.interrupted`; both are handled.

use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::net::IpAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use futures_util::stream::{SplitSink, SplitStream};
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::net::TcpStream;
use tokio::sync::Mutex as AsyncMutex;
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::{HeaderName, HeaderValue, Request};
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::tungstenite::{Error as WsError, Message as WsMessage};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async_with_config};
use tracing::debug;

use crate::ProviderError;
use crate::ff_redact::redact;

/// Default full-duplex Gemini Live Interactions model.
pub const DEFAULT_MODEL: &str = "gemini-live-duplex-1";
/// Default Gemini REST base URL from which the Live Interactions WS URL is derived.
pub const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
/// Input audio PCM16LE mono sample rate expected by the Interactions API (16 kHz).
pub const IN_RATE: u32 = 16_000;
/// Output audio PCM16LE mono sample rate emitted by the Interactions API (24 kHz).
pub const OUT_RATE: u32 = 24_000;
/// Cadence (seconds) for sending zero-PCM silence when the microphone is quiet.
pub const KEEPALIVE_S: f64 = 0.1;
/// Maximum pixel length on the longest edge of outgoing screen frames.
pub const MAX_EDGE: u32 = 1280;
/// Maximum incoming WebSocket message / frame size (16 MiB).
pub const MAX_WS_MESSAGE_BYTES: usize = 16 << 20;
/// Default setup timeout waiting for `interaction.created` / `interaction.connected`.
pub const DEFAULT_SETUP_TIMEOUT_S: f64 = 30.0;
/// Timeout waiting to send `interaction.complete` during `close()`.
pub const CLOSE_NOTIFY_TIMEOUT_S: f64 = 2.0;
/// Maximum character length of scrubbed error text.
pub const ERROR_TEXT_LIMIT: usize = 300;
/// Maximum retry ticks (100 ms each) while waiting for an in-progress reconnect during `_send`.
pub const RECONNECT_SEND_WAIT_TICKS: usize = 50;
/// Session-minute price ($/min) for `gemini-live-duplex-1` ($0.09 audio + $0.015 1 fps video).
pub const DUPLEX_PER_MINUTE_USD: f64 = 0.105;
/// Model prefixes on the Interactions API that accept mid-session text turns and emit
/// `output.interrupted` (duplex models take no text turns).
pub const TEXT_TURN_MODELS: &[&str] = &["gemini-live-1"];

/// Boxed `Send` future alias used by object-safe transport traits.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Monotonic clock returning seconds as `f64`.
pub type Clock = Arc<dyn Fn() -> f64 + Send + Sync>;

/// Optional JPEG downscaler hook invoked by [`fit_frame_with`] when a frame's
/// longest edge exceeds `max_edge`: `(jpeg, src_w, src_h, dst_w, dst_h) -> scaled_jpeg`.
pub type FrameScaler = Arc<dyn Fn(&[u8], u32, u32, u32, u32) -> Vec<u8> + Send + Sync>;

type WsStream = WebSocketStream<MaybeTlsStream<TcpStream>>;
type WsSink = SplitSink<WsStream, WsMessage>;
type WsSource = SplitStream<WsStream>;

// ============================================================================
// Shared Value Types
// ============================================================================

/// Function tool specification advertised in `interaction.create`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    #[serde(default)]
    pub parameters: Value,
}

impl ToolSpec {
    /// Construct a new function tool declaration.
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }
}

/// One captured, JPEG-encoded screen frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub jpeg: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub t: f64,
}

impl Frame {
    /// Construct a JPEG screen frame with its dimensions and session timestamp.
    pub fn new(jpeg: Vec<u8>, width: u32, height: u32, t: f64) -> Self {
        Self {
            jpeg,
            width,
            height,
            t,
        }
    }
}

/// Token counts by modality, summed over a live session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub in_text: u64,
    pub in_audio: u64,
    pub in_image: u64,
    pub out_text: u64,
    pub out_audio: u64,
}

impl Usage {
    /// Accumulate another [`Usage`] snapshot into `self`.
    pub fn add(&mut self, other: &Usage) {
        self.in_text = self.in_text.saturating_add(other.in_text);
        self.in_audio = self.in_audio.saturating_add(other.in_audio);
        self.in_image = self.in_image.saturating_add(other.in_image);
        self.out_text = self.out_text.saturating_add(other.out_text);
        self.out_audio = self.out_audio.saturating_add(other.out_audio);
    }

    /// Compute the non-negative delta from `prev` to `self`.
    pub fn delta_since(&self, prev: &Usage) -> Usage {
        Usage {
            in_text: self.in_text.saturating_sub(prev.in_text),
            in_audio: self.in_audio.saturating_sub(prev.in_audio),
            in_image: self.in_image.saturating_sub(prev.in_image),
            out_text: self.out_text.saturating_sub(prev.out_text),
            out_audio: self.out_audio.saturating_sub(prev.out_audio),
        }
    }

    /// Total tokens across all input and output modalities.
    pub fn total(&self) -> u64 {
        self.in_text
            .saturating_add(self.in_audio)
            .saturating_add(self.in_image)
            .saturating_add(self.out_text)
            .saturating_add(self.out_audio)
    }

    /// Estimated USD token cost for known Gemini Live Interactions models (paid tier, $/1M).
    ///
    /// Note that `gemini-live-duplex-1` bills session minutes separately via
    /// [`DUPLEX_PER_MINUTE_USD`]; its token counts reflect background thinking only.
    pub fn cost(&self, model: &str) -> f64 {
        let model = model.strip_prefix("models/").unwrap_or(model);
        let rates = match model {
            "gemini-live-1" | "gemini-4-live" => (0.75, 3.00, 1.00, 4.50, 12.00),
            "gemini-live-duplex-1" => (1.50, 0.0, 0.0, 7.50, 0.0),
            _ => return 0.0,
        };
        (self.in_text as f64 * rates.0
            + self.in_audio as f64 * rates.1
            + self.in_image as f64 * rates.2
            + self.out_text as f64 * rates.3
            + self.out_audio as f64 * rates.4)
            / 1_000_000.0
    }
}

/// High-level event emitted by a [`GeminiInteractionsBackend`] session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LiveEvent {
    /// User speech transcript delta or final assembled utterance.
    TranscriptIn { text: String, final_utterance: bool },
    /// Model output transcript delta.
    TranscriptOut { text: String },
    /// Raw 24 kHz mono PCM16LE audio chunk from `output.audio.append`.
    AudioOut { audio: Vec<u8> },
    /// Function call requested by the model (`function_call` or `step.start`).
    ToolCall {
        call_id: String,
        name: String,
        args: Map<String, Value>,
    },
    /// Model generation interrupted by barge-in (`gemini-live-1` only).
    Interrupted,
    /// User speech activity start (`true`) or stop (`false`).
    Activity { active: bool },
    /// Model transcript completed.
    TurnComplete,
    /// Incremental token usage delta computed from cumulative status updates.
    Usage(Usage),
    /// Scrubbed server or transport error message.
    Error { text: String },
    /// Live session closed.
    Closed,
}

impl LiveEvent {
    /// Canonical string kind matching Freefall's `LiveEvent.kind` vocabulary.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::TranscriptIn { .. } => "transcript_in",
            Self::TranscriptOut { .. } => "transcript_out",
            Self::AudioOut { .. } => "audio_out",
            Self::ToolCall { .. } => "tool_call",
            Self::Interrupted => "interrupted",
            Self::Activity { .. } => "activity",
            Self::TurnComplete => "turn_complete",
            Self::Usage(_) => "usage",
            Self::Error { .. } => "error",
            Self::Closed => "closed",
        }
    }
}

// ============================================================================
// Pure Wire / Media Helpers
// ============================================================================

/// Derive the Gemini Live Interactions WebSocket URL from a REST or WebSocket base URL.
///
/// Mirrors `freefall.live.interactions.ws_url`:
/// - Empty or whitespace-only input defaults to [`DEFAULT_BASE_URL`].
/// - An existing `ws://` or `wss://` URL ending in `/interactions/live` is kept verbatim.
/// - Otherwise preserves `ws` for `http`/`ws` schemes (else `wss`), keeps host[:port],
///   extracts the first path segment starting with `'v'` (default `"v1beta"`), and appends
///   `/interactions/live`.
pub fn ws_url(base_url: &str) -> String {
    let trimmed = base_url.trim();
    let base = if trimmed.is_empty() {
        DEFAULT_BASE_URL
    } else {
        trimmed
    }
    .trim_end_matches('/');

    if (base.starts_with("ws://") || base.starts_with("wss://"))
        && base.ends_with("/interactions/live")
    {
        return base.to_string();
    }

    let (scheme, rest) = match base.split_once("://") {
        Some((s, r)) => (s, r),
        None => ("https", base),
    };
    let (host, path) = match rest.split_once('/') {
        Some((h, p)) => (h, p),
        None => (rest, ""),
    };
    let version = path
        .split('/')
        .find(|p| p.starts_with('v'))
        .unwrap_or("v1beta");
    let ws_scheme = if scheme == "http" || scheme == "ws" {
        "ws"
    } else {
        "wss"
    };
    format!("{ws_scheme}://{host}/{version}/interactions/live")
}

/// Whether WebSocket connections to `url` should use the system proxy (`true`) or connect
/// directly (`false`, for loopback hosts so local servers never route keys/frames through a proxy).
pub fn ws_proxy(url: &str) -> bool {
    !is_loopback_url(url)
}

fn is_loopback_url(url: &str) -> bool {
    let rest = match url.trim().split_once("://") {
        Some((_, r)) => r,
        None => url.trim(),
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let hostport = authority
        .rsplit_once('@')
        .map(|(_, hp)| hp)
        .unwrap_or(authority);
    let host = if let Some(bracketed) = hostport.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or("")
    } else {
        hostport.split(':').next().unwrap_or("")
    };
    let host = host.trim();
    if host.is_empty() {
        return false;
    }
    if host.eq_ignore_ascii_case("localhost")
        || host
            .as_bytes()
            .last_chunk::<10>()
            .is_some_and(|tail| tail.eq_ignore_ascii_case(b".localhost"))
    {
        return true;
    }
    host.parse::<IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

/// Build the `interaction.create` handshake event payload.
///
/// Always sets `"store": false` so nothing is retained server-side after the session.
pub fn create_event(
    model: &str,
    system: &str,
    tools: &[ToolSpec],
    thinking: Option<&str>,
    voice: Option<&str>,
) -> Value {
    let mut gen_cfg = Map::new();
    gen_cfg.insert(
        "audio_config".to_string(),
        json!({ "input_stream": format!("audio/pcm;rate={IN_RATE}") }),
    );
    if let Some(level) = thinking.filter(|s| !s.is_empty()) {
        gen_cfg.insert(
            "thinking_level".to_string(),
            Value::String(level.to_string()),
        );
    }
    if let Some(v) = voice.filter(|s| !s.is_empty()) {
        gen_cfg.insert("speech_config".to_string(), json!([{ "voice": v }]));
    }

    let mut ev = Map::new();
    ev.insert(
        "event_type".to_string(),
        Value::String("interaction.create".to_string()),
    );
    ev.insert("model".to_string(), Value::String(model.to_string()));
    ev.insert("store".to_string(), Value::Bool(false));
    ev.insert("generation_config".to_string(), Value::Object(gen_cfg));

    if !system.is_empty() {
        ev.insert(
            "system_instruction".to_string(),
            Value::String(system.to_string()),
        );
    }
    if !tools.is_empty() {
        let wire_tools: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                })
            })
            .collect();
        ev.insert("tools".to_string(), Value::Array(wire_tools));
    }

    Value::Object(ev)
}

/// Compute aspect-ratio-preserving target dimensions bounded by `max_edge` on the longest side.
///
/// Matches Pillow's `Image.thumbnail((max_edge, max_edge))` behavior.
pub fn scaled_dimensions(width: u32, height: u32, max_edge: u32) -> (u32, u32) {
    if width == 0 || height == 0 || max_edge == 0 || width.max(height) <= max_edge {
        return (width, height);
    }
    if width >= height {
        let new_h = ((height as f64 * max_edge as f64 / width as f64).round() as u32).max(1);
        (max_edge, new_h)
    } else {
        let new_w = ((width as f64 * max_edge as f64 / height as f64).round() as u32).max(1);
        (new_w, max_edge)
    }
}

/// Return the frame's JPEG bytes, scaled down via `scaler` when its longest edge exceeds `max_edge`.
///
/// When `max(frame.width, frame.height) <= max_edge`, returns `frame.jpeg` unchanged without
/// invoking `scaler`. When scaling is needed and `scaler` is `None`, returns `frame.jpeg`
/// unchanged (callers in crates with image codecs can supply a [`FrameScaler`]).
pub fn fit_frame_with(frame: &Frame, max_edge: u32, scaler: Option<&FrameScaler>) -> Vec<u8> {
    if max_edge == 0 || frame.width.max(frame.height) <= max_edge {
        return frame.jpeg.clone();
    }
    let (dst_w, dst_h) = scaled_dimensions(frame.width, frame.height, max_edge);
    if let Some(scale_fn) = scaler {
        scale_fn(&frame.jpeg, frame.width, frame.height, dst_w, dst_h)
    } else {
        debug!(
            src_w = frame.width,
            src_h = frame.height,
            dst_w,
            dst_h,
            "frame exceeds max_edge without a configured FrameScaler; sending original JPEG"
        );
        frame.jpeg.clone()
    }
}

/// Convenience wrapper for [`fit_frame_with`] using no external scaler.
pub fn fit_frame(frame: &Frame, max_edge: u32) -> Vec<u8> {
    fit_frame_with(frame, max_edge, None)
}

/// Parse cumulative usage counters from `interaction.status_update` / `interaction.completed`.
///
/// Duplex bills by session minute; token counts (thinking) are kept when the server sends them.
pub fn usage_from(u: &Value) -> Usage {
    let in_text = non_zero_u64(u.get("input_tokens"))
        .or_else(|| non_zero_u64(u.get("total_input_tokens")))
        .unwrap_or(0);
    let out_text = non_zero_u64(u.get("output_tokens"))
        .or_else(|| non_zero_u64(u.get("total_output_tokens")))
        .unwrap_or(0);
    Usage {
        in_text,
        out_text,
        ..Usage::default()
    }
}

fn non_zero_u64(val: Option<&Value>) -> Option<u64> {
    let n = match val? {
        Value::Number(num) => num
            .as_u64()
            .or_else(|| num.as_i64().map(|v| v.max(0) as u64))
            .or_else(|| num.as_f64().map(|v| v.max(0.0) as u64))?,
        Value::String(s) => s.trim().parse::<u64>().ok()?,
        _ => return None,
    };
    (n > 0).then_some(n)
}

/// Linear resample of mono PCM16LE audio.
///
/// Returns `pcm` unchanged when `src_rate == dst_rate`, `pcm` has fewer than 2 bytes, or
/// either rate is zero.
pub fn resample_pcm16(pcm: &[u8], src_rate: u32, dst_rate: u32) -> Vec<u8> {
    if src_rate == dst_rate || pcm.len() < 2 || src_rate == 0 || dst_rate == 0 {
        return pcm.to_vec();
    }
    let sample_count = pcm.len() / 2;
    let pairs = pcm[..sample_count * 2].as_chunks::<2>().0;

    let out_count = ((sample_count as f64 * dst_rate as f64 / src_rate as f64) as usize).max(1);
    let ratio = src_rate as f64 / dst_rate as f64;
    let mut out = Vec::with_capacity(out_count * 2);
    for i in 0..out_count {
        let x = i as f64 * ratio;
        let j = x as usize;
        let frac = x - j as f64;
        let p0 = pairs.get(j).unwrap_or(&pairs[sample_count - 1]);
        let s0 = i16::from_le_bytes(*p0);
        let s1 = pairs
            .get(j + 1)
            .map(|p| i16::from_le_bytes(*p))
            .unwrap_or(s0);
        let interp = (s0 as f64 + (s1 as f64 - s0 as f64) * frac)
            .clamp(i16::MIN as f64, i16::MAX as f64) as i16;
        out.extend_from_slice(&interp.to_le_bytes());
    }
    out
}

/// Decode a raw UTF-8 JSON WebSocket text frame into one or more interaction event objects.
///
/// Accepts either a single event object or a batch envelope `{"events": [...]}`.
pub fn decode_events_str(raw: &str) -> Result<Vec<Value>, ProviderError> {
    let mut data: Value = serde_json::from_str(raw)
        .map_err(|e| ProviderError::Transport(format!("invalid Gemini Interactions JSON: {e}")))?;
    if data.get("events").is_some_and(Value::is_array)
        && let Some(Value::Array(arr)) = data.as_object_mut().and_then(|m| m.remove("events"))
    {
        Ok(arr.into_iter().filter(Value::is_object).collect())
    } else if data.is_object() {
        Ok(vec![data])
    } else {
        Ok(Vec::new())
    }
}

/// Decode a raw UTF-8 byte WebSocket payload into one or more interaction event objects.
pub fn decode_events_bytes(raw: &[u8]) -> Result<Vec<Value>, ProviderError> {
    let text = std::str::from_utf8(raw).map_err(|e| {
        ProviderError::Transport(format!("invalid UTF-8 in Gemini Interactions frame: {e}"))
    })?;
    decode_events_str(text)
}

/// Format a server `error` event into a key-redacted string capped at [`ERROR_TEXT_LIMIT`] chars.
pub fn format_error_text(ev: &Value, api_key: &str) -> String {
    let err = ev.get("error").unwrap_or(&Value::Null);
    let code = value_to_nonempty_string(err.get("code")).unwrap_or_default();
    let msg = value_to_nonempty_string(err.get("message")).unwrap_or_default();
    let combined = if !msg.is_empty() {
        format!("{code}: {msg}")
    } else {
        code
    };
    let trimmed = combined.trim_matches(|c| c == ':' || c == ' ');
    let raw = if trimmed.is_empty() { "error" } else { trimmed };
    let scrubbed = redact(raw, &[api_key]);
    scrubbed.chars().take(ERROR_TEXT_LIMIT).collect()
}

/// Build the human-readable close message for a WebSocket disconnect, redacting `api_key`.
pub fn closed_error_message(info: &CloseInfo, api_key: &str) -> String {
    let reason = redact(info.reason.trim(), &[api_key]);
    if reason.is_empty() {
        format!("Gemini Live WebSocket closed (code={})", info.code)
    } else {
        format!(
            "Gemini Live WebSocket closed (code={}, reason={reason})",
            info.code
        )
    }
}

/// Format a WebSocket close as a [`ProviderError::Transport`], redacting `api_key`.
pub fn format_closed_error(info: &CloseInfo, api_key: &str) -> ProviderError {
    ProviderError::Transport(closed_error_message(info, api_key))
}

/// Build an authenticated HTTP upgrade request for the Gemini Live Interactions endpoint.
///
/// The API key is sent exclusively in the `x-goog-api-key` header, never in the URL or body.
pub fn build_ws_request(url: &str, api_key: &str) -> Result<Request<()>, ProviderError> {
    let mut req = url.into_client_request().map_err(|e| {
        ProviderError::Transport(redact(
            &format!("invalid Gemini Live WebSocket URL: {e}"),
            &[api_key],
        ))
    })?;
    let header_name = HeaderName::from_static("x-goog-api-key");
    let header_val = HeaderValue::from_str(api_key).map_err(|e| {
        ProviderError::Config(redact(
            &format!("invalid Gemini API key header: {e}"),
            &[api_key],
        ))
    })?;
    req.headers_mut().insert(header_name, header_val);
    Ok(req)
}

fn interactions_ws_config(max_size: usize) -> WebSocketConfig {
    let mut cfg = WebSocketConfig::default();
    cfg.max_message_size = Some(max_size);
    cfg.max_frame_size = Some(max_size);
    cfg
}

fn value_to_nonempty_string(val: Option<&Value>) -> Option<String> {
    match val? {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn value_to_id(val: Option<&Value>) -> String {
    value_to_nonempty_string(val).unwrap_or_default()
}

fn parse_tool_args(raw: Option<&Value>) -> Map<String, Value> {
    match raw {
        Some(Value::Object(map)) => map.clone(),
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(Value::Object(map)) => map,
            _ => {
                let mut m = Map::new();
                m.insert("_raw".to_string(), Value::String(s.clone()));
                m
            }
        },
        _ => Map::new(),
    }
}

fn default_clock() -> Clock {
    let origin = Instant::now();
    Arc::new(move || origin.elapsed().as_secs_f64())
}

// ============================================================================
// Stateful Server Event Mapper
// ============================================================================

/// Stateful mapper translating Gemini Live Interactions server events into [`LiveEvent`]s.
///
/// Tracks transcript `source` per `transcript_id`, accumulates user speech deltas so
/// `output.transcript.stop` emits the complete final utterance before `Activity { active: false }`,
/// and converts cumulative status-update usage into incremental deltas.
#[derive(Debug, Default)]
pub struct EventMapper {
    sources: HashMap<String, String>,
    said: HashMap<String, String>,
    usage_seen: Usage,
    api_key: String,
}

impl EventMapper {
    /// Create a new mapper using `api_key` solely for scrubbing secrets out of error text.
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
            ..Self::default()
        }
    }

    /// Format a server `error` event with secret redaction.
    pub fn error_text(&self, ev: &Value) -> String {
        format_error_text(ev, &self.api_key)
    }

    /// Compute the incremental usage delta from a cumulative server snapshot and advance state.
    pub fn delta(&mut self, total: Usage) -> Usage {
        let d = total.delta_since(&self.usage_seen);
        self.usage_seen = total;
        d
    }

    /// Map a single decoded server event JSON object into zero or more [`LiveEvent`]s.
    pub fn map_event(&mut self, ev: &Value) -> Vec<LiveEvent> {
        let kind = ev
            .get("event_type")
            .and_then(Value::as_str)
            .unwrap_or_default();

        match kind {
            "output.audio.append" => {
                if let Some(data) = ev
                    .get("data")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    && let Ok(audio) = BASE64_STANDARD.decode(data)
                {
                    return vec![LiveEvent::AudioOut { audio }];
                }
                Vec::new()
            }
            "function_call" => {
                let args = parse_tool_args(ev.get("arguments"));
                let call_id = value_to_nonempty_string(ev.get("call_id"))
                    .or_else(|| value_to_nonempty_string(ev.get("id")))
                    .unwrap_or_default();
                let name = ev
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                vec![LiveEvent::ToolCall {
                    call_id,
                    name,
                    args,
                }]
            }
            "step.start" => {
                if let Some(step) = ev.get("step").and_then(Value::as_object)
                    && step.get("type").and_then(Value::as_str) == Some("function_call")
                {
                    let call_id = value_to_id(step.get("id"));
                    let name = step
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let args = parse_tool_args(step.get("arguments"));
                    return vec![LiveEvent::ToolCall {
                        call_id,
                        name,
                        args,
                    }];
                }
                Vec::new()
            }
            "output.transcript.start" => {
                let tid = value_to_id(ev.get("transcript_id"));
                let src = ev.get("source").and_then(Value::as_str).unwrap_or_default();
                let is_user = src == "user";
                self.sources.insert(tid, src.to_string());
                if is_user {
                    vec![LiveEvent::Activity { active: true }]
                } else {
                    Vec::new()
                }
            }
            "output.transcript.delta" => {
                if ev.get("transcription_type").and_then(Value::as_str) == Some("interim") {
                    return Vec::new();
                }
                let text = ev.get("text").and_then(Value::as_str).unwrap_or_default();
                if text.is_empty() {
                    return Vec::new();
                }
                let tid = value_to_id(ev.get("transcript_id"));
                let src = ev
                    .get("source")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .or_else(|| self.sources.get(&tid).map(String::as_str))
                    .unwrap_or_default();
                if src == "user" {
                    self.said.entry(tid).or_default().push_str(text);
                    vec![LiveEvent::TranscriptIn {
                        text: text.to_string(),
                        final_utterance: false,
                    }]
                } else {
                    vec![LiveEvent::TranscriptOut {
                        text: text.to_string(),
                    }]
                }
            }
            "output.transcript.stop" => {
                let tid = value_to_id(ev.get("transcript_id"));
                let is_user = match self.sources.remove(&tid) {
                    Some(s) => s == "user",
                    None => ev.get("source").and_then(Value::as_str) == Some("user"),
                };
                if is_user {
                    // The final transcript is the whole utterance, never empty:
                    // the agent replaces what it has with a final one.
                    let said = self.said.remove(&tid).unwrap_or_default();
                    let mut out = Vec::with_capacity(2);
                    if !said.is_empty() {
                        out.push(LiveEvent::TranscriptIn {
                            text: said,
                            final_utterance: true,
                        });
                    }
                    out.push(LiveEvent::Activity { active: false });
                    out
                } else {
                    vec![LiveEvent::TurnComplete]
                }
            }
            "output.interrupted" => vec![LiveEvent::Interrupted],
            "interaction.status_update" | "interaction.completed" => {
                let mut out = Vec::new();
                if let Some(u) = ev.get("usage").filter(|v| v.is_object()) {
                    let delta = self.delta(usage_from(u));
                    out.push(LiveEvent::Usage(delta));
                }
                if kind == "interaction.completed" {
                    out.push(LiveEvent::Closed);
                }
                out
            }
            "interaction.cancelled" | "interaction.canceled" => vec![LiveEvent::Closed],
            "error" => vec![LiveEvent::Error {
                text: self.error_text(ev),
            }],
            _ => Vec::new(),
        }
    }
}

// ============================================================================
// Pluggable WebSocket Transport Abstraction
// ============================================================================

/// Close metadata from a WebSocket disconnect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloseInfo {
    pub code: u16,
    pub reason: String,
}

impl Default for CloseInfo {
    fn default() -> Self {
        Self {
            code: 1006,
            reason: String::new(),
        }
    }
}

impl CloseInfo {
    pub fn new(code: u16, reason: impl Into<String>) -> Self {
        Self {
            code,
            reason: reason.into(),
        }
    }
}

/// One received frame or close notification from an [`InteractionsReceiver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransportRecv {
    Text(String),
    Binary(Vec<u8>),
    Closed(CloseInfo),
}

/// Outbound half of a full-duplex Interactions transport.
pub trait InteractionsSender: Send + Sync {
    fn send_text<'a>(&'a self, text: String) -> BoxFuture<'a, Result<(), ProviderError>>;
    fn close<'a>(&'a self) -> BoxFuture<'a, ()>;
}

/// Inbound half of a full-duplex Interactions transport.
pub trait InteractionsReceiver: Send {
    fn recv<'a>(&'a mut self) -> BoxFuture<'a, Result<TransportRecv, CloseInfo>>;
}

/// Split full-duplex transport returned by [`InteractionsConnector::connect`].
pub struct TransportPair {
    pub sender: Arc<dyn InteractionsSender>,
    pub receiver: Box<dyn InteractionsReceiver>,
}

/// Connection parameters handed to an [`InteractionsConnector`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub max_size: usize,
    pub use_proxy: bool,
}

/// Factory for opening WebSocket legs (default: [`TungsteniteConnector`]).
pub trait InteractionsConnector: Send + Sync {
    fn connect<'a>(
        &'a self,
        req: ConnectRequest,
    ) -> BoxFuture<'a, Result<TransportPair, ProviderError>>;
}

struct TungsteniteSender {
    sink: AsyncMutex<WsSink>,
    api_key: String,
}

impl InteractionsSender for TungsteniteSender {
    fn send_text<'a>(&'a self, text: String) -> BoxFuture<'a, Result<(), ProviderError>> {
        Box::pin(async move {
            let mut sink = self.sink.lock().await;
            sink.send(WsMessage::Text(text.into())).await.map_err(|e| {
                ProviderError::Transport(redact(
                    &format!("Gemini Live WebSocket send failed: {e}"),
                    &[self.api_key.as_str()],
                ))
            })
        })
    }

    fn close<'a>(&'a self) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            let mut sink = self.sink.lock().await;
            let _ = sink.close().await;
        })
    }
}

struct TungsteniteReceiver {
    source: WsSource,
}

impl InteractionsReceiver for TungsteniteReceiver {
    fn recv<'a>(&'a mut self) -> BoxFuture<'a, Result<TransportRecv, CloseInfo>> {
        Box::pin(async move {
            loop {
                match self.source.next().await {
                    Some(Ok(WsMessage::Text(text))) => {
                        return Ok(TransportRecv::Text(text.to_string()));
                    }
                    Some(Ok(WsMessage::Binary(bytes))) => {
                        return Ok(TransportRecv::Binary(bytes.to_vec()));
                    }
                    Some(Ok(WsMessage::Ping(_) | WsMessage::Pong(_) | WsMessage::Frame(_))) => {
                        continue;
                    }
                    Some(Ok(WsMessage::Close(frame))) => {
                        let info = match frame {
                            Some(cf) => CloseInfo::new(u16::from(cf.code), cf.reason.trim()),
                            None => CloseInfo::default(),
                        };
                        return Ok(TransportRecv::Closed(info));
                    }
                    Some(Err(WsError::ConnectionClosed | WsError::AlreadyClosed)) | None => {
                        return Err(CloseInfo::default());
                    }
                    Some(Err(err)) => {
                        return Err(CloseInfo::new(1006, err.to_string()));
                    }
                }
            }
        })
    }
}

/// Default production connector powered by `tokio-tungstenite` + `rustls` webpki roots.
#[derive(Debug, Default)]
pub struct TungsteniteConnector;

impl InteractionsConnector for TungsteniteConnector {
    fn connect<'a>(
        &'a self,
        req: ConnectRequest,
    ) -> BoxFuture<'a, Result<TransportPair, ProviderError>> {
        Box::pin(async move {
            skyproto::transport::ensure_crypto_provider();
            let api_key = req
                .headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("x-goog-api-key"))
                .map(|(_, v)| v.as_str())
                .unwrap_or("");

            let mut http_req = req.url.as_str().into_client_request().map_err(|e| {
                ProviderError::Transport(redact(
                    &format!("invalid Gemini Live WebSocket URL: {e}"),
                    &[api_key],
                ))
            })?;
            for (k, v) in &req.headers {
                let name = HeaderName::from_bytes(k.as_bytes()).map_err(|e| {
                    ProviderError::Config(format!("invalid WebSocket header name '{k}': {e}"))
                })?;
                let val = HeaderValue::from_str(v).map_err(|e| {
                    ProviderError::Config(redact(
                        &format!("invalid WebSocket header value for '{k}': {e}"),
                        &[api_key],
                    ))
                })?;
                http_req.headers_mut().insert(name, val);
            }

            let ws_cfg = interactions_ws_config(req.max_size);
            let (ws, _resp) = connect_async_with_config(http_req, Some(ws_cfg), false)
                .await
                .map_err(|e| {
                    ProviderError::Transport(redact(
                        &format!("Gemini Live WebSocket connect failed: {e}"),
                        &[api_key],
                    ))
                })?;

            let (sink, source) = ws.split();
            Ok(TransportPair {
                sender: Arc::new(TungsteniteSender {
                    sink: AsyncMutex::new(sink),
                    api_key: api_key.to_string(),
                }),
                receiver: Box::new(TungsteniteReceiver { source }),
            })
        })
    }
}

// ============================================================================
// Configuration & Backend
// ============================================================================

/// Configuration for [`GeminiInteractionsBackend`].
#[derive(Clone)]
pub struct GeminiInteractionsConfig {
    pub model: String,
    pub api_key: Option<String>,
    pub base_url: String,
    pub thinking: Option<String>,
    pub voice: Option<String>,
    pub setup_timeout: Duration,
    pub keepalive_interval: Duration,
    pub max_edge: u32,
    pub clock: Option<Clock>,
    pub connector: Option<Arc<dyn InteractionsConnector>>,
    pub frame_scaler: Option<FrameScaler>,
}

impl std::fmt::Debug for GeminiInteractionsConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeminiInteractionsConfig")
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "[redacted]"))
            .field("base_url", &self.base_url)
            .field("thinking", &self.thinking)
            .field("voice", &self.voice)
            .field("setup_timeout", &self.setup_timeout)
            .field("keepalive_interval", &self.keepalive_interval)
            .field("max_edge", &self.max_edge)
            .finish()
    }
}

impl GeminiInteractionsConfig {
    /// Construct a default config for `gemini-live-duplex-1` with the given API key.
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            model: DEFAULT_MODEL.to_string(),
            api_key: Some(api_key.into()),
            base_url: DEFAULT_BASE_URL.to_string(),
            thinking: Some("low".to_string()),
            voice: None,
            setup_timeout: Duration::from_secs_f64(DEFAULT_SETUP_TIMEOUT_S),
            keepalive_interval: Duration::from_secs_f64(KEEPALIVE_S),
            max_edge: MAX_EDGE,
            clock: None,
            connector: None,
            frame_scaler: None,
        }
    }

    /// Construct a config with an optional API key (missing/empty triggers `ProviderError::Config`).
    pub fn with_optional_key(api_key: Option<String>) -> Self {
        Self {
            model: DEFAULT_MODEL.to_string(),
            api_key,
            base_url: DEFAULT_BASE_URL.to_string(),
            thinking: Some("low".to_string()),
            voice: None,
            setup_timeout: Duration::from_secs_f64(DEFAULT_SETUP_TIMEOUT_S),
            keepalive_interval: Duration::from_secs_f64(KEEPALIVE_S),
            max_edge: MAX_EDGE,
            clock: None,
            connector: None,
            frame_scaler: None,
        }
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    pub fn with_thinking(mut self, thinking: Option<String>) -> Self {
        self.thinking = thinking;
        self
    }

    pub fn with_voice(mut self, voice: Option<String>) -> Self {
        self.voice = voice;
        self
    }

    pub fn with_setup_timeout(mut self, timeout: Duration) -> Self {
        self.setup_timeout = timeout;
        self
    }

    pub fn with_keepalive_interval(mut self, interval: Duration) -> Self {
        self.keepalive_interval = interval;
        self
    }

    pub fn with_max_edge(mut self, max_edge: u32) -> Self {
        self.max_edge = max_edge;
        self
    }

    pub fn with_clock(mut self, clock: Clock) -> Self {
        self.clock = Some(clock);
        self
    }

    pub fn with_connector(mut self, connector: Arc<dyn InteractionsConnector>) -> Self {
        self.connector = Some(connector);
        self
    }

    pub fn with_frame_scaler(mut self, scaler: FrameScaler) -> Self {
        self.frame_scaler = Some(scaler);
        self
    }
}

struct BackendState {
    system: String,
    tools: Vec<ToolSpec>,
    interaction_id: Option<String>,
    last_audio: f64,
    last_send_at: Option<f64>,
    reconnects: u64,
    frames_sent: u64,
    dropped_text: u64,
    pending: VecDeque<Value>,
    ready_events: VecDeque<LiveEvent>,
    mapper: EventMapper,
    events_done: bool,
}

impl BackendState {
    fn new(api_key: String) -> Self {
        Self {
            system: String::new(),
            tools: Vec::new(),
            interaction_id: None,
            last_audio: -1e9,
            last_send_at: None,
            reconnects: 0,
            frames_sent: 0,
            dropped_text: 0,
            pending: VecDeque::new(),
            ready_events: VecDeque::new(),
            mapper: EventMapper::new(api_key),
            events_done: false,
        }
    }
}

/// Full-duplex Gemini Live Interactions WebSocket backend (`gemini-live-duplex-1` / `gemini-live-1`).
pub struct GeminiInteractionsBackend {
    model: String,
    name: String,
    api_key: String,
    url: String,
    thinking: Option<String>,
    voice: Option<String>,
    setup_timeout: Duration,
    keepalive_interval: Duration,
    max_edge: u32,
    clock: Clock,
    connector: Arc<dyn InteractionsConnector>,
    frame_scaler: Option<FrameScaler>,
    closed: Arc<AtomicBool>,
    sender: Arc<StdMutex<Option<Arc<dyn InteractionsSender>>>>,
    receiver: AsyncMutex<Option<Box<dyn InteractionsReceiver>>>,
    send_lock: Arc<AsyncMutex<()>>,
    keepalive: AsyncMutex<Option<JoinHandle<()>>>,
    state: Arc<StdMutex<BackendState>>,
}

impl GeminiInteractionsBackend {
    /// Maximum video frame rate accepted by Gemini Live Interactions (1 fps).
    pub const MAX_FPS: f64 = 1.0;
    /// Required PCM16LE input audio rate (16 kHz).
    pub const AUDIO_RATE: u32 = IN_RATE;
    /// Frames are a continuous video stream: keep them whole rather than sending crops.
    pub const PREFERS_CROPS: bool = false;

    /// Construct a new backend from `config`.
    ///
    /// Fails with [`ProviderError::Config`] if `api_key` is missing or empty.
    pub fn new(config: GeminiInteractionsConfig) -> Result<Self, ProviderError> {
        let api_key = config.api_key.unwrap_or_default();
        if api_key.trim().is_empty() {
            return Err(ProviderError::Config(
                "no Gemini API key (set GEMINI_API_KEY)".to_string(),
            ));
        }

        let raw_model = if config.model.trim().is_empty() {
            DEFAULT_MODEL
        } else {
            config.model.trim()
        };
        let model = raw_model
            .strip_prefix("models/")
            .unwrap_or(raw_model)
            .to_string();
        let name = format!("gemini-duplex:{model}");
        let url = ws_url(&config.base_url);
        let clock = config.clock.unwrap_or_else(default_clock);
        let connector = config
            .connector
            .unwrap_or_else(|| Arc::new(TungsteniteConnector));

        Ok(Self {
            model,
            name,
            url,
            thinking: config.thinking,
            voice: config.voice,
            setup_timeout: config.setup_timeout,
            keepalive_interval: config.keepalive_interval,
            max_edge: config.max_edge,
            clock,
            connector,
            frame_scaler: config.frame_scaler,
            closed: Arc::new(AtomicBool::new(false)),
            sender: Arc::new(StdMutex::new(None)),
            receiver: AsyncMutex::new(None),
            send_lock: Arc::new(AsyncMutex::new(())),
            keepalive: AsyncMutex::new(None),
            state: Arc::new(StdMutex::new(BackendState::new(api_key.clone()))),
            api_key,
        })
    }

    /// Model name (with any `"models/"` prefix stripped).
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Backend display name (`"gemini-duplex:<model>"`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Resolved WebSocket endpoint URL (`wss://.../v1beta/interactions/live`).
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Configured thinking level, if any.
    pub fn thinking(&self) -> Option<&str> {
        self.thinking.as_deref()
    }

    /// Configured speech voice, if any.
    pub fn voice(&self) -> Option<&str> {
        self.voice.as_deref()
    }

    /// Maximum screen frame rate accepted by this backend (`1.0`).
    pub fn max_fps(&self) -> f64 {
        Self::MAX_FPS
    }

    /// Input audio PCM16 sample rate (`16_000` Hz).
    pub fn audio_rate(&self) -> u32 {
        Self::AUDIO_RATE
    }

    /// Whether this backend prefers changed crops over whole frames (`false`).
    pub fn prefers_crops(&self) -> bool {
        Self::PREFERS_CROPS
    }

    /// Whether this model accepts mid-session text turns (`gemini-live-1` only).
    pub fn text_turns(&self) -> bool {
        TEXT_TURN_MODELS
            .iter()
            .any(|prefix| self.model.starts_with(prefix))
    }

    /// Whether the model listens while speaking and emits no server `interrupted` event.
    pub fn full_duplex(&self) -> bool {
        !self.text_turns()
    }

    /// Idle duration in seconds (always `0.0` because the keepalive stream never pauses).
    pub fn idle_s(&self) -> f64 {
        0.0
    }

    /// Current server-assigned interaction ID, if connected.
    pub fn interaction_id(&self) -> Option<String> {
        self.state.lock().unwrap().interaction_id.clone()
    }

    /// Number of successful seamless stream-leg reconnects (`interaction.connect`).
    pub fn reconnects(&self) -> u64 {
        self.state.lock().unwrap().reconnects
    }

    /// Total video frames sent over this backend.
    pub fn frames_sent(&self) -> u64 {
        self.state.lock().unwrap().frames_sent
    }

    /// Number of `send_text` calls dropped because the duplex model accepts no text turns.
    pub fn dropped_text(&self) -> u64 {
        self.state.lock().unwrap().dropped_text
    }

    /// Timestamp (from `clock`) of the most recent outbound WebSocket message.
    pub fn last_send_at(&self) -> Option<f64> {
        self.state.lock().unwrap().last_send_at
    }

    /// Stored system prompt from the most recent [`Self::connect`] call.
    pub fn system_prompt(&self) -> String {
        self.state.lock().unwrap().system.clone()
    }

    /// Stored tool declarations from the most recent [`Self::connect`] call.
    pub fn tools(&self) -> Vec<ToolSpec> {
        self.state.lock().unwrap().tools.clone()
    }

    fn current_sender(&self) -> Option<Arc<dyn InteractionsSender>> {
        self.sender.lock().unwrap().clone()
    }

    async fn open_leg(&self) -> Result<TransportPair, ProviderError> {
        let req = ConnectRequest {
            url: self.url.clone(),
            headers: vec![("x-goog-api-key".to_string(), self.api_key.clone())],
            max_size: MAX_WS_MESSAGE_BYTES,
            use_proxy: ws_proxy(&self.url),
        };
        self.connector.connect(req).await
    }

    async fn send_on(
        &self,
        tx: &Arc<dyn InteractionsSender>,
        payload: &Value,
    ) -> Result<(), ProviderError> {
        let raw = serde_json::to_string(payload)
            .map_err(|e| ProviderError::Transport(format!("failed to serialize event: {e}")))?;
        {
            let _guard = self.send_lock.lock().await;
            tx.send_text(raw).await?;
        }
        self.state.lock().unwrap().last_send_at = Some((self.clock)());
        Ok(())
    }

    async fn send_payload(&self, payload: &Value) -> Result<(), ProviderError> {
        let mut tx = self.current_sender();
        if tx.is_none() {
            if self.closed.load(Ordering::SeqCst) {
                return Err(ProviderError::Transport(
                    "Gemini Live WebSocket is not connected".to_string(),
                ));
            }
            for _ in 0..RECONNECT_SEND_WAIT_TICKS {
                tokio::time::sleep(Duration::from_millis(100)).await;
                tx = self.current_sender();
                if tx.is_some() || self.closed.load(Ordering::SeqCst) {
                    break;
                }
            }
        }
        let Some(tx) = tx else {
            return Err(ProviderError::Transport(
                "Gemini Live WebSocket is not connected".to_string(),
            ));
        };
        self.send_on(&tx, payload).await
    }

    async fn await_created(
        &self,
        rx: &mut dyn InteractionsReceiver,
    ) -> Result<Option<String>, ProviderError> {
        let api_key = self.api_key.clone();
        let state = Arc::clone(&self.state);
        let res = tokio::time::timeout(self.setup_timeout, async {
            loop {
                let frame = match rx.recv().await {
                    Ok(TransportRecv::Text(text)) => decode_events_str(&text)?,
                    Ok(TransportRecv::Binary(bytes)) => decode_events_bytes(&bytes)?,
                    Ok(TransportRecv::Closed(info)) | Err(info) => {
                        return Err(format_closed_error(&info, &api_key));
                    }
                };
                for ev in frame {
                    let kind = ev
                        .get("event_type")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    if kind == "error" {
                        return Err(ProviderError::Transport(format!(
                            "Gemini Live setup error: {}",
                            format_error_text(&ev, &api_key)
                        )));
                    }
                    if matches!(kind, "interaction.created" | "interaction.connected") {
                        let new_id = value_to_nonempty_string(ev.get("interaction_id"));
                        return Ok(new_id);
                    }
                    // Early output before `interaction.created`, delivered by `next_event()`.
                    state.lock().unwrap().pending.push_back(ev);
                }
            }
        })
        .await;

        match res {
            Ok(inner) => inner,
            Err(_) => Err(ProviderError::Transport(format!(
                "Gemini Live setup timed out after {:.1}s",
                self.setup_timeout.as_secs_f64()
            ))),
        }
    }

    /// Connect to the Gemini Live Interactions endpoint, create an unstored interaction,
    /// wait for `interaction.created`, and start the continuous silence keepalive task.
    pub async fn connect(&self, system: &str, tools: &[ToolSpec]) -> Result<(), ProviderError> {
        {
            let mut st = self.state.lock().unwrap();
            st.system = system.to_string();
            st.tools = tools.to_vec();
            st.events_done = false;
            st.pending.clear();
            st.ready_events.clear();
            st.mapper = EventMapper::new(self.api_key.clone());
        }
        self.closed.store(false, Ordering::SeqCst);

        let pair = match self.open_leg().await {
            Ok(p) => p,
            Err(err) => {
                self.close().await;
                return Err(err);
            }
        };

        let TransportPair {
            sender,
            mut receiver,
        } = pair;
        *self.sender.lock().unwrap() = Some(Arc::clone(&sender));

        let create_ev = create_event(
            &self.model,
            system,
            tools,
            self.thinking.as_deref(),
            self.voice.as_deref(),
        );
        let setup_res = async {
            self.send_on(&sender, &create_ev).await?;
            let id = self.await_created(receiver.as_mut()).await?;
            if let Some(id) = id {
                self.state.lock().unwrap().interaction_id = Some(id);
            }
            Ok::<(), ProviderError>(())
        }
        .await;

        if let Err(err) = setup_res {
            drop(receiver);
            self.close().await;
            return Err(err);
        }

        *self.receiver.lock().await = Some(receiver);
        self.spawn_keepalive().await;
        Ok(())
    }

    async fn spawn_keepalive(&self) {
        let mut handle_slot = self.keepalive.lock().await;
        if let Some(old) = handle_slot.take() {
            old.abort();
            let _ = old.await;
        }

        let closed = Arc::clone(&self.closed);
        let sender = Arc::clone(&self.sender);
        let send_lock = Arc::clone(&self.send_lock);
        let state = Arc::clone(&self.state);
        let clock = Arc::clone(&self.clock);
        let interval = self.keepalive_interval;
        let keepalive_s = interval.as_secs_f64();

        // 100 ms of zero PCM16 at 16 kHz = 3200 bytes (scaled to `keepalive_interval`).
        let silence_samples = ((IN_RATE as f64 * keepalive_s).round() as usize).max(1);
        let silence_b64 = BASE64_STANDARD.encode(vec![0u8; silence_samples * 2]);
        let silence_frame = serde_json::to_string(&json!({
            "event_type": "input.audio.append",
            "data": silence_b64,
        }))
        .unwrap_or_default();

        let task = tokio::spawn(async move {
            while !closed.load(Ordering::SeqCst) {
                tokio::time::sleep(interval).await;
                if closed.load(Ordering::SeqCst) {
                    break;
                }
                let now = (clock)();
                let last_audio = state.lock().unwrap().last_audio;
                let tx = sender.lock().unwrap().clone();
                if now - last_audio >= keepalive_s
                    && let Some(tx) = tx
                {
                    let sent = {
                        let _guard = send_lock.lock().await;
                        tx.send_text(silence_frame.clone()).await
                    };
                    if sent.is_ok() {
                        state.lock().unwrap().last_send_at = Some((clock)());
                    }
                }
            }
        });
        *handle_slot = Some(task);
    }

    async fn reconnect_locked(&self, rx_slot: &mut Option<Box<dyn InteractionsReceiver>>) -> bool {
        if self.closed.load(Ordering::SeqCst) {
            return false;
        }
        let Some(interaction_id) = self.state.lock().unwrap().interaction_id.clone() else {
            return false;
        };

        let old_sender = self.sender.lock().unwrap().take();
        *rx_slot = None;
        if let Some(old) = old_sender {
            old.close().await;
        }

        let Ok(TransportPair {
            sender: new_sender,
            receiver: mut new_receiver,
        }) = self.open_leg().await
        else {
            return false;
        };

        let payload = json!({
            "event_type": "interaction.connect",
            "id": interaction_id,
        });
        if self.send_on(&new_sender, &payload).await.is_err() {
            new_sender.close().await;
            return false;
        }

        let Ok(new_id) = self.await_created(new_receiver.as_mut()).await else {
            new_sender.close().await;
            return false;
        };

        {
            let mut st = self.state.lock().unwrap();
            if let Some(id) = new_id {
                st.interaction_id = Some(id);
            }
            st.reconnects += 1;
        }
        *self.sender.lock().unwrap() = Some(new_sender);
        *rx_slot = Some(new_receiver);
        true
    }

    /// Send a mono PCM16LE audio chunk, resampling to 16 kHz if `rate != IN_RATE`.
    pub async fn send_audio(&self, pcm: &[u8], rate: u32) -> Result<(), ProviderError> {
        if pcm.is_empty() {
            return Ok(());
        }
        self.state.lock().unwrap().last_audio = (self.clock)();
        let resampled;
        let audio_bytes = if rate == IN_RATE || pcm.len() < 2 || rate == 0 {
            pcm
        } else {
            resampled = resample_pcm16(pcm, rate, IN_RATE);
            &resampled
        };
        let data = BASE64_STANDARD.encode(audio_bytes);
        self.send_payload(&json!({
            "event_type": "input.audio.append",
            "data": data,
        }))
        .await
    }

    /// Send a screen JPEG frame (scaled to [`MAX_EDGE`] via `frame_scaler` if configured).
    pub async fn send_frame(&self, frame: &Frame, _note: &str) -> Result<bool, ProviderError> {
        let scaled;
        let jpeg = if self.max_edge == 0 || frame.width.max(frame.height) <= self.max_edge {
            frame.jpeg.as_slice()
        } else {
            let (dst_w, dst_h) = scaled_dimensions(frame.width, frame.height, self.max_edge);
            if let Some(scale_fn) = self.frame_scaler.as_ref() {
                scaled = scale_fn(&frame.jpeg, frame.width, frame.height, dst_w, dst_h);
                scaled.as_slice()
            } else {
                debug!(
                    src_w = frame.width,
                    src_h = frame.height,
                    dst_w,
                    dst_h,
                    "frame exceeds max_edge without a configured FrameScaler; sending original JPEG"
                );
                frame.jpeg.as_slice()
            }
        };
        let data = BASE64_STANDARD.encode(jpeg);
        self.send_payload(&json!({
            "event_type": "input.video.append",
            "mime_type": "image/jpeg",
            "stream_id": "screen",
            "data": data,
        }))
        .await?;
        self.state.lock().unwrap().frames_sent += 1;
        Ok(true)
    }

    /// Send a mid-session text turn.
    ///
    /// On full-duplex models (where [`Self::text_turns`] is `false`), text turns cannot reach
    /// the model: this increments [`Self::dropped_text`] and returns `Ok(())`.
    pub async fn send_text(&self, text: &str) -> Result<(), ProviderError> {
        if text.is_empty() {
            return Ok(());
        }
        if !self.text_turns() {
            self.state.lock().unwrap().dropped_text += 1;
            return Ok(());
        }
        self.send_payload(&json!({
            "event_type": "input",
            "content": [{ "type": "text", "text": text }],
        }))
        .await
    }

    /// Send the result of a completed function call back to the interaction.
    ///
    /// Sets `"is_error": true` when `result["ok"] == false`.
    pub async fn send_tool_result(
        &self,
        call_id: &str,
        name: &str,
        result: &Value,
    ) -> Result<(), ProviderError> {
        let mut ev = Map::new();
        ev.insert(
            "event_type".to_string(),
            Value::String("function_result".to_string()),
        );
        ev.insert("call_id".to_string(), Value::String(call_id.to_string()));
        ev.insert("name".to_string(), Value::String(name.to_string()));
        ev.insert("result".to_string(), result.clone());
        if result.get("ok").and_then(Value::as_bool) == Some(false) {
            ev.insert("is_error".to_string(), Value::Bool(true));
        }
        self.send_payload(&Value::Object(ev)).await
    }

    /// Yield the next [`LiveEvent`] from the session, returning `None` after [`LiveEvent::Closed`].
    ///
    /// Transparently reattaches to the same interaction via `interaction.connect` when the
    /// server drains a stream leg (`interaction.requires_reconnection` or leg close).
    pub async fn next_event(&self) -> Option<LiveEvent> {
        let mut rx_guard = self.receiver.lock().await;
        loop {
            // 1. Drain any already-mapped events first (never drop multi-event batches).
            {
                let mut st = self.state.lock().unwrap();
                if st.events_done {
                    return None;
                }
                if let Some(ev) = st.ready_events.pop_front() {
                    if matches!(ev, LiveEvent::Closed) {
                        st.events_done = true;
                    }
                    return Some(ev);
                }
            }

            // 2. Drain any queued raw server events.
            let next_raw = self.state.lock().unwrap().pending.pop_front();
            if let Some(ev) = next_raw {
                let kind = ev
                    .get("event_type")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if kind == "interaction.requires_reconnection" {
                    if !self.closed.load(Ordering::SeqCst)
                        && self.reconnect_locked(&mut rx_guard).await
                    {
                        continue;
                    }
                    continue;
                }
                let mut st = self.state.lock().unwrap();
                let mapped = st.mapper.map_event(&ev);
                for out in mapped {
                    st.ready_events.push_back(out);
                }
                continue;
            }

            // 3. Receive the next WebSocket frame from the active leg.
            let Some(rx) = rx_guard.as_mut() else {
                let mut st = self.state.lock().unwrap();
                st.events_done = true;
                return Some(LiveEvent::Closed);
            };

            let recv_res = rx.recv().await;
            match recv_res {
                Ok(TransportRecv::Text(text)) => match decode_events_str(&text) {
                    Ok(batch) => {
                        let mut st = self.state.lock().unwrap();
                        for ev in batch {
                            st.pending.push_back(ev);
                        }
                    }
                    Err(err) => {
                        self.state
                            .lock()
                            .unwrap()
                            .ready_events
                            .push_back(LiveEvent::Error {
                                text: redact(&err.to_string(), &[self.api_key.as_str()]),
                            });
                    }
                },
                Ok(TransportRecv::Binary(bytes)) => match decode_events_bytes(&bytes) {
                    Ok(batch) => {
                        let mut st = self.state.lock().unwrap();
                        for ev in batch {
                            st.pending.push_back(ev);
                        }
                    }
                    Err(err) => {
                        self.state
                            .lock()
                            .unwrap()
                            .ready_events
                            .push_back(LiveEvent::Error {
                                text: redact(&err.to_string(), &[self.api_key.as_str()]),
                            });
                    }
                },
                Ok(TransportRecv::Closed(info)) | Err(info) => {
                    if !self.closed.load(Ordering::SeqCst)
                        && self.reconnect_locked(&mut rx_guard).await
                    {
                        continue;
                    }
                    let mut st = self.state.lock().unwrap();
                    if !self.closed.load(Ordering::SeqCst) {
                        st.ready_events.push_back(LiveEvent::Error {
                            text: closed_error_message(&info, &self.api_key),
                        });
                    }
                    st.ready_events.push_back(LiveEvent::Closed);
                }
            }
        }
    }

    /// Drain all remaining [`LiveEvent`]s until [`LiveEvent::Closed`] (inclusive).
    pub async fn collect_events(&self) -> Vec<LiveEvent> {
        let mut out = Vec::new();
        while let Some(ev) = self.next_event().await {
            let is_closed = matches!(ev, LiveEvent::Closed);
            out.push(ev);
            if is_closed {
                break;
            }
        }
        out
    }

    /// Gracefully close the session: stop keepalive, send `interaction.complete` (2 s timeout),
    /// and shut down the WebSocket transport.
    pub async fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);

        if let Some(handle) = self.keepalive.lock().await.take() {
            handle.abort();
            let _ = handle.await;
        }

        let tx = self.sender.lock().unwrap().take();
        if let Some(tx) = tx {
            let complete = json!({ "event_type": "interaction.complete" }).to_string();
            let _ = tokio::time::timeout(Duration::from_secs_f64(CLOSE_NOTIFY_TIMEOUT_S), async {
                let _guard = self.send_lock.lock().await;
                let _ = tx.send_text(complete).await;
            })
            .await;
            tx.close().await;
        }

        if let Ok(mut rx_guard) = self.receiver.try_lock() {
            *rx_guard = None;
        }
    }
}

/// Factory function mirroring `freefall.live.interactions.create`.
///
/// Duplex turn-taking is automatic (no VAD `silence_ms` knob) and replies are always voiced
/// (no `speak` toggle). Empty `model` / `base_url` fall back to [`DEFAULT_MODEL`] /
/// [`DEFAULT_BASE_URL`].
pub fn create(
    model: Option<&str>,
    api_key: Option<String>,
    base_url: Option<&str>,
    thinking: Option<String>,
    voice: Option<String>,
) -> Result<GeminiInteractionsBackend, ProviderError> {
    let model_name = model
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_MODEL);
    let url = base_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_BASE_URL);
    let cfg = GeminiInteractionsConfig::with_optional_key(api_key)
        .with_model(model_name)
        .with_base_url(url)
        .with_thinking(thinking)
        .with_voice(voice);
    GeminiInteractionsBackend::new(cfg)
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use tokio::sync::mpsc;

    const TEST_KEY: &str = "synthetic-gemini-key-123";

    fn pcm_samples(count: usize, value: i16) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 2);
        for _ in 0..count {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    fn sample_tools() -> Vec<ToolSpec> {
        vec![
            ToolSpec::new(
                "act",
                "Run command lines",
                json!({
                    "type": "object",
                    "properties": { "lines": { "type": "array", "items": { "type": "string" } } },
                    "required": ["lines"]
                }),
            ),
            ToolSpec::new(
                "find",
                "Locate an element",
                json!({
                    "type": "object",
                    "properties": { "target": { "type": "string" } },
                    "required": ["target"]
                }),
            ),
        ]
    }

    // ---- Offline FakeSocket & Connector (mirrors test_live_duplex.py) ------

    type InboundRxSlot =
        StdMutex<Option<mpsc::UnboundedReceiver<Option<Result<TransportRecv, CloseInfo>>>>>;

    struct FakeSocket {
        sent: Arc<StdMutex<Vec<Value>>>,
        inbound_tx: mpsc::UnboundedSender<Option<Result<TransportRecv, CloseInfo>>>,
        inbound_rx: InboundRxSlot,
    }

    impl FakeSocket {
        fn new(script: Vec<Value>, created: bool, close_after: bool) -> Arc<Self> {
            let (tx, rx) = mpsc::unbounded_channel();
            if created {
                let _ = tx.send(Some(Ok(TransportRecv::Text(
                    json!({"event_type": "interaction.created", "interaction_id": "int_1"})
                        .to_string(),
                ))));
            }
            for ev in script {
                let _ = tx.send(Some(Ok(TransportRecv::Text(ev.to_string()))));
            }
            if close_after {
                let _ = tx.send(None);
            }
            Arc::new(Self {
                sent: Arc::new(StdMutex::new(Vec::new())),
                inbound_tx: tx,
                inbound_rx: StdMutex::new(Some(rx)),
            })
        }

        fn with_raw_frames(frames: Vec<Result<TransportRecv, CloseInfo>>) -> Arc<Self> {
            let (tx, rx) = mpsc::unbounded_channel();
            for frame in frames {
                let _ = tx.send(Some(frame));
            }
            Arc::new(Self {
                sent: Arc::new(StdMutex::new(Vec::new())),
                inbound_tx: tx,
                inbound_rx: StdMutex::new(Some(rx)),
            })
        }

        fn sent(&self) -> Vec<Value> {
            self.sent.lock().unwrap().clone()
        }

        fn kinds(&self) -> Vec<String> {
            self.sent
                .lock()
                .unwrap()
                .iter()
                .filter_map(|v| {
                    v.get("event_type")
                        .and_then(Value::as_str)
                        .map(String::from)
                })
                .collect()
        }

        fn into_pair(self: &Arc<Self>) -> TransportPair {
            let rx = self
                .inbound_rx
                .lock()
                .unwrap()
                .take()
                .expect("FakeSocket can only be connected once");
            TransportPair {
                sender: Arc::new(FakeSender {
                    sent: Arc::clone(&self.sent),
                    inbound_tx: self.inbound_tx.clone(),
                }),
                receiver: Box::new(FakeReceiver { rx }),
            }
        }
    }

    struct FakeSender {
        sent: Arc<StdMutex<Vec<Value>>>,
        inbound_tx: mpsc::UnboundedSender<Option<Result<TransportRecv, CloseInfo>>>,
    }

    impl InteractionsSender for FakeSender {
        fn send_text<'a>(&'a self, text: String) -> BoxFuture<'a, Result<(), ProviderError>> {
            Box::pin(async move {
                let val: Value = serde_json::from_str(&text)
                    .map_err(|e| ProviderError::Transport(format!("invalid JSON sent: {e}")))?;
                self.sent.lock().unwrap().push(val);
                Ok(())
            })
        }

        fn close<'a>(&'a self) -> BoxFuture<'a, ()> {
            Box::pin(async move {
                let _ = self.inbound_tx.send(None);
            })
        }
    }

    struct FakeReceiver {
        rx: mpsc::UnboundedReceiver<Option<Result<TransportRecv, CloseInfo>>>,
    }

    impl InteractionsReceiver for FakeReceiver {
        fn recv<'a>(&'a mut self) -> BoxFuture<'a, Result<TransportRecv, CloseInfo>> {
            Box::pin(async move {
                match self.rx.recv().await {
                    Some(Some(item)) => item,
                    Some(None) | None => Ok(TransportRecv::Closed(CloseInfo::new(1000, ""))),
                }
            })
        }
    }

    struct MockConnector {
        sockets: StdMutex<VecDeque<Arc<FakeSocket>>>,
        calls: StdMutex<Vec<ConnectRequest>>,
    }

    impl MockConnector {
        fn new(sockets: Vec<Arc<FakeSocket>>) -> Arc<Self> {
            Arc::new(Self {
                sockets: StdMutex::new(sockets.into()),
                calls: StdMutex::new(Vec::new()),
            })
        }

        fn calls(&self) -> Vec<ConnectRequest> {
            self.calls.lock().unwrap().clone()
        }
    }

    impl InteractionsConnector for MockConnector {
        fn connect<'a>(
            &'a self,
            req: ConnectRequest,
        ) -> BoxFuture<'a, Result<TransportPair, ProviderError>> {
            Box::pin(async move {
                self.calls.lock().unwrap().push(req);
                let sock =
                    self.sockets.lock().unwrap().pop_front().ok_or_else(|| {
                        ProviderError::Transport("no more mock sockets".to_string())
                    })?;
                Ok(sock.into_pair())
            })
        }
    }

    fn make_test_backend(
        sockets: Vec<Arc<FakeSocket>>,
        model: &str,
    ) -> (GeminiInteractionsBackend, Arc<MockConnector>) {
        let conn = MockConnector::new(sockets);
        let cfg = GeminiInteractionsConfig::new(TEST_KEY)
            .with_model(model)
            .with_connector(Arc::clone(&conn) as Arc<dyn InteractionsConnector>);
        let backend = GeminiInteractionsBackend::new(cfg).expect("backend");
        (backend, conn)
    }

    // ---- Pure Function Unit Tests ------------------------------------------

    #[test]
    fn ws_url_derives_interactions_live_endpoint() {
        assert_eq!(
            ws_url(""),
            "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
        );
        assert_eq!(
            ws_url(DEFAULT_BASE_URL),
            "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
        );
        assert_eq!(
            ws_url("https://proxy.example.com/v1alpha/"),
            "wss://proxy.example.com/v1alpha/interactions/live"
        );
        assert_eq!(
            ws_url("http://127.0.0.1:8080/v1"),
            "ws://127.0.0.1:8080/v1/interactions/live"
        );
        assert_eq!(
            ws_url("wss://custom.host/v1beta/interactions/live"),
            "wss://custom.host/v1beta/interactions/live"
        );
        assert_eq!(
            ws_url("ws://localhost:9000/v1beta/interactions/live/"),
            "ws://localhost:9000/v1beta/interactions/live"
        );
        assert_eq!(
            ws_url("generativelanguage.googleapis.com"),
            "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
        );
    }

    #[test]
    fn ws_proxy_bypasses_loopback_hosts() {
        assert!(!ws_proxy("ws://localhost:8080/v1beta/interactions/live"));
        assert!(!ws_proxy("ws://127.0.0.1:9000/v1beta/interactions/live"));
        assert!(!ws_proxy("ws://[::1]:9000/v1beta/interactions/live"));
        assert!(!ws_proxy(
            "ws://app.localhost:9000/v1beta/interactions/live"
        ));
        assert!(ws_proxy(
            "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
        ));
    }

    #[test]
    fn create_event_shapes_payload_and_omits_empty_optionals() {
        let tools = sample_tools();
        let ev = create_event(
            DEFAULT_MODEL,
            "be brief",
            &tools,
            Some("low"),
            Some("Aoede"),
        );
        assert_eq!(ev["event_type"], "interaction.create");
        assert_eq!(ev["model"], "gemini-live-duplex-1");
        assert_eq!(ev["store"], false);
        assert_eq!(ev["system_instruction"], "be brief");
        assert_eq!(
            ev["generation_config"]["audio_config"]["input_stream"],
            "audio/pcm;rate=16000"
        );
        assert_eq!(ev["generation_config"]["thinking_level"], "low");
        assert_eq!(
            ev["generation_config"]["speech_config"],
            json!([{ "voice": "Aoede" }])
        );
        let arr = ev["tools"].as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["type"], "function");
        assert_eq!(arr[0]["name"], "act");

        // Minimal form omits system_instruction, tools, thinking_level, speech_config.
        let minimal = create_event("gemini-live-1", "", &[], None, None);
        assert!(minimal.get("system_instruction").is_none());
        assert!(minimal.get("tools").is_none());
        assert!(minimal["generation_config"].get("thinking_level").is_none());
        assert!(minimal["generation_config"].get("speech_config").is_none());
    }

    #[test]
    fn scaled_dimensions_and_fit_frame_respect_max_edge() {
        assert_eq!(scaled_dimensions(2560, 1600, MAX_EDGE), (1280, 800));
        assert_eq!(scaled_dimensions(1600, 2560, MAX_EDGE), (800, 1280));
        assert_eq!(scaled_dimensions(640, 400, MAX_EDGE), (640, 400));
        assert_eq!(scaled_dimensions(1280, 720, MAX_EDGE), (1280, 720));

        let calls = Arc::new(AtomicUsize::new(0));
        let calls_clone = Arc::clone(&calls);
        let scaler: FrameScaler = Arc::new(move |_bytes, _sw, _sh, dw, dh| {
            calls_clone.fetch_add(1, Ordering::SeqCst);
            format!("scaled:{dw}x{dh}").into_bytes()
        });

        let small = Frame::new(b"small-jpeg".to_vec(), 640, 400, 0.0);
        assert_eq!(
            fit_frame_with(&small, MAX_EDGE, Some(&scaler)),
            b"small-jpeg"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        let large = Frame::new(b"large-jpeg".to_vec(), 2560, 1600, 1.0);
        assert_eq!(
            fit_frame_with(&large, MAX_EDGE, Some(&scaler)),
            b"scaled:1280x800"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Without scaler, fit_frame passes bytes through cleanly.
        assert_eq!(fit_frame(&large, MAX_EDGE), b"large-jpeg");
    }

    #[test]
    fn resample_pcm16_downsamples_24khz_to_16khz() {
        let in_pcm = pcm_samples(960, 1000); // 40 ms at 24 kHz
        let out_pcm = resample_pcm16(&in_pcm, 24_000, IN_RATE);
        assert_eq!(out_pcm.len(), 640 * 2);
        // Constant DC level stays 1000.
        for chunk in out_pcm.as_chunks::<2>().0 {
            assert_eq!(i16::from_le_bytes([chunk[0], chunk[1]]), 1000);
        }
        // Same rate is identity.
        assert_eq!(resample_pcm16(&in_pcm, 16_000, 16_000), in_pcm);
    }

    #[test]
    fn usage_from_and_cost_calculation() {
        let u1 = usage_from(&json!({"input_tokens": 100, "output_tokens": 20}));
        assert_eq!(u1.in_text, 100);
        assert_eq!(u1.out_text, 20);

        let u2 = usage_from(&json!({"total_input_tokens": 500, "total_output_tokens": 50}));
        assert_eq!(u2.in_text, 500);
        assert_eq!(u2.out_text, 50);

        let delta = u2.delta_since(&u1);
        assert_eq!(delta.in_text, 400);
        assert_eq!(delta.out_text, 30);
        assert_eq!(delta.total(), 430);

        let duplex_cost = Usage {
            in_text: 1_000_000,
            out_text: 1_000_000,
            ..Usage::default()
        }
        .cost(DEFAULT_MODEL);
        assert!((duplex_cost - 9.0).abs() < 1e-9);
    }

    #[test]
    fn factory_create_requires_key_and_strips_models_prefix() {
        let err = create(None, None, None, None, None)
            .err()
            .expect("missing key must fail");
        assert!(err.to_string().contains("GEMINI_API_KEY"));

        let b = create(
            Some("models/gemini-live-duplex-1"),
            Some(TEST_KEY.to_string()),
            None,
            Some("low".to_string()),
            None,
        )
        .unwrap();
        assert_eq!(b.model(), "gemini-live-duplex-1");
        assert_eq!(b.name(), "gemini-duplex:gemini-live-duplex-1");
        assert_eq!(
            b.url(),
            "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
        );
        assert!(b.full_duplex());
        assert!(!b.text_turns());
        assert_eq!(b.idle_s(), 0.0);

        let live1 = create(
            Some("gemini-live-1"),
            Some(TEST_KEY.to_string()),
            None,
            None,
            None,
        )
        .unwrap();
        assert!(!live1.full_duplex());
        assert!(live1.text_turns());
    }

    // ---- Async Protocol Tests (mirroring test_live_duplex.py) --------------

    #[tokio::test]
    async fn connect_creates_unstored_interaction_with_tools_and_closes_cleanly() {
        let sock = FakeSocket::new(vec![], true, false);
        let (b, conn) = make_test_backend(vec![Arc::clone(&sock)], DEFAULT_MODEL);
        let tools = sample_tools();

        b.connect("be brief", &tools).await.unwrap();
        assert_eq!(b.interaction_id().as_deref(), Some("int_1"));
        b.close().await;

        let sent = sock.sent();
        let create = &sent[0];
        assert_eq!(create["event_type"], "interaction.create");
        assert_eq!(create["model"], "gemini-live-duplex-1");
        assert_eq!(create["store"], false);
        assert_eq!(create["system_instruction"], "be brief");
        let sent_tools = create["tools"].as_array().unwrap();
        assert_eq!(sent_tools.len(), tools.len());
        assert!(sent_tools.iter().all(|t| t["type"] == "function"));
        assert_eq!(
            create["generation_config"]["audio_config"]["input_stream"],
            "audio/pcm;rate=16000"
        );
        // API key must travel in header only, never in JSON frames.
        assert!(!serde_json::to_string(&sent).unwrap().contains(TEST_KEY));
        let calls = conn.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].headers,
            vec![("x-goog-api-key".to_string(), TEST_KEY.to_string())]
        );
        assert_eq!(calls[0].max_size, MAX_WS_MESSAGE_BYTES);
        assert_eq!(
            sock.kinds().last().map(String::as_str),
            Some("interaction.complete")
        );
    }

    #[tokio::test]
    async fn setup_error_is_reported_without_leaking_key() {
        let sock = FakeSocket::new(
            vec![json!({
                "event_type": "error",
                "error": {
                    "code": "PERMISSION_DENIED",
                    "message": format!("bad {TEST_KEY}")
                }
            })],
            false,
            false,
        );
        let (b, _) = make_test_backend(vec![sock], DEFAULT_MODEL);
        let err = b.connect("", &sample_tools()).await.unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("PERMISSION_DENIED"), "got: {msg}");
        assert!(!msg.contains(TEST_KEY), "leaked key in: {msg}");
    }

    #[tokio::test]
    async fn silence_keepalive_keeps_audio_stream_unbroken() {
        let sock = FakeSocket::new(vec![], true, false);
        let conn = MockConnector::new(vec![Arc::clone(&sock)]);
        let cfg = GeminiInteractionsConfig::new(TEST_KEY)
            .with_keepalive_interval(Duration::from_millis(40))
            .with_connector(conn as Arc<dyn InteractionsConnector>);
        let b = GeminiInteractionsBackend::new(cfg).unwrap();

        b.connect("", &sample_tools()).await.unwrap();

        // Wait until at least two zero-PCM keepalives are emitted.
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let count = sock
                .sent()
                .iter()
                .filter(|e| e["event_type"] == "input.audio.append")
                .count();
            if count >= 2 {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for keepalives"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        let keep: Vec<Value> = sock
            .sent()
            .into_iter()
            .filter(|e| e["event_type"] == "input.audio.append")
            .collect();
        let first_pcm = BASE64_STANDARD
            .decode(keep[0]["data"].as_str().unwrap())
            .unwrap();
        assert!(first_pcm.iter().all(|&byte| byte == 0));
        // 40 ms at 16 kHz = 640 samples = 1280 bytes.
        assert_eq!(first_pcm.len(), 640 * 2);

        // While the mic streams faster than keepalive_interval, zero PCM is suppressed.
        let before = sock.sent().len();
        for _ in 0..5 {
            b.send_audio(&pcm_samples(960, 1000), 24_000).await.unwrap();
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        let zeros = sock.sent()[before..]
            .iter()
            .filter(|e| {
                e["event_type"] == "input.audio.append"
                    && e["data"]
                        .as_str()
                        .and_then(|d| BASE64_STANDARD.decode(d).ok())
                        .is_some_and(|pcm| pcm.iter().all(|&byte| byte == 0))
            })
            .count();
        assert!(zeros <= 1, "unexpected silence mixed in: {zeros}");

        b.close().await;
    }

    #[tokio::test]
    async fn send_audio_resamples_to_16khz_and_send_frame_scales_large_frames() {
        let sock = FakeSocket::new(vec![], true, false);
        let conn = MockConnector::new(vec![Arc::clone(&sock)]);
        let scaler: FrameScaler =
            Arc::new(|_bytes, _sw, _sh, dw, dh| format!("jpeg-{dw}x{dh}").into_bytes());
        let cfg = GeminiInteractionsConfig::new(TEST_KEY)
            .with_keepalive_interval(Duration::from_secs(60))
            .with_connector(conn as Arc<dyn InteractionsConnector>)
            .with_frame_scaler(scaler);
        let b = GeminiInteractionsBackend::new(cfg).unwrap();

        b.connect("", &sample_tools()).await.unwrap();
        b.send_audio(&pcm_samples(960, 1000), 24_000).await.unwrap();
        assert!(
            b.send_frame(&Frame::new(b"big".to_vec(), 2560, 1600, 0.0), "")
                .await
                .unwrap()
        );
        assert!(
            b.send_frame(&Frame::new(b"small".to_vec(), 640, 400, 1.0), "")
                .await
                .unwrap()
        );
        assert_eq!(b.frames_sent(), 2);
        b.close().await;

        let sent = sock.sent();
        let audio_ev = sent
            .iter()
            .find(|e| e["event_type"] == "input.audio.append")
            .unwrap();
        let audio_bytes = BASE64_STANDARD
            .decode(audio_ev["data"].as_str().unwrap())
            .unwrap();
        assert_eq!(audio_bytes.len(), 640 * 2);

        let videos: Vec<&Value> = sent
            .iter()
            .filter(|e| e["event_type"] == "input.video.append")
            .collect();
        assert_eq!(videos.len(), 2);
        assert_eq!(videos[0]["mime_type"], "image/jpeg");
        assert_eq!(videos[0]["stream_id"], "screen");
        assert_eq!(
            BASE64_STANDARD
                .decode(videos[0]["data"].as_str().unwrap())
                .unwrap(),
            b"jpeg-1280x800"
        );
        assert_eq!(
            BASE64_STANDARD
                .decode(videos[1]["data"].as_str().unwrap())
                .unwrap(),
            b"small"
        );
    }

    #[tokio::test]
    async fn server_events_map_to_full_live_event_sequence() {
        let script = vec![
            json!({"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"}),
            json!({"event_type": "output.transcript.delta", "transcript_id": "u1", "transcription_type": "interim", "text": "Op"}),
            json!({"event_type": "output.transcript.delta", "transcript_id": "u1", "text": " Open Safari"}),
            json!({"event_type": "output.transcript.stop", "transcript_id": "u1"}),
            json!({"event_type": "output.transcript.start", "transcript_id": "m1", "source": "model"}),
            json!({"event_type": "output.transcript.delta", "transcript_id": "m1", "text": " Opening Safari..."}),
            json!({"event_type": "output.audio.append", "data": BASE64_STANDARD.encode(pcm_samples(480, 1000))}),
            json!({"event_type": "function_call", "call_id": "c1", "name": "act", "arguments": {"lines": ["click @\"Safari\""]}}),
            json!({"event_type": "function_call", "call_id": "c2", "name": "find", "arguments": "{\"target\": \"field\"}"}),
            json!({"event_type": "step.start", "step": {"type": "function_call", "id": "c3", "name": "say", "arguments": {"text": "done"}}}),
            json!({"event_type": "output.transcript.stop", "transcript_id": "m1"}),
            json!({"event_type": "output.interrupted"}),
            json!({"event_type": "error", "error": {"code": "RESOURCE_EXHAUSTED", "message": format!("quota for {TEST_KEY}")}}),
            json!({"event_type": "interaction.completed"}),
        ];

        let sock = FakeSocket::new(script, true, false);
        let (b, _) = make_test_backend(vec![sock], DEFAULT_MODEL);
        b.connect("", &sample_tools()).await.unwrap();
        let evs = b.collect_events().await;
        b.close().await;

        let kinds: Vec<&str> = evs.iter().map(LiveEvent::kind).collect();
        assert_eq!(
            kinds,
            vec![
                "activity",
                "transcript_in",
                "transcript_in",
                "activity",
                "transcript_out",
                "audio_out",
                "tool_call",
                "tool_call",
                "tool_call",
                "turn_complete",
                "interrupted",
                "error",
                "closed",
            ]
        );

        assert_eq!(evs[0], LiveEvent::Activity { active: true });
        assert_eq!(
            evs[1],
            LiveEvent::TranscriptIn {
                text: " Open Safari".to_string(),
                final_utterance: false,
            }
        );
        assert_eq!(
            evs[2],
            LiveEvent::TranscriptIn {
                text: " Open Safari".to_string(),
                final_utterance: true,
            }
        );
        assert_eq!(evs[3], LiveEvent::Activity { active: false });

        match &evs[6] {
            LiveEvent::ToolCall {
                call_id,
                name,
                args,
            } => {
                assert_eq!(call_id, "c1");
                assert_eq!(name, "act");
                assert_eq!(args["lines"], json!(["click @\"Safari\""]));
            }
            other => panic!("expected tool_call, got {other:?}"),
        }
        match &evs[7] {
            LiveEvent::ToolCall { args, .. } => {
                assert_eq!(args["target"], "field");
            }
            other => panic!("expected tool_call, got {other:?}"),
        }
        match &evs[8] {
            LiveEvent::ToolCall {
                call_id,
                name,
                args,
            } => {
                assert_eq!(call_id, "c3");
                assert_eq!(name, "say");
                assert_eq!(args["text"], "done");
            }
            other => panic!("expected tool_call, got {other:?}"),
        }
        match &evs[11] {
            LiveEvent::Error { text } => {
                assert!(text.contains("RESOURCE_EXHAUSTED"));
                assert!(!text.contains(TEST_KEY));
            }
            other => panic!("expected error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn tool_results_and_text_turns_respect_model_capabilities() {
        let duplex_sock = FakeSocket::new(vec![], true, false);
        let live1_sock = FakeSocket::new(vec![], true, false);
        let (duplex, _) = make_test_backend(vec![Arc::clone(&duplex_sock)], DEFAULT_MODEL);
        let (live1, _) = make_test_backend(vec![Arc::clone(&live1_sock)], "gemini-live-1");

        for b in [&duplex, &live1] {
            b.connect("", &sample_tools()).await.unwrap();
            b.send_tool_result(
                "c1",
                "act",
                &json!({"ok": true, "done": ["click 1 2 (ok)"]}),
            )
            .await
            .unwrap();
            b.send_tool_result("c2", "act", &json!({"ok": false, "error": "denied: risk"}))
                .await
                .unwrap();
            b.send_text("[Freefall note] task ended").await.unwrap();
            b.close().await;
        }

        let results: Vec<Value> = duplex_sock
            .sent()
            .into_iter()
            .filter(|e| e["event_type"] == "function_result")
            .collect();
        assert_eq!(results.len(), 2);
        assert_eq!(
            results[0],
            json!({
                "event_type": "function_result",
                "call_id": "c1",
                "name": "act",
                "result": {"ok": true, "done": ["click 1 2 (ok)"]}
            })
        );
        assert_eq!(results[1]["is_error"], true);

        // Duplex drops text turns; gemini-live-1 forwards them.
        assert!(!duplex_sock.kinds().iter().any(|k| k == "input"));
        assert_eq!(duplex.dropped_text(), 1);
        let text_ev = live1_sock
            .sent()
            .into_iter()
            .find(|e| e["event_type"] == "input")
            .expect("gemini-live-1 must send input event");
        assert!(
            text_ev["content"][0]["text"]
                .as_str()
                .unwrap()
                .starts_with("[Freefall")
        );
    }

    #[tokio::test]
    async fn drained_stream_reattaches_to_same_interaction() {
        let first = FakeSocket::new(
            vec![json!({"event_type": "interaction.requires_reconnection"})],
            true,
            true,
        );
        let second = FakeSocket::new(
            vec![
                json!({"event_type": "interaction.connected"}),
                json!({"event_type": "function_call", "call_id": "c9", "name": "say", "arguments": {"text": "hi"}}),
                json!({"event_type": "interaction.completed"}),
            ],
            false,
            false,
        );

        let (b, conn) =
            make_test_backend(vec![Arc::clone(&first), Arc::clone(&second)], DEFAULT_MODEL);
        b.connect("", &sample_tools()).await.unwrap();
        let evs = b.collect_events().await;
        b.close().await;

        assert_eq!(
            second.sent()[0],
            json!({"event_type": "interaction.connect", "id": "int_1"})
        );
        assert_eq!(b.reconnects(), 1);
        assert_eq!(conn.calls().len(), 2);
        let kinds: Vec<&str> = evs.iter().map(LiveEvent::kind).collect();
        assert_eq!(kinds, vec!["tool_call", "closed"]);
    }

    #[tokio::test]
    async fn cumulative_usage_becomes_deltas() {
        let sock = FakeSocket::new(
            vec![
                json!({
                    "event_type": "interaction.status_update",
                    "status": "idle",
                    "usage": {"input_tokens": 100, "output_tokens": 10}
                }),
                json!({
                    "event_type": "interaction.status_update",
                    "status": "idle",
                    "usage": {"input_tokens": 150, "output_tokens": 30}
                }),
                json!({"event_type": "interaction.completed"}),
            ],
            true,
            false,
        );
        let (b, _) = make_test_backend(vec![sock], DEFAULT_MODEL);
        b.connect("", &sample_tools()).await.unwrap();
        let evs = b.collect_events().await;
        b.close().await;

        let pairs: Vec<(u64, u64)> = evs
            .into_iter()
            .filter_map(|ev| match ev {
                LiveEvent::Usage(u) => Some((u.in_text, u.out_text)),
                _ => None,
            })
            .collect();
        assert_eq!(pairs, vec![(100, 10), (50, 20)]);
    }

    #[tokio::test]
    async fn unexpected_close_when_reconnect_fails_emits_redacted_error_and_closed() {
        let sock = FakeSocket::with_raw_frames(vec![
            Ok(TransportRecv::Text(
                json!({"event_type": "interaction.created", "interaction_id": "int_7"}).to_string(),
            )),
            Ok(TransportRecv::Closed(CloseInfo::new(
                1011,
                format!("server error for {TEST_KEY}"),
            ))),
        ]);
        let (b, _) = make_test_backend(vec![sock], DEFAULT_MODEL);
        b.connect("", &sample_tools()).await.unwrap();
        let evs = b.collect_events().await;
        b.close().await;

        assert_eq!(evs.len(), 2);
        match &evs[0] {
            LiveEvent::Error { text } => {
                assert!(text.contains("code=1011"));
                assert!(!text.contains(TEST_KEY));
            }
            other => panic!("expected error, got {other:?}"),
        }
        assert_eq!(evs[1], LiveEvent::Closed);
    }

    #[tokio::test]
    async fn early_events_before_interaction_created_are_preserved() {
        let sock = FakeSocket::new(
            vec![
                json!({"event_type": "output.transcript.start", "transcript_id": "m0", "source": "model"}),
                json!({"event_type": "output.transcript.delta", "transcript_id": "m0", "text": "Hello!"}),
                json!({"event_type": "interaction.created", "interaction_id": "int_early"}),
                json!({"event_type": "interaction.completed"}),
            ],
            false,
            false,
        );
        let (b, _) = make_test_backend(vec![sock], DEFAULT_MODEL);
        b.connect("", &sample_tools()).await.unwrap();
        assert_eq!(b.interaction_id().as_deref(), Some("int_early"));
        let evs = b.collect_events().await;
        b.close().await;

        assert_eq!(
            evs,
            vec![
                LiveEvent::TranscriptOut {
                    text: "Hello!".to_string(),
                },
                LiveEvent::Closed,
            ]
        );
    }

    #[test]
    fn decode_events_handles_single_and_batched_envelopes() {
        let single = decode_events_str(r#"{"event_type":"output.interrupted"}"#).unwrap();
        assert_eq!(single.len(), 1);
        assert_eq!(single[0]["event_type"], "output.interrupted");

        let batch = decode_events_bytes(
            br#"{"events":[{"event_type":"output.interrupted"},"ignored",{"event_type":"interaction.canceled"}]}"#,
        )
        .unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[1]["event_type"], "interaction.canceled");
    }

    #[test]
    fn invalid_json_arguments_in_function_call_preserved_as_raw() {
        let mut mapper = EventMapper::new(TEST_KEY);
        let evs = mapper.map_event(&json!({
            "event_type": "function_call",
            "id": "fallback_id",
            "name": "act",
            "arguments": "{not-valid-json"
        }));
        assert_eq!(evs.len(), 1);
        match &evs[0] {
            LiveEvent::ToolCall {
                call_id,
                name,
                args,
            } => {
                assert_eq!(call_id, "fallback_id");
                assert_eq!(name, "act");
                assert_eq!(args["_raw"], "{not-valid-json");
            }
            other => panic!("expected tool_call, got {other:?}"),
        }
    }
}
