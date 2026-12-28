//! OpenAI Realtime bidirectional audio, screen-frame, and tool-call protocol & session client.
//!
//! Clean-room Rust implementation of Freefall's two OpenAI Realtime surfaces:
//! 1. [`OpenAIRealtimeBackend`] — persistent always-on WebSocket session with server VAD
//!    (barge-in cancels the reply), 24 kHz mono PCM16LE audio in/out, playback echo
//!    suppression ([`PlaybackMatch`]), screen-frame/crop context budgeting (`keep_images`),
//!    and function calling.
//! 2. [`OpenAIRealtimeTurnClient`] — single explicit-turn WebSocket client (`turn_detection: null`,
//!    optional finite PCM16LE utterance stream with `input_audio_buffer.commit`, 60 s per-read
//!    timeout, and [`StreamTiming`] telemetry).

use std::collections::BTreeMap;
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
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::header::AUTHORIZATION;
use tokio_tungstenite::tungstenite::http::{HeaderValue, Request};
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

use crate::ProviderError;
use crate::router::redact_provider_text;

/// Default OpenAI Realtime model for always-on and single-turn sessions.
pub const DEFAULT_MODEL: &str = "gpt-realtime-2.1";
/// Default OpenAI REST/Realtime API base URL.
pub const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
/// Default server VAD silence duration in milliseconds.
pub const DEFAULT_SILENCE_MS: u32 = 300;
/// Default input audio transcription model.
pub const DEFAULT_TRANSCRIBE_MODEL: &str = "gpt-4o-mini-transcribe";
/// Default steady-state screen frame rate (each image is billed on every reply).
pub const DEFAULT_MAX_FPS: f64 = 0.5;
/// Burst screen frame rate for changed crops immediately after an action.
pub const DEFAULT_BURST_FPS: f64 = 2.5;
/// Required PCM16LE sample rate for OpenAI Realtime audio (Hz).
pub const AUDIO_RATE_HZ: u32 = 24_000;
/// Default number of image conversation items retained in context.
pub const DEFAULT_KEEP_IMAGES: usize = 2;
/// Default vendor identifier.
pub const DEFAULT_VENDOR: &str = "openai";
/// Default server event kind carrying completed function calls.
pub const DEFAULT_FUNCTION_CALL_EVENT: &str = "response.output_item.done";
/// Maximum incoming WebSocket message / frame size (16 MiB).
pub const MAX_WS_MESSAGE_BYTES: usize = 16 << 20;
/// Per-receive timeout for single-turn [`OpenAIRealtimeTurnClient`] streaming.
pub const ONE_SHOT_RECV_TIMEOUT: Duration = Duration::from_secs(60);

const ECHO_RATE_HZ: usize = 24_000;
const ECHO_STRIDE: usize = 8; // 3 kHz after averaging
const ECHO_LAG_SECS: f64 = 0.4; // delivery, output buffering, and room echo
const ECHO_RESIDUAL: f64 = 0.02; // ~17 dB down; preserves soft "stop" barge-in
const ECHO_MAX_REF_BYTES: usize = 12 * 2 * ECHO_RATE_HZ; // 12 s = 576 KB
const ECHO_MIN_PACKET_BYTES: usize = 960; // 20 ms at 24 kHz PCM16
const ECHO_MAX_PACKET_BYTES: usize = 1920; // 40 ms at 24 kHz PCM16

type WsStream = WebSocketStream<MaybeTlsStream<TcpStream>>;
type WsSink = SplitSink<WsStream, WsMessage>;
type WsSource = SplitStream<WsStream>;

/// Tool/function specification advertised in `session.update`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RealtimeToolSpec {
    pub name: String,
    pub description: String,
    #[serde(default)]
    pub parameters: Value,
}

impl RealtimeToolSpec {
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }

    /// Serializes this tool into the OpenAI Realtime function tool schema.
    pub fn to_wire_value(&self) -> Value {
        json!({
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        })
    }
}

/// One captured, encoded screen frame (full screen or changed crop region).
#[derive(Debug, Clone, PartialEq)]
pub struct RealtimeFrame {
    pub bytes: Vec<u8>,
    pub mime: String,
    pub width: u32,
    pub height: u32,
    pub meta: BTreeMap<String, Value>,
}

impl RealtimeFrame {
    /// Creates a full-screen JPEG frame.
    pub fn jpeg(bytes: Vec<u8>, width: u32, height: u32) -> Self {
        Self {
            bytes,
            mime: "image/jpeg".to_string(),
            width,
            height,
            meta: BTreeMap::new(),
        }
    }

    /// Marks this frame as a crop relative to the most recent base frame.
    pub fn with_crop(mut self, crop_meta: Value) -> Self {
        self.meta.insert("crop".to_string(), crop_meta);
        self
    }

    /// Returns `true` if this frame represents a crop region (`"crop"` in `meta`).
    pub fn is_crop(&self) -> bool {
        self.meta.contains_key("crop")
    }

    /// Base64-encodes the raw image bytes.
    pub fn b64(&self) -> String {
        BASE64_STANDARD.encode(&self.bytes)
    }

    /// Formats the frame as a `data:<mime>;base64,<b64>` URI.
    pub fn data_url(&self) -> String {
        let b64_len = self.bytes.len().div_ceil(3) * 4;
        let mut out = String::with_capacity(13 + self.mime.len() + b64_len);
        out.push_str("data:");
        out.push_str(&self.mime);
        out.push_str(";base64,");
        BASE64_STANDARD.encode_string(&self.bytes, &mut out);
        out
    }

    /// Builds an OpenAI Realtime `input_image` content part.
    pub fn image_content(&self) -> Value {
        json!({
            "type": "input_image",
            "image_url": self.data_url(),
        })
    }
}

/// One chat message for single-turn [`OpenAIRealtimeTurnClient`] requests.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RealtimeMessage {
    pub role: String,
    pub content: String,
}

impl RealtimeMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }
}

/// Token counts by modality reported by OpenAI Realtime `response.done` events.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct LiveUsage {
    pub in_text: u64,
    pub in_audio: u64,
    pub in_image: u64,
    pub out_text: u64,
    pub out_audio: u64,
}

impl LiveUsage {
    /// Accumulates token counts from `other` into `self`.
    pub fn add(&mut self, other: &LiveUsage) {
        self.in_text += other.in_text;
        self.in_audio += other.in_audio;
        self.in_image += other.in_image;
        self.out_text += other.out_text;
        self.out_audio += other.out_audio;
    }

    /// Returns the total tokens across all modalities.
    pub fn total(&self) -> u64 {
        self.in_text + self.in_audio + self.in_image + self.out_text + self.out_audio
    }
}

/// Parses an OpenAI Realtime `response.usage` JSON object into [`LiveUsage`].
///
/// Falls back to top-level `input_tokens` / `output_tokens` as text tokens when
/// `input_token_details` / `output_token_details` are absent or empty.
pub fn usage_from_value(u: &Value) -> LiveUsage {
    let input_details = u.get("input_token_details").and_then(Value::as_object);
    let output_details = u.get("output_token_details").and_then(Value::as_object);

    let has_input_details = input_details.is_some_and(|m| !m.is_empty());
    let has_output_details = output_details.is_some_and(|m| !m.is_empty());

    let read_u64 = |map: Option<&Map<String, Value>>, key: &str| -> u64 {
        map.and_then(|m| m.get(key))
            .and_then(Value::as_u64)
            .unwrap_or(0)
    };

    let mut out = LiveUsage {
        in_text: read_u64(input_details, "text_tokens"),
        in_audio: read_u64(input_details, "audio_tokens"),
        in_image: read_u64(input_details, "image_tokens"),
        out_text: read_u64(output_details, "text_tokens"),
        out_audio: read_u64(output_details, "audio_tokens"),
    };

    if !has_input_details
        && let Some(n) = u.get("input_tokens").and_then(Value::as_u64)
        && n > 0
    {
        out.in_text = n;
    }
    if !has_output_details
        && let Some(n) = u.get("output_tokens").and_then(Value::as_u64)
        && n > 0
    {
        out.out_text = n;
    }
    out
}

/// Normalized event emitted by an OpenAI Realtime always-on session.
#[derive(Debug, Clone, PartialEq)]
pub enum LiveEvent {
    /// Assistant output text or output audio transcript delta.
    TranscriptOut { text: String },
    /// Assistant PCM16LE audio chunk (24 kHz mono).
    AudioOut { audio: Vec<u8> },
    /// User input audio transcription delta or final completed transcript.
    TranscriptIn {
        text: String,
        final_transcript: bool,
        item_id: Option<String>,
    },
    /// Input audio transcription failed for the given item; held calls should be refused.
    TranscriptFailed { item_id: Option<String> },
    /// Server VAD speech activity start (`active = true`) or stop (`active = false`).
    Activity {
        active: bool,
        item_id: Option<String>,
    },
    /// Completed function/tool call emitted by the model.
    ToolCall {
        call_id: String,
        name: String,
        args: Value,
    },
    /// Active response was cancelled (barge-in / interruption).
    Interrupted,
    /// Per-response modality token usage.
    Usage(LiveUsage),
    /// Server finished the current response turn (`response.done`).
    TurnComplete,
    /// Protocol, server, or transport error message.
    Error { text: String },
    /// Underlying WebSocket closed.
    Closed,
}

/// Wall-clock timing marks for a single-turn Realtime WebSocket request.
#[derive(Debug, Clone)]
pub struct StreamTiming {
    pub request_start: Instant,
    pub headers_at: Option<Instant>,
    pub first_token_at: Option<Instant>,
    pub done_at: Option<Instant>,
}

impl Default for StreamTiming {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamTiming {
    pub fn new() -> Self {
        Self {
            request_start: Instant::now(),
            headers_at: None,
            first_token_at: None,
            done_at: None,
        }
    }

    pub fn mark_headers(&mut self) {
        if self.headers_at.is_none() {
            self.headers_at = Some(Instant::now());
        }
    }

    pub fn mark_token(&mut self) {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
    }

    pub fn mark_done(&mut self) {
        self.done_at = Some(Instant::now());
    }

    pub fn headers_latency(&self) -> Option<Duration> {
        self.headers_at
            .map(|t| t.saturating_duration_since(self.request_start))
    }

    pub fn ttft(&self) -> Option<Duration> {
        self.first_token_at
            .map(|t| t.saturating_duration_since(self.request_start))
    }

    pub fn total_duration(&self) -> Option<Duration> {
        self.done_at
            .map(|t| t.saturating_duration_since(self.request_start))
    }
}

/// Linear resampler for mono PCM16LE audio.
///
/// Mirrors `freefall.live.base.resample_pcm16`: fast and sufficient for speech.
pub fn resample_pcm16(pcm: &[u8], src_rate: u32, dst_rate: u32) -> Vec<u8> {
    if src_rate == dst_rate || pcm.is_empty() || src_rate == 0 || dst_rate == 0 {
        return pcm.to_vec();
    }
    let sample_count = pcm.len() / 2;
    if sample_count == 0 {
        return Vec::new();
    }
    let chunks = pcm[..sample_count * 2].as_chunks::<2>().0;

    let out_len = (((sample_count as f64) * (dst_rate as f64) / (src_rate as f64)) as usize).max(1);
    let ratio = (src_rate as f64) / (dst_rate as f64);
    let mut out = Vec::with_capacity(out_len * 2);

    for i in 0..out_len {
        let x = (i as f64) * ratio;
        let j = x as usize;
        let f = x - (j as f64);
        let s0 = if j < sample_count {
            i16::from_le_bytes(chunks[j]) as f64
        } else {
            i16::from_le_bytes(chunks[sample_count - 1]) as f64
        };
        let s1 = if j + 1 < sample_count {
            i16::from_le_bytes(chunks[j + 1]) as f64
        } else {
            s0
        };
        let interpolated = (s0 + (s1 - s0) * f).clamp(i16::MIN as f64, i16::MAX as f64) as i16;
        out.extend_from_slice(&interpolated.to_le_bytes());
    }
    out
}

/// Conservative playback echo matcher for 24 kHz mono PCM16LE audio.
///
/// Matches incoming microphone packets against recent assistant playback and zeroes
/// a packet only when the residual after removing the scaled echo is at most 2% of
/// the packet energy (~17 dB down), ensuring a soft user "stop" still barges in.
/// Never retains user microphone audio.
#[derive(Debug, Clone, Default)]
pub struct PlaybackMatch {
    reference: Vec<u8>,
    end: f64,
    delay: Option<isize>,
}

impl PlaybackMatch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears all buffered playback reference audio and resets delay tracking.
    pub fn clear(&mut self) {
        self.reference.clear();
        self.end = 0.0;
        self.delay = None;
    }

    /// Appends a 24 kHz mono PCM16LE assistant playback chunk at monotonic time `now_secs`.
    pub fn append(&mut self, pcm: &[u8], now_secs: f64) {
        if pcm.is_empty() || !pcm.len().is_multiple_of(2) {
            return;
        }
        if now_secs > self.end + ECHO_LAG_SECS {
            self.clear();
        }
        self.end = self.end.max(now_secs) + (pcm.len() as f64) / (2.0 * ECHO_RATE_HZ as f64);
        self.reference.extend_from_slice(pcm);
        if self.reference.len() > ECHO_MAX_REF_BYTES {
            let excess = self.reference.len() - ECHO_MAX_REF_BYTES;
            self.reference.drain(..excess);
        }
    }

    /// Filters a 20–40 ms mic packet at monotonic time `now_secs`.
    ///
    /// Returns an all-zero buffer of the same length when the packet is confirmed to be
    /// pure playback echo; otherwise returns the original audio unchanged.
    pub fn filter(&mut self, pcm: &[u8], now_secs: f64) -> Vec<u8> {
        if now_secs > self.end + ECHO_LAG_SECS {
            self.clear();
        }
        if self.reference.is_empty()
            || pcm.len() < ECHO_MIN_PACKET_BYTES
            || pcm.len() > ECHO_MAX_PACKET_BYTES
            || !pcm.len().is_multiple_of(2)
        {
            return pcm.to_vec();
        }

        let remaining_samples =
            ((self.end - now_secs).max(0.0) * ECHO_RATE_HZ as f64).round() as usize;
        let remaining_bytes = remaining_samples.saturating_mul(2);
        if self.reference.len() < remaining_bytes {
            return pcm.to_vec();
        }
        let end = self.reference.len() - remaining_bytes;
        if end < pcm.len() {
            return pcm.to_vec();
        }
        let lag_bytes = ((ECHO_LAG_SECS * ECHO_RATE_HZ as f64) as usize) * 2;
        let start = end.saturating_sub(pcm.len() + lag_bytes);

        let mic = downsample_pcm16(pcm);
        let power = dot_i64(&mic, &mic);
        if power <= 0 {
            return pcm.to_vec();
        }
        let ref_ds = downsample_pcm16(&self.reference[start..end]);
        let n = mic.len();
        if ref_ds.len() < n {
            return pcm.to_vec();
        }

        let mut energy = dot_i64(&ref_ds[..n], &ref_ds[..n]);
        let expected = ((now_secs - self.end) * ECHO_RATE_HZ as f64).round() as isize
            + ((self.reference.len() - pcm.len()) / 2) as isize;
        let mut best: f64 = 0.76 * 0.76;
        let mut offset: Option<usize> = None;
        let jitter_samples = (ECHO_RATE_HZ / 40) as isize;

        for i in 0..=(ref_ds.len() - n) {
            if i > 0 {
                let add = ref_ds[i + n - 1];
                let sub = ref_ds[i - 1];
                energy += add * add - sub * sub;
            }
            if energy > power {
                let d = dot_i64(&mic, &ref_ds[i..i + n]) as f64;
                let mut score = (d * d) / ((power as f64) * (energy as f64));
                let candidate = start / 2 + i * ECHO_STRIDE;
                if let Some(prev_delay) = self.delay
                    && (expected - candidate as isize - prev_delay).abs() < jitter_samples
                {
                    score *= 1.08;
                }
                if score > best {
                    best = score;
                    offset = Some(candidate);
                }
            }
        }

        let Some(offset) = offset else {
            self.delay = None;
            return pcm.to_vec();
        };

        let delay = expected - offset as isize;
        let aligned = self
            .delay
            .is_some_and(|prev| (delay - prev).abs() < jitter_samples);
        self.delay = if best >= 0.85 * 0.85 {
            Some(delay)
        } else {
            None
        };
        let threshold: f64 = if aligned { 0.92 } else { 0.98 };
        let threshold_sq = threshold * threshold;

        let raw = decode_pcm16_i64(pcm);
        let target = dot_i64(&raw, &raw) as f64;
        if target <= 0.0 {
            return pcm.to_vec();
        }
        let first = offset.saturating_sub(ECHO_STRIDE / 2);
        let last = offset + ECHO_STRIDE / 2;
        let byte_start = first * 2;
        let byte_end = (last * 2 + pcm.len()).min(self.reference.len());
        if byte_start >= byte_end {
            return pcm.to_vec();
        }
        let ref_raw = decode_pcm16_i64(&self.reference[byte_start..byte_end]);
        if ref_raw.len() < raw.len() {
            return pcm.to_vec();
        }

        let mut strength_i64 = dot_i64(&ref_raw[..raw.len()], &ref_raw[..raw.len()]);
        for i in 0..=(ref_raw.len() - raw.len()) {
            if i > 0 {
                let add = ref_raw[i + raw.len() - 1];
                let sub = ref_raw[i - 1];
                strength_i64 += add * add - sub * sub;
            }
            let strength = strength_i64 as f64;
            if strength <= target {
                continue;
            }
            let part = &ref_raw[i..i + raw.len()];
            let d = dot_i64(&raw, part) as f64;
            let fit = d * d;
            let residual = target - fit / strength;
            if fit >= threshold_sq * strength * target && residual <= ECHO_RESIDUAL * target {
                return vec![0u8; pcm.len()];
            }
        }
        pcm.to_vec()
    }
}

fn decode_pcm16_i64(pcm: &[u8]) -> Vec<i64> {
    pcm.as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as i64)
        .collect()
}

fn downsample_pcm16(pcm: &[u8]) -> Vec<i64> {
    let chunks = pcm.as_chunks::<2>().0;
    if chunks.len() < ECHO_STRIDE {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(chunks.len() / ECHO_STRIDE);
    for group in chunks.as_chunks::<ECHO_STRIDE>().0 {
        let mut sum = 0i64;
        for c in group {
            sum += i16::from_le_bytes(*c) as i64;
        }
        out.push(sum);
    }
    out
}

fn dot_i64(a: &[i64], b: &[i64]) -> i64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Converts an OpenAI HTTP/WS base URL and model name into a validated Realtime WebSocket URL.
///
/// Enforces `wss://` for remote hosts; permits `ws://` only for loopback hosts
/// (`127.0.0.1`, `localhost`, `[::1]`) used in local testing or proxies.
pub fn realtime_ws_url(base_url: &str, model: &str) -> Result<String, ProviderError> {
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
        .map_err(|_| ProviderError::Config("Invalid OpenAI Realtime URL".into()))?;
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
            "OpenAI Realtime requires WSS or a loopback socket".into(),
        ));
    }
    Ok(())
}

/// Builds an authenticated WebSocket upgrade request with a sensitive `Authorization` header.
pub fn build_ws_request(ws_url: &str, api_key: &str) -> Result<Request<()>, ProviderError> {
    let parsed = reqwest::Url::parse(ws_url)
        .map_err(|_| ProviderError::Config("Invalid OpenAI Realtime URL".into()))?;
    validate_ws_url(&parsed)?;

    if api_key.trim().is_empty() {
        return Err(ProviderError::Config("no openai API key".into()));
    }

    let mut request = ws_url
        .into_client_request()
        .map_err(|_| ProviderError::Config("Invalid OpenAI Realtime URL".into()))?;
    let mut header = HeaderValue::from_str(&format!("Bearer {api_key}"))
        .map_err(|_| ProviderError::Config("Invalid OpenAI Authorization header".into()))?;
    header.set_sensitive(true);
    request.headers_mut().insert(AUTHORIZATION, header);
    Ok(request)
}

fn realtime_ws_config() -> WebSocketConfig {
    let mut cfg = WebSocketConfig::default();
    cfg.max_message_size = Some(MAX_WS_MESSAGE_BYTES);
    cfg.max_frame_size = Some(MAX_WS_MESSAGE_BYTES);
    cfg
}

/// Extracts a non-empty `item_id` from a server event, if present.
pub fn extract_item_id(ev: &Value) -> Option<String> {
    ev.get("item_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

/// Parses one raw JSON server event from OpenAI Realtime into zero or more [`LiveEvent`]s.
///
/// A single `response.done` message can expand into up to three events in order:
/// `[Interrupted (if cancelled), Usage (if usage present), TurnComplete]`.
pub fn parse_server_event(
    ev: &Value,
    function_call_event: &str,
    playback: Option<&mut PlaybackMatch>,
    now_secs: f64,
) -> Vec<LiveEvent> {
    let kind = ev.get("type").and_then(Value::as_str).unwrap_or("");
    let mut out = Vec::new();

    match kind {
        "response.output_text.delta" | "response.output_audio_transcript.delta" => {
            let text = ev
                .get("delta")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            out.push(LiveEvent::TranscriptOut { text });
        }
        "response.output_audio.delta" => {
            let b64 = ev.get("delta").and_then(Value::as_str).unwrap_or("");
            if let Ok(audio) = BASE64_STANDARD.decode(b64) {
                if let Some(pb) = playback {
                    pb.append(&audio, now_secs);
                }
                out.push(LiveEvent::AudioOut { audio });
            }
        }
        "conversation.item.input_audio_transcription.delta" => {
            let text = ev
                .get("delta")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            out.push(LiveEvent::TranscriptIn {
                text,
                final_transcript: false,
                item_id: None,
            });
        }
        "conversation.item.input_audio_transcription.completed" => {
            let text = ev
                .get("transcript")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            out.push(LiveEvent::TranscriptIn {
                text,
                final_transcript: true,
                item_id: extract_item_id(ev),
            });
        }
        "conversation.item.input_audio_transcription.failed" => {
            out.push(LiveEvent::TranscriptFailed {
                item_id: extract_item_id(ev),
            });
        }
        "input_audio_buffer.speech_started" => {
            out.push(LiveEvent::Activity {
                active: true,
                item_id: extract_item_id(ev),
            });
        }
        "input_audio_buffer.speech_stopped" => {
            out.push(LiveEvent::Activity {
                active: false,
                item_id: None,
            });
        }
        k if k == function_call_event => {
            let item = if kind == "response.output_item.done" {
                let Some(obj) = ev.get("item") else {
                    return out;
                };
                if obj.get("type").and_then(Value::as_str) != Some("function_call")
                    || obj.get("status").and_then(Value::as_str) != Some("completed")
                {
                    return out;
                }
                obj
            } else {
                ev
            };

            let raw_args = item.get("arguments").and_then(Value::as_str).unwrap_or("");
            let args = if raw_args.is_empty() {
                json!({})
            } else {
                serde_json::from_str::<Value>(raw_args)
                    .unwrap_or_else(|_| json!({ "_raw": raw_args }))
            };
            out.push(LiveEvent::ToolCall {
                call_id: item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                name: item
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                args,
            });
        }
        "response.done" => {
            let resp = ev.get("response");
            if resp.and_then(|r| r.get("status")).and_then(Value::as_str) == Some("cancelled") {
                if let Some(pb) = playback {
                    pb.clear();
                }
                out.push(LiveEvent::Interrupted);
            }
            if let Some(usage_val) = resp.and_then(|r| r.get("usage")).filter(|v| !v.is_null()) {
                out.push(LiveEvent::Usage(usage_from_value(usage_val)));
            }
            out.push(LiveEvent::TurnComplete);
        }
        "error" => {
            let err = ev.get("error");
            let text = err
                .and_then(|e| e.get("code"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    err.and_then(|e| e.get("message"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                })
                .unwrap_or("error")
                .to_string();
            out.push(LiveEvent::Error { text });
        }
        _ => {}
    }

    out
}

/// Configuration for [`OpenAIRealtimeBackend`].
#[derive(Debug, Clone)]
pub struct OpenAIRealtimeConfig {
    pub model: String,
    pub api_key: String,
    pub base_url: String,
    pub silence_ms: u32,
    pub speak: bool,
    pub transcribe: Option<String>,
    pub keep_images: usize,
    pub vendor: String,
    pub function_call_event: String,
}

impl OpenAIRealtimeConfig {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            model: DEFAULT_MODEL.to_string(),
            api_key: api_key.into(),
            base_url: DEFAULT_BASE_URL.to_string(),
            silence_ms: DEFAULT_SILENCE_MS,
            speak: false,
            transcribe: Some(DEFAULT_TRANSCRIBE_MODEL.to_string()),
            keep_images: DEFAULT_KEEP_IMAGES,
            vendor: DEFAULT_VENDOR.to_string(),
            function_call_event: DEFAULT_FUNCTION_CALL_EVENT.to_string(),
        }
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        let m = model.into();
        if !m.is_empty() {
            self.model = m;
        }
        self
    }

    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        let u = base_url.into();
        if !u.is_empty() {
            self.base_url = u.trim_end_matches('/').to_string();
        }
        self
    }

    pub fn with_silence_ms(mut self, silence_ms: u32) -> Self {
        self.silence_ms = silence_ms;
        self
    }

    pub fn with_speak(mut self, speak: bool) -> Self {
        self.speak = speak;
        self
    }

    pub fn with_transcribe(mut self, transcribe: Option<String>) -> Self {
        self.transcribe = transcribe;
        self
    }

    pub fn with_keep_images(mut self, keep_images: usize) -> Self {
        self.keep_images = keep_images.max(1);
        self
    }
}

/// Tracks active screen-image conversation items and crop-vs-full-frame rebase state.
#[derive(Debug, Clone)]
pub struct ImageContextBudget {
    images: Vec<String>,
    crops_since_full: usize,
    seq: u64,
    keep_images: usize,
    pub prefers_crops: bool,
    pub frames_sent: u64,
}

impl ImageContextBudget {
    pub fn new(keep_images: usize) -> Self {
        Self {
            images: Vec::new(),
            crops_since_full: 0,
            seq: 0,
            keep_images: keep_images.max(1),
            prefers_crops: true,
            frames_sent: 0,
        }
    }

    /// Resets conversation image state upon a fresh connection.
    ///
    /// Sets `prefers_crops = false` until the first full screen frame is sent.
    pub fn reset_for_new_session(&mut self) {
        self.images.clear();
        self.crops_since_full = 0;
        self.prefers_crops = false;
    }

    /// Active image item IDs currently retained in the conversation context.
    pub fn active_ids(&self) -> &[String] {
        &self.images
    }

    /// Plans the wire messages (`conversation.item.create` followed by zero or more
    /// `conversation.item.delete` messages) for `frame` and optional `note`.
    ///
    /// Returns `None` if `frame` is a crop when no full base image is present or
    /// crops are not currently preferred.
    pub fn plan_frame(&mut self, frame: &RealtimeFrame, note: &str) -> Option<Vec<Value>> {
        let crop = frame.is_crop();
        if crop && (self.images.is_empty() || !self.prefers_crops) {
            return None;
        }
        self.seq += 1;
        let item_id = format!("img_{:06}", self.seq);

        let mut content = Vec::with_capacity(if note.is_empty() { 1 } else { 2 });
        if !note.is_empty() {
            content.push(json!({
                "type": "input_text",
                "text": note,
            }));
        }
        content.push(frame.image_content());

        // Crops are relative to the previous update. Keep the whole chain
        // from its full screen, then retire dependent crops before their base
        // when a fresh full screen arrives.
        let rebase = self.crops_since_full > 0 && !crop;
        let expected_deletes = if rebase {
            self.images.len()
        } else {
            (self.images.len() + 1).saturating_sub(self.keep_images)
        };
        let mut payloads = Vec::with_capacity(1 + expected_deletes);
        payloads.push(json!({
            "type": "conversation.item.create",
            "item": {
                "id": item_id,
                "type": "message",
                "role": "user",
                "content": content,
            }
        }));
        while !self.images.is_empty() && (rebase || self.images.len() >= self.keep_images) {
            let retired = if rebase {
                self.images.pop()
            } else {
                Some(self.images.remove(0))
            };
            if let Some(old_id) = retired {
                payloads.push(json!({
                    "type": "conversation.item.delete",
                    "item_id": old_id,
                }));
            }
        }

        self.images.push(item_id);
        self.crops_since_full = if crop { self.crops_since_full + 1 } else { 0 };
        self.prefers_crops = self.crops_since_full + 1 < self.keep_images;
        self.frames_sent += 1;
        Some(payloads)
    }
}

/// Event stream reader returned by [`OpenAIRealtimeBackend::take_event_reader`] for
/// concurrent full-duplex operation alongside sending audio/frames/tool results.
pub struct OpenAIRealtimeEventReader {
    source: WsSource,
    function_call_event: String,
    playback: Option<Arc<StdMutex<PlaybackMatch>>>,
    epoch: Instant,
    closed: bool,
}

impl OpenAIRealtimeEventReader {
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
                    let events = if let Some(ref pb) = self.playback {
                        let mut guard = pb.lock().unwrap_or_else(|e| e.into_inner());
                        parse_server_event(
                            &ev,
                            &self.function_call_event,
                            Some(&mut *guard),
                            now_secs,
                        )
                    } else {
                        parse_server_event(&ev, &self.function_call_event, None, now_secs)
                    };
                    if !events.is_empty() {
                        return Some(events);
                    }
                }
                Some(Ok(WsMessage::Binary(bin))) => {
                    let Ok(ev) = serde_json::from_slice::<Value>(&bin) else {
                        continue;
                    };
                    let now_secs = self.epoch.elapsed().as_secs_f64();
                    let events = if let Some(ref pb) = self.playback {
                        let mut guard = pb.lock().unwrap_or_else(|e| e.into_inner());
                        parse_server_event(
                            &ev,
                            &self.function_call_event,
                            Some(&mut *guard),
                            now_secs,
                        )
                    } else {
                        parse_server_event(&ev, &self.function_call_event, None, now_secs)
                    };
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

/// Persistent always-on OpenAI Realtime WebSocket session backend.
///
/// Mirrors `freefall.live.openai.OpenAIRealtimeBackend`.
pub struct OpenAIRealtimeBackend {
    pub model: String,
    pub name: String,
    pub base_url: String,
    pub silence_ms: u32,
    pub speak: bool,
    pub transcribe: Option<String>,
    pub vendor: String,
    pub function_call_event: String,
    pub max_fps: f64,
    pub burst_fps: f64,
    pub audio_rate: u32,
    pub reconnects: u64,

    api_key: String,
    sink: Arc<AsyncMutex<Option<WsSink>>>,
    reader: Option<OpenAIRealtimeEventReader>,
    images: StdMutex<ImageContextBudget>,
    playback: Option<Arc<StdMutex<PlaybackMatch>>>,
    epoch: Instant,
}

impl OpenAIRealtimeBackend {
    /// Creates a new backend from `config`. Fails immediately if `api_key` is empty.
    pub fn new(config: OpenAIRealtimeConfig) -> Result<Self, ProviderError> {
        if config.api_key.trim().is_empty() {
            return Err(ProviderError::Config(format!(
                "no {} API key",
                config.vendor
            )));
        }
        let playback = if config.speak && config.vendor == "openai" {
            Some(Arc::new(StdMutex::new(PlaybackMatch::new())))
        } else {
            None
        };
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
            burst_fps: DEFAULT_BURST_FPS,
            audio_rate: AUDIO_RATE_HZ,
            reconnects: 0,
            api_key: config.api_key,
            sink: Arc::new(AsyncMutex::new(None)),
            reader: None,
            images: StdMutex::new(ImageContextBudget::new(config.keep_images)),
            playback,
            epoch: Instant::now(),
        })
    }

    /// Returns `true` when input audio transcription is enabled and final user transcripts
    /// arrive asynchronously after tool calls.
    pub fn late_user_transcripts(&self) -> bool {
        self.transcribe.as_deref().is_some_and(|s| !s.is_empty())
    }

    /// Returns whether the image context budget currently prefers changed crops.
    pub fn prefers_crops(&self) -> bool {
        self.images
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prefers_crops
    }

    /// Total number of screen frames sent over this backend instance.
    pub fn frames_sent(&self) -> u64 {
        self.images
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .frames_sent
    }

    /// Computes the WebSocket endpoint URL for this backend's `base_url` and `model`.
    pub fn url(&self) -> Result<String, ProviderError> {
        realtime_ws_url(&self.base_url, &self.model)
    }

    /// Builds the `session.update` payload sent immediately after WebSocket handshake.
    pub fn session_update(&self, system: &str, tools: &[RealtimeToolSpec]) -> Value {
        let mut audio_in = Map::new();
        audio_in.insert(
            "format".to_string(),
            json!({ "type": "audio/pcm", "rate": AUDIO_RATE_HZ }),
        );
        audio_in.insert(
            "turn_detection".to_string(),
            json!({
                "type": "server_vad",
                "silence_duration_ms": self.silence_ms,
                "create_response": true,
                "interrupt_response": true,
            }),
        );
        if self.speak {
            // Keep server's default speech threshold (0.5) so soft "stop" barge-in works.
            audio_in.insert(
                "noise_reduction".to_string(),
                json!({ "type": "far_field" }),
            );
        }
        if let Some(ref model) = self.transcribe
            && !model.is_empty()
        {
            audio_in.insert("transcription".to_string(), json!({ "model": model }));
        }

        let tool_values: Vec<Value> = tools.iter().map(RealtimeToolSpec::to_wire_value).collect();
        let output_modalities = if self.speak {
            json!(["audio"])
        } else {
            json!(["text"])
        };

        json!({
            "type": "session.update",
            "session": {
                "type": "realtime",
                "instructions": system,
                "output_modalities": output_modalities,
                "audio": { "input": Value::Object(audio_in) },
                "tools": tool_values,
                "tool_choice": "auto",
            }
        })
    }

    /// Connects the WebSocket, sends `session.update`, and resets image context state.
    pub async fn connect(
        &mut self,
        system: &str,
        tools: &[RealtimeToolSpec],
    ) -> Result<(), ProviderError> {
        skyproto::transport::ensure_crypto_provider();
        let url = self.url()?;
        let request = build_ws_request(&url, &self.api_key)?;
        let (ws, _) = tokio_tungstenite::connect_async_with_config(
            request,
            Some(realtime_ws_config()),
            false,
        )
        .await
        .map_err(|e| ProviderError::Transport(redact_provider_text(&e.to_string())))?;

        let (sink, source) = ws.split();
        *self.sink.lock().await = Some(sink);
        self.reader = Some(OpenAIRealtimeEventReader {
            source,
            function_call_event: self.function_call_event.clone(),
            playback: self.playback.clone(),
            epoch: self.epoch,
            closed: false,
        });

        let update = self.session_update(system, tools);
        self.send_json(&update).await?;

        self.images
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reset_for_new_session();
        Ok(())
    }

    /// Takes ownership of the event reader for concurrent receive loops.
    pub fn take_event_reader(&mut self) -> Option<OpenAIRealtimeEventReader> {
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

    /// Resamples mono PCM16LE audio to 24 kHz, applies echo filtering if enabled,
    /// and appends it to `input_audio_buffer`.
    pub async fn send_audio(&self, pcm: &[u8], rate: u32) -> Result<(), ProviderError> {
        let mut audio = resample_pcm16(pcm, rate, AUDIO_RATE_HZ);
        if let Some(ref pb) = self.playback {
            let now_secs = self.epoch.elapsed().as_secs_f64();
            let mut guard = pb.lock().unwrap_or_else(|e| e.into_inner());
            audio = guard.filter(&audio, now_secs);
        }
        let payload = json!({
            "type": "input_audio_buffer.append",
            "audio": BASE64_STANDARD.encode(&audio),
        });
        self.send_json(&payload).await
    }

    /// Sends a screen frame (and optional text note), retiring old image items according
    /// to `keep_images` and crop-chain rebase rules.
    ///
    /// Returns `Ok(false)` if `frame` is a crop when no base full frame exists or crops
    /// are not currently preferred.
    pub async fn send_frame(
        &self,
        frame: &RealtimeFrame,
        note: &str,
    ) -> Result<bool, ProviderError> {
        let payloads = {
            let mut guard = self.images.lock().unwrap_or_else(|e| e.into_inner());
            guard.plan_frame(frame, note)
        };
        let Some(payloads) = payloads else {
            return Ok(false);
        };
        for payload in payloads {
            self.send_json(&payload).await?;
        }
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

    /// Clears echo state and closes the WebSocket cleanly.
    pub async fn close(&mut self) {
        if let Some(ref pb) = self.playback {
            pb.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        self.reader = None;
        let sink = self.sink.lock().await.take();
        if let Some(mut ws) = sink {
            let _ = ws.close().await;
        }
    }
}

/// Result of a single explicit turn via [`OpenAIRealtimeTurnClient`].
#[derive(Debug, Clone)]
pub struct TurnStreamResult {
    pub text: String,
    pub timing: StreamTiming,
}

/// Single explicit-turn OpenAI Realtime WebSocket client.
///
/// Mirrors `freefall.providers.openai_realtime.OpenAIRealtime`: opens one WebSocket per turn,
/// configures `turn_detection: null`, sends messages, images, and an optional finite stream of
/// 24 kHz mono PCM16LE audio chunks, commits the audio buffer if non-empty, triggers
/// `response.create`, and streams `response.output_text.delta` until `response.done`.
#[derive(Debug, Clone)]
pub struct OpenAIRealtimeTurnClient {
    pub model: String,
    pub name: String,
    pub base_url: String,
    pub supports_images: bool,
    pub supports_audio_in: bool,
    pub recv_timeout: Duration,
    api_key: String,
}

impl OpenAIRealtimeTurnClient {
    pub fn new(
        model: impl Into<String>,
        api_key: impl Into<String>,
        base_url: impl Into<String>,
    ) -> Result<Self, ProviderError> {
        let api_key = api_key.into();
        if api_key.trim().is_empty() {
            return Err(ProviderError::Config("no openai API key".into()));
        }
        let model_raw = model.into();
        let model = if model_raw.is_empty() {
            DEFAULT_MODEL.to_string()
        } else {
            model_raw
        };
        let base_raw = base_url.into();
        let base_url = if base_raw.is_empty() {
            DEFAULT_BASE_URL.to_string()
        } else {
            base_raw.trim_end_matches('/').to_string()
        };
        let name = format!("openai-realtime:{model}");
        Ok(Self {
            model,
            name,
            base_url,
            supports_images: true,
            supports_audio_in: true,
            recv_timeout: ONE_SHOT_RECV_TIMEOUT,
            api_key,
        })
    }

    /// Computes the WebSocket endpoint URL for this client.
    pub fn url(&self) -> Result<String, ProviderError> {
        realtime_ws_url(&self.base_url, &self.model)
    }

    /// Builds the `session.update` payload for a single explicit turn.
    pub fn build_session_update(
        messages: &[RealtimeMessage],
        tools: &[RealtimeToolSpec],
        max_tokens: u32,
    ) -> Value {
        let mut session = Map::new();
        session.insert("type".to_string(), json!("realtime"));
        session.insert("output_modalities".to_string(), json!(["text"]));
        session.insert("max_output_tokens".to_string(), json!(max_tokens));
        session.insert(
            "audio".to_string(),
            json!({
                "input": {
                    "turn_detection": Value::Null,
                    "format": { "type": "audio/pcm", "rate": AUDIO_RATE_HZ },
                }
            }),
        );
        if !tools.is_empty() {
            let wire_tools: Vec<Value> =
                tools.iter().map(RealtimeToolSpec::to_wire_value).collect();
            session.insert("tools".to_string(), Value::Array(wire_tools));
        }
        let instructions: Vec<&str> = messages
            .iter()
            .filter(|m| m.role == "system" || m.role == "developer")
            .map(|m| m.content.as_str())
            .collect();
        if !instructions.is_empty() {
            session.insert("instructions".to_string(), json!(instructions.join("\n")));
        }

        json!({
            "type": "session.update",
            "session": Value::Object(session),
        })
    }

    /// Builds `conversation.item.create` payloads for non-system messages and images.
    pub fn build_item_payloads(
        messages: &[RealtimeMessage],
        images: &[RealtimeFrame],
    ) -> Vec<Value> {
        let mut out = Vec::with_capacity(messages.len() + images.len());
        for message in messages {
            if message.role == "system" || message.role == "developer" {
                continue;
            }
            let content_type = if message.role == "assistant" {
                "output_text"
            } else {
                "input_text"
            };
            out.push(json!({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": message.role,
                    "content": [{ "type": content_type, "text": message.content }],
                }
            }));
        }
        for frame in images {
            out.push(json!({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [frame.image_content()],
                }
            }));
        }
        out
    }

    /// Executes one explicit Realtime turn, invoking `on_delta` for each streamed text chunk.
    pub async fn stream_turn<F>(
        &self,
        messages: &[RealtimeMessage],
        images: &[RealtimeFrame],
        tools: &[RealtimeToolSpec],
        max_tokens: u32,
        audio_chunks: &[Vec<u8>],
        mut on_delta: F,
    ) -> Result<TurnStreamResult, ProviderError>
    where
        F: FnMut(&str),
    {
        skyproto::transport::ensure_crypto_provider();
        let mut timing = StreamTiming::new();
        let url = self.url()?;
        let request = build_ws_request(&url, &self.api_key)?;
        let (mut ws, _) = tokio_tungstenite::connect_async_with_config(
            request,
            Some(realtime_ws_config()),
            false,
        )
        .await
        .map_err(|e| ProviderError::Transport(redact_provider_text(&e.to_string())))?;
        timing.mark_headers();

        let send_frame = |val: &Value| -> Result<WsMessage, ProviderError> {
            let text =
                serde_json::to_string(val).map_err(|e| ProviderError::Transport(e.to_string()))?;
            Ok(WsMessage::Text(text.into()))
        };

        ws.send(send_frame(&Self::build_session_update(
            messages, tools, max_tokens,
        ))?)
        .await
        .map_err(|e| ProviderError::Transport(redact_provider_text(&e.to_string())))?;

        for item_payload in Self::build_item_payloads(messages, images) {
            ws.send(send_frame(&item_payload)?)
                .await
                .map_err(|e| ProviderError::Transport(redact_provider_text(&e.to_string())))?;
        }

        let mut total_audio_bytes: usize = 0;
        for chunk in audio_chunks {
            if !chunk.is_empty() {
                total_audio_bytes += chunk.len();
                ws.send(send_frame(&json!({
                    "type": "input_audio_buffer.append",
                    "audio": BASE64_STANDARD.encode(chunk),
                }))?)
                .await
                .map_err(|e| ProviderError::Transport(redact_provider_text(&e.to_string())))?;
            }
        }
        if total_audio_bytes > 0 {
            ws.send(send_frame(&json!({ "type": "input_audio_buffer.commit" }))?)
                .await
                .map_err(|e| ProviderError::Transport(redact_provider_text(&e.to_string())))?;
        }
        ws.send(send_frame(&json!({ "type": "response.create" }))?)
            .await
            .map_err(|e| ProviderError::Transport(redact_provider_text(&e.to_string())))?;

        let mut full_text = String::new();
        loop {
            // Timeout wraps strictly the socket read, never the user callback.
            let next_msg = tokio::time::timeout(self.recv_timeout, ws.next())
                .await
                .map_err(|_| ProviderError::Transport("Realtime read timed out".into()))?;

            let Some(msg_res) = next_msg else {
                return Err(ProviderError::Transport(
                    "Realtime WebSocket closed before response.done".into(),
                ));
            };
            let msg = msg_res
                .map_err(|e| ProviderError::Transport(redact_provider_text(&e.to_string())))?;
            let event: Value = match msg {
                WsMessage::Text(t) => serde_json::from_str(t.as_str())
                    .map_err(|e| ProviderError::Transport(e.to_string()))?,
                WsMessage::Binary(b) => serde_json::from_slice(&b)
                    .map_err(|e| ProviderError::Transport(e.to_string()))?,
                WsMessage::Ping(_) | WsMessage::Pong(_) | WsMessage::Frame(_) => continue,
                WsMessage::Close(_) => {
                    return Err(ProviderError::Transport(
                        "Realtime WebSocket closed before response.done".into(),
                    ));
                }
            };
            match event.get("type").and_then(Value::as_str).unwrap_or("") {
                "response.output_text.delta" => {
                    if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                        if !delta.is_empty() {
                            timing.mark_token();
                        }
                        full_text.push_str(delta);
                        on_delta(delta);
                    }
                }
                "error" => {
                    let code = event
                        .get("error")
                        .and_then(|e| e.get("code"))
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    let _ = ws.close(None).await;
                    return Err(ProviderError::Transport(format!("Realtime error: {code}")));
                }
                "response.done" => {
                    timing.mark_done();
                    let status = event
                        .get("response")
                        .and_then(|r| r.get("status"))
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    let _ = ws.close(None).await;
                    if status != "completed" {
                        return Err(ProviderError::Transport(format!(
                            "Realtime response: {status}"
                        )));
                    }
                    return Ok(TurnStreamResult {
                        text: full_text,
                        timing,
                    });
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;

    #[test]
    fn usage_from_detailed_and_fallback_tokens() {
        let detailed = json!({
            "input_token_details": {
                "text_tokens": 120,
                "audio_tokens": 450,
                "image_tokens": 300
            },
            "output_token_details": {
                "text_tokens": 40,
                "audio_tokens": 210
            }
        });
        let u = usage_from_value(&detailed);
        assert_eq!(
            u,
            LiveUsage {
                in_text: 120,
                in_audio: 450,
                in_image: 300,
                out_text: 40,
                out_audio: 210,
            }
        );
        assert_eq!(u.total(), 1120);

        let fallback = json!({
            "input_tokens": 99,
            "output_tokens": 33
        });
        let u2 = usage_from_value(&fallback);
        assert_eq!(u2.in_text, 99);
        assert_eq!(u2.out_text, 33);
        assert_eq!(u2.in_audio, 0);

        let mut acc = u.clone();
        acc.add(&u2);
        assert_eq!(acc.in_text, 219);
        assert_eq!(acc.out_text, 73);
    }

    #[test]
    fn realtime_ws_url_converts_and_validates() {
        let url = realtime_ws_url("https://api.openai.com/v1/", "gpt-realtime-2.1").unwrap();
        assert_eq!(
            url,
            "wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1"
        );

        let local = realtime_ws_url("http://127.0.0.1:8765/v1", "test model").unwrap();
        assert_eq!(local, "ws://127.0.0.1:8765/v1/realtime?model=test+model");

        assert!(realtime_ws_url("http://example.com/v1", "gpt-realtime-2.1").is_err());
    }

    #[test]
    fn ws_request_marks_authorization_sensitive_and_rejects_empty_key() {
        let req = build_ws_request("wss://api.openai.com/v1/realtime?model=m", "sk-test").unwrap();
        assert_eq!(req.headers()[AUTHORIZATION], "Bearer sk-test");
        assert!(req.headers()[AUTHORIZATION].is_sensitive());

        assert!(build_ws_request("wss://api.openai.com/v1/realtime?model=m", "   ").is_err());
        assert!(
            build_ws_request("wss://api.openai.com/v1/realtime?model=m", "bad\r\nkey").is_err()
        );
    }

    #[test]
    fn session_update_matches_speak_and_transcribe_modes() {
        let mut cfg = OpenAIRealtimeConfig::new("sk-test")
            .with_speak(true)
            .with_silence_ms(250)
            .with_transcribe(Some("gpt-4o-mini-transcribe".into()));
        let backend = OpenAIRealtimeBackend::new(cfg.clone()).unwrap();
        assert!(backend.late_user_transcripts());

        let tools = vec![RealtimeToolSpec::new(
            "click",
            "Click at coordinates",
            json!({"type": "object", "properties": {"x": {"type": "integer"}}}),
        )];
        let upd = backend.session_update("Be concise.", &tools);
        assert_eq!(upd["type"], "session.update");
        assert_eq!(upd["session"]["output_modalities"], json!(["audio"]));
        assert_eq!(
            upd["session"]["audio"]["input"]["noise_reduction"]["type"],
            "far_field"
        );
        assert_eq!(
            upd["session"]["audio"]["input"]["transcription"]["model"],
            "gpt-4o-mini-transcribe"
        );
        assert_eq!(
            upd["session"]["audio"]["input"]["turn_detection"]["silence_duration_ms"],
            250
        );
        assert_eq!(upd["session"]["tools"][0]["name"], "click");

        cfg.speak = false;
        cfg.transcribe = None;
        let text_backend = OpenAIRealtimeBackend::new(cfg).unwrap();
        assert!(!text_backend.late_user_transcripts());
        let upd2 = text_backend.session_update("Text only.", &[]);
        assert_eq!(upd2["session"]["output_modalities"], json!(["text"]));
        assert!(
            upd2["session"]["audio"]["input"]
                .get("noise_reduction")
                .is_none()
        );
        assert!(
            upd2["session"]["audio"]["input"]
                .get("transcription")
                .is_none()
        );
    }

    #[test]
    fn image_context_budget_enforces_crop_chain_and_rebase_order() {
        let mut budget = ImageContextBudget::new(3);
        budget.reset_for_new_session();
        assert!(!budget.prefers_crops);

        let full = RealtimeFrame::jpeg(vec![0xff, 0xd8, 0xff], 1280, 720);
        let crop =
            RealtimeFrame::jpeg(vec![0x01, 0x02], 200, 100).with_crop(json!([10, 10, 200, 100]));

        // Crop before any full frame is rejected.
        assert!(budget.plan_frame(&crop, "").is_none());

        // First full frame accepted; crops now preferred (keep_images=3 -> up to 2 crops).
        let p1 = budget.plan_frame(&full, "initial screen").unwrap();
        assert_eq!(p1.len(), 1);
        assert_eq!(p1[0]["item"]["id"], "img_000001");
        assert_eq!(p1[0]["item"]["content"][0]["type"], "input_text");
        assert_eq!(p1[0]["item"]["content"][1]["type"], "input_image");
        assert!(budget.prefers_crops);

        // Two crops fit alongside the full frame (total 3).
        let p2 = budget.plan_frame(&crop, "").unwrap();
        assert_eq!(p2.len(), 1);
        assert_eq!(p2[0]["item"]["id"], "img_000002");
        assert!(budget.prefers_crops);

        let p3 = budget.plan_frame(&crop, "").unwrap();
        assert_eq!(p3.len(), 1);
        assert_eq!(p3[0]["item"]["id"], "img_000003");
        // Now at 2 crops + 1 full = 3: next must be a full rebase.
        assert!(!budget.prefers_crops);
        assert!(budget.plan_frame(&crop, "").is_none());

        // Fresh full frame retires dependent crops BEFORE their base (LIFO order).
        let p4 = budget.plan_frame(&full, "").unwrap();
        assert_eq!(p4.len(), 4);
        assert_eq!(p4[0]["type"], "conversation.item.create");
        assert_eq!(p4[0]["item"]["id"], "img_000004");
        assert_eq!(p4[1]["type"], "conversation.item.delete");
        assert_eq!(p4[1]["item_id"], "img_000003");
        assert_eq!(p4[2]["item_id"], "img_000002");
        assert_eq!(p4[3]["item_id"], "img_000001");
        assert_eq!(budget.active_ids(), &["img_000004"]);
        assert_eq!(budget.frames_sent, 4);
    }

    #[test]
    fn parse_server_event_handles_all_protocol_variants() {
        let mut pb = PlaybackMatch::new();

        // Transcript out (text + audio transcript)
        let evs = parse_server_event(
            &json!({"type": "response.output_text.delta", "delta": "hi"}),
            DEFAULT_FUNCTION_CALL_EVENT,
            Some(&mut pb),
            1.0,
        );
        assert_eq!(evs, vec![LiveEvent::TranscriptOut { text: "hi".into() }]);

        // Audio out feeds PlaybackMatch
        let raw_pcm = vec![0x10u8, 0x00, 0x20, 0x00];
        let evs = parse_server_event(
            &json!({"type": "response.output_audio.delta", "delta": BASE64_STANDARD.encode(&raw_pcm)}),
            DEFAULT_FUNCTION_CALL_EVENT,
            Some(&mut pb),
            1.0,
        );
        assert_eq!(evs, vec![LiveEvent::AudioOut { audio: raw_pcm }]);

        // Completed input transcription preserves item_id
        let evs = parse_server_event(
            &json!({
                "type": "conversation.item.input_audio_transcription.completed",
                "transcript": "open downloads",
                "item_id": "item_42"
            }),
            DEFAULT_FUNCTION_CALL_EVENT,
            None,
            1.1,
        );
        assert_eq!(
            evs,
            vec![LiveEvent::TranscriptIn {
                text: "open downloads".into(),
                final_transcript: true,
                item_id: Some("item_42".into()),
            }]
        );

        // Incomplete function call is ignored; completed one with bad JSON wraps _raw
        let incomplete = parse_server_event(
            &json!({
                "type": "response.output_item.done",
                "item": {"type": "function_call", "status": "incomplete", "call_id": "c1", "name": "click", "arguments": "{}"}
            }),
            DEFAULT_FUNCTION_CALL_EVENT,
            None,
            1.2,
        );
        assert!(incomplete.is_empty());

        let bad_args = parse_server_event(
            &json!({
                "type": "response.output_item.done",
                "item": {"type": "function_call", "status": "completed", "call_id": "c2", "name": "click", "arguments": "{bad"}
            }),
            DEFAULT_FUNCTION_CALL_EVENT,
            None,
            1.2,
        );
        assert_eq!(
            bad_args,
            vec![LiveEvent::ToolCall {
                call_id: "c2".into(),
                name: "click".into(),
                args: json!({"_raw": "{bad"}),
            }]
        );

        // response.done cancelled expands into Interrupted + Usage + TurnComplete and clears playback
        let done = parse_server_event(
            &json!({
                "type": "response.done",
                "response": {
                    "status": "cancelled",
                    "usage": {"input_tokens": 10, "output_tokens": 5}
                }
            }),
            DEFAULT_FUNCTION_CALL_EVENT,
            Some(&mut pb),
            1.3,
        );
        assert_eq!(
            done,
            vec![
                LiveEvent::Interrupted,
                LiveEvent::Usage(LiveUsage {
                    in_text: 10,
                    out_text: 5,
                    ..Default::default()
                }),
                LiveEvent::TurnComplete,
            ]
        );
    }

    #[test]
    fn resample_pcm16_scales_sample_count() {
        // 160 samples at 16 kHz (10 ms) -> 240 samples at 24 kHz (10 ms)
        let mut src = Vec::with_capacity(320);
        for i in 0..160i16 {
            src.extend_from_slice(&(i * 100).to_le_bytes());
        }
        let dst = resample_pcm16(&src, 16_000, 24_000);
        assert_eq!(dst.len(), 480);
        assert_eq!(resample_pcm16(&src, 24_000, 24_000), src);
    }

    #[test]
    fn playback_match_zeroes_pure_echo_and_preserves_barge_in() {
        let mut pb = PlaybackMatch::new();
        // Generate 200 ms of rich non-periodic playback at 24 kHz (4800 samples).
        let mut playback = Vec::with_capacity(4800 * 2);
        for i in 0..4800usize {
            let t = i as f64 / 24_000.0;
            let s = (12_000.0 * (2.0 * std::f64::consts::PI * 310.0 * t).sin()
                + 8_000.0 * (2.0 * std::f64::consts::PI * 733.0 * t).cos()
                + 5_000.0 * (2.0 * std::f64::consts::PI * 1420.0 * t).sin())
                as i16;
            playback.extend_from_slice(&s.to_le_bytes());
        }
        pb.append(&playback, 0.0);

        // Extract a 20 ms slice (960 bytes) from the middle of playback, scaled down to 0.5x (pure echo).
        let slice = &playback[2400..3360];
        let mut echo_pkt = Vec::with_capacity(960);
        for c in slice.as_chunks::<2>().0 {
            let v = (i16::from_le_bytes([c[0], c[1]]) as f64 * 0.5) as i16;
            echo_pkt.extend_from_slice(&v.to_le_bytes());
        }

        // At now = 0.20 s, all 200 ms have played out; pure echo should be zeroed.
        let filtered = pb.filter(&echo_pkt, 0.20);
        assert!(filtered.iter().all(|&b| b == 0));

        // Add user speech energy on top of the echo (barge-in): must pass through unzeroed.
        let mut barge_in = Vec::with_capacity(960);
        for (idx, c) in echo_pkt.as_chunks::<2>().0.iter().enumerate() {
            let e = i16::from_le_bytes([c[0], c[1]]) as f64;
            let voice =
                4_000.0 * (2.0 * std::f64::consts::PI * 520.0 * (idx as f64 / 24_000.0)).sin();
            let mixed = (e + voice).clamp(i16::MIN as f64, i16::MAX as f64) as i16;
            barge_in.extend_from_slice(&mixed.to_le_bytes());
        }
        let passed = pb.filter(&barge_in, 0.20);
        assert_eq!(passed, barge_in);
    }

    #[tokio::test]
    async fn backend_and_turn_client_roundtrip_over_loopback_ws() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            // Connection 1: persistent backend
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(stream).await.unwrap();
            // 1. session.update
            let msg1 = ws.next().await.unwrap().unwrap();
            let v1: Value = serde_json::from_str(msg1.to_text().unwrap()).unwrap();
            assert_eq!(v1["type"], "session.update");
            // 2. conversation.item.create (user text)
            let msg2 = ws.next().await.unwrap().unwrap();
            let v2: Value = serde_json::from_str(msg2.to_text().unwrap()).unwrap();
            assert_eq!(v2["type"], "conversation.item.create");
            // 3. response.create
            let msg3 = ws.next().await.unwrap().unwrap();
            let v3: Value = serde_json::from_str(msg3.to_text().unwrap()).unwrap();
            assert_eq!(v3["type"], "response.create");

            ws.send(WsMessage::Text(
                json!({"type": "response.output_text.delta", "delta": "hello"})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            ws.send(WsMessage::Text(
                json!({"type": "response.done", "response": {"status": "completed"}})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            let _ = ws.close(None).await;

            // Connection 2: single-turn client
            let (stream2, _) = listener.accept().await.unwrap();
            let mut ws2 = tokio_tungstenite::accept_async(stream2).await.unwrap();
            // session.update, user message, audio append, audio commit, response.create
            for expected in [
                "session.update",
                "conversation.item.create",
                "input_audio_buffer.append",
                "input_audio_buffer.commit",
                "response.create",
            ] {
                let m = ws2.next().await.unwrap().unwrap();
                let v: Value = serde_json::from_str(m.to_text().unwrap()).unwrap();
                assert_eq!(v["type"], expected);
            }
            ws2.send(WsMessage::Text(
                json!({"type": "response.output_text.delta", "delta": "world"})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            ws2.send(WsMessage::Text(
                json!({"type": "response.done", "response": {"status": "completed"}})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            let _ = ws2.close(None).await;
        });

        let base = format!("http://{addr}/v1");

        // Test persistent backend
        let cfg = OpenAIRealtimeConfig::new("sk-loopback").with_base_url(&base);
        let mut backend = OpenAIRealtimeBackend::new(cfg).unwrap();
        backend.connect("You are helpful.", &[]).await.unwrap();
        backend.send_text("ping").await.unwrap();

        let e1 = backend.next_events().await.unwrap().unwrap();
        assert_eq!(
            e1,
            vec![LiveEvent::TranscriptOut {
                text: "hello".into()
            }]
        );
        let e2 = backend.next_events().await.unwrap().unwrap();
        assert_eq!(e2, vec![LiveEvent::TurnComplete]);
        backend.close().await;

        // Test single-turn client
        let turn = OpenAIRealtimeTurnClient::new("gpt-realtime-2.1", "sk-loopback", &base).unwrap();
        let mut deltas = Vec::new();
        let res = turn
            .stream_turn(
                &[
                    RealtimeMessage::new("system", "sys"),
                    RealtimeMessage::new("user", "say world"),
                ],
                &[],
                &[],
                200,
                &[vec![0u8; 480]],
                |d| deltas.push(d.to_string()),
            )
            .await
            .unwrap();
        assert_eq!(res.text, "world");
        assert_eq!(deltas, vec!["world"]);
        assert!(res.timing.headers_latency().is_some());
        assert!(res.timing.ttft().is_some());
        assert!(res.timing.total_duration().is_some());

        server.await.unwrap();
    }
}
