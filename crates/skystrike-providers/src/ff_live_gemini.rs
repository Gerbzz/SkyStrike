//! Google Gemini Live bidirectional WebSocket protocol and always-on live backend.
//!
//! Clean-room pure-Rust implementation of the `BidiGenerateContent` wire protocol:
//! - Streams raw 16 kHz mono PCM16LE mic audio chunks (`realtimeInput.audio`) and
//!   rate-capped JPEG screen frames (`<= 1 fps`, `realtimeInput.video`).
//! - Supports structured conversation turns (`clientContent`) with inline images for
//!   typed turns and realtime video + audio for voice turns.
//! - Handles function calls (`toolCall` / `toolResponse`) and `toolCallCancellation`.
//! - Supports automatic VAD, explicit client barge-in cancellation, `inputTranscription`
//!   utterance reassembly, `outputTranscription`, `contextWindowCompression`,
//!   `sessionResumption` (2-hour handle TTL), and proactive `goAway` socket rotation.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

use base64::Engine;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::net::TcpStream;
use tokio::sync::Notify;
use tokio_tungstenite::{
    MaybeTlsStream, WebSocketStream, connect_async,
    tungstenite::{
        Error as WsError, Message as WsMessage,
        client::IntoClientRequest,
        http::{HeaderName, HeaderValue},
    },
};

use crate::ProviderError;
use crate::router::redact_provider_text;

/// Default model for single-turn `GeminiLiveProvider` sessions.
pub const DEFAULT_MODEL: &str = "gemini-4-live";
/// Default model for the always-on `GeminiLiveBackend`.
pub const DEFAULT_LIVE_BACKEND_MODEL: &str = "gemini-live-1";
/// Default Gemini REST base URL from which the `BidiGenerateContent` WS URL is derived.
pub const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
/// Default prompt when a turn has images and no user text.
pub const DEFAULT_PROMPT: &str = "Describe what is on screen and suggest the next step.";
/// Native Gemini Live PCM16LE audio sample rate (16 kHz mono).
pub const DEFAULT_AUDIO_SAMPLE_RATE: u32 = 16_000;
/// Maximum video frame rate accepted by Gemini Live (1 frame per second).
pub const MAX_VIDEO_FPS: f64 = 1.0;
/// Minimum clamped video frame rate (1 frame every 20 seconds).
pub const MIN_VIDEO_FPS: f64 = 0.05;
/// Session resumption handle validity window (2 hours per Gemini Live API docs).
pub const RESUMPTION_HANDLE_TTL_S: f64 = 2.0 * 60.0 * 60.0;
/// Default WebSocket receive / setup timeout in seconds.
pub const DEFAULT_RECV_TIMEOUT_S: f64 = 60.0;
/// Default VAD silence duration (ms) for the always-on live backend.
pub const DEFAULT_SILENCE_MS: u32 = 300;
/// Default media resolution for the always-on live backend.
pub const DEFAULT_MEDIA_RESOLUTION: &str = "MEDIA_RESOLUTION_LOW";
/// Maximum character length for scrubbed error text shown to users.
pub const ERROR_TEXT_LIMIT: usize = 400;

const REDACT_MARK: &str = "[redacted]";
const MIN_SECRET_LEN: usize = 8;

type WsStream = WebSocketStream<MaybeTlsStream<TcpStream>>;

/// A screen capture or image frame ready for Gemini Live video or inline-data encoding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaFrame {
    pub bytes: Vec<u8>,
    pub mime_type: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
}

impl MediaFrame {
    /// Create a JPEG frame with optional dimensions unset.
    pub fn jpeg(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            mime_type: "image/jpeg".to_string(),
            width: None,
            height: None,
        }
    }

    /// Create a frame with an explicit MIME type (e.g. `"image/jpeg"`, `"image/png"`).
    pub fn new(bytes: Vec<u8>, mime_type: impl Into<String>) -> Self {
        Self {
            bytes,
            mime_type: mime_type.into(),
            width: None,
            height: None,
        }
    }

    /// Attach frame dimensions in pixels.
    pub fn with_dimensions(mut self, width: u32, height: u32) -> Self {
        self.width = Some(width);
        self.height = Some(height);
        self
    }

    /// Base64-encode the raw frame bytes using standard alphabet.
    pub fn base64_data(&self) -> String {
        base64::engine::general_purpose::STANDARD.encode(&self.bytes)
    }
}

/// Function tool declaration sent in `setup.tools[].functionDeclarations`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
}

impl ToolSpec {
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: Option<Value>,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }
}

/// A structured conversation message for `clientContent` turns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationMessage {
    pub role: String,
    pub content: String,
}

impl ConversationMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: content.into(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: content.into(),
        }
    }
}

/// One function response item inside `toolResponse.functionResponses`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolFunctionResponse {
    pub id: String,
    pub name: String,
    pub response: Value,
}

impl ToolFunctionResponse {
    pub fn new(id: impl Into<String>, name: impl Into<String>, response: Value) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            response,
        }
    }
}

/// Per-turn latency and token usage telemetry.
#[derive(Debug, Clone)]
pub struct StreamTiming {
    started_at: Instant,
    pub headers_ms: Option<f64>,
    pub first_token_ms: Option<f64>,
    pub done_ms: Option<f64>,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
}

impl Default for StreamTiming {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamTiming {
    pub fn new() -> Self {
        Self {
            started_at: Instant::now(),
            headers_ms: None,
            first_token_ms: None,
            done_ms: None,
            input_tokens: None,
            output_tokens: None,
        }
    }

    pub fn mark_headers(&mut self) {
        if self.headers_ms.is_none() {
            self.headers_ms = Some(self.started_at.elapsed().as_secs_f64() * 1000.0);
        }
    }

    pub fn mark_token(&mut self) {
        if self.first_token_ms.is_none() {
            self.first_token_ms = Some(self.started_at.elapsed().as_secs_f64() * 1000.0);
        }
    }

    pub fn mark_done(&mut self) {
        self.done_ms = Some(self.started_at.elapsed().as_secs_f64() * 1000.0);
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
    /// Accumulate another `Usage` snapshot into `self`.
    pub fn add(&mut self, other: &Usage) {
        self.in_text = self.in_text.saturating_add(other.in_text);
        self.in_audio = self.in_audio.saturating_add(other.in_audio);
        self.in_image = self.in_image.saturating_add(other.in_image);
        self.out_text = self.out_text.saturating_add(other.out_text);
        self.out_audio = self.out_audio.saturating_add(other.out_audio);
    }

    /// Total tokens across all input and output modalities.
    pub fn total(&self) -> u64 {
        self.in_text
            .saturating_add(self.in_audio)
            .saturating_add(self.in_image)
            .saturating_add(self.out_text)
            .saturating_add(self.out_audio)
    }

    /// Estimated USD cost for known Gemini Live models (paid tier, $/1M tokens).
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

/// Convert Gemini `usageMetadata` JSON into a modality-broken-down [`Usage`].
///
/// Each Gemini Live turn bills the full context window. `thoughtsTokenCount` is
/// counted toward `out_text`.
pub fn usage_from(meta: &Value) -> Usage {
    let mut u = Usage::default();
    let Some(obj) = meta.as_object() else {
        return u;
    };

    let prompt_details = obj
        .get("promptTokensDetails")
        .or_else(|| obj.get("prompt_tokens_details"))
        .and_then(Value::as_array);
    if let Some(details) = prompt_details.filter(|d| !d.is_empty()) {
        for item in details {
            let n = json_u64(item.get("tokenCount").or_else(|| item.get("token_count")));
            match item.get("modality").and_then(Value::as_str) {
                Some("AUDIO") => u.in_audio = u.in_audio.saturating_add(n),
                Some("IMAGE") | Some("VIDEO") => u.in_image = u.in_image.saturating_add(n),
                _ => u.in_text = u.in_text.saturating_add(n),
            }
        }
    } else {
        let n = json_u64(
            obj.get("promptTokenCount")
                .or_else(|| obj.get("prompt_token_count")),
        );
        u.in_text = u.in_text.saturating_add(n);
    }

    let response_details = obj
        .get("responseTokensDetails")
        .or_else(|| obj.get("response_tokens_details"))
        .and_then(Value::as_array);
    if let Some(details) = response_details.filter(|d| !d.is_empty()) {
        for item in details {
            let n = json_u64(item.get("tokenCount").or_else(|| item.get("token_count")));
            if item.get("modality").and_then(Value::as_str) == Some("AUDIO") {
                u.out_audio = u.out_audio.saturating_add(n);
            } else {
                u.out_text = u.out_text.saturating_add(n);
            }
        }
    } else {
        let n = json_u64(
            obj.get("responseTokenCount")
                .or_else(|| obj.get("response_token_count")),
        );
        u.out_text = u.out_text.saturating_add(n);
    }

    let thoughts = json_u64(
        obj.get("thoughtsTokenCount")
            .or_else(|| obj.get("thoughts_token_count")),
    );
    u.out_text = u.out_text.saturating_add(thoughts);
    u
}

fn json_u64(val: Option<&Value>) -> u64 {
    match val {
        Some(Value::Number(n)) => n
            .as_u64()
            .or_else(|| n.as_i64().map(|v| v.max(0) as u64))
            .unwrap_or(0),
        Some(Value::String(s)) => s.parse::<u64>().unwrap_or(0),
        _ => 0,
    }
}

/// High-level event emitted by an always-on [`GeminiLiveBackend`] session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LiveEvent {
    /// User speech transcript piece or final assembled utterance.
    ///
    /// When `final_utterance` is `true`, `text` is the whole utterance accumulated
    /// since the previous `finished` or `ACTIVITY_START`, and `last_piece` carries
    /// the last non-whitespace piece (useful for spoken-stop detection).
    TranscriptIn {
        text: String,
        final_utterance: bool,
        last_piece: Option<String>,
    },
    /// Model text or output audio transcription delta.
    TranscriptOut { text: String },
    /// Raw PCM audio bytes decoded from `modelTurn.parts[].inlineData`.
    AudioOut { data: Vec<u8> },
    /// Model requested a tool invocation.
    ToolCall {
        call_id: String,
        name: String,
        args: Value,
    },
    /// Server cancelled previously issued tool call IDs (e.g. after barge-in).
    ToolCancel { ids: Vec<String> },
    /// Model generation was interrupted by user barge-in.
    Interrupted,
    /// Server voice activity event (`active = true` on `ACTIVITY_START`).
    Activity { active: bool },
    /// Model finished its turn (`turnComplete && interactionStatus != "IN_PROGRESS"`).
    TurnComplete,
    /// Token usage report for the turn.
    Usage(Usage),
    /// Scrubbed server or transport error message.
    Error { text: String },
    /// Underlying live session closed.
    Closed,
}

impl LiveEvent {
    /// Canonical string kind matching the Freefall live event vocabulary.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::TranscriptIn { .. } => "transcript_in",
            Self::TranscriptOut { .. } => "transcript_out",
            Self::AudioOut { .. } => "audio_out",
            Self::ToolCall { .. } => "tool_call",
            Self::ToolCancel { .. } => "tool_cancel",
            Self::Interrupted => "interrupted",
            Self::Activity { .. } => "activity",
            Self::TurnComplete => "turn_complete",
            Self::Usage(_) => "usage",
            Self::Error { .. } => "error",
            Self::Closed => "closed",
        }
    }
}

/// Linear resample of mono PCM16LE audio.
///
/// Returns `pcm.to_vec()` unchanged when `src_rate == dst_rate`, `pcm` has fewer
/// than 2 bytes, or either sample rate is zero.
pub fn resample_pcm16(pcm: &[u8], src_rate: u32, dst_rate: u32) -> Vec<u8> {
    if src_rate == dst_rate || pcm.len() < 2 || src_rate == 0 || dst_rate == 0 {
        return pcm.to_vec();
    }
    let sample_count = pcm.len() / 2;
    let chunks = pcm[..sample_count * 2].as_chunks::<2>().0;
    let read_sample = |idx: usize| -> i16 {
        let c = chunks[idx];
        i16::from_le_bytes([c[0], c[1]])
    };

    let out_count = ((sample_count as f64 * dst_rate as f64 / src_rate as f64) as usize).max(1);
    let ratio = src_rate as f64 / dst_rate as f64;
    let mut out = Vec::with_capacity(out_count * 2);
    for i in 0..out_count {
        let x = i as f64 * ratio;
        let j = x as usize;
        let frac = x - j as f64;
        let s0 = if j < sample_count {
            read_sample(j)
        } else {
            read_sample(sample_count - 1)
        };
        let s1 = if j + 1 < sample_count {
            read_sample(j + 1)
        } else {
            s0
        };
        let interp = (s0 as f64 + (s1 as f64 - s0 as f64) * frac)
            .clamp(i16::MIN as f64, i16::MAX as f64) as i16;
        out.extend_from_slice(&interp.to_le_bytes());
    }
    out
}

/// Build the `BidiGenerateContent` WebSocket URL from a Gemini REST or WS base URL.
pub fn build_ws_url(base_url: &str) -> String {
    let raw = if base_url.trim().is_empty() {
        DEFAULT_BASE_URL
    } else {
        base_url.trim()
    };

    let (scheme, rest) = match raw.find("://") {
        Some(idx) => (&raw[..idx], &raw[idx + 3..]),
        None => ("https", raw),
    };

    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };

    // Strip any query/fragment when inspecting the path.
    let path_only = path.split(['?', '#']).next().unwrap_or("");
    if (scheme.eq_ignore_ascii_case("ws") || scheme.eq_ignore_ascii_case("wss"))
        && path_only.contains("BidiGenerateContent")
    {
        return raw.to_string();
    }

    let ws_scheme = if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("ws") {
        "ws"
    } else {
        "wss"
    };
    let host = if authority.is_empty() {
        "generativelanguage.googleapis.com"
    } else {
        authority
    };
    let first_segment = path_only.split('/').find(|seg| !seg.is_empty());
    let version = match first_segment {
        Some(seg) if seg.starts_with('v') => seg,
        _ => "v1beta",
    };

    format!(
        "{ws_scheme}://{host}/ws/google.ai.generativelanguage.{version}.GenerativeService.BidiGenerateContent"
    )
}

/// Decode a raw UTF-8 WebSocket text/binary payload and ensure it is a JSON object.
pub fn decode_ws_message(raw: &[u8]) -> Result<Value, ProviderError> {
    let text = std::str::from_utf8(raw)
        .map_err(|e| ProviderError::Transport(format!("Gemini Live sent invalid UTF-8: {e}")))?;
    decode_ws_text(text)
}

/// Decode a WebSocket text payload and ensure it is a JSON object.
pub fn decode_ws_text(raw: &str) -> Result<Value, ProviderError> {
    let value: Value = serde_json::from_str(raw)
        .map_err(|e| ProviderError::Transport(format!("Gemini Live sent invalid JSON: {e}")))?;
    if !value.is_object() {
        return Err(ProviderError::Transport(
            "Gemini Live sent a non-object WebSocket payload".to_string(),
        ));
    }
    Ok(value)
}

/// Scrub an explicit API key (case-insensitive) plus known provider token shapes.
pub fn redact_key_text(text: &str, api_key: &str) -> String {
    let trimmed = api_key.trim();
    if trimmed.len() >= MIN_SECRET_LEN {
        let replaced = replace_ascii_case_insensitive(text, trimmed, REDACT_MARK);
        redact_provider_text(&replaced)
    } else {
        redact_provider_text(text)
    }
}

fn replace_ascii_case_insensitive(haystack: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() {
        return haystack.to_string();
    }
    let hay_bytes = haystack.as_bytes();
    let needle_bytes = needle.as_bytes();
    let needle_len = needle_bytes.len();
    let mut out: Option<String> = None;
    let mut last = 0;
    let mut i = 0;
    while i + needle_len <= hay_bytes.len() {
        if hay_bytes[i..i + needle_len].eq_ignore_ascii_case(needle_bytes) {
            let buf = out.get_or_insert_with(|| String::with_capacity(haystack.len()));
            buf.push_str(&haystack[last..i]);
            buf.push_str(replacement);
            i += needle_len;
            last = i;
        } else {
            i += 1;
        }
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&haystack[last..]);
            buf
        }
        None => haystack.to_string(),
    }
}

/// Format an in-stream Gemini error JSON value as `STATUS: message`, scrubbed of keys
/// and truncated to [`ERROR_TEXT_LIMIT`] characters.
pub fn stream_error_text(err: &Value, api_key: &str) -> String {
    let raw = if let Some(obj) = err.as_object() {
        let status = obj
            .get("status")
            .and_then(value_to_short_string)
            .or_else(|| obj.get("code").and_then(value_to_short_string))
            .unwrap_or_else(|| "unknown".to_string());
        let message = obj
            .get("message")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if !message.is_empty() && !message.contains(&status) {
            format!("{status}: {message}")
        } else if !message.is_empty() {
            message.to_string()
        } else {
            status
        }
    } else if let Some(s) = err.as_str() {
        s.to_string()
    } else {
        err.to_string()
    };

    let scrubbed = redact_key_text(&raw, api_key);
    truncate_chars(&scrubbed, ERROR_TEXT_LIMIT)
}

fn value_to_short_string(val: &Value) -> Option<String> {
    match val {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

fn truncate_chars(s: &str, limit: usize) -> String {
    match s.char_indices().nth(limit) {
        Some((idx, _)) => s[..idx].to_string(),
        None => s.to_string(),
    }
}

/// Configuration for a Gemini Live API WebSocket session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveSessionConfig {
    pub response_modalities: Vec<String>,
    pub output_audio_transcription: bool,
    pub input_audio_transcription: bool,
    pub audio_sample_rate: u32,
    pub max_fps: f64,
    /// Keeps audio+video sessions running past the 2-minute uncompressed limit.
    pub enable_context_compression: bool,
    pub compression_trigger_tokens: Option<u64>,
    pub compression_target_tokens: Option<u64>,
    /// Carries session state across ~10-minute WebSocket rotations.
    pub enable_session_resumption: bool,
    /// Barge-in behavior (`START_OF_ACTIVITY_INTERRUPTS` cancels generation when user speaks).
    pub activity_handling: String,
    pub disable_automatic_vad: bool,
    pub silence_duration_ms: Option<u32>,
    pub prefix_padding_ms: Option<u32>,
    pub turn_coverage: Option<String>,
    pub media_resolution: Option<String>,
    pub thinking_level: Option<String>,
    pub proactive_video: bool,
    pub max_reconnects: u64,
    pub recv_timeout_s: f64,
}

impl Default for LiveSessionConfig {
    fn default() -> Self {
        Self {
            response_modalities: vec!["AUDIO".to_string()],
            output_audio_transcription: true,
            input_audio_transcription: false,
            audio_sample_rate: DEFAULT_AUDIO_SAMPLE_RATE,
            max_fps: MAX_VIDEO_FPS,
            enable_context_compression: true,
            compression_trigger_tokens: None,
            compression_target_tokens: None,
            enable_session_resumption: true,
            activity_handling: "START_OF_ACTIVITY_INTERRUPTS".to_string(),
            disable_automatic_vad: false,
            silence_duration_ms: None,
            prefix_padding_ms: None,
            turn_coverage: None,
            media_resolution: None,
            thinking_level: None,
            proactive_video: false,
            max_reconnects: 3,
            recv_timeout_s: DEFAULT_RECV_TIMEOUT_S,
        }
    }
}

impl LiveSessionConfig {
    /// Preset matching the always-on `GeminiLiveBackend` configuration.
    pub fn for_live_backend(
        silence_ms: Option<u32>,
        proactive_video: bool,
        thinking_level: Option<String>,
        media_resolution: Option<String>,
    ) -> Self {
        Self {
            input_audio_transcription: true,
            silence_duration_ms: silence_ms,
            proactive_video,
            thinking_level,
            media_resolution,
            max_reconnects: 1_000_000,
            ..Self::default()
        }
    }

    /// Minimum inter-frame interval enforcing Gemini Live's `<= 1 fps` cap.
    pub fn clamped_min_frame_interval(&self) -> Duration {
        let fps = self.max_fps.clamp(MIN_VIDEO_FPS, MAX_VIDEO_FPS);
        Duration::from_secs_f64(1.0 / fps)
    }

    /// Receive/setup timeout clamped to a positive duration.
    pub fn recv_timeout(&self) -> Duration {
        Duration::from_secs_f64(self.recv_timeout_s.max(0.001))
    }
}

/// Construct the initial `BidiGenerateContentSetup` client message.
pub fn build_setup_message(
    model: &str,
    cfg: &LiveSessionConfig,
    system_instruction: &str,
    tools: &[ToolSpec],
    max_tokens: Option<u32>,
    resumption_handle: Option<&str>,
) -> Value {
    let model_resource = if model.starts_with("models/") {
        model.to_string()
    } else {
        format!("models/{model}")
    };

    let mut gen_cfg = Map::new();
    gen_cfg.insert(
        "responseModalities".to_string(),
        json!(cfg.response_modalities),
    );
    if let Some(tokens) = max_tokens.filter(|&n| n > 0) {
        gen_cfg.insert("maxOutputTokens".to_string(), json!(tokens));
    }
    if let Some(res) = cfg.media_resolution.as_deref().filter(|s| !s.is_empty()) {
        gen_cfg.insert("mediaResolution".to_string(), json!(res));
    }
    if let Some(level) = cfg.thinking_level.as_deref().filter(|s| !s.is_empty()) {
        gen_cfg.insert(
            "thinkingConfig".to_string(),
            json!({ "thinkingLevel": level }),
        );
    }

    let mut setup = Map::new();
    setup.insert("model".to_string(), json!(model_resource));
    setup.insert("generationConfig".to_string(), Value::Object(gen_cfg));

    if !system_instruction.is_empty() {
        setup.insert(
            "systemInstruction".to_string(),
            json!({ "parts": [{ "text": system_instruction }] }),
        );
    }

    if !tools.is_empty() {
        // Deeper thinking on gemini-4-live (LOW/MEDIUM/HIGH) requires NON_BLOCKING declarations.
        let non_blocking = cfg.thinking_level.as_deref().is_some_and(|level| {
            let level = level.trim();
            level.eq_ignore_ascii_case("LOW")
                || level.eq_ignore_ascii_case("MEDIUM")
                || level.eq_ignore_ascii_case("HIGH")
        });
        let declarations: Vec<Value> = tools
            .iter()
            .map(|t| {
                let mut decl = Map::new();
                decl.insert("name".to_string(), json!(t.name));
                decl.insert("description".to_string(), json!(t.description));
                if let Some(params) = &t.parameters {
                    let is_empty_obj = params.as_object().is_some_and(Map::is_empty);
                    if !params.is_null() && !is_empty_obj {
                        decl.insert("parameters".to_string(), params.clone());
                    }
                }
                if non_blocking {
                    decl.insert("behavior".to_string(), json!("NON_BLOCKING"));
                }
                Value::Object(decl)
            })
            .collect();
        setup.insert(
            "tools".to_string(),
            json!([{ "functionDeclarations": declarations }]),
        );
    }

    if cfg.output_audio_transcription {
        setup.insert("outputAudioTranscription".to_string(), json!({}));
    }
    if cfg.input_audio_transcription {
        setup.insert("inputAudioTranscription".to_string(), json!({}));
    }

    // Realtime input & barge-in configuration.
    let mut rt_cfg = Map::new();
    rt_cfg.insert("activityHandling".to_string(), json!(cfg.activity_handling));
    let mut aad = Map::new();
    if cfg.disable_automatic_vad {
        aad.insert("disabled".to_string(), json!(true));
    }
    if let Some(silence) = cfg.silence_duration_ms {
        aad.insert("silenceDurationMs".to_string(), json!(silence));
    }
    if let Some(padding) = cfg.prefix_padding_ms {
        aad.insert("prefixPaddingMs".to_string(), json!(padding));
    }
    if !aad.is_empty() {
        rt_cfg.insert("automaticActivityDetection".to_string(), Value::Object(aad));
    }
    if let Some(coverage) = cfg.turn_coverage.as_deref().filter(|s| !s.is_empty()) {
        rt_cfg.insert("turnCoverage".to_string(), json!(coverage));
    }
    setup.insert("realtimeInputConfig".to_string(), Value::Object(rt_cfg));

    if cfg.enable_context_compression {
        let mut sliding = Map::new();
        if let Some(target) = cfg.compression_target_tokens {
            sliding.insert("targetTokens".to_string(), json!(target.to_string()));
        }
        let mut comp = Map::new();
        comp.insert("slidingWindow".to_string(), Value::Object(sliding));
        if let Some(trigger) = cfg.compression_trigger_tokens {
            comp.insert("triggerTokens".to_string(), json!(trigger.to_string()));
        }
        setup.insert("contextWindowCompression".to_string(), Value::Object(comp));
    }

    if cfg.enable_session_resumption {
        let mut resumption = Map::new();
        if let Some(handle) = resumption_handle.filter(|h| !h.is_empty()) {
            resumption.insert("handle".to_string(), json!(handle));
        }
        setup.insert("sessionResumption".to_string(), Value::Object(resumption));
    }

    if cfg.proactive_video {
        setup.insert(
            "proactivity".to_string(),
            json!({ "proactiveAudio": true, "proactiveVideo": true }),
        );
    }

    json!({ "setup": Value::Object(setup) })
}

/// Build a `realtimeInput.audio` wire payload for a mono PCM16LE audio chunk.
pub fn build_audio_input_message(pcm_chunk: &[u8], sample_rate: u32) -> Value {
    let data = base64::engine::general_purpose::STANDARD.encode(pcm_chunk);
    json!({
        "realtimeInput": {
            "audio": {
                "mimeType": format!("audio/pcm;rate={sample_rate}"),
                "data": data,
            }
        }
    })
}

/// Build a `realtimeInput.audioStreamEnd` payload to flush cached server audio.
pub fn build_audio_stream_end_message() -> Value {
    json!({ "realtimeInput": { "audioStreamEnd": true } })
}

/// Build a `realtimeInput.video` wire payload for a JPEG/PNG screen frame.
pub fn build_video_input_message(frame: &MediaFrame) -> Value {
    json!({
        "realtimeInput": {
            "video": {
                "mimeType": frame.mime_type,
                "data": frame.base64_data(),
            }
        }
    })
}

/// Build a `realtimeInput.text` wire payload.
pub fn build_text_input_message(text: &str) -> Value {
    json!({ "realtimeInput": { "text": text } })
}

/// Build a `toolResponse.functionResponses` wire payload.
pub fn build_tool_response_message(responses: &[ToolFunctionResponse]) -> Value {
    json!({
        "toolResponse": {
            "functionResponses": responses,
        }
    })
}

/// Build a `clientContent` wire payload.
///
/// `images` are placed as `inlineData` parts before the text of the last user turn
/// (creating a new user turn if none exists) so typed turns are answered with those
/// exact frames in deterministic order. Returns `None` when there are no turns and
/// `turn_complete` is `false`.
pub fn build_client_content_message(
    messages: &[ConversationMessage],
    turn_complete: bool,
    images: &[MediaFrame],
) -> Option<Value> {
    let mut turns: Vec<Map<String, Value>> = Vec::with_capacity(messages.len());
    for msg in messages {
        if msg.role == "system" {
            continue;
        }
        let role = if msg.role == "assistant" {
            "model"
        } else {
            "user"
        };
        let mut turn = Map::new();
        turn.insert("role".to_string(), json!(role));
        turn.insert("parts".to_string(), json!([{ "text": msg.content }]));
        turns.push(turn);
    }

    if !images.is_empty() {
        let inline_parts: Vec<Value> = images
            .iter()
            .map(|f| {
                json!({
                    "inlineData": {
                        "mimeType": f.mime_type,
                        "data": f.base64_data(),
                    }
                })
            })
            .collect();

        if let Some(last_user) = turns
            .iter_mut()
            .rev()
            .find(|t| t.get("role").and_then(Value::as_str) == Some("user"))
        {
            if let Some(Value::Array(existing)) = last_user.remove("parts") {
                let mut combined = Vec::with_capacity(inline_parts.len() + existing.len());
                combined.extend(inline_parts);
                combined.extend(existing);
                last_user.insert("parts".to_string(), Value::Array(combined));
            } else {
                last_user.insert("parts".to_string(), Value::Array(inline_parts));
            }
        } else {
            let mut turn = Map::new();
            turn.insert("role".to_string(), json!("user"));
            turn.insert("parts".to_string(), Value::Array(inline_parts));
            turns.push(turn);
        }
    }

    if turns.is_empty() && !turn_complete {
        return None;
    }

    let turn_values: Vec<Value> = turns.into_iter().map(Value::Object).collect();
    Some(json!({
        "clientContent": {
            "turns": turn_values,
            "turnComplete": turn_complete,
        }
    }))
}

/// Build the barge-in cancellation frame appropriate for the VAD configuration.
pub fn build_cancel_message(disable_automatic_vad: bool) -> Value {
    if disable_automatic_vad {
        json!({ "realtimeInput": { "activityStart": {} } })
    } else {
        json!({ "clientContent": { "turns": [], "turnComplete": false } })
    }
}

/// Observable session state for resumption, `goAway`, rate-limit, and barge-in tracking.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LiveSessionState {
    pub resumption_handle: Option<String>,
    pub resumption_handle_at_s: Option<f64>,
    pub resumable: bool,
    pub go_away_received: bool,
    pub go_away_time_left: Option<String>,
    pub reconnect_count: u64,
    pub interrupted_count: u64,
    pub frames_sent: u64,
    pub frames_dropped_rate_limit: u64,
    pub audio_bytes_sent: u64,
    pub cancelled_tool_ids: Vec<String>,
}

impl LiveSessionState {
    /// Return the saved resumption handle if it is still within the 2-hour TTL.
    pub fn valid_handle(&self, now_s: f64) -> Option<&str> {
        let handle = self
            .resumption_handle
            .as_deref()
            .filter(|h| !h.is_empty())?;
        let recorded_at = self.resumption_handle_at_s?;
        if (now_s - recorded_at) >= RESUMPTION_HANDLE_TTL_S {
            return None;
        }
        Some(handle)
    }

    /// Update resumption, `goAway`, and `toolCallCancellation` fields from any server message.
    pub fn apply_control_fields(&mut self, msg: &Value, now_s: f64) {
        let Some(obj) = msg.as_object() else {
            return;
        };

        if let Some(update) = obj
            .get("sessionResumptionUpdate")
            .or_else(|| obj.get("session_resumption_update"))
            .and_then(Value::as_object)
        {
            self.resumable = update
                .get("resumable")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if let Some(handle) = update
                .get("newHandle")
                .or_else(|| update.get("new_handle"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                self.resumption_handle = Some(handle.to_string());
                self.resumption_handle_at_s = Some(now_s);
            }
        }

        if let Some(go_away) = obj
            .get("goAway")
            .or_else(|| obj.get("go_away"))
            .and_then(Value::as_object)
        {
            self.go_away_received = true;
            if let Some(tl) = go_away
                .get("timeLeft")
                .or_else(|| go_away.get("time_left"))
                .and_then(value_to_short_string)
            {
                self.go_away_time_left = Some(tl);
            }
        }

        if let Some(tool_cancel) = obj
            .get("toolCallCancellation")
            .or_else(|| obj.get("tool_call_cancellation"))
            .and_then(Value::as_object)
            && let Some(ids) = tool_cancel.get("ids").and_then(Value::as_array)
        {
            for id in ids {
                if let Some(id_str) = value_to_short_string(id) {
                    self.cancelled_tool_ids.push(id_str);
                }
            }
        }
    }
}

/// Stateful parser that transforms raw Gemini Live server JSON messages into [`LiveEvent`]s.
///
/// Accumulates piecemeal `inputTranscription` fragments into a single final utterance
/// when `finished: true` arrives, and resets the accumulator on `ACTIVITY_START`
/// (never on `turnComplete`, because input transcription has no guaranteed ordering
/// with other server messages).
#[derive(Debug, Default, Clone)]
pub struct LiveEventParser {
    heard: String,
    last_piece: String,
}

impl LiveEventParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear any in-progress user transcript buffer.
    pub fn reset(&mut self) {
        self.heard.clear();
        self.last_piece.clear();
    }

    /// Parse one decoded Gemini Live server JSON object into zero or more [`LiveEvent`]s.
    pub fn parse_message(&mut self, msg: &Value, api_key: &str) -> Vec<LiveEvent> {
        let mut events = Vec::new();
        let Some(obj) = msg.as_object() else {
            return events;
        };

        if let Some(err) = obj.get("error") {
            events.push(LiveEvent::Error {
                text: stream_error_text(err, api_key),
            });
            return events;
        }

        if let Some(call) = obj
            .get("toolCall")
            .or_else(|| obj.get("tool_call"))
            .and_then(Value::as_object)
            && let Some(fcs) = call
                .get("functionCalls")
                .or_else(|| call.get("function_calls"))
                .and_then(Value::as_array)
        {
            for fc in fcs {
                let call_id = fc
                    .get("id")
                    .and_then(value_to_short_string)
                    .unwrap_or_default();
                let name = fc
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let args = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                events.push(LiveEvent::ToolCall {
                    call_id,
                    name,
                    args,
                });
            }
        }

        if let Some(cancel) = obj
            .get("toolCallCancellation")
            .or_else(|| obj.get("tool_call_cancellation"))
            .and_then(Value::as_object)
        {
            let ids: Vec<String> = cancel
                .get("ids")
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(value_to_short_string).collect())
                .unwrap_or_default();
            if !ids.is_empty() {
                events.push(LiveEvent::ToolCancel { ids });
            }
        }

        if let Some(va) = obj
            .get("voiceActivity")
            .or_else(|| obj.get("voice_activity"))
            .and_then(Value::as_object)
        {
            let is_start = va.get("type").and_then(Value::as_str) == Some("ACTIVITY_START");
            if is_start {
                self.reset();
            }
            events.push(LiveEvent::Activity { active: is_start });
        }

        if let Some(sc) = obj
            .get("serverContent")
            .or_else(|| obj.get("server_content"))
            .and_then(Value::as_object)
        {
            if let Some(tx) = sc
                .get("inputTranscription")
                .or_else(|| sc.get("input_transcription"))
                .and_then(Value::as_object)
            {
                let piece = tx.get("text").and_then(Value::as_str).unwrap_or("");
                self.heard.push_str(piece);
                if !piece.trim().is_empty() {
                    self.last_piece.clear();
                    self.last_piece.push_str(piece);
                }
                if tx.get("finished").and_then(Value::as_bool).unwrap_or(false) {
                    if !self.heard.is_empty() {
                        events.push(LiveEvent::TranscriptIn {
                            text: std::mem::take(&mut self.heard),
                            final_utterance: true,
                            last_piece: Some(std::mem::take(&mut self.last_piece)),
                        });
                    } else {
                        self.reset();
                    }
                } else if !piece.is_empty() {
                    events.push(LiveEvent::TranscriptIn {
                        text: piece.to_string(),
                        final_utterance: false,
                        last_piece: None,
                    });
                }
            }

            // Text riding on the interrupted message is the tail of the reply just
            // cut off. Drop display text on the interrupted frame while keeping audio.
            let interrupted = sc
                .get("interrupted")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if interrupted {
                events.push(LiveEvent::Interrupted);
            }

            if let Some(turn) = sc
                .get("modelTurn")
                .or_else(|| sc.get("model_turn"))
                .and_then(Value::as_object)
                && let Some(parts) = turn.get("parts").and_then(Value::as_array)
            {
                for part in parts {
                    let Some(part_obj) = part.as_object() else {
                        continue;
                    };
                    if part_obj
                        .get("thought")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                    {
                        continue;
                    }
                    if let Some(inline) = part_obj
                        .get("inlineData")
                        .or_else(|| part_obj.get("inline_data"))
                        .and_then(Value::as_object)
                        && let Some(b64) = inline
                            .get("data")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        && let Ok(audio) = base64::engine::general_purpose::STANDARD.decode(b64)
                    {
                        events.push(LiveEvent::AudioOut { data: audio });
                    }
                    if !interrupted
                        && let Some(text) = part_obj
                            .get("text")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                    {
                        events.push(LiveEvent::TranscriptOut {
                            text: text.to_string(),
                        });
                    }
                }
            }

            if !interrupted
                && let Some(out_tx) = sc
                    .get("outputTranscription")
                    .or_else(|| sc.get("output_transcription"))
                    .and_then(Value::as_object)
                && let Some(text) = out_tx
                    .get("text")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
            {
                events.push(LiveEvent::TranscriptOut {
                    text: text.to_string(),
                });
            }

            let turn_complete = sc
                .get("turnComplete")
                .or_else(|| sc.get("turn_complete"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let interaction_status = sc
                .get("interactionStatus")
                .or_else(|| sc.get("interaction_status"))
                .and_then(Value::as_str);
            if turn_complete && interaction_status != Some("IN_PROGRESS") {
                events.push(LiveEvent::TurnComplete);
            }
        }

        if let Some(meta) = obj
            .get("usageMetadata")
            .or_else(|| obj.get("usage_metadata"))
            .filter(|v| v.is_object())
        {
            events.push(LiveEvent::Usage(usage_from(meta)));
        }

        events
    }
}

/// Parsed result of a single server frame during `GeminiLiveSession::receive_turn`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct TurnFrameOutcome {
    pub text_deltas: Vec<String>,
    pub audio_chunks: Vec<Vec<u8>>,
    pub input_transcription: Option<String>,
    pub interrupted: bool,
    pub turn_complete: bool,
}

/// Parse one server message for single-turn `receive_turn` semantics.
pub fn parse_turn_message(
    msg: &Value,
    api_key: &str,
    state: &mut LiveSessionState,
    mut timing: Option<&mut StreamTiming>,
) -> Result<TurnFrameOutcome, ProviderError> {
    let Some(obj) = msg.as_object() else {
        return Ok(TurnFrameOutcome::default());
    };

    if let Some(err) = obj.get("error") {
        return Err(ProviderError::Transport(format!(
            "Gemini Live error: {}",
            stream_error_text(err, api_key)
        )));
    }

    if let Some(usage) = obj
        .get("usageMetadata")
        .or_else(|| obj.get("usage_metadata"))
        .and_then(Value::as_object)
        && let Some(t) = timing.as_deref_mut()
    {
        if let Some(prompt) = usage
            .get("promptTokenCount")
            .or_else(|| usage.get("prompt_token_count"))
        {
            t.input_tokens = Some(json_u64(Some(prompt)));
        }
        if let Some(resp) = usage
            .get("responseTokenCount")
            .or_else(|| usage.get("response_token_count"))
        {
            t.output_tokens = Some(json_u64(Some(resp)));
        }
    }

    let mut outcome = TurnFrameOutcome::default();
    let Some(sc) = obj
        .get("serverContent")
        .or_else(|| obj.get("server_content"))
        .and_then(Value::as_object)
    else {
        return Ok(outcome);
    };

    if let Some(in_tx) = sc
        .get("inputTranscription")
        .or_else(|| sc.get("input_transcription"))
        .and_then(Value::as_object)
        && let Some(text) = in_tx
            .get("text")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
    {
        outcome.input_transcription = Some(text.to_string());
    }

    if sc
        .get("interrupted")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        state.interrupted_count = state.interrupted_count.saturating_add(1);
        outcome.interrupted = true;
        return Ok(outcome);
    }

    if let Some(model_turn) = sc
        .get("modelTurn")
        .or_else(|| sc.get("model_turn"))
        .and_then(Value::as_object)
        && let Some(parts) = model_turn.get("parts").and_then(Value::as_array)
    {
        for part in parts {
            let Some(part_obj) = part.as_object() else {
                continue;
            };
            if part_obj
                .get("thought")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                continue;
            }
            if let Some(inline) = part_obj
                .get("inlineData")
                .or_else(|| part_obj.get("inline_data"))
                .and_then(Value::as_object)
                && let Some(b64) = inline
                    .get("data")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                && let Ok(audio) = base64::engine::general_purpose::STANDARD.decode(b64)
            {
                outcome.audio_chunks.push(audio);
            }
            if let Some(text) = part_obj
                .get("text")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                if let Some(t) = timing.as_deref_mut() {
                    t.mark_token();
                }
                outcome.text_deltas.push(text.to_string());
            }
        }
    }

    if let Some(out_tx) = sc
        .get("outputTranscription")
        .or_else(|| sc.get("output_transcription"))
        .and_then(Value::as_object)
        && let Some(text) = out_tx
            .get("text")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
    {
        if let Some(t) = timing.as_deref_mut() {
            t.mark_token();
        }
        outcome.text_deltas.push(text.to_string());
    }

    let turn_complete = sc
        .get("turnComplete")
        .or_else(|| sc.get("turn_complete"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let interaction_status = sc
        .get("interactionStatus")
        .or_else(|| sc.get("interaction_status"))
        .and_then(Value::as_str);
    if turn_complete && interaction_status != Some("IN_PROGRESS") {
        if let Some(t) = timing {
            t.mark_done();
        }
        outcome.turn_complete = true;
    }

    Ok(outcome)
}

/// Cloneable handle to signal barge-in cancellation from another task.
#[derive(Debug, Clone)]
pub struct CancelHandle {
    cancelled: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl CancelHandle {
    pub fn new() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
            notify: Arc::new(Notify::new()),
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    pub fn reset(&self) {
        self.cancelled.store(false, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

impl Default for CancelHandle {
    fn default() -> Self {
        Self::new()
    }
}

/// Callback type invoked with decoded PCM16LE audio chunks.
pub type AudioCallback<'a> = &'a mut dyn FnMut(&[u8]);

/// Optional callbacks invoked while receiving a single turn via [`GeminiLiveSession::receive_turn`].
#[derive(Default)]
pub struct TurnCallbacks<'a> {
    pub on_text: Option<&'a mut dyn FnMut(&str)>,
    pub on_audio: Option<AudioCallback<'a>>,
    pub on_input_transcription: Option<&'a mut dyn FnMut(&str)>,
    pub on_interrupt: Option<&'a mut dyn FnMut()>,
}

/// Managed persistent Gemini Live WebSocket session with 1 fps video cap,
/// barge-in cancellation, context compression, and automatic session resumption.
pub struct GeminiLiveSession {
    pub model: String,
    api_key: String,
    pub base_url: String,
    pub config: LiveSessionConfig,
    pub system_instruction: String,
    pub tools: Vec<ToolSpec>,
    pub max_tokens: Option<u32>,
    pub state: LiveSessionState,
    ws: Option<WsStream>,
    epoch: Instant,
    last_frame_at_s: Option<f64>,
    last_send_at_s: Option<f64>,
    cancel_handle: CancelHandle,
    closed: bool,
}

impl GeminiLiveSession {
    /// Create a new (disconnected) Gemini Live session.
    pub fn new(
        model: impl Into<String>,
        api_key: impl Into<String>,
        base_url: impl Into<String>,
        config: LiveSessionConfig,
        system_instruction: impl Into<String>,
        tools: Vec<ToolSpec>,
        max_tokens: Option<u32>,
    ) -> Self {
        let raw_model = model.into();
        let model = raw_model
            .strip_prefix("models/")
            .unwrap_or(&raw_model)
            .to_string();
        let raw_base = base_url.into();
        let base_url = if raw_base.trim().is_empty() {
            DEFAULT_BASE_URL.to_string()
        } else {
            raw_base.trim().trim_end_matches('/').to_string()
        };
        Self {
            model,
            api_key: api_key.into(),
            base_url,
            config,
            system_instruction: system_instruction.into(),
            tools,
            max_tokens,
            state: LiveSessionState::default(),
            ws: None,
            epoch: Instant::now(),
            last_frame_at_s: None,
            last_send_at_s: None,
            cancel_handle: CancelHandle::new(),
            closed: false,
        }
    }

    /// Replace the session state (used by `GeminiLiveProvider` to persist resumption handles).
    pub fn with_state(mut self, state: LiveSessionState) -> Self {
        self.state = state;
        self
    }

    /// Return a cloneable handle that can cancel an in-flight `receive_turn`.
    pub fn cancel_handle(&self) -> CancelHandle {
        self.cancel_handle.clone()
    }

    /// Monotonic seconds elapsed since this session was constructed.
    pub fn now_s(&self) -> f64 {
        self.epoch.elapsed().as_secs_f64()
    }

    /// Seconds elapsed since the last message was sent (0.0 if none sent yet).
    pub fn idle_s(&self) -> f64 {
        match self.last_send_at_s {
            Some(last) => (self.now_s() - last).max(0.0),
            None => 0.0,
        }
    }

    /// True if a WebSocket connection is currently open.
    pub fn is_connected(&self) -> bool {
        self.ws.is_some()
    }

    /// Open the WebSocket, send `setup`, and wait for `setupComplete`.
    pub async fn connect(
        &mut self,
        timing: Option<&mut StreamTiming>,
    ) -> Result<(), ProviderError> {
        self.closed = false;
        skyproto::transport::ensure_crypto_provider();
        let ws_url = build_ws_url(&self.base_url);
        let mut request = ws_url.into_client_request().map_err(|e| {
            ProviderError::Config(format!("invalid Gemini Live WebSocket URL: {e}"))
        })?;
        let header_value = HeaderValue::from_str(&self.api_key)
            .map_err(|e| ProviderError::Config(format!("invalid Gemini API key header: {e}")))?;
        request
            .headers_mut()
            .insert(HeaderName::from_static("x-goog-api-key"), header_value);

        let (ws, _) = connect_async(request).await.map_err(|e| {
            ProviderError::Transport(redact_key_text(&e.to_string(), &self.api_key))
        })?;
        self.ws = Some(ws);

        let setup_res = async {
            if let Some(t) = timing {
                t.mark_headers();
            }
            let now_s = self.now_s();
            let handle = self.state.valid_handle(now_s).map(str::to_string);
            let setup_msg = build_setup_message(
                &self.model,
                &self.config,
                &self.system_instruction,
                &self.tools,
                self.max_tokens,
                handle.as_deref(),
            );
            self.send_json(&setup_msg).await?;
            self.await_setup_complete().await
        }
        .await;

        if setup_res.is_err() {
            self.close().await;
        }
        setup_res
    }

    async fn await_setup_complete(&mut self) -> Result<(), ProviderError> {
        let deadline = Instant::now() + self.config.recv_timeout();
        loop {
            let now = Instant::now();
            if now >= deadline {
                return Err(ProviderError::Transport(
                    "Gemini Live setup timed out".to_string(),
                ));
            }
            let remaining = deadline - now;
            let raw_msg = self.recv_raw_with_timeout(remaining).await?;
            let msg = decode_ws_text(&raw_msg)?;
            self.state.apply_control_fields(&msg, self.now_s());
            if let Some(err) = msg.get("error") {
                return Err(ProviderError::Transport(format!(
                    "Gemini Live setup error: {}",
                    stream_error_text(err, &self.api_key)
                )));
            }
            if msg.get("setupComplete").is_some() || msg.get("setup_complete").is_some() {
                return Ok(());
            }
        }
    }

    /// Close the WebSocket connection cleanly.
    pub async fn close(&mut self) {
        self.closed = true;
        if let Some(mut ws) = self.ws.take() {
            let _ = ws.close(None).await;
        }
    }

    /// Reconnect using the latest valid session resumption handle within `max_reconnects`.
    pub async fn reconnect(
        &mut self,
        timing: Option<&mut StreamTiming>,
    ) -> Result<bool, ProviderError> {
        if !self.config.enable_session_resumption {
            return Ok(false);
        }
        if self.state.reconnect_count >= self.config.max_reconnects {
            return Ok(false);
        }
        if self.state.valid_handle(self.now_s()).is_none() {
            return Ok(false);
        }
        self.close().await;
        self.state.reconnect_count = self.state.reconnect_count.saturating_add(1);
        self.state.go_away_received = false;
        self.connect(timing).await?;
        Ok(true)
    }

    /// Proactively rotate the WebSocket with the saved resumption handle (no reconnect budget).
    async fn rotate(&mut self) -> bool {
        if let Some(mut ws) = self.ws.take() {
            let _ = ws.close(None).await;
        }
        self.state.reconnect_count = self.state.reconnect_count.saturating_add(1);
        self.state.go_away_received = false;
        self.connect(None).await.is_ok()
    }

    async fn send_json(&mut self, payload: &Value) -> Result<(), ProviderError> {
        let Some(ws) = self.ws.as_mut() else {
            return Err(ProviderError::Transport(
                "Gemini Live WebSocket is not connected".to_string(),
            ));
        };
        let encoded = serde_json::to_string(payload)
            .map_err(|e| ProviderError::Transport(format!("failed to serialize payload: {e}")))?;
        ws.send(WsMessage::Text(encoded.into()))
            .await
            .map_err(|e| self.ws_error(e))?;
        self.last_send_at_s = Some(self.now_s());
        Ok(())
    }

    fn ws_error(&self, err: WsError) -> ProviderError {
        let scrubbed = redact_key_text(&err.to_string(), &self.api_key);
        ProviderError::Transport(format!("Gemini Live WebSocket error: {scrubbed}"))
    }

    fn format_close_error(
        &self,
        frame: Option<&tokio_tungstenite::tungstenite::protocol::CloseFrame>,
    ) -> ProviderError {
        let (code, reason) = match frame {
            Some(cf) => {
                let code: u16 = cf.code.into();
                let reason = redact_key_text(cf.reason.trim(), &self.api_key);
                (code, reason)
            }
            None => (1006, String::new()),
        };
        let detail = if reason.is_empty() {
            format!("code={code}")
        } else {
            format!("code={code}, reason={reason}")
        };
        ProviderError::Transport(format!("Gemini Live WebSocket closed ({detail})"))
    }

    async fn recv_raw_with_timeout(&mut self, timeout: Duration) -> Result<String, ProviderError> {
        let deadline = Instant::now() + timeout;
        loop {
            let now = Instant::now();
            if now >= deadline {
                return Err(ProviderError::Transport(
                    "Gemini Live receive timed out".to_string(),
                ));
            }
            let remaining = deadline - now;
            let Some(ws) = self.ws.as_mut() else {
                return Err(ProviderError::Transport(
                    "Gemini Live WebSocket is not connected".to_string(),
                ));
            };
            let next_item = tokio::time::timeout(remaining, ws.next())
                .await
                .map_err(|_| {
                    ProviderError::Transport("Gemini Live receive timed out".to_string())
                })?;
            match next_item {
                Some(Ok(WsMessage::Text(txt))) => return Ok(txt.to_string()),
                Some(Ok(WsMessage::Binary(bin))) => {
                    let text = String::from_utf8(bin.to_vec()).map_err(|e| {
                        ProviderError::Transport(format!("Gemini Live sent invalid UTF-8: {e}"))
                    })?;
                    return Ok(text);
                }
                Some(Ok(WsMessage::Close(frame))) => {
                    return Err(self.format_close_error(frame.as_ref()));
                }
                Some(Ok(WsMessage::Ping(_) | WsMessage::Pong(_) | WsMessage::Frame(_))) => continue,
                Some(Err(e)) => return Err(self.ws_error(e)),
                None => return Err(self.format_close_error(None)),
            }
        }
    }

    /// Answer `toolCall.functionCalls` with one or more [`ToolFunctionResponse`]s.
    pub async fn send_tool_response(
        &mut self,
        responses: &[ToolFunctionResponse],
    ) -> Result<(), ProviderError> {
        let payload = build_tool_response_message(responses);
        self.send_json(&payload).await
    }

    /// Send one raw 16-bit little-endian mono PCM audio chunk.
    pub async fn send_audio(
        &mut self,
        pcm_chunk: &[u8],
        sample_rate: Option<u32>,
    ) -> Result<(), ProviderError> {
        if pcm_chunk.is_empty() {
            return Ok(());
        }
        let rate = sample_rate.unwrap_or(self.config.audio_sample_rate);
        self.state.audio_bytes_sent = self
            .state
            .audio_bytes_sent
            .saturating_add(pcm_chunk.len() as u64);
        let payload = build_audio_input_message(pcm_chunk, rate);
        self.send_json(&payload).await
    }

    /// Flush cached server audio at end of utterance or mic pause.
    pub async fn send_audio_end(&mut self) -> Result<(), ProviderError> {
        let payload = build_audio_stream_end_message();
        self.send_json(&payload).await
    }

    /// Send a JPEG screen frame, enforcing Gemini Live's `<= 1 fps` cap.
    ///
    /// Returns `Ok(true)` if sent, `Ok(false)` if dropped due to rate limiting.
    /// When `wait == true`, sleeps until the next frame slot instead of dropping.
    pub async fn send_frame(
        &mut self,
        frame: &MediaFrame,
        wait: bool,
    ) -> Result<bool, ProviderError> {
        let min_interval_s = self.config.clamped_min_frame_interval().as_secs_f64();
        let mut now_s = self.now_s();
        if let Some(last) = self.last_frame_at_s {
            let elapsed = now_s - last;
            if elapsed < min_interval_s {
                if !wait {
                    self.state.frames_dropped_rate_limit =
                        self.state.frames_dropped_rate_limit.saturating_add(1);
                    return Ok(false);
                }
                tokio::time::sleep(Duration::from_secs_f64(min_interval_s - elapsed)).await;
                now_s = self.now_s();
            }
        }

        self.last_frame_at_s = Some(now_s);
        self.state.frames_sent = self.state.frames_sent.saturating_add(1);
        let payload = build_video_input_message(frame);
        self.send_json(&payload).await?;
        Ok(true)
    }

    /// Send realtime text input (`realtimeInput.text`).
    pub async fn send_text(&mut self, text: &str) -> Result<(), ProviderError> {
        if text.is_empty() {
            return Ok(());
        }
        let payload = build_text_input_message(text);
        self.send_json(&payload).await
    }

    /// Send structured conversation turns via `clientContent`.
    pub async fn send_client_content(
        &mut self,
        messages: &[ConversationMessage],
        turn_complete: bool,
        images: &[MediaFrame],
    ) -> Result<(), ProviderError> {
        let Some(payload) = build_client_content_message(messages, turn_complete, images) else {
            return Ok(());
        };
        if !images.is_empty() {
            self.state.frames_sent = self.state.frames_sent.saturating_add(images.len() as u64);
        }
        self.send_json(&payload).await
    }

    /// Barge-in cancel: stop yielding the active turn and interrupt server generation.
    pub async fn cancel(&mut self) {
        self.cancel_handle.cancel();
        if self.ws.is_some() && !self.closed {
            let payload = build_cancel_message(self.config.disable_automatic_vad);
            let _ = self.send_json(&payload).await;
        }
    }

    /// Clear any previous barge-in cancellation signal.
    pub fn reset_cancel(&self) {
        self.cancel_handle.reset();
    }

    /// Receive the next decoded server JSON message for an always-on session.
    ///
    /// Proactively rotates the WebSocket on `goAway` and automatically reconnects
    /// using the saved resumption handle when the socket drops.
    pub async fn recv_message(&mut self) -> Result<Value, ProviderError> {
        loop {
            if self.state.go_away_received
                && self.state.valid_handle(self.now_s()).is_some()
                && !self.rotate().await
            {
                return Err(ProviderError::Transport(
                    "Gemini Live WebSocket rotation failed".to_string(),
                ));
            }

            let Some(ws) = self.ws.as_mut() else {
                return Err(ProviderError::Transport(
                    "Gemini Live WebSocket is not connected".to_string(),
                ));
            };

            let raw_res = match ws.next().await {
                Some(Ok(WsMessage::Text(txt))) => Ok(txt.to_string()),
                Some(Ok(WsMessage::Binary(bin))) => String::from_utf8(bin.to_vec()).map_err(|e| {
                    ProviderError::Transport(format!("Gemini Live sent invalid UTF-8: {e}"))
                }),
                Some(Ok(WsMessage::Ping(_) | WsMessage::Pong(_) | WsMessage::Frame(_))) => continue,
                Some(Ok(WsMessage::Close(frame))) => {
                    if !self.closed
                        && self.state.valid_handle(self.now_s()).is_some()
                        && self.rotate().await
                    {
                        continue;
                    }
                    return Err(self.format_close_error(frame.as_ref()));
                }
                Some(Err(e)) => {
                    if !self.closed
                        && self.state.valid_handle(self.now_s()).is_some()
                        && self.rotate().await
                    {
                        continue;
                    }
                    return Err(self.ws_error(e));
                }
                None => {
                    if !self.closed
                        && self.state.valid_handle(self.now_s()).is_some()
                        && self.rotate().await
                    {
                        continue;
                    }
                    return Err(self.format_close_error(None));
                }
            };

            let raw = raw_res?;
            let msg = decode_ws_text(&raw)?;
            self.state.apply_control_fields(&msg, self.now_s());
            return Ok(msg);
        }
    }

    /// Receive all text deltas for the active model turn until complete or cancelled.
    ///
    /// Automatically reconnects with the saved session resumption handle if the
    /// server rotates the WebSocket (`goAway` or connection drop).
    pub async fn receive_turn(
        &mut self,
        mut timing: Option<&mut StreamTiming>,
        callbacks: &mut TurnCallbacks<'_>,
    ) -> Result<String, ProviderError> {
        self.cancel_handle.reset();
        let mut full_text = String::new();
        let timeout = self.config.recv_timeout();

        loop {
            if self.cancel_handle.is_cancelled() {
                return Ok(full_text);
            }

            let raw_opt = {
                let Some(ws) = self.ws.as_mut() else {
                    return Err(ProviderError::Transport(
                        "Gemini Live WebSocket is not connected".to_string(),
                    ));
                };
                let cancel_notify = self.cancel_handle.notify.clone();
                tokio::select! {
                    _ = cancel_notify.notified() => {
                        return Ok(full_text);
                    }
                    _ = tokio::time::sleep(timeout) => {
                        return Err(ProviderError::Transport(
                            "Gemini Live receive timed out".to_string(),
                        ));
                    }
                    item = ws.next() => item,
                }
            };

            let raw_text = match raw_opt {
                Some(Ok(WsMessage::Text(txt))) => txt.to_string(),
                Some(Ok(WsMessage::Binary(bin))) => {
                    String::from_utf8(bin.to_vec()).map_err(|e| {
                        ProviderError::Transport(format!("Gemini Live sent invalid UTF-8: {e}"))
                    })?
                }
                Some(Ok(WsMessage::Ping(_) | WsMessage::Pong(_) | WsMessage::Frame(_))) => continue,
                Some(Ok(WsMessage::Close(frame))) => {
                    if self.reconnect(timing.as_deref_mut()).await? {
                        continue;
                    }
                    return Err(self.format_close_error(frame.as_ref()));
                }
                Some(Err(e)) => {
                    if self.reconnect(timing.as_deref_mut()).await? {
                        continue;
                    }
                    return Err(self.ws_error(e));
                }
                None => {
                    if self.reconnect(timing.as_deref_mut()).await? {
                        continue;
                    }
                    return Err(self.format_close_error(None));
                }
            };

            let msg = decode_ws_text(&raw_text)?;
            self.state.apply_control_fields(&msg, self.now_s());

            let has_server_content = msg
                .get("serverContent")
                .or_else(|| msg.get("server_content"))
                .is_some_and(Value::is_object);

            let outcome =
                parse_turn_message(&msg, &self.api_key, &mut self.state, timing.as_deref_mut())?;

            if !has_server_content {
                if self.state.go_away_received
                    && self.state.resumable
                    && self.state.valid_handle(self.now_s()).is_some()
                    && self.reconnect(timing.as_deref_mut()).await?
                {
                    continue;
                }
                continue;
            }

            if let Some(in_text) = outcome.input_transcription.as_deref()
                && let Some(cb) = callbacks.on_input_transcription.as_deref_mut()
            {
                cb(in_text);
            }

            if outcome.interrupted {
                if let Some(cb) = callbacks.on_interrupt.as_deref_mut() {
                    cb();
                }
                return Ok(full_text);
            }

            for chunk in &outcome.audio_chunks {
                if let Some(cb) = callbacks.on_audio.as_deref_mut() {
                    cb(chunk);
                }
            }

            for delta in &outcome.text_deltas {
                full_text.push_str(delta);
                if let Some(cb) = callbacks.on_text.as_deref_mut() {
                    cb(delta);
                }
            }

            if outcome.turn_complete {
                return Ok(full_text);
            }
        }
    }
}

/// Always-on Gemini Live backend (`live/gemini.py`).
///
/// Wraps [`GeminiLiveSession`] with 16 kHz PCM16 resampling, `LiveEvent` emission,
/// and utterance piece accumulation.
pub struct GeminiLiveBackend {
    pub model: String,
    pub name: String,
    api_key: String,
    pub base_url: String,
    pub config: LiveSessionConfig,
    pub session: Option<GeminiLiveSession>,
    pub frames_sent: u64,
    parser: LiveEventParser,
}

impl GeminiLiveBackend {
    pub const MAX_FPS: f64 = MAX_VIDEO_FPS;
    pub const BURST_FPS: f64 = MAX_VIDEO_FPS;
    pub const AUDIO_RATE: u32 = DEFAULT_AUDIO_SAMPLE_RATE;
    pub const PREFERS_CROPS: bool = false;

    /// Construct a new always-on Gemini Live backend.
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: Option<String>,
        silence_ms: Option<u32>,
        proactive_video: bool,
        thinking_level: Option<String>,
        media_resolution: Option<String>,
    ) -> Result<Self, ProviderError> {
        let key = api_key.filter(|k| !k.trim().is_empty()).ok_or_else(|| {
            ProviderError::Config("no Gemini API key (set GEMINI_API_KEY)".to_string())
        })?;
        let raw_model = model.into();
        let clean_model = if raw_model.trim().is_empty() {
            DEFAULT_LIVE_BACKEND_MODEL.to_string()
        } else {
            raw_model
                .trim()
                .strip_prefix("models/")
                .unwrap_or(raw_model.trim())
                .to_string()
        };
        let base_url = base_url
            .filter(|u| !u.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());
        let config = LiveSessionConfig::for_live_backend(
            silence_ms,
            proactive_video,
            thinking_level,
            media_resolution,
        );
        let name = format!("gemini-live:{clean_model}");
        Ok(Self {
            model: clean_model,
            name,
            api_key: key,
            base_url,
            config,
            session: None,
            frames_sent: 0,
            parser: LiveEventParser::new(),
        })
    }

    /// Convenience constructor with default `gemini-live-1`, `300 ms` silence,
    /// and `MEDIA_RESOLUTION_LOW`.
    pub fn with_defaults(
        model: Option<&str>,
        api_key: Option<String>,
        base_url: Option<String>,
    ) -> Result<Self, ProviderError> {
        Self::new(
            model.unwrap_or(DEFAULT_LIVE_BACKEND_MODEL),
            api_key,
            base_url,
            Some(DEFAULT_SILENCE_MS),
            false,
            None,
            Some(DEFAULT_MEDIA_RESOLUTION.to_string()),
        )
    }

    /// Open the underlying persistent `GeminiLiveSession`.
    pub async fn connect(
        &mut self,
        system: &str,
        tools: Vec<ToolSpec>,
    ) -> Result<(), ProviderError> {
        self.parser.reset();
        let mut session = GeminiLiveSession::new(
            self.model.clone(),
            self.api_key.clone(),
            self.base_url.clone(),
            self.config.clone(),
            system,
            tools,
            None,
        );
        session.connect(None).await?;
        self.session = Some(session);
        Ok(())
    }

    /// Number of WebSocket reconnects/rotations performed by the active session.
    pub fn reconnects(&self) -> u64 {
        self.session.as_ref().map_or(0, |s| s.state.reconnect_count)
    }

    /// Seconds since the last outbound message on the active session.
    pub fn idle_s(&self) -> f64 {
        self.session.as_ref().map_or(0.0, GeminiLiveSession::idle_s)
    }

    /// Resample mono PCM16LE audio to 16 kHz and send it over `realtimeInput.audio`.
    pub async fn send_audio(&mut self, pcm: &[u8], rate: u32) -> Result<(), ProviderError> {
        let session = self.session.as_mut().ok_or_else(|| {
            ProviderError::Transport("Gemini Live backend is not connected".to_string())
        })?;
        if rate == Self::AUDIO_RATE {
            session.send_audio(pcm, Some(Self::AUDIO_RATE)).await
        } else {
            let chunk = resample_pcm16(pcm, rate, Self::AUDIO_RATE);
            session.send_audio(&chunk, Some(Self::AUDIO_RATE)).await
        }
    }

    /// Send a screen frame (non-blocking 1 fps cap). Increments `frames_sent` if accepted.
    pub async fn send_frame(
        &mut self,
        frame: &MediaFrame,
        _note: &str,
    ) -> Result<bool, ProviderError> {
        let session = self.session.as_mut().ok_or_else(|| {
            ProviderError::Transport("Gemini Live backend is not connected".to_string())
        })?;
        let ok = session.send_frame(frame, false).await?;
        if ok {
            self.frames_sent = self.frames_sent.saturating_add(1);
        }
        Ok(ok)
    }

    /// Send realtime text to the live session.
    pub async fn send_text(&mut self, text: &str) -> Result<(), ProviderError> {
        let session = self.session.as_mut().ok_or_else(|| {
            ProviderError::Transport("Gemini Live backend is not connected".to_string())
        })?;
        session.send_text(text).await
    }

    /// Send a single function tool execution result back to Gemini Live.
    pub async fn send_tool_result(
        &mut self,
        call_id: &str,
        name: &str,
        result: Value,
    ) -> Result<(), ProviderError> {
        let session = self.session.as_mut().ok_or_else(|| {
            ProviderError::Transport("Gemini Live backend is not connected".to_string())
        })?;
        let resp = ToolFunctionResponse::new(call_id, name, result);
        session.send_tool_response(&[resp]).await
    }

    /// Receive the next server message and convert it into [`LiveEvent`]s.
    ///
    /// On transport/protocol failure, returns `[LiveEvent::Error { .. }, LiveEvent::Closed]`.
    pub async fn next_events(&mut self) -> Vec<LiveEvent> {
        let Some(session) = self.session.as_mut() else {
            return vec![
                LiveEvent::Error {
                    text: "Gemini Live backend is not connected".to_string(),
                },
                LiveEvent::Closed,
            ];
        };
        match session.recv_message().await {
            Ok(msg) => self.parser.parse_message(&msg, &self.api_key),
            Err(exc) => vec![
                LiveEvent::Error {
                    text: redact_key_text(&exc.to_string(), &self.api_key),
                },
                LiveEvent::Closed,
            ],
        }
    }

    /// Close the underlying live session.
    pub async fn close(&mut self) {
        if let Some(mut session) = self.session.take() {
            session.close().await;
        }
    }
}

/// Single-turn provider adapter for Gemini Live (`providers/gemini_live.py`).
///
/// Supports optional persistence of session resumption handles across turns,
/// inline images for typed turns, and paced realtime video + PCM audio for voice turns.
pub struct GeminiLiveProvider {
    pub model: String,
    pub name: String,
    api_key: Option<String>,
    pub base_url: String,
    pub config: LiveSessionConfig,
    pub persist_resumption: bool,
    pub state: LiveSessionState,
    pub timing: StreamTiming,
}

impl GeminiLiveProvider {
    pub const SUPPORTS_IMAGES: bool = true;
    pub const SUPPORTS_AUDIO_IN: bool = true;
    pub const COORDINATE_SPACE: &'static str = "norm1000";

    pub fn new(
        model: Option<&str>,
        api_key: Option<String>,
        base_url: Option<&str>,
        config: Option<LiveSessionConfig>,
        persist_resumption: bool,
    ) -> Self {
        let raw_model = model
            .filter(|m| !m.trim().is_empty())
            .unwrap_or(DEFAULT_MODEL);
        let clean_model = raw_model
            .strip_prefix("models/")
            .unwrap_or(raw_model)
            .to_string();
        let base_url = base_url
            .filter(|u| !u.trim().is_empty())
            .unwrap_or(DEFAULT_BASE_URL)
            .trim()
            .trim_end_matches('/')
            .to_string();
        let name = format!("gemini-live:{clean_model}");
        Self {
            model: clean_model,
            name,
            api_key,
            base_url,
            config: config.unwrap_or_default(),
            persist_resumption,
            state: LiveSessionState::default(),
            timing: StreamTiming::new(),
        }
    }

    /// Create a configured [`GeminiLiveSession`] ready for `connect()`.
    pub fn open_session(
        &self,
        system_instruction: &str,
        tools: Vec<ToolSpec>,
        max_tokens: Option<u32>,
    ) -> Result<GeminiLiveSession, ProviderError> {
        let key = self
            .api_key
            .as_deref()
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| {
                ProviderError::Config("no Gemini API key (set GEMINI_API_KEY)".to_string())
            })?;
        let state = if self.persist_resumption {
            self.state.clone()
        } else {
            LiveSessionState::default()
        };
        Ok(GeminiLiveSession::new(
            self.model.clone(),
            key,
            self.base_url.clone(),
            self.config.clone(),
            system_instruction,
            tools,
            max_tokens,
        )
        .with_state(state))
    }

    /// Run one complete Gemini Live turn:
    /// - Typed turns with images embed frames inline in `clientContent` for
    ///   deterministic ordering.
    /// - Voice turns (with `audio_chunks`) stream realtime video frames + PCM audio
    ///   chunks followed by `audioStreamEnd`.
    #[allow(clippy::too_many_arguments)]
    pub async fn stream_turn(
        &mut self,
        messages: &[ConversationMessage],
        images: &[MediaFrame],
        tools: Vec<ToolSpec>,
        max_tokens: u32,
        audio_chunks: Option<&[Vec<u8>]>,
        pace_images: Option<bool>,
        callbacks: &mut TurnCallbacks<'_>,
    ) -> Result<String, ProviderError> {
        self.timing = StreamTiming::new();

        let mut system_instruction = String::new();
        for msg in messages {
            if msg.role == "system" && !msg.content.is_empty() {
                if !system_instruction.is_empty() {
                    system_instruction.push_str("\n\n");
                }
                system_instruction.push_str(&msg.content);
            }
        }
        let mut non_system: Vec<ConversationMessage> = messages
            .iter()
            .filter(|m| m.role != "system")
            .cloned()
            .collect();

        let mut session = self.open_session(&system_instruction, tools, Some(max_tokens))?;
        let result = async {
            session.connect(Some(&mut self.timing)).await?;

            let inline = audio_chunks.is_none() && !images.is_empty();
            if inline {
                if non_system.is_empty() {
                    non_system.push(ConversationMessage::user(DEFAULT_PROMPT));
                }
            } else {
                let wait = pace_images.unwrap_or(audio_chunks.is_none());
                for frame in images {
                    session.send_frame(frame, wait).await?;
                }
            }

            if let Some(chunks) = audio_chunks {
                if !non_system.is_empty() {
                    session.send_client_content(&non_system, false, &[]).await?;
                }
                let mut sent_audio = false;
                for chunk in chunks {
                    if !chunk.is_empty() {
                        sent_audio = true;
                        session.send_audio(chunk, None).await?;
                    }
                }
                if sent_audio {
                    session.send_audio_end().await?;
                } else if !non_system.is_empty() {
                    session.send_client_content(&[], true, &[]).await?;
                }
            } else if !non_system.is_empty() {
                let inline_images = if inline { images } else { &[] };
                session
                    .send_client_content(&non_system, true, inline_images)
                    .await?;
            } else {
                session.send_text(DEFAULT_PROMPT).await?;
            }

            session
                .receive_turn(Some(&mut self.timing), callbacks)
                .await
        }
        .await;

        if self.persist_resumption {
            self.state = session.state.clone();
        }
        session.close().await;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_ws_url_derives_from_rest_and_preserves_bidi() {
        assert_eq!(
            build_ws_url(DEFAULT_BASE_URL),
            "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
        );
        assert_eq!(
            build_ws_url("https://generativelanguage.googleapis.com/v1alpha"),
            "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent"
        );
        assert_eq!(
            build_ws_url("http://127.0.0.1:8080/v1"),
            "ws://127.0.0.1:8080/ws/google.ai.generativelanguage.v1.GenerativeService.BidiGenerateContent"
        );
        let direct = "wss://proxy.example.com/custom/BidiGenerateContent?foo=bar";
        assert_eq!(build_ws_url(direct), direct);
    }

    #[test]
    fn build_setup_message_includes_thinking_non_blocking_tools_and_resumption() {
        let mut cfg = LiveSessionConfig::for_live_backend(
            Some(300),
            true,
            Some("MEDIUM".to_string()),
            Some("MEDIA_RESOLUTION_LOW".to_string()),
        );
        cfg.compression_trigger_tokens = Some(24_000);
        cfg.compression_target_tokens = Some(12_000);
        cfg.prefix_padding_ms = Some(150);
        cfg.turn_coverage = Some("TURN_INCLUDES_ALL_INPUT".to_string());

        let tools = vec![ToolSpec::new(
            "click",
            "Click at coordinates",
            Some(json!({
                "type": "OBJECT",
                "properties": { "x": { "type": "INTEGER" }, "y": { "type": "INTEGER" } }
            })),
        )];

        let payload = build_setup_message(
            "gemini-4-live",
            &cfg,
            "You are a desktop assistant.",
            &tools,
            Some(1024),
            Some("handle-abc-123"),
        );

        let setup = &payload["setup"];
        assert_eq!(setup["model"], "models/gemini-4-live");
        assert_eq!(
            setup["generationConfig"]["responseModalities"],
            json!(["AUDIO"])
        );
        assert_eq!(setup["generationConfig"]["maxOutputTokens"], 1024);
        assert_eq!(
            setup["generationConfig"]["mediaResolution"],
            "MEDIA_RESOLUTION_LOW"
        );
        assert_eq!(
            setup["generationConfig"]["thinkingConfig"]["thinkingLevel"],
            "MEDIUM"
        );
        assert_eq!(
            setup["systemInstruction"]["parts"][0]["text"],
            "You are a desktop assistant."
        );
        let decl = &setup["tools"][0]["functionDeclarations"][0];
        assert_eq!(decl["name"], "click");
        assert_eq!(decl["behavior"], "NON_BLOCKING");
        assert!(decl["parameters"]["properties"]["x"].is_object());
        assert_eq!(setup["outputAudioTranscription"], json!({}));
        assert_eq!(setup["inputAudioTranscription"], json!({}));
        assert_eq!(
            setup["realtimeInputConfig"]["activityHandling"],
            "START_OF_ACTIVITY_INTERRUPTS"
        );
        assert_eq!(
            setup["realtimeInputConfig"]["automaticActivityDetection"]["silenceDurationMs"],
            300
        );
        assert_eq!(
            setup["realtimeInputConfig"]["automaticActivityDetection"]["prefixPaddingMs"],
            150
        );
        assert_eq!(
            setup["realtimeInputConfig"]["turnCoverage"],
            "TURN_INCLUDES_ALL_INPUT"
        );
        assert_eq!(setup["contextWindowCompression"]["triggerTokens"], "24000");
        assert_eq!(
            setup["contextWindowCompression"]["slidingWindow"]["targetTokens"],
            "12000"
        );
        assert_eq!(setup["sessionResumption"]["handle"], "handle-abc-123");
        assert_eq!(
            setup["proactivity"],
            json!({ "proactiveAudio": true, "proactiveVideo": true })
        );
    }

    #[test]
    fn build_setup_message_omits_non_blocking_when_thinking_is_minimal_or_none() {
        let cfg = LiveSessionConfig::default();
        let tools = vec![ToolSpec::new("noop", "No-op tool", None)];
        let payload = build_setup_message("models/gemini-live-1", &cfg, "", &tools, None, None);
        let setup = &payload["setup"];
        assert_eq!(setup["model"], "models/gemini-live-1");
        let decl = &setup["tools"][0]["functionDeclarations"][0];
        assert!(decl.get("behavior").is_none());
        assert!(decl.get("parameters").is_none());
        assert!(setup.get("systemInstruction").is_none());
        assert!(setup.get("proactivity").is_none());
    }

    #[test]
    fn build_client_content_places_inline_images_before_last_user_turn() {
        let messages = vec![
            ConversationMessage::system("sys"),
            ConversationMessage::user("first"),
            ConversationMessage::assistant("reply"),
            ConversationMessage::user("look here"),
        ];
        let frames = vec![MediaFrame::jpeg(vec![0xFF, 0xD8, 0xFF])];
        let payload = build_client_content_message(&messages, true, &frames).expect("payload");
        let turns = payload["clientContent"]["turns"].as_array().unwrap();
        assert_eq!(turns.len(), 3);
        assert_eq!(turns[0]["role"], "user");
        assert_eq!(turns[1]["role"], "model");
        assert_eq!(turns[2]["role"], "user");
        let last_parts = turns[2]["parts"].as_array().unwrap();
        assert_eq!(last_parts.len(), 2);
        assert_eq!(last_parts[0]["inlineData"]["mimeType"], "image/jpeg");
        assert_eq!(
            last_parts[0]["inlineData"]["data"],
            base64::engine::general_purpose::STANDARD.encode([0xFF, 0xD8, 0xFF])
        );
        assert_eq!(last_parts[1]["text"], "look here");
        assert_eq!(payload["clientContent"]["turnComplete"], true);
    }

    #[test]
    fn build_client_content_returns_none_when_empty_and_incomplete() {
        assert!(build_client_content_message(&[], false, &[]).is_none());
        let complete_empty = build_client_content_message(&[], true, &[]).unwrap();
        assert_eq!(complete_empty["clientContent"]["turnComplete"], true);
    }

    #[test]
    fn wire_payload_builders_match_protocol_schema() {
        let audio = build_audio_input_message(&[1, 2, 3, 4], 16_000);
        assert_eq!(
            audio["realtimeInput"]["audio"]["mimeType"],
            "audio/pcm;rate=16000"
        );
        assert_eq!(
            audio["realtimeInput"]["audio"]["data"],
            base64::engine::general_purpose::STANDARD.encode([1, 2, 3, 4])
        );

        assert_eq!(
            build_audio_stream_end_message(),
            json!({ "realtimeInput": { "audioStreamEnd": true } })
        );

        let frame = MediaFrame::jpeg(vec![9, 8, 7]);
        let video = build_video_input_message(&frame);
        assert_eq!(video["realtimeInput"]["video"]["mimeType"], "image/jpeg");
        assert_eq!(video["realtimeInput"]["video"]["data"], frame.base64_data());

        assert_eq!(
            build_text_input_message("hello"),
            json!({ "realtimeInput": { "text": "hello" } })
        );

        let tool_resp = build_tool_response_message(&[ToolFunctionResponse::new(
            "call-1",
            "click",
            json!({ "ok": true }),
        )]);
        assert_eq!(
            tool_resp["toolResponse"]["functionResponses"][0]["id"],
            "call-1"
        );

        assert_eq!(
            build_cancel_message(true),
            json!({ "realtimeInput": { "activityStart": {} } })
        );
        assert_eq!(
            build_cancel_message(false),
            json!({ "clientContent": { "turns": [], "turnComplete": false } })
        );
    }

    #[test]
    fn session_state_tracks_resumption_ttl_go_away_and_tool_cancel() {
        let mut state = LiveSessionState::default();
        assert!(state.valid_handle(100.0).is_none());

        state.apply_control_fields(
            &json!({
                "sessionResumptionUpdate": {
                    "resumable": true,
                    "newHandle": "tok-1"
                },
                "goAway": { "timeLeft": "30s" },
                "toolCallCancellation": { "ids": ["c1", "c2"] }
            }),
            100.0,
        );

        assert!(state.resumable);
        assert_eq!(state.valid_handle(100.0), Some("tok-1"));
        assert_eq!(
            state.valid_handle(100.0 + RESUMPTION_HANDLE_TTL_S - 1.0),
            Some("tok-1")
        );
        assert!(
            state
                .valid_handle(100.0 + RESUMPTION_HANDLE_TTL_S)
                .is_none()
        );
        assert!(state.go_away_received);
        assert_eq!(state.go_away_time_left.as_deref(), Some("30s"));
        assert_eq!(state.cancelled_tool_ids, vec!["c1", "c2"]);
    }

    #[test]
    fn live_event_parser_reassembles_input_transcription_and_handles_barge_in() {
        let mut parser = LiveEventParser::new();

        // Piecemeal input transcription
        let e1 = parser.parse_message(
            &json!({ "serverContent": { "inputTranscription": { "text": "wait, " } } }),
            "AIzaFakeKey1234567890",
        );
        assert_eq!(
            e1,
            vec![LiveEvent::TranscriptIn {
                text: "wait, ".to_string(),
                final_utterance: false,
                last_piece: None,
            }]
        );

        let e2 = parser.parse_message(
            &json!({
                "serverContent": {
                    "inputTranscription": { "text": "stop", "finished": true }
                }
            }),
            "AIzaFakeKey1234567890",
        );
        assert_eq!(
            e2,
            vec![LiveEvent::TranscriptIn {
                text: "wait, stop".to_string(),
                final_utterance: true,
                last_piece: Some("stop".to_string()),
            }]
        );

        // Interrupted frame drops text tail but keeps audio
        let pcm_b64 = base64::engine::general_purpose::STANDARD.encode([0x10, 0x20]);
        let e3 = parser.parse_message(
            &json!({
                "serverContent": {
                    "interrupted": true,
                    "modelTurn": {
                        "parts": [
                            { "thought": true, "text": "secret thought" },
                            { "inlineData": { "mimeType": "audio/pcm", "data": pcm_b64 } },
                            { "text": "cut off tail" }
                        ]
                    },
                    "outputTranscription": { "text": "also cut off" }
                }
            }),
            "AIzaFakeKey1234567890",
        );
        assert_eq!(
            e3,
            vec![
                LiveEvent::Interrupted,
                LiveEvent::AudioOut {
                    data: vec![0x10, 0x20]
                },
            ]
        );
    }

    #[test]
    fn live_event_parser_handles_tool_calls_activity_turn_complete_and_errors() {
        let mut parser = LiveEventParser::new();
        let key = "AIzaTestSecretKey987654321";

        // ACTIVITY_START resets buffered input transcription
        let _ = parser.parse_message(
            &json!({ "serverContent": { "inputTranscription": { "text": "stale " } } }),
            key,
        );
        let va_events = parser.parse_message(
            &json!({ "voiceActivity": { "type": "ACTIVITY_START" } }),
            key,
        );
        assert_eq!(va_events, vec![LiveEvent::Activity { active: true }]);

        // Tool call + cancellation
        let tool_events = parser.parse_message(
            &json!({
                "toolCall": {
                    "functionCalls": [
                        { "id": "fc-1", "name": "scroll", "args": { "dy": -3 } }
                    ]
                },
                "toolCallCancellation": { "ids": ["fc-0"] }
            }),
            key,
        );
        assert_eq!(
            tool_events,
            vec![
                LiveEvent::ToolCall {
                    call_id: "fc-1".to_string(),
                    name: "scroll".to_string(),
                    args: json!({ "dy": -3 }),
                },
                LiveEvent::ToolCancel {
                    ids: vec!["fc-0".to_string()],
                },
            ]
        );

        // turnComplete ignored when interactionStatus == IN_PROGRESS
        let in_prog = parser.parse_message(
            &json!({
                "serverContent": {
                    "turnComplete": true,
                    "interactionStatus": "IN_PROGRESS"
                }
            }),
            key,
        );
        assert!(in_prog.is_empty());

        let done = parser.parse_message(
            &json!({
                "serverContent": {
                    "turnComplete": true,
                    "outputTranscription": { "text": "Done." }
                }
            }),
            key,
        );
        assert_eq!(
            done,
            vec![
                LiveEvent::TranscriptOut {
                    text: "Done.".to_string()
                },
                LiveEvent::TurnComplete,
            ]
        );

        // Error scrubs API key
        let err_events = parser.parse_message(
            &json!({
                "error": {
                    "status": "INVALID_ARGUMENT",
                    "message": format!("Bad key {key}")
                }
            }),
            key,
        );
        assert_eq!(err_events.len(), 1);
        match &err_events[0] {
            LiveEvent::Error { text } => {
                assert!(text.contains("INVALID_ARGUMENT"));
                assert!(!text.contains(key));
            }
            other => panic!("expected Error event, got {other:?}"),
        }
    }

    #[test]
    fn usage_from_breaks_down_modalities_and_thoughts() {
        let meta = json!({
            "promptTokensDetails": [
                { "modality": "TEXT", "tokenCount": 100 },
                { "modality": "AUDIO", "tokenCount": 250 },
                { "modality": "IMAGE", "tokenCount": 512 },
                { "modality": "VIDEO", "tokenCount": 256 }
            ],
            "responseTokensDetails": [
                { "modality": "AUDIO", "tokenCount": 400 },
                { "modality": "TEXT", "tokenCount": 50 }
            ],
            "thoughtsTokenCount": 75
        });
        let u = usage_from(&meta);
        assert_eq!(
            u,
            Usage {
                in_text: 100,
                in_audio: 250,
                in_image: 768,
                out_text: 125,
                out_audio: 400,
            }
        );
        assert_eq!(u.total(), 1643);
        assert!(u.cost("gemini-4-live") > 0.0);

        // Fallback when modality arrays are absent
        let fallback = usage_from(&json!({
            "promptTokenCount": 42,
            "responseTokenCount": 18,
            "thoughtsTokenCount": 5
        }));
        assert_eq!(fallback.in_text, 42);
        assert_eq!(fallback.out_text, 23);
    }

    #[test]
    fn resample_pcm16_handles_identity_and_downsampling() {
        let samples: Vec<i16> = (0..480).map(|i| (i * 20) as i16).collect();
        let mut bytes = Vec::with_capacity(samples.len() * 2);
        for s in &samples {
            bytes.extend_from_slice(&s.to_le_bytes());
        }

        // Identity
        assert_eq!(resample_pcm16(&bytes, 16_000, 16_000), bytes);
        // 48 kHz -> 16 kHz (3:1 ratio => 160 samples = 320 bytes)
        let down = resample_pcm16(&bytes, 48_000, 16_000);
        assert_eq!(down.len(), 320);
        assert_eq!(i16::from_le_bytes([down[0], down[1]]), 0);
    }

    #[test]
    fn config_clamps_fps_and_validates_backend_key() {
        let mut cfg = LiveSessionConfig {
            max_fps: 10.0,
            ..Default::default()
        };
        assert!((cfg.clamped_min_frame_interval().as_secs_f64() - 1.0).abs() < 1e-6);
        cfg.max_fps = 0.001;
        assert!((cfg.clamped_min_frame_interval().as_secs_f64() - 20.0).abs() < 1e-6);

        assert!(GeminiLiveBackend::with_defaults(None, None, None).is_err());
        let backend = GeminiLiveBackend::with_defaults(
            Some("models/gemini-4-live"),
            Some("AIzaTest1234567890".into()),
            None,
        )
        .unwrap();
        assert_eq!(backend.model, "gemini-4-live");
        assert_eq!(backend.name, "gemini-live:gemini-4-live");
    }

    #[test]
    fn decode_ws_rejects_non_object_payloads() {
        assert!(decode_ws_text(r#"{"setupComplete":{}}"#).is_ok());
        assert!(decode_ws_text("[1,2,3]").is_err());
        assert!(decode_ws_message(b"not json").is_err());
    }
}
