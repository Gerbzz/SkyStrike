//! Pure-Rust live voice + screen session orchestrator and Gemini Live Interactions
//! full-duplex backend.
//!
//! Clean-room Rust port of Freefall's `live/agent.py` and `live/interactions.py`:
//!
//! ```text
//! mic PCM (24 kHz) ──────────┐
//! screen frames (<= max_fps) ┼─> LiveBackend (Gemini Interactions / OpenAI Realtime / Qwen)
//!                            │        │ tool calls                 │ transcripts, audio
//!                            │        v                            v
//!                            │  act / find / check / say / draw / task  -> host events, speaker
//!                            │    │      │      │                  └─ delegate -> planner watcher
//!                            │    │      │      └─ ScreenDecider
//!                            │    │      └─ ElementResolver
//!                            │    └─ LiveSessionHost::live_act -> safety gate -> computer commands
//! ```
//!
//! Key capabilities:
//! - Concurrent tool dispatch while the model keeps speaking.
//! - Instant full-duplex barge-in cancellation (cancels in-flight tools with `BARGED_IN`
//!   and drops queued agent playback).
//! - Conservative echo & held-tail detection (`TranscriptEcho`) plus multilingual spoken-stop
//!   handling (`is_stop`).
//! - Late-transcript verdict gating (`VERDICT_WAIT_S`) for backends whose final user
//!   transcript arrives asynchronously after tool calls.
//! - Activity- and burst-paced screen frame pump with luma diffing, crop notes, and
//!   idle keepalive.
//! - Full-duplex `GeminiInteractionsBackend` over `tokio-tungstenite` (`interaction.create`,
//!   `interaction.connect` seamless reconnect, 100 ms zero-PCM keepalive, 16 kHz resampler,
//!   and cumulative-to-delta usage tracking).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::net::TcpStream;
use tokio::sync::{Mutex, Notify, mpsc, oneshot, watch};
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};
use tracing::{debug, warn};

use crate::ProviderError;

// ---------------------------------------------------------------------------
// Constants & System Prompt
// ---------------------------------------------------------------------------

/// Shared `act` batch cap (`MAX_ACT_LINES`).
pub const ACT_LINE_LIMIT: usize = 12;
/// Maximum draw lines accepted in a single `draw` tool call.
pub const DRAW_LINE_LIMIT: usize = 12;
/// Agent output voice sample rate (PCM16LE mono, Hz).
pub const OUT_RATE: u32 = 24_000;
/// Gemini Live Interactions input audio sample rate (PCM16LE mono, Hz).
pub const INTERACTIONS_IN_RATE: u32 = 16_000;
/// Default Gemini Live full-duplex model.
pub const DEFAULT_DUPLEX_MODEL: &str = "gemini-live-duplex-1";
/// Default Gemini API base URL.
pub const DEFAULT_GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
/// Zero-PCM silence keepalive cadence on Gemini Live Interactions (100 ms).
pub const INTERACTIONS_KEEPALIVE_S: f64 = 0.1;
/// Maximum screen edge for Gemini Live Interactions video frames.
pub const INTERACTIONS_MAX_EDGE: u32 = 1280;
/// Models on the Interactions API that accept mid-session text turns and emit `output.interrupted`.
pub const TEXT_TURN_MODELS: &[&str] = &["gemini-live-1"];

/// Maximum seconds a tool call waits for a late final user transcript verdict.
pub const VERDICT_WAIT_S: f64 = 3.0;
/// Speeches waiting longer than this without a final transcript are pruned as `"lost"`.
pub const VERDICT_STALE_S: f64 = 10.0;
/// Minimum word count required right after an echo to accept a short transcript.
pub const VERDICT_MIN_WORDS: usize = 3;
/// Slack added to estimated audio playout end to account for client buffering.
pub const PLAYBACK_SLACK_S: f64 = 1.0;
/// Sentinel timestamp representing "not currently playing".
pub const NOT_PLAYING: f64 = f64::NEG_INFINITY;
/// Bounded wait when closing background pumps.
pub const PUMP_CLOSE_WAIT_S: f64 = 2.0;
/// Raw coordinate tolerance around previously resolved element centers (pixels).
pub const RAW_TOLERANCE_PX: i32 = 16;
/// Bounded capacity of the inbound microphone PCM queue.
pub const AUDIO_QUEUE_CAPACITY: usize = 500;
/// Maximum number of recent tool answers retained for reconnect deduplication.
pub const ANSWERED_CACHE_LIMIT: usize = 64;

pub const UNHEARD: &str = "refused: what the user just said was not transcribed in time, so it may be Freefall's own voice coming back; nothing ran. Ask the user to say it again";
pub const UNCLEAR: &str = "refused: right after Freefall's own words came back, too few words were heard to tell the user from that echo; nothing ran. Ask the user to say it again in a few more words";
pub const BARGED_IN: &str = "stopped: the user started talking over you";
pub const HEARD_STOP: &str = "refused: the user said stop; nothing runs until they ask again";
pub const HEARD_ECHO: &str = "refused: that was Freefall's own words coming back, not the user; nothing runs until the user speaks";
pub const HEARD_TAIL: &str = "refused: those words are your own question as it played, without its first words, so they may be its echo; nothing runs until the user speaks again (ask them to say yes or no)";
pub const QUEUED_AFTER_DENY: &str =
    "skipped: an earlier action was denied, so this one did not run";

const DEFAULT_TURN: &str = "Act with tools as soon as the request is clear, even mid-sentence; harmless steps need no permission. Keep spoken replies to a few words and never read out coordinates.";
const SPOKEN_TURN: &str = "Wait for a clear request directed to you. Ignore background chatter, your own voice and screen changes alone. Let the user finish before acting. Respond once in a short, complete sentence unless asked for detail. Avoid narrating routine steps and never read out coordinates.";

const ECHO_WINDOW_S: f64 = 10.0;
const ECHO_MIN_WORDS: usize = 6;
const ECHO_FLOOR_WORDS: usize = 4;
const TAIL_FLOOR_WORDS: usize = 2;
const ECHO_COVER: f64 = 0.8;
const ECHO_KEEP: usize = 8;
const ECHO_MAX_WORDS: usize = 400;

/// Build the system prompt for a live voice + screen session.
pub fn live_prompt(is_windows: bool, spoken_turn: bool) -> String {
    let os_label = if is_windows { "Windows PC" } else { "Mac" };
    let mod_key = if is_windows { "ctrl" } else { "cmd" };
    let turn_rule = if spoken_turn {
        SPOKEN_TURN
    } else {
        DEFAULT_TURN
    };
    let mac_open_note = if is_windows {
        ""
    } else {
        "\n  To launch an app or bring it to the front: open \"App Name\" (open \"Notes\"). Never press cmd+space or cmd+tab: app search and the app switcher are refused in Background mode."
    };
    format!(
        "You are Freefall, a voice and screen assistant on the user's {os_label}. You hear the user live and see their screen as a video (about one frame per second; the newest frame is the current screen).\n\n\
        {turn_rule}\n\n\
        Tools:\n\
        - act(lines): run Freefall command lines in order, one per item:\n\
            click @\"target\"    double @\"target\"    move @\"target\"    scroll @\"target\" 0 5\n\
            type \"text\"        press enter         press {mod_key}+a       wait 300\n\
          @\"target\" is a short description of a visible element (\"search field\", \"Search button\", \"second result\"); Freefall locates it. A ref from find (@t1) also works. Never write pixel coordinates.\n\
          To fill a field: click @\"the field\", then type \"text\", then press enter if it should submit.{mac_open_note}\n\
        - find(target): check whether an element exists and where; returns a ref like t1.\n\
        - check(question): yes/no question about the current screen, answered by a fast verifier. Use it to confirm an outcome instead of guessing.\n\
        - say(text): show a short message on screen (for things the user must read).\n\
        - draw(lines): draw on the user's screen to show where, never acting, one line per item:\n\
            circle @\"target\" 30    step 1 @\"target\" \"Type here\"    label @\"target\" \"This one\"    arrow 40 40 @\"target\"\n\
            answer \"a written answer with details\"    clear\n\
          @\"target\" becomes the target's centre. Drawings fade after a few seconds; Esc clears them.\n\
        - task(op, text): op \"delegate\" hands long or multi-app jobs to the planner (it works while you keep talking; you get a note when it ends), \"add\" notes a task for later, \"status\" lists tasks, \"stop\" stops the delegated job.\n\n\
        If a tool fails, fix it or tell the user in a few words. If the user corrects you, follow the correction. Spelled letters (\"J E V\") mean that exact word."
    )
}

/// Default tool specifications exposed to the realtime live model.
pub fn default_live_tools() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "act".to_string(),
            description: "Run Freefall command lines in order (click @\"target\", type \"text\", press KEY, scroll, wait; on a Mac open \"App Name\" to launch or switch apps). Use @\"description\" or a find ref instead of coordinates.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "lines": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": format!("One command per item, at most {ACT_LINE_LIMIT} per call."),
                    }
                },
                "required": ["lines"],
            }),
        },
        ToolSpec {
            name: "find".to_string(),
            description: "Locate a visible UI element by description. Returns a ref (t1, t2...) for act, or found=false.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {"target": {"type": "string"}},
                "required": ["target"],
            }),
        },
        ToolSpec {
            name: "check".to_string(),
            description: "Ask a fast verifier a yes/no question about the current screen, e.g. 'Does the result list show Jev?'.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {"question": {"type": "string"}},
                "required": ["question"],
            }),
        },
        ToolSpec {
            name: "say".to_string(),
            description: "Show a short message to the user on screen.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            }),
        },
        ToolSpec {
            name: "draw".to_string(),
            description: "Draw on the user's screen to show where (circle, arrow, step badge, label, answer card, clear). Never acts. Use @\"description\" for a place.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "lines": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": format!("One draw line per item, at most {DRAW_LINE_LIMIT} per call."),
                    }
                },
                "required": ["lines"],
            }),
        },
        ToolSpec {
            name: "task".to_string(),
            description: "Task list and delegation. op: delegate (planner runs a long job in the background), add, status, stop.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["delegate", "add", "status", "stop"]},
                    "text": {"type": "string"},
                },
                "required": ["op"],
            }),
        },
    ]
}

// ---------------------------------------------------------------------------
// Core Protocol Types & Pricing
// ---------------------------------------------------------------------------

/// Boxed `Send` future alias for object-safe async traits without external crates.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Function tool declaration sent to a live realtime backend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// Captured screen frame supplied by the host ring buffer.
#[derive(Debug, Clone)]
pub struct ScreenFrame {
    pub jpeg: Vec<u8>,
    /// Optional raw RGB24 pixels (`width * height * 3`) for fast change-region diffing.
    pub rgb: Option<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub t: f64,
    pub seq: u64,
    pub meta: Map<String, Value>,
}

impl ScreenFrame {
    pub fn new(jpeg: Vec<u8>, width: u32, height: u32, t: f64, seq: u64) -> Self {
        Self {
            jpeg,
            rgb: None,
            width,
            height,
            t,
            seq,
            meta: Map::new(),
        }
    }
}

/// Token counts by modality, summed over a live session.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveUsage {
    pub in_text: u64,
    pub in_audio: u64,
    pub in_image: u64,
    pub out_text: u64,
    pub out_audio: u64,
}

impl LiveUsage {
    pub fn add(&mut self, other: &LiveUsage) {
        self.in_text = self.in_text.saturating_add(other.in_text);
        self.in_audio = self.in_audio.saturating_add(other.in_audio);
        self.in_image = self.in_image.saturating_add(other.in_image);
        self.out_text = self.out_text.saturating_add(other.out_text);
        self.out_audio = self.out_audio.saturating_add(other.out_audio);
    }

    /// Compute non-negative delta from `previous` cumulative totals to `self`.
    pub fn delta_since(&self, previous: &LiveUsage) -> LiveUsage {
        LiveUsage {
            in_text: self.in_text.saturating_sub(previous.in_text),
            in_audio: self.in_audio.saturating_sub(previous.in_audio),
            in_image: self.in_image.saturating_sub(previous.in_image),
            out_text: self.out_text.saturating_sub(previous.out_text),
            out_audio: self.out_audio.saturating_sub(previous.out_audio),
        }
    }

    pub fn total(&self) -> u64 {
        self.in_text + self.in_audio + self.in_image + self.out_text + self.out_audio
    }

    /// Estimated token cost in USD for known realtime models.
    pub fn cost_usd(&self, model: &str) -> f64 {
        let prices = match model {
            "gemini-live-1" | "gemini-4-live" => Some((0.75, 3.00, 1.00, 4.50, 12.00)),
            "gemini-live-duplex-1" => Some((1.50, 0.0, 0.0, 7.50, 0.0)),
            "gpt-realtime-2.1" => Some((4.00, 32.00, 5.00, 24.00, 64.00)),
            "gpt-realtime-2.1-mini" => Some((0.60, 10.00, 0.80, 2.40, 20.00)),
            "qwen3.8-omni-flash-realtime" => Some((0.23, 0.93, 0.23, 0.70, 1.87)),
            "gemini-3.5-flash-lite" => Some((0.30, 0.30, 0.30, 2.50, 2.50)),
            "gemini-3.1-flash-lite" => Some((0.25, 0.50, 0.25, 1.50, 1.50)),
            "gpt-6-luna" => Some((0.10, 0.10, 0.10, 0.50, 0.50)),
            _ => None,
        };
        let Some((in_t, in_a, in_i, out_t, out_a)) = prices else {
            return 0.0;
        };
        (self.in_text as f64 * in_t
            + self.in_audio as f64 * in_a
            + self.in_image as f64 * in_i
            + self.out_text as f64 * out_t
            + self.out_audio as f64 * out_a)
            / 1_000_000.0
    }

    /// Per-minute session billing rate in USD for time-billed models.
    pub fn per_minute_usd(model: &str) -> f64 {
        match model {
            "gemini-live-duplex-1" => 0.105,
            _ => 0.0,
        }
    }
}

/// Normalized inbound event emitted by any `LiveBackend`.
#[derive(Debug, Clone, PartialEq)]
pub enum LiveEvent {
    TranscriptIn {
        text: String,
        final_turn: bool,
        item_id: Option<String>,
        last_piece: Option<String>,
    },
    TranscriptOut {
        text: String,
    },
    AudioOut {
        audio: Vec<u8>,
    },
    ToolCall {
        call_id: String,
        name: String,
        args: Map<String, Value>,
    },
    ToolCancel {
        ids: Vec<String>,
    },
    Interrupted,
    Activity {
        active: bool,
        item_id: Option<String>,
    },
    TurnComplete,
    Usage(LiveUsage),
    Error(String),
    TranscriptFailed {
        item_id: Option<String>,
    },
    Closed,
}

/// UI element resolved by accessibility tree or vision grounding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoundElement {
    pub x: i32,
    pub y: i32,
    pub label: String,
    pub via: String,
}

/// Record of a completed tool call in `LiveMetrics`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallRecord {
    pub t: f64,
    pub done_t: f64,
    pub name: String,
    pub args: Map<String, Value>,
    pub ok: bool,
}

/// Live session telemetry collected by `LiveAgent`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LiveMetrics {
    pub started_t: f64,
    pub frames_sent: u64,
    pub frames_skipped: u64,
    pub crops_sent: u64,
    pub audio_s: f64,
    pub dropped_audio_chunks: u64,
    pub tool_calls: Vec<ToolCallRecord>,
    pub usage: LiveUsage,
    pub decisions: u64,
    pub decision_tokens: u64,
    pub interrupts: u64,
    pub errors: Vec<String>,
    pub speech_events: Vec<(f64, bool)>,
}

/// End-of-session summary report matching Freefall's `LiveAgent.summary()`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveSummary {
    pub provider: String,
    pub frames_sent: u64,
    pub frames_per_min: f64,
    pub crops_sent: u64,
    pub audio_s: f64,
    pub tool_calls: usize,
    pub usage: LiveUsage,
    pub cost_usd: f64,
    pub resolver: HashMap<String, u64>,
    pub decisions: u64,
    pub interrupts: u64,
    pub errors: Vec<String>,
}

/// Delegated task metadata returned by `LiveSessionHost::start_delegate`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DelegatedTask {
    pub task_id: u64,
    pub state: String,
    pub list: Option<Vec<u64>>,
}

// ---------------------------------------------------------------------------
// Audio & Vision Utilities (Pure Rust)
// ---------------------------------------------------------------------------

/// Cheap energy check on PCM16LE mono audio (RMS over full scale on first 100 ms / 4800 bytes).
pub fn voiced(pcm: &[u8], threshold: f64) -> bool {
    let usable = (pcm.len() / 2 * 2).min(4800);
    if usable < 2 {
        return false;
    }
    let mut sum_sq = 0.0_f64;
    let mut count = 0_usize;
    let mut i = 0;
    while i + 1 < usable {
        let sample = i16::from_le_bytes([pcm[i], pcm[i + 1]]) as f64;
        sum_sq += sample * sample;
        count += 1;
        i += 8; // stride 4 samples = 8 bytes
    }
    if count == 0 {
        return false;
    }
    (sum_sq / count as f64).sqrt() / 32768.0 > threshold
}

/// Linear resampler for mono PCM16LE audio.
pub fn resample_pcm16(pcm: &[u8], src_rate: u32, dst_rate: u32) -> Vec<u8> {
    if src_rate == dst_rate || pcm.len() < 2 || src_rate == 0 || dst_rate == 0 {
        return pcm.to_vec();
    }
    let pairs = pcm.as_chunks::<2>().0;
    let n = pairs.len();
    let m = ((n as u64 * dst_rate as u64) / src_rate as u64).max(1) as usize;
    let ratio = src_rate as f64 / dst_rate as f64;
    let mut out = Vec::with_capacity(m * 2);
    for i in 0..m {
        let x = i as f64 * ratio;
        let j = x as usize;
        let f = x - j as f64;
        let s0 = i16::from_le_bytes(if j < n { pairs[j] } else { pairs[n - 1] }) as f64;
        let s1 = if j + 1 < n {
            i16::from_le_bytes(pairs[j + 1]) as f64
        } else {
            s0
        };
        let v = (s0 + (s1 - s0) * f).clamp(i16::MIN as f64, i16::MAX as f64) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Compute `(changed_fraction_0_to_1, Option<(x0, y0, x1, y1)>)` between two RGB24 frames
/// by downsampling to a 160 px wide luma grid (matching `diff_box` in `agent.py`).
pub fn diff_box_rgb(
    prev: Option<(&[u8], u32, u32)>,
    cur_rgb: &[u8],
    cur_w: u32,
    cur_h: u32,
    threshold: u8,
) -> (f64, Option<(u32, u32, u32, u32)>) {
    if cur_w == 0 || cur_h == 0 || cur_rgb.len() < (cur_w as usize * cur_h as usize * 3) {
        return (1.0, Some((0, 0, cur_w, cur_h)));
    }
    let Some((prev_rgb, prev_w, prev_h)) = prev else {
        return (1.0, Some((0, 0, cur_w, cur_h)));
    };
    if prev_w != cur_w
        || prev_h != cur_h
        || prev_rgb.len() < (prev_w as usize * prev_h as usize * 3)
    {
        return (1.0, Some((0, 0, cur_w, cur_h)));
    }

    const GRID_W: usize = 160;
    let grid_w: u32 = GRID_W as u32;
    let grid_h: u32 = ((cur_h as f64 * grid_w as f64 / cur_w as f64).round() as u32).max(1);

    let mut sx_bytes = [0usize; GRID_W];
    for (gx, slot) in sx_bytes.iter_mut().enumerate() {
        let sx = ((gx as u64 * cur_w as u64) / grid_w as u64).min(cur_w as u64 - 1) as usize;
        *slot = sx * 3;
    }

    let mut min_x = grid_w;
    let mut min_y = grid_h;
    let mut max_x = 0_u32;
    let mut max_y = 0_u32;
    let mut found = false;
    let row_stride = cur_w as usize * 3;

    for gy in 0..grid_h {
        let sy = ((gy as u64 * cur_h as u64) / grid_h as u64).min(cur_h as u64 - 1) as usize;
        let row_base = sy * row_stride;
        for (gx_usize, &sx_off) in sx_bytes.iter().enumerate() {
            let idx = row_base + sx_off;
            let pr = prev_rgb[idx];
            let pg = prev_rgb[idx + 1];
            let pb = prev_rgb[idx + 2];
            let cr = cur_rgb[idx];
            let cg = cur_rgb[idx + 1];
            let cb = cur_rgb[idx + 2];
            if pr == cr && pg == cg && pb == cb {
                continue;
            }
            let la = rgb_luma(pr, pg, pb);
            let lb = rgb_luma(cr, cg, cb);
            if la.abs_diff(lb) > threshold {
                let gx = gx_usize as u32;
                found = true;
                min_x = min_x.min(gx);
                min_y = min_y.min(gy);
                max_x = max_x.max(gx + 1);
                max_y = max_y.max(gy + 1);
            }
        }
    }

    if !found {
        return (0.0, None);
    }

    let sx = cur_w as f64 / grid_w as f64;
    let sy = cur_h as f64 / grid_h as f64;
    let x0 = (min_x as f64 * sx) as u32;
    let y0 = (min_y as f64 * sy) as u32;
    let x1 = ((max_x as f64 * sx) as u32 + 1).min(cur_w);
    let y1 = ((max_y as f64 * sy) as u32 + 1).min(cur_h);
    let frac = ((max_x - min_x) as f64 * (max_y - min_y) as f64) / (grid_w as f64 * grid_h as f64);
    (frac, Some((x0, y0, x1, y1)))
}

#[inline]
fn rgb_luma(r: u8, g: u8, b: u8) -> u8 {
    // ITU-R BT.601 integer approximation matching Pillow's `convert("L")`.
    ((r as u32 * 299 + g as u32 * 587 + b as u32 * 114) / 1000) as u8
}

/// Format the screen crop note attached to changed-region frames.
pub fn crop_note(x0: u32, y0: u32, x1: u32, y1: u32, full_w: u32, full_h: u32) -> String {
    format!(
        "Screen update: only the region x={x0} y={y0} w={} h={} of the {full_w}x{full_h} screen changed; this image is that region.",
        x1.saturating_sub(x0),
        y1.saturating_sub(y0)
    )
}

/// Redact any non-empty secret substrings from diagnostic or error messages.
pub fn redact_secret(text: &str, secrets: &[&str]) -> String {
    let mut out = text.to_string();
    for secret in secrets {
        if !secret.is_empty() && out.contains(secret) {
            out = out.replace(secret, "[REDACTED]");
        }
    }
    out
}

/// Redact double-quoted segments (which may hold typed text) for console logs.
pub fn redact_quoted_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_quote = false;
    for ch in text.chars() {
        if ch == '"' {
            if !in_quote {
                out.push_str("\"...\"");
            }
            in_quote = !in_quote;
        } else if !in_quote {
            out.push(ch);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Action Outcome Inspection & `@"target"` / `@tN` Resolution Helpers
// ---------------------------------------------------------------------------

const ACT_FAIL_PREFIXES: &[&str] = &["denied", "error", "skipped", "busy", "refused"];

fn is_escaped_quote(bytes: &[u8], idx: usize) -> bool {
    let mut n = 0usize;
    while idx > n && bytes[idx - n - 1] == b'\\' {
        n += 1;
    }
    n % 2 == 1
}

/// Extract the text inside the last balanced parenthesis group at the end of `text`,
/// ignoring parentheses inside double-quoted strings (with backslash escapes).
pub fn trailing_group(text: &str) -> Option<&str> {
    if !text.ends_with(')') {
        return None;
    }
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut quoted = false;
    for i in (0..bytes.len()).rev() {
        let b = bytes[i];
        if b == b'"' && !is_escaped_quote(bytes, i) {
            quoted = !quoted;
        } else if quoted {
            continue;
        } else if b == b')' {
            depth += 1;
        } else if b == b'(' {
            depth -= 1;
            if depth == 0 {
                return Some(&text[i + 1..bytes.len() - 1]);
            }
        }
    }
    None
}

/// True when an `act` or `draw` result indicates the safety gate or user denied the line.
pub fn act_denied(status: &str) -> bool {
    let text = status.trim();
    if text.starts_with("denied") {
        return true;
    }
    trailing_group(text).is_some_and(|g| g.starts_with("denied"))
}

/// True when an `act` result indicates that the line did not run.
pub fn act_failed(status: &str) -> bool {
    let text = status.trim();
    if text.is_empty() || text == "no result" {
        return true;
    }
    let outcome = trailing_group(text);
    let known_outcome = outcome.is_some_and(|o| {
        ACT_FAIL_PREFIXES.iter().any(|p| o.starts_with(p))
            || o.starts_with("ok")
            || o.starts_with("pointer ")
    });
    let Some(outcome) = outcome else {
        return !text.ends_with("(ok)");
    };
    if !known_outcome {
        return !text.ends_with("(ok)");
    }
    if outcome.starts_with("ok") {
        return false;
    }
    if outcome.starts_with("pointer ") {
        let kind = outcome
            .split_whitespace()
            .nth(1)
            .map(|s| s.trim_end_matches(','))
            .unwrap_or("");
        return !matches!(kind, "done" | "pressed");
    }
    ACT_FAIL_PREFIXES.iter().any(|p| outcome.starts_with(p))
}

/// Canonicalize a verb alias (matching `commands.py`).
pub fn canonical_verb(raw: &str) -> String {
    let lower = raw.to_ascii_lowercase();
    match lower.as_str() {
        "doubleclick" | "double_click" | "dblclick" => "double".to_string(),
        "rightclick" | "right_click" => "click".to_string(),
        "mouse_move" | "hover" => "move".to_string(),
        "key" | "hotkey" | "keypress" => "press".to_string(),
        "sleep" => "wait".to_string(),
        "finish" => "done".to_string(),
        "write" => "type".to_string(),
        _ => lower,
    }
}

/// Extract the leading verb (skipping markdown bullets, numbering, or backticks) and
/// the byte offset immediately after the verb.
pub fn extract_verb(line: &str) -> Option<(String, usize)> {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    // Optional bullet prefix: -, *, >, •
    let rest = &line[i..];
    if let Some(stripped) = rest
        .strip_prefix("•")
        .or_else(|| rest.strip_prefix('-'))
        .or_else(|| rest.strip_prefix('*'))
        .or_else(|| rest.strip_prefix('>'))
    {
        let consumed = rest.len() - stripped.len();
        i += consumed;
        while i < bytes.len()
            && (bytes[i].is_ascii_whitespace() || matches!(bytes[i], b'-' | b'*' | b'>'))
        {
            i += 1;
        }
    } else if i < bytes.len() && bytes[i].is_ascii_digit() {
        let mut j = i;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j < bytes.len() && matches!(bytes[j], b'.' | b')') {
            j += 1;
            if j < bytes.len() && bytes[j].is_ascii_whitespace() {
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                i = j;
            }
        }
    }
    while i < bytes.len() && bytes[i] == b'`' {
        i += 1;
    }
    let start = i;
    while i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
        i += 1;
    }
    if i == start {
        return None;
    }
    Some((canonical_verb(&line[start..i]), i))
}

pub fn is_pointer_verb(verb: &str) -> bool {
    matches!(
        verb,
        "move" | "click" | "double" | "drag" | "scroll" | "inspect"
    )
}

pub fn is_ref_verb(verb: &str) -> bool {
    is_pointer_verb(verb) || verb == "point"
}

pub fn is_draw_verb(verb: &str) -> bool {
    matches!(
        verb,
        "circle"
            | "arrow"
            | "highlight"
            | "clear"
            | "box"
            | "ellipse"
            | "line"
            | "stroke"
            | "step"
            | "label"
            | "card"
            | "text"
            | "pen"
            | "marker"
            | "erase"
            | "answer"
            | "ink"
    )
}

/// Parsed `@"description"`, `@'description'`, or `@tN` reference inside a command line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefMatch {
    pub start: usize,
    pub end: usize,
    pub target_desc: Option<String>,
    pub ref_id: Option<String>,
}

/// Find all `@"desc"`, `@'desc'`, and `@tN` references preceded by start-of-line, whitespace, `(`, or `,`.
pub fn find_refs(line: &str) -> Vec<RefMatch> {
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'@' {
            let boundary_ok =
                i == 0 || bytes[i - 1].is_ascii_whitespace() || matches!(bytes[i - 1], b'(' | b',');
            if boundary_ok && i + 1 < bytes.len() {
                let next = bytes[i + 1];
                if next == b'"' || next == b'\'' {
                    let quote = next;
                    if let Some(rel_end) = bytes[i + 2..].iter().position(|&b| b == quote) {
                        let content_start = i + 2;
                        let content_end = content_start + rel_end;
                        if content_end > content_start {
                            out.push(RefMatch {
                                start: i,
                                end: content_end + 1,
                                target_desc: Some(line[content_start..content_end].to_string()),
                                ref_id: None,
                            });
                            i = content_end + 1;
                            continue;
                        }
                    }
                } else if next == b't' && i + 2 < bytes.len() && bytes[i + 2].is_ascii_digit() {
                    let mut j = i + 2;
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                    let word_boundary =
                        j == bytes.len() || !(bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_');
                    if word_boundary {
                        out.push(RefMatch {
                            start: i,
                            end: j,
                            target_desc: None,
                            ref_id: Some(line[i + 1..j].to_string()),
                        });
                        i = j;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    out
}

/// Parse pointer coordinates (`(x, y)` or `(x1, y1), (x2, y2)` for `drag`) from a resolved line.
pub fn extract_pointer_coords(
    verb: &str,
    line: &str,
    after_verb: usize,
) -> Result<Vec<(i32, i32)>, String> {
    let need = if verb == "drag" { 4 } else { 2 };
    let mut nums = [0i32; 4];
    let mut count = 0usize;
    for tok in line[after_verb..]
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | '(' | ')'))
        .filter(|t| !t.is_empty())
        .take(need)
    {
        if let Ok(v) = tok.parse::<i32>() {
            nums[count] = v;
            count += 1;
        }
    }
    if verb == "drag" {
        if count < 4 {
            return Err(format!("bad line '{line}': drag requires 4 coordinates"));
        }
        Ok(vec![(nums[0], nums[1]), (nums[2], nums[3])])
    } else {
        if count < 2 {
            return Err(format!(
                "bad line '{line}': {verb} requires x y coordinates"
            ));
        }
        Ok(vec![(nums[0], nums[1])])
    }
}

// ---------------------------------------------------------------------------
// Transcript Cleaning, Stop-Word Detection & Conservative Echo Matching
// ---------------------------------------------------------------------------

const TAG_WORDS: &[&str] = &[
    "blank",
    "audio",
    "silence",
    "silent",
    "pause",
    "noise",
    "noises",
    "music",
    "laughs",
    "laughing",
    "laughter",
    "cough",
    "coughs",
    "coughing",
    "sigh",
    "sighs",
    "sighing",
    "applause",
    "clapping",
    "claps",
    "beep",
    "beeps",
    "static",
    "gunshot",
    "gunshots",
    "rustling",
    "shuffling",
    "unintelligible",
    "inaudible",
    "indistinct",
    "mumbling",
    "humming",
    "singing",
    "breathing",
    "typing",
    "ringing",
    "barking",
    "音楽",
    "雑音",
    "拍手",
    "無音",
    "咳",
    "笑い",
];

const STOP_WORDS: &[&str] = &[
    // English
    "stop",
    "stop it",
    "stop now",
    "stop that",
    "stop stop",
    "cancel",
    "cancel that",
    "cancel it",
    "abort",
    "halt",
    "never mind",
    "nevermind",
    "freeze",
    // French
    "arrête",
    "arrete",
    "arrêtez",
    "arretez",
    "arrête-toi",
    "arrête toi",
    "arrête ça",
    "stoppe",
    "annule",
    "annuler",
    // Spanish, Portuguese
    "para",
    "pare",
    "detente",
    "alto",
    "cancela",
    "basta",
    "parar",
    // German
    "stopp",
    "abbrechen",
    "aufhören",
    "hör auf",
    // Arabic
    "توقف",
    "وقف",
    "قف",
    "أوقف",
    "اوقف",
    "كفى",
    "إلغاء",
    "الغاء",
    "ألغ",
    "الغ",
    // Hindi, Chinese, Japanese, Korean, Russian
    "रुको",
    "बंद करो",
    "रुक जाओ",
    "停",
    "停止",
    "停下",
    "别动",
    "取消",
    "止めて",
    "やめて",
    "ストップ",
    "止まれ",
    "멈춰",
    "그만",
    "정지",
    "стоп",
    "остановись",
    "хватит",
    "отмена",
];

const POLITE_WORDS: &[&str] = &[
    "hey",
    "ok",
    "okay",
    "please",
    "freefall",
    "s'il te plait",
    "por favor",
    "bitte",
    "من فضلك",
];

const ANSWER_STARTERS: &[&str] = &[
    "yes", "yeah", "yep", "ok", "okay", "sure", "please", "no", "nope", "oui", "si", "sí", "ja",
    "نعم",
];

fn tag_words_set() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| TAG_WORDS.iter().copied().collect())
}

fn normalized_stop_words() -> &'static HashSet<String> {
    static SET: OnceLock<HashSet<String>> = OnceLock::new();
    SET.get_or_init(|| STOP_WORDS.iter().map(|&w| norm_text(w)).collect())
}

fn cjk_stop_words() -> &'static Vec<&'static str> {
    static LIST: OnceLock<Vec<&'static str>> = OnceLock::new();
    LIST.get_or_init(|| {
        STOP_WORDS
            .iter()
            .copied()
            .filter(|&sw| sw.chars().count() > 1 && sw.chars().all(is_cjk_no_space))
            .collect()
    })
}

fn is_cjk_no_space(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF
    )
}

fn strip_bracketed_groups(text: &str, fullwidth: bool, drop_only_tag_words: bool) -> String {
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    let mut lower_buf = String::new();
    while i < text.len() {
        let ch = text[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        if matches!(ch, '♪' | '♫') {
            out.push(' ');
            i += ch_len;
            continue;
        }
        let close = match ch {
            '[' => Some(']'),
            '(' => Some(')'),
            '*' => Some('*'),
            '（' if fullwidth => Some('）'),
            '［' if fullwidth => Some('］'),
            '【' if fullwidth => Some('】'),
            _ => None,
        };
        if let Some(close_ch) = close
            && let Some(rel_bytes) = text[i + ch_len..].find(close_ch)
        {
            let inner_start = i + ch_len;
            let inner_end = inner_start + rel_bytes;
            let group_end = inner_end + close_ch.len_utf8();
            if drop_only_tag_words {
                let inner = &text[inner_start..inner_end];
                let has_digit = inner.bytes().any(|b| b.is_ascii_digit());
                let tag_set = tag_words_set();
                let mut any_word = false;
                let mut has_tag_word = false;
                for w in inner
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|w| !w.is_empty())
                {
                    any_word = true;
                    if !has_digit && !has_tag_word {
                        lower_buf.clear();
                        for c in w.chars() {
                            for lc in c.to_lowercase() {
                                lower_buf.push(lc);
                            }
                        }
                        if tag_set.contains(lower_buf.as_str()) {
                            has_tag_word = true;
                        }
                    }
                }
                let is_tag = !any_word || (!has_digit && has_tag_word);
                if is_tag {
                    out.push(' ');
                } else {
                    out.push_str(&text[i..group_end]);
                }
            } else {
                out.push(' ');
            }
            i = group_end;
            continue;
        }
        out.push(ch);
        i += ch_len;
    }
    out
}

/// Strip STT non-speech annotations (`[BLANK_AUDIO]`, `(coughing)`, `♪`, etc.).
pub fn clean_transcript(text: &str) -> String {
    let all_stripped = strip_bracketed_groups(text, true, false);
    if !all_stripped.chars().any(|c| c.is_alphanumeric()) {
        return String::new();
    }
    let filtered = strip_bracketed_groups(text, true, true);
    let mut out = String::with_capacity(filtered.len());
    for word in filtered.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

fn norm_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut need_space = false;
    for ch in text.chars() {
        if ch == '’' {
            if need_space && !out.is_empty() {
                out.push(' ');
            }
            need_space = false;
            out.push('\'');
        } else {
            for lc in ch.to_lowercase() {
                if lc.is_alphanumeric() || lc == '\'' || lc == '-' {
                    if need_space && !out.is_empty() {
                        out.push(' ');
                    }
                    need_space = false;
                    out.push(lc);
                } else {
                    need_space = true;
                }
            }
        }
    }
    let trimmed = out.trim_matches(|c| c == ' ' || c == '\'' || c == '-');
    if trimmed.len() == out.len() {
        out
    } else {
        trimmed.to_string()
    }
}

fn tokenize_words(text: &str) -> Vec<String> {
    let normalized = norm_text(&clean_transcript(text));
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in normalized.chars() {
        if is_cjk_no_space(ch) {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
                if tokens.len() >= ECHO_MAX_WORDS {
                    return tokens;
                }
            }
            tokens.push(ch.to_string());
            if tokens.len() >= ECHO_MAX_WORDS {
                return tokens;
            }
        } else if ch.is_whitespace() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
                if tokens.len() >= ECHO_MAX_WORDS {
                    return tokens;
                }
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() && tokens.len() < ECHO_MAX_WORDS {
        tokens.push(cur);
    }
    tokens
}

/// Count words as Freefall's echo check counts them (noise tags stripped, CJK per character).
pub fn word_count(text: &str) -> usize {
    tokenize_words(text).len()
}

fn strip_polite(mut s: &str) -> &str {
    loop {
        let mut changed = false;
        for &p in POLITE_WORDS {
            if let Some(after) = s.strip_prefix(p)
                && let Some(rest) = after.strip_prefix(' ')
            {
                s = rest.trim();
                changed = true;
            }
            if let Some(before) = s.strip_suffix(p)
                && let Some(rest) = before.strip_suffix(' ')
            {
                s = rest.trim();
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    s
}

fn is_stop_words(cleaned: &str) -> bool {
    let norm = norm_text(cleaned);
    let s = strip_polite(&norm);
    if s.is_empty() {
        return false;
    }
    let stop_set = normalized_stop_words();
    if stop_set.contains(s) {
        return true;
    }
    let mut parts = s.split_whitespace();
    if let Some(first) = parts.next()
        && let Some(second) = parts.next()
        && second == first
    {
        match parts.next() {
            None => return stop_set.contains(first),
            Some(third) if third == first && parts.next().is_none() => {
                return stop_set.contains(first);
            }
            _ => {}
        }
    }
    false
}

/// True when the whole utterance is a multilingual stop command ("stop", "arrête", "停止", etc.).
pub fn is_stop(text: &str) -> bool {
    let full_cleaned = strip_bracketed_groups(&clean_transcript(text), true, false);
    if is_stop_words(&full_cleaned) {
        return true;
    }
    let ascii_only = strip_bracketed_groups(text, false, false);
    if ascii_only.chars().any(|c| c.is_alphanumeric()) {
        return is_stop_words(&ascii_only);
    }
    false
}

fn stem_word(w: &str) -> String {
    match w {
        "i" | "you" | "we" | "me" | "us" => return "_p".to_string(),
        "my" | "your" | "our" => return "_pp".to_string(),
        _ => {}
    }
    let mut s = w.strip_suffix("'s").unwrap_or(w).to_string();
    if !s.is_ascii() || s.len() <= 3 {
        return s;
    }
    for (suffix, keep) in [
        ("ies", "y"),
        ("ied", "y"),
        ("ing", ""),
        ("ed", ""),
        ("s", ""),
    ] {
        if s.ends_with(suffix) && s.len() - suffix.len() >= 3 && !s.ends_with("ss") {
            s.truncate(s.len() - suffix.len());
            s.push_str(keep);
            break;
        }
    }
    // Collapse trailing doubled consonant (e.g., stopped -> stopp -> stop).
    let bytes = s.as_bytes();
    if bytes.len() >= 2 {
        let last = bytes[bytes.len() - 1];
        let prev = bytes[bytes.len() - 2];
        if last == prev
            && last.is_ascii_alphabetic()
            && !matches!(last, b'a' | b'e' | b'i' | b'o' | b'u')
        {
            s.pop();
        }
    }
    if s.len() > 3 && s.ends_with('e') {
        s.pop();
    }
    s
}

fn says_stop_in_words(words: &[String]) -> bool {
    let stop_set = normalized_stop_words();
    for w in words {
        if stop_set.contains(w.as_str()) {
            return true;
        }
    }
    if words.len() >= 2 {
        let mut bigram = String::new();
        for pair in words.windows(2) {
            bigram.clear();
            bigram.push_str(&pair[0]);
            bigram.push(' ');
            bigram.push_str(&pair[1]);
            if stop_set.contains(bigram.as_str()) {
                return true;
            }
        }
    }
    if words.iter().any(|w| w.chars().any(is_cjk_no_space)) {
        let joined: String = words.concat();
        for &sw in cjk_stop_words() {
            if joined.contains(sw) {
                return true;
            }
        }
    }
    false
}

/// Positions in `b` of a longest common subsequence of `a` and `b`.
fn lcs_positions(a: &[String], b: &[String]) -> Vec<usize> {
    let m = a.len();
    let n = b.len();
    let cols = n + 1;
    let mut dp = vec![0usize; (m + 1) * cols];
    for (i, ai) in a.iter().enumerate() {
        let row = i * cols;
        let next_row = row + cols;
        for (j, bj) in b.iter().enumerate() {
            dp[next_row + j + 1] = if ai == bj {
                dp[row + j] + 1
            } else {
                dp[row + j + 1].max(dp[next_row + j])
            };
        }
    }
    let mut i = m;
    let mut j = n;
    let mut hits = Vec::with_capacity(dp[m * cols + n]);
    while i > 0 && j > 0 {
        if a[i - 1] == b[j - 1] {
            hits.push(j - 1);
            i -= 1;
            j -= 1;
        } else if dp[(i - 1) * cols + j] >= dp[i * cols + j - 1] {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    hits.reverse();
    hits
}

fn split_sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < text.len() {
        let ch = text[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        let is_ascii_end = matches!(ch, '.' | '?' | '!');
        let is_fullwidth_end = matches!(ch, '。' | '？' | '！');
        if is_ascii_end {
            let mut j = i + ch_len;
            while j < bytes.len() && matches!(bytes[j], b'.' | b'?' | b'!') {
                j += 1;
            }
            if j == bytes.len() || text[j..].chars().next().is_some_and(char::is_whitespace) {
                let seg = &text[start..j];
                if !seg.trim().is_empty() {
                    out.push(seg);
                }
                start = j;
                i = j;
                continue;
            }
        } else if is_fullwidth_end {
            let mut j = i + ch_len;
            while j < text.len() {
                let next_ch = text[j..].chars().next().unwrap();
                if matches!(next_ch, '。' | '？' | '！') {
                    j += next_ch.len_utf8();
                } else {
                    break;
                }
            }
            let seg = &text[start..j];
            if !seg.trim().is_empty() {
                out.push(seg);
            }
            start = j;
            i = j;
            continue;
        }
        i += ch_len;
    }
    if start < text.len() {
        let seg = &text[start..];
        if !seg.trim().is_empty() {
            out.push(seg);
        }
    }
    out
}

#[derive(Debug, Clone)]
struct SaidReply {
    played: bool,
    stems: Vec<String>,
    sentences: Vec<(usize, usize, bool)>,
    heard_to: Option<usize>,
}

impl SaidReply {
    fn new(text: &str, played: bool) -> Self {
        let mut stems = Vec::new();
        let mut sentences = Vec::new();
        for part in split_sentences(text) {
            let remaining = ECHO_MAX_WORDS.saturating_sub(stems.len());
            if remaining == 0 {
                break;
            }
            let part_stems: Vec<String> = tokenize_words(part)
                .into_iter()
                .take(remaining)
                .map(|w| stem_word(&w))
                .collect();
            if !part_stems.is_empty() {
                let trimmed = part.trim_end();
                let asks = trimmed.ends_with('?') || trimmed.ends_with('？');
                let start = stems.len();
                let end = start + part_stems.len();
                sentences.push((start, end, asks));
                stems.extend(part_stems);
            }
        }
        Self {
            played,
            stems,
            sentences,
            heard_to: None,
        }
    }

    fn sentence_for(&self, idx: usize) -> (usize, usize, bool) {
        self.sentences
            .iter()
            .copied()
            .find(|&(s, e, _)| s <= idx && idx < e)
            .unwrap_or((0, self.stems.len(), false))
    }

    fn leads(&self, hits: &[usize]) -> bool {
        hits.iter().any(|&h| {
            let s = self.sentence_for(h).0;
            h == s || h == s + 1
        })
    }

    fn skips_option(&self, idx: usize, hits: &[usize]) -> bool {
        if self.stems.get(idx).map(String::as_str) != Some("or") || hits.binary_search(&idx).is_ok()
        {
            return false;
        }
        (idx > 0 && hits.binary_search(&(idx - 1)).is_err())
            || (idx + 1 < self.stems.len() && hits.binary_search(&(idx + 1)).is_err())
    }

    fn answered(&self, hits: &[usize], leads: bool) -> Option<&'static str> {
        if hits.is_empty() || leads || !self.sentences.iter().any(|&(_, _, asks)| asks) {
            return None;
        }
        if let Some(ht) = self.heard_to
            && hits[0] > ht
        {
            return None;
        }
        let first = hits[0];
        let last = *hits.last().unwrap();
        if (first..last).any(|i| self.skips_option(i, hits)) {
            return Some("or");
        }
        if hits.iter().all(|&h| self.sentence_for(h).2) {
            return Some("tail");
        }
        None
    }

    fn hear(&mut self, hits: &[usize]) -> Option<&'static str> {
        let leads = !hits.is_empty() && self.leads(hits);
        let ans = self.answered(hits, leads);
        if leads {
            self.heard_to = hits.last().copied();
        }
        ans
    }
}

/// Echo classification for a final user transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EchoVerdict {
    User,
    Echo,
    Tail,
}

/// Conservative transcript echo detector (port of `freefall/live/echo.py::TranscriptEcho`).
#[derive(Debug, Clone)]
pub struct TranscriptEcho {
    window: f64,
    recent: Vec<(f64, SaidReply)>,
}

impl Default for TranscriptEcho {
    fn default() -> Self {
        Self::new(ECHO_WINDOW_S)
    }
}

impl TranscriptEcho {
    pub fn new(window: f64) -> Self {
        Self {
            window,
            recent: Vec::new(),
        }
    }

    pub fn window(&self) -> f64 {
        self.window
    }

    pub fn clear(&mut self) {
        self.recent.clear();
    }

    pub fn note(&mut self, text: &str, now: f64, played: bool) {
        let said = SaidReply::new(text, played);
        if said.stems.len() >= ECHO_FLOOR_WORDS {
            self.recent.push((now, said));
            if self.recent.len() > ECHO_KEEP {
                let drain = self.recent.len() - ECHO_KEEP;
                self.recent.drain(0..drain);
            }
        }
    }

    pub fn verdict(&mut self, text: &str, now: f64) -> EchoVerdict {
        let window = self.window;
        self.recent.retain(|(t, _)| now - *t <= window);
        let words = tokenize_words(text);
        if words.is_empty() || says_stop_in_words(&words) {
            return EchoVerdict::User;
        }
        let heard: Vec<String> = words.iter().map(|w| stem_word(w)).collect();
        let mut verdict = EchoVerdict::User;
        for (_, reply) in &mut self.recent {
            if ANSWER_STARTERS.contains(&words[0].as_str())
                && reply.stems.first().map(String::as_str) != Some(heard[0].as_str())
            {
                continue;
            }
            let need = ECHO_FLOOR_WORDS.max(ECHO_MIN_WORDS.min(reply.stems.len()));
            let hits = lcs_positions(&heard, &reply.stems);
            let answer = reply.hear(&hits);
            if (hits.len() as f64) < ECHO_COVER * (heard.len() as f64) {
                continue;
            }
            if answer.is_none() && words.len() >= ECHO_FLOOR_WORDS && hits.len() >= need {
                verdict = EchoVerdict::Echo;
            } else if answer == Some("tail")
                && reply.played
                && verdict == EchoVerdict::User
                && (words.len() >= ECHO_FLOOR_WORDS
                    || (words.len() >= TAIL_FLOOR_WORDS && words.len() == hits.len()))
            {
                verdict = EchoVerdict::Tail;
            }
        }
        verdict
    }

    pub fn is_echo(&mut self, text: &str, now: f64) -> bool {
        self.verdict(text, now) == EchoVerdict::Echo
    }
}

// ---------------------------------------------------------------------------
// Gemini Live Interactions Full-Duplex Protocol & Backend (`interactions.py`)
// ---------------------------------------------------------------------------

/// Build the WebSocket URL for the Gemini Live Interactions API.
pub fn interactions_ws_url(base_url: &str) -> String {
    let base = if base_url.trim().is_empty() {
        DEFAULT_GEMINI_BASE_URL
    } else {
        base_url.trim_end_matches('/')
    };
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
        .find(|p| p.starts_with('v') && p.len() > 1)
        .unwrap_or("v1beta");
    let ws_scheme = if scheme == "http" || scheme == "ws" {
        "ws"
    } else {
        "wss"
    };
    format!("{ws_scheme}://{host}/{version}/interactions/live")
}

/// Build the `interaction.create` handshake payload for Gemini Live Interactions.
pub fn build_interaction_create_event(
    model: &str,
    system: &str,
    tools: &[ToolSpec],
    thinking: Option<&str>,
    voice: Option<&str>,
) -> Value {
    let mut gen_cfg = Map::new();
    gen_cfg.insert(
        "audio_config".to_string(),
        json!({"input_stream": format!("audio/pcm;rate={INTERACTIONS_IN_RATE}")}),
    );
    if let Some(level) = thinking.filter(|s| !s.is_empty()) {
        gen_cfg.insert(
            "thinking_level".to_string(),
            Value::String(level.to_string()),
        );
    }
    if let Some(v) = voice.filter(|s| !s.is_empty()) {
        gen_cfg.insert("speech_config".to_string(), json!([{"voice": v}]));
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
        let mapped: Vec<Value> = tools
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
        ev.insert("tools".to_string(), Value::Array(mapped));
    }
    Value::Object(ev)
}

/// Parse cumulative usage counters from `interaction.status_update` / `interaction.completed`.
pub fn usage_from_status(u: &Value) -> LiveUsage {
    let in_text = u
        .get("input_tokens")
        .or_else(|| u.get("total_input_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let out_text = u
        .get("output_tokens")
        .or_else(|| u.get("total_output_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    LiveUsage {
        in_text,
        out_text,
        ..LiveUsage::default()
    }
}

/// Decode a raw JSON WebSocket frame into one or more interaction event objects.
pub fn decode_interaction_frame(raw: &str) -> Result<Vec<Value>, ProviderError> {
    let data: Value = serde_json::from_str(raw)
        .map_err(|e| ProviderError::Transport(format!("invalid Gemini Interactions JSON: {e}")))?;
    if let Some(arr) = data.get("events").and_then(Value::as_array) {
        Ok(arr.iter().filter(|v| v.is_object()).cloned().collect())
    } else if data.is_object() {
        Ok(vec![data])
    } else {
        Ok(Vec::new())
    }
}

/// Stateful event mapper for Gemini Live Interactions inbound frames.
#[derive(Debug, Default)]
pub struct InteractionsEventMapper {
    sources: HashMap<String, String>,
    said: HashMap<String, String>,
    usage_seen: LiveUsage,
    api_key: String,
}

impl InteractionsEventMapper {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
            ..Self::default()
        }
    }

    pub fn format_error_event(&self, ev: &Value) -> String {
        let err = ev.get("error").unwrap_or(&Value::Null);
        let code = err
            .get("code")
            .map(|v| match v {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            })
            .unwrap_or_default();
        let msg = err
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let raw = if !code.is_empty() && !msg.is_empty() {
            format!("{code}: {msg}")
        } else if !msg.is_empty() {
            msg.to_string()
        } else if !code.is_empty() {
            code
        } else {
            "error".to_string()
        };
        let redacted = redact_secret(&raw, &[self.api_key.as_str()]);
        redacted.chars().take(300).collect()
    }

    /// Map a single decoded Gemini Interactions event into zero or more `LiveEvent`s.
    /// Returns `(events, requires_reconnection)`.
    pub fn map_event(&mut self, ev: &Value) -> (Vec<LiveEvent>, bool) {
        let kind = ev
            .get("event_type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        match kind {
            "interaction.requires_reconnection" => (Vec::new(), true),
            "output.audio.append" => {
                if let Some(data) = ev.get("data").and_then(Value::as_str)
                    && let Ok(bytes) = BASE64.decode(data)
                {
                    return (vec![LiveEvent::AudioOut { audio: bytes }], false);
                }
                (Vec::new(), false)
            }
            "function_call" => {
                let args = parse_tool_args(ev.get("arguments"));
                let call_id = ev
                    .get("call_id")
                    .or_else(|| ev.get("id"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let name = ev
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                (
                    vec![LiveEvent::ToolCall {
                        call_id,
                        name,
                        args,
                    }],
                    false,
                )
            }
            "step.start" => {
                if let Some(step) = ev.get("step")
                    && step.get("type").and_then(Value::as_str) == Some("function_call")
                {
                    let args = parse_tool_args(step.get("arguments"));
                    let call_id = step
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let name = step
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    return (
                        vec![LiveEvent::ToolCall {
                            call_id,
                            name,
                            args,
                        }],
                        false,
                    );
                }
                (Vec::new(), false)
            }
            "output.transcript.start" => {
                let tid = ev.get("transcript_id").map(value_to_id).unwrap_or_default();
                let src = ev.get("source").and_then(Value::as_str).unwrap_or_default();
                let is_user = src == "user";
                self.sources.insert(tid, src.to_string());
                if is_user {
                    (
                        vec![LiveEvent::Activity {
                            active: true,
                            item_id: None,
                        }],
                        false,
                    )
                } else {
                    (Vec::new(), false)
                }
            }
            "output.transcript.delta" => {
                if ev.get("transcription_type").and_then(Value::as_str) == Some("interim") {
                    return (Vec::new(), false);
                }
                let tid = ev.get("transcript_id").map(value_to_id).unwrap_or_default();
                let is_user = ev
                    .get("source")
                    .and_then(Value::as_str)
                    .or_else(|| self.sources.get(&tid).map(String::as_str))
                    == Some("user");
                let text = ev
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                if text.is_empty() {
                    return (Vec::new(), false);
                }
                if is_user {
                    self.said.entry(tid).or_default().push_str(&text);
                    (
                        vec![LiveEvent::TranscriptIn {
                            text,
                            final_turn: false,
                            item_id: None,
                            last_piece: None,
                        }],
                        false,
                    )
                } else {
                    (vec![LiveEvent::TranscriptOut { text }], false)
                }
            }
            "output.transcript.stop" => {
                let tid = ev.get("transcript_id").map(value_to_id).unwrap_or_default();
                let src = self.sources.remove(&tid).unwrap_or_else(|| {
                    ev.get("source")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string()
                });
                if src == "user" {
                    let said = self.said.remove(&tid).unwrap_or_default();
                    let mut out = Vec::new();
                    if !said.is_empty() {
                        out.push(LiveEvent::TranscriptIn {
                            text: said,
                            final_turn: true,
                            item_id: None,
                            last_piece: None,
                        });
                    }
                    out.push(LiveEvent::Activity {
                        active: false,
                        item_id: None,
                    });
                    (out, false)
                } else {
                    (vec![LiveEvent::TurnComplete], false)
                }
            }
            "output.interrupted" => (vec![LiveEvent::Interrupted], false),
            "interaction.status_update" | "interaction.completed" => {
                let mut out = Vec::new();
                if let Some(u) = ev.get("usage").filter(|v| v.is_object()) {
                    let total = usage_from_status(u);
                    let delta = total.delta_since(&self.usage_seen);
                    self.usage_seen = total;
                    out.push(LiveEvent::Usage(delta));
                }
                if kind == "interaction.completed" {
                    out.push(LiveEvent::Closed);
                }
                (out, false)
            }
            "interaction.cancelled" | "interaction.canceled" => (vec![LiveEvent::Closed], false),
            "error" => (vec![LiveEvent::Error(self.format_error_event(ev))], false),
            _ => (Vec::new(), false),
        }
    }
}

fn value_to_id(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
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

/// Configuration for `GeminiInteractionsBackend`.
#[derive(Debug, Clone)]
pub struct GeminiInteractionsConfig {
    pub model: String,
    pub api_key: String,
    pub base_url: String,
    pub thinking: Option<String>,
    pub voice: Option<String>,
}

impl GeminiInteractionsConfig {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            model: DEFAULT_DUPLEX_MODEL.to_string(),
            api_key: api_key.into(),
            base_url: DEFAULT_GEMINI_BASE_URL.to_string(),
            thinking: Some("low".to_string()),
            voice: None,
        }
    }
}

type WsStream = WebSocketStream<MaybeTlsStream<TcpStream>>;

struct InteractionsInner {
    ws: Option<WsStream>,
    interaction_id: Option<String>,
    pending: VecDeque<Value>,
    mapper: InteractionsEventMapper,
    last_audio_at: Option<Instant>,
    keepalive_handle: Option<JoinHandle<()>>,
    reconnects: u64,
    frames_sent: u64,
    dropped_text: u64,
}

/// Full-duplex Gemini Live Interactions WebSocket backend (`gemini-live-duplex-1` / `gemini-live-1`).
pub struct GeminiInteractionsBackend {
    model: String,
    name: String,
    api_key: String,
    url: String,
    thinking: Option<String>,
    voice: Option<String>,
    closed: Arc<AtomicBool>,
    inner: Arc<Mutex<InteractionsInner>>,
    send_lock: Arc<Mutex<()>>,
}

impl GeminiInteractionsBackend {
    pub fn new(cfg: GeminiInteractionsConfig) -> Result<Self, ProviderError> {
        if cfg.api_key.trim().is_empty() {
            return Err(ProviderError::Config(
                "no Gemini API key (set GEMINI_API_KEY)".to_string(),
            ));
        }
        let model = cfg
            .model
            .strip_prefix("models/")
            .unwrap_or(&cfg.model)
            .to_string();
        let name = format!("gemini-duplex:{model}");
        let url = interactions_ws_url(&cfg.base_url);
        let api_key = cfg.api_key;
        Ok(Self {
            model,
            name,
            url,
            thinking: cfg.thinking,
            voice: cfg.voice,
            closed: Arc::new(AtomicBool::new(false)),
            inner: Arc::new(Mutex::new(InteractionsInner {
                ws: None,
                interaction_id: None,
                pending: VecDeque::new(),
                mapper: InteractionsEventMapper::new(api_key.clone()),
                last_audio_at: None,
                keepalive_handle: None,
                reconnects: 0,
                frames_sent: 0,
                dropped_text: 0,
            })),
            api_key,
            send_lock: Arc::new(Mutex::new(())),
        })
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    pub fn text_turns(&self) -> bool {
        TEXT_TURN_MODELS
            .iter()
            .any(|prefix| self.model.starts_with(prefix))
    }

    pub async fn reconnect_count(&self) -> u64 {
        self.inner.lock().await.reconnects
    }

    pub async fn dropped_text_count(&self) -> u64 {
        self.inner.lock().await.dropped_text
    }

    async fn open_socket(&self) -> Result<WsStream, ProviderError> {
        let mut req = self.url.as_str().into_client_request().map_err(|e| {
            ProviderError::Transport(format!("invalid Gemini Interactions WebSocket URL: {e}"))
        })?;
        let header_val = HeaderValue::from_str(&self.api_key).map_err(|e| {
            ProviderError::Config(format!("invalid Gemini API key header value: {e}"))
        })?;
        req.headers_mut().insert("x-goog-api-key", header_val);
        let (ws, _resp) = connect_async(req).await.map_err(|e| {
            ProviderError::Transport(redact_secret(
                &format!("Gemini Live WebSocket connect failed: {e}"),
                &[self.api_key.as_str()],
            ))
        })?;
        Ok(ws)
    }

    async fn send_json_locked(
        ws: &mut WsStream,
        payload: &Value,
        api_key: &str,
    ) -> Result<(), ProviderError> {
        let raw = serde_json::to_string(payload)
            .map_err(|e| ProviderError::Transport(format!("failed to serialize payload: {e}")))?;
        ws.send(WsMessage::Text(raw.into())).await.map_err(|e| {
            ProviderError::Transport(redact_secret(
                &format!("Gemini Live WebSocket send failed: {e}"),
                &[api_key],
            ))
        })
    }

    async fn send_payload(&self, payload: Value) -> Result<(), ProviderError> {
        let _guard = self.send_lock.lock().await;
        for _ in 0..50 {
            if self.closed.load(Ordering::SeqCst) {
                return Err(ProviderError::Transport(
                    "Gemini Live WebSocket is not connected".to_string(),
                ));
            }
            let mut inner = self.inner.lock().await;
            if let Some(ws) = inner.ws.as_mut() {
                return Self::send_json_locked(ws, &payload, &self.api_key).await;
            }
            drop(inner);
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        Err(ProviderError::Transport(
            "Gemini Live WebSocket is not connected".to_string(),
        ))
    }

    async fn await_created(
        &self,
        ws: &mut WsStream,
    ) -> Result<(Option<String>, Vec<Value>), ProviderError> {
        let mut early = Vec::new();
        let api_key = self.api_key.clone();
        let mapper = InteractionsEventMapper::new(api_key.clone());
        let res = tokio::time::timeout(Duration::from_secs(30), async {
            while let Some(frame) = ws.next().await {
                let msg = frame.map_err(|e| {
                    ProviderError::Transport(redact_secret(
                        &format!("Gemini Live WebSocket closed during setup: {e}"),
                        &[api_key.as_str()],
                    ))
                })?;
                let text = match msg {
                    WsMessage::Text(t) => t.to_string(),
                    WsMessage::Binary(b) => String::from_utf8_lossy(&b).to_string(),
                    WsMessage::Close(cf) => {
                        let reason = cf
                            .map(|c| format!("code={}, reason={}", c.code, c.reason))
                            .unwrap_or_else(|| "code=1006".to_string());
                        return Err(ProviderError::Transport(redact_secret(
                            &format!("Gemini Live WebSocket closed ({reason})"),
                            &[api_key.as_str()],
                        )));
                    }
                    _ => continue,
                };
                for ev in decode_interaction_frame(&text)? {
                    let kind = ev.get("event_type").and_then(Value::as_str).unwrap_or("");
                    if kind == "error" {
                        return Err(ProviderError::Transport(format!(
                            "Gemini Live setup error: {}",
                            mapper.format_error_event(&ev)
                        )));
                    }
                    if matches!(kind, "interaction.created" | "interaction.connected") {
                        let id = ev
                            .get("interaction_id")
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        return Ok((id, early));
                    }
                    early.push(ev);
                }
            }
            Err(ProviderError::Transport(
                "Gemini Live WebSocket closed before interaction.created".to_string(),
            ))
        })
        .await;
        match res {
            Ok(inner) => inner,
            Err(_) => Err(ProviderError::Transport(
                "Gemini Live setup timed out after 30s".to_string(),
            )),
        }
    }

    async fn reconnect(&self) -> bool {
        if self.closed.load(Ordering::SeqCst) {
            return false;
        }
        let interaction_id = {
            let mut inner = self.inner.lock().await;
            inner.ws = None;
            inner.interaction_id.clone()
        };
        let Some(id) = interaction_id else {
            return false;
        };
        let Ok(mut ws) = self.open_socket().await else {
            return false;
        };
        let payload = json!({"event_type": "interaction.connect", "id": id});
        if Self::send_json_locked(&mut ws, &payload, &self.api_key)
            .await
            .is_err()
        {
            return false;
        }
        let Ok((new_id, early)) = self.await_created(&mut ws).await else {
            return false;
        };
        let mut inner = self.inner.lock().await;
        if let Some(id) = new_id {
            inner.interaction_id = Some(id);
        }
        for ev in early {
            inner.pending.push_back(ev);
        }
        inner.ws = Some(ws);
        inner.reconnects += 1;
        true
    }
}

impl LiveBackend for GeminiInteractionsBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn max_fps(&self) -> f64 {
        1.0
    }

    fn audio_rate(&self) -> u32 {
        INTERACTIONS_IN_RATE
    }

    fn prefers_crops(&self) -> bool {
        false
    }

    fn full_duplex(&self) -> bool {
        !self.text_turns()
    }

    fn idle_s(&self) -> f64 {
        0.0
    }

    fn connect<'a>(
        &'a self,
        system: &'a str,
        tools: &'a [ToolSpec],
    ) -> BoxFuture<'a, Result<(), ProviderError>> {
        Box::pin(async move {
            self.closed.store(false, Ordering::SeqCst);
            let mut ws = self.open_socket().await?;
            let create_ev = build_interaction_create_event(
                &self.model,
                system,
                tools,
                self.thinking.as_deref(),
                self.voice.as_deref(),
            );
            Self::send_json_locked(&mut ws, &create_ev, &self.api_key).await?;
            let (interaction_id, early) = self.await_created(&mut ws).await?;

            let inner_arc = Arc::clone(&self.inner);
            let closed_arc = Arc::clone(&self.closed);
            let send_lock = Arc::clone(&self.send_lock);
            let silence_bytes =
                vec![0u8; (INTERACTIONS_IN_RATE as f64 * INTERACTIONS_KEEPALIVE_S) as usize * 2];
            let silence_b64 = BASE64.encode(&silence_bytes);
            let silence_json = serde_json::to_string(
                &json!({"event_type": "input.audio.append", "data": silence_b64}),
            )
            .unwrap_or_default();
            let keepalive = tokio::spawn(async move {
                let mut ticker =
                    tokio::time::interval(Duration::from_secs_f64(INTERACTIONS_KEEPALIVE_S));
                loop {
                    ticker.tick().await;
                    if closed_arc.load(Ordering::SeqCst) {
                        break;
                    }
                    let should_send = {
                        let inner = inner_arc.lock().await;
                        inner.ws.is_some()
                            && inner.last_audio_at.is_none_or(|t| {
                                t.elapsed().as_secs_f64() >= INTERACTIONS_KEEPALIVE_S
                            })
                    };
                    if should_send {
                        let _guard = send_lock.lock().await;
                        let mut inner = inner_arc.lock().await;
                        if let Some(ws) = inner.ws.as_mut() {
                            let _ = ws.send(WsMessage::Text(silence_json.clone().into())).await;
                        }
                    }
                }
            });

            let mut inner = self.inner.lock().await;
            inner.ws = Some(ws);
            inner.interaction_id = interaction_id;
            for ev in early {
                inner.pending.push_back(ev);
            }
            inner.keepalive_handle = Some(keepalive);
            Ok(())
        })
    }

    fn send_audio<'a>(
        &'a self,
        pcm: &'a [u8],
        rate: u32,
    ) -> BoxFuture<'a, Result<(), ProviderError>> {
        Box::pin(async move {
            if pcm.is_empty() {
                return Ok(());
            }
            {
                let mut inner = self.inner.lock().await;
                inner.last_audio_at = Some(Instant::now());
            }
            let data = if rate == INTERACTIONS_IN_RATE {
                BASE64.encode(pcm)
            } else {
                let resampled = resample_pcm16(pcm, rate, INTERACTIONS_IN_RATE);
                BASE64.encode(&resampled)
            };
            self.send_payload(json!({
                "event_type": "input.audio.append",
                "data": data,
            }))
            .await
        })
    }

    fn send_frame<'a>(
        &'a self,
        frame: &'a ScreenFrame,
        _note: &'a str,
    ) -> BoxFuture<'a, Result<bool, ProviderError>> {
        Box::pin(async move {
            let data = BASE64.encode(&frame.jpeg);
            self.send_payload(json!({
                "event_type": "input.video.append",
                "mime_type": "image/jpeg",
                "stream_id": "screen",
                "data": data,
            }))
            .await?;
            self.inner.lock().await.frames_sent += 1;
            Ok(true)
        })
    }

    fn send_text<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<(), ProviderError>> {
        Box::pin(async move {
            if text.is_empty() {
                return Ok(());
            }
            if !self.text_turns() {
                self.inner.lock().await.dropped_text += 1;
                return Ok(());
            }
            self.send_payload(json!({
                "event_type": "input",
                "content": [{"type": "text", "text": text}],
            }))
            .await
        })
    }

    fn send_tool_result<'a>(
        &'a self,
        call_id: &'a str,
        name: &'a str,
        result: &'a Value,
    ) -> BoxFuture<'a, Result<(), ProviderError>> {
        Box::pin(async move {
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
            self.send_payload(Value::Object(ev)).await
        })
    }

    fn next_event<'a>(&'a self) -> BoxFuture<'a, Option<LiveEvent>> {
        Box::pin(async move {
            loop {
                // First drain any already-decoded pending events.
                {
                    let mut inner = self.inner.lock().await;
                    if let Some(ev) = inner.pending.pop_front() {
                        let (mapped, needs_reconnect) = inner.mapper.map_event(&ev);
                        drop(inner);
                        if needs_reconnect {
                            let _ = self.reconnect().await;
                            continue;
                        }
                        if let Some(first) = mapped.into_iter().next() {
                            return Some(first);
                        }
                        continue;
                    }
                }

                // Read next raw WebSocket frame.
                let next_msg = {
                    let mut inner = self.inner.lock().await;
                    let Some(ws) = inner.ws.as_mut() else {
                        return Some(LiveEvent::Closed);
                    };
                    ws.next().await
                };

                match next_msg {
                    Some(Ok(WsMessage::Text(text))) => {
                        if let Ok(batch) = decode_interaction_frame(&text) {
                            let mut inner = self.inner.lock().await;
                            for ev in batch {
                                inner.pending.push_back(ev);
                            }
                        }
                    }
                    Some(Ok(WsMessage::Binary(bytes))) => {
                        let text = String::from_utf8_lossy(&bytes);
                        if let Ok(batch) = decode_interaction_frame(&text) {
                            let mut inner = self.inner.lock().await;
                            for ev in batch {
                                inner.pending.push_back(ev);
                            }
                        }
                    }
                    Some(Ok(WsMessage::Ping(_))) | Some(Ok(WsMessage::Pong(_))) => continue,
                    Some(Ok(WsMessage::Close(_))) | Some(Err(_)) | None => {
                        if !self.closed.load(Ordering::SeqCst) && self.reconnect().await {
                            continue;
                        }
                        return Some(LiveEvent::Closed);
                    }
                    Some(Ok(WsMessage::Frame(_))) => continue,
                }
            }
        })
    }

    fn close<'a>(&'a self) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            self.closed.store(true, Ordering::SeqCst);
            let (keepalive, ws_opt) = {
                let mut inner = self.inner.lock().await;
                (inner.keepalive_handle.take(), inner.ws.take())
            };
            if let Some(handle) = keepalive {
                handle.abort();
                let _ = handle.await;
            }
            if let Some(mut ws) = ws_opt {
                let _ = tokio::time::timeout(
                    Duration::from_secs(2),
                    ws.send(WsMessage::Text(
                        r#"{"event_type":"interaction.complete"}"#.into(),
                    )),
                )
                .await;
                let _ = ws.close(None).await;
            }
        })
    }
}

// ---------------------------------------------------------------------------
// Async Orchestration Traits
// ---------------------------------------------------------------------------

/// Injectable monotonic session clock (enables deterministic unit testing).
pub trait LiveClock: Send + Sync {
    fn now(&self) -> f64;
}

/// Default wall-clock monotonic timer anchored at construction.
pub struct MonotonicClock {
    origin: Instant,
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl LiveClock for MonotonicClock {
    fn now(&self) -> f64 {
        self.origin.elapsed().as_secs_f64()
    }
}

/// Realtime multimodal backend interface (`Gemini Live`, `OpenAI Realtime`, `Qwen Omni`).
pub trait LiveBackend: Send + Sync {
    fn name(&self) -> &str;
    fn model(&self) -> &str;
    fn max_fps(&self) -> f64;
    fn burst_fps(&self) -> f64 {
        self.max_fps()
    }
    fn audio_rate(&self) -> u32;
    fn prefers_crops(&self) -> bool;
    fn full_duplex(&self) -> bool {
        false
    }
    fn late_user_transcripts(&self) -> bool {
        false
    }
    fn idle_s(&self) -> f64 {
        0.0
    }

    fn connect<'a>(
        &'a self,
        system: &'a str,
        tools: &'a [ToolSpec],
    ) -> BoxFuture<'a, Result<(), ProviderError>>;
    fn send_audio<'a>(
        &'a self,
        pcm: &'a [u8],
        rate: u32,
    ) -> BoxFuture<'a, Result<(), ProviderError>>;
    fn send_frame<'a>(
        &'a self,
        frame: &'a ScreenFrame,
        note: &'a str,
    ) -> BoxFuture<'a, Result<bool, ProviderError>>;
    fn send_text<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<(), ProviderError>>;
    fn send_tool_result<'a>(
        &'a self,
        call_id: &'a str,
        name: &'a str,
        result: &'a Value,
    ) -> BoxFuture<'a, Result<(), ProviderError>>;
    fn next_event<'a>(&'a self) -> BoxFuture<'a, Option<LiveEvent>>;
    fn close<'a>(&'a self) -> BoxFuture<'a, ()>;
}

/// Accessibility-tree / vision grounding resolver for `@"target"` descriptions.
pub trait ElementResolver: Send + Sync {
    fn find<'a>(&'a self, target: &'a str, wait_s: f64) -> BoxFuture<'a, Option<FoundElement>>;
    fn stats(&self) -> HashMap<String, u64> {
        HashMap::new()
    }
}

/// Fast yes/no screen verifier for the `check(question)` tool.
pub trait ScreenDecider: Send + Sync {
    fn decide_yes_no<'a>(
        &'a self,
        question: &'a str,
        frame: &'a ScreenFrame,
    ) -> BoxFuture<'a, Result<Option<f64>, String>>;
}

/// Host session callbacks connecting `LiveAgent` to screen capture, command execution,
/// client event streaming, and task delegation.
pub trait LiveSessionHost: Send + Sync {
    fn emit_event<'a>(&'a self, kind: &'a str, payload: Value) -> BoxFuture<'a, ()>;
    fn emit_media<'a>(&'a self, channel: u8, bytes: Vec<u8>) -> BoxFuture<'a, ()>;
    fn live_act<'a>(&'a self, lines: Vec<String>) -> BoxFuture<'a, Vec<String>>;
    fn try_acquire_live_turn(&self) -> bool;
    fn release_live_turn(&self);
    fn newest_frame(&self) -> Option<ScreenFrame>;
    fn wait_for_frame<'a>(
        &'a self,
        after_seq: u64,
        after_t: Option<f64>,
        timeout_s: f64,
    ) -> BoxFuture<'a, Option<ScreenFrame>>;
    fn is_frame_held(&self, _frame: &ScreenFrame) -> bool {
        false
    }
    fn frames_held(&self) -> bool {
        false
    }
    fn stop<'a>(&'a self) -> BoxFuture<'a, ()>;
    fn live_stop<'a>(&'a self, disconnected: bool, reason: Option<String>) -> BoxFuture<'a, ()>;
    fn start_delegate<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<DelegatedTask, String>>;
    fn wait_delegate<'a>(&'a self, task_id: u64, list: Option<Vec<u64>>) -> BoxFuture<'a, String>;
    fn add_task<'a>(&'a self, text: &'a str) -> BoxFuture<'a, u64>;
    fn recent_tasks<'a>(&'a self, limit: usize) -> BoxFuture<'a, Vec<Value>>;
}

// ---------------------------------------------------------------------------
// LiveAgent Configuration & Internal State
// ---------------------------------------------------------------------------

/// Configuration knobs for `LiveAgent`.
#[derive(Debug, Clone)]
pub struct LiveAgentConfig {
    pub crop_below: f64,
    pub keepalive_s: f64,
    pub idle_gap_s: f64,
    pub busy_hold_s: f64,
    pub burst_s: f64,
    pub speak: bool,
    pub is_windows: bool,
}

impl Default for LiveAgentConfig {
    fn default() -> Self {
        Self {
            crop_below: 0.3,
            keepalive_s: 60.0,
            idle_gap_s: 3.0,
            busy_hold_s: 4.0,
            burst_s: 2.0,
            speak: false,
            is_windows: cfg!(windows),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CancelReason {
    ServerCancelled,
    BargedIn,
    Echoed,
    UserStopped,
}

struct PendingSpeech {
    item_id: Option<String>,
    started_t: f64,
    tx: Option<watch::Sender<Option<String>>>,
    rx: watch::Receiver<Option<String>>,
}

struct RunningTool {
    task_uid: u64,
    started_t: f64,
    cancel_tx: Option<oneshot::Sender<CancelReason>>,
}

struct AgentState {
    last_voice_t: f64,
    last_tool_t: f64,
    last_act_t: Option<f64>,
    trace: Vec<Value>,
    metrics: LiveMetrics,
    refs: HashMap<String, FoundElement>,
    ref_seq: usize,
    answered: HashMap<String, Value>,
    answered_order: VecDeque<String>,
    repeated_calls: u64,
    audio_overrun: bool,
    denials: u64,
    agent_text: String,
    user_text: String,
    playing_until: f64,
    heard_stop: bool,
    echo: TranscriptEcho,
    echo_turn: bool,
    echo_error: String,
    reply_played: bool,
    tails_held: u64,
    speech_start_t: f64,
    echoes_dropped: u64,
    due_speeches: VecDeque<PendingSpeech>,
    echo_t: f64,
    voice_out_t: f64,
    after_echo: bool,
    calls_held: u64,
    calls_unheard: u64,
    running_tools: HashMap<String, RunningTool>,
    anonymous_tools: HashMap<u64, RunningTool>,
    delegate_watchers: Vec<JoinHandle<()>>,
}

impl AgentState {
    fn new() -> Self {
        Self {
            last_voice_t: -1e9,
            last_tool_t: -1e9,
            last_act_t: None,
            trace: Vec::new(),
            metrics: LiveMetrics::default(),
            refs: HashMap::new(),
            ref_seq: 0,
            answered: HashMap::new(),
            answered_order: VecDeque::new(),
            repeated_calls: 0,
            audio_overrun: false,
            denials: 0,
            agent_text: String::new(),
            user_text: String::new(),
            playing_until: NOT_PLAYING,
            heard_stop: false,
            echo: TranscriptEcho::default(),
            echo_turn: false,
            echo_error: HEARD_ECHO.to_string(),
            reply_played: false,
            tails_held: 0,
            speech_start_t: NOT_PLAYING,
            echoes_dropped: 0,
            due_speeches: VecDeque::new(),
            echo_t: NOT_PLAYING,
            voice_out_t: NOT_PLAYING,
            after_echo: false,
            calls_held: 0,
            calls_unheard: 0,
            running_tools: HashMap::new(),
            anonymous_tools: HashMap::new(),
            delegate_watchers: Vec::new(),
        }
    }

    fn record_answer(&mut self, call_id: &str, result: Value) {
        if call_id.is_empty() {
            return;
        }
        if !self.answered.contains_key(call_id) {
            self.answered_order.push_back(call_id.to_string());
        }
        self.answered.insert(call_id.to_string(), result);
        while self.answered.len() > ANSWERED_CACHE_LIMIT {
            if let Some(oldest) = self.answered_order.pop_front() {
                self.answered.remove(&oldest);
            } else {
                break;
            }
        }
    }

    fn register_ref(&mut self, found: FoundElement) -> String {
        self.ref_seq += 1;
        let key = format!("t{}", self.ref_seq);
        self.refs.insert(key.clone(), found);
        key
    }

    fn prune_due(&mut self, now: f64) {
        while let Some(front) = self.due_speeches.front() {
            if now - front.started_t > VERDICT_STALE_S {
                if let Some(mut stale) = self.due_speeches.pop_front()
                    && let Some(tx) = stale.tx.take()
                {
                    let _ = tx.send(Some("lost".to_string()));
                }
            } else {
                break;
            }
        }
    }

    fn settle_speech(&mut self, item_id: Option<&str>, outcome: &str, now: f64) {
        self.prune_due(now);
        if self.due_speeches.is_empty() {
            return;
        }
        let idx = if let Some(id) = item_id
            && !id.is_empty()
            && self.due_speeches.iter().any(|s| s.item_id.is_some())
        {
            match self
                .due_speeches
                .iter()
                .position(|s| s.item_id.as_deref() == Some(id))
            {
                Some(i) => i,
                None => return,
            }
        } else {
            0
        };
        if let Some(mut speech) = self.due_speeches.remove(idx)
            && let Some(tx) = speech.tx.take()
        {
            let _ = tx.send(Some(outcome.to_string()));
        }
    }

    fn has_active_tools(&self) -> bool {
        !self.running_tools.is_empty() || !self.anonymous_tools.is_empty()
    }
}

// ---------------------------------------------------------------------------
// LiveAgent Orchestrator
// ---------------------------------------------------------------------------

/// Always-on live voice + screen session orchestrator.
pub struct LiveAgent {
    host: Arc<dyn LiveSessionHost>,
    backend: Arc<dyn LiveBackend>,
    resolver: Arc<dyn ElementResolver>,
    decider: Arc<dyn ScreenDecider>,
    clock: Arc<dyn LiveClock>,
    cfg: LiveAgentConfig,
    closed: Arc<AtomicBool>,
    state: Arc<Mutex<AgentState>>,
    act_lock: Arc<Mutex<()>>,
    audio_tx: mpsc::Sender<Option<Vec<u8>>>,
    audio_rx: Mutex<Option<mpsc::Receiver<Option<Vec<u8>>>>>,
    loops: Mutex<Vec<JoinHandle<()>>>,
    next_task_uid: AtomicU64,
    wake_frames: Arc<Notify>,
}

impl LiveAgent {
    pub fn new(
        host: Arc<dyn LiveSessionHost>,
        backend: Arc<dyn LiveBackend>,
        resolver: Arc<dyn ElementResolver>,
        decider: Arc<dyn ScreenDecider>,
        clock: Arc<dyn LiveClock>,
        cfg: LiveAgentConfig,
    ) -> Arc<Self> {
        let (audio_tx, audio_rx) = mpsc::channel(AUDIO_QUEUE_CAPACITY);
        Arc::new(Self {
            host,
            backend,
            resolver,
            decider,
            clock,
            cfg,
            closed: Arc::new(AtomicBool::new(false)),
            state: Arc::new(Mutex::new(AgentState::new())),
            act_lock: Arc::new(Mutex::new(())),
            audio_tx,
            audio_rx: Mutex::new(Some(audio_rx)),
            loops: Mutex::new(Vec::new()),
            next_task_uid: AtomicU64::new(1),
            wake_frames: Arc::new(Notify::new()),
        })
    }

    /// Connect the backend and start the event, screen-frame, and audio pumps.
    pub async fn start(self: &Arc<Self>) -> Result<(), ProviderError> {
        let spoken_turn = self.cfg.speak && self.backend.name().starts_with("openai-realtime:");
        let prompt = live_prompt(self.cfg.is_windows, spoken_turn);
        let tools = default_live_tools();
        self.backend.connect(&prompt, &tools).await?;

        {
            let mut st = self.state.lock().await;
            st.metrics.started_t = self.clock.now();
        }

        let events_agent = Arc::clone(self);
        let frames_agent = Arc::clone(self);
        let audio_agent = Arc::clone(self);

        let mut loops = self.loops.lock().await;
        loops.push(tokio::spawn(async move {
            events_agent.run_events_loop().await;
        }));
        loops.push(tokio::spawn(async move {
            frames_agent.run_frames_loop().await;
        }));
        loops.push(tokio::spawn(async move {
            audio_agent.run_audio_loop().await;
        }));
        Ok(())
    }

    /// Stop all running tools and pumps (bounded by `PUMP_CLOSE_WAIT_S`), then close the backend.
    pub async fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.cancel_tools(None).await;
        let _ = self.audio_tx.try_send(None);

        let handles: Vec<JoinHandle<()>> = {
            let mut loops = self.loops.lock().await;
            std::mem::take(&mut *loops)
        };
        for h in &handles {
            h.abort();
        }
        let _ = tokio::time::timeout(Duration::from_secs_f64(PUMP_CLOSE_WAIT_S), async {
            for h in handles {
                let _ = h.await;
            }
        })
        .await;
        self.backend.close().await;
    }

    /// Cancel all in-flight tool tasks (optionally sparing `except_task_uid`, e.g. `task stop`).
    pub async fn cancel_tools(&self, except_task_uid: Option<u64>) {
        let mut st = self.state.lock().await;
        for tool in st.running_tools.values_mut() {
            if Some(tool.task_uid) != except_task_uid
                && let Some(tx) = tool.cancel_tx.take()
            {
                let _ = tx.send(CancelReason::UserStopped);
            }
        }
        for tool in st.anonymous_tools.values_mut() {
            if Some(tool.task_uid) != except_task_uid
                && let Some(tx) = tool.cancel_tx.take()
            {
                let _ = tx.send(CancelReason::UserStopped);
            }
        }
        for h in st.delegate_watchers.drain(..) {
            h.abort();
        }
    }

    /// Enqueue client mic PCM16LE 24 kHz without blocking the receive loop.
    pub async fn feed_audio(&self, pcm: Vec<u8>) {
        if pcm.is_empty() {
            return;
        }
        if self.audio_tx.try_send(Some(pcm)).is_err() {
            let mut st = self.state.lock().await;
            st.audio_overrun = true;
            st.metrics.dropped_audio_chunks += 1;
        }
    }

    /// Current target interval between screen frames in seconds (burst / busy / idle pacing).
    pub async fn frame_gap(&self) -> f64 {
        let now = self.clock.now();
        let st = self.state.lock().await;
        let fast = 1.0 / self.backend.max_fps().max(0.05);
        if let Some(last_act) = st.last_act_t
            && now - last_act < self.cfg.burst_s
        {
            let burst = 1.0 / self.backend.burst_fps().max(0.05);
            return fast.min(burst);
        }
        let busy = (now - st.last_voice_t < 1.0)
            || (now - st.last_tool_t < self.cfg.busy_hold_s)
            || st.has_active_tools();
        if busy {
            fast
        } else {
            fast.max(self.cfg.idle_gap_s)
        }
    }

    /// Process a single `LiveEvent` through the full event handler + late-transcript verdict pipeline.
    pub async fn on_event(self: &Arc<Self>, ev: LiveEvent) {
        let after_echo_before = {
            let st = self.state.lock().await;
            st.after_echo || st.echo_turn
        };

        let post_action = match &ev {
            LiveEvent::Activity {
                active: true,
                item_id,
            } => Some((0u8, item_id.clone(), String::new())),
            LiveEvent::TranscriptFailed { item_id } => Some((1u8, item_id.clone(), String::new())),
            LiveEvent::TranscriptIn {
                text,
                final_turn: true,
                item_id,
                ..
            } => Some((2u8, item_id.clone(), text.clone())),
            _ => None,
        };

        self.handle_event(ev).await;

        if let Some((tag, item_id, text)) = post_action {
            let now = self.clock.now();
            let mut st = self.state.lock().await;
            match tag {
                0 => {
                    st.after_echo = after_echo_before;
                    let (tx, rx) = watch::channel(None);
                    st.due_speeches.push_back(PendingSpeech {
                        item_id,
                        started_t: now,
                        tx: Some(tx),
                        rx,
                    });
                }
                1 => {
                    st.settle_speech(item_id.as_deref(), "failed", now);
                }
                2 => {
                    let outcome = if st.echo_turn {
                        st.echo_t = now;
                        "echo"
                    } else {
                        let wc = word_count(&text);
                        if wc == 0 {
                            "empty"
                        } else {
                            let recent = now - st.echo_t <= st.echo.window();
                            let short = wc < VERDICT_MIN_WORDS;
                            let out = if st.after_echo && recent && short {
                                "short"
                            } else {
                                "judged"
                            };
                            st.after_echo = false;
                            out
                        }
                    };
                    st.settle_speech(item_id.as_deref(), outcome, now);
                }
                _ => {}
            }
        }
    }

    /// Build the end-of-session `LiveSummary`.
    pub async fn summary(&self) -> LiveSummary {
        let now = self.clock.now();
        let st = self.state.lock().await;
        let m = &st.metrics;
        let mins = ((now - m.started_t) / 60.0).max(1e-6);
        let start = m.errors.len().saturating_sub(5);
        let mut errors: Vec<String> = m.errors[start..].to_vec();
        if m.dropped_audio_chunks > 0 {
            let unit = if m.dropped_audio_chunks == 1 {
                "chunk"
            } else {
                "chunks"
            };
            errors.push(format!(
                "Live audio queue full. Dropped {} {unit}.",
                m.dropped_audio_chunks
            ));
        }
        if errors.len() > 5 {
            let drain = errors.len() - 5;
            errors.drain(0..drain);
        }
        let cost = m.usage.cost_usd(self.backend.model())
            + mins * LiveUsage::per_minute_usd(self.backend.model());
        LiveSummary {
            provider: self.backend.name().to_string(),
            frames_sent: m.frames_sent,
            frames_per_min: (m.frames_sent as f64 / mins * 10.0).round() / 10.0,
            crops_sent: m.crops_sent,
            audio_s: (m.audio_s * 10.0).round() / 10.0,
            tool_calls: m.tool_calls.len(),
            usage: m.usage.clone(),
            cost_usd: (cost * 100_000.0).round() / 100_000.0,
            resolver: self.resolver.stats(),
            decisions: m.decisions,
            interrupts: m.interrupts,
            errors,
        }
    }

    /// Snapshot of current live metrics (for inspection/tests).
    pub async fn metrics(&self) -> LiveMetrics {
        self.state.lock().await.metrics.clone()
    }

    /// Snapshot of internal counters useful for diagnostics and verification.
    pub async fn counters(&self) -> (u64, u64, u64, u64, u64) {
        let st = self.state.lock().await;
        (
            st.repeated_calls,
            st.echoes_dropped,
            st.tails_held,
            st.calls_held,
            st.calls_unheard,
        )
    }

    // ------------------------------------------------------------------- Pumps

    async fn send_failed(&self, what: &str, err: &ProviderError) {
        let msg: String = format!("{what}: {err}").chars().take(200).collect();
        {
            let mut st = self.state.lock().await;
            st.metrics.errors.push(msg);
        }
        self.host
            .live_stop(
                true,
                Some(format!("Live stopped: {what} could not be sent")),
            )
            .await;
    }

    async fn run_audio_loop(self: Arc<Self>) {
        let mut rx = match self.audio_rx.lock().await.take() {
            Some(r) => r,
            None => return,
        };
        while let Some(Some(pcm)) = rx.recv().await {
            let secs = pcm.len() as f64 / 2.0 / 24_000.0;
            let is_voiced = voiced(&pcm, 0.01);
            {
                let mut st = self.state.lock().await;
                st.metrics.audio_s += secs;
                if is_voiced {
                    st.last_voice_t = self.clock.now();
                    self.wake_frames.notify_one();
                }
            }
            if let Err(err) = self.backend.send_audio(&pcm, 24_000).await {
                self.send_failed("audio", &err).await;
                return;
            }
            if rx.is_empty() {
                let mut st = self.state.lock().await;
                if st.audio_overrun {
                    st.audio_overrun = false;
                }
            }
        }
    }

    async fn run_frames_loop(self: Arc<Self>) {
        let mut last_seq: u64 = 0;
        let mut last_sent: f64 = -1e9;
        let mut prev_rgb: Option<(Vec<u8>, u32, u32)> = None;
        let mut prev_jpeg_len: Option<usize> = None;

        while !self.closed.load(Ordering::SeqCst) {
            let next_frame = self.host.wait_for_frame(last_seq, None, 5.0).await;
            let Some(mut frame) = next_frame else {
                // Idle keepalive check.
                let newest = self.host.newest_frame();
                let idle = self.backend.idle_s();
                let held = self.host.frames_held()
                    || newest.as_ref().is_some_and(|f| self.host.is_frame_held(f));
                if let Some(f) = newest
                    && prev_jpeg_len.is_some()
                    && idle > self.cfg.keepalive_s
                    && !held
                {
                    let _ = self.backend.send_frame(&f, "").await;
                }
                continue;
            };

            loop {
                let gap = self.frame_gap().await;
                let elapsed = self.clock.now() - last_sent;
                let wait = gap - elapsed;
                if wait <= 0.0 {
                    break;
                }
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs_f64(wait.min(0.1))) => {}
                    _ = self.wake_frames.notified() => {}
                }
                if self.closed.load(Ordering::SeqCst) {
                    return;
                }
            }

            if let Some(newest) = self.host.newest_frame() {
                frame = newest;
            }
            last_seq = frame.seq;

            if self.host.is_frame_held(&frame) {
                self.state.lock().await.metrics.frames_skipped += 1;
                continue;
            }

            let mut note = String::new();
            if let Some(cur_rgb) = frame.rgb.as_deref() {
                let prev_ref = prev_rgb
                    .as_ref()
                    .map(|(buf, w, h)| (buf.as_slice(), *w, *h));
                let (frac, box_opt) =
                    diff_box_rgb(prev_ref, cur_rgb, frame.width, frame.height, 24);
                let Some((x0, y0, x1, y1)) = box_opt else {
                    self.state.lock().await.metrics.frames_skipped += 1;
                    continue;
                };
                if self.backend.prefers_crops() && prev_rgb.is_some() && frac < self.cfg.crop_below
                {
                    let pad = 24u32;
                    let cx0 = x0.saturating_sub(pad);
                    let cy0 = y0.saturating_sub(pad);
                    let cx1 = (x1 + pad).min(frame.width);
                    let cy1 = (y1 + pad).min(frame.height);
                    note = crop_note(cx0, cy0, cx1, cy1, frame.width, frame.height);
                    self.state.lock().await.metrics.crops_sent += 1;
                }
            }

            match self.backend.send_frame(&frame, &note).await {
                Ok(true) => {
                    self.state.lock().await.metrics.frames_sent += 1;
                    last_sent = self.clock.now();
                    prev_jpeg_len = Some(frame.jpeg.len());
                    if let Some(rgb) = frame.rgb {
                        prev_rgb = Some((rgb, frame.width, frame.height));
                    }
                }
                Ok(false) => {}
                Err(err) => {
                    self.send_failed("screen", &err).await;
                    return;
                }
            }
        }
    }

    async fn run_events_loop(self: Arc<Self>) {
        while let Some(ev) = self.backend.next_event().await {
            let is_closed = matches!(ev, LiveEvent::Closed);
            self.on_event(ev).await;
            if is_closed {
                self.host.live_stop(true, None).await;
                return;
            }
        }
    }

    // --------------------------------------------------------- Event Handling

    async fn handle_event(self: &Arc<Self>, ev: LiveEvent) {
        let now = self.clock.now();
        match ev {
            LiveEvent::ToolCall {
                call_id,
                name,
                args,
            } => {
                if self.closed.load(Ordering::SeqCst) {
                    let mut st = self.state.lock().await;
                    st.trace
                        .push(json!({"t": round3(now), "after_close": name}));
                    return;
                }
                let early_reply: Option<Value> = {
                    let mut st = self.state.lock().await;
                    if !call_id.is_empty()
                        && (st.running_tools.contains_key(&call_id)
                            || st.answered.contains_key(&call_id))
                    {
                        st.repeated_calls += 1;
                        st.trace
                            .push(json!({"t": round3(now), "repeated_call": name}));
                        if let Some(cached) = st.answered.get(&call_id).cloned() {
                            Some(cached)
                        } else {
                            return;
                        }
                    } else if st.heard_stop {
                        st.trace
                            .push(json!({"t": round3(now), "refused_after_stop": name}));
                        Some(json!({"ok": false, "error": HEARD_STOP}))
                    } else if st.echo_turn {
                        st.trace
                            .push(json!({"t": round3(now), "refused_echo": name}));
                        Some(json!({"ok": false, "error": st.echo_error.clone()}))
                    } else {
                        None
                    }
                };
                if let Some(reply) = early_reply {
                    self.reply_tool(&call_id, &name, reply).await;
                    return;
                }

                let due = self.verdict_due(now).await;
                let task_uid = self.next_task_uid.fetch_add(1, Ordering::Relaxed);
                let (cancel_tx, cancel_rx) = oneshot::channel();
                let agent = Arc::clone(self);
                let cid_clone = call_id.clone();

                tokio::spawn(async move {
                    agent
                        .run_tool_task(task_uid, cid_clone, name, args, due, cancel_rx)
                        .await;
                });

                let mut st = self.state.lock().await;
                let entry = RunningTool {
                    task_uid,
                    started_t: now,
                    cancel_tx: Some(cancel_tx),
                };
                if !call_id.is_empty() {
                    st.running_tools.insert(call_id, entry);
                } else {
                    st.anonymous_tools.insert(task_uid, entry);
                }
            }
            LiveEvent::ToolCancel { ids } => {
                let mut st = self.state.lock().await;
                for cid in ids {
                    if let Some(tool) = st.running_tools.get_mut(&cid)
                        && let Some(tx) = tool.cancel_tx.take()
                    {
                        let _ = tx.send(CancelReason::ServerCancelled);
                    }
                }
            }
            LiveEvent::TranscriptIn {
                text,
                final_turn,
                last_piece,
                ..
            } => {
                let (full_text, verdict) = {
                    let mut st = self.state.lock().await;
                    let combined = if final_turn {
                        text.clone()
                    } else {
                        format!("{}{}", st.user_text, text)
                    };
                    st.user_text = if final_turn {
                        String::new()
                    } else {
                        combined.clone()
                    };
                    let v = if final_turn {
                        st.echo.verdict(&text, now)
                    } else {
                        EchoVerdict::User
                    };
                    if v == EchoVerdict::User && final_turn {
                        st.echo_turn = false;
                    }
                    (combined, v)
                };

                if verdict == EchoVerdict::Echo {
                    self.heard_echo(&text, now).await;
                    return;
                }
                {
                    let mut st = self.state.lock().await;
                    st.trace
                        .push(json!({"t": round3(now), "user": tail_chars(&full_text, 200)}));
                }
                self.host
                    .emit_event(
                        "live.transcript",
                        json!({
                            "role": "user",
                            "text": tail_chars(&full_text, 400),
                            "final": final_turn,
                        }),
                    )
                    .await;
                if verdict == EchoVerdict::Tail {
                    self.held_tail(&text, now).await;
                }
                if final_turn
                    && self.backend.full_duplex()
                    && (is_stop(&text) || last_piece.as_deref().is_some_and(is_stop))
                {
                    self.spoken_stop(now).await;
                }
            }
            LiveEvent::TranscriptOut { text } => {
                let emit_text = {
                    let mut st = self.state.lock().await;
                    if st.heard_stop {
                        return;
                    }
                    st.agent_text.push_str(&text);
                    tail_chars(&st.agent_text, 400)
                };
                self.host
                    .emit_event(
                        "live.transcript",
                        json!({"role": "agent", "text": emit_text, "final": false}),
                    )
                    .await;
            }
            LiveEvent::AudioOut { audio } => {
                let should_emit = {
                    let mut st = self.state.lock().await;
                    if self.cfg.speak && !st.heard_stop {
                        let dur = audio.len() as f64 / 2.0 / OUT_RATE as f64;
                        st.playing_until = st.playing_until.max(now) + dur;
                        st.reply_played = true;
                        st.voice_out_t = now;
                        true
                    } else {
                        false
                    }
                };
                if should_emit {
                    self.host.emit_media(3, audio).await;
                }
            }
            LiveEvent::Activity { active, .. } => {
                let do_barge_in = {
                    let mut st = self.state.lock().await;
                    st.metrics.speech_events.push((now, active));
                    st.trace.push(json!({
                        "t": round3(now),
                        "vad": if active { "start" } else { "end" }
                    }));
                    if active {
                        st.user_text.clear();
                        st.echo_turn = false;
                        st.speech_start_t = now;
                        if self.backend.full_duplex() {
                            st.heard_stop = false;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                };
                if do_barge_in {
                    self.barge_in(now).await;
                }
                self.host
                    .emit_event("live.activity", json!({"who": "user", "active": active}))
                    .await;
            }
            LiveEvent::Interrupted => {
                {
                    let mut st = self.state.lock().await;
                    let text = std::mem::take(&mut st.agent_text);
                    let played = st.reply_played;
                    st.echo.note(&text, now, played);
                    st.reply_played = false;
                    st.playing_until = NOT_PLAYING;
                    st.metrics.interrupts += 1;
                }
                self.host
                    .emit_event(
                        "live.activity",
                        json!({"who": "agent", "active": false, "interrupted": true}),
                    )
                    .await;
            }
            LiveEvent::TurnComplete => {
                let emit_text = {
                    let mut st = self.state.lock().await;
                    let text = std::mem::take(&mut st.agent_text);
                    let played = st.reply_played;
                    st.reply_played = false;
                    if !text.trim().is_empty() {
                        st.echo.note(&text, now, played);
                        st.trace
                            .push(json!({"t": round3(now), "agent": tail_chars(&text, 200)}));
                        Some(tail_chars(&text, 400))
                    } else {
                        None
                    }
                };
                if let Some(text) = emit_text {
                    self.host
                        .emit_event(
                            "live.transcript",
                            json!({"role": "agent", "text": text, "final": true}),
                        )
                        .await;
                }
            }
            LiveEvent::Usage(usage) => {
                self.state.lock().await.metrics.usage.add(&usage);
            }
            LiveEvent::Error(text) => {
                let clipped: String = text.chars().take(200).collect();
                self.state.lock().await.metrics.errors.push(clipped);
            }
            LiveEvent::TranscriptFailed { .. } | LiveEvent::Closed => {}
        }
    }

    async fn barge_in(&self, now: f64) {
        let emit_interrupted = {
            let mut st = self.state.lock().await;
            for tool in st.running_tools.values_mut() {
                if let Some(tx) = tool.cancel_tx.take() {
                    let _ = tx.send(CancelReason::BargedIn);
                }
            }
            for tool in st.anonymous_tools.values_mut() {
                if let Some(tx) = tool.cancel_tx.take() {
                    let _ = tx.send(CancelReason::BargedIn);
                }
            }
            if now < st.playing_until + PLAYBACK_SLACK_S {
                st.playing_until = NOT_PLAYING;
                let text = std::mem::take(&mut st.agent_text);
                let played = st.reply_played;
                st.echo.note(&text, now, played);
                st.reply_played = false;
                st.metrics.interrupts += 1;
                st.trace.push(json!({"t": round3(now), "barge_in": true}));
                true
            } else {
                false
            }
        };
        if emit_interrupted {
            self.host
                .emit_event(
                    "live.activity",
                    json!({"who": "agent", "active": false, "interrupted": true}),
                )
                .await;
        }
    }

    async fn heard_echo(&self, text: &str, now: f64) {
        let mut st = self.state.lock().await;
        st.echoes_dropped += 1;
        st.trace
            .push(json!({"t": round3(now), "echo_dropped": tail_chars(text, 200)}));
        Self::refuse_turn_locked(&mut st, HEARD_ECHO);
    }

    async fn held_tail(&self, text: &str, now: f64) {
        let mut st = self.state.lock().await;
        st.tails_held += 1;
        st.trace
            .push(json!({"t": round3(now), "tail_held": tail_chars(text, 200)}));
        Self::refuse_turn_locked(&mut st, HEARD_TAIL);
    }

    fn refuse_turn_locked(st: &mut AgentState, error: &str) {
        st.echo_turn = true;
        st.echo_error = error.to_string();
        let speech_start = st.speech_start_t;
        for tool in st.running_tools.values_mut() {
            if tool.started_t >= speech_start
                && let Some(tx) = tool.cancel_tx.take()
            {
                let _ = tx.send(CancelReason::Echoed);
            }
        }
        for tool in st.anonymous_tools.values_mut() {
            if tool.started_t >= speech_start
                && let Some(tx) = tool.cancel_tx.take()
            {
                let _ = tx.send(CancelReason::Echoed);
            }
        }
    }

    async fn spoken_stop(&self, now: f64) {
        {
            let mut st = self.state.lock().await;
            st.heard_stop = true;
            st.playing_until = NOT_PLAYING;
            st.agent_text.clear();
            st.trace
                .push(json!({"t": round3(now), "spoken_stop": true}));
        }
        self.host
            .emit_event(
                "live.activity",
                json!({"who": "agent", "active": false, "interrupted": true}),
            )
            .await;
        self.host.stop().await;
    }

    async fn verdict_due(&self, now: f64) -> Vec<watch::Receiver<Option<String>>> {
        let mut st = self.state.lock().await;
        st.prune_due(now);
        if st.due_speeches.is_empty() || !self.backend.late_user_transcripts() {
            return Vec::new();
        }
        let played = st.voice_out_t.max(st.playing_until);
        let voiced_recently = self.cfg.speak && (now - played <= st.echo.window());
        if voiced_recently || st.after_echo {
            st.due_speeches.iter().map(|s| s.rx.clone()).collect()
        } else {
            Vec::new()
        }
    }

    async fn wait_verdict(
        &self,
        name: &str,
        args: &Map<String, Value>,
        mut due: Vec<watch::Receiver<Option<String>>>,
    ) -> Option<String> {
        if matches!(name, "find" | "check") {
            return None;
        }
        if name == "task" {
            let op = args.get("op").and_then(Value::as_str).unwrap_or("status");
            if matches!(op, "status" | "stop") {
                return None;
            }
        }
        if due.is_empty() {
            return None;
        }
        {
            let now = self.clock.now();
            let mut st = self.state.lock().await;
            st.calls_held += 1;
            st.trace
                .push(json!({"t": round3(now), "held_for_verdict": name}));
        }

        let _ = tokio::time::timeout(Duration::from_secs_f64(VERDICT_WAIT_S), async {
            for rx in &mut due {
                if rx.borrow().is_some() {
                    continue;
                }
                while rx.changed().await.is_ok() {
                    if rx.borrow().is_some() {
                        break;
                    }
                }
            }
        })
        .await;

        let mut outcomes = HashSet::new();
        for rx in &due {
            let val = rx.borrow().clone().unwrap_or_else(|| "timeout".to_string());
            outcomes.insert(val);
        }
        if outcomes.len() == 1 && outcomes.contains("judged") {
            return None;
        }

        let mut sorted: Vec<String> = outcomes.iter().cloned().collect();
        sorted.sort();
        let echo_err = {
            let now = self.clock.now();
            let mut st = self.state.lock().await;
            st.calls_unheard += 1;
            st.trace
                .push(json!({"t": round3(now), "unheard": name, "why": sorted}));
            st.echo_error.clone()
        };
        if outcomes.contains("echo") {
            Some(echo_err)
        } else if outcomes.contains("short") {
            Some(UNCLEAR.to_string())
        } else {
            Some(UNHEARD.to_string())
        }
    }

    // --------------------------------------------------------- Tool Execution

    async fn run_tool_task(
        self: Arc<Self>,
        task_uid: u64,
        call_id: String,
        name: String,
        args: Map<String, Value>,
        due: Vec<watch::Receiver<Option<String>>>,
        cancel_rx: oneshot::Receiver<CancelReason>,
    ) {
        let t0 = self.clock.now();
        self.state.lock().await.last_tool_t = t0;

        let exec_fut = async {
            let refused = self.wait_verdict(&name, &args, due).await;
            if self.closed.load(Ordering::SeqCst) {
                return json!({"ok": false, "error": "stopped: Live is off"});
            }
            if let Some(err) = refused {
                return json!({"ok": false, "error": err});
            }
            if self.state.lock().await.heard_stop {
                return json!({"ok": false, "error": HEARD_STOP});
            }
            match name.as_str() {
                "act" => self.tool_act(&args).await,
                "find" => self.tool_find(&args).await,
                "check" => self.tool_check(&args).await,
                "say" => self.tool_say(&args).await,
                "draw" => self.tool_draw(&args).await,
                "task" => self.tool_task(&args, task_uid).await,
                _ => json!({"ok": false, "error": format!("unknown tool {name}")}),
            }
        };

        let outcome = tokio::select! {
            biased;
            Ok(reason) = cancel_rx => Err(reason),
            result = exec_fut => Ok(result),
        };

        // Clean up active tool registry.
        {
            let mut st = self.state.lock().await;
            if !call_id.is_empty() {
                if st
                    .running_tools
                    .get(&call_id)
                    .is_some_and(|t| t.task_uid == task_uid)
                {
                    st.running_tools.remove(&call_id);
                }
            } else {
                st.anonymous_tools.remove(&task_uid);
            }
        }

        match outcome {
            Err(CancelReason::ServerCancelled) => {
                let mut st = self.state.lock().await;
                if !call_id.is_empty() && !st.answered.contains_key(&call_id) {
                    st.record_answer(&call_id, json!({"ok": false, "error": "cancelled"}));
                }
            }
            Err(reason) => {
                let result = match reason {
                    CancelReason::Echoed => {
                        let err = self.state.lock().await.echo_error.clone();
                        json!({"ok": false, "error": err})
                    }
                    CancelReason::BargedIn => json!({"ok": false, "error": BARGED_IN}),
                    CancelReason::UserStopped => {
                        json!({"ok": false, "cancelled": true, "error": "stopped by the user"})
                    }
                    CancelReason::ServerCancelled => unreachable!(),
                };
                self.reply_tool(&call_id, &name, result).await;
            }
            Ok(result) => {
                let done = self.clock.now();
                let ok = result.get("ok").and_then(Value::as_bool).unwrap_or(true);
                let ms = ((done - t0) * 1000.0).round() as i64;
                {
                    let mut st = self.state.lock().await;
                    st.last_tool_t = done;
                    st.metrics.tool_calls.push(ToolCallRecord {
                        t: t0,
                        done_t: done,
                        name: name.clone(),
                        args: args.clone(),
                        ok,
                    });
                    st.trace.push(json!({
                        "t": round3(t0),
                        "ms": ms,
                        "tool": name,
                        "args": args,
                        "result": result,
                    }));
                }
                let err_msg = result
                    .get("error")
                    .and_then(Value::as_str)
                    .map(|e| redact_quoted_text(e).chars().take(160).collect::<String>())
                    .unwrap_or_default();
                if ok {
                    debug!("live tool {name}: ok ({ms} ms)");
                } else {
                    warn!("live tool {name}: error: {err_msg} ({ms} ms)");
                }
                self.reply_tool(&call_id, &name, result).await;
            }
        }
    }

    async fn reply_tool(&self, call_id: &str, name: &str, result: Value) {
        if !call_id.is_empty() {
            self.state
                .lock()
                .await
                .record_answer(call_id, result.clone());
        }
        if let Err(err) = self.backend.send_tool_result(call_id, name, &result).await {
            let msg: String = format!("tool reply: {err}").chars().take(200).collect();
            self.state.lock().await.metrics.errors.push(msg);
        }
    }

    async fn tool_find(&self, args: &Map<String, Value>) -> Value {
        let target = args
            .get("target")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let Some(found) = self.resolver.find(target, 0.6).await else {
            return json!({"ok": true, "found": false, "target": target});
        };
        self.host
            .emit_event(
                "ink.draw",
                json!({
                    "shape": "circle",
                    "params": {"x": found.x - 14, "y": found.y - 14, "w": 28, "h": 28},
                    "color": "#4285ff",
                    "ttl_ms": 900,
                }),
            )
            .await;
        let label = found.label.clone();
        let via = found.via.clone();
        let ref_key = self.state.lock().await.register_ref(found);
        json!({"ok": true, "found": true, "ref": ref_key, "label": label, "via": via})
    }

    async fn resolve_act_line(&self, line: &str) -> Result<String, String> {
        let Some((verb, verb_end)) = extract_verb(line) else {
            return Err(format!("not a command: '{line}'"));
        };
        let mut resolved = line.to_string();
        if is_ref_verb(&verb) {
            let refs = find_refs(&resolved);
            if !refs.is_empty() {
                let target_at = line[verb_end..]
                    .find(|c: char| !c.is_whitespace())
                    .map(|off| verb_end + off)
                    .unwrap_or(line.len());
                let mut rebuilt = String::with_capacity(resolved.len());
                let mut pos = 0usize;
                for m in refs {
                    if verb == "point" && m.start != target_at {
                        continue;
                    }
                    rebuilt.push_str(&resolved[pos..m.start]);
                    let found = if let Some(desc) = m.target_desc.as_deref() {
                        let f = self
                            .resolver
                            .find(desc, 0.6)
                            .await
                            .ok_or_else(|| format!("could not find '{desc}' on screen"))?;
                        self.state.lock().await.register_ref(f.clone());
                        f
                    } else if let Some(ref_id) = m.ref_id.as_deref() {
                        self.state
                            .lock()
                            .await
                            .refs
                            .get(ref_id)
                            .cloned()
                            .ok_or_else(|| format!("unknown ref {ref_id}"))?
                    } else {
                        continue;
                    };
                    let _ = write!(rebuilt, "{} {}", found.x, found.y);
                    pos = m.end;
                }
                rebuilt.push_str(&resolved[pos..]);
                resolved = rebuilt;
            }
        }

        if is_pointer_verb(&verb) {
            let (_, res_verb_end) =
                extract_verb(&resolved).ok_or_else(|| format!("not a command: '{line}'"))?;
            let pts = extract_pointer_coords(&verb, &resolved, res_verb_end)?;
            let st = self.state.lock().await;
            for (x, y) in pts {
                let near = st.refs.values().any(|f| {
                    (f.x - x).abs() <= RAW_TOLERANCE_PX && (f.y - y).abs() <= RAW_TOLERANCE_PX
                });
                if !near {
                    return Err(format!(
                        "'{line}': use @\"description\" or a find ref, not raw coordinates"
                    ));
                }
            }
        }
        Ok(resolved)
    }

    async fn tool_act(&self, args: &Map<String, Value>) -> Value {
        let lines = extract_lines_arg(args.get("lines"));
        if lines.is_empty() {
            return json!({"ok": false, "error": "no lines"});
        }
        if lines.len() > ACT_LINE_LIMIT {
            return json!({
                "ok": false,
                "done": [],
                "error": format!("act accepts at most {ACT_LINE_LIMIT} lines. No lines ran."),
            });
        }
        let mut done: Vec<String> = Vec::new();
        let denials_before = self.state.lock().await.denials;
        let _lock = self.act_lock.lock().await;
        if self.state.lock().await.denials != denials_before {
            return json!({"ok": false, "done": done, "error": QUEUED_AFTER_DENY});
        }
        if !self.host.try_acquire_live_turn() {
            return json!({
                "ok": false,
                "done": done,
                "error": "busy: another action is running (task stop to cancel it)",
            });
        }

        let mut result = json!({"ok": true, "done": []});
        for raw_line in lines {
            if self.closed.load(Ordering::SeqCst) {
                result = json!({"ok": false, "done": done, "error": "stopped: Live is off"});
                break;
            }
            let resolved = match self.resolve_act_line(raw_line.trim()).await {
                Ok(r) => r,
                Err(err) => {
                    result = json!({"ok": false, "done": done, "error": err});
                    break;
                }
            };
            let out = self.host.live_act(vec![resolved]).await;
            let status = out
                .last()
                .cloned()
                .unwrap_or_else(|| "no result".to_string());
            done.push(status.clone());
            self.state.lock().await.last_act_t = Some(self.clock.now());
            if act_failed(&status) {
                if act_denied(&status) {
                    self.state.lock().await.denials += 1;
                }
                result = json!({"ok": false, "done": done, "error": status});
                break;
            }
            result = json!({"ok": true, "done": done});
        }
        self.host.release_live_turn();
        result
    }

    async fn tool_draw(&self, args: &Map<String, Value>) -> Value {
        let lines = extract_lines_arg(args.get("lines"));
        if lines.is_empty() {
            return json!({"ok": false, "error": "no lines"});
        }
        if lines.len() > DRAW_LINE_LIMIT {
            return json!({
                "ok": false,
                "done": [],
                "error": format!("draw accepts at most {DRAW_LINE_LIMIT} lines. No lines ran."),
            });
        }
        let mut ready = Vec::with_capacity(lines.len());
        for raw in lines {
            let mut line = raw.trim().to_string();
            loop {
                let refs = find_refs(&line);
                let Some(m) = refs.into_iter().next() else {
                    break;
                };
                let found = if let Some(desc) = m.target_desc.as_deref() {
                    let Some(f) = self.resolver.find(desc, 0.6).await else {
                        return json!({"ok": false, "error": format!("could not find '{desc}' on screen")});
                    };
                    self.state.lock().await.register_ref(f.clone());
                    f
                } else if let Some(ref_id) = m.ref_id.as_deref() {
                    let Some(f) = self.state.lock().await.refs.get(ref_id).cloned() else {
                        return json!({"ok": false, "error": format!("could not find '{ref_id}' on screen")});
                    };
                    f
                } else {
                    break;
                };
                line = format!(
                    "{}{} {}{}",
                    &line[..m.start],
                    found.x,
                    found.y,
                    &line[m.end..]
                );
            }
            let Some((verb, _)) = extract_verb(&line) else {
                return json!({"ok": false, "error": format!("'{line}': not a draw line")});
            };
            if !is_draw_verb(&verb) {
                return json!({"ok": false, "error": format!("'{line}': not a draw line")});
            }
            ready.push(line);
        }

        let denials_before = self.state.lock().await.denials;
        let _lock = self.act_lock.lock().await;
        if self.state.lock().await.denials != denials_before {
            return json!({"ok": false, "done": [], "error": QUEUED_AFTER_DENY});
        }
        if self.closed.load(Ordering::SeqCst) {
            return json!({"ok": false, "done": [], "error": "stopped: Live is off"});
        }
        let out = self.host.live_act(ready).await;
        if out.iter().any(|o| act_denied(o)) {
            self.state.lock().await.denials += 1;
        }
        let failed = out.iter().any(|o| {
            o.starts_with("busy")
                || o.contains("denied")
                || o.contains("error")
                || o.contains("not drawn")
        });
        json!({"ok": !failed, "done": out})
    }

    async fn tool_check(&self, args: &Map<String, Value>) -> Value {
        let question = args
            .get("question")
            .and_then(Value::as_str)
            .filter(|q| !q.is_empty())
            .unwrap_or("Is the task done?");
        let last_act = self.state.lock().await.last_act_t;
        if let Some(t) = last_act {
            let _ = self.host.wait_for_frame(0, Some(t + 0.15), 1.2).await;
        }
        let Some(frame) = self.host.newest_frame() else {
            return json!({"ok": false, "error": "no screen frame"});
        };
        let dec = tokio::time::timeout(
            Duration::from_secs(8),
            self.decider.decide_yes_no(question, &frame),
        )
        .await;
        let prob = match dec {
            Ok(Ok(p)) => p,
            Ok(Err(e)) => return json!({"ok": false, "error": e}),
            Err(_) => return json!({"ok": false, "error": "decision timed out"}),
        };
        self.state.lock().await.metrics.decisions += 1;
        let Some(p) = prob else {
            return json!({"ok": false, "error": "no answer"});
        };
        json!({
            "ok": true,
            "answer": if p >= 0.5 { "yes" } else { "no" },
            "probability": (p * 100.0).round() / 100.0,
        })
    }

    async fn tool_say(&self, args: &Map<String, Value>) -> Value {
        let text: String = args
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .chars()
            .take(300)
            .collect();
        let now = self.clock.now();
        self.state
            .lock()
            .await
            .echo
            .note(&text, now, self.cfg.speak);
        self.host.emit_event("say", json!({"text": text})).await;
        json!({"ok": true})
    }

    async fn tool_task(self: &Arc<Self>, args: &Map<String, Value>, task_uid: u64) -> Value {
        let op = args.get("op").and_then(Value::as_str).unwrap_or("status");
        let text = args.get("text").and_then(Value::as_str).unwrap_or_default();
        match op {
            "delegate" => {
                if text.trim().is_empty() {
                    return json!({"ok": false, "error": "delegate needs text"});
                }
                match self.host.start_delegate(text).await {
                    Err(e) => json!({"ok": false, "error": e}),
                    Ok(delegated) => {
                        let host = Arc::clone(&self.host);
                        let backend = Arc::clone(&self.backend);
                        let tid = delegated.task_id;
                        let list_clone = delegated.list.clone();
                        let watcher = tokio::spawn(async move {
                            let note = host.wait_delegate(tid, list_clone).await;
                            let clipped: String = note.chars().take(500).collect();
                            let _ = backend.send_text(&clipped).await;
                        });
                        self.state.lock().await.delegate_watchers.push(watcher);
                        let mut res = Map::new();
                        res.insert("ok".to_string(), Value::Bool(true));
                        res.insert("task_id".to_string(), json!(delegated.task_id));
                        res.insert("state".to_string(), json!(delegated.state));
                        if let Some(list) = delegated.list {
                            res.insert("list".to_string(), json!(list));
                        }
                        res.insert(
                            "note".to_string(),
                            Value::String(
                                "the planner is working; you will get a note when it ends"
                                    .to_string(),
                            ),
                        );
                        Value::Object(res)
                    }
                }
            }
            "add" => {
                let id = self.host.add_task(text).await;
                json!({"ok": true, "task_id": id})
            }
            "stop" => {
                self.cancel_tools(Some(task_uid)).await;
                self.host.stop().await;
                json!({"ok": true})
            }
            _ => {
                let tasks = self.host.recent_tasks(8).await;
                json!({"ok": true, "tasks": tasks})
            }
        }
    }
}

fn extract_lines_arg(val: Option<&Value>) -> Vec<String> {
    match val {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(Value::as_str)
            .map(ToString::to_string)
            .collect(),
        Some(Value::String(s)) => s
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(ToString::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    match s.char_indices().rev().nth(max_chars - 1) {
        Some((idx, _)) => s[idx..].to_string(),
        None => s.to_string(),
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct MockClock {
        now: Mutex<f64>,
    }

    impl MockClock {
        fn new(start: f64) -> Arc<Self> {
            Arc::new(Self {
                now: Mutex::new(start),
            })
        }

        fn advance(&self, dt: f64) {
            if let Ok(mut g) = self.now.try_lock() {
                *g += dt;
            }
        }
    }

    impl LiveClock for MockClock {
        fn now(&self) -> f64 {
            self.now.try_lock().map(|g| *g).unwrap_or(0.0)
        }
    }

    struct MockBackend {
        name: String,
        model: String,
        duplex: bool,
        late_transcripts: bool,
        tool_replies: Mutex<Vec<(String, String, Value)>>,
        sent_texts: Mutex<Vec<String>>,
        closed: AtomicBool,
    }

    impl MockBackend {
        fn new(duplex: bool, late_transcripts: bool) -> Arc<Self> {
            Arc::new(Self {
                name: if duplex {
                    "gemini-duplex:gemini-live-duplex-1".to_string()
                } else {
                    "openai-realtime:gpt-realtime-2.1".to_string()
                },
                model: if duplex {
                    "gemini-live-duplex-1".to_string()
                } else {
                    "gpt-realtime-2.1".to_string()
                },
                duplex,
                late_transcripts,
                tool_replies: Mutex::new(Vec::new()),
                sent_texts: Mutex::new(Vec::new()),
                closed: AtomicBool::new(false),
            })
        }
    }

    impl LiveBackend for MockBackend {
        fn name(&self) -> &str {
            &self.name
        }
        fn model(&self) -> &str {
            &self.model
        }
        fn max_fps(&self) -> f64 {
            1.0
        }
        fn burst_fps(&self) -> f64 {
            2.0
        }
        fn audio_rate(&self) -> u32 {
            16_000
        }
        fn prefers_crops(&self) -> bool {
            false
        }
        fn full_duplex(&self) -> bool {
            self.duplex
        }
        fn late_user_transcripts(&self) -> bool {
            self.late_transcripts
        }

        fn connect<'a>(
            &'a self,
            _system: &'a str,
            _tools: &'a [ToolSpec],
        ) -> BoxFuture<'a, Result<(), ProviderError>> {
            Box::pin(async { Ok(()) })
        }

        fn send_audio<'a>(
            &'a self,
            _pcm: &'a [u8],
            _rate: u32,
        ) -> BoxFuture<'a, Result<(), ProviderError>> {
            Box::pin(async { Ok(()) })
        }

        fn send_frame<'a>(
            &'a self,
            _frame: &'a ScreenFrame,
            _note: &'a str,
        ) -> BoxFuture<'a, Result<bool, ProviderError>> {
            Box::pin(async { Ok(true) })
        }

        fn send_text<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<(), ProviderError>> {
            let owned = text.to_string();
            Box::pin(async move {
                self.sent_texts.lock().await.push(owned);
                Ok(())
            })
        }

        fn send_tool_result<'a>(
            &'a self,
            call_id: &'a str,
            name: &'a str,
            result: &'a Value,
        ) -> BoxFuture<'a, Result<(), ProviderError>> {
            let cid = call_id.to_string();
            let nm = name.to_string();
            let res = result.clone();
            Box::pin(async move {
                self.tool_replies.lock().await.push((cid, nm, res));
                Ok(())
            })
        }

        fn next_event<'a>(&'a self) -> BoxFuture<'a, Option<LiveEvent>> {
            Box::pin(async { None })
        }

        fn close<'a>(&'a self) -> BoxFuture<'a, ()> {
            Box::pin(async {
                self.closed.store(true, Ordering::SeqCst);
            })
        }
    }

    struct MockResolver {
        items: HashMap<String, FoundElement>,
        delay_ms: u64,
    }

    impl MockResolver {
        fn new(items: HashMap<String, FoundElement>, delay_ms: u64) -> Arc<Self> {
            Arc::new(Self { items, delay_ms })
        }
    }

    impl ElementResolver for MockResolver {
        fn find<'a>(
            &'a self,
            target: &'a str,
            _wait_s: f64,
        ) -> BoxFuture<'a, Option<FoundElement>> {
            let key = target.to_string();
            let delay = self.delay_ms;
            Box::pin(async move {
                if delay > 0 {
                    tokio::time::sleep(Duration::from_millis(delay)).await;
                }
                self.items.get(&key).cloned()
            })
        }
    }

    struct MockDecider {
        prob: Option<f64>,
    }

    impl ScreenDecider for MockDecider {
        fn decide_yes_no<'a>(
            &'a self,
            _question: &'a str,
            _frame: &'a ScreenFrame,
        ) -> BoxFuture<'a, Result<Option<f64>, String>> {
            let p = self.prob;
            Box::pin(async move { Ok(p) })
        }
    }

    struct MockHost {
        events: Mutex<Vec<(String, Value)>>,
        media: Mutex<Vec<(u8, Vec<u8>)>>,
        acted: Mutex<Vec<Vec<String>>>,
        act_responses: Mutex<VecDeque<Vec<String>>>,
        act_delay_ms: u64,
        stop_calls: AtomicUsize,
        turn_busy: AtomicBool,
        frame: Mutex<Option<ScreenFrame>>,
    }

    impl MockHost {
        fn new(act_delay_ms: u64) -> Arc<Self> {
            Arc::new(Self {
                events: Mutex::new(Vec::new()),
                media: Mutex::new(Vec::new()),
                acted: Mutex::new(Vec::new()),
                act_responses: Mutex::new(VecDeque::new()),
                act_delay_ms,
                stop_calls: AtomicUsize::new(0),
                turn_busy: AtomicBool::new(false),
                frame: Mutex::new(Some(ScreenFrame::new(vec![0xFF, 0xD8], 1280, 720, 1.0, 1))),
            })
        }

        async fn push_act_response(&self, resp: Vec<String>) {
            self.act_responses.lock().await.push_back(resp);
        }
    }

    impl LiveSessionHost for MockHost {
        fn emit_event<'a>(&'a self, kind: &'a str, payload: Value) -> BoxFuture<'a, ()> {
            let k = kind.to_string();
            Box::pin(async move {
                self.events.lock().await.push((k, payload));
            })
        }

        fn emit_media<'a>(&'a self, channel: u8, bytes: Vec<u8>) -> BoxFuture<'a, ()> {
            Box::pin(async move {
                self.media.lock().await.push((channel, bytes));
            })
        }

        fn live_act<'a>(&'a self, lines: Vec<String>) -> BoxFuture<'a, Vec<String>> {
            let delay = self.act_delay_ms;
            Box::pin(async move {
                if delay > 0 {
                    tokio::time::sleep(Duration::from_millis(delay)).await;
                }
                self.acted.lock().await.push(lines.clone());
                if let Some(resp) = self.act_responses.lock().await.pop_front() {
                    resp
                } else {
                    lines.into_iter().map(|l| format!("{l} (ok)")).collect()
                }
            })
        }

        fn try_acquire_live_turn(&self) -> bool {
            !self.turn_busy.swap(true, Ordering::SeqCst)
        }

        fn release_live_turn(&self) {
            self.turn_busy.store(false, Ordering::SeqCst);
        }

        fn newest_frame(&self) -> Option<ScreenFrame> {
            self.frame.try_lock().ok().and_then(|g| g.clone())
        }

        fn wait_for_frame<'a>(
            &'a self,
            _after_seq: u64,
            _after_t: Option<f64>,
            _timeout_s: f64,
        ) -> BoxFuture<'a, Option<ScreenFrame>> {
            Box::pin(async move { self.frame.lock().await.clone() })
        }

        fn stop<'a>(&'a self) -> BoxFuture<'a, ()> {
            Box::pin(async {
                self.stop_calls.fetch_add(1, Ordering::SeqCst);
            })
        }

        fn live_stop<'a>(
            &'a self,
            _disconnected: bool,
            _reason: Option<String>,
        ) -> BoxFuture<'a, ()> {
            Box::pin(async {})
        }

        fn start_delegate<'a>(
            &'a self,
            _text: &'a str,
        ) -> BoxFuture<'a, Result<DelegatedTask, String>> {
            Box::pin(async {
                Ok(DelegatedTask {
                    task_id: 42,
                    state: "running".to_string(),
                    list: None,
                })
            })
        }

        fn wait_delegate<'a>(
            &'a self,
            task_id: u64,
            _list: Option<Vec<u64>>,
        ) -> BoxFuture<'a, String> {
            Box::pin(async move {
                format!("[Freefall note] Delegated task #{task_id} ended (done): finished")
            })
        }

        fn add_task<'a>(&'a self, _text: &'a str) -> BoxFuture<'a, u64> {
            Box::pin(async { 7 })
        }

        fn recent_tasks<'a>(&'a self, _limit: usize) -> BoxFuture<'a, Vec<Value>> {
            Box::pin(async { vec![json!({"id": 7, "state": "pending"})] })
        }
    }

    #[test]
    fn test_interactions_ws_url() {
        assert_eq!(
            interactions_ws_url("https://generativelanguage.googleapis.com/v1beta"),
            "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
        );
        assert_eq!(
            interactions_ws_url("http://localhost:8080/v1alpha/"),
            "ws://localhost:8080/v1alpha/interactions/live"
        );
        assert_eq!(
            interactions_ws_url("wss://example.com/v1beta/interactions/live"),
            "wss://example.com/v1beta/interactions/live"
        );
    }

    #[test]
    fn test_build_interaction_create_event() {
        let tools = default_live_tools();
        let ev = build_interaction_create_event(
            DEFAULT_DUPLEX_MODEL,
            "Be concise.",
            &tools,
            Some("low"),
            Some("Puck"),
        );
        assert_eq!(ev["event_type"], "interaction.create");
        assert_eq!(ev["model"], DEFAULT_DUPLEX_MODEL);
        assert_eq!(ev["store"], false);
        assert_eq!(ev["system_instruction"], "Be concise.");
        assert_eq!(
            ev["generation_config"]["audio_config"]["input_stream"],
            "audio/pcm;rate=16000"
        );
        assert_eq!(ev["generation_config"]["thinking_level"], "low");
        assert_eq!(ev["generation_config"]["speech_config"][0]["voice"], "Puck");
        assert_eq!(ev["tools"].as_array().unwrap().len(), 6);
    }

    #[test]
    fn test_interactions_event_mapper_full_lifecycle() {
        let mut mapper = InteractionsEventMapper::new("SECRET_KEY_123");

        // User transcript start -> delta (interim ignored) -> delta -> stop
        let (evs, rec) = mapper.map_event(&json!({
            "event_type": "output.transcript.start",
            "transcript_id": "t1",
            "source": "user"
        }));
        assert!(!rec);
        assert_eq!(
            evs,
            vec![LiveEvent::Activity {
                active: true,
                item_id: None
            }]
        );

        let (evs, _) = mapper.map_event(&json!({
            "event_type": "output.transcript.delta",
            "transcript_id": "t1",
            "transcription_type": "interim",
            "text": "op"
        }));
        assert!(evs.is_empty());

        let (evs, _) = mapper.map_event(&json!({
            "event_type": "output.transcript.delta",
            "transcript_id": "t1",
            "text": "open Safari"
        }));
        assert_eq!(
            evs,
            vec![LiveEvent::TranscriptIn {
                text: "open Safari".to_string(),
                final_turn: false,
                item_id: None,
                last_piece: None
            }]
        );

        let (evs, _) = mapper.map_event(&json!({
            "event_type": "output.transcript.stop",
            "transcript_id": "t1"
        }));
        assert_eq!(evs.len(), 2);
        assert_eq!(
            evs[0],
            LiveEvent::TranscriptIn {
                text: "open Safari".to_string(),
                final_turn: true,
                item_id: None,
                last_piece: None
            }
        );
        assert_eq!(
            evs[1],
            LiveEvent::Activity {
                active: false,
                item_id: None
            }
        );

        // Function call with JSON-string arguments
        let (evs, _) = mapper.map_event(&json!({
            "event_type": "function_call",
            "call_id": "c1",
            "name": "find",
            "arguments": "{\"target\":\"Search\"}"
        }));
        assert_eq!(evs.len(), 1);
        match &evs[0] {
            LiveEvent::ToolCall {
                call_id,
                name,
                args,
            } => {
                assert_eq!(call_id, "c1");
                assert_eq!(name, "find");
                assert_eq!(args["target"], "Search");
            }
            other => panic!("unexpected event: {other:?}"),
        }

        // Cumulative-to-delta usage
        let (evs, _) = mapper.map_event(&json!({
            "event_type": "interaction.status_update",
            "usage": {"input_tokens": 100, "output_tokens": 40}
        }));
        assert_eq!(
            evs,
            vec![LiveEvent::Usage(LiveUsage {
                in_text: 100,
                out_text: 40,
                ..Default::default()
            })]
        );
        let (evs, _) = mapper.map_event(&json!({
            "event_type": "interaction.status_update",
            "usage": {"input_tokens": 150, "output_tokens": 65}
        }));
        assert_eq!(
            evs,
            vec![LiveEvent::Usage(LiveUsage {
                in_text: 50,
                out_text: 25,
                ..Default::default()
            })]
        );

        // Error redaction
        let (evs, _) = mapper.map_event(&json!({
            "event_type": "error",
            "error": {"code": "403", "message": "bad key SECRET_KEY_123"}
        }));
        assert_eq!(
            evs,
            vec![LiveEvent::Error("403: bad key [REDACTED]".to_string())]
        );

        // Reconnect signal
        let (evs, rec) =
            mapper.map_event(&json!({"event_type": "interaction.requires_reconnection"}));
        assert!(evs.is_empty());
        assert!(rec);
    }

    #[test]
    fn test_audio_voiced_and_resample() {
        let silence = vec![0u8; 4800];
        assert!(!voiced(&silence, 0.01));

        let mut loud = Vec::with_capacity(4800);
        for _ in 0..2400 {
            loud.extend_from_slice(&8000i16.to_le_bytes());
        }
        assert!(voiced(&loud, 0.01));

        // 24 kHz -> 16 kHz reduces sample count by 2/3
        let resampled = resample_pcm16(&loud, 24_000, 16_000);
        assert_eq!(resampled.len(), 1600 * 2);
    }

    #[test]
    fn test_diff_box_rgb() {
        let w = 320u32;
        let h = 180u32;
        let frame_a = vec![10u8; (w * h * 3) as usize];
        let mut frame_b = frame_a.clone();

        // Identical frames -> no diff
        let (frac, b) = diff_box_rgb(Some((&frame_a, w, h)), &frame_b, w, h, 24);
        assert_eq!(frac, 0.0);
        assert!(b.is_none());

        // Paint a small bright rectangle in top-left
        for y in 0..20 {
            for x in 0..20 {
                let idx = ((y * w + x) * 3) as usize;
                frame_b[idx] = 240;
                frame_b[idx + 1] = 240;
                frame_b[idx + 2] = 240;
            }
        }
        let (frac, b) = diff_box_rgb(Some((&frame_a, w, h)), &frame_b, w, h, 24);
        assert!(frac > 0.0 && frac < 0.05);
        assert!(b.is_some());
    }

    #[test]
    fn test_act_outcome_and_quoted_parens() {
        assert!(!act_failed("type \"busy\" (ok)"));
        assert!(!act_failed("click 10 20 (pointer done)"));
        assert!(act_failed(
            "click 10 20 (denied: risk 1.00 (not confirmed))"
        ));
        assert!(act_denied(
            "click 10 20 (denied: risk 1.00 (not confirmed))"
        ));
        assert!(act_denied("denied: blocked by policy"));
        // Quoted "(ok)" inside an element name must fail closed if no real trailing outcome group exists
        assert!(act_failed("denied: button \"Send (ok)\""));
        assert!(act_denied("denied: button \"Send (ok)\""));
    }

    #[test]
    fn test_is_stop_multilingual() {
        assert!(is_stop("Stop."));
        assert!(is_stop("Hey Freefall, stop please!"));
        assert!(is_stop("stop, stop"));
        assert!(is_stop("arrête"));
        assert!(is_stop("توقف"));
        assert!(is_stop("（停止）"));
        assert!(is_stop("(coughs) stop (2)"));
        assert!(!is_stop("stop the timer"));
        assert!(!is_stop("open Safari"));
    }

    #[test]
    fn test_transcript_echo_and_held_tail() {
        let mut echo = TranscriptEcho::default();
        echo.note("Should I delete the old invoices?", 10.0, true);

        // Full question echoed back -> Echo
        assert_eq!(
            echo.verdict("Should I delete the old invoices?", 11.0),
            EchoVerdict::Echo
        );

        // User answering with "Yes, ..." -> User
        let mut echo2 = TranscriptEcho::default();
        echo2.note("Should I delete the old invoices?", 10.0, true);
        assert_eq!(
            echo2.verdict("Yes, delete the old invoices", 11.0),
            EchoVerdict::User
        );

        // Question tail cut at the front while played -> Tail
        let mut echo3 = TranscriptEcho::default();
        echo3.note("Should I delete the old invoices?", 10.0, true);
        assert_eq!(
            echo3.verdict("delete the old invoices", 11.0),
            EchoVerdict::Tail
        );

        // Same tail when speak was off (played = false) -> User
        let mut echo4 = TranscriptEcho::default();
        echo4.note("Should I delete the old invoices?", 10.0, false);
        assert_eq!(
            echo4.verdict("delete the old invoices", 11.0),
            EchoVerdict::User
        );

        // Choice question ("or") answered by picking one side -> User
        let mut echo5 = TranscriptEcho::default();
        echo5.note(
            "Should I reply to Anna or to Ben about the meeting on Friday?",
            10.0,
            true,
        );
        assert_eq!(
            echo5.verdict("reply to Ben about the meeting on Friday", 11.0),
            EchoVerdict::User
        );

        // Stop word is never an echo
        assert_eq!(echo.verdict("stop", 11.0), EchoVerdict::User);
    }

    #[tokio::test]
    async fn test_barge_in_cancels_inflight_tool_and_drops_voice() {
        let clock = MockClock::new(10.0);
        let backend = MockBackend::new(true, false);
        let host = MockHost::new(200);
        let mut items = HashMap::new();
        items.insert(
            "Submit".to_string(),
            FoundElement {
                x: 100,
                y: 200,
                label: "Submit".to_string(),
                via: "ax".to_string(),
            },
        );
        let resolver = MockResolver::new(items, 150);
        let decider = Arc::new(MockDecider { prob: Some(0.9) });
        let cfg = LiveAgentConfig {
            speak: true,
            ..Default::default()
        };

        let agent = LiveAgent::new(
            host.clone(),
            backend.clone(),
            resolver,
            decider,
            clock.clone(),
            cfg,
        );

        // Agent is speaking (1 second of 24 kHz PCM16LE = 48000 bytes).
        agent
            .on_event(LiveEvent::AudioOut {
                audio: vec![1u8; 48_000],
            })
            .await;

        // Model invokes `act` concurrently while speaking.
        let mut args = Map::new();
        args.insert("lines".to_string(), json!(["click @\"Submit\""]));
        agent
            .on_event(LiveEvent::ToolCall {
                call_id: "call-1".to_string(),
                name: "act".to_string(),
                args,
            })
            .await;

        // Give the spawned tool task a moment to start resolving.
        tokio::time::sleep(Duration::from_millis(20)).await;

        // User starts speaking -> full-duplex barge-in!
        clock.advance(0.2);
        agent
            .on_event(LiveEvent::Activity {
                active: true,
                item_id: None,
            })
            .await;

        tokio::time::sleep(Duration::from_millis(40)).await;

        let replies = backend.tool_replies.lock().await;
        assert_eq!(replies.len(), 1);
        assert_eq!(replies[0].0, "call-1");
        assert_eq!(replies[0].2["ok"], false);
        assert_eq!(replies[0].2["error"], BARGED_IN);

        let events = host.events.lock().await;
        assert!(
            events.iter().any(|(k, v)| k == "live.activity"
                && v["who"] == "agent"
                && v["interrupted"] == true)
        );
    }

    #[tokio::test]
    async fn test_repeated_call_dedup_and_spoken_stop() {
        let clock = MockClock::new(1.0);
        let backend = MockBackend::new(true, false);
        let host = MockHost::new(0);
        let resolver = MockResolver::new(HashMap::new(), 0);
        let decider = Arc::new(MockDecider { prob: Some(0.8) });
        let agent = LiveAgent::new(
            host.clone(),
            backend.clone(),
            resolver,
            decider,
            clock.clone(),
            LiveAgentConfig::default(),
        );

        // First call executes `say`.
        let mut args = Map::new();
        args.insert("text".to_string(), json!("Hello!"));
        agent
            .on_event(LiveEvent::ToolCall {
                call_id: "dup-1".to_string(),
                name: "say".to_string(),
                args: args.clone(),
            })
            .await;
        tokio::time::sleep(Duration::from_millis(30)).await;

        // Duplicate delivery of `dup-1` replays cached result without re-emitting.
        agent
            .on_event(LiveEvent::ToolCall {
                call_id: "dup-1".to_string(),
                name: "say".to_string(),
                args,
            })
            .await;

        let (repeated, _, _, _, _) = agent.counters().await;
        assert_eq!(repeated, 1);
        assert_eq!(backend.tool_replies.lock().await.len(), 2);
        assert_eq!(
            host.events
                .lock()
                .await
                .iter()
                .filter(|(k, _)| k == "say")
                .count(),
            1
        );

        // Spoken stop on full-duplex refuses subsequent tool calls until next speech start.
        agent
            .on_event(LiveEvent::TranscriptIn {
                text: "Stop!".to_string(),
                final_turn: true,
                item_id: None,
                last_piece: None,
            })
            .await;
        assert_eq!(host.stop_calls.load(Ordering::SeqCst), 1);

        let mut args2 = Map::new();
        args2.insert("text".to_string(), json!("Should be refused"));
        agent
            .on_event(LiveEvent::ToolCall {
                call_id: "after-stop".to_string(),
                name: "say".to_string(),
                args: args2,
            })
            .await;
        let replies = backend.tool_replies.lock().await;
        assert_eq!(replies.last().unwrap().2["error"], HEARD_STOP);
    }

    #[tokio::test]
    async fn test_late_transcript_verdict_gating() {
        let clock = MockClock::new(20.0);
        let backend = MockBackend::new(false, true);
        let host = MockHost::new(0);
        let resolver = MockResolver::new(HashMap::new(), 0);
        let decider = Arc::new(MockDecider { prob: Some(0.95) });
        let cfg = LiveAgentConfig {
            speak: true,
            ..Default::default()
        };

        let agent = LiveAgent::new(
            host.clone(),
            backend.clone(),
            resolver,
            decider,
            clock.clone(),
            cfg,
        );

        // Agent recently played audio (within echo window).
        agent
            .on_event(LiveEvent::AudioOut {
                audio: vec![1u8; 24_000],
            })
            .await;

        // User speech starts with item_id "item-1".
        clock.advance(0.1);
        agent
            .on_event(LiveEvent::Activity {
                active: true,
                item_id: Some("item-1".to_string()),
            })
            .await;

        // Model immediately calls `say` before final transcript arrives -> held for verdict!
        let mut say_args = Map::new();
        say_args.insert("text".to_string(), json!("Working on it"));
        agent
            .on_event(LiveEvent::ToolCall {
                call_id: "late-1".to_string(),
                name: "say".to_string(),
                args: say_args,
            })
            .await;

        tokio::time::sleep(Duration::from_millis(30)).await;
        // Still waiting for final transcript verdict.
        assert!(backend.tool_replies.lock().await.is_empty());

        // Final transcript arrives with genuine user words -> verdict "judged" -> tool runs!
        clock.advance(0.2);
        agent
            .on_event(LiveEvent::TranscriptIn {
                text: "please check my inbox now".to_string(),
                final_turn: true,
                item_id: Some("item-1".to_string()),
                last_piece: None,
            })
            .await;

        tokio::time::sleep(Duration::from_millis(40)).await;
        let replies = backend.tool_replies.lock().await;
        assert_eq!(replies.len(), 1);
        assert_eq!(replies[0].0, "late-1");
        assert_eq!(replies[0].2["ok"], true);
        let (_, _, _, calls_held, calls_unheard) = agent.counters().await;
        assert_eq!(calls_held, 1);
        assert_eq!(calls_unheard, 0);
    }

    #[tokio::test]
    async fn test_act_raw_coord_guard_and_denial_cascade() {
        let clock = MockClock::new(5.0);
        let backend = MockBackend::new(false, false);
        let host = MockHost::new(40);
        let mut items = HashMap::new();
        items.insert(
            "Delete".to_string(),
            FoundElement {
                x: 300,
                y: 400,
                label: "Delete".to_string(),
                via: "ax".to_string(),
            },
        );
        let resolver = MockResolver::new(items, 0);
        let decider = Arc::new(MockDecider { prob: Some(0.9) });
        let agent = LiveAgent::new(
            host.clone(),
            backend.clone(),
            resolver,
            decider,
            clock.clone(),
            LiveAgentConfig::default(),
        );

        // Raw coordinates without prior find/resolve are rejected.
        let mut raw_args = Map::new();
        raw_args.insert("lines".to_string(), json!(["click 500 500"]));
        let res = agent.tool_act(&raw_args).await;
        assert_eq!(res["ok"], false);
        assert!(
            res["error"]
                .as_str()
                .unwrap()
                .contains("not raw coordinates")
        );

        // Batch exceeding ACT_LINE_LIMIT is rejected before anything runs.
        let mut big_args = Map::new();
        big_args.insert(
            "lines".to_string(),
            json!(vec!["wait 10"; ACT_LINE_LIMIT + 1]),
        );
        let res = agent.tool_act(&big_args).await;
        assert_eq!(res["ok"], false);
        assert!(res["error"].as_str().unwrap().contains("No lines ran"));

        // Two concurrent `act` calls: first is denied, second queued behind act_lock gets QUEUED_AFTER_DENY.
        host.push_act_response(vec!["click 300 400 (denied: user said no)".to_string()])
            .await;
        let a1 = Arc::clone(&agent);
        let a2 = Arc::clone(&agent);
        let mut act_args = Map::new();
        act_args.insert("lines".to_string(), json!(["click @\"Delete\""]));
        let args_c1 = act_args.clone();
        let args_c2 = act_args;

        let t1 = tokio::spawn(async move { a1.tool_act(&args_c1).await });
        tokio::time::sleep(Duration::from_millis(10)).await;
        let t2 = tokio::spawn(async move { a2.tool_act(&args_c2).await });

        let r1 = t1.await.unwrap();
        let r2 = t2.await.unwrap();
        assert_eq!(r1["ok"], false);
        assert!(act_denied(r1["error"].as_str().unwrap()));
        assert_eq!(r2["ok"], false);
        assert_eq!(r2["error"], QUEUED_AFTER_DENY);
    }

    #[tokio::test]
    async fn test_frame_gap_pacing_and_audio_overrun() {
        let clock = MockClock::new(100.0);
        let backend = MockBackend::new(false, false);
        let host = MockHost::new(0);
        let resolver = MockResolver::new(HashMap::new(), 0);
        let decider = Arc::new(MockDecider { prob: Some(0.5) });
        let agent = LiveAgent::new(
            host,
            backend,
            resolver,
            decider,
            clock.clone(),
            LiveAgentConfig::default(),
        );

        // Idle -> idle_gap_s (3.0)
        assert!((agent.frame_gap().await - 3.0).abs() < 1e-6);

        // Recent voice -> fast (1 / max_fps = 1.0)
        agent.state.lock().await.last_voice_t = 99.5;
        assert!((agent.frame_gap().await - 1.0).abs() < 1e-6);

        // Recent act -> burst (1 / burst_fps = 0.5)
        agent.state.lock().await.last_act_t = Some(99.5);
        assert!((agent.frame_gap().await - 0.5).abs() < 1e-6);

        // Audio overrun counter when queue is full
        for _ in 0..(AUDIO_QUEUE_CAPACITY + 5) {
            agent.feed_audio(vec![0u8; 4]).await;
        }
        assert_eq!(agent.metrics().await.dropped_audio_chunks, 5);
    }
}
