//! Google Gemini Computer Use provider (`streamGenerateContent` SSE over `reqwest`).
//!
//! Clean-room pure-Rust port of Freefall's `gemini_computer_use.py` protocol:
//! - Calls a Gemini computer-use model (default `gemini-3.5-flash-lite`) with the native
//!   `computerUse` tool enabled for `ENVIRONMENT_DESKTOP`.
//! - Maps normalized `0..=999` grid coordinates and scroll magnitudes into screenshot pixel space.
//! - Translates Gemini Computer Use `functionCall` actions (and X11/Playwright/W3C key aliases)
//!   into Freefall line commands, converting unknown/unsupported actions and blocked/unconfirmed
//!   safety decisions into `say "..."` lines so nothing is silently dropped.
//! - Supports multimodal screenshot turn construction, safety-acknowledgement `functionResponse`
//!   turns, incremental SSE JSON framing, thinking-rejection single-shot retry, and cancellation.

use std::time::{Duration, Instant};

use base64::Engine;
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use thiserror::Error;
use tokio::sync::watch;

use crate::ProviderError;
use crate::router::redact_provider_text;

/// Default Gemini Computer Use model identifier.
pub const DEFAULT_MODEL: &str = "gemini-3.5-flash-lite";
/// Default Gemini Generative Language REST base URL.
pub const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
/// Default `computerUse.environment` value for desktop automation.
pub const DEFAULT_ENVIRONMENT: &str = "ENVIRONMENT_DESKTOP";
/// Normalized coordinate grid resolution (`0..=999`).
pub const GRID_SIZE: u32 = 1000;
/// Default scroll magnitude on the `0..=999` grid when omitted by the model.
pub const DEFAULT_SCROLL_MAGNITUDE: f64 = 300.0;
/// Maximum characters per emitted `type "..."` command line.
pub const MAX_TYPE_CHARS: usize = 2_000;
/// Maximum wait duration in milliseconds per emitted `wait <ms>` line.
pub const MAX_WAIT_MS: u64 = 10_000;
/// Extra output token headroom when thinking may consume output tokens.
pub const THINKING_HEADROOM: u32 = 2048;
/// Upper cap applied when adding thinking headroom to `maxOutputTokens`.
pub const MAX_OUTPUT_CAP: u32 = 32768;
/// Maximum length (in chars) of scrubbed provider error messages.
pub const ERROR_TEXT_LIMIT: usize = 400;
/// Coordinate space emitted by this provider (pre-denormalized screenshot pixels).
pub const COORDINATE_SPACE: &str = "pixels";

const GENERIC_INVALID_ARGUMENT: &str = "request contains an invalid argument";
const DEFAULT_USER_AGENT: &str = "skystrike-freefall/0.4";
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(60);

/// Errors produced by the Gemini Computer Use coordinate mapper, SSE parser, or HTTP transport.
#[derive(Debug, Error)]
pub enum CuaError {
    #[error("no Gemini API key (set GEMINI_API_KEY)")]
    MissingApiKey,
    #[error("screenshot/axis dimension must be positive, got {size}")]
    InvalidDimension { size: i64 },
    #[error("invalid coordinate: {value}")]
    InvalidCoordinate { value: String },
    #[error("invalid scroll magnitude: {value}")]
    InvalidScrollMagnitude { value: String },
    #[error("HTTP {status} from {host}: {message}")]
    HttpStatus {
        status: u16,
        host: String,
        message: String,
        retry_after_secs: Option<f64>,
    },
    #[error("Gemini Computer Use error: {message}")]
    StreamError { message: String },
    #[error("{host} sent no stream events (reply type {content_type})")]
    EmptyStream { host: String, content_type: String },
    #[error("Gemini Computer Use transport error: {0}")]
    Transport(String),
    #[error("Gemini Computer Use stream cancelled")]
    Cancelled,
}

impl From<CuaError> for ProviderError {
    fn from(err: CuaError) -> Self {
        match err {
            CuaError::MissingApiKey
            | CuaError::InvalidDimension { .. }
            | CuaError::InvalidCoordinate { .. }
            | CuaError::InvalidScrollMagnitude { .. } => ProviderError::Config(err.to_string()),
            other => ProviderError::Transport(other.to_string()),
        }
    }
}

/// A chat message passed into `build_payload`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CuaMessage {
    pub role: String,
    pub content: String,
}

impl CuaMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }
}

/// An encoded screenshot frame attached to a Gemini Computer Use turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CuaFrame {
    pub mime: String,
    pub bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

impl CuaFrame {
    pub fn new(mime: impl Into<String>, bytes: Vec<u8>, width: u32, height: u32) -> Self {
        Self {
            mime: mime.into(),
            bytes,
            width,
            height,
        }
    }

    /// Base64-encode the frame payload for Gemini `inlineData`.
    pub fn to_base64(&self) -> String {
        base64::engine::general_purpose::STANDARD.encode(&self.bytes)
    }
}

/// Custom function declaration attached alongside the native `computerUse` tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CuaToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Option<Value>,
}

/// Gemini thinking configuration for `generationConfig.thinkingConfig`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThinkingConfig {
    /// `{"thinkingLevel": "<level>"}` (Gemini 3.x/4.x).
    Level(String),
    /// `{"thinkingBudget": <n>}` (Gemini 2.x Flash).
    Budget(u32),
}

impl ThinkingConfig {
    pub fn to_json(&self) -> Value {
        match self {
            Self::Level(level) => json!({ "thinkingLevel": level }),
            Self::Budget(budget) => json!({ "thinkingBudget": budget }),
        }
    }

    pub fn level(&self) -> Option<&str> {
        match self {
            Self::Level(level) => Some(level.as_str()),
            Self::Budget(_) => None,
        }
    }
}

/// Safety decision embedded in a Gemini Computer Use `functionCall.args.safety_decision`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafetyDecision {
    Allowed,
    RequireConfirmation { explanation: Option<String> },
    Blocked { explanation: Option<String> },
}

impl SafetyDecision {
    /// Parse `args["safety_decision"]` if present and recognized.
    pub fn from_args(args: &Map<String, Value>) -> Option<Self> {
        let obj = args.get("safety_decision")?.as_object()?;
        let decision = obj
            .get("decision")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim();

        let extract_explanation = || {
            obj.get("explanation").and_then(|v| match v {
                Value::String(s) => {
                    let trimmed = s.trim();
                    (!trimmed.is_empty()).then(|| trimmed.to_string())
                }
                Value::Null => None,
                other => {
                    let s = other.to_string();
                    (!s.is_empty()).then_some(s)
                }
            })
        };

        if decision.eq_ignore_ascii_case("blocked") {
            Some(Self::Blocked {
                explanation: extract_explanation(),
            })
        } else if decision.eq_ignore_ascii_case("require_confirmation") {
            Some(Self::RequireConfirmation {
                explanation: extract_explanation(),
            })
        } else if decision.eq_ignore_ascii_case("allowed")
            || decision.eq_ignore_ascii_case("allow")
            || decision.eq_ignore_ascii_case("regular")
        {
            Some(Self::Allowed)
        } else {
            None
        }
    }
}

/// Wall-clock timing and token usage metrics for a single streamed request.
#[derive(Debug, Clone)]
pub struct StreamTiming {
    pub request_start: Instant,
    pub headers_at: Option<Instant>,
    pub first_token_at: Option<Instant>,
    pub done_at: Option<Instant>,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub truncated: bool,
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
            input_tokens: None,
            output_tokens: None,
            truncated: false,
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

    pub fn time_to_headers(&self) -> Option<Duration> {
        self.headers_at
            .map(|t| t.saturating_duration_since(self.request_start))
    }

    pub fn time_to_first_token(&self) -> Option<Duration> {
        self.first_token_at
            .map(|t| t.saturating_duration_since(self.request_start))
    }

    pub fn total_duration(&self) -> Option<Duration> {
        self.done_at
            .map(|t| t.saturating_duration_since(self.request_start))
    }
}

/// Options controlling `build_payload`.
#[derive(Debug, Clone)]
pub struct PayloadOptions {
    pub tools: Vec<CuaToolSpec>,
    pub max_tokens: u32,
    pub environment: String,
    pub excluded_predefined_functions: Vec<String>,
    pub enable_prompt_injection_detection: Option<bool>,
    pub thinking_level: Option<String>,
}

impl Default for PayloadOptions {
    fn default() -> Self {
        Self {
            tools: Vec::new(),
            max_tokens: 800,
            environment: DEFAULT_ENVIRONMENT.to_string(),
            excluded_predefined_functions: Vec::new(),
            enable_prompt_injection_detection: None,
            thinking_level: None,
        }
    }
}

/// Encode text as a double-quoted single-line argument for Freefall's line command grammar.
pub fn quote_arg(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                out.push_str("\\n");
            }
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

/// Format a status/error/prose message as a single-line `say "..."` command.
pub fn format_say(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 6);
    out.push_str("say \"");
    let mut any_word = false;
    for word in text.split_whitespace() {
        if any_word {
            out.push(' ');
        }
        any_word = true;
        for ch in word.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' | '\r' => out.push_str("\\n"),
                '\t' => out.push_str("\\t"),
                other => out.push(other),
            }
        }
    }
    if !any_word {
        out.push_str("action noted");
    }
    out.push('"');
    out
}

/// Map a normalized `0..=999` coordinate to `[0, size - 1]` screenshot pixels.
pub fn denormalize_coord(value: f64, size: u32) -> Result<u32, CuaError> {
    if size == 0 {
        return Err(CuaError::InvalidDimension { size: 0 });
    }
    if !value.is_finite() {
        return Err(CuaError::InvalidCoordinate {
            value: value.to_string(),
        });
    }
    let clamped = value.clamp(0.0, (GRID_SIZE - 1) as f64);
    let px = ((clamped / GRID_SIZE as f64) * size as f64).floor() as u32;
    Ok(px.min(size - 1))
}

/// Map a normalized `(x, y)` pair on the `0..=999` grid to screenshot pixels.
pub fn denormalize_point(x: f64, y: f64, width: u32, height: u32) -> Result<(u32, u32), CuaError> {
    Ok((denormalize_coord(x, width)?, denormalize_coord(y, height)?))
}

/// Map a `0..=999` scroll magnitude into positive screenshot pixels (`>= 1`).
pub fn denormalize_magnitude(magnitude: f64, axis_size: u32) -> Result<u32, CuaError> {
    if axis_size == 0 {
        return Err(CuaError::InvalidDimension { size: 0 });
    }
    if !magnitude.is_finite() {
        return Err(CuaError::InvalidScrollMagnitude {
            value: magnitude.to_string(),
        });
    }
    let clamped = magnitude.abs().clamp(0.0, GRID_SIZE as f64);
    let px = ((clamped / GRID_SIZE as f64) * axis_size as f64).round() as u32;
    Ok(px.max(1))
}

/// Extra key aliases emitted by Gemini Computer Use (X11 / Playwright / W3C names)
/// mapped into canonical Freefall key names.
fn gemini_key_alias(token: &str) -> Option<&'static str> {
    match token {
        "control_l" | "ctrl_l" => Some("control"),
        "control_r" | "ctrl_r" => Some("rightcontrol"),
        "shift_l" => Some("shift"),
        "shift_r" => Some("rightshift"),
        "alt_l" | "option_l" => Some("option"),
        "alt_r" | "option_r" => Some("rightoption"),
        "super_l" | "meta_l" | "command_l" => Some("cmd"),
        "super_r" | "meta_r" | "command_r" => Some("rightcmd"),
        "caps_lock" => Some("capslock"),
        "arrow_left" => Some("left"),
        "arrow_right" => Some("right"),
        "arrow_up" => Some("up"),
        "arrow_down" => Some("down"),
        "kp_enter" | "linefeed" => Some("return"),
        "prior" => Some("pageup"),
        "next" => Some("pagedown"),
        "bracketleft" => Some("["),
        "bracketright" => Some("]"),
        "apostrophe" => Some("'"),
        "grave" => Some("`"),
        "audio_raise_volume" => Some("volumeup"),
        "audio_lower_volume" => Some("volumedown"),
        "audio_mute" => Some("mute"),
        _ => None,
    }
}

/// Core Freefall key aliases from `act/keys.py`.
fn base_key_alias(token: &str) -> Option<&'static str> {
    match token {
        "command" | "meta" | "super" | "win" | "⌘" => Some("cmd"),
        "rightwin" => Some("rightcmd"),
        "rightalt" => Some("rightoption"),
        "rightctrl" => Some("rightcontrol"),
        "alt" | "opt" | "⌥" => Some("option"),
        "ctrl" | "ctl" | "⌃" => Some("control"),
        "⇧" => Some("shift"),
        "enter" | "ret" | "↩" => Some("return"),
        "esc" => Some("escape"),
        "backspace" | "bksp" => Some("delete"),
        "del" => Some("forwarddelete"),
        "pgup" | "page_up" => Some("pageup"),
        "pgdn" | "page_down" => Some("pagedown"),
        "arrowleft" => Some("left"),
        "arrowright" => Some("right"),
        "arrowup" => Some("up"),
        "arrowdown" => Some("down"),
        "spacebar" => Some("space"),
        "minus" => Some("-"),
        "equal" | "equals" => Some("="),
        "comma" => Some(","),
        "period" => Some("."),
        "slash" => Some("/"),
        "backslash" => Some("\\"),
        "semicolon" => Some(";"),
        "quote" => Some("'"),
        "backtick" | "grave" => Some("`"),
        "plus" => Some("+"),
        _ => None,
    }
}

/// Returns `true` if `token` is a canonical Freefall key name (`KEY_CODES`).
fn is_canonical_key(token: &str) -> bool {
    if token.len() == 1 {
        let b = token.as_bytes()[0];
        return b.is_ascii_lowercase()
            || b.is_ascii_digit()
            || matches!(
                b,
                b'=' | b'+' | b'-' | b']' | b'[' | b'\'' | b';' | b'\\' | b',' | b'/' | b'.' | b'`'
            );
    }
    matches!(
        token,
        "return"
            | "tab"
            | "space"
            | "delete"
            | "escape"
            | "forwarddelete"
            | "home"
            | "end"
            | "pageup"
            | "pagedown"
            | "left"
            | "right"
            | "down"
            | "up"
            | "help"
            | "capslock"
            | "f1"
            | "f2"
            | "f3"
            | "f4"
            | "f5"
            | "f6"
            | "f7"
            | "f8"
            | "f9"
            | "f10"
            | "f11"
            | "f12"
            | "volumeup"
            | "volumedown"
            | "mute"
            | "cmd"
            | "shift"
            | "option"
            | "control"
            | "fn"
            | "rightcmd"
            | "rightshift"
            | "rightoption"
            | "rightcontrol"
    )
}

fn normalize_base_key_for_platform(k: &str, is_windows: bool) -> Option<&str> {
    if k.is_empty() {
        return None;
    }
    if k.len() == 1 && is_canonical_key(k) {
        return Some(k);
    }
    if is_windows && k == "delete" {
        return Some("forwarddelete");
    }
    let mapped = base_key_alias(k).unwrap_or(k);
    if is_canonical_key(mapped) {
        Some(mapped)
    } else {
        None
    }
}

/// Normalize a Gemini Computer Use key name into a canonical Freefall key name for the current OS.
pub fn normalize_gemini_key(raw: &str) -> Option<String> {
    normalize_gemini_key_for_platform(raw, cfg!(windows))
}

/// Platform-parameterized variant of [`normalize_gemini_key`] (useful for deterministic tests).
pub fn normalize_gemini_key_for_platform(raw: &str, is_windows: bool) -> Option<String> {
    if raw == " " {
        return Some("space".to_string());
    }
    let token = raw.trim().to_lowercase();
    if token.is_empty() {
        return None;
    }
    if token == "delete" {
        // X11 / Playwright `Delete` is forward delete; macOS Backspace is `BackSpace`.
        return Some("forwarddelete".to_string());
    }
    let aliased = gemini_key_alias(&token).unwrap_or(token.as_str());
    let key = normalize_base_key_for_platform(aliased, is_windows)?;
    // On Windows, emit `"backspace"` instead of `"delete"` so the line parser normalizes it cleanly.
    if is_windows && key == "delete" {
        Some("backspace".to_string())
    } else {
        Some(key.to_string())
    }
}

fn json_finite_f64(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => n.as_f64().filter(|v| v.is_finite()),
        _ => None,
    }
}

fn json_truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|v| v != 0.0 && !v.is_nan()),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

fn extract_xy(
    args: &Map<String, Value>,
    width: u32,
    height: u32,
    x_key: &str,
    y_key: &str,
) -> Option<(u32, u32)> {
    let x = json_finite_f64(args.get(x_key)?)?;
    let y = json_finite_f64(args.get(y_key)?)?;
    denormalize_point(x, y, width, height).ok()
}

fn unsupported_say(name: &str, args: &Map<String, Value>, detail: &str) -> String {
    let mut bits = vec![format!("Unsupported Gemini action {name}")];
    if !detail.is_empty() {
        bits.push(detail.to_string());
    }
    if let Some(intent) = args.get("intent").and_then(Value::as_str) {
        let trimmed = intent.trim();
        if !trimmed.is_empty() {
            bits.push(format!("intent: {trimmed}"));
        }
    }
    format_say(&bits.join("; "))
}

/// Convert one Gemini Computer Use `functionCall` into Freefall command lines.
///
/// Unknown/unsupported actions and blocked/unconfirmed safety decisions become `say "..."`
/// lines and are never silently dropped.
pub fn action_to_lines(
    name: &str,
    args: Option<&Value>,
    width: u32,
    height: u32,
    require_confirmation_blocks: bool,
) -> Vec<String> {
    action_to_lines_for_platform(
        name,
        args,
        width,
        height,
        require_confirmation_blocks,
        cfg!(windows),
    )
}

/// Platform-parameterized variant of [`action_to_lines`].
pub fn action_to_lines_for_platform(
    name: &str,
    args: Option<&Value>,
    width: u32,
    height: u32,
    require_confirmation_blocks: bool,
    is_windows: bool,
) -> Vec<String> {
    let action = name.trim().to_ascii_lowercase();
    let empty_map = Map::new();
    let data = args.and_then(Value::as_object).unwrap_or(&empty_map);

    // Honor Gemini Computer Use safety decisions before emitting any action.
    if let Some(safety) = SafetyDecision::from_args(data) {
        match safety {
            SafetyDecision::Blocked { explanation } => {
                let msg = match explanation {
                    Some(exp) => format!("Blocked action {action}: {exp}"),
                    None => format!("Blocked action {action}"),
                };
                return vec![format_say(&msg)];
            }
            SafetyDecision::RequireConfirmation { explanation } if require_confirmation_blocks => {
                let msg = match explanation {
                    Some(exp) => format!("Confirmation required for {action}: {exp}"),
                    None => format!("Confirmation required for {action}"),
                };
                return vec![format_say(&msg)];
            }
            SafetyDecision::Allowed | SafetyDecision::RequireConfirmation { .. } => {}
        }
    }

    match action.as_str() {
        "click" | "click_at" => match extract_xy(data, width, height, "x", "y") {
            Some((x, y)) => vec![format!("click {x} {y}")],
            None => vec![unsupported_say(&action, data, "missing or invalid x/y")],
        },
        "double_click" => match extract_xy(data, width, height, "x", "y") {
            Some((x, y)) => vec![format!("double {x} {y}")],
            None => vec![unsupported_say(&action, data, "missing or invalid x/y")],
        },
        "triple_click" => match extract_xy(data, width, height, "x", "y") {
            Some((x, y)) => vec![format!("click {x} {y} left x3")],
            None => vec![unsupported_say(&action, data, "missing or invalid x/y")],
        },
        "right_click" => match extract_xy(data, width, height, "x", "y") {
            Some((x, y)) => vec![format!("click {x} {y} right")],
            None => vec![unsupported_say(&action, data, "missing or invalid x/y")],
        },
        "middle_click" => match extract_xy(data, width, height, "x", "y") {
            Some((x, y)) => vec![format!("click {x} {y} middle")],
            None => vec![unsupported_say(&action, data, "missing or invalid x/y")],
        },
        "move" | "hover_at" => match extract_xy(data, width, height, "x", "y") {
            Some((x, y)) => vec![format!("move {x} {y}")],
            None => vec![unsupported_say(&action, data, "missing or invalid x/y")],
        },
        "drag_and_drop" => {
            let start = extract_xy(data, width, height, "start_x", "start_y")
                .or_else(|| extract_xy(data, width, height, "x", "y"));
            let end = extract_xy(data, width, height, "end_x", "end_y")
                .or_else(|| extract_xy(data, width, height, "destination_x", "destination_y"));
            match (start, end) {
                (Some((sx, sy)), Some((ex, ey))) => vec![format!("drag {sx} {sy} {ex} {ey}")],
                _ => vec![unsupported_say(
                    &action,
                    data,
                    "missing or invalid drag coordinates",
                )],
            }
        }
        "scroll" | "scroll_at" | "scroll_document" => {
            let center = match denormalize_point(500.0, 500.0, width, height) {
                Ok(pt) => pt,
                Err(err) => return vec![unsupported_say(&action, data, &err.to_string())],
            };
            let pt = if action == "scroll_document"
                && !data.contains_key("x")
                && !data.contains_key("y")
            {
                center
            } else {
                extract_xy(data, width, height, "x", "y").unwrap_or(center)
            };

            let direction = data
                .get("direction")
                .and_then(Value::as_str)
                .unwrap_or("down")
                .trim();
            let raw_mag = match data
                .get("magnitude_in_pixels")
                .or_else(|| data.get("magnitude"))
            {
                Some(v) => match json_finite_f64(v) {
                    Some(n) => n,
                    None => {
                        return vec![unsupported_say(
                            &action,
                            data,
                            &format!("invalid scroll magnitude: {v}"),
                        )];
                    }
                },
                None => DEFAULT_SCROLL_MAGNITUDE,
            };

            let delta: Result<(i64, i64), CuaError> = if direction.eq_ignore_ascii_case("down") {
                denormalize_magnitude(raw_mag, height).map(|m| (0, m as i64))
            } else if direction.eq_ignore_ascii_case("up") {
                denormalize_magnitude(raw_mag, height).map(|m| (0, -(m as i64)))
            } else if direction.eq_ignore_ascii_case("right") {
                denormalize_magnitude(raw_mag, width).map(|m| (m as i64, 0))
            } else if direction.eq_ignore_ascii_case("left") {
                denormalize_magnitude(raw_mag, width).map(|m| (-(m as i64), 0))
            } else {
                let lower_dir = direction.to_ascii_lowercase();
                return vec![unsupported_say(
                    &action,
                    data,
                    &format!("unknown scroll direction '{lower_dir}'"),
                )];
            };

            match delta {
                Ok((dx, dy)) => vec![format!("scroll {} {} {} {}", pt.0, pt.1, dx, dy)],
                Err(err) => vec![unsupported_say(&action, data, &err.to_string())],
            }
        }
        "type" | "type_text_at" => {
            let mut lines = Vec::new();
            if data.contains_key("x") && data.contains_key("y") {
                match extract_xy(data, width, height, "x", "y") {
                    Some((x, y)) => lines.push(format!("click {x} {y}")),
                    None => {
                        return vec![unsupported_say(&action, data, "invalid x/y for type")];
                    }
                }
            }
            if json_truthy(data.get("clear_before_typing")) {
                lines.push(if is_windows {
                    "press ctrl+a".to_string()
                } else {
                    "press cmd+a".to_string()
                });
                lines.push("press delete".to_string());
            }
            if let Some(text) = data.get("text").and_then(Value::as_str)
                && !text.is_empty()
            {
                let mut rest = text;
                while !rest.is_empty() {
                    let split_at = if rest.len() <= MAX_TYPE_CHARS {
                        rest.len()
                    } else {
                        rest.char_indices()
                            .nth(MAX_TYPE_CHARS)
                            .map_or(rest.len(), |(idx, _)| idx)
                    };
                    let chunk = &rest[..split_at];
                    rest = &rest[split_at..];
                    lines.push(format!("type {}", quote_arg(chunk)));
                }
            }
            if json_truthy(data.get("press_enter")) {
                lines.push("press return".to_string());
            }
            if lines.is_empty() {
                vec![unsupported_say(&action, data, "empty type text")]
            } else {
                lines
            }
        }
        "press_key" => {
            let raw = data.get("key");
            let norm = raw
                .and_then(Value::as_str)
                .and_then(|k| normalize_gemini_key_for_platform(k, is_windows));
            match norm {
                Some(k) => vec![format!("press {k}")],
                None => vec![unsupported_say(
                    &action,
                    data,
                    &format!("unknown key {:?}", raw),
                )],
            }
        }
        "hotkey" | "key_combination" => {
            let raw_keys = data.get("keys");
            let parts: Vec<String> = match raw_keys {
                Some(Value::String(s)) => s
                    .split('+')
                    .filter(|p| !p.is_empty())
                    .map(ToString::to_string)
                    .collect(),
                Some(Value::Array(arr)) => arr
                    .iter()
                    .map(|v| match v {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    })
                    .collect(),
                _ => Vec::new(),
            };
            if parts.is_empty() {
                return vec![unsupported_say(&action, data, "missing keys")];
            }
            let mut normalized = Vec::with_capacity(parts.len());
            for p in &parts {
                match normalize_gemini_key_for_platform(p, is_windows) {
                    Some(k) => normalized.push(k),
                    None => {
                        return vec![unsupported_say(
                            &action,
                            data,
                            &format!("unknown key {p:?} in {raw_keys:?}"),
                        )];
                    }
                }
            }
            vec![format!("press {}", normalized.join("+"))]
        }
        "key_down" => {
            let raw = data.get("key");
            let norm = raw
                .and_then(Value::as_str)
                .and_then(|k| normalize_gemini_key_for_platform(k, is_windows));
            match norm {
                Some(k) => vec![format!("hold {k}")],
                None => vec![unsupported_say(
                    &action,
                    data,
                    &format!("unknown key {:?}", raw),
                )],
            }
        }
        "key_up" => {
            let raw = data.get("key");
            let norm = raw
                .and_then(Value::as_str)
                .and_then(|k| normalize_gemini_key_for_platform(k, is_windows));
            match norm {
                Some(k) => vec![format!("release {k}")],
                None => vec![unsupported_say(
                    &action,
                    data,
                    &format!("unknown key {:?}", raw),
                )],
            }
        }
        "wait" | "wait_5_seconds" => {
            let raw_sec = if action == "wait_5_seconds" {
                Some(5.0)
            } else {
                match data.get("seconds") {
                    Some(v) => json_finite_f64(v),
                    None => Some(1.0),
                }
            };
            let Some(sec) = raw_sec else {
                return vec![unsupported_say(
                    &action,
                    data,
                    &format!("invalid seconds {:?}", data.get("seconds")),
                )];
            };
            let ms = (sec * 1000.0).round().clamp(0.0, MAX_WAIT_MS as f64) as u64;
            vec![format!("wait {ms}")]
        }
        "mouse_down" | "mouse_up" => {
            let raw_button = data
                .get("button")
                .and_then(Value::as_str)
                .unwrap_or("left")
                .trim();
            let button = if raw_button.eq_ignore_ascii_case("right") {
                "right"
            } else if raw_button.eq_ignore_ascii_case("middle") {
                "middle"
            } else {
                "left"
            };
            let mut lines = Vec::new();
            if data.contains_key("x") || data.contains_key("y") {
                match extract_xy(data, width, height, "x", "y") {
                    Some((x, y)) => lines.push(format!("move {x} {y}")),
                    None => return vec![unsupported_say(&action, data, "invalid x/y")],
                }
            }
            if action == "mouse_down" {
                lines.push(format!("hold mouse {button}"));
            } else {
                lines.push("release mouse".to_string());
            }
            lines
        }
        _ => {
            let mut detail_parts = Vec::new();
            if action == "long_press" {
                if let Some((x, y)) = extract_xy(data, width, height, "x", "y") {
                    detail_parts.push(format!("at ({x}, {y})"));
                }
            } else if action == "navigate" {
                if let Some(url) = data.get("url").and_then(Value::as_str) {
                    detail_parts.push(format!("url={url}"));
                }
            } else if action == "open_app"
                && let Some(app) = data.get("app_name").and_then(Value::as_str)
            {
                detail_parts.push(format!("app={app}"));
            }
            let display_name = if action.is_empty() {
                "unknown"
            } else {
                action.as_str()
            };
            vec![unsupported_say(
                display_name,
                data,
                &detail_parts.join(", "),
            )]
        }
    }
}

/// Parse `gemini-<major>(.<minor>)?` version numbers from a model identifier.
fn parse_gemini_version(model: &str) -> (u32, u32) {
    let bytes = model.as_bytes();
    let needle = b"gemini-";
    if let Some(pos) = bytes.windows(needle.len()).position(|w| w == needle) {
        let rest = &model[pos + needle.len()..];
        let major_end = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
        if major_end > 0
            && let Ok(major) = rest[..major_end].parse::<u32>()
        {
            let after_major = &rest[major_end..];
            if let Some(after_dot) = after_major.strip_prefix('.') {
                let minor_end = after_dot.bytes().take_while(|b| b.is_ascii_digit()).count();
                if minor_end > 0
                    && let Ok(minor) = after_dot[..minor_end].parse::<u32>()
                {
                    return (major, minor);
                }
            }
            return (major, 0);
        }
    }
    (2, 0)
}

/// Lowest-latency thinking setting for a Gemini control loop.
///
/// - Gemini 4.x (except `live`/`image`/`tts`/`embedding`/`decision`): `thinkingLevel: low`
/// - Non-flash Gemini 2.x/3.x: `None` (model default)
/// - Gemini 2.x Flash: `thinkingBudget: 0`
/// - Gemini 3.8+ Flash: `thinkingLevel: low`
/// - Gemini 3.0..3.7 Flash: `thinkingLevel: minimal`
pub fn default_thinking(model: &str) -> Option<ThinkingConfig> {
    let (major, minor) = parse_gemini_version(model);
    if major >= 4 {
        if ["live", "image", "tts", "embedding", "decision"]
            .iter()
            .any(|tag| model.contains(tag))
        {
            return None;
        }
        return Some(ThinkingConfig::Level("low".to_string()));
    }
    if !model.contains("flash") {
        return None;
    }
    if major < 3 {
        return Some(ThinkingConfig::Budget(0));
    }
    if major == 3 && minor >= 8 {
        return Some(ThinkingConfig::Level("low".to_string()));
    }
    Some(ThinkingConfig::Level("minimal".to_string()))
}

/// Compute `maxOutputTokens` for a turn of `max_tokens` visible tokens.
///
/// Gemini counts thinking tokens against `maxOutputTokens`. No headroom is added when
/// thinking is off (`thinkingBudget: 0`) or `minimal`; otherwise [`THINKING_HEADROOM`]
/// tokens are added, capped at [`MAX_OUTPUT_CAP`].
pub fn output_budget(max_tokens: u32, thinking: Option<&ThinkingConfig>) -> u32 {
    if let Some(cfg) = thinking {
        match cfg {
            ThinkingConfig::Budget(0) => return max_tokens,
            ThinkingConfig::Level(l) if l == "minimal" => return max_tokens,
            _ => {}
        }
    }
    max_tokens.max(
        max_tokens
            .saturating_add(THINKING_HEADROOM)
            .min(MAX_OUTPUT_CAP),
    )
}

/// Format an in-stream Gemini `"error"` object as `STATUS: message`, scrubbed of secrets
/// and truncated to [`ERROR_TEXT_LIMIT`] characters.
pub fn stream_error_text(err: &Value) -> String {
    let raw = match err.as_object() {
        Some(obj) => {
            let status = obj
                .get("status")
                .or_else(|| obj.get("code"))
                .map(|v| match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .filter(|s| !s.is_empty())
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
        }
        None => match err {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        },
    };
    truncate_chars(&redact_provider_text(&raw), ERROR_TEXT_LIMIT)
}

/// Returns `true` when an error message represents an HTTP 400 rejecting the thinking config.
pub fn is_thinking_rejection_text(text: &str) -> bool {
    if !text.contains("HTTP 400") {
        return false;
    }
    let mut slice = text.trim_end();
    // Strip trailing "(code)" suffix if present.
    if slice.ends_with(')')
        && let Some(open) = slice.rfind('(')
    {
        let inside = &slice[open + 1..slice.len() - 1];
        if !inside.contains('(') && !inside.contains(')') {
            slice = slice[..open].trim_end();
        }
    }
    let lower = slice.to_ascii_lowercase();
    lower.contains("think")
        || lower
            .trim_end_matches('.')
            .ends_with(GENERIC_INVALID_ARGUMENT)
}

/// Returns `true` when `err` is an HTTP 400 rejection of the thinking setting.
pub fn is_thinking_rejection(err: &CuaError) -> bool {
    match err {
        CuaError::HttpStatus { status: 400, .. } => is_thinking_rejection_text(&err.to_string()),
        _ => false,
    }
}

/// Remove `generationConfig.thinkingConfig` from `payload` for a single retry after HTTP 400.
/// Returns `true` if `thinkingConfig` was present and removed.
pub fn drop_thinking_for_retry(payload: &mut Value, err: &CuaError) -> bool {
    if !matches!(err, CuaError::HttpStatus { status: 400, .. }) {
        return false;
    }
    payload
        .get_mut("generationConfig")
        .and_then(Value::as_object_mut)
        .and_then(|gen_cfg| gen_cfg.remove("thinkingConfig"))
        .is_some()
}

/// Build a single `user` screenshot turn with an inline image and optional prompt text.
pub fn build_screenshot_turn(frame: &CuaFrame, prompt: Option<&str>) -> Value {
    let mut parts = vec![json!({
        "inlineData": {
            "mimeType": frame.mime,
            "data": frame.to_base64(),
        }
    })];
    if let Some(text) = prompt
        && !text.is_empty()
    {
        parts.push(json!({ "text": text }));
    }
    json!({
        "role": "user",
        "parts": parts,
    })
}

/// Build a Gemini Computer Use `functionResponse` turn (carrying the post-action screenshot
/// and optional `safety_acknowledgement: "true"` when the user approved a `require_confirmation`
/// safety decision).
pub fn build_function_response_turn(
    function_name: &str,
    url: Option<&str>,
    screenshot: Option<&CuaFrame>,
    safety_acknowledged: bool,
    extra_fields: Option<Map<String, Value>>,
) -> Value {
    let mut response = extra_fields.unwrap_or_default();
    if let Some(current_url) = url
        && !current_url.is_empty()
    {
        response.insert("url".to_string(), Value::String(current_url.to_string()));
    }
    if safety_acknowledged {
        response.insert(
            "safety_acknowledgement".to_string(),
            Value::String("true".to_string()),
        );
    }

    let mut fn_resp = Map::new();
    fn_resp.insert("name".to_string(), Value::String(function_name.to_string()));
    fn_resp.insert("response".to_string(), Value::Object(response));
    if let Some(frame) = screenshot {
        fn_resp.insert(
            "parts".to_string(),
            json!([{
                "inlineData": {
                    "mimeType": frame.mime,
                    "data": frame.to_base64(),
                }
            }]),
        );
    }

    json!({
        "role": "user",
        "parts": [{ "functionResponse": Value::Object(fn_resp) }],
    })
}

/// Build a `streamGenerateContent` request body with the native `computerUse` tool enabled.
pub fn build_payload(messages: &[CuaMessage], images: &[CuaFrame], opts: &PayloadOptions) -> Value {
    let system_parts: Vec<&str> = messages
        .iter()
        .filter(|m| m.role == "system" && !m.content.is_empty())
        .map(|m| m.content.as_str())
        .collect();

    let mut contents: Vec<Value> = Vec::with_capacity(messages.len());
    for m in messages {
        if m.role == "system" {
            continue;
        }
        let role = if m.role == "assistant" {
            "model"
        } else {
            "user"
        };
        contents.push(json!({
            "role": role,
            "parts": [{ "text": m.content }],
        }));
    }

    if !images.is_empty() {
        let need_user_turn = contents
            .last()
            .and_then(|c| c.get("role"))
            .and_then(Value::as_str)
            != Some("user");
        if need_user_turn {
            contents.push(json!({ "role": "user", "parts": [] }));
        }
        let mut image_parts: Vec<Value> = Vec::with_capacity(images.len() + 1);
        for f in images {
            image_parts.push(json!({
                "inlineData": {
                    "mimeType": f.mime,
                    "data": f.to_base64(),
                }
            }));
        }
        if let Some(last) = contents.last_mut()
            && let Some(parts) = last.get_mut("parts").and_then(Value::as_array_mut)
        {
            image_parts.append(parts);
            *parts = image_parts;
        }
    }

    if contents.is_empty() {
        contents.push(json!({
            "role": "user",
            "parts": [{ "text": "Inspect the screen and choose the next action." }],
        }));
    }

    let mut cu_cfg = Map::new();
    cu_cfg.insert(
        "environment".to_string(),
        Value::String(opts.environment.clone()),
    );
    if !opts.excluded_predefined_functions.is_empty() {
        cu_cfg.insert(
            "excludedPredefinedFunctions".to_string(),
            json!(opts.excluded_predefined_functions),
        );
    }
    if let Some(enable) = opts.enable_prompt_injection_detection {
        cu_cfg.insert(
            "enablePromptInjectionDetection".to_string(),
            Value::Bool(enable),
        );
    }

    let mut request_tools = vec![json!({ "computerUse": Value::Object(cu_cfg) })];
    if !opts.tools.is_empty() {
        let decls: Vec<Value> = opts
            .tools
            .iter()
            .map(|t| {
                let mut decl = Map::new();
                decl.insert("name".to_string(), Value::String(t.name.clone()));
                decl.insert(
                    "description".to_string(),
                    Value::String(t.description.clone()),
                );
                if let Some(params) = &t.parameters
                    && !params.is_null()
                    && params.as_object().is_none_or(|o| !o.is_empty())
                {
                    decl.insert("parameters".to_string(), params.clone());
                }
                Value::Object(decl)
            })
            .collect();
        request_tools.push(json!({ "functionDeclarations": decls }));
    }

    let thinking_cfg = opts
        .thinking_level
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(|s| ThinkingConfig::Level(s.to_string()));
    let mut gen_cfg = Map::new();
    gen_cfg.insert(
        "maxOutputTokens".to_string(),
        json!(output_budget(opts.max_tokens, thinking_cfg.as_ref())),
    );
    if let Some(cfg) = thinking_cfg {
        gen_cfg.insert("thinkingConfig".to_string(), cfg.to_json());
    }

    let mut payload = Map::new();
    payload.insert("contents".to_string(), Value::Array(contents));
    payload.insert("tools".to_string(), Value::Array(request_tools));
    payload.insert("generationConfig".to_string(), Value::Object(gen_cfg));
    if !system_parts.is_empty() {
        payload.insert(
            "systemInstruction".to_string(),
            json!({ "parts": [{ "text": system_parts.join("\n\n") }] }),
        );
    }
    Value::Object(payload)
}

/// Incremental SSE `data:` JSON frame parser.
///
/// Handles arbitrary TCP/HTTP chunk boundaries, `\r\n` and `\n` line endings,
/// multi-line `data:` continuation for split JSON objects, and `data: [DONE]`.
#[derive(Debug, Default)]
pub struct SseFrameParser {
    line_buf: Vec<u8>,
    pending_data: String,
    saw_data: bool,
    done: bool,
}

impl SseFrameParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if any `data:` payload line has been observed.
    pub fn saw_data(&self) -> bool {
        self.saw_data
    }

    /// Returns `true` once `data: [DONE]` has been processed.
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Feed a raw byte chunk from the HTTP response stream and return any complete JSON objects.
    pub fn push_chunk(&mut self, chunk: &[u8]) -> Vec<Value> {
        if self.done {
            return Vec::new();
        }
        self.line_buf.extend_from_slice(chunk);
        let mut events = Vec::new();
        let mut start = 0;
        while let Some(rel) = self.line_buf[start..].iter().position(|&b| b == b'\n') {
            let mut end = start + rel;
            if end > start && self.line_buf[end - 1] == b'\r' {
                end -= 1;
            }
            let line = String::from_utf8_lossy(&self.line_buf[start..end]);
            process_sse_line(
                &mut self.pending_data,
                &mut self.saw_data,
                &mut self.done,
                &line,
                &mut events,
            );
            start += rel + 1;
            if self.done {
                break;
            }
        }
        if start > 0 {
            if start >= self.line_buf.len() {
                self.line_buf.clear();
            } else {
                self.line_buf.drain(..start);
            }
        }
        events
    }

    /// Flush any trailing unterminated line or buffered multi-line `data:` block at EOF.
    pub fn finish(&mut self) -> Vec<Value> {
        let mut events = Vec::new();
        if !self.done && !self.line_buf.is_empty() {
            let end = if self.line_buf.last() == Some(&b'\r') {
                self.line_buf.len() - 1
            } else {
                self.line_buf.len()
            };
            let line = String::from_utf8_lossy(&self.line_buf[..end]);
            process_sse_line(
                &mut self.pending_data,
                &mut self.saw_data,
                &mut self.done,
                &line,
                &mut events,
            );
            self.line_buf.clear();
        }
        if !self.done {
            flush_sse_pending(&mut self.pending_data, &mut events);
        }
        events
    }
}

fn process_sse_line(
    pending_data: &mut String,
    saw_data: &mut bool,
    done: &mut bool,
    line: &str,
    out: &mut Vec<Value>,
) {
    if line.is_empty() {
        flush_sse_pending(pending_data, out);
        return;
    }
    let Some(rest) = line.strip_prefix("data:") else {
        return;
    };
    let data = rest.trim();
    if data.is_empty() {
        return;
    }
    *saw_data = true;
    if data == "[DONE]" {
        flush_sse_pending(pending_data, out);
        *done = true;
        return;
    }
    if !pending_data.is_empty() {
        pending_data.push('\n');
        pending_data.push_str(data);
        return;
    }
    match serde_json::from_str::<Value>(data) {
        Ok(Value::Object(map)) => out.push(Value::Object(map)),
        Ok(_) => {}
        Err(err) if err.is_eof() => {
            // Incomplete JSON object on first `data:` line: wait for continuation lines.
            pending_data.push_str(data);
        }
        Err(_) => {}
    }
}

fn flush_sse_pending(pending_data: &mut String, out: &mut Vec<Value>) {
    if pending_data.is_empty() {
        return;
    }
    let parsed = serde_json::from_str::<Value>(pending_data.as_str());
    pending_data.clear();
    if let Ok(Value::Object(map)) = parsed {
        out.push(Value::Object(map));
    }
}

/// Stateful decoder that translates Gemini Computer Use SSE JSON events into
/// newline-terminated Freefall command lines while tracking `StreamTiming`.
#[derive(Debug)]
pub struct CuaEventDecoder {
    width: u32,
    height: u32,
    require_confirmation_blocks: bool,
    text_buffer: String,
    yielded: bool,
}

impl CuaEventDecoder {
    pub fn new(width: u32, height: u32, require_confirmation_blocks: bool) -> Self {
        Self {
            width,
            height,
            require_confirmation_blocks,
            text_buffer: String::new(),
            yielded: false,
        }
    }

    /// Returns `true` if at least one command line has been emitted so far.
    pub fn has_yielded(&self) -> bool {
        self.yielded
    }

    fn flush_text_buffer(&mut self) -> Option<String> {
        if self.text_buffer.is_empty() {
            return None;
        }
        let trimmed = self.text_buffer.trim();
        if trimmed.is_empty() {
            self.text_buffer.clear();
            return None;
        }
        let mut line = format_say(trimmed);
        line.push('\n');
        self.text_buffer.clear();
        Some(line)
    }

    /// Process a single parsed SSE JSON event and return zero or more newline-terminated lines.
    pub fn decode_event(
        &mut self,
        event: &Value,
        timing: &mut StreamTiming,
    ) -> Result<Vec<String>, CuaError> {
        if let Some(err) = event.get("error") {
            return Err(CuaError::StreamError {
                message: stream_error_text(err),
            });
        }

        if let Some(usage) = event.get("usageMetadata").and_then(Value::as_object) {
            if let Some(prompt_tokens) = usage.get("promptTokenCount").and_then(Value::as_u64) {
                timing.input_tokens = Some(prompt_tokens);
            }
            if let Some(cand_tokens) = usage.get("candidatesTokenCount").and_then(Value::as_u64) {
                timing.output_tokens = Some(cand_tokens);
            }
        }

        let mut emitted = Vec::new();
        let Some(candidates) = event.get("candidates").and_then(Value::as_array) else {
            return Ok(emitted);
        };

        for cand in candidates {
            if cand.get("finishReason").and_then(Value::as_str) == Some("MAX_TOKENS") {
                timing.truncated = true;
            }
            let Some(parts) = cand
                .get("content")
                .and_then(|c| c.get("parts"))
                .and_then(Value::as_array)
            else {
                continue;
            };

            for part in parts {
                if json_truthy(part.get("thought")) {
                    continue;
                }
                if let Some(fc) = part
                    .get("functionCall")
                    .or_else(|| part.get("function_call"))
                    .and_then(Value::as_object)
                {
                    if let Some(pending) = self.flush_text_buffer() {
                        timing.mark_token();
                        self.yielded = true;
                        emitted.push(pending);
                    }
                    let fn_name = fc.get("name").and_then(Value::as_str).unwrap_or("");
                    let lines = action_to_lines(
                        fn_name,
                        fc.get("args"),
                        self.width,
                        self.height,
                        self.require_confirmation_blocks,
                    );
                    for mut line in lines {
                        timing.mark_token();
                        self.yielded = true;
                        line.push('\n');
                        emitted.push(line);
                    }
                    continue;
                }

                if let Some(text) = part.get("text").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    self.text_buffer.push_str(text);
                    if text.contains('\n')
                        && let Some(pending) = self.flush_text_buffer()
                    {
                        timing.mark_token();
                        self.yielded = true;
                        emitted.push(pending);
                    }
                }
            }
        }

        Ok(emitted)
    }

    /// Flush any remaining buffered text at end of stream.
    pub fn finish(&mut self, timing: &mut StreamTiming) -> Option<String> {
        let pending = self.flush_text_buffer()?;
        timing.mark_token();
        self.yielded = true;
        Some(pending)
    }
}

/// Gemini Computer Use streaming provider (`streamGenerateContent?alt=sse`).
#[derive(Debug, Clone)]
pub struct GeminiComputerUseProvider {
    pub model: String,
    pub name: String,
    api_key: Option<String>,
    pub base_url: String,
    pub environment: String,
    pub default_width: u32,
    pub default_height: u32,
    pub excluded_predefined_functions: Vec<String>,
    pub enable_prompt_injection_detection: Option<bool>,
    pub thinking_level: Option<String>,
    pub require_confirmation_blocks: bool,
    pub timing: StreamTiming,
    client: Client,
}

impl GeminiComputerUseProvider {
    /// Create a new provider with defaults matching Freefall's `GeminiComputerUseProvider`.
    pub fn new(model: impl Into<String>, api_key: Option<String>) -> Self {
        let raw_model = model.into();
        let trimmed = raw_model.trim();
        let clean_model = if trimmed.is_empty() {
            DEFAULT_MODEL.to_string()
        } else {
            trimmed
                .strip_prefix("models/")
                .unwrap_or(trimmed)
                .to_string()
        };
        let thinking_level =
            default_thinking(&clean_model).and_then(|cfg| cfg.level().map(ToString::to_string));
        let client = Client::builder()
            .connect_timeout(DEFAULT_CONNECT_TIMEOUT)
            .read_timeout(DEFAULT_READ_TIMEOUT)
            .user_agent(DEFAULT_USER_AGENT)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_else(|_| Client::new());

        Self {
            name: format!("gemini-computer-use:{clean_model}"),
            model: clean_model,
            api_key,
            base_url: DEFAULT_BASE_URL.to_string(),
            environment: DEFAULT_ENVIRONMENT.to_string(),
            default_width: 1280,
            default_height: 800,
            excluded_predefined_functions: Vec::new(),
            enable_prompt_injection_detection: None,
            thinking_level,
            require_confirmation_blocks: true,
            timing: StreamTiming::new(),
            client,
        }
    }

    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        let raw = base_url.into();
        let trimmed = raw.trim().trim_end_matches('/');
        self.base_url = if trimmed.is_empty() {
            DEFAULT_BASE_URL.to_string()
        } else {
            trimmed.to_string()
        };
        self
    }

    pub fn with_environment(mut self, environment: impl Into<String>) -> Self {
        self.environment = environment.into();
        self
    }

    pub fn with_default_viewport(mut self, width: u32, height: u32) -> Self {
        self.default_width = width;
        self.default_height = height;
        self
    }

    pub fn with_excluded_predefined_functions(mut self, funcs: Vec<String>) -> Self {
        self.excluded_predefined_functions = funcs;
        self
    }

    pub fn with_prompt_injection_detection(mut self, enabled: Option<bool>) -> Self {
        self.enable_prompt_injection_detection = enabled;
        self
    }

    pub fn with_thinking_level(mut self, level: Option<String>) -> Self {
        self.thinking_level = level;
        self
    }

    pub fn with_require_confirmation_blocks(mut self, block: bool) -> Self {
        self.require_confirmation_blocks = block;
        self
    }

    pub fn with_client(mut self, client: Client) -> Self {
        self.client = client;
        self
    }

    pub const fn supports_images(&self) -> bool {
        true
    }

    pub const fn supports_audio_in(&self) -> bool {
        false
    }

    pub const fn coordinate_space(&self) -> &'static str {
        COORDINATE_SPACE
    }

    /// Build the `streamGenerateContent?alt=sse` endpoint URL for this provider.
    pub fn stream_url(&self) -> String {
        format!(
            "{}/models/{}:streamGenerateContent?alt=sse",
            self.base_url, self.model
        )
    }

    /// Stream Freefall command lines for a turn, invoking `on_line` as each line arrives.
    ///
    /// Automatically performs a single retry without `thinkingConfig` if the server rejects
    /// the thinking setting with HTTP 400 before any output is yielded.
    pub async fn stream_with_callback<F>(
        &mut self,
        messages: &[CuaMessage],
        images: &[CuaFrame],
        tools: &[CuaToolSpec],
        max_tokens: u32,
        mut cancel: Option<watch::Receiver<bool>>,
        mut on_line: F,
    ) -> Result<(), CuaError>
    where
        F: FnMut(String),
    {
        let api_key = self
            .api_key
            .as_deref()
            .filter(|k| !k.trim().is_empty())
            .ok_or(CuaError::MissingApiKey)?
            .to_string();

        let (width, height) = images
            .last()
            .map(|f| (f.width, f.height))
            .unwrap_or((self.default_width, self.default_height));
        let url = self.stream_url();
        let host = extract_host(&url);

        let opts = PayloadOptions {
            tools: tools.to_vec(),
            max_tokens,
            environment: self.environment.clone(),
            excluded_predefined_functions: self.excluded_predefined_functions.clone(),
            enable_prompt_injection_detection: self.enable_prompt_injection_detection,
            thinking_level: self.thinking_level.clone(),
        };
        let mut payload = build_payload(messages, images, &opts);
        let mut retried = false;

        loop {
            if is_cancelled(cancel.as_ref()) {
                return Err(CuaError::Cancelled);
            }

            self.timing = StreamTiming::new();
            let mut decoder = CuaEventDecoder::new(width, height, self.require_confirmation_blocks);

            let attempt_res = self
                .run_stream_attempt(
                    &url,
                    &host,
                    &api_key,
                    &payload,
                    &mut decoder,
                    cancel.as_mut(),
                    &mut on_line,
                )
                .await;

            match attempt_res {
                Ok(()) => {
                    if let Some(pending) = decoder.finish(&mut self.timing) {
                        on_line(pending);
                    }
                    if retried && decoder.has_yielded() {
                        self.thinking_level = None;
                    }
                    self.timing.mark_done();
                    return Ok(());
                }
                Err(err) => {
                    if !decoder.has_yielded()
                        && !retried
                        && is_thinking_rejection(&err)
                        && drop_thinking_for_retry(&mut payload, &err)
                    {
                        retried = true;
                        continue;
                    }
                    return Err(err);
                }
            }
        }
    }

    /// Convenience wrapper around [`Self::stream_with_callback`] that collects all emitted lines.
    pub async fn stream_lines(
        &mut self,
        messages: &[CuaMessage],
        images: &[CuaFrame],
        tools: &[CuaToolSpec],
        max_tokens: u32,
        cancel: Option<watch::Receiver<bool>>,
    ) -> Result<Vec<String>, CuaError> {
        let mut lines = Vec::new();
        self.stream_with_callback(messages, images, tools, max_tokens, cancel, |line| {
            lines.push(line);
        })
        .await?;
        Ok(lines)
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_stream_attempt<F>(
        &mut self,
        url: &str,
        host: &str,
        api_key: &str,
        payload: &Value,
        decoder: &mut CuaEventDecoder,
        mut cancel: Option<&mut watch::Receiver<bool>>,
        on_line: &mut F,
    ) -> Result<(), CuaError>
    where
        F: FnMut(String),
    {
        let send_fut = self
            .client
            .post(url)
            .header("x-goog-api-key", api_key)
            .header("content-type", "application/json")
            .json(payload)
            .send();

        let resp = match cancel.as_deref_mut() {
            Some(rx) => tokio::select! {
                res = send_fut => res.map_err(|e| CuaError::Transport(redact_provider_text(&e.to_string())))?,
                _ = wait_cancelled(rx) => return Err(CuaError::Cancelled),
            },
            None => send_fut
                .await
                .map_err(|e| CuaError::Transport(redact_provider_text(&e.to_string())))?,
        };

        self.timing.mark_headers();

        let status = resp.status().as_u16();
        if status >= 400 {
            let retry_after_secs = resp
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok())
                .and_then(parse_retry_after);
            let body = resp.bytes().await.unwrap_or_default();
            let mut message = safe_error_text(&body, ERROR_TEXT_LIMIT);
            if status == 404 {
                message.push_str(&model_not_found_hint(&self.name));
            }
            return Err(CuaError::HttpStatus {
                status,
                host: host.to_string(),
                message,
                retry_after_secs,
            });
        }

        let content_type = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .and_then(|ct| ct.split(';').next())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("no content type")
            .to_string();

        let mut parser = SseFrameParser::new();
        let mut stream = resp.bytes_stream();

        loop {
            let next_chunk = match cancel.as_deref_mut() {
                Some(rx) => tokio::select! {
                    item = stream.next() => item,
                    _ = wait_cancelled(rx) => return Err(CuaError::Cancelled),
                },
                None => stream.next().await,
            };

            match next_chunk {
                Some(Ok(bytes)) => {
                    for event in parser.push_chunk(&bytes) {
                        for line in decoder.decode_event(&event, &mut self.timing)? {
                            on_line(line);
                        }
                    }
                    if parser.is_done() {
                        break;
                    }
                }
                Some(Err(err)) => {
                    return Err(CuaError::Transport(redact_provider_text(&err.to_string())));
                }
                None => break,
            }
        }

        for event in parser.finish() {
            for line in decoder.decode_event(&event, &mut self.timing)? {
                on_line(line);
            }
        }

        if !parser.saw_data() {
            return Err(CuaError::EmptyStream {
                host: host.to_string(),
                content_type,
            });
        }

        Ok(())
    }
}

fn is_cancelled(rx: Option<&watch::Receiver<bool>>) -> bool {
    rx.is_some_and(|r| *r.borrow())
}

async fn wait_cancelled(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
    // Sender dropped without signalling cancellation: pend forever so select! only resolves on IO.
    std::future::pending::<()>().await;
}

/// Parse a numeric `Retry-After` header value in seconds (delta form).
pub fn parse_retry_after(value: &str) -> Option<f64> {
    let s: f64 = value.trim().parse().ok()?;
    (s >= 0.0 && s.is_finite()).then_some(s)
}

/// Extract a scrubbed, concise error message from a raw HTTP error response body.
pub fn safe_error_text(body: &[u8], limit: usize) -> String {
    let raw = String::from_utf8_lossy(body);
    let mut text = raw.to_string();
    if let Ok(parsed) = serde_json::from_str::<Value>(&raw) {
        let mut err = parsed
            .as_object()
            .and_then(|o| o.get("error"))
            .unwrap_or(&parsed);
        if let Some(arr) = err.as_array()
            && let Some(first) = arr.first()
        {
            err = first
                .as_object()
                .and_then(|o| o.get("error"))
                .unwrap_or(first);
        }
        if let Some(obj) = err.as_object() {
            let base = obj
                .get("message")
                .or_else(|| obj.get("type"))
                .or_else(|| obj.get("status"))
                .map(|v| match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .unwrap_or_else(|| Value::Object(obj.clone()).to_string());
            let code = obj
                .get("code")
                .or_else(|| obj.get("status"))
                .and_then(|v| match v {
                    Value::String(s) => Some(s.clone()),
                    Value::Number(n) => Some(n.to_string()),
                    _ => None,
                });
            text = match code {
                Some(c) if !base.contains(&c) => format!("{base} ({c})"),
                _ => base,
            };
        } else {
            text = match err {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
        }
    }
    truncate_chars(&redact_provider_text(&text), limit)
}

fn model_not_found_hint(model_spec: &str) -> String {
    let vendor = model_spec
        .split(':')
        .next()
        .unwrap_or("gemini-computer-use");
    format!(
        " Requested model \"{model_spec}\" was not found on this server. Pick an available model for \"{vendor}:<model name>\"."
    )
}

fn extract_host(url: &str) -> String {
    let without_scheme = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
    let authority = without_scheme.split('/').next().unwrap_or(without_scheme);
    authority.split(':').next().unwrap_or(authority).to_string()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.len() <= max_chars {
        return s.to_string();
    }
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => s[..idx].to_string(),
        None => s.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denormalize_coord_maps_and_clamps_correctly() {
        assert_eq!(denormalize_coord(0.0, 1280).unwrap(), 0);
        assert_eq!(denormalize_coord(500.0, 1280).unwrap(), 640);
        assert_eq!(denormalize_coord(999.0, 1280).unwrap(), 1278);
        assert_eq!(denormalize_coord(1500.0, 1280).unwrap(), 1278);
        assert_eq!(denormalize_coord(-50.0, 1280).unwrap(), 0);
        assert_eq!(denormalize_coord(999.0, 1).unwrap(), 0);
        assert!(denormalize_coord(500.0, 0).is_err());
        assert!(denormalize_coord(f64::NAN, 100).is_err());
        assert!(denormalize_coord(f64::INFINITY, 100).is_err());
    }

    #[test]
    fn denormalize_magnitude_maps_and_floors_at_one() {
        assert_eq!(denormalize_magnitude(300.0, 800).unwrap(), 240);
        assert_eq!(denormalize_magnitude(-300.0, 800).unwrap(), 240);
        assert_eq!(denormalize_magnitude(0.0, 800).unwrap(), 1);
        assert_eq!(denormalize_magnitude(1500.0, 800).unwrap(), 800);
        assert!(denormalize_magnitude(100.0, 0).is_err());
        assert!(denormalize_magnitude(f64::NEG_INFINITY, 800).is_err());
    }

    #[test]
    fn quote_arg_and_format_say_escape_specials() {
        assert_eq!(
            quote_arg("hi \"there\"\r\nline\t2\\"),
            "\"hi \\\"there\\\"\\nline\\t2\\\\\""
        );
        assert_eq!(
            format_say("  hello   world \n\t ! "),
            "say \"hello world !\""
        );
        assert_eq!(format_say("   "), "say \"action noted\"");
    }

    #[test]
    fn key_normalization_handles_gemini_aliases_and_platform_delete() {
        assert_eq!(
            normalize_gemini_key_for_platform(" ", true).as_deref(),
            Some("space")
        );
        assert_eq!(
            normalize_gemini_key_for_platform("Delete", true).as_deref(),
            Some("forwarddelete")
        );
        assert_eq!(
            normalize_gemini_key_for_platform("Delete", false).as_deref(),
            Some("forwarddelete")
        );
        assert_eq!(
            normalize_gemini_key_for_platform("BackSpace", true).as_deref(),
            Some("backspace")
        );
        assert_eq!(
            normalize_gemini_key_for_platform("BackSpace", false).as_deref(),
            Some("delete")
        );
        assert_eq!(
            normalize_gemini_key_for_platform("Control_L", true).as_deref(),
            Some("control")
        );
        assert_eq!(
            normalize_gemini_key_for_platform("Super_R", false).as_deref(),
            Some("rightcmd")
        );
        assert_eq!(
            normalize_gemini_key_for_platform("Arrow_Down", true).as_deref(),
            Some("down")
        );
        assert_eq!(
            normalize_gemini_key_for_platform("KP_Enter", true).as_deref(),
            Some("return")
        );
        assert_eq!(
            normalize_gemini_key_for_platform("Audio_Mute", true).as_deref(),
            Some("mute")
        );
        assert_eq!(
            normalize_gemini_key_for_platform("not_a_real_key", true),
            None
        );
    }

    #[test]
    fn action_to_lines_pointer_and_drag_actions() {
        assert_eq!(
            action_to_lines(
                "click_at",
                Some(&json!({"x": 500, "y": 250})),
                1000,
                800,
                true
            ),
            vec!["click 500 200"]
        );
        assert_eq!(
            action_to_lines(
                "double_click",
                Some(&json!({"x": 100, "y": 500})),
                1000,
                1000,
                true
            ),
            vec!["double 100 500"]
        );
        assert_eq!(
            action_to_lines(
                "triple_click",
                Some(&json!({"x": 100, "y": 500})),
                1000,
                1000,
                true
            ),
            vec!["click 100 500 left x3"]
        );
        assert_eq!(
            action_to_lines(
                "right_click",
                Some(&json!({"x": 100, "y": 500})),
                1000,
                1000,
                true
            ),
            vec!["click 100 500 right"]
        );
        assert_eq!(
            action_to_lines(
                "middle_click",
                Some(&json!({"x": 100, "y": 500})),
                1000,
                1000,
                true
            ),
            vec!["click 100 500 middle"]
        );
        assert_eq!(
            action_to_lines(
                "hover_at",
                Some(&json!({"x": 200, "y": 300})),
                1000,
                1000,
                true
            ),
            vec!["move 200 300"]
        );
        assert_eq!(
            action_to_lines(
                "drag_and_drop",
                Some(&json!({"x": 100, "y": 200, "destination_x": 400, "destination_y": 500})),
                1000,
                1000,
                true
            ),
            vec!["drag 100 200 400 500"]
        );
    }

    #[test]
    fn action_to_lines_scroll_and_type_and_keys_and_wait() {
        assert_eq!(
            action_to_lines(
                "scroll_document",
                Some(&json!({"direction": "up", "magnitude": 250})),
                1000,
                800,
                true
            ),
            vec!["scroll 500 400 0 -200"]
        );
        assert_eq!(
            action_to_lines_for_platform(
                "type_text_at",
                Some(&json!({
                    "x": 100,
                    "y": 200,
                    "clear_before_typing": true,
                    "text": "hello",
                    "press_enter": true
                })),
                1000,
                1000,
                true,
                true
            ),
            vec![
                "click 100 200",
                "press ctrl+a",
                "press delete",
                "type \"hello\"",
                "press return",
            ]
        );
        assert_eq!(
            action_to_lines_for_platform(
                "key_combination",
                Some(&json!({"keys": "Control_L+Shift_L+T"})),
                1000,
                1000,
                true,
                true
            ),
            vec!["press control+shift+t"]
        );
        assert_eq!(
            action_to_lines("wait_5_seconds", None, 1000, 1000, true),
            vec!["wait 5000"]
        );
        assert_eq!(
            action_to_lines("wait", Some(&json!({"seconds": 99})), 1000, 1000, true),
            vec!["wait 10000"]
        );
        assert_eq!(
            action_to_lines(
                "mouse_down",
                Some(&json!({"x": 10, "y": 20, "button": "right"})),
                1000,
                1000,
                true
            ),
            vec!["move 10 20", "hold mouse right"]
        );
        assert_eq!(
            action_to_lines("mouse_up", Some(&json!({})), 1000, 1000, true),
            vec!["release mouse"]
        );
    }

    #[test]
    fn action_to_lines_chunks_long_type_text_safely() {
        let long_text = "é".repeat(MAX_TYPE_CHARS + 5);
        let lines = action_to_lines("type", Some(&json!({"text": long_text})), 1000, 1000, true);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with("type \""));
        assert!(lines[1].starts_with("type \""));
    }

    #[test]
    fn safety_decisions_block_or_allow_properly() {
        let blocked = json!({
            "x": 500,
            "y": 500,
            "safety_decision": {
                "decision": "blocked",
                "explanation": "bank transfer"
            }
        });
        assert_eq!(
            action_to_lines("click_at", Some(&blocked), 1000, 1000, false),
            vec!["say \"Blocked action click_at: bank transfer\""]
        );

        let confirm = json!({
            "x": 500,
            "y": 500,
            "safety_decision": {
                "decision": "require_confirmation",
                "explanation": "delete file"
            }
        });
        assert_eq!(
            action_to_lines("click_at", Some(&confirm), 1000, 1000, true),
            vec!["say \"Confirmation required for click_at: delete file\""]
        );
        assert_eq!(
            action_to_lines("click_at", Some(&confirm), 1000, 1000, false),
            vec!["click 500 500"]
        );
    }

    #[test]
    fn unsupported_actions_become_say_lines() {
        let nav = json!({"url": "https://example.com", "intent": "open docs"});
        assert_eq!(
            action_to_lines("navigate", Some(&nav), 1000, 1000, true),
            vec![
                "say \"Unsupported Gemini action navigate; url=https://example.com; intent: open docs\""
            ]
        );
        // Boolean coordinates must be rejected (matching Python `isinstance(value, bool)`).
        assert_eq!(
            action_to_lines(
                "click_at",
                Some(&json!({"x": true, "y": 500})),
                1000,
                1000,
                true
            ),
            vec!["say \"Unsupported Gemini action click_at; missing or invalid x/y\""]
        );
    }

    #[test]
    fn build_payload_and_function_response_safety_ack() {
        let frame = CuaFrame::new("image/png", vec![1, 2, 3, 4], 1280, 800);
        let messages = vec![
            CuaMessage::system("You are a desktop agent."),
            CuaMessage::user("Click submit"),
        ];
        let opts = PayloadOptions {
            tools: vec![CuaToolSpec {
                name: "custom_tool".to_string(),
                description: "Helper".to_string(),
                parameters: Some(json!({"type": "OBJECT"})),
            }],
            max_tokens: 800,
            environment: DEFAULT_ENVIRONMENT.to_string(),
            excluded_predefined_functions: vec!["navigate".to_string()],
            enable_prompt_injection_detection: Some(true),
            thinking_level: Some("minimal".to_string()),
        };

        let payload = build_payload(&messages, std::slice::from_ref(&frame), &opts);
        assert_eq!(
            payload["systemInstruction"]["parts"][0]["text"],
            "You are a desktop agent."
        );
        assert_eq!(
            payload["contents"][0]["parts"][0]["inlineData"]["mimeType"],
            "image/png"
        );
        assert_eq!(payload["contents"][0]["parts"][1]["text"], "Click submit");
        assert_eq!(
            payload["tools"][0]["computerUse"]["environment"],
            "ENVIRONMENT_DESKTOP"
        );
        assert_eq!(
            payload["tools"][0]["computerUse"]["excludedPredefinedFunctions"][0],
            "navigate"
        );
        assert_eq!(
            payload["tools"][0]["computerUse"]["enablePromptInjectionDetection"],
            true
        );
        assert_eq!(
            payload["tools"][1]["functionDeclarations"][0]["name"],
            "custom_tool"
        );
        assert_eq!(payload["generationConfig"]["maxOutputTokens"], 800);
        assert_eq!(
            payload["generationConfig"]["thinkingConfig"]["thinkingLevel"],
            "minimal"
        );

        let ack_turn = build_function_response_turn(
            "click_at",
            Some("https://example.com"),
            Some(&frame),
            true,
            None,
        );
        assert_eq!(
            ack_turn["parts"][0]["functionResponse"]["response"]["safety_acknowledgement"],
            "true"
        );
        assert_eq!(
            ack_turn["parts"][0]["functionResponse"]["parts"][0]["inlineData"]["mimeType"],
            "image/png"
        );
    }

    #[test]
    fn thinking_defaults_budget_and_retry_helpers() {
        assert_eq!(
            default_thinking("gemini-2.5-flash"),
            Some(ThinkingConfig::Budget(0))
        );
        assert_eq!(
            default_thinking("gemini-3.5-flash-lite"),
            Some(ThinkingConfig::Level("minimal".to_string()))
        );
        assert_eq!(
            default_thinking("gemini-3.8-flash"),
            Some(ThinkingConfig::Level("low".to_string()))
        );
        assert_eq!(
            default_thinking("gemini-4-hydrogen"),
            Some(ThinkingConfig::Level("low".to_string()))
        );
        assert_eq!(default_thinking("gemini-4-live"), None);
        assert_eq!(default_thinking("gemini-2.5-pro"), None);

        assert_eq!(output_budget(800, Some(&ThinkingConfig::Budget(0))), 800);
        assert_eq!(
            output_budget(800, Some(&ThinkingConfig::Level("minimal".to_string()))),
            800
        );
        assert_eq!(
            output_budget(800, Some(&ThinkingConfig::Level("low".to_string()))),
            2848
        );
        assert_eq!(output_budget(800, None), 2848);

        let err = CuaError::HttpStatus {
            status: 400,
            host: "generativelanguage.googleapis.com".to_string(),
            message: "Request contains an invalid argument. (400)".to_string(),
            retry_after_secs: None,
        };
        assert!(is_thinking_rejection(&err));

        let mut payload = json!({
            "generationConfig": {
                "maxOutputTokens": 800,
                "thinkingConfig": { "thinkingLevel": "minimal" }
            }
        });
        assert!(drop_thinking_for_retry(&mut payload, &err));
        assert!(payload["generationConfig"].get("thinkingConfig").is_none());
        assert!(!drop_thinking_for_retry(&mut payload, &err));
    }

    #[test]
    fn sse_parser_and_decoder_handle_split_chunks_thoughts_and_actions() {
        let mut parser = SseFrameParser::new();
        let sse = concat!(
            "data: {\"candidates\":[{\"content\":{\"parts\":[",
            "{\"thought\":true,\"text\":\"internal reasoning\"},",
            "{\"text\":\"Clicking button\"},",
            "{\"functionCall\":{\"name\":\"click_at\",\"args\":{\"x\":500,\"y\":500}}}",
            "]}}],\"usageMetadata\":{\"promptTokenCount\":120,\"candidatesTokenCount\":15}}\r\n\r\n",
            "data: [DONE]\r\n\r\n"
        );

        let mut events = Vec::new();
        for chunk in sse.as_bytes().chunks(17) {
            events.extend(parser.push_chunk(chunk));
        }
        events.extend(parser.finish());
        assert!(parser.saw_data());
        assert!(parser.is_done());
        assert_eq!(events.len(), 1);

        let mut decoder = CuaEventDecoder::new(1000, 800, true);
        let mut timing = StreamTiming::new();
        let lines = decoder.decode_event(&events[0], &mut timing).unwrap();
        assert_eq!(lines, vec!["say \"Clicking button\"\n", "click 500 400\n"]);
        assert_eq!(timing.input_tokens, Some(120));
        assert_eq!(timing.output_tokens, Some(15));
        assert!(decoder.has_yielded());
    }
}
