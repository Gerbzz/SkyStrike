//! Pure-Rust clean-room port of OpenSky's Gemini Live voice + vision session controller
//! (`opensky/app/gemini.js`).
//!
//! Coordinates both Gemini Live transports defined in [`crate::os_gemini_wire`]:
//! - [`WireProtocol::Google`]: Google's direct `BidiGenerateContent` v1beta endpoint
//!   (`16 kHz` PCM16 audio, inline full-resolution JPEG turns, `NON_BLOCKING` / `SILENT` tools,
//!   session resumption handles, `goAway` graceful renewal, lost-turn retry, and visible-text
//!   spacing restoration).
//! - [`WireProtocol::OpenRouter`]: OpenRouter's alpha Realtime endpoint (`24 kHz` PCM16 audio,
//!   OpenAI-compatible `session.created` / `session.updated` handshake, local loudness barge-in).
//!
//! Includes [`ScreenStream`] (serialized capture with duplicate suppression and 1 Hz rate limit),
//! per-turn OCR label caching ([`match_label`]), built-in single-step command constraints
//! (`scroll`, `primary+t`, `press space`, `point at`/`highlight`), one-shot `InvalidPlan`
//! self-correction, duplicate-action detection, typing-pause deadline extension, and sanitized
//! transport/TLS/HTTP/close error mapping that never exposes credentials or raw provider prose.

use std::collections::{BTreeSet, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{Mutex as AsyncMutex, Notify, mpsc, oneshot, watch};
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::{
    self, Message,
    client::IntoClientRequest,
    http::{
        Request,
        header::{HeaderName, HeaderValue},
    },
};

use crate::ProviderError;
use crate::os_gemini_wire::{
    GeminiWire, NEXT_STEP, SPOKEN_AGAIN, ToolCallResult, WireEvent, WireProtocol, WireTool,
    WireToolCall, default_base_instructions, used_up,
};
use crate::os_realtime::{
    BoxFuture, ConnectionErrorInfo, DESKTOP_TOOL_NAME, DesktopStep, LONG_PAUSE, MAX_ROUNDS,
    MAX_STEPS, MAX_TEXT_LEN, ONE_AT_A_TIME, OPEN_HINT, PlanError, Platform, SHORTCUT_HINT,
    allowed_app_names, desktop_tool_schema, is_untrusted_cert_code, is_valid_chord, next_look,
    normalize_app_name, normalize_shortcut, plan_again,
};

/// Required data-URL prefix for JPEG screenshots sent to Gemini Live.
pub const JPEG_DATA_URL_PREFIX: &str = "data:image/jpeg;base64,";

/// Minimum interval between background video frames (1 Hz).
pub const FRAME_INTERVAL: Duration = Duration::from_millis(1_000);

/// Maximum character/byte buffer length eligible for transcript spacing restoration.
pub const SPACING_LIMIT: usize = 16_384;

/// WebSocket opening handshake timeout (`handshakeTimeout: 10000`).
pub const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// Overall setup completion timeout before failing an unopened session.
pub const SETUP_TIMEOUT: Duration = Duration::from_secs(15);

/// Delay before retrying a pre-open `ECONNRESET` or HTTP `503` handshake once.
pub const HANDSHAKE_RETRY_DELAY: Duration = Duration::from_millis(400);

/// Default per-turn inactivity deadline (`30000` ms).
pub const TURN_DEADLINE: Duration = Duration::from_secs(30);

/// Maximum outbound socket backlog (1 MiB) before aborting live audio upload.
pub const MAX_UPLOAD_BACKLOG_BYTES: usize = 1024 * 1024;

/// Mean-squared PCM16 sample energy threshold matching `audible = 380 ** 2` in `speech.js`.
pub const AUDIBLE_POWER_THRESHOLD: f64 = 380.0 * 380.0;

/// Consecutive loud 20 ms blocks required to trigger local barge-in on OpenRouter.
pub const BARGE_LOUD_BLOCKS: u32 = 4;

/// Maximum number of retries when Google drops an answer to a turn with no output.
pub const MAX_LOST_RETRIES: u32 = 2;

/// User-facing message for rate-limit, quota, or credits exhaustion.
pub const LIMIT_REACHED: &str = "Gemini Live rate limit reached. Try again shortly.";

/// User-facing message when the live session stops unexpectedly with a server close code.
pub const STOPPED: &str = "Gemini Live stopped. Try again soon.";

/// Supported direct Google Gemini Live model identifiers.
pub const GOOGLE_LIVE_MODELS: &[&str] = &["gemini-4-live", "gemini-3.8-live"];

/// Supported OpenRouter Gemini Live model identifiers.
pub const OPENROUTER_LIVE_MODELS: &[&str] = &["google/gemini-3.8-live"];

const BASE_ACTIONS: &[&str] = &[
    "open",
    "move",
    "click",
    "double_click",
    "right_click",
    "scroll",
    "press",
    "type",
    "label",
    "box",
    "line",
    "copy_region",
    "record",
    "wait",
];

const EFFECTS: &[&str] = &["none", "pay", "delete", "run", "send", "move", "agree"];

const POSITION_HINT: &str = "Give x and y from 0 to 1000 on the latest image. For copy_region give x, y, w and h of the requested image. To copy text, use the app's Copy command. If the target is unclear, ask the user.";

/// Returns the closed allowlist of supported Live models for `protocol`.
pub fn live_models(protocol: WireProtocol) -> &'static [&'static str] {
    match protocol {
        WireProtocol::Google => GOOGLE_LIVE_MODELS,
        WireProtocol::OpenRouter => OPENROUTER_LIVE_MODELS,
    }
}

/// Returns `true` if `model` is supported on `protocol`.
pub fn is_supported_live_model(protocol: WireProtocol, model: &str) -> bool {
    live_models(protocol).contains(&model)
}

/// Restores missing spaces in a Google output transcript only at recorded chunk boundaries
/// where the visible non-thought text for the same turn matches character for character.
///
/// Never used to interpret commands — only to improve final displayed reply spacing.
pub fn final_reply(reply: &str, written: Option<&str>, splits: Option<&BTreeSet<usize>>) -> String {
    let Some(written) = written else {
        return reply.to_string();
    };
    let Some(splits) = splits else {
        return reply.to_string();
    };
    if written.is_empty() || splits.is_empty() || written.len() <= reply.len() {
        return reply.to_string();
    }

    let mut at = 0usize;
    let mut prev_space = false;
    for w_ch in written.chars() {
        let r_ch = reply[at..].chars().next();
        if r_ch == Some(w_ch) {
            at += w_ch.len_utf8();
            prev_space = w_ch == ' ';
        } else if w_ch != ' ' || prev_space || !splits.contains(&at) {
            return reply.to_string();
        } else {
            prev_space = true;
        }
    }

    if at == reply.len() {
        written.to_string()
    } else {
        reply.to_string()
    }
}

/// Maps a pre-open transport error code to a fixed user-facing message.
///
/// Never inspects or echoes raw error text, which may contain an API key or URL.
pub fn opening_failure(code: Option<&str>) -> &'static str {
    if code.is_some_and(is_untrusted_cert_code) {
        return "Could not verify the Gemini Live server certificate. Check your device clock or contact your network administrator.";
    }
    match code {
        Some("ECONNREFUSED") => {
            "The Gemini Live connection was refused. Check your network or proxy settings."
        }
        Some("ENETUNREACH" | "EHOSTUNREACH" | "ENETDOWN") => {
            "Could not reach Gemini Live. Check your network or proxy settings."
        }
        _ => "Gemini Live connection failed. Try again.",
    }
}

/// Maps an unexpected HTTP upgrade status code to a safe user-facing message.
pub fn unexpected_response_message(status: u16) -> String {
    match status {
        401 => "Check your Gemini Live provider key.".to_string(),
        402 => "OpenRouter needs more credits.".to_string(),
        403 => "Check your API key and access to this Live model.".to_string(),
        429 => LIMIT_REACHED.to_string(),
        503 => "Gemini Live is temporarily unavailable. Try again shortly.".to_string(),
        other => format!("Gemini Live refused the connection ({other})."),
    }
}

/// Maps a WebSocket close code and reason to a sanitized user-facing ending message.
///
/// Never echoes the raw provider close reason.
pub fn ending(code: Option<u16>, reason: &str, model: &str) -> String {
    if used_up(reason) {
        return LIMIT_REACHED.to_string();
    }
    if matches!(code, Some(1007 | 1008)) {
        let lower = reason.to_ascii_lowercase();
        let is_protocol_error = lower.contains("invalid argument")
            || lower.contains("not implemented")
            || lower.contains("session not");
        if !is_protocol_error {
            return format!("Check your API key and access to {model}.");
        }
    }
    if code.is_some_and(|c| c != 0 && c != 1006) {
        STOPPED.to_string()
    } else {
        "Gemini Live disconnected. Start again to reconnect.".to_string()
    }
}

/// Computes mean-squared power of little-endian signed 16-bit PCM samples and returns `true`
/// when it exceeds [`AUDIBLE_POWER_THRESHOLD`].
pub fn is_loud_pcm16(data: &[u8]) -> bool {
    let samples = data.len() / 2;
    if samples == 0 {
        return false;
    }
    let mut sum = 0.0f64;
    for chunk in data.as_chunks::<2>().0 {
        let sample = f64::from(i16::from_le_bytes([chunk[0], chunk[1]]));
        sum += sample * sample;
    }
    (sum / samples as f64) > AUDIBLE_POWER_THRESHOLD
}

/// Result of classifying a transport error on a Gemini Live socket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SocketErrorAction {
    /// Retry the opening handshake once after [`HANDSHAKE_RETRY_DELAY`].
    RetryHandshake,
    /// Fail immediately with a fixed message (translatable when `translatable` is true).
    Fail {
        message: &'static str,
        translatable: bool,
    },
}

/// Classifies a socket error without exposing raw error text or credentials.
pub fn classify_socket_error(
    opened: bool,
    retry_allowed: bool,
    error: &ConnectionErrorInfo,
) -> SocketErrorAction {
    if !opened
        && (error.code.as_deref() == Some("ETIMEDOUT")
            || error.message.as_deref() == Some("Opening handshake has timed out"))
    {
        return SocketErrorAction::Fail {
            message: "Gemini Live connection timed out.",
            translatable: false,
        };
    }

    match error.code.as_deref() {
        Some("ECONNRESET") => {
            if retry_allowed && !opened {
                SocketErrorAction::RetryHandshake
            } else {
                SocketErrorAction::Fail {
                    message: "Gemini Live connection was reset. Check your network and try again.",
                    translatable: false,
                }
            }
        }
        Some("ENOTFOUND" | "EAI_AGAIN") => SocketErrorAction::Fail {
            message: "Could not resolve the Gemini Live server. Check your network and DNS.",
            translatable: false,
        },
        other => {
            if !opened {
                SocketErrorAction::Fail {
                    message: opening_failure(other),
                    translatable: true,
                }
            } else {
                SocketErrorAction::Fail {
                    message: "Gemini Live connection failed. Check your network and API key.",
                    translatable: false,
                }
            }
        }
    }
}

/// Bounding rectangle in pixel coordinates returned by OCR.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OcrRect {
    pub left: f64,
    pub right: f64,
    pub top: f64,
    pub bottom: f64,
}

/// Single OCR word token with confidence (`0.0..=1.0`), bitflags (`flags & 2` = end of line),
/// and bounding box.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrWord {
    pub text: String,
    pub confidence: f64,
    pub flags: u32,
    pub rect: OcrRect,
}

/// OCR output for a single captured screen frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrFrameResult {
    pub words: Vec<OcrWord>,
    pub width: u32,
    pub height: u32,
}

/// Normalized `0..=1000` coordinate returned by [`match_label`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LabelPoint {
    pub x: f64,
    pub y: f64,
}

fn push_clean_ascii_label(text: &str, out: &mut String) {
    let start = out.len();
    let mut in_sep = true;
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            in_sep = false;
        } else if !in_sep {
            out.push(' ');
            in_sep = true;
        }
    }
    if out.len() > start && out.ends_with(' ') {
        out.pop();
    }
}

fn clean_ascii_label(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    push_clean_ascii_label(text, &mut out);
    out
}

/// Accepts only an unambiguous, complete, high-confidence OCR line matching `target`.
///
/// Mirrors `matchLabel` in `opensky/app/pointing.js`. Never turns an ambiguous or non-ASCII
/// label into coordinates.
pub fn match_label(words: &[OcrWord], target: &str, width: u32, height: u32) -> Option<LabelPoint> {
    if width == 0 || height == 0 || !target.is_ascii() {
        return None;
    }
    let cleaned = clean_ascii_label(target);
    let full = cleaned.strip_prefix("the ").unwrap_or(&cleaned);
    let stripped = full
        .strip_suffix(" button")
        .or_else(|| full.strip_suffix(" tab"))
        .or_else(|| full.strip_suffix(" link"))
        .unwrap_or(full);
    if stripped.len() < 2 {
        return None;
    }

    let mut found: Option<LabelPoint> = None;
    let mut line: Vec<(&OcrWord, usize, usize)> = Vec::new();
    let mut line_buf = String::new();
    let mut joined = String::new();

    for word in words {
        let start = line_buf.len();
        push_clean_ascii_label(&word.text, &mut line_buf);
        let end = line_buf.len();
        if end > start {
            line.push((word, start, end));
        }
        if (word.flags & 2) == 0 {
            continue;
        }
        let slice = if line.len() > 1
            && line[0].0.confidence < 0.65
            && matches!(
                &line_buf[line[0].1..line[0].2],
                "ii" | "ll" | "il" | "li" | "1"
            ) {
            &line[1..]
        } else {
            &line[..]
        };
        if !slice.is_empty() && slice.iter().all(|(w, _, _)| w.confidence >= 0.78) {
            joined.clear();
            for (idx, &(_, s, e)) in slice.iter().enumerate() {
                if idx > 0 {
                    joined.push(' ');
                }
                joined.push_str(&line_buf[s..e]);
            }
            if joined == full || joined == stripped {
                let left = slice[0].0.rect.left;
                let right = slice[slice.len() - 1].0.rect.right;
                let top = slice
                    .iter()
                    .map(|(w, _, _)| w.rect.top)
                    .fold(f64::INFINITY, f64::min);
                let bottom = slice
                    .iter()
                    .map(|(w, _, _)| w.rect.bottom)
                    .fold(f64::NEG_INFINITY, f64::max);
                let x = ((500.0 * (left + right)) / f64::from(width)).round();
                let y = ((500.0 * (top + bottom)) / f64::from(height)).round();
                if x.is_finite()
                    && y.is_finite()
                    && (0.0..=1000.0).contains(&x)
                    && (0.0..=1000.0).contains(&y)
                {
                    if found.is_some() {
                        return None;
                    }
                    found = Some(LabelPoint { x, y });
                }
            }
        }
        line.clear();
        line_buf.clear();
    }

    found
}

fn trim_expect_text(raw: &str) -> &str {
    raw.trim().trim_end_matches(['.', '!', '?']).trim()
}

/// Extracts the pointing target from `"point at ..."`, `"point to ..."`, or `"highlight ..."`
/// (optionally preceded by `"the "`), up to 120 non-newline characters.
pub fn parse_pointing_target(raw: &str) -> Option<String> {
    let text = trim_expect_text(raw);
    if text.contains('\n') || text.contains('\r') {
        return None;
    }
    let rest = strip_prefix_ci(text, "point at ")
        .or_else(|| strip_prefix_ci(text, "point to "))
        .or_else(|| strip_prefix_ci(text, "highlight "))?;
    let rest = strip_prefix_ci(rest, "the ").unwrap_or(rest);
    let char_len = rest.chars().count();
    if (1..=120).contains(&char_len) {
        Some(rest.to_string())
    } else {
        None
    }
}

fn strip_trailing_sentence_punct(text: &str) -> &str {
    text.trim_end_matches(['。', '.', '!', '！', '?', '？', '؟', '۔', '।', '።'])
}

fn collapse_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for (i, word) in text.split_whitespace().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

fn strip_prefix_ci<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    if text
        .as_bytes()
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix.as_bytes()))
    {
        Some(&text[prefix.len()..])
    } else {
        None
    }
}

fn without_command_prefix(input: &str) -> &str {
    let mut s = input;

    // ^(?:hey,?\s+)?open\s*sky[,.!]?\s+
    let after_hey = if let Some(rest) = strip_prefix_ci(s, "hey") {
        let rest = rest.strip_prefix(',').unwrap_or(rest);
        let trimmed = rest.trim_start();
        if trimmed.len() < rest.len() {
            trimmed
        } else {
            s
        }
    } else {
        s
    };
    if let Some(after_open) = strip_prefix_ci(after_hey, "open") {
        let after_ws = after_open.trim_start();
        if let Some(after_sky) = strip_prefix_ci(after_ws, "sky") {
            let after_punct = after_sky.strip_prefix([',', '.', '!']).unwrap_or(after_sky);
            let after_sep = after_punct.trim_start();
            if after_sep.len() < after_punct.len() {
                s = after_sep;
            }
        }
    }

    // ^(?:please,?\s+)?(?:can|could)\s+you\s+
    let after_please = if let Some(rest) = strip_prefix_ci(s, "please") {
        let rest = rest.strip_prefix(',').unwrap_or(rest);
        let trimmed = rest.trim_start();
        if trimmed.len() < rest.len() {
            trimmed
        } else {
            s
        }
    } else {
        s
    };
    let modal_rest =
        strip_prefix_ci(after_please, "could").or_else(|| strip_prefix_ci(after_please, "can"));
    if let Some(rest) = modal_rest {
        let trimmed = rest.trim_start();
        if trimmed.len() < rest.len()
            && let Some(after_you) = strip_prefix_ci(trimmed, "you")
        {
            let after_sep = after_you.trim_start();
            if after_sep.len() < after_you.len() {
                s = after_sep;
            }
        }
    }

    // ^please,?\s+
    if let Some(rest) = strip_prefix_ci(s, "please") {
        let rest = rest.strip_prefix(',').unwrap_or(rest);
        let trimmed = rest.trim_start();
        if trimmed.len() < rest.len() {
            s = trimmed;
        }
    }

    s
}

fn spoken_form(input: &str) -> String {
    let lowered = input.trim().to_lowercase();
    let stripped = strip_trailing_sentence_punct(&lowered);
    let collapsed = collapse_whitespace(stripped);
    let without_prefix = without_command_prefix(&collapsed);
    let without_suffix = without_prefix
        .strip_suffix(", please")
        .or_else(|| without_prefix.strip_suffix(" please"))
        .unwrap_or(without_prefix);
    without_suffix.to_string()
}

fn parse_scroll_shortcut(spoken: &str) -> Option<DesktopStep> {
    let (direction, rest) = if let Some(r) = spoken.strip_prefix("scroll up") {
        (-1i64, r)
    } else {
        let r = spoken.strip_prefix("scroll down")?;
        (1i64, r)
    };

    let amount = if rest.is_empty() {
        600i64
    } else {
        let arg = rest.strip_prefix(' ')?;
        match arg {
            "a little" | "a little bit" | "a bit" | "a little more" | "a little bit more"
            | "a bit more" => 200,
            "more" | "again" => 600,
            digits if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) => {
                digits.parse::<i64>().ok()?
            }
            _ => return None,
        }
    };

    Some(DesktopStep {
        action: "scroll".to_string(),
        x: None,
        y: None,
        w: None,
        h: None,
        text: None,
        dy: Some(direction * amount),
        seconds: None,
        effect: None,
        ref_id: None,
    })
}

fn replace_letter_hyphen_alnum(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    for (byte_pos, ch) in input.char_indices() {
        if ch == '-'
            && byte_pos > 0
            && byte_pos + 1 < bytes.len()
            && bytes[byte_pos - 1].is_ascii_alphabetic()
            && bytes[byte_pos + 1].is_ascii_alphanumeric()
        {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    out
}

fn parse_press_command(input: &str, spoken: &str) -> Option<DesktopStep> {
    let trimmed = input.trim();
    let spaced = collapse_whitespace(trimmed);
    let without_pref = without_command_prefix(&spaced);

    for candidate in [trimmed, without_pref, spoken] {
        let Some(rest) = strip_prefix_ci(candidate, "press ") else {
            continue;
        };
        if rest.is_empty() {
            continue;
        }
        let dehyphenated = replace_letter_hyphen_alnum(rest);
        let mut press = normalize_shortcut(&dehyphenated);
        if !press.contains('+') && press.contains(' ') {
            let words: Vec<&str> = press.split(' ').collect();
            let mut word_idx = 0;
            let mut modifiers = Vec::new();
            while modifiers.len() < 4 && words.len() - word_idx > 1 {
                let key = normalize_shortcut(words[word_idx]);
                if !matches!(key.as_str(), "primary" | "ctrl" | "alt" | "shift" | "meta") {
                    break;
                }
                modifiers.push(key);
                word_idx += 1;
            }
            let tail = normalize_shortcut(&words[word_idx..].join(" "));
            modifiers.push(tail);
            press = modifiers.join("+");
        }
        if is_valid_chord(&press) {
            return Some(DesktopStep {
                action: "press".to_string(),
                x: None,
                y: None,
                w: None,
                h: None,
                text: Some(press),
                dy: None,
                seconds: None,
                effect: None,
                ref_id: None,
            });
        }
    }
    None
}

/// Matches the subset of local commands that Gemini Live uses to constrain a single-step
/// spoken or typed turn: `scroll`, `primary+t` (`new tab`), and `press space`.
///
/// Mirrors `expect()` + `local()` in `opensky/app/gemini.js`.
pub fn match_builtin_command(raw: &str, _language: &str) -> Option<DesktopStep> {
    let text = trim_expect_text(raw);
    if text.is_empty() {
        return None;
    }

    // "type ..." and "label ..." are never treated as scroll / new-tab / press-space builtins.
    if let Some(rest) = strip_prefix_ci(text, "type ")
        && !rest.trim().is_empty()
    {
        return None;
    }
    if strip_prefix_ci(text, "label ").is_some() {
        return None;
    }

    let spoken = spoken_form(text);

    // Exact new-tab phrases from shortcuts.js.
    if matches!(
        spoken.as_str(),
        "new tab" | "open a new tab" | "open new tab"
    ) {
        return Some(DesktopStep {
            action: "press".to_string(),
            x: None,
            y: None,
            w: None,
            h: None,
            text: Some("primary+t".to_string()),
            dy: None,
            seconds: None,
            effect: None,
            ref_id: None,
        });
    }

    // Scroll shortcuts from shortcuts.js.
    if let Some(scroll) = parse_scroll_shortcut(&spoken) {
        return Some(scroll);
    }

    // Press chords: only `primary+t` or literal `^press space$/i` become builtins.
    if let Some(press) = parse_press_command(text, &spoken) {
        let is_new_tab = press.text.as_deref() == Some("primary+t");
        let is_press_space = text.eq_ignore_ascii_case("press space");
        if is_new_tab || is_press_space {
            return Some(press);
        }
    }

    None
}

fn is_valid_control_ref(ref_id: &str) -> bool {
    let Some(rest) = ref_id.strip_prefix('c') else {
        return false;
    };
    let Some((hex, idx)) = rest.split_once('-') else {
        return false;
    };
    if hex.len() != 12
        || !hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return false;
    }
    let idx_bytes = idx.as_bytes();
    match idx_bytes.len() {
        1 => (b'1'..=b'9').contains(&idx_bytes[0]),
        2 => (b'1'..=b'9').contains(&idx_bytes[0]) && idx_bytes[1].is_ascii_digit(),
        _ => false,
    }
}

fn value_uses_reference(val: &Value) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    obj.get("action").and_then(Value::as_str) == Some("click_control") || obj.contains_key("ref")
}

fn parse_finite_number(val: Option<&Value>) -> Option<f64> {
    val.and_then(Value::as_f64).filter(|n| n.is_finite())
}

fn parse_exact_integer(val: Option<&Value>) -> Option<i64> {
    let v = val?;
    if let Some(i) = v.as_i64() {
        return Some(i);
    }
    if let Some(u) = v.as_u64() {
        return i64::try_from(u).ok();
    }
    if let Some(f) = v.as_f64()
        && f.is_finite()
        && f.fract() == 0.0
        && f >= i64::MIN as f64
        && f <= i64::MAX as f64
    {
        return Some(f as i64);
    }
    None
}

fn invalid_plan(message: impl Into<String>, hint: Option<impl Into<String>>) -> PlanError {
    PlanError::InvalidPlan {
        message: message.into(),
        hint: hint.map(Into::into),
    }
}

fn invalid_position(message: impl Into<String>) -> PlanError {
    PlanError::InvalidPlan {
        message: message.into(),
        hint: Some(POSITION_HINT.to_string()),
    }
}

fn invalid_effect() -> PlanError {
    PlanError::InvalidPlan {
        message: "The model sent an invalid response.".to_string(),
        hint: Some(
            "Give every step an effect from the list, also a label or a box. Use none if it causes nothing."
                .to_string(),
        ),
    }
}

/// Validates and normalizes already-typed [`DesktopStep`] values (local builtins and OCR labels).
///
/// Mirrors `validate(steps)` in `opensky/app/commands.js` (does not require `effect`).
pub fn validate_desktop_steps(
    mut steps: Vec<DesktopStep>,
    platform: Platform,
) -> Result<Vec<DesktopStep>, PlanError> {
    if steps.is_empty() || steps.len() > MAX_STEPS {
        return Err(invalid_plan(
            format!("Expected 1–{MAX_STEPS} actions"),
            None::<&str>,
        ));
    }

    let app_names = allowed_app_names(platform);
    for step in &mut steps {
        if step.action == "click_control" || step.ref_id.is_some() {
            return Err(PlanError::Fatal("Unsupported action".into()));
        }
        if !BASE_ACTIONS.contains(&step.action.as_str()) {
            return Err(invalid_plan(
                "Unsupported action",
                Some("Use only the actions that the tool lists."),
            ));
        }

        if matches!(step.action.as_str(), "open" | "type" | "press" | "label") {
            let valid = step
                .text
                .as_deref()
                .is_some_and(|t| !t.is_empty() && t.chars().count() <= MAX_TEXT_LEN);
            if !valid {
                return Err(invalid_plan(
                    "Invalid text",
                    Some("open, type, press and label need text, up to 5000 characters."),
                ));
            }
        }

        if step.action == "open" {
            let normalized = normalize_app_name(step.text.as_deref().unwrap_or_default());
            if !app_names.contains(&normalized.as_str()) {
                return Err(invalid_plan("Unsupported app", Some(OPEN_HINT)));
            }
            step.text = Some(normalized);
        }

        if step.action == "press" {
            let normalized = normalize_shortcut(step.text.as_deref().unwrap_or_default());
            if !is_valid_chord(&normalized) {
                return Err(invalid_plan("Unsupported shortcut", Some(SHORTCUT_HINT)));
            }
            step.text = Some(normalized);
        }

        if step.action == "scroll" && !step.dy.is_some_and(|v| v.abs() <= 3_000) {
            return Err(invalid_plan(
                "Invalid scroll amount",
                Some("Give dy as a whole number from -3000 to 3000."),
            ));
        }

        if step.action == "record" && !step.seconds.is_some_and(|v| (1..=15).contains(&v)) {
            return Err(invalid_plan(
                "Record 1–15 seconds",
                Some("Give seconds as a whole number."),
            ));
        }

        if matches!(
            step.action.as_str(),
            "move" | "label" | "line" | "box" | "copy_region"
        ) || step.x.is_some()
            || step.y.is_some()
        {
            let ok = step
                .x
                .is_some_and(|n| n.is_finite() && (0.0..=1000.0).contains(&n))
                && step
                    .y
                    .is_some_and(|n| n.is_finite() && (0.0..=1000.0).contains(&n));
            if !ok {
                return Err(invalid_position("Invalid position"));
            }
        }

        if matches!(step.action.as_str(), "box" | "line" | "copy_region") {
            let x = step.x.unwrap_or(0.0);
            let y = step.y.unwrap_or(0.0);
            let valid_size = step.w.is_some_and(|n| n.is_finite() && n > 0.0)
                && step.h.is_some_and(|n| n.is_finite() && n > 0.0)
                && x + step.w.unwrap_or(0.0) <= 1000.0
                && y + step.h.unwrap_or(0.0) <= 1000.0;
            if !valid_size {
                if step.action == "copy_region" && (step.w.is_none() || step.h.is_none()) {
                    return Err(invalid_position("Invalid region"));
                }
                return Err(invalid_plan(
                    "Invalid region",
                    Some(
                        "Give x, y, w and h from 0 to 1000, with w and h above 0 and the whole region inside the image.",
                    ),
                ));
            }
        }
    }

    Ok(steps)
}

/// Validates model-supplied `args.steps` JSON against OpenSky's `modelSteps` rules.
///
/// Mirrors `modelSteps(steps, client, binding)` in `opensky/app/commands.js`.
pub fn validate_model_steps(
    steps_val: Option<&Value>,
    supports_references: bool,
    has_binding: bool,
    platform: Platform,
) -> Result<Vec<DesktopStep>, PlanError> {
    let steps_val = steps_val.unwrap_or(&Value::Null);

    if value_uses_reference(steps_val) {
        return Err(PlanError::Fatal("Unsupported action".into()));
    }

    let Some(raw_steps) = steps_val.as_array() else {
        return Err(invalid_plan(
            format!("Expected 1–{MAX_STEPS} actions"),
            None::<&str>,
        ));
    };

    if raw_steps.iter().any(value_uses_reference) {
        if raw_steps.len() != 1 {
            return Err(PlanError::Fatal("Unsupported action".into()));
        }
        let Some(obj) = raw_steps[0].as_object() else {
            return Err(PlanError::Fatal("Unsupported action".into()));
        };
        let action = obj.get("action").and_then(Value::as_str);
        let ref_id = obj.get("ref").and_then(Value::as_str);
        let effect = obj.get("effect").and_then(Value::as_str);
        let only_allowed_keys = obj
            .keys()
            .all(|k| matches!(k.as_str(), "action" | "ref" | "effect"));
        if action != Some("click_control")
            || !ref_id.is_some_and(is_valid_control_ref)
            || !effect.is_some_and(|e| EFFECTS.contains(&e))
            || !only_allowed_keys
            || !supports_references
            || !has_binding
        {
            return Err(PlanError::Fatal("Unsupported action".into()));
        }
        return Ok(vec![DesktopStep {
            action: "click_control".to_string(),
            x: None,
            y: None,
            w: None,
            h: None,
            text: None,
            dy: None,
            seconds: None,
            effect: effect.map(str::to_string),
            ref_id: ref_id.map(str::to_string),
        }]);
    }

    if raw_steps.is_empty() || raw_steps.len() > MAX_STEPS {
        return Err(invalid_plan(
            format!("Expected 1–{MAX_STEPS} actions"),
            None::<&str>,
        ));
    }

    let app_names = allowed_app_names(platform);
    let mut steps = Vec::with_capacity(raw_steps.len());

    for raw in raw_steps {
        let Some(obj) = raw.as_object() else {
            return Err(invalid_plan(
                "Unsupported action",
                Some("Use only the actions that the tool lists."),
            ));
        };
        let Some(action) = obj.get("action").and_then(Value::as_str) else {
            return Err(invalid_plan(
                "Unsupported action",
                Some("Use only the actions that the tool lists."),
            ));
        };
        if !BASE_ACTIONS.contains(&action) {
            return Err(invalid_plan(
                "Unsupported action",
                Some("Use only the actions that the tool lists."),
            ));
        }

        let mut text = obj.get("text").and_then(Value::as_str).map(str::to_string);
        if matches!(action, "open" | "type" | "press" | "label") {
            let valid = text
                .as_deref()
                .is_some_and(|t| !t.is_empty() && t.chars().count() <= MAX_TEXT_LEN);
            if !valid {
                return Err(invalid_plan(
                    "Invalid text",
                    Some("open, type, press and label need text, up to 5000 characters."),
                ));
            }
        }

        if action == "open" {
            let normalized = normalize_app_name(text.as_deref().unwrap_or_default());
            if !app_names.contains(&normalized.as_str()) {
                return Err(invalid_plan("Unsupported app", Some(OPEN_HINT)));
            }
            text = Some(normalized);
        }

        if action == "press" {
            let normalized = normalize_shortcut(text.as_deref().unwrap_or_default());
            if !is_valid_chord(&normalized) {
                return Err(invalid_plan("Unsupported shortcut", Some(SHORTCUT_HINT)));
            }
            text = Some(normalized);
        }

        let dy = if action == "scroll" {
            let Some(val) = parse_exact_integer(obj.get("dy")).filter(|v| v.abs() <= 3_000) else {
                return Err(invalid_plan(
                    "Invalid scroll amount",
                    Some("Give dy as a whole number from -3000 to 3000."),
                ));
            };
            Some(val)
        } else {
            parse_exact_integer(obj.get("dy"))
        };

        let seconds = if action == "record" {
            let Some(val) =
                parse_exact_integer(obj.get("seconds")).filter(|&v| (1..=15).contains(&v))
            else {
                return Err(invalid_plan(
                    "Record 1–15 seconds",
                    Some("Give seconds as a whole number."),
                ));
            };
            Some(val)
        } else {
            parse_exact_integer(obj.get("seconds"))
        };

        let raw_x = obj.get("x").filter(|v| !v.is_null());
        let raw_y = obj.get("y").filter(|v| !v.is_null());
        let raw_w = obj.get("w").filter(|v| !v.is_null());
        let raw_h = obj.get("h").filter(|v| !v.is_null());

        let x = parse_finite_number(raw_x);
        let y = parse_finite_number(raw_y);
        let w = parse_finite_number(raw_w);
        let h = parse_finite_number(raw_h);

        if matches!(action, "move" | "label" | "line" | "box" | "copy_region")
            || raw_x.is_some()
            || raw_y.is_some()
        {
            let ok = x.is_some_and(|n| (0.0..=1000.0).contains(&n))
                && y.is_some_and(|n| (0.0..=1000.0).contains(&n));
            if !ok {
                return Err(invalid_position("Invalid position"));
            }
        }

        if matches!(action, "box" | "line" | "copy_region") {
            let valid_size = w.is_some_and(|n| n > 0.0)
                && h.is_some_and(|n| n > 0.0)
                && x.unwrap_or(0.0) + w.unwrap_or(0.0) <= 1000.0
                && y.unwrap_or(0.0) + h.unwrap_or(0.0) <= 1000.0;
            if !valid_size {
                if action == "copy_region" && (raw_w.is_none() || raw_h.is_none()) {
                    return Err(invalid_position("Invalid region"));
                }
                return Err(invalid_plan(
                    "Invalid region",
                    Some(
                        "Give x, y, w and h from 0 to 1000, with w and h above 0 and the whole region inside the image.",
                    ),
                ));
            }
        }

        let effect = obj
            .get("effect")
            .and_then(Value::as_str)
            .map(str::to_string);

        steps.push(DesktopStep {
            action: action.to_string(),
            x,
            y,
            w,
            h,
            text,
            dy,
            seconds,
            effect,
            ref_id: None,
        });
    }

    if steps
        .iter()
        .any(|s| !s.effect.as_deref().is_some_and(|e| EFFECTS.contains(&e)))
    {
        return Err(invalid_effect());
    }

    // A click without coordinates lands wherever the pointer is. If it names a target without a
    // prior move in the same look window, ask the model for coordinates.
    let mut moved = false;
    let look_end = next_look(&steps);
    for step in &steps[..look_end] {
        let named = step.text.as_deref().is_some_and(|t| !t.trim().is_empty());
        if step.action.contains("click") && step.x.is_none() && named && !moved {
            return Err(invalid_position("Invalid position"));
        }
        moved = moved || step.action == "move";
    }

    Ok(steps)
}

/// Builds the Gemini Live `desktop` [`WireTool`] schema (never includes `"zoom"`).
pub fn build_gemini_tool(
    control_refs: bool,
    has_observe_and_bind: bool,
    platform: Platform,
) -> WireTool {
    let supports_refs = control_refs && has_observe_and_bind;
    let mut schema = desktop_tool_schema(supports_refs, "", platform);
    let name = schema
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or(DESKTOP_TOOL_NAME)
        .to_string();
    let description = schema
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let parameters = schema
        .get_mut("parameters")
        .map(Value::take)
        .unwrap_or(Value::Null);
    WireTool::function(name, description, parameters)
}

fn is_ascii_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn contains_not_sent_word_bounded(text: &str) -> bool {
    let bytes = text.as_bytes();
    const NEEDLE: &[u8] = b"not sent";
    if bytes.len() < NEEDLE.len() {
        return false;
    }
    for idx in 0..=bytes.len() - NEEDLE.len() {
        if bytes[idx..idx + NEEDLE.len()].eq_ignore_ascii_case(NEEDLE) {
            let before_ok = idx == 0 || !is_ascii_word_byte(bytes[idx - 1]);
            let after_idx = idx + NEEDLE.len();
            let after_ok = after_idx == bytes.len() || !is_ascii_word_byte(bytes[after_idx]);
            if before_ok && after_ok {
                return true;
            }
        }
    }
    false
}

/// Configuration for a [`GeminiLiveController`] session.
#[derive(Debug, Clone)]
pub struct GeminiConfig {
    pub protocol: WireProtocol,
    pub api_key: String,
    pub model: String,
    pub preferences: String,
    pub language: String,
    pub platform: Platform,
    pub control_refs: bool,
    pub base_instructions: Option<String>,
    pub endpoint_url: Option<String>,
    pub frame_interval: Duration,
    pub handshake_timeout: Duration,
    pub setup_timeout: Duration,
    pub handshake_retry_delay: Duration,
    pub turn_deadline: Duration,
}

impl GeminiConfig {
    /// Creates a direct Google Gemini Live configuration with standard timeouts and default model.
    pub fn google(api_key: impl Into<String>) -> Self {
        Self {
            protocol: WireProtocol::Google,
            api_key: api_key.into(),
            model: GOOGLE_LIVE_MODELS[0].to_string(),
            preferences: String::new(),
            language: "auto".to_string(),
            platform: Platform::current(),
            control_refs: false,
            base_instructions: None,
            endpoint_url: None,
            frame_interval: FRAME_INTERVAL,
            handshake_timeout: HANDSHAKE_TIMEOUT,
            setup_timeout: SETUP_TIMEOUT,
            handshake_retry_delay: HANDSHAKE_RETRY_DELAY,
            turn_deadline: TURN_DEADLINE,
        }
    }

    /// Creates an OpenRouter Gemini Live configuration with standard timeouts and default model.
    pub fn openrouter(api_key: impl Into<String>) -> Self {
        Self {
            protocol: WireProtocol::OpenRouter,
            api_key: api_key.into(),
            model: OPENROUTER_LIVE_MODELS[0].to_string(),
            preferences: String::new(),
            language: "auto".to_string(),
            platform: Platform::current(),
            control_refs: false,
            base_instructions: None,
            endpoint_url: None,
            frame_interval: FRAME_INTERVAL,
            handshake_timeout: HANDSHAKE_TIMEOUT,
            setup_timeout: SETUP_TIMEOUT,
            handshake_retry_delay: HANDSHAKE_RETRY_DELAY,
            turn_deadline: TURN_DEADLINE,
        }
    }

    /// Validates model allowlist and API key prefix rules matching `Gemini`'s constructor.
    pub fn validate(&self) -> Result<(), ProviderError> {
        let direct = self.protocol == WireProtocol::Google;
        if !is_supported_live_model(self.protocol, &self.model) {
            return Err(ProviderError::Config(
                "Choose a Gemini Live model in Settings.".to_string(),
            ));
        }
        if self.api_key.is_empty()
            || (!direct && !self.api_key.starts_with("sk-or-"))
            || (direct && self.api_key.starts_with("sk-"))
        {
            return Err(ProviderError::Config(if direct {
                "Add a Google Gemini API key in Settings.".to_string()
            } else {
                "Add an OpenRouter API key in Settings.".to_string()
            }));
        }
        Ok(())
    }
}

/// Inbound event emitted by a [`LiveSocket`] transport to [`GeminiLiveController`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SocketEvent {
    /// Opening WebSocket handshake succeeded.
    Open,
    /// Received a UTF-8 JSON message frame (text or binary).
    Message(String),
    /// Received a binary frame that is not valid UTF-8.
    InvalidBinary,
    /// Transport encountered a network, DNS, TLS, or timeout error.
    Error(ConnectionErrorInfo),
    /// Server rejected the WebSocket upgrade with an unexpected HTTP status code.
    UnexpectedResponse(u16),
    /// WebSocket closed with an optional close code and reason string.
    Close { code: Option<u16>, reason: String },
}

/// Outbound handle for an active WebSocket connection.
pub trait LiveSocket: Send + Sync + 'static {
    /// Sends a serialized JSON text message if the socket is open.
    fn send_text(&self, json: String) -> Result<(), ConnectionErrorInfo>;

    /// Approximate unsent outbound backlog in bytes (used to cap live audio upload lag).
    fn buffered_amount(&self) -> usize {
        0
    }

    /// Closes the socket immediately.
    fn close(&self);
}

/// Factory that creates a fresh WebSocket connection for initial connect, handshake retry,
/// and idle session renewal.
pub trait SocketFactory: Send + Sync + 'static {
    /// Initiates a connection to `url` with `headers` and `handshake_timeout`.
    fn connect(
        &self,
        url: &str,
        headers: &[(String, String)],
        handshake_timeout: Duration,
    ) -> (Arc<dyn LiveSocket>, mpsc::UnboundedReceiver<SocketEvent>);
}

/// Builds a validated `tokio-tungstenite` HTTP upgrade request from URL and optional headers.
pub fn build_ws_request(
    ws_url: &str,
    headers: &[(String, String)],
) -> Result<Request<()>, ProviderError> {
    let url = reqwest::Url::parse(ws_url)
        .map_err(|_| ProviderError::Config("Invalid Gemini Live URL".into()))?;
    if !url.has_host()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
        || !(url.scheme() == "wss"
            || (url.scheme() == "ws"
                && matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"))))
    {
        return Err(ProviderError::Config(
            "Gemini Live requires WSS or a loopback socket".into(),
        ));
    }
    let mut request = ws_url
        .into_client_request()
        .map_err(|_| ProviderError::Config("Invalid Gemini Live URL".into()))?;
    for (name, value) in headers {
        let header_name = HeaderName::from_bytes(name.as_bytes())
            .map_err(|_| ProviderError::Config("Invalid Gemini Live header name".into()))?;
        let mut header_value = HeaderValue::from_str(value)
            .map_err(|_| ProviderError::Config("Invalid Gemini Live header value".into()))?;
        if name.eq_ignore_ascii_case("authorization") {
            header_value.set_sensitive(true);
        }
        request.headers_mut().insert(header_name, header_value);
    }
    Ok(request)
}

/// Classifies a `tokio-tungstenite` error into a sanitized [`SocketEvent`].
pub fn classify_tungstenite_error(error: &tungstenite::Error) -> SocketEvent {
    match error {
        tungstenite::Error::Http(resp) => SocketEvent::UnexpectedResponse(resp.status().as_u16()),
        tungstenite::Error::Tls(_) => SocketEvent::Error(ConnectionErrorInfo::new(
            Some("CERT_UNTRUSTED"),
            None::<&str>,
        )),
        tungstenite::Error::Io(io_err) => {
            use std::io::ErrorKind;
            let code = match io_err.kind() {
                ErrorKind::TimedOut => Some("ETIMEDOUT"),
                ErrorKind::ConnectionRefused => Some("ECONNREFUSED"),
                ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted => Some("ECONNRESET"),
                ErrorKind::NotFound => Some("ENOTFOUND"),
                ErrorKind::HostUnreachable => Some("EHOSTUNREACH"),
                ErrorKind::NetworkUnreachable => Some("ENETUNREACH"),
                ErrorKind::NetworkDown => Some("ENETDOWN"),
                _ => None,
            };
            SocketEvent::Error(ConnectionErrorInfo::new(code, None::<&str>))
        }
        _ => SocketEvent::Error(ConnectionErrorInfo::default()),
    }
}

struct TungsteniteLiveSocket {
    outbound_tx: mpsc::UnboundedSender<String>,
    buffered_bytes: Arc<AtomicUsize>,
    open: Arc<AtomicBool>,
    closed: Arc<AtomicBool>,
    close_notify: Arc<Notify>,
}

impl LiveSocket for TungsteniteLiveSocket {
    fn send_text(&self, json: String) -> Result<(), ConnectionErrorInfo> {
        if self.closed.load(Ordering::Acquire) || !self.open.load(Ordering::Acquire) {
            return Ok(());
        }
        let len = json.len();
        self.buffered_bytes.fetch_add(len, Ordering::AcqRel);
        if self.outbound_tx.send(json).is_err() {
            self.buffered_bytes.fetch_sub(len, Ordering::AcqRel);
        }
        Ok(())
    }

    fn buffered_amount(&self) -> usize {
        self.buffered_bytes.load(Ordering::Acquire)
    }

    fn close(&self) {
        if !self.closed.swap(true, Ordering::AcqRel) {
            self.open.store(false, Ordering::Release);
            self.close_notify.notify_waiters();
        }
    }
}

/// Production [`SocketFactory`] backed by `tokio-tungstenite`.
#[derive(Debug, Default, Clone, Copy)]
pub struct TungsteniteSocketFactory;

impl SocketFactory for TungsteniteSocketFactory {
    fn connect(
        &self,
        url: &str,
        headers: &[(String, String)],
        handshake_timeout: Duration,
    ) -> (Arc<dyn LiveSocket>, mpsc::UnboundedReceiver<SocketEvent>) {
        let (event_tx, event_rx) = mpsc::unbounded_channel();
        let (outbound_tx, mut outbound_rx) = mpsc::unbounded_channel::<String>();
        let buffered_bytes = Arc::new(AtomicUsize::new(0));
        let open = Arc::new(AtomicBool::new(false));
        let closed = Arc::new(AtomicBool::new(false));
        let close_notify = Arc::new(Notify::new());

        let socket = Arc::new(TungsteniteLiveSocket {
            outbound_tx,
            buffered_bytes: Arc::clone(&buffered_bytes),
            open: Arc::clone(&open),
            closed: Arc::clone(&closed),
            close_notify: Arc::clone(&close_notify),
        });

        let url_owned = url.to_string();
        let headers_owned = headers.to_vec();
        let open_flag = Arc::clone(&open);
        let closed_flag = Arc::clone(&closed);
        let close_sig = Arc::clone(&close_notify);
        let buffered = Arc::clone(&buffered_bytes);

        tokio::spawn(async move {
            skyproto::transport::ensure_crypto_provider();
            let request = match build_ws_request(&url_owned, &headers_owned) {
                Ok(req) => req,
                Err(_) => {
                    let _ = event_tx.send(SocketEvent::Error(ConnectionErrorInfo::default()));
                    return;
                }
            };

            let connect_fut =
                tokio::time::timeout(handshake_timeout, tokio_tungstenite::connect_async(request));
            let stream = tokio::select! {
                _ = close_sig.notified() => return,
                res = connect_fut => match res {
                    Ok(Ok((ws_stream, _))) => ws_stream,
                    Ok(Err(err)) => {
                        let _ = event_tx.send(classify_tungstenite_error(&err));
                        return;
                    }
                    Err(_) => {
                        let _ = event_tx.send(SocketEvent::Error(ConnectionErrorInfo::new(
                            None::<&str>,
                            Some("Opening handshake has timed out"),
                        )));
                        return;
                    }
                }
            };

            if closed_flag.load(Ordering::Acquire) {
                return;
            }
            open_flag.store(true, Ordering::Release);
            let _ = event_tx.send(SocketEvent::Open);

            let (mut ws_sink, mut ws_source) = stream.split();

            let writer_closed = Arc::clone(&closed_flag);
            let writer_close_sig = Arc::clone(&close_sig);
            let writer_tx = event_tx.clone();
            let writer_buf = Arc::clone(&buffered);
            let writer = tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = writer_close_sig.notified() => {
                            let _ = ws_sink.close().await;
                            break;
                        }
                        maybe_text = outbound_rx.recv() => {
                            let Some(text) = maybe_text else {
                                let _ = ws_sink.close().await;
                                break;
                            };
                            let len = text.len();
                            let res = ws_sink.send(Message::Text(text.into())).await;
                            writer_buf.fetch_sub(len, Ordering::AcqRel);
                            if let Err(err) = res {
                                if !writer_closed.load(Ordering::Acquire) {
                                    let _ = writer_tx.send(classify_tungstenite_error(&err));
                                }
                                break;
                            }
                        }
                    }
                }
            });

            loop {
                tokio::select! {
                    _ = close_sig.notified() => break,
                    maybe_frame = ws_source.next() => {
                        match maybe_frame {
                            Some(Ok(Message::Text(text))) => {
                                let _ = event_tx.send(SocketEvent::Message(text.to_string()));
                            }
                            Some(Ok(Message::Binary(bytes))) => {
                                match String::from_utf8(bytes.to_vec()) {
                                    Ok(text) => {
                                        let _ = event_tx.send(SocketEvent::Message(text));
                                    }
                                    Err(_) => {
                                        let _ = event_tx.send(SocketEvent::InvalidBinary);
                                    }
                                }
                            }
                            Some(Ok(Message::Close(frame))) => {
                                let (code, reason) = match frame {
                                    Some(f) => (Some(u16::from(f.code)), f.reason.to_string()),
                                    None => (None, String::new()),
                                };
                                let _ = event_tx.send(SocketEvent::Close { code, reason });
                                break;
                            }
                            Some(Ok(Message::Ping(_) | Message::Pong(_) | Message::Frame(_))) => {}
                            Some(Err(err)) => {
                                if !closed_flag.load(Ordering::Acquire) {
                                    let _ = event_tx.send(classify_tungstenite_error(&err));
                                }
                                break;
                            }
                            None => {
                                if !closed_flag.load(Ordering::Acquire) {
                                    let _ = event_tx.send(SocketEvent::Close {
                                        code: None,
                                        reason: String::new(),
                                    });
                                }
                                break;
                            }
                        }
                    }
                }
            }

            open_flag.store(false, Ordering::Release);
            closed_flag.store(true, Ordering::Release);
            close_sig.notify_waiters();
            writer.abort();
        });

        (socket, event_rx)
    }
}

/// One-use bound step invoker returned by [`GeminiHost::bind_frame`].
///
/// Mirrors the callable returned by `bind(frame)` in `opensky/app/gemini.js`, including optional
/// `forComparison` normalization (for `click_control` duplicate detection) and `unsent()` status.
pub trait BoundInvoker: Send + Sync + 'static {
    /// Executes `steps` against the bound frame snapshot.
    fn invoke(&self, steps: Vec<DesktopStep>) -> BoxFuture<'_, Result<String, String>>;

    /// Normalizes `steps` for duplicate comparison across calls (e.g., mapping `click_control`
    /// refs from fresh snapshots to comparable coordinates).
    fn for_comparison(&self, steps: &[DesktopStep]) -> Vec<DesktopStep> {
        steps.to_vec()
    }

    /// Returns `true` if the most recent `invoke` sent no input (e.g., target moved or skipped).
    fn unsent(&self) -> bool {
        false
    }
}

/// Host callbacks required by [`GeminiLiveController`] to capture screens, run desktop steps,
/// perform optional accessibility/OCR observation, and surface UI updates.
pub trait GeminiHost: Send + Sync + 'static {
    /// Captures the latest screenshot as a JPEG data URL (`data:image/jpeg;base64,...`).
    ///
    /// `background` is `true` while continuous voice video is active; `active_turn` is `true`
    /// while a user request is currently in progress.
    fn frame(
        &self,
        background: bool,
        active_turn: bool,
    ) -> BoxFuture<'_, Result<Option<String>, String>>;

    /// Monotonic display/monitor version used to reject stale frames with identical pixels.
    fn display_version(&self) -> u64 {
        0
    }

    /// Pre-observation hook called when a turn starts or right before post-action capture.
    fn arm(&self) {}

    /// Optional hook called when a turn starts (`prepare?.()` in `gemini.js`).
    fn prepare(&self) {}

    /// Cancels any in-flight desktop input (called on barge-in and interrupt).
    fn cancel(&self) {}

    /// Reports live status text (e.g. `"Thinking…"` or streamed output transcript).
    fn status(&self, text: &str);

    /// Reports the first non-empty output transcript chunk for a fresh turn before audio finishes.
    fn preview(&self, _text: &str) {}

    /// Reports completion of a turn.
    fn done(&self, reply: &str);

    /// Reports a dropped turn with no model output and zero completed rounds.
    ///
    /// `quiet` is `true` when there were no spoken/typed words (background noise only).
    fn missed(&self, _quiet: bool) {}

    /// Reports a fatal session error after closing the session.
    fn error(&self, message: &str);

    /// Reports session cost in USD (`openrouter.session.cost`).
    fn cost(&self, _usd: f64) {}

    /// Optional localization hook (`tr` in `gemini.js`).
    fn translate(&self, message: &str) -> String {
        message.to_string()
    }

    /// Whether this host implements [`GeminiHost::observe`].
    fn supports_observe(&self) -> bool {
        false
    }

    /// Optional accessibility/control observation hook.
    ///
    /// `share` is `true` when the returned hint may be sent to the provider, and `false` for the
    /// initial local lookup on a voice turn.
    fn observe(&self, _frame: &str, _share: bool) -> BoxFuture<'_, Result<Option<String>, String>> {
        Box::pin(async { Ok(None) })
    }

    /// Whether this host binds each view to a [`BoundInvoker`].
    fn supports_bind(&self) -> bool {
        false
    }

    /// Binds `frame` to a one-use [`BoundInvoker`].
    fn bind_frame(&self, _frame: &str) -> Option<Arc<dyn BoundInvoker>> {
        None
    }

    /// Executes validated steps directly when [`GeminiHost::supports_bind`] is `false`.
    fn act(&self, steps: Vec<DesktopStep>) -> BoxFuture<'_, Result<String, String>>;

    /// Reads OCR words from `frame` for pointing/highlight refinement (cached once per turn).
    fn read_words(&self, _frame: &str) -> BoxFuture<'_, Option<OcrFrameResult>> {
        Box::pin(async { None })
    }

    /// Returns `true` if [`GeminiHost::find_label`] provides a custom label matcher instead of
    /// using [`GeminiHost::read_words`] + [`match_label`].
    fn has_custom_find_label(&self) -> bool {
        false
    }

    /// Optional custom label matcher overriding `read_words` + `match_label`.
    fn find_label(&self, _frame: &str, _target: &str) -> BoxFuture<'_, Option<LabelPoint>> {
        Box::pin(async { None })
    }
}

struct ScreenInner {
    previous: Option<String>,
    version: u64,
    last_sent: Option<Instant>,
    continuous: bool,
    closed: bool,
    timer: Option<JoinHandle<()>>,
}

type FrameFn =
    Arc<dyn Fn(bool) -> BoxFuture<'static, Result<Option<String>, String>> + Send + Sync>;
type SendImageFn = Arc<dyn Fn(&str) + Send + Sync>;
type ErrorFn = Arc<dyn Fn(String) + Send + Sync>;
type DisplayVersionFn = Arc<dyn Fn() -> u64 + Send + Sync>;

/// Serialized screen capture stream with duplicate suppression, display-version tracking,
/// and 1 Hz background video cadence.
///
/// Mirrors `ScreenStream` in `opensky/app/gemini.js`.
pub struct ScreenStream {
    frame_fn: FrameFn,
    send_fn: SendImageFn,
    error_fn: ErrorFn,
    display_version_fn: DisplayVersionFn,
    interval: Duration,
    capture_lock: Arc<AsyncMutex<()>>,
    inner: Arc<StdMutex<ScreenInner>>,
    abort_notify: Arc<Notify>,
}

impl ScreenStream {
    /// Creates a new [`ScreenStream`].
    pub fn new(
        frame_fn: FrameFn,
        send_fn: SendImageFn,
        error_fn: ErrorFn,
        display_version_fn: DisplayVersionFn,
        interval: Duration,
    ) -> Arc<Self> {
        Arc::new(Self {
            frame_fn,
            send_fn,
            error_fn,
            display_version_fn,
            interval,
            capture_lock: Arc::new(AsyncMutex::new(())),
            inner: Arc::new(StdMutex::new(ScreenInner {
                previous: None,
                version: 0,
                last_sent: None,
                continuous: false,
                closed: false,
                timer: None,
            })),
            abort_notify: Arc::new(Notify::new()),
        })
    }

    /// Stops any scheduled background capture and clears the cached frame.
    pub fn close(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.closed = true;
        inner.previous = None;
        if let Some(timer) = inner.timer.take() {
            timer.abort();
        }
        self.abort_notify.notify_waiters();
    }

    /// Enables or disables continuous background capture.
    pub fn set_continuous(&self, continuous: bool) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.continuous = continuous;
    }

    /// Returns the most recently accepted data-URL frame.
    pub fn previous_frame(&self) -> Option<String> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .previous
            .clone()
    }

    /// Returns the display version recorded alongside [`Self::previous_frame`].
    pub fn version(&self) -> u64 {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).version
    }

    /// Returns the current display version from the underlying host callback.
    pub fn current_display_version(&self) -> u64 {
        (self.display_version_fn)()
    }

    /// Returns the instant the last background video frame was sent.
    pub fn last_sent(&self) -> Option<Instant> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_sent
    }

    /// Returns `true` if a background timer is currently scheduled.
    pub fn has_timer(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .timer
            .is_some()
    }

    /// Captures one frame (serialized one-at-a-time).
    ///
    /// When `inline` is `true`, returns the base64 JPEG payload (without the data-URL prefix)
    /// for inclusion in an ordered Google `clientContent` turn. When `inline` is `false`,
    /// suppresses unchanged frames, respects the 1 Hz rate limit, and transmits changed frames
    /// via `send_fn`.
    pub async fn update(self: &Arc<Self>, inline: bool) -> Result<Option<String>, String> {
        let result = self.update_once(inline, true).await;
        self.schedule_next();
        result
    }

    async fn update_once(
        self: &Arc<Self>,
        inline: bool,
        cancel_existing_timer: bool,
    ) -> Result<Option<String>, String> {
        let _guard = self.capture_lock.lock().await;
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.closed {
                return Ok(None);
            }
            if cancel_existing_timer && let Some(timer) = inner.timer.take() {
                timer.abort();
            }
        }

        self.capture(inline).await
    }

    fn schedule_next(self: &Arc<Self>) {
        let should_schedule = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            !inner.closed && inner.continuous
        };
        if !should_schedule {
            return;
        }
        let me = Arc::clone(self);
        let delay = self.interval;
        let handle = tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = tokio::time::sleep(delay) => {
                        if let Err(err) = me.update_once(false, false).await {
                            let closed = me.inner.lock().unwrap_or_else(|e| e.into_inner()).closed;
                            if !closed {
                                (me.error_fn)(err);
                            }
                        }
                        let mut inner = me.inner.lock().unwrap_or_else(|e| e.into_inner());
                        if inner.closed || !inner.continuous {
                            inner.timer = None;
                            break;
                        }
                    }
                    _ = me.abort_notify.notified() => {
                        let mut inner = me.inner.lock().unwrap_or_else(|e| e.into_inner());
                        inner.timer = None;
                        break;
                    }
                }
            }
        });
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.closed {
            handle.abort();
        } else {
            inner.timer = Some(handle);
        }
    }

    async fn capture(&self, inline: bool) -> Result<Option<String>, String> {
        let continuous = self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .continuous;
        let mut frame = (self.frame_fn)(continuous).await?;

        if inline {
            let Some(data_url) = frame else {
                if self.inner.lock().unwrap_or_else(|e| e.into_inner()).closed {
                    return Ok(None);
                }
                return Err("Missing Gemini Live screen frame.".to_string());
            };
            let ver = (self.display_version_fn)();
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.closed {
                return Ok(None);
            }
            if !data_url.starts_with(JPEG_DATA_URL_PREFIX) {
                return Err("Missing Gemini Live screen frame.".to_string());
            }
            let payload = data_url[JPEG_DATA_URL_PREFIX.len()..].to_string();
            inner.previous = Some(data_url);
            inner.version = ver;
            return Ok(Some(payload));
        }

        let (closed, unchanged, wait) = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let ver = (self.display_version_fn)();
            let unchanged = inner.previous == frame && inner.version == ver;
            let wait = inner
                .last_sent
                .and_then(|last| self.interval.checked_sub(last.elapsed()));
            (inner.closed, unchanged, wait)
        };

        if closed || frame.as_deref().is_none_or(str::is_empty) || unchanged {
            return Ok(None);
        }

        if let Some(remaining) = wait
            && !remaining.is_zero()
        {
            tokio::select! {
                _ = tokio::time::sleep(remaining) => {}
                _ = self.abort_notify.notified() => return Ok(None),
            }
            let (is_closed, cont) = {
                let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                (inner.closed, inner.continuous)
            };
            if is_closed {
                return Ok(None);
            }
            frame = (self.frame_fn)(cont).await?;
        }

        let (closed_after, unchanged_after) = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let ver = (self.display_version_fn)();
            (
                inner.closed,
                inner.previous == frame && inner.version == ver,
            )
        };
        let Some(data_url) = frame.filter(|f| !f.is_empty()) else {
            return Ok(None);
        };
        if closed_after || unchanged_after {
            return Ok(None);
        }
        let Some(payload) = data_url.strip_prefix(JPEG_DATA_URL_PREFIX) else {
            return Err("Gemini Live needs a JPEG screen frame.".to_string());
        };

        (self.send_fn)(payload);
        let ver = (self.display_version_fn)();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !inner.closed {
            inner.last_sent = Some(Instant::now());
            inner.previous = Some(data_url);
            inner.version = ver;
        }
        Ok(None)
    }
}

struct TurnOcrCache {
    frame: Arc<String>,
    rx: watch::Receiver<Option<Option<OcrFrameResult>>>,
    task: Option<JoinHandle<()>>,
}

struct CustomLabelTask {
    rx: watch::Receiver<Option<Option<LabelPoint>>>,
    task: Option<JoinHandle<()>>,
}

#[derive(Clone)]
enum LabelLookup {
    Ocr {
        rx: watch::Receiver<Option<Option<OcrFrameResult>>>,
        target: String,
    },
    Custom {
        rx: watch::Receiver<Option<Option<LabelPoint>>>,
    },
}

struct TurnState {
    id: u64,
    rounds: usize,
    again: u32,
    reply: String,
    written: Option<String>,
    written_overflow: bool,
    splits: BTreeSet<usize>,
    pacing_ms: u64,
    preparing: bool,
    observed: bool,
    answered: bool,
    tool_turn: bool,
    handed: bool,
    previewed: bool,
    corrected: bool,
    skipped: bool,
    partly: bool,
    pending: Option<HashSet<String>>,
    asked: Option<String>,
    heard: Option<String>,
    builtin: Option<DesktopStep>,
    target: Option<String>,
    request_frame: Option<String>,
    request_version: Option<u64>,
    previous: Option<Vec<Vec<DesktopStep>>>,
    invoke: Option<Arc<dyn BoundInvoker>>,
    ocr: Option<TurnOcrCache>,
    custom_label: Option<CustomLabelTask>,
    abort_notify: Arc<Notify>,
}

impl TurnState {
    fn new(id: u64) -> Self {
        Self {
            id,
            rounds: 0,
            again: 0,
            reply: String::new(),
            written: None,
            written_overflow: false,
            splits: BTreeSet::new(),
            pacing_ms: 0,
            preparing: false,
            observed: false,
            answered: false,
            tool_turn: false,
            handed: false,
            previewed: false,
            corrected: false,
            skipped: false,
            partly: false,
            pending: None,
            asked: None,
            heard: None,
            builtin: None,
            target: None,
            request_frame: None,
            request_version: None,
            previous: None,
            invoke: None,
            ocr: None,
            custom_label: None,
            abort_notify: Arc::new(Notify::new()),
        }
    }

    fn abort(&mut self) {
        self.abort_notify.notify_waiters();
        if let Some(mut ocr) = self.ocr.take()
            && let Some(task) = ocr.task.take()
        {
            task.abort();
        }
        if let Some(mut custom) = self.custom_label.take()
            && let Some(task) = custom.task.take()
        {
            task.abort();
        }
    }
}

impl Drop for TurnState {
    fn drop(&mut self) {
        self.abort();
    }
}

struct ActiveSocket {
    id: u64,
    handle: Arc<dyn LiveSocket>,
    opened: bool,
    retry_allowed: bool,
    reader_task: Option<JoinHandle<()>>,
}

struct SessionState {
    closed: bool,
    ready: bool,
    streaming: bool,
    speaking: bool,
    renew: bool,
    loud: u32,
    handle: Option<String>,
    seen: HashSet<String>,
    next_socket_id: u64,
    socket: Option<ActiveSocket>,
    setup_timeout: Option<JoinHandle<()>>,
    connecting: bool,
    connect_attempt_id: u64,
    connect_waiters: Vec<oneshot::Sender<Result<(), String>>>,
    retry_task: Option<JoinHandle<()>>,
    screen: Option<Arc<ScreenStream>>,
    next_turn_id: u64,
    turn: Option<TurnState>,
    turn_timer: Option<JoinHandle<()>>,
}

impl SessionState {
    fn new() -> Self {
        Self {
            closed: false,
            ready: false,
            streaming: false,
            speaking: false,
            renew: false,
            loud: 0,
            handle: None,
            seen: HashSet::new(),
            next_socket_id: 0,
            socket: None,
            setup_timeout: None,
            connecting: false,
            connect_attempt_id: 0,
            connect_waiters: Vec::new(),
            retry_task: None,
            screen: None,
            next_turn_id: 0,
            turn: None,
            turn_timer: None,
        }
    }
}

struct ExecutePlan {
    turn_id: u64,
    calls: Vec<WireToolCall>,
    batches: Vec<Vec<DesktopStep>>,
    wrong: Option<(String, Option<String>)>,
    repeat: bool,
    single: bool,
    partly: bool,
    target: Option<String>,
    label_lookup: Option<LabelLookup>,
    abort_notify: Arc<Notify>,
}

enum ReceiveAsyncWork {
    Execute(ExecutePlan),
    Again(u64),
}

/// Async Gemini Live session controller supporting both direct Google `BidiGenerateContent`
/// and OpenRouter alpha Realtime transports.
pub struct GeminiLiveController<H: GeminiHost> {
    config: GeminiConfig,
    wire: GeminiWire,
    direct: bool,
    host: Arc<H>,
    socket_factory: Arc<dyn SocketFactory>,
    state: Arc<StdMutex<SessionState>>,
}

impl<H: GeminiHost> Clone for GeminiLiveController<H> {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            wire: self.wire.clone(),
            direct: self.direct,
            host: Arc::clone(&self.host),
            socket_factory: Arc::clone(&self.socket_factory),
            state: Arc::clone(&self.state),
        }
    }
}

impl<H: GeminiHost> GeminiLiveController<H> {
    /// Creates a new controller using the production [`TungsteniteSocketFactory`].
    pub fn new(config: GeminiConfig, host: Arc<H>) -> Result<Self, ProviderError> {
        Self::with_socket_factory(config, host, Arc::new(TungsteniteSocketFactory))
    }

    /// Creates a new controller with a custom [`SocketFactory`] (for proxies or deterministic tests).
    pub fn with_socket_factory(
        config: GeminiConfig,
        host: Arc<H>,
        socket_factory: Arc<dyn SocketFactory>,
    ) -> Result<Self, ProviderError> {
        config.validate()?;
        let direct = config.protocol == WireProtocol::Google;
        let has_observe_and_bind = host.supports_observe() && host.supports_bind();
        let tool = build_gemini_tool(config.control_refs, has_observe_and_bind, config.platform);
        let base = config
            .base_instructions
            .clone()
            .unwrap_or_else(default_base_instructions);
        let wire = match config.protocol {
            WireProtocol::Google => GeminiWire::google_with_instructions(
                &config.api_key,
                &config.model,
                &base,
                &config.preferences,
                Some(tool),
            ),
            WireProtocol::OpenRouter => GeminiWire::openrouter_with_instructions(
                &config.api_key,
                &config.model,
                &base,
                &config.preferences,
                Some(tool),
            ),
        };

        Ok(Self {
            config,
            wire,
            direct,
            host,
            socket_factory,
            state: Arc::new(StdMutex::new(SessionState::new())),
        })
    }

    /// Returns the underlying wire framer.
    pub fn wire(&self) -> &GeminiWire {
        &self.wire
    }

    /// Expected PCM16 sample rate in Hz (`16000` for Google, `24000` for OpenRouter).
    pub fn sample_rate_hz(&self) -> u32 {
        self.wire.sample_rate_hz()
    }

    /// Returns `true` for direct Google Gemini Live, `false` for OpenRouter.
    pub fn is_direct(&self) -> bool {
        self.direct
    }

    /// Returns `true` when session setup has completed and the session is ready for media/turns.
    pub fn is_ready(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).ready
    }

    /// Returns `true` once the controller has been permanently closed.
    pub fn is_closed(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).closed
    }

    /// Returns `true` while a user turn is active.
    pub fn has_active_turn(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .turn
            .is_some()
    }

    /// Returns `true` while a turn inactivity deadline timer is armed.
    pub fn has_turn_timer(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .turn_timer
            .is_some()
    }

    /// Returns the latest Google session resumption handle, if any.
    pub fn resumption_handle(&self) -> Option<String> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .handle
            .clone()
    }

    /// Returns the active [`ScreenStream`] once ready.
    pub fn screen(&self) -> Option<Arc<ScreenStream>> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .screen
            .clone()
    }

    /// Connects and waits until session setup completes (alias for [`Self::connect`]).
    pub async fn voice_ready(&self) -> Result<(), String> {
        self.connect().await
    }

    /// Connects (or joins an in-flight connection) and resolves once the session is ready.
    pub async fn connect(&self) -> Result<(), String> {
        let rx_opt = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.closed || st.ready {
                return Ok(());
            }
            let (tx, rx) = oneshot::channel();
            st.connect_waiters.push(tx);
            if !st.connecting {
                st.connecting = true;
                st.connect_attempt_id += 1;
                let attempt_id = st.connect_attempt_id;
                drop(st);
                self.open_socket(attempt_id, true);
            }
            Some(rx)
        };

        if let Some(rx) = rx_opt {
            match rx.await {
                Ok(res) => res,
                Err(_) => Ok(()),
            }
        } else {
            Ok(())
        }
    }

    fn resolved_url(&self) -> &str {
        self.config
            .endpoint_url
            .as_deref()
            .unwrap_or_else(|| self.wire.url())
    }

    fn open_socket(&self, attempt_id: u64, retry_allowed: bool) {
        let (socket_id, handle, mut event_rx) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.closed || st.connect_attempt_id != attempt_id {
                return;
            }
            st.next_socket_id += 1;
            let socket_id = st.next_socket_id;
            let (handle, event_rx) = self.socket_factory.connect(
                self.resolved_url(),
                self.wire.headers(),
                self.config.handshake_timeout,
            );
            st.socket = Some(ActiveSocket {
                id: socket_id,
                handle: Arc::clone(&handle),
                opened: false,
                retry_allowed,
                reader_task: None,
            });
            (socket_id, handle, event_rx)
        };

        // Arm setup completion timeout (15s by default).
        let timeout_me = self.clone();
        let timeout_dur = self.config.setup_timeout;
        let timeout_handle = tokio::spawn(async move {
            tokio::time::sleep(timeout_dur).await;
            timeout_me.fail_for_socket(socket_id, "Gemini Live connection timed out.");
        });

        let reader_me = self.clone();
        let reader_handle = tokio::spawn(async move {
            while let Some(ev) = event_rx.recv().await {
                if !reader_me.is_current_socket(socket_id) {
                    break;
                }
                match ev {
                    SocketEvent::Open => {
                        let should_setup = {
                            let mut st = reader_me.state.lock().unwrap_or_else(|e| e.into_inner());
                            if st.closed {
                                false
                            } else if let Some(sock) =
                                st.socket.as_mut().filter(|s| s.id == socket_id)
                            {
                                sock.opened = true;
                                reader_me.direct
                            } else {
                                false
                            }
                        };
                        if should_setup {
                            reader_me.send_setup();
                        }
                    }
                    SocketEvent::InvalidBinary => {
                        reader_me.fail_for_socket(socket_id, "Invalid Gemini Live message.");
                        break;
                    }
                    SocketEvent::Message(raw) => {
                        let event = match reader_me.wire.read_str(&raw) {
                            Ok(ev) => ev,
                            Err(_) => {
                                reader_me
                                    .fail_for_socket(socket_id, "Invalid Gemini Live message.");
                                break;
                            }
                        };
                        if event.error {
                            reader_me.fail_for_socket(
                                socket_id,
                                if event.limit { LIMIT_REACHED } else { STOPPED },
                            );
                            break;
                        }
                        if event.setup {
                            reader_me.send_setup();
                            continue;
                        }
                        if event.ready && !reader_me.is_ready() {
                            reader_me.mark_ready(socket_id);
                            continue;
                        }
                        if reader_me.is_ready() {
                            match reader_me.receive_sync(event) {
                                Ok(Some(work)) => {
                                    let worker = reader_me.clone();
                                    tokio::spawn(async move {
                                        if let Err(err) = worker.run_async_work(work).await {
                                            worker.fail_for_socket(socket_id, &err);
                                        }
                                    });
                                }
                                Ok(None) => {}
                                Err(err) => {
                                    reader_me.fail_for_socket(socket_id, &err);
                                    break;
                                }
                            }
                        }
                    }
                    SocketEvent::Error(err_info) => {
                        let (opened, retry) = {
                            let st = reader_me.state.lock().unwrap_or_else(|e| e.into_inner());
                            match st.socket.as_ref().filter(|s| s.id == socket_id) {
                                Some(s) => (s.opened, s.retry_allowed),
                                None => break,
                            }
                        };
                        match classify_socket_error(opened, retry, &err_info) {
                            SocketErrorAction::RetryHandshake => {
                                reader_me.retry_handshake(attempt_id, socket_id);
                                break;
                            }
                            SocketErrorAction::Fail {
                                message,
                                translatable,
                            } => {
                                let final_msg = if translatable {
                                    reader_me.host.translate(message)
                                } else {
                                    message.to_string()
                                };
                                reader_me.fail_for_socket(socket_id, &final_msg);
                                break;
                            }
                        }
                    }
                    SocketEvent::UnexpectedResponse(status) => {
                        let retry = {
                            let st = reader_me.state.lock().unwrap_or_else(|e| e.into_inner());
                            st.socket
                                .as_ref()
                                .filter(|s| s.id == socket_id)
                                .is_some_and(|s| s.retry_allowed)
                        };
                        if retry && status == 503 {
                            reader_me.retry_handshake(attempt_id, socket_id);
                            break;
                        }
                        let msg = unexpected_response_message(status);
                        reader_me.fail_for_socket(socket_id, &msg);
                        break;
                    }
                    SocketEvent::Close { code, reason } => {
                        if reader_me.direct
                            && code == Some(1007)
                            && let Some(loc_msg) =
                                skystrike_core::os_trouble::google_location_error(&reason)
                        {
                            let translated = reader_me.host.translate(loc_msg);
                            reader_me.fail_for_socket(socket_id, &translated);
                            break;
                        }
                        let msg = ending(code, &reason, &reader_me.config.model);
                        reader_me.fail_for_socket(socket_id, &msg);
                        break;
                    }
                }
            }
            drop(handle);
        });

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.closed || !st.socket.as_ref().is_some_and(|s| s.id == socket_id) {
            timeout_handle.abort();
            reader_handle.abort();
        } else {
            if let Some(old_timeout) = st.setup_timeout.replace(timeout_handle) {
                old_timeout.abort();
            }
            if let Some(sock) = st.socket.as_mut() {
                sock.reader_task = Some(reader_handle);
            }
        }
    }

    fn is_current_socket(&self, socket_id: u64) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        !st.closed && st.socket.as_ref().is_some_and(|s| s.id == socket_id)
    }

    fn retry_handshake(&self, attempt_id: u64, socket_id: u64) {
        let retry_delay = self.config.handshake_retry_delay;
        let old_socket = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.closed
                || st.connect_attempt_id != attempt_id
                || !st.socket.as_ref().is_some_and(|s| s.id == socket_id)
            {
                return;
            }
            if let Some(t) = st.setup_timeout.take() {
                t.abort();
            }
            if let Some(screen) = st.screen.take() {
                screen.close();
            }
            st.ready = false;
            st.socket.take()
        };

        if let Some(sock) = old_socket {
            sock.handle.close();
        }

        let me = self.clone();
        let retry_handle = tokio::spawn(async move {
            tokio::time::sleep(retry_delay).await;
            let should_open = {
                let st = me.state.lock().unwrap_or_else(|e| e.into_inner());
                !st.closed && st.connect_attempt_id == attempt_id
            };
            if should_open {
                me.open_socket(attempt_id, false);
            }
        });

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.closed || st.connect_attempt_id != attempt_id {
            retry_handle.abort();
        } else if let Some(prev) = st.retry_task.replace(retry_handle) {
            prev.abort();
        }
    }

    fn mark_ready(&self, socket_id: u64) {
        let (waiters, start_video) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.closed || st.ready || !st.socket.as_ref().is_some_and(|s| s.id == socket_id) {
                return;
            }
            if let Some(t) = st.setup_timeout.take() {
                t.abort();
            }
            st.ready = true;
            st.connecting = false;

            let host_for_frame = Arc::clone(&self.host);
            let state_for_frame = Arc::clone(&self.state);
            let frame_fn: FrameFn = Arc::new(move |background| {
                let host = Arc::clone(&host_for_frame);
                let active_turn = state_for_frame
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .turn
                    .is_some();
                Box::pin(async move { host.frame(background, active_turn).await })
            });

            let me_for_send = self.clone();
            let send_fn: SendImageFn = Arc::new(move |base64_jpeg| {
                me_for_send.send_value(&me_for_send.wire.image(base64_jpeg));
            });

            let me_for_err = self.clone();
            let error_fn: ErrorFn = Arc::new(move |msg| {
                me_for_err.fail_for_socket(socket_id, &msg);
            });

            let host_for_ver = Arc::clone(&self.host);
            let version_fn: DisplayVersionFn = Arc::new(move || host_for_ver.display_version());

            st.screen = Some(ScreenStream::new(
                frame_fn,
                send_fn,
                error_fn,
                version_fn,
                self.config.frame_interval,
            ));

            let waiters = std::mem::take(&mut st.connect_waiters);
            let start_video = st.streaming;
            (waiters, start_video)
        };

        if start_video {
            self.start_video();
        }
        for tx in waiters {
            let _ = tx.send(Ok(()));
        }
    }

    fn fail_for_socket(&self, socket_id: u64, message: &str) {
        let was_ready = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.closed || !st.socket.as_ref().is_some_and(|s| s.id == socket_id) {
                return;
            }
            st.ready
        };

        if was_ready {
            self.fail(message);
        } else {
            let waiters = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut st.connect_waiters)
            };
            for tx in waiters {
                let _ = tx.send(Err(message.to_string()));
            }
            self.disconnect(false);
        }
    }

    fn send_setup(&self) {
        let handle = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .handle
            .clone();
        let payload = self.wire.setup(handle.as_deref());
        self.send_value(&payload);
    }

    fn send_value(&self, message: &Value) {
        let sock = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.socket
                .as_ref()
                .filter(|s| s.opened)
                .map(|s| Arc::clone(&s.handle))
        };
        if let Some(handle) = sock
            && let Ok(json) = serde_json::to_string(message)
        {
            let _ = handle.send_text(json);
        }
    }

    fn start_video(&self) {
        let Some(screen) = self.screen() else {
            return;
        };
        screen.set_continuous(true);
        let me = self.clone();
        let target_screen = Arc::clone(&screen);
        tokio::spawn(async move {
            if let Err(err) = target_screen.update(false).await {
                let still_same = me
                    .screen()
                    .is_some_and(|cur| Arc::ptr_eq(&cur, &target_screen));
                if still_same {
                    me.fail(&err);
                }
            }
        });
    }

    /// Streams a 20 ms mono PCM16 audio chunk at the active wire sample rate.
    ///
    /// Starts continuous 1 Hz background video on the first accepted audio block, caps outbound
    /// upload backlog at [`MAX_UPLOAD_BACKLOG_BYTES`], and performs local loudness barge-in on
    /// OpenRouter when an assistant turn is active.
    pub fn audio(&self, bytes: &[u8]) {
        let expected_len = (self.wire.sample_rate_hz() / 25) as usize;
        let (should_start_video, stalled, check_barge) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.closed || !st.ready || bytes.len() != expected_len {
                return;
            }
            let start_video = if !st.streaming {
                st.streaming = true;
                true
            } else {
                false
            };
            let buffered = st.socket.as_ref().map_or(0, |s| s.handle.buffered_amount());
            if buffered > MAX_UPLOAD_BACKLOG_BYTES {
                (start_video, true, false)
            } else {
                let should_barge = if !self.direct && st.turn.is_some() {
                    if is_loud_pcm16(bytes) {
                        st.loud += 1;
                    } else {
                        st.loud = 0;
                    }
                    st.loud >= BARGE_LOUD_BLOCKS
                } else {
                    false
                };
                (start_video, false, should_barge)
            }
        };

        if should_start_video {
            self.start_video();
        }
        if stalled {
            self.fail("Gemini Live upload stalled. Check your connection.");
            return;
        }
        self.send_value(&self.wire.audio_pcm(bytes));
        if check_barge {
            self.barge();
        }
    }

    fn begin_turn(&self) -> u64 {
        let turn_id = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(mut old) = st.turn.take() {
                old.abort();
            }
            st.next_turn_id += 1;
            let id = st.next_turn_id;
            st.turn = Some(TurnState::new(id));
            st.loud = 0;
            id
        };
        self.host.arm();
        self.host.prepare();
        self.host.status("Thinking…");
        self.arm_deadline(turn_id);
        turn_id
    }

    /// Extends the active turn's inactivity deadline by `ms` while desktop input is pending.
    ///
    /// Count only pauses after delivered characters so stalled actions or approval prompts cannot
    /// extend the deadline indefinitely.
    pub fn typing_pause(&self, ms: u64) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(turn) = st.turn.as_mut()
            && turn.pending.is_some()
        {
            turn.pacing_ms = turn.pacing_ms.saturating_add(ms);
        }
    }

    fn arm_deadline(&self, turn_id: u64) {
        let base_deadline = self.config.turn_deadline;
        let me = self.clone();
        let timer = tokio::spawn(async move {
            let mut wait = base_deadline;
            loop {
                tokio::time::sleep(wait).await;
                let extra = {
                    let mut st = me.state.lock().unwrap_or_else(|e| e.into_inner());
                    let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) else {
                        return;
                    };
                    if turn.pacing_ms > 0 {
                        let ms = turn.pacing_ms;
                        turn.pacing_ms = 0;
                        Some(Duration::from_millis(ms))
                    } else {
                        None
                    }
                };
                if let Some(extra_dur) = extra {
                    wait = extra_dur;
                } else {
                    me.fail("Gemini Live timed out. Start again to retry.");
                    return;
                }
            }
        });

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) {
            turn.pacing_ms = 0;
            if let Some(old) = st.turn_timer.replace(timer) {
                old.abort();
            }
        } else {
            timer.abort();
        }
    }

    fn is_turn_current(&self, turn_id: u64) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        !st.closed && st.turn.as_ref().is_some_and(|t| t.id == turn_id)
    }

    /// Sends a typed user request paired with a fresh screen observation.
    pub async fn ask(&self, text: &str) -> Result<(), String> {
        if self.is_closed() {
            return Ok(());
        }
        let turn_id = self.begin_turn();
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) {
                turn.preparing = true;
            }
        }

        self.connect().await?;
        if !self.is_turn_current(turn_id) {
            return Ok(());
        }

        let Some(screen) = self.screen() else {
            return Ok(());
        };
        let data = screen.update(self.direct).await?;
        if !self.is_turn_current(turn_id) {
            return Ok(());
        }

        let frame = screen.previous_frame();
        let Some(frame) = frame.filter(|f| f.starts_with(JPEG_DATA_URL_PREFIX)) else {
            return Err("Gemini Live needs a JPEG screen frame.".to_string());
        };

        self.expect_for_turn(turn_id, text);

        let hint = if self.host.supports_observe() {
            self.host.observe(&frame, true).await?
        } else {
            None
        };
        if !self.is_turn_current(turn_id) {
            return Ok(());
        }

        let bound = if self.host.supports_bind() {
            self.host.bind_frame(&frame)
        } else {
            None
        };

        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) else {
                return Ok(());
            };
            turn.invoke = bound;
            turn.observed = true;
            turn.preparing = false;
            turn.asked = Some(text.to_string());
        }

        let prompt = match hint.as_deref().filter(|h| !h.is_empty()) {
            Some(h) => format!("{h}\n{text}"),
            None => text.to_string(),
        };
        for message in self.wire.text(&prompt, data.as_deref()) {
            self.send_value(&message);
        }
        Ok(())
    }

    fn expect_for_turn(&self, turn_id: u64, raw: &str) {
        let builtin = match_builtin_command(raw, &self.config.language);
        let target = parse_pointing_target(raw);

        enum StartLookup {
            None,
            StartOcr {
                frame: Arc<String>,
                tx: watch::Sender<Option<Option<OcrFrameResult>>>,
            },
            StartCustom {
                frame: String,
                target: String,
                tx: watch::Sender<Option<Option<LabelPoint>>>,
            },
        }

        let action = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let screen_prev = st.screen.as_ref().and_then(|s| s.previous_frame());
            let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) else {
                return;
            };
            if turn.rounds > 0 {
                return;
            }
            turn.builtin = builtin;
            turn.target = target.clone();
            let frame = turn.request_frame.clone().or(screen_prev);
            match (target, frame) {
                (Some(tgt), Some(frame)) => {
                    if self.host.has_custom_find_label() {
                        if let Some(mut old) = turn.custom_label.take()
                            && let Some(task) = old.task.take()
                        {
                            task.abort();
                        }
                        let (tx, rx) = watch::channel(None);
                        turn.custom_label = Some(CustomLabelTask { rx, task: None });
                        StartLookup::StartCustom {
                            frame,
                            target: tgt,
                            tx,
                        }
                    } else if turn.ocr.as_ref().is_none_or(|c| *c.frame != frame) {
                        if let Some(mut old) = turn.ocr.take()
                            && let Some(task) = old.task.take()
                        {
                            task.abort();
                        }
                        let (tx, rx) = watch::channel(None);
                        let frame = Arc::new(frame);
                        turn.ocr = Some(TurnOcrCache {
                            frame: Arc::clone(&frame),
                            rx,
                            task: None,
                        });
                        StartLookup::StartOcr { frame, tx }
                    } else {
                        StartLookup::None
                    }
                }
                _ => StartLookup::None,
            }
        };

        match action {
            StartLookup::None => {}
            StartLookup::StartOcr { frame, tx } => {
                let host = Arc::clone(&self.host);
                let frame_owned = Arc::clone(&frame);
                let handle = tokio::spawn(async move {
                    let res = host.read_words(&frame_owned).await;
                    let _ = tx.send(Some(res));
                });
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id)
                    && let Some(cache) = turn.ocr.as_mut().filter(|c| Arc::ptr_eq(&c.frame, &frame))
                {
                    cache.task = Some(handle);
                } else {
                    handle.abort();
                }
            }
            StartLookup::StartCustom { frame, target, tx } => {
                let host = Arc::clone(&self.host);
                let handle = tokio::spawn(async move {
                    let res = host.find_label(&frame, &target).await;
                    let _ = tx.send(Some(res));
                });
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id)
                    && let Some(custom) = turn.custom_label.as_mut()
                {
                    custom.task = Some(handle);
                } else {
                    handle.abort();
                }
            }
        }
    }

    /// Processes a normalized [`WireEvent`], awaiting any resulting tool execution or retry.
    pub async fn receive(&self, event: WireEvent) -> Result<(), String> {
        if let Some(work) = self.receive_sync(event)? {
            self.run_async_work(work).await?;
        }
        Ok(())
    }

    fn receive_sync(&self, e: WireEvent) -> Result<Option<ReceiveAsyncWork>, String> {
        if let Some(resume) = e.resume {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.handle = if resume.resumable {
                resume.new_handle
            } else {
                None
            };
        }

        if e.renew {
            {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.renew = true;
            }
            self.renew_if_idle();
            return Ok(None);
        }

        if let Some(cost) = e.cost {
            self.host.cost(cost);
        }

        if e.started {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.speaking = true;
        }

        // The picture after a step can cut Google off mid-sentence. Nobody spoke then.
        if e.interrupted && !e.started {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(turn) = st.turn.as_mut().filter(|t| t.handed) {
                turn.reply.clear();
                turn.written = None;
                turn.written_overflow = false;
                turn.splits.clear();
                return Ok(None);
            }
        }

        let cancelled_pending = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.turn.as_ref().is_some_and(|turn| {
                turn.pending
                    .as_ref()
                    .is_some_and(|p| e.cancelled.iter().any(|id| p.contains(id)))
            })
        };
        if e.started || e.interrupted || cancelled_pending {
            self.barge();
            return Ok(None);
        }

        if e.spoken {
            let need_begin = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if st.streaming {
                    st.speaking = false;
                    st.turn.is_none()
                } else {
                    false
                }
            };
            if need_begin {
                let turn_id = self.begin_turn();
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let req_frame = st.screen.as_ref().and_then(|s| s.previous_frame());
                let req_ver = st.screen.as_ref().map(|s| s.version());
                if let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) {
                    turn.request_frame = req_frame;
                    turn.request_version = req_ver;
                }
            }
        }

        // Never let a frame, greeting, or late response initiate desktop input.
        let turn_id = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            match st.turn.as_ref() {
                Some(t) if !t.preparing => t.id,
                _ => return Ok(None),
            }
        };

        if let Some(transcript) = e.transcript.filter(|t| !t.is_empty()) {
            let heard = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if !st.streaming {
                    None
                } else if let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) {
                    let next = if self.direct {
                        let mut buf = turn.heard.take().unwrap_or_default();
                        buf.push_str(&transcript);
                        buf
                    } else {
                        transcript
                    };
                    turn.heard = Some(next.clone());
                    Some(next)
                } else {
                    None
                }
            };
            if let Some(heard_text) = heard {
                self.expect_for_turn(turn_id, &heard_text);
            }
        }

        let delta_nonempty = e.delta.as_deref().is_some_and(|d| !d.is_empty());
        let (status_update, preview_update) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) else {
                return Ok(None);
            };
            if delta_nonempty || !e.visible.is_empty() || !e.calls.is_empty() {
                turn.answered = true;
            }
            if !e.visible.is_empty() && !turn.written_overflow {
                let buf = turn.written.get_or_insert_with(String::new);
                if buf.len() + e.visible.len() <= SPACING_LIMIT {
                    buf.push_str(&e.visible);
                } else {
                    turn.written = None;
                    turn.written_overflow = true;
                }
            }
            let mut status_out = None;
            let mut should_preview = false;
            if let Some(delta) = e.delta.as_deref().filter(|d| !d.is_empty()) {
                if self.direct && !turn.reply.is_empty() && turn.reply.len() < SPACING_LIMIT {
                    turn.splits.insert(turn.reply.len());
                }
                turn.reply.push_str(delta);
                status_out = Some(turn.reply.clone());
                if !turn.previewed && turn.rounds == 0 && !turn.reply.trim().is_empty() {
                    turn.previewed = true;
                    should_preview = true;
                }
            }
            (status_out, should_preview)
        };

        if let Some(status_text) = status_update {
            self.host.status(&status_text);
            if preview_update {
                self.host.preview(&status_text);
            }
            self.arm_deadline(turn_id);
        }

        if !e.calls.is_empty() {
            return self.prepare_execute(turn_id, e.calls);
        }

        if e.done {
            enum DoneOutcome {
                None,
                Again(u64),
                Finish {
                    done_msg: Option<String>,
                    missed_quiet: Option<bool>,
                },
            }

            let outcome = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) else {
                    return Ok(None);
                };
                if turn.tool_turn {
                    turn.tool_turn = false;
                    turn.handed = false;
                    turn.answered = false;
                    DoneOutcome::None
                } else if turn.pending.is_some() {
                    DoneOutcome::None
                } else {
                    let lost = self.direct && !turn.answered;
                    if turn.heard.as_deref().is_some_and(|h| !h.trim().is_empty())
                        && turn.asked.is_none()
                    {
                        turn.asked = Some(SPOKEN_AGAIN.to_string());
                    }
                    if lost && turn.asked.is_some() && turn.again < MAX_LOST_RETRIES {
                        DoneOutcome::Again(turn_id)
                    } else {
                        let Some(mut finished_turn) = st.turn.take() else {
                            return Ok(None);
                        };
                        finished_turn.abort();
                        if let Some(timer) = st.turn_timer.take() {
                            timer.abort();
                        }
                        let reply = final_reply(
                            &finished_turn.reply,
                            finished_turn.written.as_deref(),
                            Some(&finished_turn.splits),
                        )
                        .trim()
                        .to_string();
                        if !lost && (!reply.is_empty() || !finished_turn.corrected) {
                            DoneOutcome::Finish {
                                done_msg: Some(if reply.is_empty() {
                                    "Done".to_string()
                                } else {
                                    reply
                                }),
                                missed_quiet: None,
                            }
                        } else if finished_turn.rounds > 0 {
                            DoneOutcome::Finish {
                                done_msg: Some("Paused. Ask to continue.".to_string()),
                                missed_quiet: None,
                            }
                        } else {
                            DoneOutcome::Finish {
                                done_msg: None,
                                missed_quiet: Some(finished_turn.asked.is_none()),
                            }
                        }
                    }
                }
            };

            match outcome {
                DoneOutcome::None => {}
                DoneOutcome::Again(id) => return Ok(Some(ReceiveAsyncWork::Again(id))),
                DoneOutcome::Finish {
                    done_msg,
                    missed_quiet,
                } => {
                    if let Some(msg) = done_msg {
                        self.host.done(&msg);
                    } else if let Some(quiet) = missed_quiet {
                        self.host.missed(quiet);
                    }
                    self.renew_if_idle();
                }
            }
        }

        Ok(None)
    }

    fn prepare_execute(
        &self,
        turn_id: u64,
        calls: Vec<WireToolCall>,
    ) -> Result<Option<ReceiveAsyncWork>, String> {
        enum EarlyOutcome {
            Ignore,
            EarlyResults(Vec<ToolCallResult>),
            RepeatPaused,
            Run(ExecutePlan),
        }

        let supports_refs =
            self.config.control_refs && self.host.supports_observe() && self.host.supports_bind();
        let supports_bind = self.host.supports_bind();

        let outcome = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if calls
                .iter()
                .all(|c| c.id.as_deref().is_some_and(|id| st.seen.contains(id)))
            {
                return Ok(None);
            }

            let screen_prev = st.screen.as_ref().and_then(|s| s.previous_frame());
            let current_display_ver = st
                .screen
                .as_ref()
                .map(|s| s.current_display_version())
                .unwrap_or_else(|| self.host.display_version());

            let (single, is_pending, rounds) = {
                let Some(turn) = st.turn.as_ref().filter(|t| t.id == turn_id) else {
                    return Ok(None);
                };
                (
                    turn.builtin.is_some() || turn.target.is_some(),
                    turn.pending.is_some(),
                    turn.rounds,
                )
            };

            if single && is_pending {
                EarlyOutcome::Ignore
            } else if is_pending && supports_bind && rounds + calls.len() <= MAX_ROUNDS {
                let early: Vec<(String, String)> = calls
                    .iter()
                    .filter_map(|c| {
                        let id = c.id.as_deref().filter(|s| !s.is_empty())?;
                        if st.seen.contains(id) {
                            None
                        } else {
                            Some((id.to_string(), c.name.clone()))
                        }
                    })
                    .collect();
                if let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) {
                    turn.rounds += early.len();
                }
                for (id, _) in &early {
                    st.seen.insert(id.clone());
                }
                let results = early
                    .into_iter()
                    .map(|(id, name)| ToolCallResult::new(id, name, ONE_AT_A_TIME))
                    .collect();
                EarlyOutcome::EarlyResults(results)
            } else if is_pending {
                return Err("Paused. Ask to continue.".to_string());
            } else if rounds + calls.len() > MAX_ROUNDS {
                return Err(LONG_PAUSE.to_string());
            } else {
                let mut ids = HashSet::new();
                let mut wrong: Option<(String, Option<String>)> = None;
                let mut batches: Vec<Vec<DesktopStep>> = Vec::with_capacity(calls.len());

                let (
                    already_corrected,
                    has_invoke,
                    req_frame,
                    req_ver,
                    builtin,
                    target,
                    prev_comp,
                    skipped_before,
                    partly,
                    invoke_ref,
                    label_lookup,
                    abort_notify,
                ) = {
                    let Some(turn) = st.turn.as_ref().filter(|t| t.id == turn_id) else {
                        return Ok(None);
                    };
                    let lookup = if turn.target.is_some() {
                        if let Some(custom) = &turn.custom_label {
                            Some(LabelLookup::Custom {
                                rx: custom.rx.clone(),
                            })
                        } else if let Some(ocr) = &turn.ocr {
                            turn.target.clone().map(|tgt| LabelLookup::Ocr {
                                rx: ocr.rx.clone(),
                                target: tgt,
                            })
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    (
                        turn.corrected,
                        turn.invoke.is_some(),
                        turn.request_frame.clone(),
                        turn.request_version,
                        turn.builtin.clone(),
                        turn.target.clone(),
                        turn.previous.clone(),
                        turn.skipped,
                        turn.partly,
                        turn.invoke.clone(),
                        lookup,
                        Arc::clone(&turn.abort_notify),
                    )
                };

                for c in &calls {
                    let Some(id) = c.id.as_deref().filter(|s| !s.is_empty()) else {
                        return Err("Invalid Gemini Live tool call.".to_string());
                    };
                    if c.name != DESKTOP_TOOL_NAME || ids.contains(id) || st.seen.contains(id) {
                        return Err("Invalid Gemini Live tool call.".to_string());
                    }
                    ids.insert(id.to_string());

                    let steps_val = c.args.as_ref().and_then(|a| a.get("steps"));
                    match validate_model_steps(
                        steps_val,
                        supports_refs,
                        !single && has_invoke,
                        self.config.platform,
                    ) {
                        Ok(steps) => batches.push(steps),
                        Err(PlanError::InvalidPlan { message, hint }) => {
                            if single || already_corrected {
                                return Err(message);
                            }
                            if wrong.is_none() {
                                wrong = Some((message, hint));
                            }
                            batches.push(Vec::new());
                        }
                        Err(PlanError::Fatal(msg)) => return Err(msg),
                    }
                }

                if screen_prev.is_none() {
                    return Err("Waiting for a screen image. Retry your request.".to_string());
                }
                if req_frame.is_some() && req_ver != Some(current_display_ver) {
                    return Err("Paused · The target changed. Ask again.".to_string());
                }

                if single {
                    let first = &batches[0][0];
                    if let Some(builtin_step) = builtin {
                        if first.action != builtin_step.action {
                            return Err("Action did not match the spoken command.".to_string());
                        }
                        let mut step = builtin_step;
                        if first.effect.as_deref() != Some("none") {
                            step.effect = first.effect.clone();
                        }
                        batches[0] = validate_desktop_steps(vec![step], self.config.platform)
                            .map_err(|e| e.to_string())?;
                    } else if !matches!(first.action.as_str(), "label" | "box") {
                        return Err("A pointing request can only draw a marker.".to_string());
                    } else {
                        batches[0] = vec![first.clone()];
                    }
                }

                let comparison: Vec<Vec<DesktopStep>> = batches
                    .iter()
                    .map(|steps| {
                        invoke_ref
                            .as_ref()
                            .map_or_else(|| steps.clone(), |inv| inv.for_comparison(steps))
                    })
                    .collect();

                let repeat = wrong.is_none()
                    && batches.iter().flatten().any(|s| s.action != "wait")
                    && prev_comp.as_ref() == Some(&comparison);

                if repeat && skipped_before {
                    if let Some(mut finished) = st.turn.take() {
                        finished.abort();
                    }
                    if let Some(timer) = st.turn_timer.take() {
                        timer.abort();
                    }
                    EarlyOutcome::RepeatPaused
                } else {
                    if let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) {
                        turn.corrected = wrong.is_some();
                        if wrong.is_none() {
                            turn.previous = Some(comparison);
                            turn.skipped = repeat;
                        }
                        turn.pending = Some(ids.clone());
                        turn.tool_turn = self.direct;
                        turn.rounds += calls.len();
                    }
                    for id in ids {
                        st.seen.insert(id);
                    }
                    EarlyOutcome::Run(ExecutePlan {
                        turn_id,
                        calls,
                        batches,
                        wrong,
                        repeat,
                        single,
                        partly,
                        target,
                        label_lookup,
                        abort_notify,
                    })
                }
            }
        };

        match outcome {
            EarlyOutcome::Ignore => Ok(None),
            EarlyOutcome::EarlyResults(results) => {
                for message in self.wire.results(&results, None, true) {
                    self.send_value(&message);
                }
                Ok(None)
            }
            EarlyOutcome::RepeatPaused => {
                self.host.done("Paused a repeated action. Ask to continue.");
                self.renew_if_idle();
                Ok(None)
            }
            EarlyOutcome::Run(plan) => Ok(Some(ReceiveAsyncWork::Execute(plan))),
        }
    }

    async fn run_async_work(&self, work: ReceiveAsyncWork) -> Result<(), String> {
        match work {
            ReceiveAsyncWork::Execute(plan) => self.execute_plan(plan).await,
            ReceiveAsyncWork::Again(turn_id) => self.again(turn_id).await,
        }
    }

    async fn execute_plan(&self, plan: ExecutePlan) -> Result<(), String> {
        let turn_id = plan.turn_id;
        let res = self.execute_plan_inner(plan).await;
        match res {
            Ok(()) => Ok(()),
            Err(err) => {
                if self.is_turn_current(turn_id) {
                    Err(err)
                } else {
                    Ok(())
                }
            }
        }
    }

    async fn execute_plan_inner(&self, plan: ExecutePlan) -> Result<(), String> {
        let turn_id = plan.turn_id;

        // Live audio has no initial text turn. Keep the first lookup local.
        let initial_observe_frame = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let screen_prev = st.screen.as_ref().and_then(|s| s.previous_frame());
            let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) else {
                return Ok(());
            };
            if !turn.observed && self.host.supports_observe() {
                turn.request_frame.take().or(screen_prev)
            } else {
                None
            }
        };

        if let Some(frame) = initial_observe_frame {
            let _ = self.host.observe(&frame, false).await?;
            if !self.is_turn_current(turn_id) {
                return Ok(());
            }
            let bound = if self.host.supports_bind() {
                self.host.bind_frame(&frame)
            } else {
                None
            };
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) else {
                return Ok(());
            };
            turn.invoke = bound;
            turn.observed = true;
        }

        let mut results = Vec::with_capacity(plan.batches.len());
        let supports_bind = self.host.supports_bind();

        for (i, steps) in plan.batches.into_iter().enumerate() {
            let later = !plan.repeat && !plan.single && supports_bind && i > 0;
            let skip = plan.wrong.is_some() || plan.repeat || later || (i > 0 && plan.single);
            let mut input = steps;

            if !skip
                && let Some(ref target) = plan.target
                && let Some(ref lookup) = plan.label_lookup
            {
                let point =
                    await_label_lookup(lookup.clone(), Arc::clone(&plan.abort_notify)).await;
                if !self.is_turn_current(turn_id) {
                    return Ok(());
                }
                if let Some(pt) = point {
                    let label_step = DesktopStep {
                        action: "label".to_string(),
                        x: Some(pt.x),
                        y: Some(pt.y),
                        w: None,
                        h: None,
                        text: Some(target.clone()),
                        dy: None,
                        seconds: None,
                        effect: None,
                        ref_id: None,
                    };
                    input = validate_desktop_steps(vec![label_step], self.config.platform)
                        .map_err(|e| e.to_string())?;
                }
            }

            let already = if plan.partly {
                "The first part of this already ran, so nothing was sent now. Send only the rest."
            } else {
                "This action already ran. The duplicate was skipped. Stop and wait for a new request."
            };

            let invoker = {
                let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.turn
                    .as_ref()
                    .filter(|t| t.id == turn_id)
                    .and_then(|t| t.invoke.clone())
            };

            let output = if let Some((ref msg, ref hint)) = plan.wrong {
                plan_again(msg, hint.as_deref())
            } else if later {
                ONE_AT_A_TIME.to_string()
            } else if skip {
                already.to_string()
            } else if supports_bind {
                match invoker.as_ref() {
                    Some(inv) => inv.invoke(input).await?,
                    None => self.host.act(input).await?,
                }
            } else {
                self.host.act(input).await?
            };

            if !self.is_turn_current(turn_id) {
                return Ok(());
            }

            if plan.wrong.is_none() && invoker.as_ref().is_some_and(|inv| inv.unsent()) {
                if plan.single {
                    return Err("Paused · The target changed. Ask again.".to_string());
                }
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) {
                    turn.previous = None;
                }
            }

            let call_id = plan.calls[i].id.clone().unwrap_or_default();
            let final_output = if output.is_empty() {
                "Executed".to_string()
            } else {
                output
            };
            results.push(ToolCallResult::new(
                call_id,
                DESKTOP_TOOL_NAME,
                final_output,
            ));
        }

        if plan.wrong.is_none() {
            let partly_now = results
                .iter()
                .any(|r| contains_not_sent_word_bounded(&r.output));
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) {
                turn.partly = partly_now;
            }
        }

        if plan.single {
            for message in self.wire.results(&results, None, true) {
                self.send_value(&message);
            }
            {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(mut finished) = st.turn.take() {
                    finished.abort();
                }
                if let Some(timer) = st.turn_timer.take() {
                    timer.abort();
                }
            }
            let done_text = match plan.target {
                Some(t) => format!("Marked · {t}"),
                None => "Done".to_string(),
            };
            self.host.done(&done_text);
            self.renew_if_idle();
            return Ok(());
        }

        self.host.arm();
        let Some(view) = self.look(turn_id).await? else {
            return Ok(());
        };
        if let Some(hint) = view.hint.as_deref().filter(|h| !h.is_empty())
            && let Some(last) = results.last_mut()
        {
            last.output.push('\n');
            last.output.push_str(hint);
        }

        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) else {
                return Ok(());
            };
            turn.pending = None;
            turn.answered = false;
            turn.again = 0;
            turn.asked = Some(NEXT_STEP.to_string());
            turn.handed = turn.tool_turn;
        }
        self.arm_deadline(turn_id);

        for message in self.wire.results(&results, view.data.as_deref(), false) {
            self.send_value(&message);
        }
        Ok(())
    }

    async fn look(&self, turn_id: u64) -> Result<Option<LookResult>, String> {
        let Some(screen) = self.screen() else {
            return Ok(None);
        };
        let data = screen.update(self.direct).await?;
        if !self.is_turn_current(turn_id) {
            return Ok(None);
        }
        let frame = screen.previous_frame();
        let hint = if self.host.supports_observe() {
            match frame.as_deref() {
                Some(f) => self.host.observe(f, true).await?,
                None => None,
            }
        } else {
            None
        };
        if !self.is_turn_current(turn_id) {
            return Ok(None);
        }
        let bound = if self.host.supports_bind() {
            frame.as_deref().and_then(|f| self.host.bind_frame(f))
        } else {
            None
        };
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) else {
                return Ok(None);
            };
            turn.invoke = bound;
        }
        Ok(Some(LookResult { data, hint }))
    }

    async fn again(&self, turn_id: u64) -> Result<(), String> {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) else {
                return Ok(());
            };
            turn.again += 1;
        }
        self.arm_deadline(turn_id);

        let Some(view) = self.look(turn_id).await? else {
            return Ok(());
        };

        let (expect_input, asked) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(turn) = st.turn.as_mut().filter(|t| t.id == turn_id) else {
                return Ok(());
            };
            turn.observed = true;
            turn.request_frame = None;
            turn.request_version = None;
            let expect_in = turn.heard.clone().or_else(|| turn.asked.clone());
            let asked = turn.asked.clone().unwrap_or_default();
            (expect_in, asked)
        };

        if let Some(raw) = expect_input.as_deref() {
            self.expect_for_turn(turn_id, raw);
        }

        let prompt = match view.hint.as_deref().filter(|h| !h.is_empty()) {
            Some(h) => format!("{h}\n{asked}"),
            None => asked,
        };
        for message in self.wire.text(&prompt, view.data.as_deref()) {
            self.send_value(&message);
        }
        Ok(())
    }

    /// Renews the underlying connection if a `goAway` was received and the session is idle.
    pub fn renew_if_idle(&self) {
        let should_renew = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if !st.renew || st.turn.is_some() || st.speaking || st.closed {
                false
            } else {
                st.renew = false;
                true
            }
        };
        if !should_renew {
            return;
        }
        self.disconnect(false);
        let me = self.clone();
        tokio::spawn(async move {
            if let Err(err) = me.connect().await {
                me.fail(&err);
            }
        });
    }

    /// Cancels the active turn on user barge-in or server tool cancellation.
    pub fn barge(&self) {
        let had_turn = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(mut turn) = st.turn.take() else {
                return;
            };
            turn.abort();
            if let Some(timer) = st.turn_timer.take() {
                timer.abort();
            }
            true
        };
        if had_turn {
            self.host.cancel();
            self.host.done("Listening…");
        }
    }

    /// Hard-interrupts the active turn or speech and reconnects if audio streaming is enabled.
    pub fn interrupt(&self) {
        let (should_reconnect, should_disconnect) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let active = st.turn.is_some() || st.speaking;
            if let Some(mut turn) = st.turn.take() {
                turn.abort();
            }
            if active {
                st.speaking = false;
                st.handle = None;
                (st.streaming, true)
            } else {
                (false, false)
            }
        };
        self.host.cancel();
        if should_disconnect {
            self.disconnect(false);
            if should_reconnect {
                let me = self.clone();
                tokio::spawn(async move {
                    if let Err(err) = me.connect().await {
                        me.fail(&err);
                    }
                });
            }
        }
    }

    /// Tears down the current WebSocket connection and screen stream.
    ///
    /// When `keep_deadline` is `true`, preserves the active turn's 30 s deadline timer.
    pub fn disconnect(&self, keep_deadline: bool) {
        let (old_socket, waiters) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(t) = st.setup_timeout.take() {
                t.abort();
            }
            if let Some(t) = st.retry_task.take() {
                t.abort();
            }
            if !keep_deadline && let Some(t) = st.turn_timer.take() {
                t.abort();
            }
            if let Some(screen) = st.screen.take() {
                screen.close();
            }
            st.ready = false;
            st.connecting = false;
            st.connect_attempt_id += 1;
            let sock = st.socket.take();
            let waiters = std::mem::take(&mut st.connect_waiters);
            (sock, waiters)
        };

        if let Some(sock) = old_socket {
            if let Some(reader) = sock.reader_task {
                reader.abort();
            }
            sock.handle.close();
        }
        for tx in waiters {
            let _ = tx.send(Ok(()));
        }
    }

    /// Permanently closes the session, cancelling all turns, timers, OCR jobs, and sockets.
    pub fn close(&self) {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(mut turn) = st.turn.take() {
                turn.abort();
            }
            st.closed = true;
            st.handle = None;
        }
        self.disconnect(false);
    }

    /// Closes the session once and notifies [`GeminiHost::error`].
    pub fn fail(&self, message: &str) {
        if self.is_closed() {
            return;
        }
        self.close();
        self.host.error(message);
    }
}

struct LookResult {
    data: Option<String>,
    hint: Option<String>,
}

async fn await_label_lookup(lookup: LabelLookup, abort_notify: Arc<Notify>) -> Option<LabelPoint> {
    match lookup {
        LabelLookup::Ocr { mut rx, target } => loop {
            {
                let borrowed = rx.borrow();
                if let Some(maybe_ocr) = borrowed.as_ref() {
                    return maybe_ocr
                        .as_ref()
                        .and_then(|r| match_label(&r.words, &target, r.width, r.height));
                }
            }
            tokio::select! {
                _ = abort_notify.notified() => return None,
                changed = rx.changed() => {
                    if changed.is_err() {
                        return None;
                    }
                }
            }
        },
        LabelLookup::Custom { mut rx } => loop {
            if let Some(pt) = *rx.borrow() {
                return pt;
            }
            tokio::select! {
                _ = abort_notify.notified() => return None,
                changed = rx.changed() => {
                    if changed.is_err() {
                        return None;
                    }
                }
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicU64;

    const BLUE: &str = "data:image/jpeg;base64,Ymx1ZQ==";
    const RED: &str = "data:image/jpeg;base64,cmVk";

    fn sample_label_steps() -> Value {
        json!([{
            "action": "label",
            "effect": "none",
            "x": 500,
            "y": 500,
            "text": "Red"
        }])
    }

    fn sample_call(id: &str) -> WireToolCall {
        WireToolCall {
            id: Some(id.to_string()),
            name: "desktop".to_string(),
            args: Some(json!({ "steps": sample_label_steps() })),
        }
    }

    struct MockSocket {
        url: String,
        headers: Vec<(String, String)>,
        open: AtomicBool,
        closed: AtomicBool,
        buffered: AtomicUsize,
        sent: StdMutex<Vec<Value>>,
        event_tx: mpsc::UnboundedSender<SocketEvent>,
    }

    impl MockSocket {
        fn open(&self) {
            self.open.store(true, Ordering::Release);
            let _ = self.event_tx.send(SocketEvent::Open);
        }

        fn message(&self, payload: &Value) {
            let _ = self
                .event_tx
                .send(SocketEvent::Message(payload.to_string()));
        }

        fn emit_error(&self, code: Option<&str>, message: Option<&str>) {
            let _ = self
                .event_tx
                .send(SocketEvent::Error(ConnectionErrorInfo::new(code, message)));
        }

        fn emit_unexpected_response(&self, status: u16) {
            let _ = self.event_tx.send(SocketEvent::UnexpectedResponse(status));
        }

        fn emit_close(&self, code: Option<u16>, reason: &str) {
            self.closed.store(true, Ordering::Release);
            let _ = self.event_tx.send(SocketEvent::Close {
                code,
                reason: reason.to_string(),
            });
        }

        fn sent(&self) -> Vec<Value> {
            self.sent.lock().unwrap().clone()
        }

        fn is_closed(&self) -> bool {
            self.closed.load(Ordering::Acquire)
        }
    }

    impl LiveSocket for MockSocket {
        fn send_text(&self, json: String) -> Result<(), ConnectionErrorInfo> {
            assert!(
                self.open.load(Ordering::Acquire),
                "send_text called before socket opened"
            );
            let parsed: Value = serde_json::from_str(&json).expect("valid outbound json");
            self.sent.lock().unwrap().push(parsed);
            Ok(())
        }

        fn buffered_amount(&self) -> usize {
            self.buffered.load(Ordering::Acquire)
        }

        fn close(&self) {
            self.open.store(false, Ordering::Release);
            self.closed.store(true, Ordering::Release);
        }
    }

    struct MockFactory {
        sockets: StdMutex<Vec<Arc<MockSocket>>>,
        notify: Notify,
    }

    impl MockFactory {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                sockets: StdMutex::new(Vec::new()),
                notify: Notify::new(),
            })
        }

        fn count(&self) -> usize {
            self.sockets.lock().unwrap().len()
        }

        async fn wait_for_socket(&self, idx: usize) -> Arc<MockSocket> {
            loop {
                if let Some(s) = self.sockets.lock().unwrap().get(idx).cloned() {
                    return s;
                }
                self.notify.notified().await;
            }
        }
    }

    impl SocketFactory for MockFactory {
        fn connect(
            &self,
            url: &str,
            headers: &[(String, String)],
            _handshake_timeout: Duration,
        ) -> (Arc<dyn LiveSocket>, mpsc::UnboundedReceiver<SocketEvent>) {
            let (tx, rx) = mpsc::unbounded_channel();
            let sock = Arc::new(MockSocket {
                url: url.to_string(),
                headers: headers.to_vec(),
                open: AtomicBool::new(false),
                closed: AtomicBool::new(false),
                buffered: AtomicUsize::new(0),
                sent: StdMutex::new(Vec::new()),
                event_tx: tx,
            });
            self.sockets.lock().unwrap().push(Arc::clone(&sock));
            self.notify.notify_waiters();
            (sock, rx)
        }
    }

    struct TestHost {
        frames: StdMutex<VecDeque<String>>,
        default_frame: StdMutex<String>,
        display_version: AtomicU64,
        actions: StdMutex<Vec<Vec<DesktopStep>>>,
        answers: StdMutex<Vec<String>>,
        errors: StdMutex<Vec<String>>,
        statuses: StdMutex<Vec<String>>,
        previews: StdMutex<Vec<String>>,
        missed: StdMutex<Vec<bool>>,
        observed: StdMutex<Vec<(String, bool)>>,
        costs: StdMutex<Vec<f64>>,
        cancelled: AtomicUsize,
        armed: AtomicUsize,
        enable_observe: bool,
        observe_hint: StdMutex<Option<String>>,
        ocr_reads: AtomicUsize,
        ocr_result: StdMutex<Option<OcrFrameResult>>,
        custom_label: Option<LabelPoint>,
        act_blocker: StdMutex<Option<Arc<Notify>>>,
        unsent_flag: Arc<AtomicBool>,
    }

    impl TestHost {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                frames: StdMutex::new(VecDeque::new()),
                default_frame: StdMutex::new(BLUE.to_string()),
                display_version: AtomicU64::new(0),
                actions: StdMutex::new(Vec::new()),
                answers: StdMutex::new(Vec::new()),
                errors: StdMutex::new(Vec::new()),
                statuses: StdMutex::new(Vec::new()),
                previews: StdMutex::new(Vec::new()),
                missed: StdMutex::new(Vec::new()),
                observed: StdMutex::new(Vec::new()),
                costs: StdMutex::new(Vec::new()),
                cancelled: AtomicUsize::new(0),
                armed: AtomicUsize::new(0),
                enable_observe: false,
                observe_hint: StdMutex::new(None),
                ocr_reads: AtomicUsize::new(0),
                ocr_result: StdMutex::new(None),
                custom_label: None,
                act_blocker: StdMutex::new(None),
                unsent_flag: Arc::new(AtomicBool::new(false)),
            })
        }
    }

    struct TestBoundInvoker {
        host: Arc<TestHost>,
        frame: String,
    }

    impl BoundInvoker for TestBoundInvoker {
        fn invoke(&self, steps: Vec<DesktopStep>) -> BoxFuture<'_, Result<String, String>> {
            let host = Arc::clone(&self.host);
            let _frame = self.frame.clone();
            Box::pin(async move {
                let blocker = host.act_blocker.lock().unwrap().clone();
                if let Some(n) = blocker {
                    n.notified().await;
                }
                host.actions.lock().unwrap().push(steps);
                if host.unsent_flag.load(Ordering::Acquire) {
                    Ok("It was not sent.".to_string())
                } else {
                    Ok("Executed".to_string())
                }
            })
        }

        fn for_comparison(&self, steps: &[DesktopStep]) -> Vec<DesktopStep> {
            steps
                .iter()
                .map(|s| {
                    if s.action == "click_control" {
                        DesktopStep {
                            action: "click".to_string(),
                            x: Some(50.0),
                            y: Some(200.0),
                            w: None,
                            h: None,
                            text: None,
                            dy: None,
                            seconds: None,
                            effect: Some("none".to_string()),
                            ref_id: None,
                        }
                    } else {
                        s.clone()
                    }
                })
                .collect()
        }

        fn unsent(&self) -> bool {
            self.host.unsent_flag.load(Ordering::Acquire)
        }
    }

    impl GeminiHost for TestHost {
        fn frame(
            &self,
            _background: bool,
            _active_turn: bool,
        ) -> BoxFuture<'_, Result<Option<String>, String>> {
            let next = self
                .frames
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| self.default_frame.lock().unwrap().clone());
            Box::pin(async move { Ok(Some(next)) })
        }

        fn display_version(&self) -> u64 {
            self.display_version.load(Ordering::Acquire)
        }

        fn arm(&self) {
            self.armed.fetch_add(1, Ordering::AcqRel);
        }

        fn cancel(&self) {
            self.cancelled.fetch_add(1, Ordering::AcqRel);
        }

        fn status(&self, text: &str) {
            self.statuses.lock().unwrap().push(text.to_string());
        }

        fn preview(&self, text: &str) {
            self.previews.lock().unwrap().push(text.to_string());
        }

        fn done(&self, reply: &str) {
            self.answers.lock().unwrap().push(reply.to_string());
        }

        fn missed(&self, quiet: bool) {
            self.missed.lock().unwrap().push(quiet);
        }

        fn error(&self, message: &str) {
            self.errors.lock().unwrap().push(message.to_string());
        }

        fn cost(&self, usd: f64) {
            self.costs.lock().unwrap().push(usd);
        }

        fn supports_observe(&self) -> bool {
            self.enable_observe
        }

        fn observe(
            &self,
            frame: &str,
            share: bool,
        ) -> BoxFuture<'_, Result<Option<String>, String>> {
            self.observed
                .lock()
                .unwrap()
                .push((frame.to_string(), share));
            let hint = self.observe_hint.lock().unwrap().clone();
            Box::pin(async move {
                if share {
                    Ok(hint)
                } else {
                    Ok(Some("private controls".to_string()))
                }
            })
        }

        fn act(&self, steps: Vec<DesktopStep>) -> BoxFuture<'_, Result<String, String>> {
            let blocker = self.act_blocker.lock().unwrap().clone();
            Box::pin(async move {
                if let Some(n) = blocker {
                    n.notified().await;
                }
                self.actions.lock().unwrap().push(steps);
                Ok("Executed".to_string())
            })
        }

        fn read_words(&self, _frame: &str) -> BoxFuture<'_, Option<OcrFrameResult>> {
            self.ocr_reads.fetch_add(1, Ordering::AcqRel);
            let res = self.ocr_result.lock().unwrap().clone();
            Box::pin(async move { res })
        }

        fn has_custom_find_label(&self) -> bool {
            self.custom_label.is_some()
        }

        fn find_label(&self, _frame: &str, _target: &str) -> BoxFuture<'_, Option<LabelPoint>> {
            let pt = self.custom_label;
            Box::pin(async move { pt })
        }
    }

    struct SharedBindHost {
        inner: Arc<TestHost>,
    }

    impl GeminiHost for SharedBindHost {
        fn frame(
            &self,
            background: bool,
            active_turn: bool,
        ) -> BoxFuture<'_, Result<Option<String>, String>> {
            self.inner.frame(background, active_turn)
        }
        fn display_version(&self) -> u64 {
            self.inner.display_version()
        }
        fn arm(&self) {
            self.inner.arm();
        }
        fn cancel(&self) {
            self.inner.cancel();
        }
        fn status(&self, text: &str) {
            self.inner.status(text);
        }
        fn preview(&self, text: &str) {
            self.inner.preview(text);
        }
        fn done(&self, reply: &str) {
            self.inner.done(reply);
        }
        fn missed(&self, quiet: bool) {
            self.inner.missed(quiet);
        }
        fn error(&self, message: &str) {
            self.inner.error(message);
        }
        fn supports_observe(&self) -> bool {
            self.inner.enable_observe
        }
        fn observe(
            &self,
            frame: &str,
            share: bool,
        ) -> BoxFuture<'_, Result<Option<String>, String>> {
            self.inner.observe(frame, share)
        }
        fn supports_bind(&self) -> bool {
            true
        }
        fn bind_frame(&self, frame: &str) -> Option<Arc<dyn BoundInvoker>> {
            Some(Arc::new(TestBoundInvoker {
                host: Arc::clone(&self.inner),
                frame: frame.to_string(),
            }))
        }
        fn act(&self, steps: Vec<DesktopStep>) -> BoxFuture<'_, Result<String, String>> {
            self.inner.act(steps)
        }
    }

    async fn start_controller<H: GeminiHost>(
        bot: &GeminiLiveController<H>,
        factory: &MockFactory,
    ) -> Arc<MockSocket> {
        let bot_clone = bot.clone();
        let ready_task = tokio::spawn(async move { bot_clone.voice_ready().await });
        let ws = factory.wait_for_socket(0).await;
        ws.open();
        if !bot.is_direct() {
            ws.message(&json!({ "type": "session.created" }));
        }
        tokio::task::yield_now().await;
        if bot.is_direct() {
            ws.message(&json!({ "setupComplete": {} }));
        } else {
            ws.message(&json!({ "type": "session.updated" }));
        }
        ready_task.await.unwrap().expect("voice_ready succeeded");
        ws
    }

    async fn settle() {
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
    }

    #[test]
    fn config_validates_models_and_key_prefixes() {
        let bad_model = GeminiConfig {
            model: "google/gemini-3.8-live".to_string(),
            ..GeminiConfig::google("google-test")
        };
        assert!(
            bad_model
                .validate()
                .unwrap_err()
                .to_string()
                .contains("model")
        );

        let wrong_google_key = GeminiConfig::google("sk-or-test");
        assert!(
            wrong_google_key
                .validate()
                .unwrap_err()
                .to_string()
                .contains("Google Gemini API key")
        );

        let wrong_router_key = GeminiConfig::openrouter("google-test");
        assert!(
            wrong_router_key
                .validate()
                .unwrap_err()
                .to_string()
                .contains("OpenRouter API key")
        );

        assert!(GeminiConfig::google("AIza-test").validate().is_ok());
        assert!(GeminiConfig::openrouter("sk-or-v1-test").validate().is_ok());
    }

    #[test]
    fn final_reply_restores_spaces_only_at_confirmed_split_boundaries() {
        let chunks = ["Ya", "buscaste", "eso:", "las", "fotos", "telé", "fono."];
        let mut reply = String::new();
        let mut splits = BTreeSet::new();
        for c in chunks {
            if !reply.is_empty() {
                splits.insert(reply.len());
            }
            reply.push_str(c);
        }
        assert_eq!(
            final_reply(
                &reply,
                Some("Ya buscaste eso: las fotos teléfono."),
                Some(&splits)
            ),
            "Ya buscaste eso: las fotos teléfono."
        );
        assert_eq!(final_reply(&reply, None, Some(&splits)), reply);

        let mut split2 = BTreeSet::new();
        split2.insert(4);
        assert_eq!(
            final_reply("Opensky", Some("O pen sky"), Some(&split2)),
            "Opensky"
        );

        let mut split3 = BTreeSet::new();
        split3.insert(3);
        assert_eq!(
            final_reply("NewYork", Some("New York is a city"), Some(&split3)),
            "NewYork"
        );
        assert_eq!(
            final_reply("500 grams.", Some("50 0 grams."), Some(&split3)),
            "500 grams."
        );
        assert_eq!(
            final_reply("NewYork", Some("New  York"), Some(&split3)),
            "NewYork"
        );
    }

    #[test]
    fn ending_and_opening_failure_keep_provider_text_private() {
        assert_eq!(
            opening_failure(Some("CERT_HAS_EXPIRED")),
            "Could not verify the Gemini Live server certificate. Check your device clock or contact your network administrator."
        );
        assert_eq!(
            opening_failure(Some("ECONNREFUSED")),
            "The Gemini Live connection was refused. Check your network or proxy settings."
        );
        assert_eq!(
            opening_failure(Some("ENETDOWN")),
            "Could not reach Gemini Live. Check your network or proxy settings."
        );
        assert_eq!(
            opening_failure(Some("UNKNOWN")),
            "Gemini Live connection failed. Try again."
        );

        assert_eq!(
            ending(
                Some(1011),
                "You exceeded your current quota.",
                "gemini-4-live"
            ),
            LIMIT_REACHED
        );
        assert_eq!(
            ending(
                Some(1007),
                "Request contains an invalid argument.",
                "gemini-4-live"
            ),
            STOPPED
        );
        assert_eq!(
            ending(
                Some(1008),
                "BidiGenerateContent session not found",
                "gemini-4-live"
            ),
            STOPPED
        );
        assert_eq!(
            ending(Some(1007), "API key not valid.", "gemini-4-live"),
            "Check your API key and access to gemini-4-live."
        );
        assert_eq!(
            ending(Some(1006), "", "gemini-4-live"),
            "Gemini Live disconnected. Start again to reconnect."
        );
        assert_eq!(
            ending(None, "", "gemini-4-live"),
            "Gemini Live disconnected. Start again to reconnect."
        );
    }

    #[test]
    fn match_label_requires_unique_confident_whole_line() {
        let word = OcrWord {
            text: "Pause".to_string(),
            confidence: 0.91,
            flags: 3,
            rect: OcrRect {
                left: 5.0,
                right: 25.0,
                top: 30.0,
                bottom: 50.0,
            },
        };
        assert_eq!(
            match_label(std::slice::from_ref(&word), "the pause button", 100, 200),
            Some(LabelPoint { x: 150.0, y: 200.0 })
        );
        // Duplicate match -> None.
        assert_eq!(
            match_label(&[word.clone(), word.clone()], "the pause button", 100, 200),
            None
        );
        // Low confidence -> None.
        let mut low = word.clone();
        low.confidence = 0.3;
        assert_eq!(match_label(&[low], "the pause button", 100, 200), None);
        // Leading OCR artifact "1" with low confidence stripped.
        let artifact = OcrWord {
            text: "1".to_string(),
            confidence: 0.5,
            flags: 1,
            rect: OcrRect {
                left: 0.0,
                right: 3.0,
                top: 30.0,
                bottom: 50.0,
            },
        };
        assert_eq!(
            match_label(&[artifact, word.clone()], "pause", 100, 200),
            Some(LabelPoint { x: 150.0, y: 200.0 })
        );
        // Multi-word line: "Copy link".
        let copy = OcrWord {
            text: "Copy".to_string(),
            confidence: 0.9,
            flags: 1,
            rect: OcrRect {
                left: 0.0,
                right: 30.0,
                top: 30.0,
                bottom: 50.0,
            },
        };
        let link = OcrWord {
            text: "link".to_string(),
            confidence: 0.9,
            flags: 3,
            rect: OcrRect {
                left: 40.0,
                right: 70.0,
                top: 30.0,
                bottom: 50.0,
            },
        };
        assert_eq!(
            match_label(&[copy, link], "the copy link", 100, 200),
            Some(LabelPoint { x: 350.0, y: 200.0 })
        );
    }

    #[test]
    fn builtin_and_pointing_parsers_match_opensky_rules() {
        let up = match_builtin_command("Scroll up.", "auto").unwrap();
        assert_eq!(up.action, "scroll");
        assert_eq!(up.dy, Some(-600));

        let tab = match_builtin_command("Open a new tab.", "auto").unwrap();
        assert_eq!(tab.action, "press");
        assert_eq!(tab.text.as_deref(), Some("primary+t"));

        let space = match_builtin_command("Press space!", "auto").unwrap();
        assert_eq!(space.action, "press");
        assert_eq!(space.text.as_deref(), Some("space"));

        // Longer, negative, and dictated requests must NOT match builtins.
        assert!(match_builtin_command("Open a new tab and find the weather", "auto").is_none());
        assert!(match_builtin_command("Don't open a new tab", "auto").is_none());
        assert!(match_builtin_command("Type open a new tab", "auto").is_none());

        assert_eq!(
            parse_pointing_target("Point to the Play button.").as_deref(),
            Some("Play button")
        );
        assert_eq!(
            parse_pointing_target("Highlight Save").as_deref(),
            Some("Save")
        );
    }

    #[test]
    fn pcm16_loudness_detects_speech_above_threshold() {
        let quiet = vec![0u8; 960];
        assert!(!is_loud_pcm16(&quiet));

        let mut loud = Vec::with_capacity(960);
        for _ in 0..480 {
            loud.extend_from_slice(&1000i16.to_le_bytes());
        }
        assert!(is_loud_pcm16(&loud));
    }

    #[tokio::test]
    async fn google_setup_blocks_media_until_handshake_and_pairs_typed_turn() {
        let host = TestHost::new();
        let factory = MockFactory::new();
        let mut cfg = GeminiConfig::google("google-test");
        cfg.preferences = "test preferences".to_string();
        let bot =
            GeminiLiveController::with_socket_factory(cfg, Arc::clone(&host), factory.clone())
                .unwrap();

        let bot_ask = bot.clone();
        let ask_task = tokio::spawn(async move { bot_ask.ask("What color?").await });
        let ws = factory.wait_for_socket(0).await;
        ws.open();
        settle().await;
        // Audio before setupComplete is ignored.
        bot.audio(&vec![0u8; 640]);
        assert_eq!(ws.sent().len(), 1);
        assert!(ws.headers.is_empty());
        assert!(ws.url.contains("generativelanguage.googleapis.com"));
        assert_eq!(ws.sent()[0]["setup"]["model"], "models/gemini-4-live");
        assert_eq!(
            ws.sent()[0]["setup"]["tools"][0]["functionDeclarations"][0]["behavior"],
            "NON_BLOCKING"
        );

        ws.message(&json!({ "setupComplete": {} }));
        ask_task.await.unwrap().unwrap();
        assert_eq!(ws.sent().len(), 2);
        assert_eq!(
            ws.sent()[1]["clientContent"]["turns"][0]["parts"],
            json!([
                { "inlineData": { "mimeType": "image/jpeg", "data": "Ymx1ZQ==" } },
                { "text": "What color?" }
            ])
        );
        assert!(!bot.screen().unwrap().has_timer());

        ws.message(&json!({
            "serverContent": {
                "outputTranscription": { "text": "Blue." },
                "turnComplete": true
            }
        }));
        settle().await;
        assert_eq!(*host.answers.lock().unwrap(), vec!["Blue.".to_string()]);
        bot.close();
    }

    #[tokio::test]
    async fn openrouter_uses_bearer_24khz_and_ignores_unsolicited_tool_calls() {
        let host = TestHost::new();
        let factory = MockFactory::new();
        let cfg = GeminiConfig::openrouter("sk-or-test");
        let bot =
            GeminiLiveController::with_socket_factory(cfg, Arc::clone(&host), factory.clone())
                .unwrap();
        let ws = start_controller(&bot, &factory).await;

        assert!(ws.url.contains("openrouter.ai"));
        assert!(!ws.url.contains("sk-or-"));
        assert!(
            ws.headers
                .iter()
                .any(|(k, v)| k == "Authorization" && v == "Bearer sk-or-test")
        );
        assert_eq!(bot.sample_rate_hz(), 24_000);

        bot.audio(&vec![0u8; 960]);
        settle().await;
        let sent = ws.sent();
        assert_eq!(sent[1]["type"], "input_audio_buffer.append");
        assert_eq!(sent[2]["item"]["content"][0]["image_url"], BLUE);

        // Unsolicited tool call without speech must never execute.
        let item = json!({
            "type": "function_call",
            "name": "desktop",
            "status": "completed",
            "call_id": "a",
            "arguments": json!({ "steps": sample_label_steps() }).to_string()
        });
        let response = json!({
            "type": "response.done",
            "response": { "status": "completed", "output": [item] }
        });
        ws.message(&response);
        settle().await;
        assert!(host.actions.lock().unwrap().is_empty());

        ws.message(&json!({ "type": "input_audio_buffer.speech_stopped" }));
        ws.message(&json!({
            "type": "conversation.item.input_audio_transcription.completed",
            "transcript": "Label the screen"
        }));
        ws.message(&response);
        // Duplicate delivery of the same response/call_id must execute only once.
        ws.message(&response);
        settle().await;
        assert_eq!(host.actions.lock().unwrap().len(), 1);
        assert_eq!(ws.sent().last().unwrap()["type"], "response.create");

        ws.message(&json!({
            "type": "response.output_audio_transcript.delta",
            "delta": "Done."
        }));
        ws.message(&json!({
            "type": "response.done",
            "response": { "status": "completed" }
        }));
        settle().await;
        assert_eq!(*host.answers.lock().unwrap(), vec!["Done.".to_string()]);
        assert!(host.errors.lock().unwrap().is_empty());
        bot.close();
    }

    #[tokio::test]
    async fn invalid_plan_triggers_single_correction_and_keeps_session_open() {
        let host = TestHost::new();
        let factory = MockFactory::new();
        let bot = GeminiLiveController::with_socket_factory(
            GeminiConfig::google("google-test"),
            Arc::clone(&host),
            factory.clone(),
        )
        .unwrap();
        let ws = start_controller(&bot, &factory).await;
        bot.ask("test").await.unwrap();

        let bad_step = json!({ "action": "open", "text": "Blender", "effect": "none" });
        let before = ws.sent().len();
        bot.receive(WireEvent {
            calls: vec![
                sample_call("first-1"),
                WireToolCall {
                    id: Some("first-2".to_string()),
                    name: "desktop".to_string(),
                    args: Some(json!({ "steps": [bad_step] })),
                },
            ],
            ..WireEvent::default()
        })
        .await
        .unwrap();

        let added = serde_json::to_string(&ws.sent()[before..]).unwrap();
        assert!(added.contains("Nothing ran."));
        assert!(added.contains("Unsupported app."));
        assert!(!added.contains("Blender"));
        assert!(host.actions.lock().unwrap().is_empty());
        assert!(!ws.is_closed());

        // Second invalid plan in a row fails instead of looping forever.
        let err = bot
            .receive(WireEvent {
                calls: vec![WireToolCall {
                    id: Some("second-1".to_string()),
                    name: "desktop".to_string(),
                    args: Some(json!({ "steps": [bad_step] })),
                }],
                ..WireEvent::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err, "Unsupported app");
        bot.close();
    }

    #[tokio::test]
    async fn tool_cancellation_aborts_inflight_work_without_tool_response() {
        let host = TestHost::new();
        let blocker = Arc::new(Notify::new());
        *host.act_blocker.lock().unwrap() = Some(Arc::clone(&blocker));
        let factory = MockFactory::new();
        let bot = GeminiLiveController::with_socket_factory(
            GeminiConfig::google("google-test"),
            Arc::clone(&host),
            factory.clone(),
        )
        .unwrap();
        let ws = start_controller(&bot, &factory).await;
        bot.ask("test").await.unwrap();

        ws.message(&json!({
            "toolCall": {
                "functionCalls": [{ "id": "one", "name": "desktop", "args": { "steps": sample_label_steps() } }]
            }
        }));
        settle().await;

        ws.message(&json!({ "toolCallCancellation": { "ids": ["one"] } }));
        settle().await;
        blocker.notify_waiters();
        settle().await;

        assert_eq!(host.cancelled.load(Ordering::Acquire), 1);
        assert!(!ws.sent().iter().any(|m| m.get("toolResponse").is_some()));
        assert!(host.errors.lock().unwrap().is_empty());
        bot.close();
    }

    #[tokio::test]
    async fn google_resumes_only_when_idle_and_ignores_old_socket() {
        let host = TestHost::new();
        let factory = MockFactory::new();
        let bot = GeminiLiveController::with_socket_factory(
            GeminiConfig::google("google-test"),
            Arc::clone(&host),
            factory.clone(),
        )
        .unwrap();
        let ws1 = start_controller(&bot, &factory).await;

        ws1.message(&json!({
            "sessionResumptionUpdate": { "resumable": true, "newHandle": "resume-test" }
        }));
        ws1.message(&json!({ "goAway": { "timeLeft": "10s" } }));

        let ws2 = factory.wait_for_socket(1).await;
        ws2.open();
        settle().await;
        assert_eq!(
            ws2.sent()[0]["setup"]["sessionResumption"]["handle"],
            "resume-test"
        );
        ws2.message(&json!({ "setupComplete": {} }));
        settle().await;

        bot.ask("test").await.unwrap();
        // Late event on old socket is ignored.
        ws1.message(&json!({
            "toolCall": {
                "functionCalls": [{ "id": "stale", "name": "desktop", "args": { "steps": sample_label_steps() } }]
            }
        }));
        settle().await;
        assert!(host.actions.lock().unwrap().is_empty());
        bot.close();
    }

    #[tokio::test]
    async fn handshake_retries_once_on_pre_open_econnreset_or_503() {
        for use_503 in [false, true] {
            let host = TestHost::new();
            let factory = MockFactory::new();
            let mut cfg = GeminiConfig::google("google-test");
            cfg.handshake_retry_delay = Duration::from_millis(10);
            let bot =
                GeminiLiveController::with_socket_factory(cfg, Arc::clone(&host), factory.clone())
                    .unwrap();

            let bot_ready = bot.clone();
            let ready_task = tokio::spawn(async move { bot_ready.voice_ready().await });
            let first = factory.wait_for_socket(0).await;
            if use_503 {
                first.emit_unexpected_response(503);
            } else {
                first.emit_error(Some("ECONNRESET"), Some("raw secret url"));
            }

            let second = factory.wait_for_socket(1).await;
            second.open();
            settle().await;
            second.message(&json!({ "setupComplete": {} }));
            ready_task.await.unwrap().unwrap();
            assert!(first.sent().is_empty());
            assert_eq!(second.sent().len(), 1);
            assert!(second.sent()[0].get("setup").is_some());
            bot.close();
        }
    }

    #[tokio::test]
    async fn google_location_close_1007_maps_to_unavailable_here() {
        let host = TestHost::new();
        let factory = MockFactory::new();
        let bot = GeminiLiveController::with_socket_factory(
            GeminiConfig::google("google-test"),
            Arc::clone(&host),
            factory.clone(),
        )
        .unwrap();

        let bot_ready = bot.clone();
        let pending = tokio::spawn(async move { bot_ready.voice_ready().await });
        let ws = factory.wait_for_socket(0).await;
        ws.open();
        settle().await;
        ws.emit_close(
            Some(1007),
            "User location is not supported for the API use.",
        );

        let err = pending.await.unwrap().unwrap_err();
        assert_eq!(
            err,
            "Gemini isn’t available in your location. Choose another AI."
        );
        assert!(host.errors.lock().unwrap().is_empty());
        bot.close();
    }

    #[tokio::test]
    async fn ocr_pointing_fragments_read_words_once_per_turn() {
        let host = TestHost::new();
        *host.ocr_result.lock().unwrap() = Some(OcrFrameResult {
            words: vec![OcrWord {
                text: "Play".to_string(),
                confidence: 0.9,
                flags: 3,
                rect: OcrRect {
                    left: 0.0,
                    right: 30.0,
                    top: 30.0,
                    bottom: 50.0,
                },
            }],
            width: 100,
            height: 200,
        });
        let factory = MockFactory::new();
        let bot = GeminiLiveController::with_socket_factory(
            GeminiConfig::google("google-test"),
            Arc::clone(&host),
            factory.clone(),
        )
        .unwrap();
        let ws = start_controller(&bot, &factory).await;

        bot.audio(&vec![0u8; 640]);
        settle().await;
        bot.screen().unwrap().update(true).await.unwrap();

        for frag in ["Point at", " the Play", " button"] {
            ws.message(&json!({
                "serverContent": { "inputTranscription": { "text": frag } }
            }));
            settle().await;
            *host.default_frame.lock().unwrap() = RED.to_string();
            bot.screen().unwrap().update(true).await.unwrap();
        }

        ws.message(&json!({
            "toolCall": {
                "functionCalls": [{ "id": "call", "name": "desktop", "args": { "steps": sample_label_steps() } }]
            }
        }));
        settle().await;

        assert_eq!(host.ocr_reads.load(Ordering::Acquire), 1);
        let actions = host.actions.lock().unwrap().clone();
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0][0].action, "label");
        assert_eq!(actions[0][0].text.as_deref(), Some("Play button"));
        assert_eq!(actions[0][0].x, Some(150.0));
        assert_eq!(actions[0][0].y, Some(200.0));
        assert_eq!(
            *host.answers.lock().unwrap(),
            vec!["Marked · Play button".to_string()]
        );
        bot.close();
    }

    #[tokio::test]
    async fn duplicate_action_skips_once_then_pauses_and_bound_refs_compare_equivalent() {
        let inner = TestHost::new();
        let mut inner_mut = TestHost {
            enable_observe: true,
            ..Arc::try_unwrap(inner).ok().unwrap()
        };
        inner_mut.observe_hint = StdMutex::new(Some("Latest control".to_string()));
        let inner = Arc::new(inner_mut);
        let host = Arc::new(SharedBindHost {
            inner: Arc::clone(&inner),
        });
        let factory = MockFactory::new();
        let mut cfg = GeminiConfig::google("google-test");
        cfg.control_refs = true;
        let bot = GeminiLiveController::with_socket_factory(cfg, host, factory.clone()).unwrap();
        let ws = start_controller(&bot, &factory).await;

        let setup_json = ws.sent()[0].to_string();
        assert!(setup_json.contains("click_control"));
        assert!(!setup_json.contains("\"zoom\""));

        bot.ask("Open the Share menu").await.unwrap();
        for ref_id in ["c111111111111-1", "c222222222222-1", "c333333333333-1"] {
            bot.receive(WireEvent {
                calls: vec![WireToolCall {
                    id: Some(ref_id.to_string()),
                    name: "desktop".to_string(),
                    args: Some(json!({
                        "steps": [{
                            "action": "click_control",
                            "ref": ref_id,
                            "effect": "none"
                        }]
                    })),
                }],
                ..WireEvent::default()
            })
            .await
            .unwrap();
        }
        assert_eq!(inner.actions.lock().unwrap().len(), 1);
        assert!(
            inner
                .answers
                .lock()
                .unwrap()
                .last()
                .unwrap()
                .contains("Paused a repeated action")
        );
        bot.close();
    }

    #[tokio::test]
    async fn lost_google_answer_retries_at_most_twice_and_noise_calls_missed() {
        let host = TestHost::new();
        host.frames.lock().unwrap().push_back(BLUE.to_string());
        host.frames.lock().unwrap().push_back(RED.to_string());
        host.frames.lock().unwrap().push_back(RED.to_string());
        let factory = MockFactory::new();
        let bot = GeminiLiveController::with_socket_factory(
            GeminiConfig::google("google-test"),
            Arc::clone(&host),
            factory.clone(),
        )
        .unwrap();
        let ws = start_controller(&bot, &factory).await;

        bot.ask("Open the report").await.unwrap();
        let before = ws.sent().len();

        // First two lost turns retry with fresh look.
        bot.receive(WireEvent {
            done: true,
            ..WireEvent::default()
        })
        .await
        .unwrap();
        assert_eq!(ws.sent().len(), before + 1);
        assert_eq!(
            ws.sent().last().unwrap()["clientContent"]["turns"][0]["parts"][0]["inlineData"]["data"],
            "cmVk"
        );

        bot.receive(WireEvent {
            done: true,
            ..WireEvent::default()
        })
        .await
        .unwrap();
        assert_eq!(ws.sent().len(), before + 2);

        // Third lost turn with 0 rounds reports missed(quiet = false).
        bot.receive(WireEvent {
            done: true,
            ..WireEvent::default()
        })
        .await
        .unwrap();
        assert_eq!(*host.missed.lock().unwrap(), vec![false]);
        assert!(!bot.has_active_turn());
        bot.close();
    }

    #[tokio::test]
    async fn display_version_change_rejects_stale_spoken_request() {
        let host = TestHost::new();
        host.display_version.store(1, Ordering::Release);
        let factory = MockFactory::new();
        let bot = GeminiLiveController::with_socket_factory(
            GeminiConfig::google("google-test"),
            Arc::clone(&host),
            factory.clone(),
        )
        .unwrap();
        let ws = start_controller(&bot, &factory).await;
        bot.audio(&vec![0u8; 640]);
        settle().await;

        ws.message(&json!({ "voiceActivity": { "type": "ACTIVITY_END" } }));
        settle().await;
        host.display_version.store(2, Ordering::Release);
        bot.screen().unwrap().update(true).await.unwrap();

        ws.message(&json!({
            "toolCall": {
                "functionCalls": [{ "id": "one", "name": "desktop", "args": { "steps": sample_label_steps() } }]
            }
        }));
        settle().await;

        assert!(host.actions.lock().unwrap().is_empty());
        assert!(
            host.errors
                .lock()
                .unwrap()
                .last()
                .is_some_and(|e| e.contains("target changed"))
        );
        bot.close();
    }

    #[tokio::test]
    async fn ask_after_close_is_noop_and_arms_no_timer() {
        let host = TestHost::new();
        let factory = MockFactory::new();
        let bot = GeminiLiveController::with_socket_factory(
            GeminiConfig::google("google-test"),
            Arc::clone(&host),
            factory.clone(),
        )
        .unwrap();
        bot.close();
        bot.ask("hi").await.unwrap();
        assert_eq!(host.armed.load(Ordering::Acquire), 0);
        assert!(host.statuses.lock().unwrap().is_empty());
        assert!(!bot.has_active_turn());
        assert!(!bot.has_turn_timer());
        assert_eq!(factory.count(), 0);
    }

    #[tokio::test]
    async fn max_rounds_pauses_after_20_rounds() {
        let host = TestHost::new();
        let factory = MockFactory::new();
        let bot = GeminiLiveController::with_socket_factory(
            GeminiConfig::google("google-test"),
            Arc::clone(&host),
            factory.clone(),
        )
        .unwrap();
        let _ws = start_controller(&bot, &factory).await;
        bot.ask("Play the game").await.unwrap();

        let mut last_err = None;
        for i in 0..=MAX_ROUNDS {
            let step = json!([{ "action": "click", "effect": "none", "x": i, "y": 5 }]);
            let res = bot
                .receive(WireEvent {
                    calls: vec![WireToolCall {
                        id: Some(format!("call-{i}")),
                        name: "desktop".to_string(),
                        args: Some(json!({ "steps": step })),
                    }],
                    ..WireEvent::default()
                })
                .await;
            if let Err(e) = res {
                last_err = Some(e);
                break;
            }
            bot.receive(WireEvent {
                done: true,
                ..WireEvent::default()
            })
            .await
            .unwrap();
        }
        assert_eq!(host.actions.lock().unwrap().len(), MAX_ROUNDS);
        assert_eq!(last_err.as_deref(), Some(LONG_PAUSE));
        bot.close();
    }

    #[tokio::test]
    async fn preview_emits_once_and_openrouter_loud_audio_barges_in() {
        let host = TestHost::new();
        let factory = MockFactory::new();
        let bot = GeminiLiveController::with_socket_factory(
            GeminiConfig::openrouter("sk-or-test"),
            Arc::clone(&host),
            factory.clone(),
        )
        .unwrap();
        let ws = start_controller(&bot, &factory).await;

        bot.ask("How much flour?").await.unwrap();
        ws.message(&json!({
            "type": "response.output_audio_transcript.delta",
            "delta": "500"
        }));
        ws.message(&json!({
            "type": "response.output_audio_transcript.delta",
            "delta": " grams."
        }));
        ws.message(&json!({
            "type": "openrouter.session.cost",
            "cost_dollars": 0.0125
        }));
        settle().await;
        assert_eq!(*host.previews.lock().unwrap(), vec!["500".to_string()]);
        assert_eq!(*host.costs.lock().unwrap(), vec![0.0125]);

        // Four consecutive loud 20 ms blocks at 24 kHz (960 bytes) trigger local barge-in.
        let mut loud = Vec::with_capacity(960);
        for _ in 0..480 {
            loud.extend_from_slice(&1000i16.to_le_bytes());
        }
        for _ in 0..BARGE_LOUD_BLOCKS {
            bot.audio(&loud);
        }
        assert_eq!(host.cancelled.load(Ordering::Acquire), 1);
        assert_eq!(
            host.answers.lock().unwrap().last().map(String::as_str),
            Some("Listening…")
        );
        bot.close();
    }
}
