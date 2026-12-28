//! Resilient SSE chat-completions vision stream parser ported from OpenSky
//! (`opensky/app/chat-stream.js` and `opensky/app/chat-completions.js`).
//!
//! Key guarantees:
//! - Incremental fatal UTF-8 decoding across arbitrary transport chunk boundaries.
//! - Split CRLF (`\r\n`), bare `\r`, and `\n` SSE framing with bounded total stream
//!   bytes (`16 MiB`) and bounded single-event bytes (`1 MiB`).
//! - Incremental tool-call delta assembly with index, ID-consistency, and JSON-object
//!   argument validation; never leaks raw model text or secrets into error messages.
//! - Explicit `finish_reason` commitment: only `"stop"` (for text) or `"tool_calls"`
//!   (when tool calls were streamed) commits a choice; `"length"` and
//!   `"insufficient_system_resource"` produce a recoverable `InvalidPlan` cutoff error.
//! - Non-SSE JSON fallback (`parse_whole_message`), duplicate tool-ID protection,
//!   text-wrapped tool-plan detection (`detect_desktop_plan_as_text`), and
//!   vision/history payload helpers.

use std::borrow::Cow;
use std::collections::HashSet;
use std::pin::Pin;
use std::time::Duration;

use futures_util::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use thiserror::Error;
use tokio::sync::watch;

/// Maximum total bytes accepted from a single model response (`16 MiB`).
///
/// Providers wrap every few characters in hundreds of bytes of SSE framing, so
/// long thinking traces can grow to megabytes.
pub const MAX_STREAM_BYTES: usize = 16 * 1024 * 1024;

/// Maximum buffered bytes for a single SSE event (`1 MiB`).
pub const MAX_EVENT_BYTES: usize = 1024 * 1024;

/// Default tool name used by OpenSky desktop vision turns.
pub const DEFAULT_TOOL_NAME: &str = "desktop";

/// Default per-request timeout used by OpenSky chat-completions (`90 s`).
pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(90);

/// Maximum number of user/assistant messages retained in rolling history.
pub const MAX_HISTORY_MESSAGES: usize = 8;

/// Maximum repeated identical step batches allowed before bailing out.
pub const MOST_REPEATS: usize = 5;

/// Maximum consecutive identical clicks or `type + tab/down/right` steps allowed
/// (e.g. stepping through a calendar or spreadsheet).
pub const MOST_IN_A_ROW: usize = 12;

/// User-facing hint appended when a model emits a desktop plan as plain text
/// instead of using native tool calls.
pub const DESKTOP_AS_TEXT_HINT: &str =
    "These steps came back as text and didn’t run. Choose a model that supports native tool calls.";

/// History marker recorded when the user interrupts an unfinished turn.
pub const INTERRUPTED_HISTORY_MARKER: &str = "The user interrupted this before it was finished. Some of it may be done. Continue it only if the next request is about it.";

/// Fallback message when the model repeats itself or cannot confirm completion.
pub const UNSURE_COMPLETION_MESSAGE: &str = "Opensky did the first part, but can’t tell if it’s finished. Check the screen, then ask for the next step.";

/// Tool result message sent for secondary tool calls when only one runs per turn.
pub const ONE_AT_A_TIME_TOOL_RESULT: &str =
    "Only one desktop call runs per turn. Wait for the updated screen.";

const CUT_OFF_HINT: &str =
    "Your reply was cut off before it was finished. Send a short, complete one.";
const WRONG_CALL_HINT: &str =
    "Give each call an ID, the name desktop and one complete JSON object as its arguments.";
const NO_ANSWER_HINT: &str = "If the request is finished, say what you did or answer the question. If it isn’t, call desktop.";

/// Errors returned while reading, parsing, or validating a chat-completions stream.
///
/// Error messages are intentionally sanitized and never include raw model output,
/// raw JSON parse snippets, or request headers.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ChatStreamError {
    /// Total stream bytes exceeded `MAX_STREAM_BYTES` or a single event exceeded `MAX_EVENT_BYTES`.
    #[error("The model response was too large.")]
    TooLarge,

    /// Malformed UTF-8, malformed JSON, unexpected schema, mismatched generation ID,
    /// wrong role, refusal, error field, or unexpected `finish_reason`.
    #[error("The model sent an invalid response.")]
    InvalidResponse,

    /// Non-SSE response body could not be decoded as JSON for a named provider.
    #[error("Invalid response from {label}.")]
    InvalidProviderResponse { label: String },

    /// SSE `event: error` frame or chunk containing `error != null` / `type == "error"`.
    #[error("The model stream failed.")]
    StreamFailed,

    /// Invalid tool-call structure (out-of-bounds index, non-function type, conflicting ID,
    /// non-array `tool_calls`, or `tool_calls` committed with a non-`"tool_calls"` finish reason).
    #[error("Unsupported tool request.")]
    UnsupportedToolRequest,

    /// Recoverable error carrying a safe message and a correction hint for a single retry round.
    #[error("{message}")]
    InvalidPlan { message: String, hint: String },

    /// Stream ended (EOF, `[DONE]`, or dropped connection) before a valid `finish_reason`.
    #[error("The model response ended early.")]
    IncompleteResponse,

    /// Model reused a tool call ID already seen in an earlier round of the same turn.
    #[error("Paused · Duplicate tool request.")]
    DuplicateToolRequest { id: String },

    /// Caller cancelled the in-flight request or stream.
    #[error("The model request was aborted.")]
    Aborted,

    /// Request or stream exceeded its deadline.
    #[error("The model request timed out.")]
    Timeout,

    /// Provider returned a non-2xx HTTP status mapped to a safe message.
    #[error("{message}")]
    HttpStatus { status: u16, message: String },
}

impl ChatStreamError {
    /// Recoverable error for a response cut off by `"length"` or `"insufficient_system_resource"`.
    pub fn cut_off_reply() -> Self {
        Self::InvalidPlan {
            message: "The model sent an invalid response.".to_string(),
            hint: CUT_OFF_HINT.to_string(),
        }
    }

    /// Recoverable error for a malformed or unsupported tool call.
    pub fn wrong_call(message: Option<&str>) -> Self {
        Self::InvalidPlan {
            message: message.unwrap_or("Unsupported tool request.").to_string(),
            hint: WRONG_CALL_HINT.to_string(),
        }
    }

    /// Recoverable error when the model returned neither a tool call nor non-empty text.
    pub fn no_answer() -> Self {
        Self::InvalidPlan {
            message: "No answer from this model.".to_string(),
            hint: NO_ANSWER_HINT.to_string(),
        }
    }

    /// Returns `true` if the error is an `InvalidPlan` eligible for a one-shot correction round.
    pub fn is_recoverable_plan(&self) -> bool {
        matches!(self, Self::InvalidPlan { .. })
    }

    /// Maps an HTTP error status code to OpenSky's sanitized provider message.
    pub fn from_http_status(status: u16, label: &str) -> Self {
        let message = match status {
            401 => format!("Check your {label} API key."),
            402 => format!("{label} needs more credits."),
            429 => format!("{label} rate limit reached. Try again shortly."),
            s if s < 500 => format!("{label} returned {s}. Check model availability."),
            s => format!("{label} returned {s}."),
        };
        Self::HttpStatus { status, message }
    }

    /// Formats a provider-facing message for timeout or incomplete-response failures.
    pub fn provider_message(&self, provider: &str) -> String {
        match self {
            Self::Timeout => format_network_failure(NetworkFailureKind::Timeout, provider),
            Self::IncompleteResponse => {
                format_network_failure(NetworkFailureKind::IncompleteResponse, provider)
            }
            other => other.to_string(),
        }
    }
}

/// Sanitized transport/network failure categories (matching `requestFailure` in OpenSky).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetworkFailureKind {
    Timeout,
    IncompleteResponse,
    UntrustedCertificate,
    DnsResolution,
    ConnectionRefused,
    Unreachable,
    Other,
}

/// Formats a user-safe network failure message without ever exposing raw errors or headers.
pub fn format_network_failure(kind: NetworkFailureKind, provider: &str) -> String {
    match kind {
        NetworkFailureKind::Timeout => format!("{provider} timed out. Try again."),
        NetworkFailureKind::IncompleteResponse => {
            format!("The response from {provider} ended early. Check your connection.")
        }
        NetworkFailureKind::UntrustedCertificate => format!(
            "Could not verify the {provider} server certificate. Check your device clock or contact your network administrator."
        ),
        NetworkFailureKind::DnsResolution => {
            format!("Could not resolve {provider}. Check your network and DNS.")
        }
        NetworkFailureKind::ConnectionRefused => {
            format!("The {provider} connection was refused. Check your network or proxy settings.")
        }
        NetworkFailureKind::Unreachable => {
            format!("Could not reach {provider}. Check your network or proxy settings.")
        }
        NetworkFailureKind::Other => {
            format!("{provider} request failed. Check your network and API key.")
        }
    }
}

/// Function name and raw JSON arguments accumulated for a single tool call.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolFunction {
    pub name: String,
    pub arguments: String,
}

/// Assembled function tool call from a streaming or whole chat-completions response.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolFunction,
    /// Optional provider metadata (such as thought signatures) that must be echoed back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_content: Option<Value>,
}

impl ToolCall {
    fn new_empty() -> Self {
        Self {
            id: String::new(),
            kind: "function".to_string(),
            function: ToolFunction::default(),
            extra_content: None,
        }
    }
}

/// Committed assistant message parsed from either an SSE stream or a single JSON response.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AssistantMessage {
    pub role: String,
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_details: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

impl Default for AssistantMessage {
    fn default() -> Self {
        Self {
            role: "assistant".to_string(),
            content: None,
            reasoning: None,
            reasoning_content: None,
            reasoning_details: None,
            tool_calls: None,
        }
    }
}

impl AssistantMessage {
    /// Returns the non-empty trimmed answer text when the message carries a textual reply.
    pub fn non_empty_content(&self) -> Option<&str> {
        self.content
            .as_deref()
            .filter(|text| !text.trim().is_empty())
    }
}

/// Lightweight cooperative cancellation pair backed by `tokio::sync::watch`.
#[derive(Debug, Clone)]
pub struct CancelHandle {
    tx: watch::Sender<bool>,
}

/// Receiver side of [`CancelHandle`] passed to async stream readers.
#[derive(Debug, Clone)]
pub struct CancelSignal {
    rx: watch::Receiver<bool>,
}

impl CancelHandle {
    /// Creates a new `(CancelHandle, CancelSignal)` pair in the non-cancelled state.
    pub fn pair() -> (Self, CancelSignal) {
        let (tx, rx) = watch::channel(false);
        (Self { tx }, CancelSignal { rx })
    }

    /// Triggers cancellation for all cloned [`CancelSignal`] handles.
    pub fn cancel(&self) {
        let _ = self.tx.send(true);
    }

    /// Returns `true` if cancellation has already been requested.
    pub fn is_cancelled(&self) -> bool {
        *self.tx.borrow()
    }
}

impl CancelSignal {
    /// Returns `true` if cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        *self.rx.borrow()
    }

    /// Resolves once cancellation is triggered (or immediately if already cancelled).
    pub async fn cancelled(&self) {
        let mut rx = self.rx.clone();
        if *rx.borrow() {
            return;
        }
        while rx.changed().await.is_ok() {
            if *rx.borrow() {
                return;
            }
        }
    }
}

/// Returns `true` when `finish_reason` indicates the provider ran out of tokens or resources.
pub fn is_cut_off(reason: &str) -> bool {
    matches!(reason, "length" | "insufficient_system_resource")
}

/// Parses `call.function.arguments` as a JSON object, returning `None` for invalid JSON or
/// non-object values without exposing raw text.
pub fn read_arguments(call: &ToolCall) -> Option<Map<String, Value>> {
    match serde_json::from_str::<Value>(&call.function.arguments) {
        Ok(Value::Object(map)) => Some(map),
        _ => None,
    }
}

/// Returns `true` if `content_type` is `text/event-stream` (case-insensitive, with optional params).
pub fn is_event_stream_content_type(content_type: Option<&str>) -> bool {
    let Some(raw) = content_type else {
        return false;
    };
    let trimmed = raw.trim_start();
    const PREFIX: &str = "text/event-stream";
    if trimmed.len() < PREFIX.len() {
        return false;
    }
    let (head, tail) = trimmed.split_at(PREFIX.len());
    if !head.eq_ignore_ascii_case(PREFIX) {
        return false;
    }
    let after = tail.trim_start();
    after.is_empty() || after.starts_with(';')
}

fn is_truthy_json(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|v| v != 0.0 && !v.is_nan()),
        Value::String(s) => !s.is_empty(),
        Value::Array(_) | Value::Object(_) => true,
    }
}

fn is_error_event_line(line: &str) -> bool {
    const PREFIX: &str = "event:";
    if line.len() < PREFIX.len() {
        return false;
    }
    let (head, tail) = line.split_at(PREFIX.len());
    head.eq_ignore_ascii_case(PREFIX) && tail.trim().eq_ignore_ascii_case("error")
}

/// Incremental, byte-level SSE parser with fatal UTF-8 validation and strict size caps.
///
/// Handles transport chunks split mid-UTF-8 codepoint, mid-`\r\n`, mid-field, or mid-JSON.
#[derive(Debug, Clone)]
pub struct SseEventParser {
    max_bytes: usize,
    max_event_bytes: usize,
    total_bytes: usize,
    utf8_pending: Vec<u8>,
    partial: String,
    data: String,
    last_cr: bool,
    done: bool,
}

impl Default for SseEventParser {
    fn default() -> Self {
        Self::new()
    }
}

impl SseEventParser {
    /// Creates a parser with OpenSky's default `16 MiB` stream cap and `1 MiB` event cap.
    pub fn new() -> Self {
        Self::with_limits(MAX_STREAM_BYTES, MAX_EVENT_BYTES)
    }

    /// Creates a parser with custom total-stream and per-event byte limits.
    pub fn with_limits(max_bytes: usize, max_event_bytes: usize) -> Self {
        Self {
            max_bytes,
            max_event_bytes,
            total_bytes: 0,
            utf8_pending: Vec::with_capacity(4),
            partial: String::new(),
            data: String::new(),
            last_cr: false,
            done: false,
        }
    }

    /// Returns `true` if a `[DONE]` sentinel frame has been received.
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Total raw transport bytes fed into the parser so far.
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Feeds raw transport bytes and returns any complete JSON SSE events parsed from them.
    pub fn feed_bytes(&mut self, chunk: &[u8]) -> Result<Vec<Value>, ChatStreamError> {
        if self.done || chunk.is_empty() {
            return Ok(Vec::new());
        }

        self.total_bytes = self.total_bytes.saturating_add(chunk.len());
        if self.total_bytes > self.max_bytes {
            return Err(ChatStreamError::TooLarge);
        }

        let decoded = self.decode_utf8_chunk(chunk)?;
        if decoded.is_empty() {
            return Ok(Vec::new());
        }

        self.feed_str(&decoded)
    }

    fn decode_utf8_chunk<'a>(&mut self, chunk: &'a [u8]) -> Result<Cow<'a, str>, ChatStreamError> {
        if self.utf8_pending.is_empty() {
            return match std::str::from_utf8(chunk) {
                Ok(valid) => Ok(Cow::Borrowed(valid)),
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if err.error_len().is_some() {
                        return Err(ChatStreamError::InvalidResponse);
                    }
                    // Incomplete multi-byte UTF-8 character at chunk boundary: buffer for next chunk.
                    self.utf8_pending.extend_from_slice(&chunk[valid_up_to..]);
                    let valid = std::str::from_utf8(&chunk[..valid_up_to])
                        .map_err(|_| ChatStreamError::InvalidResponse)?;
                    Ok(Cow::Borrowed(valid))
                }
            };
        }

        let mut combined = Vec::with_capacity(self.utf8_pending.len() + chunk.len());
        combined.extend_from_slice(&self.utf8_pending);
        combined.extend_from_slice(chunk);
        self.utf8_pending.clear();

        match String::from_utf8(combined) {
            Ok(valid) => Ok(Cow::Owned(valid)),
            Err(err) => {
                let utf8_err = err.utf8_error();
                if utf8_err.error_len().is_some() {
                    return Err(ChatStreamError::InvalidResponse);
                }
                let valid_up_to = utf8_err.valid_up_to();
                let mut bytes = err.into_bytes();
                // Incomplete multi-byte UTF-8 character at chunk boundary: buffer for next chunk.
                self.utf8_pending.extend_from_slice(&bytes[valid_up_to..]);
                bytes.truncate(valid_up_to);
                String::from_utf8(bytes)
                    .map(Cow::Owned)
                    .map_err(|_| ChatStreamError::InvalidResponse)
            }
        }
    }

    fn feed_str(&mut self, input: &str) -> Result<Vec<Value>, ChatStreamError> {
        let mut text = input;
        if self.last_cr && text.starts_with('\n') {
            text = &text[1..];
        }
        self.last_cr = text.ends_with('\r');

        let mut events = Vec::new();
        let bytes = text.as_bytes();
        let mut start = 0usize;
        let mut i = 0usize;

        while i < bytes.len() {
            let b = bytes[i];
            if b == b'\r' || b == b'\n' {
                let segment = &text[start..i];

                if b == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                    i += 2;
                } else {
                    i += 1;
                }
                start = i;

                let event = if self.partial.is_empty() {
                    self.process_line(segment)?
                } else {
                    let mut full = std::mem::take(&mut self.partial);
                    full.push_str(segment);
                    let res = self.process_line(&full)?;
                    full.clear();
                    self.partial = full;
                    res
                };
                if let Some(event) = event {
                    events.push(event);
                }
                if self.done {
                    return Ok(events);
                }
                if self.partial.len() + self.data.len() > self.max_event_bytes {
                    return Err(ChatStreamError::TooLarge);
                }
            } else {
                i += 1;
            }
        }

        if start < text.len() {
            self.partial.push_str(&text[start..]);
        }
        if self.partial.len() + self.data.len() > self.max_event_bytes {
            return Err(ChatStreamError::TooLarge);
        }

        Ok(events)
    }

    fn process_line(&mut self, line: &str) -> Result<Option<Value>, ChatStreamError> {
        if let Some(rest) = line.strip_prefix("data:") {
            let payload = rest.strip_prefix(' ').unwrap_or(rest);
            self.data.push('\n');
            self.data.push_str(payload);
            return Ok(None);
        }
        if line == "data" {
            self.data.push('\n');
            return Ok(None);
        }
        if is_error_event_line(line) {
            return Err(ChatStreamError::StreamFailed);
        }
        if line.is_empty() && !self.data.is_empty() {
            if self.data.trim() == "[DONE]" {
                self.done = true;
                self.data.clear();
                return Ok(None);
            }
            let raw = std::mem::take(&mut self.data);
            // Never expose serde_json error text (may quote private model output).
            let parsed = serde_json::from_str::<Value>(&raw)
                .map_err(|_| ChatStreamError::InvalidResponse)?;
            return Ok(Some(parsed));
        }
        Ok(None)
    }
}

/// Appends a single streaming tool-call delta piece into `calls`.
///
/// Mirrors `appendTool(calls, part)` from `opensky/app/chat-stream.js`.
pub fn append_tool_delta(calls: &mut Vec<ToolCall>, part: &Value) -> Result<(), ChatStreamError> {
    let Some(obj) = part.as_object() else {
        return Err(ChatStreamError::UnsupportedToolRequest);
    };

    let index = match obj.get("index") {
        None | Some(Value::Null) => 0usize,
        Some(Value::Number(n)) => {
            let Some(idx) = n.as_u64() else {
                return Err(ChatStreamError::UnsupportedToolRequest);
            };
            usize::try_from(idx).map_err(|_| ChatStreamError::UnsupportedToolRequest)?
        }
        Some(_) => return Err(ChatStreamError::UnsupportedToolRequest),
    };

    if index > calls.len() {
        return Err(ChatStreamError::UnsupportedToolRequest);
    }

    if let Some(kind) = obj.get("type")
        && !kind.is_null()
        && kind.as_str() != Some("function")
    {
        return Err(ChatStreamError::UnsupportedToolRequest);
    }

    if index == calls.len() {
        calls.push(ToolCall::new_empty());
    }
    let call = &mut calls[index];

    if let Some(id_val) = obj.get("id")
        && !id_val.is_null()
    {
        let Some(id_str) = id_val.as_str() else {
            return Err(ChatStreamError::UnsupportedToolRequest);
        };
        let other = !id_str.is_empty() && id_str != call.id;
        if !call.id.is_empty() && other {
            return Err(ChatStreamError::UnsupportedToolRequest);
        }
        if !id_str.is_empty() {
            call.id = id_str.to_string();
        }
    }

    if let Some(fn_val) = obj.get("function")
        && !fn_val.is_null()
    {
        let Some(fn_obj) = fn_val.as_object() else {
            return Err(ChatStreamError::InvalidResponse);
        };
        if let Some(name_val) = fn_obj.get("name")
            && !name_val.is_null()
        {
            let Some(name_str) = name_val.as_str() else {
                return Err(ChatStreamError::InvalidResponse);
            };
            call.function.name.push_str(name_str);
        }
        if let Some(args_val) = fn_obj.get("arguments")
            && !args_val.is_null()
        {
            let Some(args_str) = args_val.as_str() else {
                return Err(ChatStreamError::InvalidResponse);
            };
            call.function.arguments.push_str(args_str);
        }
    }

    if let Some(extra) = obj.get("extra_content")
        && !extra.is_null()
    {
        call.extra_content = Some(extra.clone());
    }

    Ok(())
}

/// Parses a non-streaming JSON chat-completions response (`wholeMessage` in OpenSky).
///
/// Returns `Ok(None)` when the response has no choices or no message (without being cut off).
pub fn parse_whole_message(result: &Value) -> Result<Option<AssistantMessage>, ChatStreamError> {
    if result.is_null() {
        return Ok(None);
    }
    let Some(obj) = result.as_object() else {
        return Err(ChatStreamError::InvalidResponse);
    };
    if obj.get("error").is_some_and(|v| !v.is_null())
        || obj.get("type").and_then(Value::as_str) == Some("error")
    {
        return Err(ChatStreamError::InvalidResponse);
    }

    let Some(choices_val) = obj.get("choices") else {
        return Ok(None);
    };
    let Some(choices) = choices_val.as_array() else {
        return Err(ChatStreamError::InvalidResponse);
    };
    if choices.len() > 1 {
        return Err(ChatStreamError::InvalidResponse);
    }
    if choices.is_empty() {
        return Ok(None);
    }

    let Some(choice) = choices[0].as_object() else {
        return Err(ChatStreamError::InvalidResponse);
    };

    let message_opt = match choice.get("message") {
        None | Some(Value::Null) => None,
        Some(Value::Object(m)) => Some(m),
        Some(_) => return Err(ChatStreamError::InvalidResponse),
    };

    let has_tool_calls = message_opt
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array)
        .is_some_and(|arr| !arr.is_empty());
    let expected = if has_tool_calls { "tool_calls" } else { "stop" };

    let finish_reason = choice.get("finish_reason");
    let cut = finish_reason
        .and_then(Value::as_str)
        .is_some_and(is_cut_off);

    let bad_index = choice
        .get("index")
        .is_some_and(|idx| idx.as_u64() != Some(0));
    let bad_finish = finish_reason.is_some_and(|fr| fr.as_str() != Some(expected) && !cut);

    if choice.get("error").is_some_and(|v| !v.is_null()) || bad_index || bad_finish {
        return Err(ChatStreamError::InvalidResponse);
    }

    let Some(msg) = message_opt else {
        if cut {
            return Err(ChatStreamError::cut_off_reply());
        }
        return Ok(None);
    };

    if msg.get("error").is_some_and(|v| !v.is_null())
        || msg.get("refusal").is_some_and(is_truthy_json)
        || msg
            .get("role")
            .is_some_and(|r| !r.is_null() && r.as_str() != Some("assistant"))
        || msg.get("function_call").is_some_and(|v| !v.is_null())
        || msg
            .get("tool_calls")
            .is_some_and(|tc| !tc.is_null() && !tc.is_array())
    {
        return Err(ChatStreamError::InvalidResponse);
    }

    if cut {
        return Err(ChatStreamError::cut_off_reply());
    }

    let content = match msg.get("content") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => None,
    };
    let reasoning = msg
        .get("reasoning")
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let reasoning_content = msg
        .get("reasoning_content")
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let reasoning_details = msg
        .get("reasoning_details")
        .and_then(Value::as_array)
        .cloned();

    let tool_calls = if let Some(arr) = msg.get("tool_calls").and_then(Value::as_array) {
        let mut parsed_calls = Vec::with_capacity(arr.len());
        for item in arr {
            parsed_calls.push(parse_whole_tool_call(item));
        }
        Some(parsed_calls)
    } else {
        None
    };

    Ok(Some(AssistantMessage {
        role: "assistant".to_string(),
        content,
        reasoning,
        reasoning_content,
        reasoning_details,
        tool_calls,
    }))
}

fn parse_whole_tool_call(item: &Value) -> ToolCall {
    let mut call = ToolCall::new_empty();
    let Some(obj) = item.as_object() else {
        return call;
    };
    if let Some(id) = obj.get("id").and_then(Value::as_str) {
        call.id = id.to_string();
    }
    if let Some(kind) = obj.get("type").and_then(Value::as_str) {
        call.kind = kind.to_string();
    }
    if let Some(fn_obj) = obj.get("function").and_then(Value::as_object) {
        if let Some(name) = fn_obj.get("name").and_then(Value::as_str) {
            call.function.name = name.to_string();
        }
        if let Some(args) = fn_obj.get("arguments").and_then(Value::as_str) {
            call.function.arguments = args.to_string();
        }
    }
    if let Some(extra) = obj.get("extra_content")
        && !extra.is_null()
    {
        call.extra_content = Some(extra.clone());
    }
    call
}

/// Stateful accumulator that drives [`SseEventParser`] and assembles a complete
/// [`AssistantMessage`] from OpenAI-compatible SSE chunks.
#[derive(Debug, Clone)]
pub struct ChatStreamAccumulator {
    sse: SseEventParser,
    message: AssistantMessage,
    calls: Vec<ToolCall>,
    generation: Option<String>,
    committed: Option<AssistantMessage>,
}

impl Default for ChatStreamAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl ChatStreamAccumulator {
    /// Creates a new stream accumulator with default OpenSky byte limits.
    pub fn new() -> Self {
        Self {
            sse: SseEventParser::new(),
            message: AssistantMessage::default(),
            calls: Vec::new(),
            generation: None,
            committed: None,
        }
    }

    /// Creates a new stream accumulator with custom byte limits.
    pub fn with_limits(max_bytes: usize, max_event_bytes: usize) -> Self {
        Self {
            sse: SseEventParser::with_limits(max_bytes, max_event_bytes),
            message: AssistantMessage::default(),
            calls: Vec::new(),
            generation: None,
            committed: None,
        }
    }

    /// Returns `true` once a choice has committed via a valid `finish_reason`.
    pub fn is_committed(&self) -> bool {
        self.committed.is_some()
    }

    /// Feeds raw SSE bytes, invoking `on_text` with the cumulative assistant content whenever
    /// a non-empty `delta.content` arrives. Returns `Ok(Some(message))` as soon as a valid
    /// `finish_reason` commits the choice.
    pub fn feed_bytes<F>(
        &mut self,
        bytes: &[u8],
        mut on_text: F,
    ) -> Result<Option<AssistantMessage>, ChatStreamError>
    where
        F: FnMut(&str),
    {
        if self.committed.is_some() {
            return Ok(self.committed.clone());
        }
        let events = self.sse.feed_bytes(bytes)?;
        for chunk in events {
            if let Some(msg) = self.feed_chunk(&chunk, &mut on_text)? {
                return Ok(Some(msg));
            }
        }
        Ok(None)
    }

    /// Processes a single already-parsed JSON SSE chunk.
    pub fn feed_chunk<F>(
        &mut self,
        chunk: &Value,
        mut on_text: F,
    ) -> Result<Option<AssistantMessage>, ChatStreamError>
    where
        F: FnMut(&str),
    {
        if self.committed.is_some() {
            return Ok(self.committed.clone());
        }
        let Some(obj) = chunk.as_object() else {
            return Err(ChatStreamError::InvalidResponse);
        };
        if obj.get("error").is_some_and(|v| !v.is_null())
            || obj.get("type").and_then(Value::as_str) == Some("error")
        {
            return Err(ChatStreamError::StreamFailed);
        }

        let Some(choices) = obj.get("choices").and_then(Value::as_array) else {
            return Err(ChatStreamError::InvalidResponse);
        };
        if choices.is_empty() {
            // Usage-only trailing chunk.
            return Ok(None);
        }

        if let Some(id_val) = obj.get("id")
            && !id_val.is_null()
        {
            let Some(id_str) = id_val.as_str() else {
                return Err(ChatStreamError::InvalidResponse);
            };
            match &self.generation {
                None => self.generation = Some(id_str.to_string()),
                Some(existing) if existing != id_str => {
                    return Err(ChatStreamError::InvalidResponse);
                }
                Some(_) => {}
            }
        }

        if choices.len() != 1 {
            return Err(ChatStreamError::InvalidResponse);
        }
        let Some(choice) = choices[0].as_object() else {
            return Err(ChatStreamError::InvalidResponse);
        };
        if choice.get("error").is_some_and(|v| !v.is_null())
            || choice
                .get("index")
                .is_some_and(|idx| idx.as_u64() != Some(0))
            || choice.get("message").is_some_and(|v| !v.is_null())
        {
            return Err(ChatStreamError::InvalidResponse);
        }

        let delta_empty = Map::new();
        let delta = match choice.get("delta") {
            None | Some(Value::Null) => &delta_empty,
            Some(Value::Object(d)) => d,
            Some(_) => return Err(ChatStreamError::InvalidResponse),
        };

        if delta.get("error").is_some_and(|v| !v.is_null())
            || delta.get("function_call").is_some_and(|v| !v.is_null())
            || delta.get("refusal").is_some_and(is_truthy_json)
            || delta
                .get("role")
                .is_some_and(|r| !r.is_null() && r.as_str() != Some("assistant"))
        {
            return Err(ChatStreamError::InvalidResponse);
        }

        let mut appended_non_empty_content = false;
        if let Some(val) = delta.get("content")
            && !val.is_null()
        {
            let Some(s) = val.as_str() else {
                return Err(ChatStreamError::InvalidResponse);
            };
            let target = self.message.content.get_or_insert_with(String::new);
            target.push_str(s);
            if !s.is_empty() {
                appended_non_empty_content = true;
            }
        }
        if let Some(val) = delta.get("reasoning")
            && !val.is_null()
        {
            let Some(s) = val.as_str() else {
                return Err(ChatStreamError::InvalidResponse);
            };
            let target = self.message.reasoning.get_or_insert_with(String::new);
            target.push_str(s);
        }
        if let Some(val) = delta.get("reasoning_content")
            && !val.is_null()
        {
            let Some(s) = val.as_str() else {
                return Err(ChatStreamError::InvalidResponse);
            };
            let target = self
                .message
                .reasoning_content
                .get_or_insert_with(String::new);
            target.push_str(s);
        }

        if let Some(details_val) = delta.get("reasoning_details")
            && !details_val.is_null()
        {
            let Some(details_arr) = details_val.as_array() else {
                return Err(ChatStreamError::InvalidResponse);
            };
            let target = self.message.reasoning_details.get_or_insert_with(Vec::new);
            target.extend(details_arr.iter().cloned());
        }

        if let Some(tools_val) = delta.get("tool_calls")
            && !tools_val.is_null()
        {
            let Some(tools_arr) = tools_val.as_array() else {
                return Err(ChatStreamError::UnsupportedToolRequest);
            };
            for part in tools_arr {
                append_tool_delta(&mut self.calls, part)?;
            }
        }

        if appended_non_empty_content && let Some(full) = self.message.content.as_deref() {
            on_text(full);
        }

        // Only an explicit, matching finish_reason commits the choice.
        let Some(finish_val) = choice.get("finish_reason") else {
            return Ok(None);
        };
        if finish_val.is_null() {
            return Ok(None);
        }
        let reason = finish_val.as_str();
        if reason.is_some_and(is_cut_off) {
            return Err(ChatStreamError::cut_off_reply());
        }

        if !self.calls.is_empty() {
            if reason != Some("tool_calls") {
                return Err(ChatStreamError::UnsupportedToolRequest);
            }
            if self.calls.iter().any(|call| {
                call.id.trim().is_empty()
                    || call.function.name.trim().is_empty()
                    || read_arguments(call).is_none()
            }) {
                return Err(ChatStreamError::wrong_call(None));
            }
            self.message.tool_calls = Some(std::mem::take(&mut self.calls));
        } else if reason != Some("stop") {
            return Err(ChatStreamError::InvalidResponse);
        }

        let committed = self.message.clone();
        self.committed = Some(committed.clone());
        Ok(Some(committed))
    }

    /// Finalizes the stream at EOF or `[DONE]`, returning the committed message or
    /// [`ChatStreamError::IncompleteResponse`] if the stream ended before a finish reason.
    pub fn finish(self) -> Result<AssistantMessage, ChatStreamError> {
        self.committed.ok_or(ChatStreamError::IncompleteResponse)
    }
}

/// Reads an async byte stream of SSE frames into a committed [`AssistantMessage`].
///
/// Matches OpenSky's `readMessage` semantics:
/// - Aborts immediately if `cancel` is triggered.
/// - Enforces an optional overall deadline (`timeout`).
/// - Treats a dropped transport stream error as an early EOF (`IncompleteResponse`) unless
///   cancellation or timeout fired.
pub async fn read_sse_stream<S, B, E, F>(
    stream: S,
    cancel: Option<&CancelSignal>,
    timeout: Option<Duration>,
    mut on_text: F,
) -> Result<AssistantMessage, ChatStreamError>
where
    S: Stream<Item = Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    F: FnMut(&str),
{
    let work = read_sse_stream_inner(stream, cancel, &mut on_text);
    match timeout {
        Some(limit) => match tokio::time::timeout(limit, work).await {
            Ok(result) => result,
            Err(_) => {
                if cancel.is_some_and(CancelSignal::is_cancelled) {
                    Err(ChatStreamError::Aborted)
                } else {
                    Err(ChatStreamError::Timeout)
                }
            }
        },
        None => work.await,
    }
}

async fn read_sse_stream_inner<S, B, E, F>(
    mut stream: S,
    cancel: Option<&CancelSignal>,
    on_text: &mut F,
) -> Result<AssistantMessage, ChatStreamError>
where
    S: Stream<Item = Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    F: FnMut(&str),
{
    let mut acc = ChatStreamAccumulator::new();

    loop {
        if cancel.is_some_and(CancelSignal::is_cancelled) {
            return Err(ChatStreamError::Aborted);
        }

        let next_item = match cancel {
            Some(sig) => {
                tokio::select! {
                    biased;
                    _ = sig.cancelled() => return Err(ChatStreamError::Aborted),
                    item = stream.next() => item,
                }
            }
            None => stream.next().await,
        };

        if cancel.is_some_and(CancelSignal::is_cancelled) {
            return Err(ChatStreamError::Aborted);
        }

        let Some(chunk_res) = next_item else {
            break;
        };

        let Ok(chunk) = chunk_res else {
            // A dropped connection is an early end, just like EOF before a finish.
            break;
        };

        if let Some(msg) = acc.feed_bytes(chunk.as_ref(), &mut *on_text)? {
            return Ok(msg);
        }

        if acc.sse.is_done() {
            break;
        }
    }

    acc.finish()
}

/// Reads a `reqwest::Response` as either an SSE stream (`text/event-stream`) or a single
/// JSON response (`parse_whole_message`), with cancellation, timeout, and size limits.
pub async fn read_reqwest_response<F>(
    response: reqwest::Response,
    cancel: Option<&CancelSignal>,
    timeout: Option<Duration>,
    label: &str,
    mut on_text: F,
) -> Result<Option<AssistantMessage>, ChatStreamError>
where
    F: FnMut(&str),
{
    if cancel.is_some_and(CancelSignal::is_cancelled) {
        return Err(ChatStreamError::Aborted);
    }

    let status = response.status();
    if !status.is_success() {
        return Err(ChatStreamError::from_http_status(status.as_u16(), label));
    }

    let is_sse = is_event_stream_content_type(
        response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
    );

    if is_sse {
        let mut byte_stream: Pin<Box<_>> = Box::pin(response.bytes_stream());
        let msg = read_sse_stream(&mut byte_stream, cancel, timeout, &mut on_text).await?;
        return Ok(Some(msg));
    }

    // Non-SSE JSON fallback with bounded body size.
    let label_owned = label.to_string();
    let read_json = async move {
        let mut body = Vec::new();
        let mut stream = Box::pin(response.bytes_stream());
        while let Some(item) = match cancel {
            Some(sig) => {
                tokio::select! {
                    biased;
                    _ = sig.cancelled() => return Err(ChatStreamError::Aborted),
                    next = stream.next() => next,
                }
            }
            None => stream.next().await,
        } {
            let chunk = item.map_err(|_| ChatStreamError::InvalidProviderResponse {
                label: label_owned.clone(),
            })?;
            if body.len().saturating_add(chunk.len()) > MAX_STREAM_BYTES {
                return Err(ChatStreamError::TooLarge);
            }
            body.extend_from_slice(&chunk);
        }
        if cancel.is_some_and(CancelSignal::is_cancelled) {
            return Err(ChatStreamError::Aborted);
        }
        let value = serde_json::from_slice::<Value>(&body).map_err(|_| {
            ChatStreamError::InvalidProviderResponse {
                label: label_owned.clone(),
            }
        })?;
        parse_whole_message(&value)
    };

    match timeout {
        Some(limit) => match tokio::time::timeout(limit, read_json).await {
            Ok(res) => res,
            Err(_) => {
                if cancel.is_some_and(CancelSignal::is_cancelled) {
                    Err(ChatStreamError::Aborted)
                } else {
                    Err(ChatStreamError::Timeout)
                }
            }
        },
        None => read_json.await,
    }
}

/// Validates tool calls on a committed assistant message (`callsIn` from `chat-completions.js`).
///
/// Enforces:
/// - Every call has a non-empty string ID and matches `expected_tool_name`.
/// - No call ID duplicates an ID already recorded in `seen_ids` (mutating `seen_ids` as it goes).
/// - The first call's arguments parse as a valid JSON object.
pub fn validate_tool_calls<'a>(
    message: &'a AssistantMessage,
    seen_ids: &mut HashSet<String>,
    expected_tool_name: &str,
    label: &str,
) -> Result<&'a [ToolCall], ChatStreamError> {
    let calls = message.tool_calls.as_deref().unwrap_or(&[]);
    if calls
        .iter()
        .any(|call| call.id.is_empty() || call.function.name != expected_tool_name)
    {
        return Err(ChatStreamError::wrong_call(None));
    }
    for call in calls {
        if !seen_ids.insert(call.id.clone()) {
            return Err(ChatStreamError::DuplicateToolRequest {
                id: call.id.clone(),
            });
        }
    }
    if let Some(first) = calls.first()
        && read_arguments(first).is_none()
    {
        return Err(ChatStreamError::wrong_call(Some(&format!(
            "Invalid tool arguments from {label}."
        ))));
    }
    Ok(calls)
}

/// Detects when a model emitted a `{"steps": [...]}` desktop plan as plain text (optionally
/// wrapped in `<tool_call>...</tool_call>`, including gateways that emit an extra `}` before
/// `</tool_call>`).
///
/// Mirrors `desktopAsText` in `chat-completions.js`. Never dispatches the text — only used to
/// attach [`DESKTOP_AS_TEXT_HINT`].
pub fn detect_desktop_plan_as_text(content: &str) -> bool {
    let trimmed = content.trim();
    if !trimmed.starts_with('{') && !trimmed.starts_with("<tool_call>") {
        return false;
    }

    let without_open = trimmed.strip_prefix("<tool_call>").unwrap_or(trimmed);
    let candidate = if let Some(before_close) = without_open.strip_suffix("</tool_call>") {
        let before_ws = before_close.trim_end();
        if before_ws.ends_with("}}") {
            before_ws.strip_suffix('}').unwrap_or(before_ws)
        } else if before_ws.ends_with('}') {
            before_ws
        } else {
            return false;
        }
    } else {
        without_open
    };

    let Ok(Value::Object(plan)) = serde_json::from_str::<Value>(candidate) else {
        return false;
    };
    if plan.len() != 1 {
        return false;
    }
    let Some(Value::Array(steps)) = plan.get("steps") else {
        return false;
    };
    !steps.is_empty()
        && steps.iter().all(|step| {
            step.as_object()
                .and_then(|obj| obj.get("action"))
                .and_then(Value::as_str)
                .is_some_and(|a| !a.trim().is_empty())
        })
}

/// Builds the one-shot correction prompt appended after a recoverable `InvalidPlan` error.
pub fn build_correction_prompt(
    error: &ChatStreamError,
    single_step_zoom: bool,
    max_steps: usize,
) -> Option<String> {
    let ChatStreamError::InvalidPlan { message, hint } = error else {
        return None;
    };
    let size = if single_step_zoom {
        "one step".to_string()
    } else {
        format!("1 to {max_steps} steps")
    };
    let reason = if hint.is_empty() {
        String::new()
    } else {
        format!(" {}. {hint}", message.trim_end_matches('.'))
    };
    Some(format!(
        "Nothing ran in your last call.{reason} Do not repeat earlier actions. Send a steps array with {size} in the next desktop call, or answer in text if no action is needed."
    ))
}

/// Builds a multimodal vision user message payload (`text`/`input_audio` + optional `hint` +
/// `image_url`) matching OpenSky's `ChatCompletions.ask` loop.
pub fn build_vision_user_message(
    round_index: usize,
    text_prompt: Option<&str>,
    wav_base64: Option<&str>,
    mode_prompt: Option<&str>,
    hint: Option<&str>,
    image_data_url: &str,
) -> Value {
    let mut content = Vec::with_capacity(3);
    if round_index > 0 {
        content.push(json!({
            "type": "text",
            "text": mode_prompt.unwrap_or("Updated screen after your actions."),
        }));
    } else if let Some(audio_b64) = wav_base64 {
        let raw_b64 = audio_b64
            .split_once(',')
            .map(|(_, data)| data)
            .unwrap_or(audio_b64);
        content.push(json!({
            "type": "input_audio",
            "input_audio": {
                "format": "wav",
                "data": raw_b64,
            }
        }));
    } else {
        content.push(json!({
            "type": "text",
            "text": text_prompt.unwrap_or_default(),
        }));
    }

    if let Some(hint_text) = hint
        && !hint_text.is_empty()
    {
        content.push(json!({
            "type": "text",
            "text": hint_text,
        }));
    }

    content.push(json!({
        "type": "image_url",
        "image_url": { "url": image_data_url },
    }));

    json!({
        "role": "user",
        "content": content,
    })
}

/// Rolling user/assistant conversation history preserving `reasoning_content` for thinking models
/// (such as DeepSeek) and capping at `MAX_HISTORY_MESSAGES` (8).
#[derive(Debug, Clone, Default)]
pub struct ConversationHistory {
    messages: Vec<Value>,
    thinks: bool,
}

impl ConversationHistory {
    /// Creates an empty conversation history.
    pub fn new() -> Self {
        Self::default()
    }

    /// Marks the session as using a reasoning model that requires `reasoning_content` on
    /// assistant turns.
    pub fn mark_thinking(&mut self) {
        self.thinks = true;
    }

    /// Returns `true` if the last stored message was an interrupted turn marker.
    pub fn last_was_interrupted(&self) -> bool {
        self.messages
            .last()
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            == Some(INTERRUPTED_HISTORY_MARKER)
    }

    /// Appends a user/assistant exchange and trims to the last [`MAX_HISTORY_MESSAGES`].
    pub fn remember(&mut self, user_text: Option<&str>, answer: &str, reasoning: Option<&str>) {
        let user_content = user_text
            .filter(|s| !s.is_empty())
            .unwrap_or("Previous spoken request");
        self.messages.push(json!({
            "role": "user",
            "content": user_content,
        }));

        let mut assistant = Map::new();
        assistant.insert("role".to_string(), Value::String("assistant".to_string()));
        assistant.insert("content".to_string(), Value::String(answer.to_string()));
        if self.thinks {
            assistant.insert(
                "reasoning_content".to_string(),
                Value::String(reasoning.unwrap_or_default().to_string()),
            );
        }
        self.messages.push(Value::Object(assistant));

        if self.messages.len() > MAX_HISTORY_MESSAGES {
            let excess = self.messages.len() - MAX_HISTORY_MESSAGES;
            self.messages.drain(..excess);
        }
    }

    /// Returns the retained history messages.
    pub fn messages(&self) -> &[Value] {
        &self.messages
    }

    /// Clears all stored history messages.
    pub fn clear(&mut self) {
        self.messages.clear();
    }
}

/// Minimal step summary used by [`RepeatGuard`] to detect stuck model loops.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepFingerprint {
    pub action: String,
    pub text: Option<String>,
    pub signature: String,
}

/// Detects when weaker models repeat identical click/type batches across rounds
/// (port of `past`, `movesOn`, `mostRepeats`, `mostInARow` in `chat-completions.js`).
#[derive(Debug, Clone, Default)]
pub struct RepeatGuard {
    past: Vec<Vec<StepFingerprint>>,
}

impl RepeatGuard {
    /// Creates a new empty repeat guard.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if `steps` has repeated too many times and the loop should stop.
    pub fn should_bail(&self, steps: &[StepFingerprint]) -> bool {
        let known = self
            .past
            .iter()
            .filter(|prev| prev.as_slice() == steps)
            .count();
        if known == 0 {
            return false;
        }
        let is_single_click = steps.len() == 1 && steps[0].action == "click";
        let is_move_on = is_moves_on(steps);
        let in_a_row = (is_move_on || is_single_click)
            && self
                .past
                .iter()
                .rev()
                .take(known)
                .all(|prev| prev.as_slice() == steps);

        let limit = if in_a_row {
            MOST_IN_A_ROW
        } else {
            MOST_REPEATS
        };
        known >= limit
    }

    /// Records a batch of executed steps if any step leaves traces (`*click*` or `type`).
    pub fn record(&mut self, steps: Vec<StepFingerprint>) {
        if steps.iter().any(leaves_traces) {
            self.past.push(steps);
        }
    }
}

fn is_moves_on(steps: &[StepFingerprint]) -> bool {
    if steps.len() != 2 {
        return false;
    }
    steps[0].action == "type"
        && steps[1].action == "press"
        && matches!(
            steps[1].text.as_deref(),
            Some("tab") | Some("down") | Some("right")
        )
}

fn leaves_traces(step: &StepFingerprint) -> bool {
    step.action.contains("click") || step.action == "type"
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::stream;

    fn sse_frame(payload: &Value) -> Vec<u8> {
        format!("data: {}\n\n", payload).into_bytes()
    }

    #[test]
    fn parses_split_utf8_and_crlf_across_one_byte_chunks() {
        let mut acc = ChatStreamAccumulator::new();
        let mut raw = Vec::new();
        // Multi-byte UTF-8 (emoji + CJK) with CRLF line endings.
        raw.extend_from_slice(
            b"data: {\"id\":\"gen-1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hi \xF0\x9F\x9A\x80\"}}]}\r\n\r\n",
        );
        raw.extend_from_slice(
            b"data: {\"id\":\"gen-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\" \xE4\xB8\x96\xE7\x95\x8C\"},\"finish_reason\":\"stop\"}]}\r\n\r\n",
        );

        let mut partials = Vec::new();
        let mut committed = None;
        for byte in &raw {
            if let Some(msg) = acc
                .feed_bytes(std::slice::from_ref(byte), |text| {
                    partials.push(text.to_string())
                })
                .expect("valid byte chunk")
            {
                committed = Some(msg);
            }
        }

        let msg = committed.expect("message committed");
        assert_eq!(msg.content.as_deref(), Some("Hi 🚀 世界"));
        assert_eq!(partials, vec!["Hi 🚀", "Hi 🚀 世界"]);
    }

    #[test]
    fn rejects_invalid_utf8_fatally() {
        let mut parser = SseEventParser::new();
        let err = parser.feed_bytes(&[0xFF, 0xFE]).unwrap_err();
        assert_eq!(err, ChatStreamError::InvalidResponse);
    }

    #[test]
    fn enforces_max_stream_bytes_and_max_event_bytes() {
        let mut stream_parser = SseEventParser::with_limits(16, 1024);
        assert_eq!(
            stream_parser.feed_bytes(&[b'a'; 17]).unwrap_err(),
            ChatStreamError::TooLarge
        );

        let mut event_parser = SseEventParser::with_limits(1024, 10);
        assert_eq!(
            event_parser.feed_bytes(b"data: 12345678901\n").unwrap_err(),
            ChatStreamError::TooLarge
        );
    }

    #[test]
    fn handles_event_error_line_case_insensitively() {
        let mut parser = SseEventParser::new();
        let err = parser.feed_bytes(b"EVENT:   Error  \n").unwrap_err();
        assert_eq!(err, ChatStreamError::StreamFailed);
    }

    #[test]
    fn handles_multiline_data_and_done_sentinel() {
        let mut parser = SseEventParser::new();
        let events = parser
            .feed_bytes(
                b"data: {\ndata: \"a\": 1\ndata: }\n\ndata: [DONE]\n\ndata: {\"ignored\":true}\n\n",
            )
            .expect("valid sse");
        assert_eq!(events, vec![json!({"a": 1})]);
        assert!(parser.is_done());
    }

    #[test]
    fn assembles_split_tool_calls_with_extra_content() {
        let mut acc = ChatStreamAccumulator::new();
        let chunks = [
            json!({
                "id": "chatcmpl-1",
                "choices": [{
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [{
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": { "name": "desk", "arguments": "{\"steps\":[" },
                            "extra_content": { "google": { "thought_signature": "sig-abc" } }
                        }]
                    }
                }]
            }),
            json!({
                "id": "chatcmpl-1",
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "id": "",
                            "function": { "name": "top", "arguments": "{\"action\":\"click\"}]}" }
                        }]
                    },
                    "finish_reason": "tool_calls"
                }]
            }),
        ];

        let mut result = None;
        for chunk in &chunks {
            result = acc.feed_bytes(&sse_frame(chunk), |_| {}).unwrap();
        }
        let msg = result.expect("committed tool call");
        let calls = msg.tool_calls.expect("tool_calls present");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].function.name, "desktop");
        assert_eq!(
            calls[0].extra_content,
            Some(json!({ "google": { "thought_signature": "sig-abc" } }))
        );
        let args = read_arguments(&calls[0]).expect("valid JSON object args");
        assert!(args.contains_key("steps"));
    }

    #[test]
    fn rejects_conflicting_tool_id_or_out_of_order_index() {
        let mut calls = Vec::new();
        append_tool_delta(
            &mut calls,
            &json!({ "index": 0, "id": "call_1", "type": "function", "function": { "name": "desktop" } }),
        )
        .unwrap();

        let conflict = append_tool_delta(
            &mut calls,
            &json!({ "index": 0, "id": "call_2", "function": { "arguments": "{}" } }),
        );
        assert_eq!(conflict, Err(ChatStreamError::UnsupportedToolRequest));

        let skipped = append_tool_delta(
            &mut calls,
            &json!({ "index": 2, "id": "call_3", "function": { "name": "desktop" } }),
        );
        assert_eq!(skipped, Err(ChatStreamError::UnsupportedToolRequest));
    }

    #[test]
    fn rejects_generation_id_mismatch_and_refusal() {
        let mut acc = ChatStreamAccumulator::new();
        acc.feed_chunk(
            &json!({ "id": "g1", "choices": [{ "index": 0, "delta": { "content": "ok" } }] }),
            |_| {},
        )
        .unwrap();
        let err = acc
            .feed_chunk(
                &json!({ "id": "g2", "choices": [{ "index": 0, "delta": { "content": "!" } }] }),
                |_| {},
            )
            .unwrap_err();
        assert_eq!(err, ChatStreamError::InvalidResponse);

        let mut acc2 = ChatStreamAccumulator::new();
        let refusal = acc2
            .feed_chunk(
                &json!({ "choices": [{ "index": 0, "delta": { "refusal": "nope" } }] }),
                |_| {},
            )
            .unwrap_err();
        assert_eq!(refusal, ChatStreamError::InvalidResponse);
    }

    #[test]
    fn cut_off_finish_reason_returns_recoverable_invalid_plan() {
        let mut acc = ChatStreamAccumulator::new();
        let err = acc
            .feed_chunk(
                &json!({
                    "choices": [{
                        "index": 0,
                        "delta": { "content": "half" },
                        "finish_reason": "length"
                    }]
                }),
                |_| {},
            )
            .unwrap_err();
        assert!(err.is_recoverable_plan());
        assert_eq!(err, ChatStreamError::cut_off_reply());

        let prompt = build_correction_prompt(&err, false, 4).expect("correction prompt");
        assert!(prompt.contains("Your reply was cut off"));
        assert!(prompt.contains("1 to 4 steps"));
    }

    #[test]
    fn accumulates_reasoning_fields_and_ignores_usage_only_chunks() {
        let mut acc = ChatStreamAccumulator::new();
        assert!(
            acc.feed_chunk(
                &json!({ "choices": [], "usage": { "total_tokens": 10 } }),
                |_| {}
            )
            .unwrap()
            .is_none()
        );
        acc.feed_chunk(
            &json!({
                "choices": [{
                    "index": 0,
                    "delta": {
                        "reasoning": "step1 ",
                        "reasoning_content": "think1 ",
                        "reasoning_details": [{"type": "thought", "text": "a"}]
                    }
                }]
            }),
            |_| {},
        )
        .unwrap();
        let msg = acc
            .feed_chunk(
                &json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "reasoning": "step2",
                            "reasoning_content": "think2",
                            "reasoning_details": [{"type": "thought", "text": "b"}],
                            "content": "Done"
                        },
                        "finish_reason": "stop"
                    }]
                }),
                |_| {},
            )
            .unwrap()
            .expect("committed");
        assert_eq!(msg.reasoning.as_deref(), Some("step1 step2"));
        assert_eq!(msg.reasoning_content.as_deref(), Some("think1 think2"));
        assert_eq!(msg.reasoning_details.as_ref().map(Vec::len), Some(2));
        assert_eq!(msg.content.as_deref(), Some("Done"));
    }

    #[test]
    fn parse_whole_message_handles_valid_cut_off_and_invalid_cases() {
        let ok = parse_whole_message(&json!({
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": { "role": "assistant", "content": "Hello" }
            }]
        }))
        .unwrap()
        .expect("message");
        assert_eq!(ok.content.as_deref(), Some("Hello"));

        // Omitted finish_reason is allowed for gateways that omit it.
        let omitted = parse_whole_message(&json!({
            "choices": [{
                "message": { "role": "assistant", "content": "Gateway reply" }
            }]
        }))
        .unwrap()
        .expect("message");
        assert_eq!(omitted.content.as_deref(), Some("Gateway reply"));

        // Cut-off returns recoverable InvalidPlan.
        let cut = parse_whole_message(&json!({
            "choices": [{
                "finish_reason": "insufficient_system_resource",
                "message": { "role": "assistant", "content": "partial" }
            }]
        }))
        .unwrap_err();
        assert_eq!(cut, ChatStreamError::cut_off_reply());

        // Mismatched finish_reason (stop when tool_calls present) is invalid.
        let mismatch = parse_whole_message(&json!({
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "tool_calls": [{ "id": "c1", "type": "function", "function": { "name": "desktop", "arguments": "{}" } }]
                }
            }]
        }))
        .unwrap_err();
        assert_eq!(mismatch, ChatStreamError::InvalidResponse);
    }

    #[test]
    fn validate_tool_calls_rejects_wrong_name_and_duplicates() {
        let msg = AssistantMessage {
            tool_calls: Some(vec![ToolCall {
                id: "id-1".to_string(),
                kind: "function".to_string(),
                function: ToolFunction {
                    name: "desktop".to_string(),
                    arguments: r#"{"steps":[{"action":"click"}]}"#.to_string(),
                },
                extra_content: None,
            }]),
            ..Default::default()
        };
        let mut seen = HashSet::new();
        let calls = validate_tool_calls(&msg, &mut seen, DEFAULT_TOOL_NAME, "OpenAI").unwrap();
        assert_eq!(calls.len(), 1);

        let dup = validate_tool_calls(&msg, &mut seen, DEFAULT_TOOL_NAME, "OpenAI").unwrap_err();
        assert_eq!(
            dup,
            ChatStreamError::DuplicateToolRequest {
                id: "id-1".to_string()
            }
        );

        let wrong_name = AssistantMessage {
            tool_calls: Some(vec![ToolCall {
                id: "id-2".to_string(),
                kind: "function".to_string(),
                function: ToolFunction {
                    name: "bash".to_string(),
                    arguments: "{}".to_string(),
                },
                extra_content: None,
            }]),
            ..Default::default()
        };
        assert_eq!(
            validate_tool_calls(&wrong_name, &mut seen, DEFAULT_TOOL_NAME, "OpenAI").unwrap_err(),
            ChatStreamError::wrong_call(None)
        );
    }

    #[test]
    fn detects_desktop_plan_emitted_as_text() {
        assert!(detect_desktop_plan_as_text(
            r#"{"steps":[{"action":"click","x":10,"y":20}]}"#
        ));
        assert!(detect_desktop_plan_as_text(
            r#"<tool_call>{"steps":[{"action":"press","text":"enter"}]}}</tool_call>"#
        ));
        assert!(!detect_desktop_plan_as_text("I clicked the save button."));
        assert!(!detect_desktop_plan_as_text(
            r#"{"steps":[{"action":"click"}],"extra":true}"#
        ));
    }

    #[test]
    fn content_type_and_http_status_mapping() {
        assert!(is_event_stream_content_type(Some("text/event-stream")));
        assert!(is_event_stream_content_type(Some(
            "  TEXT/EVENT-STREAM ; charset=utf-8"
        )));
        assert!(!is_event_stream_content_type(Some("application/json")));
        assert!(!is_event_stream_content_type(None));

        assert_eq!(
            ChatStreamError::from_http_status(401, "OpenAI").to_string(),
            "Check your OpenAI API key."
        );
        assert_eq!(
            ChatStreamError::from_http_status(429, "OpenRouter").to_string(),
            "OpenRouter rate limit reached. Try again shortly."
        );
        assert_eq!(
            ChatStreamError::from_http_status(404, "Groq").to_string(),
            "Groq returned 404. Check model availability."
        );
        assert_eq!(
            ChatStreamError::from_http_status(503, "Groq").to_string(),
            "Groq returned 503."
        );
    }

    #[test]
    fn conversation_history_preserves_reasoning_and_caps_at_eight() {
        let mut history = ConversationHistory::new();
        history.mark_thinking();
        for i in 0..6 {
            history.remember(Some(&format!("q{i}")), &format!("a{i}"), Some("thoughts"));
        }
        assert_eq!(history.messages().len(), MAX_HISTORY_MESSAGES);
        assert_eq!(history.messages()[0]["content"], "q2");
        assert_eq!(history.messages()[1]["reasoning_content"], "thoughts");
    }

    #[test]
    fn repeat_guard_allows_consecutive_clicks_up_to_twelve() {
        let mut guard = RepeatGuard::new();
        let click = vec![StepFingerprint {
            action: "click".to_string(),
            text: None,
            signature: "click(10,10)".to_string(),
        }];
        for _ in 0..11 {
            assert!(!guard.should_bail(&click));
            guard.record(click.clone());
        }
        assert!(!guard.should_bail(&click));
        guard.record(click.clone());
        assert!(guard.should_bail(&click));
    }

    #[tokio::test]
    async fn async_read_sse_stream_handles_eof_drop_and_cancel() {
        // Early EOF without finish_reason -> IncompleteResponse.
        let incomplete = stream::iter(vec![Ok::<Vec<u8>, &'static str>(sse_frame(&json!({
            "choices": [{ "index": 0, "delta": { "content": "partial" } }]
        })))]);
        let err = read_sse_stream(incomplete, None, None, |_| {})
            .await
            .unwrap_err();
        assert_eq!(err, ChatStreamError::IncompleteResponse);

        // Dropped transport error -> IncompleteResponse.
        let dropped = stream::iter(vec![
            Ok::<Vec<u8>, &'static str>(sse_frame(&json!({
                "choices": [{ "index": 0, "delta": { "content": "hi" } }]
            }))),
            Err("connection reset"),
        ]);
        let err = read_sse_stream(dropped, None, None, |_| {})
            .await
            .unwrap_err();
        assert_eq!(err, ChatStreamError::IncompleteResponse);

        // Pre-cancelled signal -> Aborted.
        let (handle, signal) = CancelHandle::pair();
        handle.cancel();
        let pending = stream::pending::<Result<Vec<u8>, &'static str>>();
        let err = read_sse_stream(pending, Some(&signal), None, |_| {})
            .await
            .unwrap_err();
        assert_eq!(err, ChatStreamError::Aborted);
    }
}
