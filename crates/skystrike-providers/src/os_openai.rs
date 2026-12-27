//! OpenAI Responses API and Google OpenAI-compatible provider adapters ported from OpenSky
//! (`opensky/app/openai.js`).
//!
//! OpenAI's current models only call tools through the Responses API (`/v1/responses`),
//! while the rest of a request shares the chat-completions message shape used by other
//! OpenSky providers. This module translates requests and streams responses both ways:
//! - [`translate_input`]: converts system/user/assistant/tool messages and replays raw
//!   `output` items (including encrypted reasoning) verbatim in original order.
//! - [`build_openai_payload`]: constructs a Responses API request with `stream: true`,
//!   `store: false`, `reasoning.effort: "low"`, `parallel_tool_calls: false`, and an
//!   optional non-strict desktop function tool (omitted in dialogue mode).
//! - [`ResponsesStreamAccumulator`], [`read_response_stream`], and [`read_response`]:
//!   reuse [`crate::os_chat_stream::SseEventParser`] to decode `response.output_text.delta`,
//!   handle `response.incomplete` (`max_output_tokens` -> recoverable cutoff), reject
//!   `response.failed` / `response.incomplete` / `error`, and only commit a complete
//!   `response.completed` payload with `status == "completed"` and completed function calls.
//! - [`GoogleChatProvider`] and [`google_request_options`]: expose Google's OpenAI-compatible
//!   Chat Completions endpoint metadata (`reasoning_effort: "low"`, streaming enabled,
//!   16 kHz local Whisper audio rate).

use std::time::Duration;

use futures_util::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::os_chat_stream::{
    CancelSignal, ChatStreamError, SseEventParser, ToolCall, ToolFunction,
};

/// Display label for the OpenAI provider (`OpenAI.label`).
pub const OPENAI_LABEL: &str = "OpenAI";

/// OpenAI Responses API endpoint (`OpenAI.endpoint`).
pub const OPENAI_RESPONSES_ENDPOINT: &str = "https://api.openai.com/v1/responses";

/// Default Whisper local transcription sample rate inherited from `WhisperGateway`.
pub const WHISPER_SAMPLE_RATE_HZ: u32 = 16_000;

/// Default reasoning effort requested from OpenAI Responses and Google Chat Completions.
pub const DEFAULT_REASONING_EFFORT: &str = "low";

/// Display label for the Google provider (`Google.label`).
pub const GOOGLE_LABEL: &str = "Google";

/// Google OpenAI-compatible Chat Completions endpoint (`Google.endpoint`).
pub const GOOGLE_CHAT_COMPLETIONS_ENDPOINT: &str =
    "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions";

/// Whether Google's Chat Completions provider streams responses (`Google.stream`).
pub const GOOGLE_STREAM: bool = true;

/// Function tool metadata supplied to the OpenAI Responses API (`desktopTool(this)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResponsesToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

impl ResponsesToolSpec {
    /// Creates a new Responses API function tool definition.
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }

    /// Serializes this tool in OpenAI Responses format with `strict: false`.
    pub fn to_responses_json(&self) -> Value {
        json!({
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "strict": false,
        })
    }
}

/// Committed assistant message returned from a completed OpenAI Responses SSE stream.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponsesMessage {
    pub role: String,
    pub content: Option<String>,
    /// Raw `output` items from `response.completed`, kept verbatim so encrypted reasoning
    /// and tool calls can be replayed in their original order on the next turn.
    pub output: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

impl ResponsesMessage {
    /// Returns the non-empty trimmed assistant text when present.
    pub fn non_empty_content(&self) -> Option<&str> {
        self.content
            .as_deref()
            .filter(|text| !text.trim().is_empty())
    }
}

/// Metadata and payload builder for OpenAI's Responses API (`class OpenAI extends WhisperGateway`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenAiResponsesProvider {
    pub model: String,
    pub endpoint: String,
}

impl OpenAiResponsesProvider {
    /// Creates a provider targeting [`OPENAI_RESPONSES_ENDPOINT`].
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            endpoint: OPENAI_RESPONSES_ENDPOINT.to_string(),
        }
    }

    /// Creates a provider with a custom Responses API endpoint.
    pub fn with_endpoint(model: impl Into<String>, endpoint: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            endpoint: endpoint.into(),
        }
    }

    /// Display label (`"OpenAI"`).
    pub fn label(&self) -> &'static str {
        OPENAI_LABEL
    }

    /// Configured Responses API endpoint URL.
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Local Whisper transcription sample rate (`16_000 Hz`).
    pub fn whisper_sample_rate_hz(&self) -> u32 {
        WHISPER_SAMPLE_RATE_HZ
    }

    /// Builds an OpenAI Responses API JSON payload from chat-completions-style messages.
    pub fn payload(&self, messages: &[Value], tool: &ResponsesToolSpec, dialogue: bool) -> Value {
        build_openai_payload(&self.model, messages, tool, dialogue)
    }

    /// Reads an async SSE byte stream into a committed [`ResponsesMessage`].
    pub async fn read_stream<S, B, E, F>(
        &self,
        stream: S,
        cancel: Option<&CancelSignal>,
        timeout: Option<Duration>,
        on_text: F,
    ) -> Result<ResponsesMessage, ChatStreamError>
    where
        S: Stream<Item = Result<B, E>> + Unpin,
        B: AsRef<[u8]>,
        F: FnMut(&str),
    {
        read_response_stream(stream, cancel, timeout, on_text).await
    }

    /// Reads a `reqwest::Response` SSE stream into a committed [`ResponsesMessage`].
    pub async fn read_reqwest_response<F>(
        &self,
        response: reqwest::Response,
        cancel: Option<&CancelSignal>,
        timeout: Option<Duration>,
        on_text: F,
    ) -> Result<ResponsesMessage, ChatStreamError>
    where
        F: FnMut(&str),
    {
        read_response(response, cancel, timeout, on_text).await
    }
}

/// Metadata and request options for Google's OpenAI-compatible Chat Completions endpoint
/// (`class Google extends WhisperGateway`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoogleChatProvider {
    pub model: String,
    pub endpoint: String,
}

impl GoogleChatProvider {
    /// Creates a provider targeting [`GOOGLE_CHAT_COMPLETIONS_ENDPOINT`].
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            endpoint: GOOGLE_CHAT_COMPLETIONS_ENDPOINT.to_string(),
        }
    }

    /// Display label (`"Google"`).
    pub fn label(&self) -> &'static str {
        GOOGLE_LABEL
    }

    /// Configured Chat Completions endpoint URL.
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Streaming flag (`true`).
    pub fn stream(&self) -> bool {
        GOOGLE_STREAM
    }

    /// Local Whisper transcription sample rate (`16_000 Hz`).
    pub fn whisper_sample_rate_hz(&self) -> u32 {
        WHISPER_SAMPLE_RATE_HZ
    }

    /// Extra request body options merged into Google Chat Completions requests.
    pub fn options(&self) -> Value {
        google_request_options()
    }
}

/// Returns Google's extra Chat Completions request options (`{ "reasoning_effort": "low" }`).
pub fn google_request_options() -> Value {
    json!({
        "reasoning_effort": DEFAULT_REASONING_EFFORT,
    })
}

/// Translates chat-completions-style messages into OpenAI Responses API `input` items.
///
/// Mirrors `input(messages)` from `opensky/app/openai.js`:
/// - Drops `system` messages (they travel in the top-level `instructions` field).
/// - Maps `tool` messages to `function_call_output` items.
/// - Replays any message carrying a truthy `output` field verbatim (preserving order
///   and encrypted reasoning items); arrays are flattened one level like `flatMap`.
/// - Keeps `assistant` messages as `{ role, content }`.
/// - Converts user/other multimodal content arrays (`image_url` -> `input_image`,
///   everything else -> `input_text`).
pub fn translate_input(messages: &[Value]) -> Vec<Value> {
    let mut items = Vec::with_capacity(messages.len());

    for message in messages {
        let role = message.get("role").and_then(Value::as_str);
        if role == Some("system") {
            continue;
        }

        if role == Some("tool") {
            let mut obj = Map::new();
            obj.insert(
                "type".to_string(),
                Value::String("function_call_output".to_string()),
            );
            if let Some(call_id) = message.get("tool_call_id") {
                obj.insert("call_id".to_string(), call_id.clone());
            }
            if let Some(output) = message.get("content") {
                obj.insert("output".to_string(), output.clone());
            }
            items.push(Value::Object(obj));
            continue;
        }

        // Replay every item, including encrypted reasoning, in its original order.
        if let Some(output) = message.get("output")
            && is_truthy_json(output)
        {
            match output {
                Value::Array(arr) => items.extend(arr.iter().cloned()),
                other => items.push(other.clone()),
            }
            continue;
        }

        if role == Some("assistant") {
            let mut obj = Map::new();
            obj.insert("role".to_string(), Value::String("assistant".to_string()));
            if let Some(content) = message.get("content") {
                obj.insert("content".to_string(), content.clone());
            }
            items.push(Value::Object(obj));
            continue;
        }

        let mut obj = Map::new();
        if let Some(role_val) = message.get("role") {
            obj.insert("role".to_string(), role_val.clone());
        }
        match message.get("content") {
            Some(Value::String(text)) => {
                obj.insert("content".to_string(), Value::String(text.clone()));
            }
            Some(Value::Array(parts)) => {
                let translated = parts.iter().map(translate_content_part).collect();
                obj.insert("content".to_string(), Value::Array(translated));
            }
            Some(other) => {
                obj.insert("content".to_string(), other.clone());
            }
            None => {}
        }
        items.push(Value::Object(obj));
    }

    items
}

fn translate_content_part(part: &Value) -> Value {
    let mut obj = Map::new();
    if part.get("type").and_then(Value::as_str) == Some("image_url") {
        obj.insert("type".to_string(), Value::String("input_image".to_string()));
        if let Some(url) = part.get("image_url").and_then(|img| img.get("url")) {
            obj.insert("image_url".to_string(), url.clone());
        }
    } else {
        obj.insert("type".to_string(), Value::String("input_text".to_string()));
        if let Some(text) = part.get("text") {
            obj.insert("text".to_string(), text.clone());
        }
    }
    Value::Object(obj)
}

/// Extracts the first `system` message's `content` for the top-level `instructions` field.
pub fn extract_instructions(messages: &[Value]) -> Option<Value> {
    messages
        .iter()
        .find(|message| message.get("role").and_then(Value::as_str) == Some("system"))
        .and_then(|message| message.get("content").cloned())
}

/// Builds an OpenAI Responses API request payload (`OpenAI.prototype.payload`).
///
/// Always sets `stream: true`, `store: false` (asking OpenAI not to retain screenshots
/// and replies), `reasoning: { effort: "low" }`, and `parallel_tool_calls: false`.
/// Omits `instructions` when no system message content is present, and omits `tools`
/// when `dialogue` is `true`.
pub fn build_openai_payload(
    model: &str,
    messages: &[Value],
    tool: &ResponsesToolSpec,
    dialogue: bool,
) -> Value {
    let mut payload = Map::new();
    payload.insert("model".to_string(), Value::String(model.to_string()));
    payload.insert("stream".to_string(), Value::Bool(true));
    // Ask OpenAI not to keep the screenshots and replies.
    payload.insert("store".to_string(), Value::Bool(false));
    payload.insert(
        "reasoning".to_string(),
        json!({ "effort": DEFAULT_REASONING_EFFORT }),
    );
    payload.insert("parallel_tool_calls".to_string(), Value::Bool(false));

    if let Some(instructions) = extract_instructions(messages) {
        payload.insert("instructions".to_string(), instructions);
    }

    payload.insert("input".to_string(), Value::Array(translate_input(messages)));

    if !dialogue {
        payload.insert(
            "tools".to_string(),
            Value::Array(vec![tool.to_responses_json()]),
        );
    }

    Value::Object(payload)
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

/// Stateful accumulator that drives [`SseEventParser`] and validates an OpenAI Responses
/// SSE stream (`readResponse` in `opensky/app/openai.js`).
#[derive(Debug, Clone)]
pub struct ResponsesStreamAccumulator {
    sse: SseEventParser,
    text: String,
    completed: Option<ResponsesMessage>,
    invalidated: bool,
}

impl Default for ResponsesStreamAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl ResponsesStreamAccumulator {
    /// Creates a new accumulator with default OpenSky stream and event byte caps.
    pub fn new() -> Self {
        Self {
            sse: SseEventParser::new(),
            text: String::new(),
            completed: None,
            invalidated: false,
        }
    }

    /// Creates a new accumulator with custom total-stream and per-event byte limits.
    pub fn with_limits(max_bytes: usize, max_event_bytes: usize) -> Self {
        Self {
            sse: SseEventParser::with_limits(max_bytes, max_event_bytes),
            text: String::new(),
            completed: None,
            invalidated: false,
        }
    }

    /// Returns `true` if a valid `response.completed` event has committed a reply.
    pub fn is_completed(&self) -> bool {
        self.completed.is_some()
    }

    /// Returns `true` if the underlying SSE parser observed a `[DONE]` sentinel or
    /// the stream broke early on an invalid event shape.
    pub fn is_terminated(&self) -> bool {
        self.invalidated || self.sse.is_done()
    }

    /// Returns the cumulative streamed `output_text` delta received so far.
    pub fn streamed_text(&self) -> &str {
        &self.text
    }

    /// Feeds raw SSE bytes, invoking `on_text` with the cumulative text on every
    /// `response.output_text.delta` string chunk.
    pub fn feed_bytes<F>(
        &mut self,
        bytes: &[u8],
        mut on_text: F,
    ) -> Result<Option<ResponsesMessage>, ChatStreamError>
    where
        F: FnMut(&str),
    {
        if self.completed.is_some() {
            return Ok(self.completed.clone());
        }
        if self.invalidated {
            return Err(ChatStreamError::InvalidResponse);
        }

        let events = self.sse.feed_bytes(bytes)?;
        for event in events {
            if let Some(msg) = self.feed_event(&event, &mut on_text)? {
                return Ok(Some(msg));
            }
            if self.invalidated {
                return Err(ChatStreamError::InvalidResponse);
            }
        }
        Ok(None)
    }

    /// Processes a single parsed JSON SSE event from the OpenAI Responses stream.
    pub fn feed_event<F>(
        &mut self,
        event: &Value,
        mut on_text: F,
    ) -> Result<Option<ResponsesMessage>, ChatStreamError>
    where
        F: FnMut(&str),
    {
        if self.completed.is_some() {
            return Ok(self.completed.clone());
        }
        if self.invalidated {
            return Err(ChatStreamError::InvalidResponse);
        }

        let event_type = event.get("type").and_then(Value::as_str);

        if event_type == Some("response.output_text.delta") {
            let Some(delta) = event.get("delta").and_then(Value::as_str) else {
                self.invalidated = true;
                return Err(ChatStreamError::InvalidResponse);
            };
            self.text.push_str(delta);
            on_text(&self.text);
        }

        if event_type == Some("response.incomplete")
            && event
                .get("response")
                .and_then(|r| r.get("incomplete_details"))
                .and_then(|d| d.get("reason"))
                .and_then(Value::as_str)
                == Some("max_output_tokens")
        {
            return Err(ChatStreamError::cut_off_reply());
        }

        if matches!(
            event_type,
            Some("response.failed" | "response.incomplete" | "error")
        ) {
            return Err(ChatStreamError::StreamFailed);
        }

        if event_type != Some("response.completed") {
            return Ok(None);
        }

        let Some(response) = event.get("response") else {
            self.invalidated = true;
            return Err(ChatStreamError::InvalidResponse);
        };
        let status_ok = response.get("status").and_then(Value::as_str) == Some("completed");
        let Some(output) = response.get("output").and_then(Value::as_array) else {
            self.invalidated = true;
            return Err(ChatStreamError::InvalidResponse);
        };
        if !status_ok {
            self.invalidated = true;
            return Err(ChatStreamError::InvalidResponse);
        }

        let calls: Vec<&Value> = output
            .iter()
            .filter(|item| item.get("type").and_then(Value::as_str) == Some("function_call"))
            .collect();
        if calls.iter().any(|call| {
            call.get("status").is_some_and(|status| {
                is_truthy_json(status) && status.as_str() != Some("completed")
            })
        }) {
            self.invalidated = true;
            return Err(ChatStreamError::InvalidResponse);
        }

        let parts: Vec<&Value> = output
            .iter()
            .filter(|item| item.get("type").and_then(Value::as_str) == Some("message"))
            .filter_map(|item| item.get("content").and_then(Value::as_array))
            .flatten()
            .collect();

        let mut text_content = String::new();
        for part in &parts {
            if part.get("type").and_then(Value::as_str) == Some("output_text")
                && let Some(text) = part.get("text").and_then(Value::as_str)
            {
                text_content.push_str(text);
            }
        }

        let refusal = parts
            .iter()
            .find(|part| part.get("type").and_then(Value::as_str) == Some("refusal"))
            .and_then(|part| part.get("refusal"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        let content = if !text_content.is_empty() {
            Some(text_content)
        } else {
            refusal
        };

        let tool_calls = if calls.is_empty() {
            None
        } else {
            Some(
                calls
                    .into_iter()
                    .map(|call| ToolCall {
                        id: call
                            .get("call_id")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                        kind: "function".to_string(),
                        function: ToolFunction {
                            name: call
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                            arguments: call
                                .get("arguments")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                        },
                        extra_content: None,
                    })
                    .collect(),
            )
        };

        let message = ResponsesMessage {
            role: "assistant".to_string(),
            content,
            output: output.clone(),
            tool_calls,
        };
        self.completed = Some(message.clone());
        Ok(Some(message))
    }

    /// Finalizes the stream at EOF or `[DONE]`.
    ///
    /// Unlike Chat Completions (`IncompleteResponse`), OpenSky's `openai.js::readResponse`
    /// always rejects an early end with `"The model sent an invalid response."`.
    pub fn finish(self) -> Result<ResponsesMessage, ChatStreamError> {
        self.completed.ok_or(ChatStreamError::InvalidResponse)
    }
}

/// Reads an async SSE byte stream from the OpenAI Responses API into a committed
/// [`ResponsesMessage`].
///
/// Mirrors `readResponse` semantics:
/// - Aborts immediately with [`ChatStreamError::Aborted`] when `cancel` fires.
/// - Applies an optional overall deadline (`timeout` -> [`ChatStreamError::Timeout`]).
/// - Treats a dropped transport stream error as an early EOF ([`ChatStreamError::InvalidResponse`])
///   unless cancellation or timeout fired.
pub async fn read_response_stream<S, B, E, F>(
    stream: S,
    cancel: Option<&CancelSignal>,
    timeout: Option<Duration>,
    mut on_text: F,
) -> Result<ResponsesMessage, ChatStreamError>
where
    S: Stream<Item = Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    F: FnMut(&str),
{
    let work = read_response_stream_inner(stream, cancel, &mut on_text);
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

async fn read_response_stream_inner<S, B, E, F>(
    mut stream: S,
    cancel: Option<&CancelSignal>,
    on_text: &mut F,
) -> Result<ResponsesMessage, ChatStreamError>
where
    S: Stream<Item = Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    F: FnMut(&str),
{
    let mut acc = ResponsesStreamAccumulator::new();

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
            // A dropped connection is an early end; never act on part of a reply.
            break;
        };

        if let Some(msg) = acc.feed_bytes(chunk.as_ref(), &mut *on_text)? {
            return Ok(msg);
        }

        if acc.is_terminated() {
            break;
        }
    }

    acc.finish()
}

/// Reads a `reqwest::Response` from the OpenAI Responses API SSE endpoint.
pub async fn read_response<F>(
    response: reqwest::Response,
    cancel: Option<&CancelSignal>,
    timeout: Option<Duration>,
    on_text: F,
) -> Result<ResponsesMessage, ChatStreamError>
where
    F: FnMut(&str),
{
    if cancel.is_some_and(CancelSignal::is_cancelled) {
        return Err(ChatStreamError::Aborted);
    }

    let status = response.status();
    if !status.is_success() {
        return Err(ChatStreamError::from_http_status(
            status.as_u16(),
            OPENAI_LABEL,
        ));
    }

    let byte_stream = Box::pin(response.bytes_stream());
    read_response_stream(byte_stream, cancel, timeout, on_text).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::os_chat_stream::CancelHandle;
    use futures_util::stream;

    fn sse_frame(payload: &Value) -> Vec<u8> {
        format!("data: {payload}\n\n").into_bytes()
    }

    fn sample_tool() -> ResponsesToolSpec {
        ResponsesToolSpec::new(
            "desktop",
            "Perform desktop actions.",
            json!({
                "type": "object",
                "required": ["steps"],
                "properties": { "steps": { "type": "array" } }
            }),
        )
    }

    #[test]
    fn translates_messages_and_replays_raw_output_items_in_order() {
        let reasoning_item = json!({
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "opaque-blob"
        });
        let call_item = json!({
            "type": "function_call",
            "call_id": "call_1",
            "name": "desktop",
            "arguments": r#"{"steps":[{"action":"wait","effect":"none"}]}"#,
            "status": "completed"
        });

        let messages = vec![
            json!({ "role": "system", "content": "Be concise." }),
            json!({
                "role": "user",
                "content": [
                    { "type": "text", "text": "Click Save" },
                    { "type": "image_url", "image_url": { "url": "data:image/png;base64,AA==" } }
                ]
            }),
            json!({
                "role": "assistant",
                "content": null,
                "output": [reasoning_item.clone(), call_item.clone()]
            }),
            json!({
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "done"
            }),
            json!({ "role": "assistant", "content": "All set." }),
            json!({ "role": "user", "content": "Thanks" }),
        ];

        let translated = translate_input(&messages);
        assert_eq!(
            translated,
            vec![
                json!({
                    "role": "user",
                    "content": [
                        { "type": "input_text", "text": "Click Save" },
                        { "type": "input_image", "image_url": "data:image/png;base64,AA==" }
                    ]
                }),
                reasoning_item,
                call_item,
                json!({
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "done"
                }),
                json!({ "role": "assistant", "content": "All set." }),
                json!({ "role": "user", "content": "Thanks" }),
            ]
        );
    }

    #[test]
    fn empty_output_array_is_truthy_and_replays_zero_items() {
        let messages = vec![json!({
            "role": "assistant",
            "content": "should not fall through",
            "output": []
        })];
        assert!(translate_input(&messages).is_empty());
    }

    #[test]
    fn builds_openai_payload_with_privacy_flags_and_dialogue_mode() {
        let messages = vec![
            json!({ "role": "system", "content": "System prompt" }),
            json!({ "role": "user", "content": "Hello" }),
        ];
        let tool = sample_tool();

        let provider = OpenAiResponsesProvider::new("gpt-5");
        assert_eq!(provider.label(), OPENAI_LABEL);
        assert_eq!(provider.endpoint(), OPENAI_RESPONSES_ENDPOINT);
        assert_eq!(provider.whisper_sample_rate_hz(), 16_000);

        let action_payload = provider.payload(&messages, &tool, false);
        assert_eq!(action_payload["model"], "gpt-5");
        assert_eq!(action_payload["stream"], true);
        assert_eq!(action_payload["store"], false);
        assert_eq!(action_payload["reasoning"], json!({ "effort": "low" }));
        assert_eq!(action_payload["parallel_tool_calls"], false);
        assert_eq!(action_payload["instructions"], "System prompt");
        assert_eq!(
            action_payload["input"],
            json!([{ "role": "user", "content": "Hello" }])
        );
        assert_eq!(
            action_payload["tools"],
            json!([{
                "type": "function",
                "name": "desktop",
                "description": "Perform desktop actions.",
                "parameters": tool.parameters,
                "strict": false
            }])
        );

        let dialogue_payload = provider.payload(&messages, &tool, true);
        assert!(dialogue_payload.get("tools").is_none());

        let no_system_payload = provider.payload(&messages[1..], &tool, true);
        assert!(no_system_payload.get("instructions").is_none());
    }

    #[test]
    fn google_provider_metadata_and_options_match_opensky() {
        let google = GoogleChatProvider::new("gemini-2.5-flash");
        assert_eq!(google.label(), "Google");
        assert_eq!(
            google.endpoint(),
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        );
        assert!(google.stream());
        assert_eq!(google.whisper_sample_rate_hz(), 16_000);
        assert_eq!(google.options(), json!({ "reasoning_effort": "low" }));
    }

    #[test]
    fn streams_deltas_and_commits_completed_text_and_tool_calls() {
        let mut acc = ResponsesStreamAccumulator::new();
        let mut partials = Vec::new();

        assert!(
            acc.feed_event(
                &json!({ "type": "response.output_text.delta", "delta": "Hel" }),
                |t| partials.push(t.to_string()),
            )
            .unwrap()
            .is_none()
        );
        assert!(
            acc.feed_event(
                &json!({ "type": "response.output_text.delta", "delta": "lo" }),
                |t| partials.push(t.to_string()),
            )
            .unwrap()
            .is_none()
        );
        assert!(
            acc.feed_event(&json!({ "type": "response.in_progress" }), |t| {
                partials.push(t.to_string())
            })
            .unwrap()
            .is_none()
        );

        let output = vec![
            json!({ "type": "reasoning", "encrypted_content": "enc" }),
            json!({
                "type": "message",
                "content": [
                    { "type": "output_text", "text": "Hel" },
                    { "type": "output_text", "text": "lo" }
                ]
            }),
            json!({
                "type": "function_call",
                "call_id": "call_9",
                "name": "desktop",
                "arguments": r#"{"steps":[]}"#,
                "status": "completed"
            }),
        ];

        let msg = acc
            .feed_event(
                &json!({
                    "type": "response.completed",
                    "response": { "status": "completed", "output": output }
                }),
                |_| {},
            )
            .unwrap()
            .expect("committed");

        assert_eq!(partials, vec!["Hel", "Hello"]);
        assert_eq!(msg.role, "assistant");
        assert_eq!(msg.content.as_deref(), Some("Hello"));
        assert_eq!(msg.output, output);
        assert_eq!(
            msg.tool_calls,
            Some(vec![ToolCall {
                id: "call_9".to_string(),
                kind: "function".to_string(),
                function: ToolFunction {
                    name: "desktop".to_string(),
                    arguments: r#"{"steps":[]}"#.to_string(),
                },
                extra_content: None,
            }])
        );
    }

    #[test]
    fn falls_back_to_refusal_and_omits_tool_calls_when_empty() {
        let mut acc = ResponsesStreamAccumulator::new();
        let msg = acc
            .feed_event(
                &json!({
                    "type": "response.completed",
                    "response": {
                        "status": "completed",
                        "output": [{
                            "type": "message",
                            "content": [
                                { "type": "output_text", "text": "" },
                                { "type": "refusal", "refusal": "Cannot help with that." }
                            ]
                        }]
                    }
                }),
                |_| {},
            )
            .unwrap()
            .expect("committed");

        assert_eq!(msg.content.as_deref(), Some("Cannot help with that."));
        assert!(msg.tool_calls.is_none());
        let serialized = serde_json::to_value(&msg).unwrap();
        assert!(serialized.get("tool_calls").is_none());

        // First refusal part wins even if empty (matches JS parts.find(...)?.refusal || null).
        let mut acc2 = ResponsesStreamAccumulator::new();
        let msg2 = acc2
            .feed_event(
                &json!({
                    "type": "response.completed",
                    "response": {
                        "status": "completed",
                        "output": [{
                            "type": "message",
                            "content": [
                                { "type": "refusal", "refusal": "" },
                                { "type": "refusal", "refusal": "Second refusal" }
                            ]
                        }]
                    }
                }),
                |_| {},
            )
            .unwrap()
            .expect("committed");
        assert!(msg2.content.is_none());
    }

    #[test]
    fn maps_incomplete_max_tokens_and_failed_events_and_rejects_bad_shapes() {
        let mut cut = ResponsesStreamAccumulator::new();
        let err = cut
            .feed_event(
                &json!({
                    "type": "response.incomplete",
                    "response": { "incomplete_details": { "reason": "max_output_tokens" } }
                }),
                |_| {},
            )
            .unwrap_err();
        assert_eq!(err, ChatStreamError::cut_off_reply());

        for bad_event in [
            json!({ "type": "response.failed" }),
            json!({ "type": "response.incomplete", "response": { "incomplete_details": { "reason": "content_filter" } } }),
            json!({ "type": "error", "error": { "message": "secret" } }),
        ] {
            let mut acc = ResponsesStreamAccumulator::new();
            assert_eq!(
                acc.feed_event(&bad_event, |_| {}).unwrap_err(),
                ChatStreamError::StreamFailed
            );
        }

        // Non-string delta invalidates stream.
        let mut bad_delta = ResponsesStreamAccumulator::new();
        assert_eq!(
            bad_delta
                .feed_event(
                    &json!({ "type": "response.output_text.delta", "delta": 42 }),
                    |_| {}
                )
                .unwrap_err(),
            ChatStreamError::InvalidResponse
        );
        assert!(bad_delta.is_terminated());

        // Non-completed response or non-completed function call is rejected.
        let mut not_done = ResponsesStreamAccumulator::new();
        assert_eq!(
            not_done
                .feed_event(
                    &json!({
                        "type": "response.completed",
                        "response": { "status": "in_progress", "output": [] }
                    }),
                    |_| {}
                )
                .unwrap_err(),
            ChatStreamError::InvalidResponse
        );

        let mut incomplete_call = ResponsesStreamAccumulator::new();
        assert_eq!(
            incomplete_call
                .feed_event(
                    &json!({
                        "type": "response.completed",
                        "response": {
                            "status": "completed",
                            "output": [{
                                "type": "function_call",
                                "call_id": "c1",
                                "name": "desktop",
                                "arguments": "{}",
                                "status": "in_progress"
                            }]
                        }
                    }),
                    |_| {}
                )
                .unwrap_err(),
            ChatStreamError::InvalidResponse
        );
    }

    #[tokio::test]
    async fn async_read_response_stream_handles_success_early_eof_drop_and_cancel() {
        // Complete SSE stream split across multiple chunks.
        let ok_stream = stream::iter(vec![
            Ok::<Vec<u8>, &'static str>(sse_frame(&json!({
                "type": "response.output_text.delta",
                "delta": "Done!"
            }))),
            Ok(sse_frame(&json!({
                "type": "response.completed",
                "response": {
                    "status": "completed",
                    "output": [{
                        "type": "message",
                        "content": [{ "type": "output_text", "text": "Done!" }]
                    }]
                }
            }))),
        ]);
        let mut seen = Vec::new();
        let msg = read_response_stream(ok_stream, None, None, |t| seen.push(t.to_string()))
            .await
            .expect("completed");
        assert_eq!(msg.non_empty_content(), Some("Done!"));
        assert_eq!(seen, vec!["Done!"]);

        // Early EOF without response.completed -> InvalidResponse.
        let early_eof = stream::iter(vec![Ok::<Vec<u8>, &'static str>(sse_frame(&json!({
            "type": "response.output_text.delta",
            "delta": "partial"
        })))]);
        assert_eq!(
            read_response_stream(early_eof, None, None, |_| {})
                .await
                .unwrap_err(),
            ChatStreamError::InvalidResponse
        );

        // Dropped connection -> InvalidResponse.
        let dropped = stream::iter(vec![
            Ok::<Vec<u8>, &'static str>(sse_frame(&json!({
                "type": "response.output_text.delta",
                "delta": "partial"
            }))),
            Err("connection reset"),
        ]);
        assert_eq!(
            read_response_stream(dropped, None, None, |_| {})
                .await
                .unwrap_err(),
            ChatStreamError::InvalidResponse
        );

        // Pre-cancelled signal -> Aborted.
        let (handle, signal) = CancelHandle::pair();
        handle.cancel();
        let pending = stream::pending::<Result<Vec<u8>, &'static str>>();
        assert_eq!(
            read_response_stream(pending, Some(&signal), None, |_| {})
                .await
                .unwrap_err(),
            ChatStreamError::Aborted
        );
    }
}
