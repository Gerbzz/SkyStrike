//! Hardened realtime WebSocket guards for OpenAI Realtime, Gemini Live, SGLang-Omni, and
//! vLLM-Omni duplex sessions:
//! - [`ResponseCallAccumulator`]: strict function-call assembly with `early_inspect`, `withdraw`
//!   (blocking late `item_id`-only fragments from resurrecting cancelled calls), caption suffix
//!   deduplication, and standalone `finish` enforcement.
//! - [`ToolTurnState`]: Gemini Live `functionResponse` post-action JPEG frame attachment and
//!   stale trailing `turnComplete` suppression.
//! - [`poll_socket_progress`] & [`ColdSetupAudioBuffer`]: concurrent WebSocket read/flush so
//!   blocked image uploads never hide barge-in onset, plus an 8-second (`128,000`-sample)
//!   cold-setup audio buffer that fails closed rather than silently dropping utterance openings.
//! - [`ResumeTicket`]: zeroize-on-drop resumption credentials with strictly monotonic
//!   `attachment_generation`, epoch filtering, and `server_event_seq` deduplication.
//! - [`OmniPreflight`]: anti-escalation `SglangOmni`/`VllmOmni` capability preflight ensuring
//!   `session.updated` can only narrow granted tools/capabilities and never swap audio formats.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;
use std::pin::Pin;
use std::sync::atomic::{Ordering, compiler_fence};
use std::task::Poll;
use std::time::{Duration, Instant};

use futures_util::{Sink, Stream};
use reqwest::header::{AUTHORIZATION, HeaderValue};
use reqwest::redirect;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::ProviderError;

/// Canonical standalone completion tool name that must never be bundled with sibling calls.
pub const FINISH_TOOL_NAME: &str = "finish";
/// Maximum audio samples retained during cold WebSocket setup (`8 s` @ `16 kHz` = `128,000`).
pub const COLD_SETUP_MAX_SAMPLES: usize = 8 * 16_000;
/// Maximum wall-clock age of buffered cold-setup audio (`8 s`).
pub const COLD_SETUP_MAX_AGE: Duration = Duration::from_secs(8);

// ============================================================================
// ResponseCallAccumulator (`early_inspect`, `withdraw`, Caption Dedup)
// ============================================================================

/// Completed function/tool call assembled by [`ResponseCallAccumulator`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AccumulatedToolCall {
    pub id: String,
    pub name: String,
    pub args: Value,
}

/// Terminal status of a realtime `response.done` message.
#[derive(Debug, Clone, PartialEq)]
pub enum RealtimeCompletion {
    Completed,
    Cancelled,
    Failed,
    Tools(Vec<AccumulatedToolCall>),
}

/// Normalized event emitted by [`ResponseCallAccumulator::decode`].
#[derive(Debug, Clone, PartialEq)]
pub enum RealtimeGuardEvent {
    ResponseStarted(Option<String>),
    CallProgress(Option<String>),
    TextDelta(String),
    EarlyCalls(Vec<AccumulatedToolCall>),
    Done {
        response_id: Option<String>,
        usage: Value,
        status: RealtimeCompletion,
    },
}

#[derive(Debug, Clone, Default)]
struct PendingCallItem {
    item_id: Option<String>,
    call_id: Option<String>,
    name: Option<String>,
    arguments: String,
    complete: bool,
    admitted: bool,
}

impl PendingCallItem {
    fn to_tool_call(&self) -> Result<AccumulatedToolCall, ProviderError> {
        if !self.complete {
            return Err(ProviderError::Transport(
                "Realtime function call incomplete at response.done".into(),
            ));
        }
        let id = self.call_id.clone().ok_or_else(|| {
            ProviderError::Transport("Realtime function call missing call_id".into())
        })?;
        let name = self.name.clone().ok_or_else(|| {
            ProviderError::Transport("Realtime function call missing name".into())
        })?;
        let args: Value = serde_json::from_str(&self.arguments).map_err(|_| {
            ProviderError::Transport("Expected valid JSON function arguments".into())
        })?;
        Ok(AccumulatedToolCall { id, name, args })
    }

    fn merge(&mut self, value: &Value, done: bool) -> Result<bool, ProviderError> {
        let mut changed = false;
        for (slot, key) in [
            (&mut self.item_id, "id"),
            (&mut self.call_id, "call_id"),
            (&mut self.name, "name"),
        ] {
            if let Some(field) = value.get(key) {
                if key == "name" && (field.is_null() || field.as_str() == Some("")) {
                    continue;
                }
                let text = field
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| {
                        ProviderError::Transport(format!("Invalid realtime call field '{key}'"))
                    })?;
                match slot {
                    Some(prev) if prev != text => {
                        return Err(ProviderError::Transport(format!(
                            "Conflicting realtime call field '{key}'"
                        )));
                    }
                    Some(_) => {}
                    None => {
                        *slot = Some(text.to_owned());
                        changed = true;
                    }
                }
            }
        }

        if let Some(delta) = value.get("delta") {
            let delta = delta.as_str().ok_or_else(|| {
                ProviderError::Transport("Non-string function_call_arguments delta".into())
            })?;
            if !self.complete && !delta.is_empty() {
                self.arguments.push_str(delta);
                changed = true;
            }
        }

        if let Some(arguments) = value.get("arguments") {
            let arguments = arguments.as_str().ok_or_else(|| {
                ProviderError::Transport("Non-string function_call arguments".into())
            })?;
            if self.complete && done && self.arguments != arguments {
                return Err(ProviderError::Transport(
                    "Conflicting final arguments on completed realtime call".into(),
                ));
            }
            if !self.complete && (done || !arguments.is_empty()) {
                self.arguments = arguments.to_owned();
                self.complete = done;
                changed = true;
            }
        } else if done && !self.arguments.is_empty() && !self.complete {
            self.complete = true;
            changed = true;
        }

        Ok(changed)
    }
}

/// Accumulates streaming realtime function calls and captions across `response.output_item.*`,
/// `response.function_call_arguments.*`, and `response.done`.
///
/// Enforces:
/// - `withdraw(call_id)` purges both `call_id` and its associated `item_id` so late `item_id`-only
///   argument deltas or `response.done` output arrays can never resurrect cancelled calls.
/// - `early_inspect` admits completed read-only `"inspect"` / `"observe"` calls immediately upon
///   `response.function_call_arguments.done` without double-emitting them at `response.done`.
/// - Standalone `finish`: rejects any completed batch combining `finish` with sibling tool calls.
/// - Caption suffix deduplication so `.done` transcripts never duplicate streamed `.delta` text.
#[derive(Debug, Clone, Default)]
pub struct ResponseCallAccumulator {
    response_id: Option<String>,
    items: Vec<PendingCallItem>,
    captions: HashMap<(u64, u64), String>,
    withdrawn_call_ids: HashSet<String>,
    withdrawn_item_ids: HashSet<String>,
}

impl ResponseCallAccumulator {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears all in-flight response state (e.g. on confirmed barge-in interruption).
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Withdraws `call_id` (e.g. after `duplex.function_call.settled` or server cancellation),
    /// remembering both `call_id` and every linked `item_id` until `response.done`.
    pub fn withdraw(&mut self, call_id: &str) {
        for item in &self.items {
            if item.call_id.as_deref() == Some(call_id)
                && let Some(item_id) = &item.item_id
            {
                self.withdrawn_item_ids.insert(item_id.clone());
            }
        }
        self.items
            .retain(|item| item.call_id.as_deref() != Some(call_id));
        self.withdrawn_call_ids.insert(call_id.to_owned());
    }

    #[must_use]
    pub fn is_withdrawn(&self, item: &Value) -> bool {
        item.get("call_id")
            .and_then(Value::as_str)
            .is_some_and(|id| self.withdrawn_call_ids.contains(id))
            || item
                .get("id")
                .and_then(Value::as_str)
                .or_else(|| item.get("item_id").and_then(Value::as_str))
                .is_some_and(|id| self.withdrawn_item_ids.contains(id))
    }

    fn emit_caption_suffix(&mut self, part: (u64, u64), full: &str) -> Option<RealtimeGuardEvent> {
        let sent = self.captions.entry(part).or_default();
        let suffix = full.strip_prefix(sent.as_str())?;
        if suffix.is_empty() {
            return None;
        }
        sent.push_str(suffix);
        Some(RealtimeGuardEvent::TextDelta(suffix.to_owned()))
    }

    fn completed_message_captions(
        &mut self,
        output_index: u64,
        item: &Value,
    ) -> Vec<RealtimeGuardEvent> {
        item.get("content")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .enumerate()
            .filter_map(|(idx, part)| {
                let transcript = part.get("transcript").and_then(Value::as_str)?;
                self.emit_caption_suffix((output_index, idx as u64), transcript)
            })
            .collect()
    }

    fn get_or_insert_item(&mut self, value: &Value) -> Result<&mut PendingCallItem, ProviderError> {
        let item_id = value.get("id").and_then(Value::as_str);
        let call_id = value.get("call_id").and_then(Value::as_str);
        if item_id.is_none() && call_id.is_none() {
            return Err(ProviderError::Transport(
                "Realtime function call event missing both id and call_id".into(),
            ));
        }
        let pos = self.items.iter().position(|item| {
            item_id.is_some_and(|id| item.item_id.as_deref() == Some(id))
                || call_id.is_some_and(|id| item.call_id.as_deref() == Some(id))
        });
        if let Some(idx) = pos {
            return Ok(&mut self.items[idx]);
        }
        self.items.push(PendingCallItem::default());
        Ok(self.items.last_mut().expect("just pushed"))
    }

    /// Processes one realtime JSON event, returning zero or more [`RealtimeGuardEvent`]s.
    pub fn decode(
        &mut self,
        mut value: Value,
        is_stale: impl Fn(Option<&str>) -> bool,
        early_inspect: bool,
    ) -> Result<Vec<RealtimeGuardEvent>, ProviderError> {
        let resp_id = value
            .get("response")
            .and_then(|r| r.get("id"))
            .and_then(Value::as_str)
            .or_else(|| value.get("response_id").and_then(Value::as_str))
            .map(str::to_owned);
        let kind = value
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| ProviderError::Transport("Realtime event missing 'type'".into()))?;

        if is_stale(resp_id.as_deref()) {
            return Ok(Vec::new());
        }

        let output_index = value
            .get("output_index")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let content_index = value
            .get("content_index")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let part_key = (output_index, content_index);

        match kind {
            "response.created" => {
                if self.response_id != resp_id {
                    self.items.clear();
                    self.captions.clear();
                }
                self.response_id.clone_from(&resp_id);
                Ok(vec![RealtimeGuardEvent::ResponseStarted(resp_id)])
            }
            "response.output_audio_transcript.delta"
            | "response.audio_transcript.delta"
            | "response.output_text.delta"
            | "response.text.delta" => {
                let delta = value.get("delta").and_then(Value::as_str).ok_or_else(|| {
                    ProviderError::Transport("Realtime text delta missing string".into())
                })?;
                if delta.is_empty() {
                    return Ok(Vec::new());
                }
                self.captions.entry(part_key).or_default().push_str(delta);
                Ok(vec![RealtimeGuardEvent::TextDelta(delta.to_owned())])
            }
            "response.output_audio_transcript.done"
            | "response.audio_transcript.done"
            | "response.output_audio_transcript.completed"
            | "response.audio_transcript.completed"
            | "conversation.item.output_audio_transcription.completed" => {
                let transcript =
                    value
                        .get("transcript")
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            ProviderError::Transport(
                                "Realtime transcript done missing string".into(),
                            )
                        })?;
                Ok(self
                    .emit_caption_suffix(part_key, transcript)
                    .into_iter()
                    .collect())
            }
            "response.output_item.done"
                if value["item"]["type"] == "message" && value["item"]["status"] == "completed" =>
            {
                let item = value["item"].clone();
                Ok(self.completed_message_captions(output_index, &item))
            }
            "response.output_item.added" | "response.output_item.done"
                if value["item"]["type"] == "function_call" =>
            {
                let done = kind.ends_with(".done");
                if self.response_id.is_none() {
                    self.response_id.clone_from(&resp_id);
                }
                let item = &value["item"];
                if self.is_withdrawn(item) {
                    return Ok(Vec::new());
                }
                if matches!(
                    item.get("status").and_then(Value::as_str),
                    Some("incomplete" | "cancelled")
                ) {
                    return Err(ProviderError::Transport(
                        "Realtime function_call item reported incomplete/cancelled".into(),
                    ));
                }
                let changed = self.get_or_insert_item(item)?.merge(item, done)?;
                Ok(changed
                    .then_some(RealtimeGuardEvent::CallProgress(resp_id))
                    .into_iter()
                    .collect())
            }
            "response.function_call_arguments.delta" | "response.function_call_arguments.done" => {
                let done = kind.ends_with(".done");
                if self.response_id.is_none() {
                    self.response_id.clone_from(&resp_id);
                }
                if self.is_withdrawn(&value) {
                    return Ok(Vec::new());
                }
                // Map `item_id` -> `id` carefully; never confuse envelope `event_id`/`id` with output item id.
                let mut fields = json!({});
                for key in ["name", "call_id", "arguments", "delta"] {
                    if let Some(v) = value.get_mut(key) {
                        fields[key] = v.take();
                    }
                }
                if let Some(v) = value.get_mut("item_id") {
                    fields["id"] = v.take();
                }

                let item = self.get_or_insert_item(&fields)?;
                let mut events = Vec::new();
                if item.merge(&fields, done)? {
                    events.push(RealtimeGuardEvent::CallProgress(resp_id));
                }
                if done
                    && early_inspect
                    && !item.admitted
                    && matches!(item.name.as_deref(), Some("inspect" | "observe"))
                {
                    let call = item.to_tool_call()?;
                    item.admitted = true;
                    events.push(RealtimeGuardEvent::EarlyCalls(vec![call]));
                }
                Ok(events)
            }
            "response.done" => {
                let mut batch = std::mem::take(self);
                if resp_id.is_some() && batch.response_id.is_some() && resp_id != batch.response_id
                {
                    batch.items.clear();
                }
                let usage = value["response"]["usage"].take();
                let status_str = value["response"]["status"].as_str().unwrap_or("completed");
                match status_str {
                    "cancelled" => Ok(vec![RealtimeGuardEvent::Done {
                        response_id: resp_id,
                        usage,
                        status: RealtimeCompletion::Cancelled,
                    }]),
                    "failed" => Ok(vec![RealtimeGuardEvent::Done {
                        response_id: resp_id,
                        usage,
                        status: RealtimeCompletion::Failed,
                    }]),
                    "completed" => {
                        let mut events = Vec::new();
                        let outputs = value["response"]["output"]
                            .as_array()
                            .cloned()
                            .unwrap_or_default();
                        for (idx, out_item) in outputs.iter().enumerate() {
                            events.extend(batch.completed_message_captions(idx as u64, out_item));
                        }

                        let mut calls = Vec::new();
                        let mut listed = false;
                        for out_item in outputs.iter().filter(|item| {
                            item.get("type").and_then(Value::as_str) == Some("function_call")
                        }) {
                            listed = true;
                            if batch.is_withdrawn(out_item) {
                                continue;
                            }
                            if out_item
                                .get("status")
                                .and_then(Value::as_str)
                                .is_some_and(|s| s != "completed")
                            {
                                return Err(ProviderError::Transport(
                                    "Non-completed function_call in response.done output".into(),
                                ));
                            }
                            let item = batch.get_or_insert_item(out_item)?;
                            item.merge(out_item, true)?;
                            if !item.admitted {
                                calls.push(item.to_tool_call()?);
                            }
                        }

                        if !listed {
                            for item in batch.items.iter().filter(|item| !item.admitted) {
                                calls.push(item.to_tool_call()?);
                            }
                        }

                        if batch.items.len() > 1 && calls.iter().any(|c| c.name == FINISH_TOOL_NAME)
                        {
                            return Err(ProviderError::Transport(
                                "Standalone 'finish' tool cannot be bundled with sibling calls"
                                    .into(),
                            ));
                        }

                        let status =
                            if !calls.is_empty() || batch.items.iter().any(|item| item.admitted) {
                                RealtimeCompletion::Tools(calls)
                            } else {
                                RealtimeCompletion::Completed
                            };
                        events.push(RealtimeGuardEvent::Done {
                            response_id: resp_id,
                            usage,
                            status,
                        });
                        Ok(events)
                    }
                    other => Err(ProviderError::Transport(format!(
                        "Unexpected response.done status: {other}"
                    ))),
                }
            }
            _ => Ok(Vec::new()),
        }
    }
}

// ============================================================================
// ToolTurnState (Gemini Live `functionResponse` Frame Attach & Turn Hygiene)
// ============================================================================

/// One tool execution answer encoded into a Gemini Live `toolResponse.functionResponses` batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolAnswerPayload {
    pub id: String,
    pub name: String,
    pub output: Value,
    /// When `true`, encodes `output` directly as a schema/argument correction without wrapping
    /// inside `{"result": ...}` and without attaching a post-action screenshot.
    pub correction: bool,
}

/// Tracks open Gemini Live tool-call turns, attaches the latest post-action JPEG frame to the
/// final non-correction `functionResponse.parts`, and suppresses Gemini's stale trailing
/// `turnComplete` emitted immediately after `generationComplete` + tool submission.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolTurnState {
    open: bool,
    answered: bool,
    gen_complete: bool,
    pending_tool_image: Option<String>,
}

impl ToolTurnState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.open = false;
        self.answered = false;
        self.gen_complete = false;
        self.pending_tool_image = None;
    }

    /// Marks that Gemini Live issued one or more function calls on the active turn.
    pub fn on_calls(&mut self) {
        self.open = true;
        self.answered = false;
        self.gen_complete = false;
        self.pending_tool_image = None;
    }

    /// Stashes the latest Base64 JPEG screen observation captured during an open tool call so it
    /// can be attached directly inside the closing `functionResponse.parts`.
    pub fn record_post_action_image(&mut self, base64_jpeg: impl Into<String>) {
        if self.open {
            let data = base64_jpeg.into();
            if !data.is_empty() {
                self.pending_tool_image = Some(data);
            }
        }
    }

    #[must_use]
    pub const fn is_open(&self) -> bool {
        self.open
    }

    #[must_use]
    pub fn has_pending_image(&self) -> bool {
        self.pending_tool_image.is_some()
    }

    /// Transitions state when tool answers are submitted; returns the pending Base64 JPEG only
    /// when `complete == true`.
    pub fn on_answers(&mut self, complete: bool) -> Option<String> {
        if self.open && complete {
            self.answered = true;
            self.pending_tool_image.take()
        } else {
            None
        }
    }

    /// Builds the wire `{"toolResponse": {"functionResponses": [...]}}` payload and attaches the
    /// latest post-action JPEG inline frame to the final non-correction `functionResponse`.
    pub fn build_function_responses(
        &mut self,
        answers: &[ToolAnswerPayload],
        complete: bool,
    ) -> Value {
        let mut attached_image = self.on_answers(complete);
        let len = answers.len();
        let entries: Vec<Value> = answers
            .iter()
            .enumerate()
            .map(|(idx, answer)| {
                let response = if answer.correction {
                    answer.output.clone()
                } else {
                    json!({ "result": answer.output })
                };
                let mut entry = json!({
                    "id": answer.id,
                    "name": answer.name,
                    "response": response,
                });
                if idx + 1 == len
                    && !answer.correction
                    && let Some(jpeg_b64) = attached_image.take()
                {
                    entry["parts"] = json!([{
                        "inlineData": {
                            "mimeType": "image/jpeg",
                            "data": jpeg_b64,
                        }
                    }]);
                }
                entry
            })
            .collect();
        json!({ "toolResponse": { "functionResponses": entries } })
    }

    /// Clears answered tool-turn state once the model emits new audio/text output for the next turn.
    pub fn on_model_output(&mut self) {
        if self.answered {
            self.reset();
        }
    }

    /// Records Gemini Live's `serverContent.generationComplete: true` signal.
    pub fn on_generation_complete(&mut self) {
        if self.open {
            self.gen_complete = true;
        }
    }

    /// Evaluates whether an incoming `turnComplete: true` is a stale trailing marker from the
    /// tool-issuing turn (`true` => suppress) and resets turn tracking.
    pub fn take_trailing_turn_complete(&mut self) -> bool {
        let suppress = self.open && self.answered && self.gen_complete;
        self.reset();
        suppress
    }
}

// ============================================================================
// Concurrent WebSocket Read/Flush (`poll_socket_progress`) & 8 s Cold Buffer
// ============================================================================

/// Outcome of one concurrent read + flush poll on a bidirectional WebSocket stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SocketProgress<M> {
    Flushed,
    Incoming(Option<M>),
}

/// Concurrently polls `socket` for incoming server frames AND outbound sink flush using the same
/// task waker, guaranteeing that a backpressured JPEG upload can never mask an incoming barge-in
/// interruption or `toolCallCancellation`.
pub async fn poll_socket_progress<S, M, E, Out>(
    socket: &mut S,
) -> Result<SocketProgress<M>, ProviderError>
where
    S: Stream<Item = Result<M, E>> + Sink<Out, Error = E> + Unpin,
    E: fmt::Display,
{
    std::future::poll_fn(|cx| {
        let incoming = Pin::new(&mut *socket).poll_next(cx);
        let flushed = Pin::new(&mut *socket).poll_flush(cx);
        match (incoming, flushed) {
            (_, Poll::Ready(Err(err))) => Poll::Ready(Err(ProviderError::Transport(format!(
                "WebSocket flush failed: {err}"
            )))),
            (Poll::Ready(Some(Err(err))), _) => Poll::Ready(Err(ProviderError::Transport(
                format!("WebSocket read failed: {err}"),
            ))),
            (Poll::Ready(Some(Ok(msg))), _) => Poll::Ready(Ok(SocketProgress::Incoming(Some(msg)))),
            (Poll::Ready(None), _) => Poll::Ready(Ok(SocketProgress::Incoming(None))),
            (Poll::Pending, Poll::Ready(Ok(()))) => Poll::Ready(Ok(SocketProgress::Flushed)),
            (Poll::Pending, Poll::Pending) => Poll::Pending,
        }
    })
    .await
}

/// Item queued inside [`ColdSetupAudioBuffer`] while WebSocket setup/preflight is completing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SetupBufferedItem {
    Audio(Vec<i16>),
    Text(String),
    ScreenJpeg(Vec<u8>),
}

/// Bounded 8-second (`128,000`-sample @ `16 kHz`) cold-setup buffer.
///
/// Never drops the opening syllables of a user's spoken instruction (which could invert intent
/// such as dropping `"don't"`): if setup takes longer than 8 seconds or incoming audio exceeds
/// 128,000 samples, fails closed and asks the user to repeat. Coalesces intermediate screens to
/// retain the opening screen plus at most one fresh successor.
#[derive(Debug, Default)]
pub struct ColdSetupAudioBuffer {
    items: VecDeque<SetupBufferedItem>,
    buffered_samples: usize,
    first_audio_at: Option<Instant>,
    first_screen_index: Option<usize>,
    latest_successor_screen: Option<Vec<u8>>,
}

impl ColdSetupAudioBuffer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn buffered_samples(&self) -> usize {
        self.buffered_samples
    }

    #[must_use]
    pub fn deadline(&self) -> Option<Instant> {
        self.first_audio_at.map(|t| t + COLD_SETUP_MAX_AGE)
    }

    /// Buffers a `16 kHz` PCM16 chunk at `now`, failing closed if the 8-second / 128k-sample cap
    /// is exceeded.
    pub fn push_audio(&mut self, pcm_16k: Vec<i16>, now: Instant) -> Result<(), ProviderError> {
        if pcm_16k.is_empty() {
            return Ok(());
        }
        let started = *self.first_audio_at.get_or_insert(now);
        if now.saturating_duration_since(started) >= COLD_SETUP_MAX_AGE
            || pcm_16k.len() > COLD_SETUP_MAX_SAMPLES.saturating_sub(self.buffered_samples)
        {
            return Err(ProviderError::Transport(
                "Speech exceeded the 8 s cold-setup audio buffer. Please repeat the instruction."
                    .into(),
            ));
        }
        self.buffered_samples += pcm_16k.len();
        self.items.push_back(SetupBufferedItem::Audio(pcm_16k));
        Ok(())
    }

    pub fn push_text(&mut self, text: String) {
        if !text.is_empty() {
            self.items.push_back(SetupBufferedItem::Text(text));
        }
    }

    /// Keeps the opening screen in place and coalesces all subsequent screens into one successor.
    pub fn push_screen(&mut self, jpeg: Vec<u8>) {
        if jpeg.is_empty() {
            return;
        }
        if self.first_screen_index.is_none() {
            self.first_screen_index = Some(self.items.len());
            self.items.push_back(SetupBufferedItem::ScreenJpeg(jpeg));
        } else {
            self.latest_successor_screen = Some(jpeg);
        }
    }

    /// Drains all buffered items in replay order once setup finishes.
    ///
    /// When `combined_av_frames` is `true` and audio was buffered, moves the opening screen to the
    /// front so combined audio+video encoders see the visual baseline before the first PCM packet.
    pub fn drain_for_replay(mut self, combined_av_frames: bool) -> Vec<SetupBufferedItem> {
        if combined_av_frames
            && self.buffered_samples > 0
            && let Some(idx) = self.first_screen_index
            && let Some(screen) = self.items.remove(idx)
        {
            self.items.push_front(screen);
        }
        if let Some(successor) = self.latest_successor_screen.take() {
            self.items
                .push_back(SetupBufferedItem::ScreenJpeg(successor));
        }
        self.items.into_iter().collect()
    }
}

// ============================================================================
// ResumeTicket (Zeroize-on-Drop + Epoch / Generation / Seq Dedup)
// ============================================================================

/// Pure-Rust zeroize-on-drop secret string using volatile writes + compiler fence.
#[derive(Clone, PartialEq, Eq)]
pub struct ZeroizingString {
    inner: String,
}

impl ZeroizingString {
    #[must_use]
    pub fn new(secret: impl Into<String>) -> Self {
        Self {
            inner: secret.into(),
        }
    }

    #[must_use]
    pub fn expose(&self) -> &str {
        &self.inner
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    fn scrub(&mut self) {
        // SAFETY: Overwriting UTF-8 string bytes with NUL (0x00) produces valid UTF-8 and writes
        // exclusively within `inner`'s initialized buffer.
        let bytes = unsafe { self.inner.as_bytes_mut() };
        for byte in bytes.iter_mut() {
            unsafe { std::ptr::write_volatile(byte, 0u8) };
        }
        compiler_fence(Ordering::SeqCst);
        self.inner.clear();
    }
}

impl fmt::Debug for ZeroizingString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("\"[redacted]\"")
    }
}

impl Drop for ZeroizingString {
    fn drop(&mut self) {
        self.scrub();
    }
}

/// Disposition returned by [`ResumeTicket::check_packet`] for every incoming server frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResumePacketAction {
    /// Packet belongs to the current epoch with a strictly newer `server_event_seq` (or unsequenced).
    Accept,
    /// Packet carries a mismatched `epoch` — drop without advancing the resume cursor.
    DropStaleEpoch,
    /// Packet carries `server_event_seq <= last_server_event_seq` — drop replay duplicate.
    DropDuplicateSeq,
    /// Server reported `session.replaced`, `session.expired`, or `session.resync_required`.
    SessionInvalidated,
}

/// Session resumption ticket with volatile zeroize-on-drop token handling, strictly monotonic
/// `attachment_generation` verification, epoch fencing, and `server_event_seq` deduplication.
#[derive(Clone)]
pub struct ResumeTicket {
    session_id: String,
    token: ZeroizingString,
    epoch: u64,
    generation: u64,
    last_server_event_seq: u64,
}

impl fmt::Debug for ResumeTicket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResumeTicket")
            .field("session_id", &self.session_id)
            .field("token", &self.token)
            .field("epoch", &self.epoch)
            .field("generation", &self.generation)
            .field("last_server_event_seq", &self.last_server_event_seq)
            .finish()
    }
}

impl ResumeTicket {
    /// Extracts a resumable ticket from a `session.created` server payload when
    /// `session.capabilities.supports_session_resume == true`.
    #[must_use]
    pub fn from_session_created(created: &Value) -> Option<Self> {
        let session = created.get("session")?;
        if session["capabilities"]["supports_session_resume"] != true {
            return None;
        }
        let session_id = session["id"]
            .as_str()
            .filter(|s| !s.trim().is_empty())?
            .to_owned();
        let token = created["resume_token"]
            .as_str()
            .filter(|s| !s.trim().is_empty())?
            .to_owned();
        let epoch = session["epoch"].as_u64()?;
        let generation = created["attachment_generation"].as_u64()?;
        let cursor = created["server_event_seq"].as_u64().unwrap_or(0);
        Some(Self {
            session_id,
            token: ZeroizingString::new(token),
            epoch,
            generation,
            last_server_event_seq: cursor,
        })
    }

    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    #[must_use]
    pub const fn cursor(&self) -> u64 {
        self.last_server_event_seq
    }

    #[must_use]
    pub fn expose_token(&self) -> &str {
        self.token.expose()
    }

    /// Builds the `session.resume` WebSocket frame carrying the active token and cursor.
    #[must_use]
    pub fn build_resume_request(&self) -> Value {
        json!({
            "type": "session.resume",
            "session_id": self.session_id,
            "resume_token": self.token.expose(),
            "last_received_server_event_seq": self.last_server_event_seq,
        })
    }

    /// Validates a `session.resumed` server acknowledgement and rotates the generation and token.
    ///
    /// Fails closed if session ID or epoch mismatches, `attachment_generation` did not strictly
    /// advance, session state is not `"open"`, `turn_state` is non-idle, or active/pending calls exist.
    pub fn accept_resumed(&mut self, ack: &Value) -> Result<(), ProviderError> {
        let session = &ack["session"];
        let next_gen = ack["attachment_generation"].as_u64().ok_or_else(|| {
            ProviderError::Transport("session.resumed missing attachment_generation".into())
        })?;
        let next_token = ack["resume_token"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                ProviderError::Transport("session.resumed missing resume_token".into())
            })?;

        let pending_non_empty = session
            .get("pending_function_calls")
            .is_some_and(|calls| !calls.is_null() && !calls.as_array().is_some_and(Vec::is_empty));

        if ack["type"] != "session.resumed"
            || ack["session_id"].as_str() != Some(self.session_id.as_str())
            || session["id"].as_str() != Some(self.session_id.as_str())
            || session["epoch"].as_u64() != Some(self.epoch)
            || next_gen <= self.generation
            || session["state"].as_str() != Some("open")
            || session
                .get("turn_state")
                .and_then(Value::as_str)
                .is_some_and(|state| state != "idle")
            || !session["active_response_id"].is_null()
            || !session["active_request_id"].is_null()
            || pending_non_empty
        {
            return Err(ProviderError::Transport(
                "Realtime session cannot be resumed safely".into(),
            ));
        }

        self.generation = next_gen;
        // Dropping the replaced ZeroizingString immediately scrubs the prior token from memory.
        self.token = ZeroizingString::new(next_token.to_owned());
        Ok(())
    }

    /// Evaluates epoch and `server_event_seq` on an incoming server packet.
    ///
    /// A mismatched epoch NEVER advances `last_server_event_seq`.
    pub fn check_packet(&mut self, packet: &Value) -> ResumePacketAction {
        if let Some(pkt_epoch) = packet
            .get("epoch")
            .or_else(|| packet.get("event").and_then(|e| e.get("epoch")))
            .and_then(Value::as_u64)
            && pkt_epoch != self.epoch
        {
            return ResumePacketAction::DropStaleEpoch;
        }

        if matches!(
            packet.get("type").and_then(Value::as_str),
            Some("session.replaced" | "session.expired" | "session.resync_required")
        ) {
            return ResumePacketAction::SessionInvalidated;
        }

        if let Some(seq) = packet.get("server_event_seq").and_then(Value::as_u64) {
            if seq <= self.last_server_event_seq {
                return ResumePacketAction::DropDuplicateSeq;
            }
            self.last_server_event_seq = seq;
        }

        ResumePacketAction::Accept
    }

    /// Explicitly zeroes the resume token in memory (also guaranteed automatically on `Drop`).
    pub fn zeroize_now(&mut self) {
        self.token.scrub();
    }
}

// ============================================================================
// OmniPreflight (`SglangOmni` / `VllmOmni` Anti-Escalation Capability Guard)
// ============================================================================

/// Supported local/self-hosted multimodal omni realtime dialects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OmniDialect {
    SglangOmni,
    VllmOmniTurn,
    VllmOmniDuplex,
}

/// Wire PCM encoding advertised by an omni realtime server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OmniAudioEncoding {
    Pcm16Le,
    PcmF32Le,
}

/// Validated mono PCM format negotiated during preflight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OmniAudioFormat {
    pub encoding: OmniAudioEncoding,
    pub sample_rate_hz: u32,
    pub channels: u16,
}

impl OmniAudioFormat {
    pub const PCM16_16K_MONO: Self = Self {
        encoding: OmniAudioEncoding::Pcm16Le,
        sample_rate_hz: 16_000,
        channels: 1,
    };
    pub const PCM16_24K_MONO: Self = Self {
        encoding: OmniAudioEncoding::Pcm16Le,
        sample_rate_hz: 24_000,
        channels: 1,
    };

    pub fn parse(value: &Value) -> Result<Self, ProviderError> {
        let encoding = match value
            .get("type")
            .and_then(Value::as_str)
            .or_else(|| value.get("encoding").and_then(Value::as_str))
        {
            Some("audio/pcm" | "pcm16" | "pcm16_le" | "pcm_s16le") => OmniAudioEncoding::Pcm16Le,
            Some("pcm_f32le" | "pcm_f32_le" | "f32") => OmniAudioEncoding::PcmF32Le,
            _ => {
                return Err(ProviderError::Transport(
                    "Unsupported omni audio encoding".into(),
                ));
            }
        };
        let rate = value
            .get("rate")
            .or_else(|| value.get("sample_rate_hz"))
            .and_then(Value::as_u64)
            .and_then(|r| u32::try_from(r).ok())
            .ok_or_else(|| ProviderError::Transport("Missing omni audio sample rate".into()))?;
        if !matches!(rate, 16_000 | 22_050 | 24_000) {
            return Err(ProviderError::Transport(format!(
                "Unsupported omni audio rate: {rate}"
            )));
        }
        if value
            .get("channels")
            .is_some_and(|ch| ch.as_u64() != Some(1))
        {
            return Err(ProviderError::Transport(
                "Omni realtime audio must be mono".into(),
            ));
        }
        Ok(Self {
            encoding,
            sample_rate_hz: rate,
            channels: 1,
        })
    }
}

/// Negotiated, monotonically non-escalating omni session capabilities.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OmniCapabilities {
    pub dialect: OmniDialect,
    pub model: Option<String>,
    pub input_audio: OmniAudioFormat,
    pub output_audio: OmniAudioFormat,
    pub audio_input: bool,
    pub audio_output: bool,
    pub vision: bool,
    pub max_fps: Option<u8>,
    pub tools_enabled: bool,
    /// Authoritative allowlist of granted tool names (empty when tools are disabled).
    pub granted_tools: BTreeSet<String>,
    pub supports_cancel: bool,
    pub supports_truncate: bool,
    pub supports_playback_ack: bool,
    pub supports_resume: bool,
    pub combined_av_frames: bool,
}

/// Anti-escalation capability preflight guard for `SglangOmni` and `VllmOmni` realtime endpoints.
///
/// Guarantees:
/// 1. Preflight HTTP capability discovery disables redirects (`redirect::Policy::none()`) so
///    bearer tokens are never forwarded off-origin and redirects never silently upgrade WS.
/// 2. Audio formats (`encoding`, `sample_rate_hz`) locked at preflight cannot be altered during
///    `session.created` or `session.updated`.
/// 3. Tool grants and boolean capabilities can ONLY tighten monotonically during setup — a server
///    can drop a tool or feature, never expand `function_names` or escalate a disabled flag.
/// 4. In `Run` mode with tools enabled, `finish` MUST remain in the granted subset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OmniPreflight {
    caps: OmniCapabilities,
}

impl OmniPreflight {
    #[must_use]
    pub const fn capabilities(&self) -> &OmniCapabilities {
        &self.caps
    }

    /// Parses and validates an SGLang-Omni `/v1/realtime/capabilities` JSON reply.
    pub fn from_sglang_capabilities(
        expected_model: Option<&str>,
        reply: &Value,
    ) -> Result<Self, ProviderError> {
        let info = reply.get("capabilities").unwrap_or(reply);
        if !info.is_object() {
            return Err(ProviderError::Transport(
                "SGLang capabilities preflight returned non-object payload".into(),
            ));
        }
        check_model_match(expected_model, info)?;

        let input_audio = OmniAudioFormat::parse(&info["input_audio_format"])?;
        let output_audio = OmniAudioFormat::parse(&info["output_audio_format"])?;
        if input_audio.encoding != OmniAudioEncoding::Pcm16Le
            || output_audio.encoding != OmniAudioEncoding::Pcm16Le
        {
            return Err(ProviderError::Transport(
                "SGLang-Omni requires mono PCM16 input and output".into(),
            ));
        }

        let input_mod = &info["input_modalities"];
        let output_mod = &info["output_modalities"];
        let audio_input = input_mod.is_null() || json_array_contains(input_mod, "audio");
        let audio_output = output_mod.is_null() || json_array_contains(output_mod, "audio");
        let vision = json_array_contains(input_mod, "image")
            || (input_mod.is_null() && info["vision"] == true);
        let max_fps = info["input_image_format"]["max_frames_per_unit"]
            .as_u64()
            .map(|frames| {
                let unit_ms = info["native_unit_ms"].as_u64().unwrap_or(1000).max(1);
                (frames.saturating_mul(1000) / unit_ms).clamp(1, 15) as u8
            });

        let granted_tools = extract_string_set(&info["function_names"]);
        let tools_enabled = tools_permitted(info) && !granted_tools.is_empty();

        Ok(Self {
            caps: OmniCapabilities {
                dialect: OmniDialect::SglangOmni,
                model: info["model"]
                    .as_str()
                    .map(str::to_owned)
                    .or_else(|| expected_model.map(str::to_owned)),
                input_audio,
                output_audio,
                audio_input,
                audio_output,
                vision,
                max_fps,
                tools_enabled,
                granted_tools,
                supports_cancel: info["supports_cancel"] == true,
                supports_truncate: info["supports_truncate"] == true,
                supports_playback_ack: false,
                supports_resume: false,
                combined_av_frames: false,
            },
        })
    }

    /// Parses and validates a vLLM-Omni duplex `session.created` handshake.
    pub fn from_vllm_duplex_created(
        expected_model: Option<&str>,
        created: &Value,
        declared_tools: &[String],
    ) -> Result<Self, ProviderError> {
        let session = &created["session"];
        if created["type"] != "session.created"
            || !session.is_object()
            || !session["turn_detection"].is_null()
            || session
                .get("state")
                .and_then(Value::as_str)
                .is_some_and(|s| s != "open")
            || session["capabilities"]["supports_input_append"] == false
        {
            return Err(ProviderError::Transport(
                "Invalid vLLM-Omni duplex session.created handshake".into(),
            ));
        }
        check_model_match(expected_model, session)?;

        let input_audio =
            parse_vllm_direction_format(session, "input", OmniAudioFormat::PCM16_16K_MONO)?;
        let output_audio =
            parse_vllm_direction_format(session, "output", OmniAudioFormat::PCM16_24K_MONO)?;
        let caps = &session["capabilities"];
        let supports_ack = caps["supports_playback_ack"]
            .as_bool()
            .unwrap_or(caps["supports_audio_truncate"] == true);
        let vision = caps["supports_video_input"] != false;
        let max_fps = vision.then_some(15u8);
        let tools_allowed = tools_permitted(session)
            && caps["tool_mode"]
                .as_str()
                .is_none_or(|mode| mode == "declared");

        let mut granted_tools: BTreeSet<String> = declared_tools.iter().cloned().collect();
        if let Some(server_names) = caps.get("function_names").filter(|v| v.is_array()) {
            let server_set = extract_string_set(server_names);
            granted_tools.retain(|name| server_set.contains(name));
        }
        if !tools_allowed {
            granted_tools.clear();
        }
        let tools_enabled = tools_allowed && !granted_tools.is_empty();

        Ok(Self {
            caps: OmniCapabilities {
                dialect: OmniDialect::VllmOmniDuplex,
                model: session["model"]
                    .as_str()
                    .map(str::to_owned)
                    .or_else(|| expected_model.map(str::to_owned)),
                input_audio,
                output_audio,
                audio_input: caps["audio_input"] != false,
                audio_output: caps["audio_output"] != false,
                vision,
                max_fps,
                tools_enabled,
                granted_tools,
                supports_cancel: caps["supports_barge_in"] == true,
                supports_truncate: supports_ack && caps["supports_audio_truncate"] != false,
                supports_playback_ack: supports_ack,
                supports_resume: caps["supports_session_resume"] == true,
                combined_av_frames: true,
            },
        })
    }

    /// Applies a subsequent `session.created` / `session.updated` grant object monotonically.
    ///
    /// - Rejects model or audio-format mutation (rate or encoding changes mid-setup).
    /// - Strictly **intersects** `function_names` (can never add a tool absent at preflight).
    /// - Strictly **ANDs** boolean capabilities and clamps `max_fps` downward.
    /// - Rejects `Run` mode configurations whose narrowed grant dropped `"finish"`.
    pub fn apply_session_grant(
        &mut self,
        session: &Value,
        is_run_mode: bool,
    ) -> Result<(), ProviderError> {
        if !session.is_object() {
            return Err(ProviderError::Transport(
                "Omni session grant must be a JSON object".into(),
            ));
        }
        check_model_match(self.caps.model.as_deref(), session)?;

        let granted = session
            .get("sglang")
            .and_then(|s| s.get("granted"))
            .filter(|v| v.is_object())
            .or_else(|| session.get("capabilities").filter(|v| v.is_object()))
            .unwrap_or(session);

        // Audio formats negotiated at preflight are immutable during setup.
        for (field, expected) in [
            ("input_audio_format", self.caps.input_audio),
            ("output_audio_format", self.caps.output_audio),
        ] {
            if let Some(fmt_val) = granted.get(field).filter(|v| v.is_object())
                && OmniAudioFormat::parse(fmt_val)? != expected
            {
                return Err(ProviderError::Transport(format!(
                    "Omni server attempted to change {field} during setup"
                )));
            }
        }
        for (direction, expected) in [
            ("input", self.caps.input_audio),
            ("output", self.caps.output_audio),
        ] {
            if let Some(fmt_val) = session
                .get("audio")
                .and_then(|a| a.get(direction))
                .and_then(|d| d.get("format"))
                .filter(|v| v.is_object())
                && OmniAudioFormat::parse(fmt_val)? != expected
            {
                return Err(ProviderError::Transport(format!(
                    "Omni server attempted to change audio.{direction}.format during setup"
                )));
            }
        }

        // Anti-escalation: server may only narrow granted tools, never expand them.
        if let Some(names_val) = granted.get("function_names").filter(|v| v.is_array()) {
            let server_set = extract_string_set(names_val);
            self.caps
                .granted_tools
                .retain(|name| server_set.contains(name));
        }
        if !tools_permitted(session) || !tools_permitted(granted) {
            self.caps.tools_enabled = false;
            self.caps.granted_tools.clear();
        } else {
            self.caps.tools_enabled &= !self.caps.granted_tools.is_empty();
        }

        // Anti-escalation: boolean capabilities may only tighten (AND).
        if let Some(v) = granted.get("supports_cancel").and_then(Value::as_bool) {
            self.caps.supports_cancel &= v;
        }
        if let Some(v) = granted.get("supports_truncate").and_then(Value::as_bool) {
            self.caps.supports_truncate &= v;
        }
        if let Some(v) = granted.get("vision").and_then(Value::as_bool) {
            self.caps.vision &= v;
        }
        if let Some(fps) = granted
            .get("max_fps")
            .and_then(Value::as_u64)
            .and_then(|n| u8::try_from(n).ok())
            .filter(|&n| n > 0)
        {
            self.caps.max_fps = Some(self.caps.max_fps.map_or(fps, |prior| prior.min(fps)));
        }

        if self.caps.tools_enabled && is_run_mode && !self.allows_tool(FINISH_TOOL_NAME) {
            return Err(ProviderError::Config(
                "The granted tools for Run must include finish".into(),
            ));
        }
        Ok(())
    }

    /// Returns `true` iff `name` is permitted by the negotiated, anti-escalated tool subset.
    #[must_use]
    pub fn allows_tool(&self, name: &str) -> bool {
        self.caps.tools_enabled && self.caps.granted_tools.contains(name)
    }

    /// Fails closed if the remote server invokes a tool outside the negotiated preflight subset.
    pub fn validate_incoming_tool_call(&self, name: &str) -> Result<(), ProviderError> {
        if self.allows_tool(name) {
            Ok(())
        } else {
            Err(ProviderError::Transport(format!(
                "Omni server invoked ungranted tool '{name}'"
            )))
        }
    }

    /// Filters a list of tool schema declarations down to the preflight-granted subset.
    pub fn filter_declarations(&self, tools: Vec<Value>) -> Vec<Value> {
        tools
            .into_iter()
            .filter(|decl| {
                decl.get("name")
                    .and_then(Value::as_str)
                    .is_some_and(|name| self.allows_tool(name))
            })
            .collect()
    }

    /// Executes an authenticated SGLang-Omni `GET /v1/realtime/capabilities` HTTP preflight
    /// with redirects disabled (`redirect::Policy::none()`) so credentials never leak and 3xx
    /// responses never silently upgrade to WebSocket.
    pub async fn fetch_sglang_capabilities_http(
        endpoint: &str,
        api_key: Option<&str>,
        expected_model: Option<&str>,
    ) -> Result<Self, ProviderError> {
        let cap_url = build_sglang_capabilities_url(endpoint)?;
        let client = reqwest::Client::builder()
            .redirect(redirect::Policy::none())
            .timeout(Duration::from_secs(10))
            .build()
            .map_err(|e| ProviderError::Transport(format!("HTTP client init failed: {e}")))?;

        let mut req = client.get(cap_url);
        if let Some(key) = api_key.map(str::trim).filter(|k| !k.is_empty()) {
            let mut val = HeaderValue::from_str(&format!("Bearer {key}"))
                .map_err(|_| ProviderError::Config("Invalid Authorization header value".into()))?;
            val.set_sensitive(true);
            req = req.header(AUTHORIZATION, val);
        }

        let resp = req
            .send()
            .await
            .map_err(|e| ProviderError::Transport(format!("SGLang preflight failed: {e}")))?;
        if resp.status() != reqwest::StatusCode::OK {
            return Err(ProviderError::Transport(format!(
                "SGLang preflight rejected with HTTP {}",
                resp.status().as_u16()
            )));
        }
        let body: Value = resp
            .json()
            .await
            .map_err(|e| ProviderError::Transport(format!("Invalid SGLang preflight JSON: {e}")))?;
        Self::from_sglang_capabilities(expected_model, &body)
    }
}

fn build_sglang_capabilities_url(endpoint: &str) -> Result<reqwest::Url, ProviderError> {
    let mut url = reqwest::Url::parse(endpoint.trim())
        .map_err(|_| ProviderError::Config("Invalid omni realtime endpoint URL".into()))?;
    let http_scheme = match url.scheme() {
        "wss" | "https" => "https",
        "ws" | "http" => "http",
        other => {
            return Err(ProviderError::Config(format!(
                "Unsupported omni endpoint scheme: {other}"
            )));
        }
    };
    let is_loopback = matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
    if http_scheme == "http" && !is_loopback {
        return Err(ProviderError::Config(
            "Remote omni preflight requires HTTPS/WSS".into(),
        ));
    }
    url.set_scheme(http_scheme)
        .map_err(|()| ProviderError::Config("Cannot convert omni endpoint scheme".into()))?;
    let path = url.path().trim_end_matches('/');
    let base = path
        .strip_suffix("/v1/realtime/capabilities")
        .or_else(|| path.strip_suffix("/v1/realtime"))
        .or_else(|| path.strip_suffix("/v1"))
        .unwrap_or(path);
    url.set_path(&format!("{base}/v1/realtime/capabilities"));
    url.set_query(None);
    url.set_fragment(None);
    Ok(url)
}

fn parse_vllm_direction_format(
    session: &Value,
    direction: &str,
    default: OmniAudioFormat,
) -> Result<OmniAudioFormat, ProviderError> {
    let dir_key = format!("{direction}_audio_format");
    if let Some(explicit) = session["capabilities"]
        .get(&dir_key)
        .filter(|v| v.is_object())
    {
        return OmniAudioFormat::parse(explicit);
    }
    if let Some(fmt_obj) = session.get(&dir_key).filter(|v| v.is_object()) {
        return OmniAudioFormat::parse(fmt_obj);
    }
    let stream = &session["audio"][direction];
    let mut audio = if let Some(fmt) = stream.get("format").filter(|v| v.is_object()) {
        OmniAudioFormat::parse(fmt)?
    } else {
        default
    };
    if let Some(enc_str) = session.get(&dir_key).and_then(Value::as_str) {
        match enc_str {
            "pcm_f32le" | "f32" => audio.encoding = OmniAudioEncoding::PcmF32Le,
            "pcm16" | "pcm_s16le" => audio.encoding = OmniAudioEncoding::Pcm16Le,
            _ => {
                return Err(ProviderError::Transport(format!(
                    "Unsupported vLLM {dir_key}: {enc_str}"
                )));
            }
        }
    }
    if let Some(rate) = stream
        .get("sample_rate_hz")
        .or_else(|| session.get(format!("{direction}_audio_sample_rate_hz")))
        .and_then(Value::as_u64)
    {
        audio.sample_rate_hz =
            OmniAudioFormat::parse(&json!({"type": "audio/pcm", "rate": rate}))?.sample_rate_hz;
    }
    Ok(audio)
}

fn check_model_match(expected_model: Option<&str>, obj: &Value) -> Result<(), ProviderError> {
    if let Some(expected) = expected_model
        && let Some(actual) = obj.get("model").and_then(Value::as_str)
        && actual != expected
    {
        return Err(ProviderError::Transport(format!(
            "Unexpected omni session model: expected '{expected}', got '{actual}'"
        )));
    }
    Ok(())
}

fn tools_permitted(obj: &Value) -> bool {
    let caps = &obj["capabilities"];
    obj["tools"] != false
        && caps["tools"] != false
        && [obj.get("structured_tools"), caps.get("structured_tools")]
            .into_iter()
            .flatten()
            .all(|decl| decl == true || matches!(decl.as_str(), Some("declared" | "named_subset")))
}

fn json_array_contains(val: &Value, needle: &str) -> bool {
    val.as_array()
        .is_some_and(|arr| arr.iter().any(|item| item.as_str() == Some(needle)))
}

fn extract_string_set(val: &Value) -> BTreeSet<String> {
    val.as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .collect()
}

// ============================================================================
// Deterministic Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn accumulator_early_inspect_withdraw_and_finish_isolation() {
        let mut acc = ResponseCallAccumulator::new();

        // Early inspect admits read-only `inspect` as soon as arguments.done fires, without
        // double-emitting at response.done.
        let added = acc
            .decode(
                json!({
                    "type": "response.output_item.added",
                    "response_id": "r1",
                    "item": {"id": "item_1", "type": "function_call", "call_id": "c1", "name": "inspect"}
                }),
                |_| false,
                true,
            )
            .unwrap();
        assert_eq!(added, [RealtimeGuardEvent::CallProgress(Some("r1".into()))]);

        let early = acc
            .decode(
                json!({
                    "type": "response.function_call_arguments.done",
                    "response_id": "r1",
                    "item_id": "item_1",
                    "arguments": r#"{"roi":"full"}"#
                }),
                |_| false,
                true,
            )
            .unwrap();
        assert!(matches!(
            &early[..],
            [
                RealtimeGuardEvent::CallProgress(_),
                RealtimeGuardEvent::EarlyCalls(calls)
            ] if calls.len() == 1 && calls[0].id == "c1" && calls[0].name == "inspect"
        ));

        let done = acc
            .decode(
                json!({
                    "type": "response.done",
                    "response": {
                        "id": "r1",
                        "status": "completed",
                        "output": [{"id": "item_1", "type": "function_call", "call_id": "c1", "name": "inspect", "status": "completed", "arguments": r#"{"roi":"full"}"#}]
                    }
                }),
                |_| false,
                true,
            )
            .unwrap();
        // Already admitted early -> Tools(vec![]) without duplicating `c1`.
        assert!(matches!(
            &done[..],
            [RealtimeGuardEvent::Done { status: RealtimeCompletion::Tools(calls), .. }] if calls.is_empty()
        ));

        // Withdrawn call blocks late item_id-only argument deltas and response.done replay.
        acc.decode(
            json!({
                "type": "response.output_item.added",
                "response_id": "r2",
                "item": {"id": "item_cancel", "type": "function_call", "call_id": "c_cancel", "name": "click"}
            }),
            |_| false,
            false,
        )
        .unwrap();
        acc.withdraw("c_cancel");
        let late_delta = acc
            .decode(
                json!({
                    "type": "response.function_call_arguments.delta",
                    "response_id": "r2",
                    "item_id": "item_cancel",
                    "delta": r#"{"x":10}"#
                }),
                |_| false,
                false,
            )
            .unwrap();
        assert!(late_delta.is_empty());

        let done2 = acc
            .decode(
                json!({
                    "type": "response.done",
                    "response": {
                        "id": "r2",
                        "status": "completed",
                        "output": [{"id": "item_cancel", "type": "function_call", "call_id": "c_cancel", "name": "click", "status": "completed", "arguments": "{}"}]
                    }
                }),
                |_| false,
                false,
            )
            .unwrap();
        assert!(matches!(
            &done2[..],
            [RealtimeGuardEvent::Done {
                status: RealtimeCompletion::Completed,
                ..
            }]
        ));

        // Bundling `finish` with another tool call is rejected.
        let bundled = acc.decode(
            json!({
                "type": "response.done",
                "response": {
                    "id": "r3",
                    "status": "completed",
                    "output": [
                        {"id": "i1", "type": "function_call", "call_id": "a", "name": "click", "status": "completed", "arguments": "{}"},
                        {"id": "i2", "type": "function_call", "call_id": "b", "name": "finish", "status": "completed", "arguments": "{}"}
                    ]
                }
            }),
            |_| false,
            false,
        );
        assert!(bundled.is_err());
    }

    #[test]
    fn tool_turn_state_attaches_post_action_jpeg_and_suppresses_trailing_done() {
        let mut turn = ToolTurnState::new();
        turn.on_calls();
        turn.record_post_action_image("OLD_JPEG");
        turn.record_post_action_image("FRESH_JPEG");
        assert!(turn.has_pending_image());

        let payload = turn.build_function_responses(
            &[
                ToolAnswerPayload {
                    id: "c1".into(),
                    name: "click".into(),
                    output: json!({"ok": true}),
                    correction: false,
                },
                ToolAnswerPayload {
                    id: "c2".into(),
                    name: "type".into(),
                    output: json!({"ok": true}),
                    correction: false,
                },
            ],
            true,
        );
        let resps = payload["toolResponse"]["functionResponses"]
            .as_array()
            .unwrap();
        assert_eq!(resps.len(), 2);
        assert!(resps[0].get("parts").is_none());
        assert_eq!(
            resps[1]["parts"][0]["inlineData"]["data"],
            json!("FRESH_JPEG")
        );
        assert!(!turn.has_pending_image());

        // Trailing turnComplete after generationComplete on an answered tool turn is suppressed.
        turn.on_generation_complete();
        assert!(turn.take_trailing_turn_complete());
        // Next normal turnComplete is not suppressed.
        assert!(!turn.take_trailing_turn_complete());

        // Correction answer does NOT wrap in `{"result": ...}` and does NOT attach image.
        turn.on_calls();
        turn.record_post_action_image("SHOULD_NOT_ATTACH");
        let corr = turn.build_function_responses(
            &[ToolAnswerPayload {
                id: "c3".into(),
                name: "click".into(),
                output: json!({"error": "bad args"}),
                correction: true,
            }],
            true,
        );
        let entry = &corr["toolResponse"]["functionResponses"][0];
        assert_eq!(entry["response"], json!({"error": "bad args"}));
        assert!(entry.get("parts").is_none());
    }

    #[test]
    fn resume_ticket_zeroizes_token_fences_epoch_and_deduplicates_seq() {
        let created = json!({
            "session": {
                "id": "sess-99",
                "epoch": 5,
                "capabilities": {"supports_session_resume": true}
            },
            "attachment_generation": 1,
            "resume_token": "secret-token-v1",
            "server_event_seq": 10
        });
        let mut ticket = ResumeTicket::from_session_created(&created).unwrap();
        assert_eq!(ticket.epoch(), 5);
        assert_eq!(ticket.generation(), 1);
        assert_eq!(ticket.cursor(), 10);
        // Debug formatting must never leak token material.
        assert!(!format!("{ticket:?}").contains("secret-token-v1"));

        // Stale epoch packet is dropped WITHOUT advancing cursor.
        assert_eq!(
            ticket.check_packet(
                &json!({"type": "response.audio.delta", "epoch": 4, "server_event_seq": 15})
            ),
            ResumePacketAction::DropStaleEpoch
        );
        assert_eq!(ticket.cursor(), 10);

        // Duplicate sequence <= 10 is dropped; sequence 11 advances cursor.
        assert_eq!(
            ticket.check_packet(
                &json!({"type": "response.audio.delta", "epoch": 5, "server_event_seq": 10})
            ),
            ResumePacketAction::DropDuplicateSeq
        );
        assert_eq!(
            ticket.check_packet(
                &json!({"type": "response.audio.delta", "epoch": 5, "server_event_seq": 11})
            ),
            ResumePacketAction::Accept
        );
        assert_eq!(ticket.cursor(), 11);

        // Non-advancing generation or non-idle turn_state fails resume validation.
        assert!(
            ticket
                .accept_resumed(&json!({
                    "type": "session.resumed",
                    "session_id": "sess-99",
                    "attachment_generation": 1,
                    "resume_token": "secret-token-v2",
                    "session": {"id": "sess-99", "epoch": 5, "state": "open", "turn_state": "idle"}
                }))
                .is_err()
        );
        assert!(
            ticket
                .accept_resumed(&json!({
                    "type": "session.resumed",
                    "session_id": "sess-99",
                    "attachment_generation": 2,
                    "resume_token": "secret-token-v2",
                    "session": {"id": "sess-99", "epoch": 5, "state": "open", "turn_state": "speaking"}
                }))
                .is_err()
        );

        // Valid resume rotates generation + token.
        ticket
            .accept_resumed(&json!({
                "type": "session.resumed",
                "session_id": "sess-99",
                "attachment_generation": 2,
                "resume_token": "secret-token-v2",
                "session": {"id": "sess-99", "epoch": 5, "state": "open", "turn_state": "idle"}
            }))
            .unwrap();
        assert_eq!(ticket.generation(), 2);
        assert_eq!(ticket.expose_token(), "secret-token-v2");

        // Explicit zeroize clears token immediately.
        ticket.zeroize_now();
        assert!(ticket.expose_token().is_empty());
    }

    #[test]
    fn cold_setup_audio_buffer_reorders_combined_screen_and_fails_closed_past_8s() {
        let mut buf = ColdSetupAudioBuffer::new();
        let t0 = Instant::now();
        buf.push_audio(vec![1; 320], t0).unwrap();
        buf.push_screen(vec![0xFF, 0xD8, 0x01]);
        buf.push_screen(vec![0xFF, 0xD8, 0x02]);
        buf.push_screen(vec![0xFF, 0xD8, 0x03]); // replaces intermediate successor

        let replayed = buf.drain_for_replay(true);
        assert_eq!(
            replayed,
            vec![
                SetupBufferedItem::ScreenJpeg(vec![0xFF, 0xD8, 0x01]),
                SetupBufferedItem::Audio(vec![1; 320]),
                SetupBufferedItem::ScreenJpeg(vec![0xFF, 0xD8, 0x03]),
            ]
        );

        // Exceeding 8 s sample cap or 8 s age fails closed.
        let mut overflow = ColdSetupAudioBuffer::new();
        overflow
            .push_audio(vec![2; COLD_SETUP_MAX_SAMPLES], t0)
            .unwrap();
        assert!(overflow.push_audio(vec![2; 1], t0).is_err());

        let mut expired = ColdSetupAudioBuffer::new();
        expired.push_audio(vec![2; 320], t0).unwrap();
        assert!(
            expired
                .push_audio(vec![2; 320], t0 + COLD_SETUP_MAX_AGE)
                .is_err()
        );
    }

    #[tokio::test]
    async fn poll_socket_progress_surfaces_incoming_interrupt_while_flush_is_pending() {
        struct MockBlockedFlushSocket {
            incoming: VecDeque<String>,
            flush_ready: bool,
        }

        impl Stream for MockBlockedFlushSocket {
            type Item = Result<String, &'static str>;
            fn poll_next(
                mut self: Pin<&mut Self>,
                _cx: &mut std::task::Context<'_>,
            ) -> Poll<Option<Self::Item>> {
                match self.incoming.pop_front() {
                    Some(msg) => Poll::Ready(Some(Ok(msg))),
                    None => Poll::Pending,
                }
            }
        }

        impl Sink<String> for MockBlockedFlushSocket {
            type Error = &'static str;
            fn poll_ready(
                self: Pin<&mut Self>,
                _cx: &mut std::task::Context<'_>,
            ) -> Poll<Result<(), Self::Error>> {
                Poll::Ready(Ok(()))
            }
            fn start_send(self: Pin<&mut Self>, _item: String) -> Result<(), Self::Error> {
                Ok(())
            }
            fn poll_flush(
                self: Pin<&mut Self>,
                _cx: &mut std::task::Context<'_>,
            ) -> Poll<Result<(), Self::Error>> {
                if self.flush_ready {
                    Poll::Ready(Ok(()))
                } else {
                    Poll::Pending
                }
            }
            fn poll_close(
                self: Pin<&mut Self>,
                _cx: &mut std::task::Context<'_>,
            ) -> Poll<Result<(), Self::Error>> {
                Poll::Ready(Ok(()))
            }
        }

        let mut sock = MockBlockedFlushSocket {
            incoming: VecDeque::from(["speech_started".to_owned()]),
            flush_ready: false,
        };
        assert_eq!(
            poll_socket_progress(&mut sock).await.unwrap(),
            SocketProgress::Incoming(Some("speech_started".to_owned()))
        );
        sock.flush_ready = true;
        assert_eq!(
            poll_socket_progress(&mut sock).await.unwrap(),
            SocketProgress::Flushed
        );
    }

    #[tokio::test]
    async fn omni_preflight_enforces_anti_escalation_and_rejects_redirects() {
        let caps = json!({
            "model": "omni-1",
            "input_modalities": ["audio", "image"],
            "output_modalities": ["audio", "text"],
            "input_audio_format": {"type": "audio/pcm", "rate": 16000},
            "output_audio_format": {"type": "audio/pcm", "rate": 24000},
            "function_names": ["inspect", "finish"],
            "native_unit_ms": 1000,
            "input_image_format": {"max_frames_per_unit": 4},
            "supports_cancel": true,
            "supports_truncate": false
        });
        let mut preflight = OmniPreflight::from_sglang_capabilities(Some("omni-1"), &caps).unwrap();
        assert!(preflight.allows_tool("inspect"));
        assert!(preflight.allows_tool("finish"));
        assert!(!preflight.allows_tool("click"));
        assert!(preflight.validate_incoming_tool_call("click").is_err());

        // Attempting to expand function_names or escalate supports_truncate during setup fails to escalate.
        let mut escalated = preflight.clone();
        escalated
            .apply_session_grant(
                &json!({
                    "model": "omni-1",
                    "sglang": {"granted": {
                        "function_names": ["inspect", "finish", "click"],
                        "supports_truncate": true
                    }}
                }),
                true,
            )
            .unwrap();
        assert!(!escalated.allows_tool("click"));
        assert!(!escalated.capabilities().supports_truncate);

        // Changing audio format rate during setup is rejected.
        let mut bad_rate = preflight.clone();
        assert!(
            bad_rate
                .apply_session_grant(
                    &json!({
                        "sglang": {"granted": {"output_audio_format": {"type": "audio/pcm", "rate": 16000}}}
                    }),
                    false,
                )
                .is_err()
        );

        // Dropping `finish` in Run mode is rejected before upload.
        assert!(
            preflight
                .apply_session_grant(
                    &json!({"sglang": {"granted": {"function_names": ["inspect"]}}}),
                    true,
                )
                .is_err()
        );

        // HTTP 302 redirect on preflight is rejected without following.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let _ = sock.read(&mut buf).await;
            sock.write_all(
                b"HTTP/1.1 302 Found\r\nLocation: http://evil.invalid/\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap();
        });
        let err = OmniPreflight::fetch_sglang_capabilities_http(
            &format!("ws://{addr}/v1"),
            Some("loopback-token"),
            Some("omni-1"),
        )
        .await
        .unwrap_err();
        server.await.unwrap();
        assert!(err.to_string().contains("302"));
    }

    #[test]
    fn vllm_duplex_preflight_caption_dedup_and_session_invalidation_work() {
        // vLLM-Omni duplex handshake parses pcm_f32le @ 22050 and intersects declared tools.
        let created = json!({
            "type": "session.created",
            "session": {
                "id": "vllm-1",
                "model": "qwen-omni",
                "state": "open",
                "turn_detection": null,
                "audio": {
                    "input": {"format": {"type": "pcm_f32le", "rate": 22050}},
                    "output": {"format": {"type": "pcm_f32le", "rate": 22050}}
                },
                "capabilities": {
                    "tool_mode": "declared",
                    "function_names": ["inspect", "finish"],
                    "supports_barge_in": true,
                    "supports_playback_ack": true,
                    "supports_audio_truncate": true,
                    "supports_session_resume": true
                }
            }
        });
        let preflight = OmniPreflight::from_vllm_duplex_created(
            Some("qwen-omni"),
            &created,
            &["inspect".into(), "click".into(), "finish".into()],
        )
        .unwrap();
        assert_eq!(
            preflight.capabilities().input_audio.encoding,
            OmniAudioEncoding::PcmF32Le
        );
        assert_eq!(preflight.capabilities().input_audio.sample_rate_hz, 22_050);
        assert!(preflight.capabilities().supports_playback_ack);
        assert!(preflight.capabilities().supports_resume);
        assert!(preflight.capabilities().combined_av_frames);
        assert!(preflight.allows_tool("inspect"));
        assert!(preflight.allows_tool("finish"));
        assert!(!preflight.allows_tool("click"));

        // Caption suffix deduplication emits only unseen tail and ignores stale response IDs.
        let mut acc = ResponseCallAccumulator::new();
        let d1 = acc
            .decode(
                json!({"type": "response.output_audio_transcript.delta", "response_id": "r1", "delta": "Hello "}),
                |id| id == Some("stale"),
                false,
            )
            .unwrap();
        assert_eq!(d1, [RealtimeGuardEvent::TextDelta("Hello ".into())]);
        let d2 = acc
            .decode(
                json!({"type": "response.output_audio_transcript.done", "response_id": "r1", "transcript": "Hello world"}),
                |id| id == Some("stale"),
                false,
            )
            .unwrap();
        assert_eq!(d2, [RealtimeGuardEvent::TextDelta("world".into())]);
        let stale = acc
            .decode(
                json!({"type": "response.output_text.delta", "response_id": "stale", "delta": "ignore"}),
                |id| id == Some("stale"),
                false,
            )
            .unwrap();
        assert!(stale.is_empty());

        // Session invalidation packets trigger SessionInvalidated.
        let mut ticket = ResumeTicket::from_session_created(&json!({
            "session": {"id": "s1", "epoch": 1, "capabilities": {"supports_session_resume": true}},
            "attachment_generation": 1,
            "resume_token": "tok-1"
        }))
        .unwrap();
        for kind in [
            "session.replaced",
            "session.expired",
            "session.resync_required",
        ] {
            assert_eq!(
                ticket.check_packet(&json!({"type": kind, "epoch": 1})),
                ResumePacketAction::SessionInvalidated
            );
        }
    }
}
