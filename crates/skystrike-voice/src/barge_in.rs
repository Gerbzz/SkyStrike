//! Sample-accurate voice barge-in settlement, `-12 dB` provisional playback ducking,
//! streaming sentence TTS ([`SentenceSpeech`]) with `<think>`/`<tool_call>` tag stripping
//! and instant [`has_tool_delta`] abort, phase-continuous [`FractionalAudioCodec`],
//! epoch-guarded [`CaptureGate`], and cross-chunk [`RemotePcmStreamValidator`].

use std::borrow::Cow;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use reqwest::header::{CONTENT_ENCODING, CONTENT_TYPE, HeaderMap};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::VoiceError;

/// Canonical `16 kHz` mono microphone capture rate.
pub const CAPTURE_RATE_HZ: u32 = 16_000;
/// Canonical `24 kHz` mono playback / TTS output rate.
pub const PLAYBACK_RATE_HZ: u32 = 24_000;
/// Number of mono `24 kHz` samples per millisecond.
pub const PLAYBACK_SAMPLES_PER_MS: usize = (PLAYBACK_RATE_HZ / 1000) as usize;
/// Provisional onset ducking window (`300 ms` = `300_000_000 ns`).
pub const DUCK_WINDOW_NS: u64 = 300_000_000;
/// Provisional onset ducking duration (`300 ms`).
pub const DUCK_DURATION: Duration = Duration::from_millis(300);
/// Target provisional ducking attenuation (`-12 dB`, integer `/ 4` = `-12.04 dB`).
pub const DUCK_ATTENUATION_DB: f32 = -12.0;
/// Default maximum remote raw PCM stream size (`60 s` @ `24 kHz` mono `i16` = `2,880,000` bytes).
pub const MAX_REMOTE_PCM_BYTES: usize = (PLAYBACK_RATE_HZ as usize) * 60 * size_of::<i16>();
/// Default remote PCM packetization chunk (`20 ms` @ `24 kHz` = `480` samples).
pub const REMOTE_PCM_PACKET_SAMPLES: usize = 480;

// ============================================================================
// Keyed PlaybackPosition, PlaybackPrecision & HeardPrefix Settlement
// ============================================================================

/// Precision guarantee reported by a playback backend for [`PlaybackPosition`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlaybackPrecision {
    /// Hardware render callback advanced an exact per-key source sample counter.
    Confirmed,
    /// Estimated from enqueue/wall-clock timing; acceptable for advisory acks, never strict prefix.
    Estimated,
    /// Precision unavailable — sentinel carries no sample count (not even zero).
    #[default]
    Unknown,
}

/// Unique key binding rendered playback samples to a specific prompt epoch and output utterance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PlaybackKey {
    pub epoch: u64,
    pub output_id: u64,
}

impl PlaybackKey {
    #[must_use]
    pub const fn new(epoch: u64, output_id: u64) -> Self {
        Self { epoch, output_id }
    }
}

/// Sample-accurate hardware playback cursor keyed to `(epoch, output_id)`.
///
/// Queued packets from a prior epoch or output never advance the active response's counter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PlaybackPosition {
    pub epoch: u64,
    pub output_id: u64,
    pub confirmed_samples: usize,
    pub precision: PlaybackPrecision,
}

impl PlaybackPosition {
    #[must_use]
    pub const fn new(
        epoch: u64,
        output_id: u64,
        confirmed_samples: usize,
        precision: PlaybackPrecision,
    ) -> Self {
        Self {
            epoch,
            output_id,
            confirmed_samples,
            precision,
        }
    }

    #[must_use]
    pub const fn confirmed(key: PlaybackKey, confirmed_samples: usize) -> Self {
        Self::new(
            key.epoch,
            key.output_id,
            confirmed_samples,
            PlaybackPrecision::Confirmed,
        )
    }

    #[must_use]
    pub const fn estimated(key: PlaybackKey, samples: usize) -> Self {
        Self::new(
            key.epoch,
            key.output_id,
            samples,
            PlaybackPrecision::Estimated,
        )
    }

    #[must_use]
    pub const fn unknown(key: PlaybackKey) -> Self {
        Self::new(key.epoch, key.output_id, 0, PlaybackPrecision::Unknown)
    }

    #[must_use]
    pub const fn key(self) -> PlaybackKey {
        PlaybackKey {
            epoch: self.epoch,
            output_id: self.output_id,
        }
    }

    #[must_use]
    pub const fn matches_key(self, key: PlaybackKey) -> bool {
        self.epoch == key.epoch && self.output_id == key.output_id
    }

    /// Returns `Some(confirmed_samples)` ONLY when `key` matches AND precision is [`PlaybackPrecision::Confirmed`].
    #[must_use]
    pub const fn confirmed_for(self, key: PlaybackKey) -> Option<usize> {
        if self.matches_key(key) && matches!(self.precision, PlaybackPrecision::Confirmed) {
            Some(self.confirmed_samples)
        } else {
            None
        }
    }

    /// Converts `confirmed_samples` to whole milliseconds at `sample_rate_hz` (`24_000` default).
    #[must_use]
    pub const fn played_ms(self, sample_rate_hz: u32) -> u64 {
        if sample_rate_hz == 0 {
            return 0;
        }
        ((self.confirmed_samples as u64).saturating_mul(1000)) / (sample_rate_hz as u64)
    }
}

/// Settles the pre-flush heard sample prefix for `key`, clamping to `submitted_samples`.
///
/// Rejects stale keys and [`PlaybackPrecision::Unknown`] by returning the unknown sentinel
/// (`confirmed_samples = 0, precision = Unknown`).
#[must_use]
pub const fn heard_prefix(
    key: PlaybackKey,
    submitted_samples: usize,
    position: Option<PlaybackPosition>,
) -> PlaybackPosition {
    match position {
        Some(pos)
            if pos.matches_key(key) && !matches!(pos.precision, PlaybackPrecision::Unknown) =>
        {
            let clamped = if pos.confirmed_samples < submitted_samples {
                pos.confirmed_samples
            } else {
                submitted_samples
            };
            PlaybackPosition {
                epoch: pos.epoch,
                output_id: pos.output_id,
                confirmed_samples: clamped,
                precision: pos.precision,
            }
        }
        _ => PlaybackPosition::unknown(key),
    }
}

/// Immutable barge-in settlement committed to both conversation history and provider replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeardPrefix {
    pub position: PlaybackPosition,
    pub text: String,
}

/// Thread-safe keyed playback cursor tracker isolating per-`(epoch, output_id)` sample counters
/// and snapshotting pre-flush positions before device drain or invalidation.
#[derive(Debug)]
pub struct PlaybackCursorTracker {
    precision: PlaybackPrecision,
    inner: Mutex<CursorTrackerState>,
}

#[derive(Debug, Default)]
struct CursorTrackerState {
    active: Option<(PlaybackKey, Arc<AtomicUsize>)>,
    interrupted_snapshot: Option<PlaybackPosition>,
    generation: u64,
}

impl PlaybackCursorTracker {
    #[must_use]
    pub fn new(precision: PlaybackPrecision) -> Self {
        Self {
            precision,
            inner: Mutex::new(CursorTrackerState::default()),
        }
    }

    #[must_use]
    pub const fn precision(&self) -> PlaybackPrecision {
        self.precision
    }

    /// Returns the atomic sample counter bound to `key`, creating a fresh counter on key change.
    ///
    /// Packets still draining from a previous key keep their old `Arc<AtomicUsize>` and therefore
    /// cannot contaminate the new key's sample count.
    pub fn counter_for(&self, key: PlaybackKey) -> Arc<AtomicUsize> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((active_key, counter)) = &guard.active
            && *active_key == key
        {
            return Arc::clone(counter);
        }
        let counter = Arc::new(AtomicUsize::new(0));
        guard.active = Some((key, Arc::clone(&counter)));
        counter
    }

    /// Reads the live hardware cursor for the currently active key.
    #[must_use]
    pub fn current_position(&self) -> Option<PlaybackPosition> {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (key, counter) = guard.active.as_ref()?;
        Some(PlaybackPosition {
            epoch: key.epoch,
            output_id: key.output_id,
            confirmed_samples: counter.load(Ordering::Acquire),
            precision: self.precision,
        })
    }

    /// Captures and stores the exact pre-flush position for `key` before device flush clears it.
    pub fn snapshot_pre_flush(&self, key: PlaybackKey) -> Option<PlaybackPosition> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let snapshot = guard.active.as_ref().and_then(|(active_key, counter)| {
            if *active_key == key && self.precision != PlaybackPrecision::Unknown {
                Some(PlaybackPosition {
                    epoch: key.epoch,
                    output_id: key.output_id,
                    confirmed_samples: counter.load(Ordering::Acquire),
                    precision: self.precision,
                })
            } else {
                None
            }
        });
        guard.interrupted_snapshot = snapshot;
        snapshot
    }

    /// Returns the live position, falling back to the last pre-flush interrupted snapshot.
    #[must_use]
    pub fn raw_position(&self) -> Option<PlaybackPosition> {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((key, counter)) = guard.active.as_ref()
            && self.precision != PlaybackPrecision::Unknown
        {
            return Some(PlaybackPosition {
                epoch: key.epoch,
                output_id: key.output_id,
                confirmed_samples: counter.load(Ordering::Acquire),
                precision: self.precision,
            });
        }
        guard
            .interrupted_snapshot
            .filter(|pos| pos.precision != PlaybackPrecision::Unknown)
    }

    /// Detaches the active cursor if it matches `heard_prefix.key()`.
    pub fn mark_interrupted(&self, heard: PlaybackPosition) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard
            .active
            .as_ref()
            .is_some_and(|(k, _)| *k == heard.key())
        {
            guard.active = None;
        }
    }

    /// Increments generation and clears the active cursor on device flush while retaining the
    /// pre-flush `interrupted_snapshot`.
    pub fn flush(&self) -> u64 {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.generation = guard.generation.wrapping_add(1);
        guard.active = None;
        guard.generation
    }

    #[must_use]
    pub fn generation(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .generation
    }
}

// ============================================================================
// `playback.ack` & Truncation Frame Builder
// ============================================================================

/// Wire-protocol truncation or cumulative playback acknowledgement frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlaybackAckFrame {
    /// Duplex `playback.ack` carrying millisecond progress and optional server-side truncation.
    PlaybackAck {
        response_id: String,
        item_id: String,
        played_ms: usize,
        committed_ms: usize,
        truncate: bool,
    },
    /// OpenAI Realtime `conversation.item.truncate` trimming unheard assistant audio.
    ConversationItemTruncate {
        item_id: String,
        content_index: u64,
        audio_end_ms: usize,
    },
    /// Cumulative sample-count acknowledgement for sample-indexed peers.
    CumulativePlayback {
        turn_id: String,
        played_samples: usize,
    },
}

impl PlaybackAckFrame {
    /// Serializes the acknowledgement into its canonical realtime wire JSON object.
    #[must_use]
    pub fn to_wire_json(&self) -> Value {
        match self {
            Self::PlaybackAck {
                response_id,
                item_id,
                played_ms,
                committed_ms,
                truncate,
            } => json!({
                "type": "playback.ack",
                "response_id": response_id,
                "item_id": item_id,
                "played_ms": played_ms,
                "committed_ms": committed_ms,
                "truncate": truncate,
            }),
            Self::ConversationItemTruncate {
                item_id,
                content_index,
                audio_end_ms,
            } => json!({
                "type": "conversation.item.truncate",
                "item_id": item_id,
                "content_index": content_index,
                "audio_end_ms": audio_end_ms,
            }),
            Self::CumulativePlayback {
                turn_id,
                played_samples,
            } => json!({
                "type": "playback.ack",
                "turn_id": turn_id,
                "played_samples": played_samples,
            }),
        }
    }
}

/// Capabilities controlling which playback acknowledgement dialect [`PlaybackAckTracker`] emits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlaybackAckCapabilities {
    pub audio_output: bool,
    pub supports_playback_ack: bool,
    pub supports_truncate: bool,
    pub cumulative_ack: bool,
}

/// Stateful per-response tracker producing monotonic `playback.ack` and truncation frames from
/// hardware-confirmed [`PlaybackPosition`] snapshots.
#[derive(Debug, Default)]
pub struct PlaybackAckTracker {
    key: Option<PlaybackKey>,
    engine_turn_id: Option<String>,
    item: Option<(String, u64)>,
    item_start_samples: usize,
    submitted_samples: usize,
    reported_samples: usize,
    awaiting_cumulative_ack: bool,
}

impl PlaybackAckTracker {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_engine_turn(&mut self, turn_id: impl Into<String>) {
        self.engine_turn_id = Some(turn_id.into());
    }

    /// Records `samples` (`24 kHz`) received from the server for `item = Some((item_id, content_index))`.
    pub fn record_audio(&mut self, item: Option<(String, u64)>, samples: usize) {
        if self.item != item {
            self.item = item;
            self.item_start_samples = self.submitted_samples;
        }
        self.submitted_samples = self.submitted_samples.saturating_add(samples);
    }

    pub fn on_cumulative_ack_received(&mut self) {
        self.awaiting_cumulative_ack = false;
    }

    /// Evaluates `position` against `key` and `caps`, returning a wire [`PlaybackAckFrame`] when
    /// valid monotonic progress or barge-in truncation should be sent.
    pub fn build_report(
        &mut self,
        caps: PlaybackAckCapabilities,
        key: PlaybackKey,
        position: PlaybackPosition,
        interrupted: bool,
    ) -> Option<PlaybackAckFrame> {
        if self.key.is_some_and(|prior| prior != key) || !caps.audio_output {
            return None;
        }
        let samples = match position.precision {
            PlaybackPrecision::Confirmed if position.matches_key(key) => position.confirmed_samples,
            PlaybackPrecision::Estimated if position.matches_key(key) => position.confirmed_samples,
            _ => return None,
        };
        if samples > self.submitted_samples {
            return None;
        }

        let want_truncate = interrupted && caps.supports_truncate;
        if !want_truncate && !caps.cumulative_ack && !caps.supports_playback_ack {
            return None;
        }

        self.key = Some(key);

        if caps.supports_playback_ack {
            let rel_samples = samples.checked_sub(self.item_start_samples)?;
            let played_ms = rel_samples / PLAYBACK_SAMPLES_PER_MS;
            let prev_ms = self
                .reported_samples
                .saturating_sub(self.item_start_samples)
                / PLAYBACK_SAMPLES_PER_MS;
            if samples < self.reported_samples || (!want_truncate && played_ms <= prev_ms) {
                return None;
            }
            let response_id = self.engine_turn_id.clone()?;
            let (item_id, _) = self.item.as_ref()?;
            self.reported_samples = samples;
            return Some(PlaybackAckFrame::PlaybackAck {
                response_id,
                item_id: item_id.clone(),
                played_ms,
                committed_ms: played_ms,
                truncate: want_truncate,
            });
        }

        if want_truncate {
            let (item_id, content_index) = self.item.as_ref()?;
            let rel_samples = samples.checked_sub(self.item_start_samples)?;
            self.reported_samples = self.reported_samples.max(samples);
            return Some(PlaybackAckFrame::ConversationItemTruncate {
                item_id: item_id.clone(),
                content_index: *content_index,
                audio_end_ms: rel_samples / PLAYBACK_SAMPLES_PER_MS,
            });
        }

        if caps.cumulative_ack {
            if samples <= self.reported_samples || self.awaiting_cumulative_ack {
                return None;
            }
            let turn_id = self.engine_turn_id.clone()?;
            self.reported_samples = samples;
            self.awaiting_cumulative_ack = true;
            return Some(PlaybackAckFrame::CumulativePlayback {
                turn_id,
                played_samples: samples,
            });
        }

        None
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

// ============================================================================
// Provisional `-12 dB` Playback Ducking (300 ms Window)
// ============================================================================

/// Applies exact `-12 dB` provisional attenuation (`sample / 4` ≈ `-12.04 dB`, zero clipping)
/// in-place to a slice of PCM16 samples.
#[inline]
pub fn duck_playback_samples(samples: &mut [i16]) {
    for s in samples.iter_mut() {
        *s /= 4;
    }
}

/// Lock-free provisional `-12 dB` playback ducker triggered on tentative barge-in speech onset.
///
/// Attenuates outgoing playback samples for [`DUCK_WINDOW_NS`] (`300 ms`) without prematurely
/// flushing the device until speech is confirmed.
#[derive(Debug, Default)]
pub struct PlaybackDucker {
    duck_until_ns: AtomicU64,
}

impl PlaybackDucker {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            duck_until_ns: AtomicU64::new(0),
        }
    }

    /// Arms or extends the `-12 dB` provisional ducking window for `300 ms` from `now_ns`.
    pub fn duck_playback(&self, now_ns: u64) {
        let target = now_ns.saturating_add(DUCK_WINDOW_NS);
        self.duck_until_ns.fetch_max(target, Ordering::AcqRel);
    }

    /// Returns `true` while `now_ns` is inside the active 300 ms ducking window.
    #[must_use]
    pub fn is_ducked(&self, now_ns: u64) -> bool {
        now_ns < self.duck_until_ns.load(Ordering::Acquire)
    }

    /// Remaining nanoseconds in the active ducking window (`0` when unducked).
    #[must_use]
    pub fn remaining_ns(&self, now_ns: u64) -> u64 {
        self.duck_until_ns
            .load(Ordering::Acquire)
            .saturating_sub(now_ns)
    }

    /// Clears any active ducking window (e.g. after confirmed barge-in flush).
    pub fn clear(&self) {
        self.duck_until_ns.store(0, Ordering::Release);
    }

    /// Attenuates `samples` by `-12 dB` in-place iff `now_ns` falls within the ducking window.
    /// Returns `true` if attenuation was applied.
    pub fn apply_if_ducked(&self, now_ns: u64, samples: &mut [i16]) -> bool {
        if self.is_ducked(now_ns) {
            duck_playback_samples(samples);
            true
        } else {
            false
        }
    }
}

// ============================================================================
// Streaming SentenceSpeech, Tag Stripping & `has_tool_delta` Abort
// ============================================================================

const HIDDEN_TAG_NAMES: &[&str] = &[
    "think",
    "thinking",
    "thought",
    "reasoning",
    "analysis",
    "tool_call",
    "tool_calls",
    "function_call",
];

/// Inspects a raw provider stream JSON record BEFORE emitting any of its text to TTS.
///
/// Returns `true` if the record contains any tool-call delta, function-call fragment, or
/// terminal tool invocation across OpenAI Chat/Responses, Anthropic, and Gemini wire shapes.
#[must_use]
pub fn has_tool_delta(record: &Value) -> bool {
    match record {
        Value::Array(items) => items.iter().any(has_tool_delta),
        Value::Object(fields) => fields.iter().any(|(name, value)| match name.as_str() {
            "tool_calls" => !value.is_null() && value.as_array().is_none_or(|a| !a.is_empty()),
            "function_call" | "functionCall" => !value.is_null(),
            "type" => matches!(
                value.as_str(),
                Some(
                    "function_call"
                        | "tool_use"
                        | "input_json_delta"
                        | "response.function_call_arguments.delta"
                        | "response.function_call_arguments.done"
                )
            ),
            "choices" | "delta" | "message" | "content_block" | "item" | "response" | "output"
            | "candidates" | "content" | "parts" => has_tool_delta(value),
            _ => false,
        }),
        _ => false,
    }
}

/// Strips private reasoning and tool-markup blocks (`<think>`, `<thinking>`, `<thought>`,
/// `<reasoning>`, `<analysis>`, `<tool_call>`, `<tool_calls>`, `<function_call>`) from
/// streaming assistant text.
///
/// - Handles nested tags and case-insensitive tag names.
/// - Withholds any incomplete `<tag` tail lacking a closing `>` so a tag split across two
///   SSE chunks never leaks into synthesized speech.
/// - Preserves mathematical comparisons (`x < 5`, `a <= b`, `1 < 2`).
#[must_use]
pub fn strip_private_tags(mut text: &str) -> Cow<'_, str> {
    if !text.contains('<') {
        return Cow::Borrowed(text);
    }
    let mut visible = String::with_capacity(text.len());
    let mut hidden_stack: Vec<&str> = Vec::new();

    while let Some((before, after_lt)) = text.split_once('<') {
        if hidden_stack.is_empty() {
            visible.push_str(before);
        }
        if after_lt.starts_with(|c: char| c.is_whitespace() || c.is_ascii_digit() || c == '=') {
            if hidden_stack.is_empty() {
                visible.push('<');
            }
            text = after_lt;
            continue;
        }
        let Some((markup, rest)) = after_lt.split_once('>') else {
            // Incomplete `<tag` at end of streaming delta: withhold until `>` arrives.
            return Cow::Owned(visible);
        };
        let is_closing = markup.starts_with('/');
        let name = markup
            .trim_start_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or_default();
        if HIDDEN_TAG_NAMES
            .iter()
            .any(|tag| name.eq_ignore_ascii_case(tag))
        {
            if is_closing {
                if hidden_stack
                    .last()
                    .is_some_and(|open| open.eq_ignore_ascii_case(name))
                {
                    hidden_stack.pop();
                }
            } else if !markup.trim_end().ends_with('/') {
                hidden_stack.push(name);
            }
        } else if hidden_stack.is_empty() {
            visible.push('<');
            visible.push_str(markup);
            visible.push('>');
        }
        text = rest;
    }

    if hidden_stack.is_empty() {
        visible.push_str(text);
    }
    Cow::Owned(visible)
}

/// Converts assistant text into clean speakable text by stripping private `<think>`/`<tool_call>`
/// tags and unwrapping completed Markdown links (`[label](url)` -> `label`) and emphasis (`*`/`**`).
#[must_use]
pub fn speech_text(text: &str) -> Cow<'_, str> {
    let visible = strip_private_tags(text);
    if !visible.contains(['*', '[']) {
        return visible;
    }
    let mut plain = String::with_capacity(visible.len());
    let mut rest = visible.as_ref();
    while let Some(idx) = rest.find(['*', '[']) {
        plain.push_str(&rest[..idx]);
        rest = &rest[idx..];
        if let Some(after_bracket) = rest.strip_prefix('[') {
            let Some((label, after_mid)) = after_bracket.split_once("](") else {
                break;
            };
            let Some((_, tail)) = after_mid.split_once(')') else {
                break;
            };
            plain.push_str(label);
            rest = tail;
        } else {
            let marker = if rest.starts_with("**") { "**" } else { "*" };
            let Some((inner, tail)) = rest[marker.len()..].split_once(marker) else {
                break;
            };
            plain.push_str(inner);
            rest = tail;
        }
    }
    plain.push_str(rest);
    Cow::Owned(plain)
}

/// Extracts the next complete speakable sentence from `text`.
///
/// Refuses to speculate across unfinished markup/code (`<tag`, `` ` ``, `[`, `{`, `*`) or
/// inline decimals/identifiers (`3.14`, `foo.rs`). Emits any remaining non-whitespace tail once
/// `finished == true`.
#[must_use]
pub fn extract_next_sentence(text: &str, finished: bool) -> Option<&str> {
    for (idx, ch) in text.char_indices() {
        let end = idx + ch.len_utf8();
        match ch {
            '<' if text[end..].starts_with(|c: char| c.is_alphabetic() || c == '/') => {
                return None;
            }
            '`' | '[' | '{' | '*' => return None,
            '.' if text[end..].starts_with(char::is_alphanumeric) => continue,
            '.' | '!' | '?' | '。' | '！' | '？' => return Some(&text[..end]),
            _ => {}
        }
    }
    (finished && !text.trim().is_empty()).then_some(text)
}

/// Tracks cumulative `24 kHz` source sample offsets per synthesized sentence for exact barge-in
/// prefix settlement.
#[derive(Debug, Default)]
pub struct SentenceCursor {
    ends: Vec<(usize, String)>,
}

impl SentenceCursor {
    #[must_use]
    pub fn submitted_samples(&self) -> usize {
        self.ends.last().map_or(0, |(end, _)| *end)
    }

    pub fn push_sentence(&mut self, samples: usize, sentence: String) -> usize {
        let end = self.submitted_samples().saturating_add(samples);
        self.ends.push((end, sentence));
        end
    }

    /// Settles only the sentences whose cumulative sample end was confirmed played by hardware.
    ///
    /// Never interpolates or guesses partial words from unconfirmed text.
    #[must_use]
    pub fn settle(&self, key: PlaybackKey, position: Option<PlaybackPosition>) -> HeardPrefix {
        let mut pos = heard_prefix(key, self.submitted_samples(), position);
        let limit = pos.confirmed_for(key);
        let mut text = String::new();
        pos.confirmed_samples = 0;
        if let Some(limit) = limit {
            for (end, sentence) in &self.ends {
                if *end > limit {
                    break;
                }
                pos.confirmed_samples = *end;
                text.push_str(sentence);
            }
        }
        HeardPrefix {
            position: pos,
            text: text.trim().to_owned(),
        }
    }
}

/// Async sentence TTS backend plugged into [`SentenceSpeech`] (e.g. `KittenTtsEngine` or mock).
pub trait SentenceSynthesizer: Send + Sync {
    /// Synthesizes `sentence` into mono `24 kHz` PCM16 samples.
    fn synthesize_24k<'a>(
        &'a self,
        sentence: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<i16>, VoiceError>> + Send + 'a>>;
}

/// Keyed playback output sink plugged into [`SentenceSpeech`].
pub trait PlaybackSink: Send + Sync {
    fn playback_precision(&self) -> PlaybackPrecision;

    fn play_keyed_24k<'a>(
        &'a self,
        key: PlaybackKey,
        pcm_24k: Vec<i16>,
    ) -> Pin<Box<dyn Future<Output = Result<(), VoiceError>> + Send + 'a>>;

    fn snapshot_playback(&self, key: PlaybackKey) -> Option<PlaybackPosition>;

    fn duck_playback(&self);

    fn mark_interrupted(&self, heard: PlaybackPosition);

    fn flush_playback<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = Result<(), VoiceError>> + Send + 'a>>;
}

/// Streaming sentence-by-sentence TTS controller with `<think>`/`<tool_call>` stripping,
/// instant abort on [`has_tool_delta`], and pre-flush [`HeardPrefix`] settlement.
pub struct SentenceSpeech {
    synth: Arc<dyn SentenceSynthesizer>,
    sink: Arc<dyn PlaybackSink>,
    key: PlaybackKey,
    cursor: Arc<Mutex<SentenceCursor>>,
    consumed_bytes: usize,
    closed: bool,
    tool_aborted: bool,
    next_tx: Option<mpsc::Sender<String>>,
    worker: Option<JoinHandle<Result<(), VoiceError>>>,
    worker_abort: Option<tokio::task::AbortHandle>,
    settled: Option<HeardPrefix>,
}

impl SentenceSpeech {
    #[must_use]
    pub fn new(
        synth: Arc<dyn SentenceSynthesizer>,
        sink: Arc<dyn PlaybackSink>,
        key: PlaybackKey,
    ) -> Self {
        Self {
            synth,
            sink,
            key,
            cursor: Arc::new(Mutex::new(SentenceCursor::default())),
            consumed_bytes: 0,
            closed: false,
            tool_aborted: false,
            next_tx: None,
            worker: None,
            worker_abort: None,
            settled: None,
        }
    }

    #[must_use]
    pub const fn key(&self) -> PlaybackKey {
        self.key
    }

    #[must_use]
    pub const fn is_tool_aborted(&self) -> bool {
        self.tool_aborted
    }

    #[must_use]
    pub const fn is_closed(&self) -> bool {
        self.closed
    }

    fn spawn_worker(&mut self, first_sentence: String) {
        let (tx, mut rx) = mpsc::channel::<String>(1);
        self.next_tx = Some(tx);
        let synth = Arc::clone(&self.synth);
        let sink = Arc::clone(&self.sink);
        let key = self.key;
        let cursor = Arc::clone(&self.cursor);
        let handle = tokio::spawn(async move {
            let mut sentence = first_sentence;
            loop {
                let pcm = synth.synthesize_24k(sentence.trim()).await?;
                if pcm.is_empty() {
                    return Err(VoiceError::Bridge(
                        "TTS synthesizer returned zero samples for sentence".into(),
                    ));
                }
                let count = pcm.len();
                sink.play_keyed_24k(key, pcm).await?;
                {
                    let mut guard = cursor
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    guard.push_sentence(count, sentence);
                }
                let Some(next) = rx.recv().await else {
                    return Ok(());
                };
                sentence = next;
            }
        });
        self.worker_abort = Some(handle.abort_handle());
        self.worker = Some(handle);
    }

    /// Inspects a raw provider stream JSON record; if [`has_tool_delta`] is `true`, immediately
    /// aborts synthesis synchronously and returns `true` so no further speech is queued.
    pub fn on_stream_record(&mut self, record: &Value) -> bool {
        if has_tool_delta(record) {
            self.tool_aborted = true;
            self.abort_now();
            return true;
        }
        false
    }

    /// Feeds the cumulative raw assistant text after each accepted text delta.
    ///
    /// Strips `<think>`/`<tool_call>` markup and never blocks on synthesis: if the single
    /// waiting sentence slot is occupied, the remainder stays buffered until the next delta.
    pub fn on_visible_text(&mut self, cumulative_text: &str) {
        if self.closed || self.tool_aborted {
            return;
        }
        if self.next_tx.as_ref().is_some_and(|tx| tx.capacity() == 0) {
            return;
        }
        let clean = speech_text(cumulative_text);
        while let Some(part) = clean
            .get(self.consumed_bytes..)
            .and_then(|rest| extract_next_sentence(rest, false))
        {
            if let Some(tx) = &self.next_tx {
                let Ok(permit) = tx.try_reserve() else {
                    break;
                };
                permit.send(part.to_owned());
            } else {
                self.spawn_worker(part.to_owned());
            }
            self.consumed_bytes += part.len();
        }
    }

    /// Flushes any remaining final sentence after stream completion and waits for synthesis to finish.
    pub async fn finish(&mut self, cumulative_text: &str) -> Result<HeardPrefix, VoiceError> {
        if !self.closed && !self.tool_aborted {
            self.closed = true;
            let clean = speech_text(cumulative_text);
            while let Some(part) = clean
                .get(self.consumed_bytes..)
                .and_then(|rest| extract_next_sentence(rest, true))
            {
                if let Some(tx) = &self.next_tx {
                    let Ok(permit) = tx.reserve().await else {
                        break;
                    };
                    permit.send(part.to_owned());
                } else {
                    self.spawn_worker(part.to_owned());
                }
                self.consumed_bytes += part.len();
            }
            self.next_tx = None;
            if let Some(worker) = self.worker.take() {
                self.worker_abort = None;
                worker
                    .await
                    .map_err(|_| VoiceError::Bridge("SentenceSpeech worker cancelled".into()))??;
            }
        }
        Ok(self.confirmed_prefix())
    }

    /// Synchronously cancels active synthesis without awaiting TTS or device flush.
    pub fn abort_now(&mut self) {
        self.closed = true;
        self.next_tx = None;
        if let Some(abort) = self.worker_abort.take() {
            abort.abort();
        }
        if let Some(worker) = self.worker.take() {
            worker.abort();
        }
    }

    /// Synchronously cancels synthesis, settles the pre-flush [`HeardPrefix`], and marks the sink
    /// interrupted without awaiting device flush.
    pub fn abort_and_settle(&mut self) -> HeardPrefix {
        if let Some(heard) = &self.settled {
            return heard.clone();
        }
        self.abort_now();
        let heard = self.confirmed_prefix();
        self.settled = Some(heard.clone());
        if self.consumed_bytes > 0 {
            self.sink.mark_interrupted(heard.position);
        }
        heard
    }

    /// Aborts speech on a late tool delta, settles the pre-flush [`HeardPrefix`], and flushes playback.
    pub async fn on_late_tool_delta(&mut self) -> Result<HeardPrefix, VoiceError> {
        self.tool_aborted = true;
        self.interrupt().await
    }

    /// Stops synthesis, waits for the worker task to exit so no producer can race behind flush,
    /// snapshots the pre-flush [`HeardPrefix`], marks interrupted, and flushes playback.
    pub async fn interrupt(&mut self) -> Result<HeardPrefix, VoiceError> {
        if let Some(heard) = &self.settled {
            return Ok(heard.clone());
        }
        self.closed = true;
        self.next_tx = None;
        if let Some(abort) = self.worker_abort.take() {
            abort.abort();
        }
        if let Some(worker) = self.worker.take() {
            worker.abort();
            let _ = worker.await;
        }
        let heard = self.confirmed_prefix();
        self.settled = Some(heard.clone());
        if self.consumed_bytes > 0 {
            self.sink.mark_interrupted(heard.position);
            self.sink.flush_playback().await?;
        }
        Ok(heard)
    }

    /// Returns the settled [`HeardPrefix`] or snapshots the current hardware cursor.
    #[must_use]
    pub fn confirmed_prefix(&self) -> HeardPrefix {
        if let Some(heard) = &self.settled {
            return heard.clone();
        }
        let snapshot = self.sink.snapshot_playback(self.key);
        self.cursor
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .settle(self.key, snapshot)
    }
}

impl Drop for SentenceSpeech {
    fn drop(&mut self) {
        self.abort_now();
    }
}

// ============================================================================
// Continuous-Phase FractionalAudioCodec (`Pcm16Le` / `PcmF32Le`)
// ============================================================================

/// Wire PCM sample encoding negotiated with realtime audio peers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PcmWireEncoding {
    Pcm16Le,
    PcmF32Le,
}

/// Validated mono PCM wire format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PcmWireFormat {
    pub encoding: PcmWireEncoding,
    pub sample_rate_hz: u32,
    pub channels: u16,
}

impl PcmWireFormat {
    pub const PCM16_16K_MONO: Self = Self {
        encoding: PcmWireEncoding::Pcm16Le,
        sample_rate_hz: 16_000,
        channels: 1,
    };

    pub const PCM16_24K_MONO: Self = Self {
        encoding: PcmWireEncoding::Pcm16Le,
        sample_rate_hz: 24_000,
        channels: 1,
    };

    pub const PCM_F32_22050_MONO: Self = Self {
        encoding: PcmWireEncoding::PcmF32Le,
        sample_rate_hz: 22_050,
        channels: 1,
    };

    /// Parses a realtime session JSON format object (`type`/`encoding`, `rate`/`sample_rate_hz`, `channels`).
    pub fn from_wire_json(value: &Value) -> Result<Self, VoiceError> {
        let encoding = match value
            .get("type")
            .and_then(Value::as_str)
            .or_else(|| value.get("encoding").and_then(Value::as_str))
        {
            Some("audio/pcm" | "pcm16" | "pcm16_le" | "pcm_s16le") => PcmWireEncoding::Pcm16Le,
            Some("pcm_f32le" | "pcm_f32_le" | "f32") => PcmWireEncoding::PcmF32Le,
            _ => {
                return Err(VoiceError::Packetizer(
                    "Unsupported realtime PCM encoding".into(),
                ));
            }
        };
        let rate = value
            .get("rate")
            .or_else(|| value.get("sample_rate_hz"))
            .and_then(Value::as_u64)
            .and_then(|r| u32::try_from(r).ok())
            .ok_or_else(|| VoiceError::Packetizer("Missing realtime PCM sample rate".into()))?;
        if !matches!(rate, 16_000 | 22_050 | 24_000) {
            return Err(VoiceError::Packetizer(format!(
                "Unsupported realtime PCM sample rate: {rate}"
            )));
        }
        if value
            .get("channels")
            .is_some_and(|ch| ch.as_u64() != Some(1))
        {
            return Err(VoiceError::Packetizer(
                "Realtime PCM audio must be mono (channels=1)".into(),
            ));
        }
        Ok(Self {
            encoding,
            sample_rate_hz: rate,
            channels: 1,
        })
    }
}

/// Area-averaging integer-tick fractional resampler preserving exact sample cadence across
/// arbitrary packet boundaries (e.g. `16 kHz <-> 22.05 kHz <-> 24 kHz`).
#[derive(Debug, Clone)]
pub struct FractionalResampler {
    input_hz: u32,
    output_hz: u32,
    remaining: u32,
    sum: f64,
}

impl FractionalResampler {
    pub fn new(input_hz: u32, output_hz: u32) -> Result<Self, VoiceError> {
        if input_hz == 0 || output_hz == 0 {
            return Err(VoiceError::Packetizer(
                "Resampler sample rates must be non-zero".into(),
            ));
        }
        Ok(Self {
            input_hz,
            output_hz,
            remaining: input_hz,
            sum: 0.0,
        })
    }

    /// Pushes one sample into the continuous phase accumulator and invokes `emit` for each
    /// completed output sample.
    #[inline]
    pub fn push(&mut self, value: f32, mut emit: impl FnMut(f32)) {
        let mut ticks = self.output_hz;
        while ticks > 0 {
            let step = self.remaining.min(ticks);
            self.sum += f64::from(value) * f64::from(step);
            self.remaining -= step;
            ticks -= step;
            if self.remaining == 0 {
                emit((self.sum / f64::from(self.input_hz)) as f32);
                self.sum = 0.0;
                self.remaining = self.input_hz;
            }
        }
    }

    pub fn reset(&mut self) {
        self.remaining = self.input_hz;
        self.sum = 0.0;
    }
}

/// Phase-continuous bidirectional audio codec translating between SkyStrike's internal
/// `16 kHz` capture / `24 kHz` playback mono PCM16 and negotiated peer wire formats
/// (`Pcm16Le` or `PcmF32Le` at `16_000`, `22_050`, or `24_000` Hz).
#[derive(Debug, Clone)]
pub struct FractionalAudioCodec {
    input: PcmWireFormat,
    output: PcmWireFormat,
    capture: FractionalResampler,
    playback: FractionalResampler,
}

impl FractionalAudioCodec {
    pub fn new(input: PcmWireFormat, output: PcmWireFormat) -> Result<Self, VoiceError> {
        if input.channels != 1 || output.channels != 1 {
            return Err(VoiceError::Packetizer(
                "FractionalAudioCodec requires mono formats".into(),
            ));
        }
        Ok(Self {
            input,
            output,
            capture: FractionalResampler::new(CAPTURE_RATE_HZ, input.sample_rate_hz)?,
            playback: FractionalResampler::new(output.sample_rate_hz, PLAYBACK_RATE_HZ)?,
        })
    }

    #[must_use]
    pub const fn input_format(&self) -> PcmWireFormat {
        self.input
    }

    #[must_use]
    pub const fn output_format(&self) -> PcmWireFormat {
        self.output
    }

    /// Encodes `16 kHz` mono PCM16 microphone samples into raw wire bytes matching `input_format`.
    pub fn encode_capture_bytes(&mut self, pcm_16k: &[i16]) -> Vec<u8> {
        if self.input == PcmWireFormat::PCM16_16K_MONO {
            let mut bytes = Vec::with_capacity(pcm_16k.len() * 2);
            for &s in pcm_16k {
                bytes.extend_from_slice(&s.to_le_bytes());
            }
            return bytes;
        }
        let sample_bytes = match self.input.encoding {
            PcmWireEncoding::Pcm16Le => 2,
            PcmWireEncoding::PcmF32Le => 4,
        };
        let approx_out = (pcm_16k.len() as u64 * u64::from(self.input.sample_rate_hz)
            / u64::from(CAPTURE_RATE_HZ)
            + 2) as usize;
        let mut bytes = Vec::with_capacity(approx_out * sample_bytes);
        for &sample in pcm_16k {
            self.capture
                .push(f32::from(sample), |out| match self.input.encoding {
                    PcmWireEncoding::Pcm16Le => {
                        let clamped =
                            out.round().clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
                        bytes.extend_from_slice(&clamped.to_le_bytes());
                    }
                    PcmWireEncoding::PcmF32Le => {
                        let normalized = (out / 32768.0).clamp(-1.0, 1.0);
                        bytes.extend_from_slice(&normalized.to_le_bytes());
                    }
                });
        }
        bytes
    }

    /// Encodes `16 kHz` mono PCM16 microphone samples into Base64 wire payload.
    pub fn encode_capture_base64(&mut self, pcm_16k: &[i16]) -> String {
        BASE64_STANDARD.encode(self.encode_capture_bytes(pcm_16k))
    }

    /// Decodes raw peer audio bytes (matching `output_format`) into `24 kHz` mono PCM16 playback samples.
    pub fn decode_playback_bytes(&mut self, bytes: &[u8]) -> Result<Vec<i16>, VoiceError> {
        if self.output == PcmWireFormat::PCM16_24K_MONO {
            let (chunks, rem) = bytes.as_chunks::<2>();
            if !rem.is_empty() {
                return Err(VoiceError::Packetizer(
                    "Truncated PCM16LE audio payload (odd byte count)".into(),
                ));
            }
            return Ok(chunks.iter().map(|&c| i16::from_le_bytes(c)).collect());
        }

        let mut out = Vec::new();
        match self.output.encoding {
            PcmWireEncoding::Pcm16Le => {
                let (chunks, rem) = bytes.as_chunks::<2>();
                if !rem.is_empty() {
                    return Err(VoiceError::Packetizer(
                        "Truncated PCM16LE audio payload (odd byte count)".into(),
                    ));
                }
                for &chunk in chunks {
                    let s = f32::from(i16::from_le_bytes(chunk));
                    self.playback.push(s, |val| {
                        out.push(val.round().clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16);
                    });
                }
            }
            PcmWireEncoding::PcmF32Le => {
                let (chunks, rem) = bytes.as_chunks::<4>();
                if !rem.is_empty() {
                    return Err(VoiceError::Packetizer(
                        "Truncated PCMF32LE audio payload (not 4-byte aligned)".into(),
                    ));
                }
                for &chunk in chunks {
                    let f = f32::from_le_bytes(chunk);
                    if !f.is_finite() {
                        return Err(VoiceError::Packetizer(
                            "Non-finite float sample in PCMF32LE audio payload".into(),
                        ));
                    }
                    self.playback.push(f * 32768.0, |val| {
                        out.push(val.round().clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16);
                    });
                }
            }
        }
        Ok(out)
    }

    /// Decodes a Base64 peer audio delta (optionally validating `declared_rate_hz`) into `24 kHz` PCM16.
    pub fn decode_playback_base64(
        &mut self,
        b64: &str,
        declared_rate_hz: Option<u32>,
    ) -> Result<Vec<i16>, VoiceError> {
        if let Some(rate) = declared_rate_hz
            && rate != self.output.sample_rate_hz
        {
            return Err(VoiceError::Packetizer(format!(
                "Audio delta rate mismatch: expected {}, got {rate}",
                self.output.sample_rate_hz
            )));
        }
        let raw = BASE64_STANDARD
            .decode(b64.trim())
            .map_err(|e| VoiceError::Packetizer(format!("Invalid Base64 audio delta: {e}")))?;
        self.decode_playback_bytes(&raw)
    }

    /// Resets both capture and playback fractional phase accumulators (e.g. on socket reconnect).
    pub fn reset(&mut self) {
        self.capture.reset();
        self.playback.reset();
    }
}

// ============================================================================
// Epoch-Guarded CaptureGate
// ============================================================================

/// Default maximum age (`1.5 s`) of a capture gate open hint before failing closed.
pub const CAPTURE_GATE_MAX_AGE: Duration = Duration::from_millis(1_500);
/// Default renewal cadence (`500 ms`) while capture remains open.
pub const CAPTURE_GATE_RENEWAL: Duration = Duration::from_millis(500);
/// Default maximum coalesced sample backlog (`10 s` @ `16 kHz`) before failing closed on overflow.
pub const CAPTURE_GATE_MAX_PENDING_SAMPLES: usize = (CAPTURE_RATE_HZ as usize) * 10;

/// Current state of a [`CaptureGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureGateState {
    Closed,
    Open,
    Stale,
    Revoked,
}

/// Time-stamped hint opening or closing a [`CaptureGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaptureGateHint {
    pub open: bool,
    pub received_at: Option<Instant>,
    pub max_age: Duration,
}

impl Default for CaptureGateHint {
    fn default() -> Self {
        Self::closed()
    }
}

impl CaptureGateHint {
    #[must_use]
    pub const fn closed() -> Self {
        Self {
            open: false,
            received_at: None,
            max_age: CAPTURE_GATE_MAX_AGE,
        }
    }

    #[must_use]
    pub const fn open_at(now: Instant) -> Self {
        Self {
            open: true,
            received_at: Some(now),
            max_age: CAPTURE_GATE_MAX_AGE,
        }
    }

    #[must_use]
    pub const fn with_max_age(mut self, max_age: Duration) -> Self {
        self.max_age = max_age;
        self
    }

    #[must_use]
    pub fn state(&self, now: Instant) -> CaptureGateState {
        if !self.open {
            return CaptureGateState::Closed;
        }
        let Some(ts) = self.received_at else {
            return CaptureGateState::Closed;
        };
        if now.saturating_duration_since(ts) >= self.max_age {
            CaptureGateState::Stale
        } else {
            CaptureGateState::Open
        }
    }
}

/// Outcome of submitting a microphone frame through [`CaptureGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateDecision {
    /// Admit the samples under `epoch`.
    Admit { epoch: u64 },
    /// Gate is closed, stale, or revoked — drop samples and clear any pending queue.
    DropClosed,
    /// Frame was stamped for a prior epoch before a close/reopen cycle — drop without splicing.
    DropStaleEpoch,
    /// Pending queue overflowed — fail closed rather than splicing across a speech gap.
    OverflowFailClosed,
}

/// Epoch-guarded microphone forwarding gate preventing stale, closed, or cross-gap audio
/// from splicing into an active utterance.
#[derive(Debug)]
pub struct CaptureGate {
    hint: CaptureGateHint,
    epoch: u64,
    revoked: bool,
    overflowed: bool,
    max_pending_samples: usize,
    pending_epoch: u64,
    pending: Vec<i16>,
}

impl Default for CaptureGate {
    fn default() -> Self {
        Self::new(CAPTURE_GATE_MAX_PENDING_SAMPLES)
    }
}

impl CaptureGate {
    #[must_use]
    pub fn new(max_pending_samples: usize) -> Self {
        Self {
            hint: CaptureGateHint::closed(),
            epoch: 0,
            revoked: false,
            overflowed: false,
            max_pending_samples: max_pending_samples.max(1),
            pending_epoch: 0,
            pending: Vec::new(),
        }
    }

    /// Updates gate state from `hint` at monotonic instant `now`.
    ///
    /// - Closing clears any pending audio immediately.
    /// - Uninterrupted renewals preserve the current `epoch` and pending samples.
    /// - Reopening after a closed or stale period increments `epoch` so no queued stale packet
    ///   can ever be forwarded under the new open epoch.
    pub fn update(&mut self, hint: CaptureGateHint, now: Instant) {
        if self.revoked {
            return;
        }
        if hint.state(now) != CaptureGateState::Open {
            self.hint = CaptureGateHint::closed();
            self.pending.clear();
            return;
        }
        if self.hint.state(now) != CaptureGateState::Open {
            self.epoch = self.epoch.saturating_add(1);
            self.pending.clear();
            self.overflowed = false;
        }
        self.hint = hint;
    }

    /// Permanently revokes this gate (e.g. when a new microphone stream supersedes the old one).
    pub fn revoke(&mut self) {
        self.revoked = true;
        self.hint = CaptureGateHint::closed();
        self.epoch = self.epoch.saturating_add(1);
        self.pending.clear();
    }

    #[must_use]
    pub fn state(&self, now: Instant) -> CaptureGateState {
        if self.revoked {
            CaptureGateState::Revoked
        } else {
            self.hint.state(now)
        }
    }

    /// Returns the active open epoch if currently open and unrevoked, else `None`.
    #[must_use]
    pub fn open_epoch(&self, now: Instant) -> Option<u64> {
        (self.state(now) == CaptureGateState::Open).then_some(self.epoch)
    }

    /// Evaluates whether a frame tagged with `frame_epoch` may be forwarded at `now`.
    #[must_use]
    pub fn verify_epoch(&self, frame_epoch: u64, now: Instant) -> GateDecision {
        match self.open_epoch(now) {
            None => GateDecision::DropClosed,
            Some(current) if current == frame_epoch => GateDecision::Admit { epoch: current },
            Some(_) => GateDecision::DropStaleEpoch,
        }
    }

    /// Buffers an incoming microphone packet under the active epoch, failing closed on backlog overflow.
    pub fn push_capture(&mut self, samples: &[i16], now: Instant) -> GateDecision {
        let Some(current) = self.open_epoch(now) else {
            self.pending.clear();
            return GateDecision::DropClosed;
        };
        if self.pending_epoch != current {
            self.pending.clear();
            self.pending_epoch = current;
            self.overflowed = false;
        }
        if self.overflowed
            || self.pending.len().saturating_add(samples.len()) > self.max_pending_samples
        {
            self.overflowed = true;
            return GateDecision::OverflowFailClosed;
        }
        self.pending.extend_from_slice(samples);
        GateDecision::Admit { epoch: current }
    }

    /// Drains buffered audio only if its epoch still matches the currently open gate epoch.
    pub fn take_ready(&mut self, now: Instant) -> Option<(u64, Vec<i16>)> {
        if self.pending.is_empty() || self.overflowed {
            return None;
        }
        if self.open_epoch(now) != Some(self.pending_epoch) {
            self.pending.clear();
            return None;
        }
        Some((self.pending_epoch, std::mem::take(&mut self.pending)))
    }
}

// ============================================================================
// Cross-Chunk RemotePcmStreamValidator
// ============================================================================

/// Known audio container magic headers rejected when raw `s16le` PCM was requested.
const CONTAINER_MAGIC_SIGNATURES: &[&[u8]] = &[
    b"RIFF",
    b"RIFX",
    b"RF64",
    b"BW64",
    b"WAVE",
    b"FORM",
    b"OggS",
    b"fLaC",
    b"ID3",
    b"caff",
    b".snd",
    b"\x1a\x45\xdf\xa3",
];

/// Validates remote HTTP raw-PCM responses both at header time and incrementally across
/// arbitrary chunk boundaries so misconfigured servers returning WAV/MP3/OGG/FLAC containers
/// are rejected before a single corrupted sample hits the speaker.
#[derive(Debug, Clone)]
pub struct RemotePcmStreamValidator {
    max_bytes: usize,
    total_bytes: usize,
    header_checked: bool,
    pending: Vec<u8>,
}

impl Default for RemotePcmStreamValidator {
    fn default() -> Self {
        Self::new(MAX_REMOTE_PCM_BYTES)
    }
}

impl RemotePcmStreamValidator {
    #[must_use]
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            total_bytes: 0,
            header_checked: false,
            pending: Vec::with_capacity(REMOTE_PCM_PACKET_SAMPLES * 2),
        }
    }

    /// Validates HTTP headers for raw `24 kHz` mono `s16le` PCM delivery.
    ///
    /// - Requires a single `Content-Type` (`audio/pcm` or `application/octet-stream`).
    /// - Rejects `Content-Encoding` (compressed streams are not raw PCM).
    /// - Requires rate `24000` (from either `configured_rate` or `rate=24000` header param)
    ///   and rejects contradicting `rate`, `channels != 1`, `format != s16le`, or unknown params.
    /// - Rejects oversized or odd `Content-Length`.
    pub fn validate_headers(
        headers: &HeaderMap,
        configured_rate: Option<u32>,
        content_length: Option<u64>,
        max_bytes: usize,
    ) -> Result<(), VoiceError> {
        if let Some(len) = content_length
            && (len > max_bytes as u64 || !len.is_multiple_of(2))
        {
            return Err(invalid_pcm_error(
                "Invalid Content-Length for 24 kHz mono s16le PCM",
            ));
        }
        if headers.contains_key(CONTENT_ENCODING) {
            return Err(invalid_pcm_error(
                "Unexpected Content-Encoding on raw PCM stream",
            ));
        }
        let mut types = headers.get_all(CONTENT_TYPE).iter();
        let Some(mime) = types.next().and_then(|v| v.to_str().ok()) else {
            return Err(invalid_pcm_error("Missing Content-Type on raw PCM stream"));
        };
        if types.next().is_some() {
            return Err(invalid_pcm_error(
                "Multiple Content-Type headers on raw PCM stream",
            ));
        }

        let mut parts = mime.split(';');
        let media_type = parts.next().unwrap_or_default().trim();
        if !media_type.eq_ignore_ascii_case("audio/pcm")
            && !media_type.eq_ignore_ascii_case("application/octet-stream")
        {
            return Err(invalid_pcm_error(format!(
                "Unsupported PCM Content-Type: {media_type}"
            )));
        }

        let mut rate = configured_rate;
        for raw_param in parts {
            let param = raw_param.trim();
            if param.is_empty() {
                continue;
            }
            let Some((key, value)) = param.split_once('=') else {
                return Err(invalid_pcm_error("Malformed Content-Type parameter"));
            };
            let key = key.trim();
            let value = value.trim();
            if key.eq_ignore_ascii_case("rate") {
                if value.parse::<u32>() == Ok(PLAYBACK_RATE_HZ) {
                    rate = Some(PLAYBACK_RATE_HZ);
                } else {
                    return Err(invalid_pcm_error(format!(
                        "Expected rate={PLAYBACK_RATE_HZ}, got {value}"
                    )));
                }
            } else if key.eq_ignore_ascii_case("channels") {
                if value != "1" {
                    return Err(invalid_pcm_error(format!(
                        "Expected channels=1, got {value}"
                    )));
                }
            } else if key.eq_ignore_ascii_case("format") {
                if !value.eq_ignore_ascii_case("s16le") {
                    return Err(invalid_pcm_error(format!(
                        "Expected format=s16le, got {value}"
                    )));
                }
            } else {
                return Err(invalid_pcm_error(format!(
                    "Unknown PCM Content-Type parameter: {key}"
                )));
            }
        }

        if rate != Some(PLAYBACK_RATE_HZ) {
            return Err(invalid_pcm_error(
                "Missing explicit 24 kHz rate confirmation for raw PCM stream",
            ));
        }
        Ok(())
    }

    /// Feeds the next HTTP body chunk, sniffing audio container magic even across 1-byte chunk
    /// splits and returning verified `i16` PCM samples as soon as leading bytes are cleared.
    pub fn push_chunk(&mut self, chunk: &[u8]) -> Result<Vec<i16>, VoiceError> {
        if chunk.len() > self.max_bytes.saturating_sub(self.total_bytes) {
            return Err(invalid_pcm_error("PCM stream exceeded maximum byte limit"));
        }
        self.total_bytes += chunk.len();
        self.pending.extend_from_slice(chunk);

        if !self.header_checked {
            if CONTAINER_MAGIC_SIGNATURES
                .iter()
                .any(|sig| self.pending.starts_with(sig))
            {
                return Err(invalid_pcm_error(
                    "Detected encoded audio container header where raw PCM16LE was expected",
                ));
            }
            if CONTAINER_MAGIC_SIGNATURES
                .iter()
                .any(|sig| sig.starts_with(&self.pending))
            {
                // Still a prefix of a known container magic header; hold bytes until disambiguated.
                return Ok(Vec::new());
            }
            self.header_checked = true;
        }

        let complete_samples = self.pending.len() / 2;
        if complete_samples == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(complete_samples);
        let consume = complete_samples * 2;
        for pair in self.pending[..consume].as_chunks::<2>().0 {
            out.push(i16::from_le_bytes(*pair));
        }
        self.pending.drain(..consume);
        Ok(out)
    }

    /// Finalizes the stream on EOF, rejecting empty or odd-byte streams and flushing any
    /// legitimately short (e.g. 2-byte) payload that shared a prefix with a 4-byte magic header.
    pub fn finish(mut self) -> Result<Vec<i16>, VoiceError> {
        if self.total_bytes == 0 || !self.total_bytes.is_multiple_of(2) {
            return Err(invalid_pcm_error(
                "Raw PCM stream was empty or ended with a truncated half-sample",
            ));
        }
        if !self.header_checked
            && CONTAINER_MAGIC_SIGNATURES
                .iter()
                .any(|sig| self.pending.starts_with(sig))
        {
            return Err(invalid_pcm_error(
                "Detected encoded audio container header where raw PCM16LE was expected",
            ));
        }
        let mut out = Vec::with_capacity(self.pending.len() / 2);
        for pair in self.pending.as_chunks::<2>().0 {
            out.push(i16::from_le_bytes(*pair));
        }
        self.pending.clear();
        Ok(out)
    }

    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }
}

fn invalid_pcm_error(reason: impl Into<String>) -> VoiceError {
    VoiceError::Packetizer(reason.into())
}

// ============================================================================
// Deterministic Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use reqwest::header::HeaderValue;
    use tokio::sync::Notify;

    #[test]
    fn heard_prefix_enforces_key_precision_and_submitted_clamp() {
        let key = PlaybackKey::new(3, 7);
        let wrong_epoch = PlaybackPosition::confirmed(PlaybackKey::new(2, 7), 1200);
        let wrong_output = PlaybackPosition::confirmed(PlaybackKey::new(3, 8), 1200);
        let unknown = PlaybackPosition::new(3, 7, 1200, PlaybackPrecision::Unknown);

        for pos in [wrong_epoch, wrong_output, unknown] {
            let settled = heard_prefix(key, 2400, Some(pos));
            assert_eq!(settled.precision, PlaybackPrecision::Unknown);
            assert_eq!(settled.confirmed_samples, 0);
        }

        let overshoot = PlaybackPosition::confirmed(key, 5000);
        let clamped = heard_prefix(key, 2400, Some(overshoot));
        assert_eq!(clamped.confirmed_samples, 2400);
        assert_eq!(clamped.precision, PlaybackPrecision::Confirmed);
        assert_eq!(clamped.played_ms(PLAYBACK_RATE_HZ), 100);
    }

    #[test]
    fn playback_cursor_tracker_isolates_epochs_and_preserves_pre_flush_snapshot() {
        let tracker = PlaybackCursorTracker::new(PlaybackPrecision::Confirmed);
        let key1 = PlaybackKey::new(1, 10);
        let key2 = PlaybackKey::new(2, 10);

        let c1 = tracker.counter_for(key1);
        c1.fetch_add(1_440, Ordering::Release); // 60 ms @ 24 kHz

        let snap = tracker.snapshot_pre_flush(key1).unwrap();
        assert_eq!(snap.confirmed_samples, 1_440);
        assert_eq!(snap.key(), key1);

        // Flushing clears active cursor, but raw_position() still reports pre-flush snapshot.
        let generation = tracker.flush();
        assert_eq!(generation, 1);
        assert!(tracker.current_position().is_none());
        assert_eq!(tracker.raw_position(), Some(snap));

        // New epoch gets an isolated counter; late writes to old c1 do not touch key2.
        let c2 = tracker.counter_for(key2);
        c1.fetch_add(960, Ordering::Release);
        assert_eq!(c2.load(Ordering::Acquire), 0);
        assert_eq!(tracker.current_position().unwrap().confirmed_samples, 0);
        assert_eq!(tracker.current_position().unwrap().key(), key2);
    }

    #[test]
    fn playback_ack_tracker_emits_monotonic_acks_and_truncation_frames() {
        let key = PlaybackKey::new(4, 9);
        let caps = PlaybackAckCapabilities {
            audio_output: true,
            supports_playback_ack: true,
            supports_truncate: true,
            cumulative_ack: true,
        };
        let mut ack = PlaybackAckTracker::new();
        ack.set_engine_turn("resp-42");
        ack.record_audio(Some(("item-1".into(), 0)), 4_800); // 200 ms

        // Rejects unknown precision and out-of-range sample counts.
        assert!(
            ack.build_report(caps, key, PlaybackPosition::unknown(key), true)
                .is_none()
        );
        assert!(
            ack.build_report(caps, key, PlaybackPosition::confirmed(key, 5_000), true)
                .is_none()
        );

        // Normal monotonic progress emits non-truncating playback.ack.
        let f1 = ack
            .build_report(caps, key, PlaybackPosition::confirmed(key, 2_400), false)
            .unwrap();
        assert_eq!(
            f1.to_wire_json(),
            json!({
                "type": "playback.ack",
                "response_id": "resp-42",
                "item_id": "item-1",
                "played_ms": 100,
                "committed_ms": 100,
                "truncate": false,
            })
        );
        // Same ms non-interrupt is deduplicated.
        assert!(
            ack.build_report(caps, key, PlaybackPosition::confirmed(key, 2_410), false)
                .is_none()
        );
        // Barge-in interruption at same/higher offset emits truncate=true.
        let f2 = ack
            .build_report(caps, key, PlaybackPosition::confirmed(key, 2_410), true)
            .unwrap();
        assert_eq!(f2.to_wire_json()["truncate"], json!(true));
        assert_eq!(f2.to_wire_json()["played_ms"], json!(100));

        // OpenAI Realtime truncate dialect when supports_playback_ack is false.
        let openai_caps = PlaybackAckCapabilities {
            audio_output: true,
            supports_playback_ack: false,
            supports_truncate: true,
            cumulative_ack: false,
        };
        let mut openai_ack = PlaybackAckTracker::new();
        openai_ack.record_audio(Some(("item-a".into(), 1)), 4_800);
        let trunc = openai_ack
            .build_report(
                openai_caps,
                key,
                PlaybackPosition::confirmed(key, 3_600),
                true,
            )
            .unwrap();
        assert_eq!(
            trunc.to_wire_json(),
            json!({
                "type": "conversation.item.truncate",
                "item_id": "item-a",
                "content_index": 1,
                "audio_end_ms": 150,
            })
        );
    }

    #[test]
    fn duck_playback_attenuates_by_12db_for_300ms_window() {
        let ducker = PlaybackDucker::new();
        assert!(!ducker.is_ducked(1_000));

        ducker.duck_playback(1_000_000_000);
        assert!(ducker.is_ducked(1_000_000_000));
        assert!(ducker.is_ducked(1_299_999_999));
        assert!(!ducker.is_ducked(1_300_000_000));

        let mut samples = [16_000i16, -8_000, 4_000, -4];
        assert!(ducker.apply_if_ducked(1_100_000_000, &mut samples));
        assert_eq!(samples, [4_000, -2_000, 1_000, -1]);

        // After 300 ms expires, samples pass through unmodified.
        let mut post = [16_000i16, -8_000];
        assert!(!ducker.apply_if_ducked(1_300_000_000, &mut post));
        assert_eq!(post, [16_000, -8_000]);
    }

    #[test]
    fn tag_stripping_and_has_tool_delta_cover_nested_split_and_math() {
        assert_eq!(
            strip_private_tags(
                "<think>plan silently</think>Hello! <tool_call>{\"x\":1}</tool_call>Done."
            ),
            "Hello! Done."
        );
        // Nested and split streaming opening tags never leak.
        assert_eq!(
            strip_private_tags("Ready.<think>hidden <thought>deep</thought> still"),
            "Ready."
        );
        assert_eq!(strip_private_tags("Check <thi"), "Check ");
        // Math comparisons survive intact.
        assert_eq!(
            strip_private_tags("x < 5 and y <= 10."),
            "x < 5 and y <= 10."
        );
        // Markdown links/emphasis unwrap cleanly.
        assert_eq!(
            speech_text("Click **Save** at [docs](https://example.com/a.b)."),
            "Click Save at docs."
        );
        assert_eq!(
            extract_next_sentence("Version 0.5.0 is ready. Next?", false),
            Some("Version 0.5.0 is ready.")
        );
        assert_eq!(extract_next_sentence("你好！继续", false), Some("你好！"));

        assert!(has_tool_delta(
            &json!({"choices":[{"delta":{"tool_calls":[{"id":"1"}]}}]})
        ));
        assert!(has_tool_delta(
            &json!({"type":"response.function_call_arguments.delta"})
        ));
        assert!(has_tool_delta(
            &json!({"content_block":{"type":"tool_use"}})
        ));
        assert!(has_tool_delta(
            &json!({"candidates":[{"content":{"parts":[{"functionCall":{"name":"click"}}]}}]})
        ));
        assert!(!has_tool_delta(
            &json!({"choices":[{"delta":{"content":"hi","tool_calls":[]}}]})
        ));
    }

    struct MockSynth {
        samples_per_sentence: usize,
        gate: Option<Arc<Notify>>,
    }

    impl SentenceSynthesizer for MockSynth {
        fn synthesize_24k<'a>(
            &'a self,
            _sentence: &'a str,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<i16>, VoiceError>> + Send + 'a>> {
            let n = self.samples_per_sentence;
            let gate = self.gate.clone();
            Box::pin(async move {
                if let Some(g) = gate {
                    g.notified().await;
                }
                Ok(vec![1000i16; n])
            })
        }
    }

    struct MockSink {
        tracker: PlaybackCursorTracker,
        played_chunks: Mutex<Vec<Vec<i16>>>,
        flushed: AtomicUsize,
        interrupted_pos: Mutex<Option<PlaybackPosition>>,
    }

    impl MockSink {
        fn new() -> Self {
            Self {
                tracker: PlaybackCursorTracker::new(PlaybackPrecision::Confirmed),
                played_chunks: Mutex::new(Vec::new()),
                flushed: AtomicUsize::new(0),
                interrupted_pos: Mutex::new(None),
            }
        }

        fn advance_hardware(&self, key: PlaybackKey, samples: usize) {
            self.tracker
                .counter_for(key)
                .fetch_add(samples, Ordering::Release);
        }
    }

    impl PlaybackSink for MockSink {
        fn playback_precision(&self) -> PlaybackPrecision {
            PlaybackPrecision::Confirmed
        }

        fn play_keyed_24k<'a>(
            &'a self,
            key: PlaybackKey,
            pcm_24k: Vec<i16>,
        ) -> Pin<Box<dyn Future<Output = Result<(), VoiceError>> + Send + 'a>> {
            Box::pin(async move {
                let _ = self.tracker.counter_for(key);
                self.played_chunks.lock().unwrap().push(pcm_24k);
                Ok(())
            })
        }

        fn snapshot_playback(&self, key: PlaybackKey) -> Option<PlaybackPosition> {
            self.tracker.snapshot_pre_flush(key)
        }

        fn duck_playback(&self) {}

        fn mark_interrupted(&self, heard: PlaybackPosition) {
            *self.interrupted_pos.lock().unwrap() = Some(heard);
            self.tracker.mark_interrupted(heard);
        }

        fn flush_playback<'a>(
            &'a self,
        ) -> Pin<Box<dyn Future<Output = Result<(), VoiceError>> + Send + 'a>> {
            Box::pin(async move {
                self.flushed.fetch_add(1, Ordering::AcqRel);
                self.tracker.flush();
                Ok(())
            })
        }
    }

    #[tokio::test]
    async fn sentence_speech_commits_only_hardware_confirmed_sentences_and_aborts_on_tool_delta() {
        let key = PlaybackKey::new(7, 2);
        let synth = Arc::new(MockSynth {
            samples_per_sentence: 2_400, // 100 ms per sentence
            gate: None,
        });
        let sink = Arc::new(MockSink::new());
        let mut speech = SentenceSpeech::new(synth, sink.clone(), key);

        // Stream 2 sentences with embedded <think> tag.
        speech.on_visible_text("<think>secret</think>First done. Second done.");
        // Allow worker task to synthesize and enqueue both sentences.
        for _ in 0..20 {
            if sink.played_chunks.lock().unwrap().len() == 2 {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert_eq!(sink.played_chunks.lock().unwrap().len(), 2);

        // Hardware only confirmed 3,000 samples (sentence 1 = 2,400 complete, sentence 2 partial).
        sink.advance_hardware(key, 3_000);

        // Late tool delta aborts immediately and settles ONLY sentence 1.
        assert!(speech.on_stream_record(&json!({"type": "tool_use"})));
        assert!(speech.is_tool_aborted());
        let heard = speech.on_late_tool_delta().await.unwrap();
        assert_eq!(heard.text, "First done.");
        assert_eq!(heard.position.confirmed_samples, 2_400);
        assert_eq!(heard.position.precision, PlaybackPrecision::Confirmed);
        assert_eq!(sink.flushed.load(Ordering::Acquire), 1);
    }

    #[test]
    fn fractional_audio_codec_maintains_continuous_phase_across_arbitrary_chunks() {
        // 16 kHz -> 22.05 kHz PCMF32LE -> 24 kHz PCM16LE across prime chunk splits.
        let mut codec = FractionalAudioCodec::new(
            PcmWireFormat::PCM_F32_22050_MONO,
            PcmWireFormat::PCM_F32_22050_MONO,
        )
        .unwrap();

        let mut wire_bytes = Vec::new();
        for n in [91usize, 229] {
            wire_bytes.extend(codec.encode_capture_bytes(&vec![16_384i16; n]));
        }
        // 320 samples @ 16 kHz = 20 ms -> exactly 441 samples @ 22.05 kHz * 4 bytes = 1764 bytes.
        assert_eq!(wire_bytes.len(), 441 * 4);
        assert_eq!(wire_bytes, 0.5_f32.to_le_bytes().repeat(441));

        let decoded = codec.decode_playback_bytes(&wire_bytes).unwrap();
        // 441 samples @ 22.05 kHz = 20 ms -> exactly 480 samples @ 24 kHz.
        assert_eq!(decoded, vec![16_384i16; 480]);

        // Rejects unaligned or NaN float payloads and mismatched rate.
        assert!(codec.decode_playback_bytes(&[0, 1, 2]).is_err());
        assert!(
            codec
                .decode_playback_bytes(&f32::NAN.to_le_bytes())
                .is_err()
        );
        assert!(
            codec
                .decode_playback_base64(&BASE64_STANDARD.encode(&wire_bytes), Some(16_000))
                .is_err()
        );
    }

    #[test]
    fn capture_gate_enforces_epoch_boundaries_stale_expiry_and_overflow_fail_closed() {
        let mut gate = CaptureGate::new(640);
        let t0 = Instant::now();
        assert_eq!(gate.state(t0), CaptureGateState::Closed);
        assert_eq!(gate.push_capture(&[1; 320], t0), GateDecision::DropClosed);

        // Open at t0 -> epoch 1.
        gate.update(CaptureGateHint::open_at(t0), t0);
        assert_eq!(gate.open_epoch(t0), Some(1));
        assert_eq!(
            gate.push_capture(&[10; 320], t0),
            GateDecision::Admit { epoch: 1 }
        );

        // Uninterrupted renewal at +500 ms preserves epoch 1 and pending samples.
        let t1 = t0 + CAPTURE_GATE_RENEWAL;
        gate.update(CaptureGateHint::open_at(t1), t1);
        assert_eq!(gate.open_epoch(t1), Some(1));
        let (ep, pcm) = gate.take_ready(t1).unwrap();
        assert_eq!((ep, pcm.len()), (1, 320));

        // After MAX_AGE without renewal, gate goes Stale and drops.
        let t_stale = t1 + CAPTURE_GATE_MAX_AGE;
        assert_eq!(gate.state(t_stale), CaptureGateState::Stale);
        assert_eq!(gate.verify_epoch(1, t_stale), GateDecision::DropClosed);

        // Reopening after stale increments epoch -> 2; epoch 1 frames are rejected.
        gate.update(CaptureGateHint::open_at(t_stale), t_stale);
        assert_eq!(gate.open_epoch(t_stale), Some(2));
        assert_eq!(gate.verify_epoch(1, t_stale), GateDecision::DropStaleEpoch);

        // Exceeding 640-sample pending cap fails closed.
        assert_eq!(
            gate.push_capture(&[1; 320], t_stale),
            GateDecision::Admit { epoch: 2 }
        );
        assert_eq!(
            gate.push_capture(&[2; 320], t_stale),
            GateDecision::Admit { epoch: 2 }
        );
        assert_eq!(
            gate.push_capture(&[3; 320], t_stale),
            GateDecision::OverflowFailClosed
        );
        assert!(gate.take_ready(t_stale).is_none());

        // Revocation permanently closes the gate.
        gate.revoke();
        gate.update(CaptureGateHint::open_at(t_stale), t_stale);
        assert_eq!(gate.state(t_stale), CaptureGateState::Revoked);
    }

    #[test]
    fn remote_pcm_validator_sniffs_split_container_magic_and_validates_headers() {
        let mut headers = HeaderMap::new();
        headers.insert(
            CONTENT_TYPE,
            HeaderValue::from_static("audio/pcm; rate=24000; channels=1; format=s16le"),
        );
        assert!(
            RemotePcmStreamValidator::validate_headers(
                &headers,
                None,
                Some(960),
                MAX_REMOTE_PCM_BYTES
            )
            .is_ok()
        );
        assert!(
            RemotePcmStreamValidator::validate_headers(
                &headers,
                None,
                Some(961),
                MAX_REMOTE_PCM_BYTES
            )
            .is_err()
        );
        headers.insert(CONTENT_ENCODING, HeaderValue::from_static("gzip"));
        assert!(
            RemotePcmStreamValidator::validate_headers(
                &headers,
                None,
                Some(960),
                MAX_REMOTE_PCM_BYTES
            )
            .is_err()
        );

        // Split WAV RIFF magic across 1-byte chunks must still be caught before emitting audio.
        let mut v = RemotePcmStreamValidator::default();
        assert!(v.push_chunk(b"R").unwrap().is_empty());
        assert!(v.push_chunk(b"I").unwrap().is_empty());
        assert!(v.push_chunk(b"F").unwrap().is_empty());
        assert!(v.push_chunk(b"F").is_err());

        // Legitimate 2-byte PCM payload starting with b"RI" succeeds cleanly on finish().
        let mut short_v = RemotePcmStreamValidator::default();
        assert!(short_v.push_chunk(b"RI").unwrap().is_empty());
        let samples = short_v.finish().unwrap();
        assert_eq!(samples, vec![i16::from_le_bytes(*b"RI")]);

        // Normal multi-chunk PCM16 stream emits exact little-endian samples.
        let mut stream_v = RemotePcmStreamValidator::default();
        let mut got = Vec::new();
        got.extend(stream_v.push_chunk(&[0x01, 0x00, 0xFF]).unwrap());
        got.extend(stream_v.push_chunk(&[0xFF, 0x00, 0x80]).unwrap());
        got.extend(stream_v.finish().unwrap());
        assert_eq!(got, vec![1, -1, i16::MIN]);
    }

    #[tokio::test]
    async fn sentence_speech_finish_drains_unpunctuated_tail_and_strips_tool_call_blocks() {
        let key = PlaybackKey::new(9, 1);
        let synth = Arc::new(MockSynth {
            samples_per_sentence: 1_200,
            gate: None,
        });
        let sink = Arc::new(MockSink::new());
        let mut speech = SentenceSpeech::new(synth, sink.clone(), key);

        let raw = "Done. <tool_call>{\"cmd\":\"hidden\"}</tool_call>Ready for next step";
        speech.on_visible_text(raw);
        let _ = speech.finish(raw).await.unwrap();
        assert_eq!(sink.played_chunks.lock().unwrap().len(), 2);

        sink.advance_hardware(key, 2_400);
        let heard = speech.confirmed_prefix();
        assert_eq!(heard.text, "Done. Ready for next step");
        assert_eq!(heard.position.confirmed_samples, 2_400);
    }
}
