//! Pure-Rust clean-room port of Freefall's voice pipeline (`freefall/src/freefall/audio/voice.py`).
//!
//! Pipeline flow:
//! `audio chunks -> EnergyVAD -> partial + final STT (with optional EarlyTranscriber) ->`
//! `addressed_to_agent (+ intent_complete for partials) -> on_intent / on_final callbacks`.
//!
//! Key behaviors preserved from Freefall:
//! - Acting before an utterance ends: while speech is ongoing, snapshots are transcribed at most
//!   every `partial_every_s` (and only copied when a partial can actually be submitted).
//! - A partial triggers `on_intent(partial)` only when both `addressed_to_agent` and
//!   `intent_complete` return valid, unique predicate probabilities in `[0.0, 1.0]` whose minimum
//!   is `>= act_threshold`, and the cleaned transcript has at least `min_words_for_intent` words.
//! - Late or cancelled partials cannot emit a partial event, run a decision, or start a request
//!   after end-of-speech or input failure, even if a backend returns a result during cancellation.
//! - An `on_intent` callback that has already started is NOT cancelled when the utterance ends so
//!   it can wait for `on_final` before finishing.
//! - A failed/malformed/timed-out final decision fails closed (`had_final_decision_failure = true`)
//!   without suppressing later utterances in the same stream.
//! - Final STT failures are recorded as short sanitized reasons (`stt_failure_reason`) that never
//!   leak provider response bodies.
//! - Optional `EarlyTranscriber` starts final transcription during the VAD's hangover pause and
//!   discards it if speech or above-floor sound resumes (including in an incomplete trailing window).

use std::collections::BTreeMap;
use std::error::Error as StdError;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::Stream;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio::time::Instant;

/// Boxed `Send + Sync` error returned by pluggable STT, decider, and audio stream backends.
pub type BoxError = Box<dyn StdError + Send + Sync + 'static>;

/// Heap-allocated `Send` future returned by async traits and callbacks.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Default interval between partial transcriptions during ongoing speech (seconds).
pub const DEFAULT_PARTIAL_EVERY_S: f64 = 1.0;

/// Default minimum probability (for both `addressed_to_agent` and `intent_complete`) to act early.
pub const DEFAULT_ACT_THRESHOLD: f64 = 0.7;

/// Default minimum whitespace-delimited word count required before judging a partial intent.
pub const DEFAULT_MIN_WORDS_FOR_INTENT: usize = 4;

/// Default minimum `addressed_to_agent` probability to accept a final transcript.
pub const DEFAULT_FINAL_ACCEPT_THRESHOLD: f64 = 0.5;

/// Default timeout for a single decider call (seconds).
pub const DEFAULT_DECIDER_TIMEOUT_S: f64 = 5.0;

/// Default timeout for a single decider call.
pub const DEFAULT_DECIDER_TIMEOUT: Duration = Duration::from_secs(5);

/// Question name for judging whether speech is directed at the assistant.
pub const ADDRESSED_TO_AGENT_NAME: &str = "addressed_to_agent";

/// Question name for judging whether a live partial transcript is already actionable.
pub const INTENT_COMPLETE_NAME: &str = "intent_complete";

/// Near-silence threshold matching Freefall's `utterance.SILENCE_DBFS`.
pub const SILENCE_DBFS: f64 = -55.0;

/// Floor returned by [`rms_dbfs`] for empty or all-zero PCM16 buffers.
pub const MIN_DBFS: f64 = -120.0;

/// Analysis window length used by [`EarlyTranscriber`] (milliseconds).
pub const EARLY_WINDOW_MS: u32 = 30;

/// Default quiet duration before [`EarlyTranscriber`] starts speculative transcription (ms).
pub const EARLY_DEFAULT_PAUSE_MS: u32 = 250;

/// Default margin above noise floor counted as voice by [`EarlyTranscriber`] (dB).
pub const EARLY_DEFAULT_MARGIN_DB: f64 = 12.0;

/// Default absolute voice floor for [`EarlyTranscriber`] (dBFS).
pub const EARLY_DEFAULT_MIN_DB: f64 = -45.0;

/// Default margin above noise floor that invalidates an early run (dB).
pub const EARLY_DEFAULT_AFTER_MARGIN_DB: f64 = 6.0;

/// Default absolute level above which post-pause audio invalidates an early run (dBFS).
pub const EARLY_DEFAULT_AFTER_MIN_DB: f64 = SILENCE_DBFS + 3.0;

/// Default initial noise floor for [`EarlyTranscriber`] and [`EnergyVad`] (dBFS).
pub const DEFAULT_NOISE_DB: f64 = -60.0;

/// Default PCM sample rate (Hz).
pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 16_000;

/// Non-speech annotation words dropped inside bracketed tags (when the group has no digits).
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
    // Fullwidth CJK tags emitted by Whisper / Japanese / Chinese engines.
    "音楽",
    "雑音",
    "拍手",
    "無音",
    "咳",
    "笑い",
];

// ---------------------------------------------------------------------------
// Errors and sanitized STT failure reasons
// ---------------------------------------------------------------------------

/// Speech was heard but could not be transcribed: distinct from silence or background speech.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("transcription failed: {message}")]
pub struct TranscriptionFailed {
    pub message: String,
}

impl TranscriptionFailed {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// The decider could not judge a final transcript and no request was accepted.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("voice decision failed: {message}")]
pub struct VoiceDecisionFailed {
    pub message: String,
}

impl VoiceDecisionFailed {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// The decider answered with unusable, incomplete, mistyped, or out-of-range data.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("{0}")]
pub struct MalformedDecision(pub String);

/// Categorized STT transport or backend failure that carries no provider response text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SttFailureKind {
    Timeout,
    ConnectError,
    TransportError,
    HttpStatus(u16),
    MissingApiKey,
    Named(String),
}

impl SttFailureKind {
    /// Short human-readable reason string matching Freefall's `stt_failure_reason`.
    pub fn as_reason(&self) -> String {
        match self {
            Self::Timeout => "timed out".to_owned(),
            Self::ConnectError => "no server answered".to_owned(),
            Self::TransportError => "network error".to_owned(),
            Self::HttpStatus(code) => format!("HTTP {code}"),
            Self::MissingApiKey => "no API key".to_owned(),
            Self::Named(name) => name.clone(),
        }
    }
}

/// Typed error for STT backends so [`stt_failure_reason`] can classify failures without
/// exposing response bodies.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("{}", self.kind.as_reason())]
pub struct SttError {
    pub kind: SttFailureKind,
}

impl SttError {
    pub fn new(kind: SttFailureKind) -> Self {
        Self { kind }
    }

    pub fn timeout() -> Self {
        Self::new(SttFailureKind::Timeout)
    }

    pub fn connect_error() -> Self {
        Self::new(SttFailureKind::ConnectError)
    }

    pub fn transport_error() -> Self {
        Self::new(SttFailureKind::TransportError)
    }

    pub fn http_status(code: u16) -> Self {
        Self::new(SttFailureKind::HttpStatus(code))
    }

    pub fn missing_api_key() -> Self {
        Self::new(SttFailureKind::MissingApiKey)
    }

    pub fn named(name: impl Into<String>) -> Self {
        Self::new(SttFailureKind::Named(name.into()))
    }
}

/// Finds a word-boundary `HTTP <3-digit status>` token without using a regex dependency.
fn find_http_status_reason(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let needle = b"HTTP ";
    let mut i = 0usize;
    while i + needle.len() + 3 <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let before_ok = i == 0 || !is_word_byte(bytes[i - 1]);
            let digits = &bytes[i + needle.len()..i + needle.len() + 3];
            let digits_ok = digits.iter().all(|b| b.is_ascii_digit());
            let after_idx = i + needle.len() + 3;
            let after_ok = after_idx == bytes.len() || !is_word_byte(bytes[after_idx]);
            if before_ok && digits_ok && after_ok {
                let code = std::str::from_utf8(digits).ok()?;
                return Some(format!("HTTP {code}"));
            }
        }
        i += 1;
    }
    None
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Returns a short sanitized reason for a failed transcription: a status code or failure kind,
/// never the provider's response text.
///
/// Mirrors Freefall's `stt_failure_reason(exc)`:
/// 1. [`SttError`] variants map directly.
/// 2. `reqwest::Error` timeouts, connect failures, HTTP status codes, and transport errors map
///    without leaking response bodies.
/// 3. `\bHTTP (\d{3})\b` in the error display text maps to `"HTTP NNN"`.
/// 4. `"no API key"` in the error display text maps to `"no API key"`.
/// 5. Otherwise returns `"TranscriptionError"` (or see [`stt_failure_reason_for`] for typed names).
pub fn stt_failure_reason(err: &(dyn StdError + 'static)) -> String {
    if let Some(stt_err) = err.downcast_ref::<SttError>() {
        return stt_err.kind.as_reason();
    }
    if let Some(req_err) = err.downcast_ref::<reqwest::Error>() {
        if req_err.is_timeout() {
            return "timed out".to_owned();
        }
        if req_err.is_connect() {
            return "no server answered".to_owned();
        }
        if let Some(status) = req_err.status() {
            return format!("HTTP {}", status.as_u16());
        }
        return "network error".to_owned();
    }
    let text = err.to_string();
    if let Some(http) = find_http_status_reason(&text) {
        return http;
    }
    if text.contains("no API key") {
        return "no API key".to_owned();
    }
    "TranscriptionError".to_owned()
}

/// Variant of [`stt_failure_reason`] that uses the short Rust type name as fallback,
/// closely matching Python's `type(exc).__name__`.
pub fn stt_failure_reason_for<E: StdError + 'static>(err: &E) -> String {
    if let Some(stt_err) = (err as &(dyn StdError + 'static)).downcast_ref::<SttError>() {
        return stt_err.kind.as_reason();
    }
    if let Some(req_err) = (err as &(dyn StdError + 'static)).downcast_ref::<reqwest::Error>() {
        if req_err.is_timeout() {
            return "timed out".to_owned();
        }
        if req_err.is_connect() {
            return "no server answered".to_owned();
        }
        if let Some(status) = req_err.status() {
            return format!("HTTP {}", status.as_u16());
        }
        return "network error".to_owned();
    }
    let text = err.to_string();
    if let Some(http) = find_http_status_reason(&text) {
        return http;
    }
    if text.contains("no API key") {
        return "no API key".to_owned();
    }
    let full = std::any::type_name::<E>();
    full.rsplit("::").next().unwrap_or(full).to_owned()
}

// ---------------------------------------------------------------------------
// Decision contract
// ---------------------------------------------------------------------------

/// Bounded judgment kind matching Freefall's `decide.base.Question.kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DecisionKind {
    Predicate,
    Choice,
    Score,
}

impl DecisionKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Predicate => "predicate",
            Self::Choice => "choice",
            Self::Score => "score",
        }
    }
}

/// Structured question sent to a [`Decider`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionQuestion {
    pub name: String,
    pub kind: DecisionKind,
    pub instructions: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub levels: Option<u8>,
}

/// Structured answer returned by a [`Decider`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionAnswer {
    pub name: String,
    pub kind: DecisionKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probability: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub choice: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probabilities: Option<BTreeMap<String, f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    #[serde(default)]
    pub latency_ms: f64,
    #[serde(default)]
    pub backend: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
}

impl DecisionAnswer {
    /// Builds a predicate answer with the given probability.
    pub fn predicate(name: impl Into<String>, probability: Option<f64>) -> Self {
        Self {
            name: name.into(),
            kind: DecisionKind::Predicate,
            probability,
            choice: None,
            probabilities: None,
            score: None,
            latency_ms: 0.0,
            backend: String::new(),
            confidence: None,
        }
    }
}

/// Standard `addressed_to_agent` predicate question from Freefall's `decide/base.py`.
pub fn addressed_to_agent_question() -> DecisionQuestion {
    DecisionQuestion {
        name: ADDRESSED_TO_AGENT_NAME.to_owned(),
        kind: DecisionKind::Predicate,
        instructions: "Is this transcript chunk a request or instruction addressed to the computer assistant (as opposed to background talk, a phone call, or the user talking to someone else)?".to_owned(),
        options: None,
        levels: None,
    }
}

/// Standard `intent_complete` predicate question from Freefall's `audio/voice.py`.
pub fn intent_complete_question() -> DecisionQuestion {
    DecisionQuestion {
        name: INTENT_COMPLETE_NAME.to_owned(),
        kind: DecisionKind::Predicate,
        instructions: "This is a partial live transcript; the speaker may still be talking. Does it already contain a complete, actionable request (what to do and on what), so an assistant could start acting now without waiting for the rest?".to_owned(),
        options: None,
        levels: None,
    }
}

/// Validates a numeric decision probability/score is present, finite, and within `[0.0, maximum]`.
///
/// Mirrors Freefall's `decide.structured.number(value, maximum)`.
pub fn decision_number(value: Option<f64>, maximum: f64) -> Result<f64, MalformedDecision> {
    match value {
        Some(v) if v.is_finite() && (0.0..=maximum).contains(&v) => Ok(v),
        _ => Err(MalformedDecision("Invalid decision value".to_owned())),
    }
}

/// Pluggable fast decision backend mirroring Freefall's `Decider` protocol.
pub trait Decider: Send + Sync {
    fn name(&self) -> &str;

    fn decide<'a>(
        &'a self,
        questions: &'a [DecisionQuestion],
        text: &'a str,
    ) -> BoxFuture<'a, Result<Vec<DecisionAnswer>, BoxError>>;
}

// ---------------------------------------------------------------------------
// STT contract and FakeStt
// ---------------------------------------------------------------------------

/// Pluggable speech-to-text backend mirroring Freefall's `STT` protocol.
pub trait Stt: Send + Sync {
    fn name(&self) -> &str;

    fn transcribe<'a>(
        &'a self,
        pcm: &'a [u8],
        rate: u32,
    ) -> BoxFuture<'a, Result<String, BoxError>>;
}

/// Scripted STT backend matching Freefall's `FakeSTT`: transcripts grow with audio duration.
#[derive(Debug, Default)]
pub struct FakeStt {
    text: String,
    calls: Mutex<usize>,
}

impl FakeStt {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            calls: Mutex::new(0),
        }
    }

    pub fn calls(&self) -> usize {
        self.calls.lock().map(|c| *c).unwrap_or(0)
    }
}

impl Stt for FakeStt {
    fn name(&self) -> &str {
        "fake"
    }

    fn transcribe<'a>(
        &'a self,
        pcm: &'a [u8],
        rate: u32,
    ) -> BoxFuture<'a, Result<String, BoxError>> {
        let mut calls = self.calls.lock().unwrap_or_else(|e| e.into_inner());
        *calls += 1;
        drop(calls);

        let words: Vec<&str> = self.text.split_whitespace().collect();
        let secs = if rate > 0 {
            pcm.len() as f64 / 2.0 / f64::from(rate)
        } else {
            0.0
        };
        let n = ((secs * 3.0) as usize).min(words.len()).max(1);
        let out = if words.is_empty() {
            String::new()
        } else {
            words[..n].join(" ")
        };
        Box::pin(async move { Ok(out) })
    }
}

// ---------------------------------------------------------------------------
// Transcript cleaning and RMS energy (self-contained helpers matching Freefall)
// ---------------------------------------------------------------------------

/// Computes RMS level in dBFS of little-endian signed 16-bit PCM bytes.
///
/// Any trailing odd byte is ignored. Empty or zero-energy audio returns [`MIN_DBFS`] (`-120.0`).
pub fn rms_dbfs(pcm: &[u8]) -> f64 {
    let pair_count = pcm.len() / 2;
    if pair_count == 0 {
        return MIN_DBFS;
    }
    let mut acc = 0.0f64;
    for chunk in pcm[..pair_count * 2].as_chunks::<2>().0 {
        let sample = i16::from_le_bytes(*chunk);
        let x = f64::from(sample);
        acc += x * x;
    }
    let mean_sq = acc / pair_count as f64;
    if mean_sq <= 0.0 {
        return MIN_DBFS;
    }
    20.0 * (mean_sq.sqrt() / 32768.0).log10()
}

fn is_music_symbol(ch: char) -> bool {
    matches!(ch, '♪' | '♫')
}

fn closing_delimiter(open: char) -> Option<char> {
    match open {
        '[' => Some(']'),
        '(' => Some(')'),
        '（' => Some('）'),
        '［' => Some('］'),
        '【' => Some('】'),
        '*' => Some('*'),
        _ => None,
    }
}

fn is_tag_word(word: &str) -> bool {
    if word.is_ascii() {
        TAG_WORDS.iter().any(|&tag| tag.eq_ignore_ascii_case(word))
    } else {
        let lower = word.to_lowercase();
        TAG_WORDS.iter().any(|&tag| tag == lower)
    }
}

fn replace_tag_group(group: &str) -> &str {
    if group.chars().all(is_music_symbol) {
        return " ";
    }
    if group.chars().any(|c| c.is_ascii_digit() || c.is_numeric()) {
        return group;
    }
    let mut has_word = false;
    for word in group.split(|c: char| !c.is_alphanumeric()) {
        if word.is_empty() {
            continue;
        }
        has_word = true;
        if is_tag_word(word) {
            return " ";
        }
    }
    if has_word { group } else { " " }
}

/// Tokenizes `text` into literal spans and matched bracket/music tag groups.
fn scan_tags(text: &str) -> Vec<(&str, bool)> {
    let mut parts = Vec::new();
    let mut cursor = 0usize;
    let mut lit_start = 0usize;

    while cursor < text.len() {
        let Some(ch) = text[cursor..].chars().next() else {
            break;
        };
        let ch_len = ch.len_utf8();

        if is_music_symbol(ch) {
            if lit_start < cursor {
                parts.push((&text[lit_start..cursor], false));
            }
            let start = cursor;
            cursor += ch_len;
            while cursor < text.len() {
                if let Some(next_ch) = text[cursor..].chars().next()
                    && is_music_symbol(next_ch)
                {
                    cursor += next_ch.len_utf8();
                } else {
                    break;
                }
            }
            parts.push((&text[start..cursor], true));
            lit_start = cursor;
            continue;
        }

        if let Some(close) = closing_delimiter(ch) {
            let inner_start = cursor + ch_len;
            if let Some(rel_close) = text[inner_start..].find(close) {
                let end = inner_start + rel_close + close.len_utf8();
                if lit_start < cursor {
                    parts.push((&text[lit_start..cursor], false));
                }
                parts.push((&text[cursor..end], true));
                cursor = end;
                lit_start = cursor;
                continue;
            }
        }

        cursor += ch_len;
    }

    if lit_start < text.len() {
        parts.push((&text[lit_start..], false));
    }
    parts
}

/// Drops non-speech noise annotations (`[BLANK_AUDIO]`, `(coughing)`, `♪`, fullwidth CJK tags)
/// while preserving dictated bracketed groups and groups with digits.
///
/// Mirrors Freefall's `utterance.clean_transcript(text)`.
pub fn clean_transcript(text: &str) -> String {
    let parts = scan_tags(text);
    let has_outside_speech = parts
        .iter()
        .any(|(span, is_tag)| !is_tag && span.chars().any(char::is_alphanumeric));
    if !has_outside_speech {
        return String::new();
    }
    let mut rebuilt = String::with_capacity(text.len());
    for (span, is_tag) in parts {
        if is_tag {
            rebuilt.push_str(replace_tag_group(span));
        } else {
            rebuilt.push_str(span);
        }
    }
    let mut out = String::with_capacity(rebuilt.len());
    let mut first = true;
    for word in rebuilt.split_whitespace() {
        if !first {
            out.push(' ');
        }
        first = false;
        out.push_str(word);
    }
    out
}

// ---------------------------------------------------------------------------
// Voice events
// ---------------------------------------------------------------------------

/// Event kinds emitted by [`VoicePipeline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceEventKind {
    Partial,
    Intent,
    Final,
    Ignored,
    SttError,
}

impl VoiceEventKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Partial => "partial",
            Self::Intent => "intent",
            Self::Final => "final",
            Self::Ignored => "ignored",
            Self::SttError => "stt_error",
        }
    }
}

impl fmt::Display for VoiceEventKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Event emitted during [`VoicePipeline::run`], mirroring Freefall's `VoiceEvent`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceEvent {
    pub kind: VoiceEventKind,
    pub text: String,
    /// Seconds since pipeline start.
    pub t: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probability: Option<f64>,
    #[serde(default)]
    pub stt_ms: f64,
    #[serde(default)]
    pub decide_ms: f64,
}

impl VoiceEvent {
    pub fn new(
        kind: VoiceEventKind,
        text: impl Into<String>,
        t: f64,
        probability: Option<f64>,
        stt_ms: f64,
        decide_ms: f64,
    ) -> Self {
        Self {
            kind,
            text: text.into(),
            t,
            probability,
            stt_ms,
            decide_ms,
        }
    }
}

// ---------------------------------------------------------------------------
// Energy VAD (matching freefall/src/freefall/audio/vad.py)
// ---------------------------------------------------------------------------

/// Event kind emitted by [`EnergyVad`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VadEventKind {
    Start,
    Speech,
    End,
}

/// Event emitted by [`EnergyVad::feed`] or [`EnergyVad::flush`].
#[derive(Debug, Clone, PartialEq)]
pub struct VadEvent {
    pub kind: VadEventKind,
    pub pcm: Vec<u8>,
    pub t: f64,
}

/// Configuration parameters for [`EnergyVad`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VadConfig {
    pub margin_db: f64,
    pub min_db: f64,
    pub start_ms: u32,
    pub hangover_ms: u32,
    pub noise_escape_ms: u32,
    pub noise_escape_db: f64,
    pub noise_steady_db: f64,
    pub max_utterance_s: f64,
    pub noise_db: f64,
    pub preroll_chunks: usize,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            margin_db: 12.0,
            min_db: -45.0,
            start_ms: 90,
            hangover_ms: 500,
            noise_escape_ms: 750,
            noise_escape_db: 10.0,
            noise_steady_db: 6.0,
            max_utterance_s: 20.0,
            noise_db: DEFAULT_NOISE_DB,
            preroll_chunks: 10,
        }
    }
}

/// Energy VAD with adaptive noise floor, hangover pause, and steady-noise escape.
#[derive(Debug, Clone)]
pub struct EnergyVad {
    rate: u32,
    config: VadConfig,
    noise_db: f64,
    voiced_samples: u64,
    silent_samples: u64,
    steady_samples: u64,
    steady_lo: f64,
    steady_hi: f64,
    peak_db: f64,
    active: bool,
    buf: Vec<u8>,
    pre: Vec<Vec<u8>>,
    total_samples: u64,
}

impl EnergyVad {
    pub fn new(rate: u32, config: VadConfig) -> Self {
        let initial_noise = config.noise_db;
        Self {
            rate: rate.max(1),
            config,
            noise_db: initial_noise,
            voiced_samples: 0,
            silent_samples: 0,
            steady_samples: 0,
            steady_lo: 0.0,
            steady_hi: 0.0,
            peak_db: MIN_DBFS,
            active: false,
            buf: Vec::new(),
            pre: Vec::new(),
            total_samples: 0,
        }
    }

    pub fn rate(&self) -> u32 {
        self.rate
    }

    pub fn noise_db(&self) -> f64 {
        self.noise_db
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    fn t(&self) -> f64 {
        self.total_samples as f64 / f64::from(self.rate)
    }

    /// The open utterance so far (pre-roll included), or empty bytes between utterances.
    pub fn utterance(&self) -> Vec<u8> {
        if self.active {
            self.buf.clone()
        } else {
            Vec::new()
        }
    }

    fn track_steady(&mut self, db: f64, voiced: bool, samples: u64) {
        if !voiced {
            return;
        }
        if db > self.peak_db - self.config.noise_escape_db {
            self.steady_samples = 0;
            return;
        }
        let lo = self.steady_lo.min(db);
        let hi = self.steady_hi.max(db);
        if self.steady_samples > 0 && hi - lo <= self.config.noise_steady_db {
            self.steady_lo = lo;
            self.steady_hi = hi;
            self.steady_samples += samples;
        } else {
            self.steady_lo = db;
            self.steady_hi = db;
            self.steady_samples = samples;
        }
    }

    /// Processes a chunk of PCM16 bytes. Skips cloning the growing utterance when
    /// `emit_speech` is `false`.
    pub fn feed(&mut self, pcm: &[u8], emit_speech: bool) -> Vec<VadEvent> {
        if pcm.is_empty() {
            return Vec::new();
        }
        let samples = (pcm.len() / 2) as u64;
        self.total_samples += samples;
        let db = rms_dbfs(pcm);
        let voiced = db
            > self
                .config
                .min_db
                .max(self.noise_db + self.config.margin_db);
        if !voiced && !self.active {
            self.noise_db = 0.95 * self.noise_db + 0.05 * db;
        }
        let mut out = Vec::new();
        let rate_u128 = u128::from(self.rate);

        if !self.active {
            if self.config.preroll_chunks > 0 {
                self.pre.push(pcm.to_vec());
                if self.pre.len() > self.config.preroll_chunks {
                    let drop_n = self.pre.len() - self.config.preroll_chunks;
                    self.pre.drain(0..drop_n);
                }
            }
            if voiced {
                self.voiced_samples += samples;
                self.peak_db = self.peak_db.max(db);
            } else {
                self.voiced_samples = 0;
                self.peak_db = MIN_DBFS;
            }
            if u128::from(self.voiced_samples) * 1000
                >= u128::from(self.config.start_ms) * rate_u128
            {
                self.active = true;
                self.silent_samples = 0;
                self.steady_samples = 0;
                self.buf.clear();
                let pre_len: usize = self.pre.iter().map(Vec::len).sum();
                self.buf.reserve(pre_len);
                for chunk in &self.pre {
                    self.buf.extend_from_slice(chunk);
                }
                out.push(VadEvent {
                    kind: VadEventKind::Start,
                    pcm: Vec::new(),
                    t: self.t(),
                });
            }
            return out;
        }

        self.buf.extend_from_slice(pcm);
        if voiced {
            self.peak_db = self.peak_db.max(db);
            self.silent_samples = 0;
        } else {
            self.silent_samples += samples;
        }
        self.track_steady(db, voiced, samples);

        if emit_speech {
            out.push(VadEvent {
                kind: VadEventKind::Speech,
                pcm: self.buf.clone(),
                t: self.t(),
            });
        }

        let escaped = self.config.noise_escape_ms > 0
            && u128::from(self.steady_samples) * 1000
                >= u128::from(self.config.noise_escape_ms) * rate_u128;
        if escaped {
            self.noise_db = self.noise_db.max(self.steady_hi);
        }

        let hangover_hit = u128::from(self.silent_samples) * 1000
            >= u128::from(self.config.hangover_ms) * rate_u128;
        let max_len_hit =
            (self.buf.len() as f64 / 2.0 / f64::from(self.rate)) >= self.config.max_utterance_s;

        if hangover_hit || escaped || max_len_hit {
            let final_pcm = std::mem::take(&mut self.buf);
            self.active = false;
            self.voiced_samples = 0;
            self.peak_db = MIN_DBFS;
            self.pre.clear();
            out.push(VadEvent {
                kind: VadEventKind::End,
                pcm: final_pcm,
                t: self.t(),
            });
        }
        out
    }

    /// Closes any open utterance at stream end.
    pub fn flush(&mut self) -> Vec<VadEvent> {
        if self.active && !self.buf.is_empty() {
            self.active = false;
            let pcm = std::mem::take(&mut self.buf);
            return vec![VadEvent {
                kind: VadEventKind::End,
                pcm,
                t: self.t(),
            }];
        }
        Vec::new()
    }
}

// ---------------------------------------------------------------------------
// Early transcriber (matching freefall/src/freefall/audio/early.py)
// ---------------------------------------------------------------------------

/// Speculative transcription telemetry mirroring Freefall's `EarlyStats`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EarlyStats {
    pub started: u64,
    pub used: u64,
    pub discarded: u64,
    pub wait_ms: f64,
}

/// Configuration for [`EarlyTranscriber`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EarlyTranscriberConfig {
    pub pause_ms: u32,
    pub margin_db: f64,
    pub min_db: f64,
    pub after_margin_db: f64,
    pub after_min_db: f64,
    pub noise_db: f64,
}

impl Default for EarlyTranscriberConfig {
    fn default() -> Self {
        Self {
            pause_ms: EARLY_DEFAULT_PAUSE_MS,
            margin_db: EARLY_DEFAULT_MARGIN_DB,
            min_db: EARLY_DEFAULT_MIN_DB,
            after_margin_db: EARLY_DEFAULT_AFTER_MARGIN_DB,
            after_min_db: EARLY_DEFAULT_AFTER_MIN_DB,
            noise_db: DEFAULT_NOISE_DB,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WindowLevel {
    Voice,
    Sound,
    Quiet,
}

/// Watches one recording as chunks arrive and starts STT during the trailing pause.
///
/// Mirrors Freefall's `EarlyTranscriber`: once voice has been heard and quiet lasts for
/// `pause_ms`, the recording so far is transcribed speculatively. Any subsequent voice or
/// above-floor sound (including inside an incomplete trailing window) invalidates the early run.
pub struct EarlyTranscriber {
    stt: Arc<dyn Stt>,
    rate: u32,
    config: EarlyTranscriberConfig,
    noise_db: f64,
    stats: EarlyStats,
    heard: bool,
    silent_samples: u64,
    snap_noise_db: Option<f64>,
    valid: bool,
    task: Option<JoinHandle<Result<String, BoxError>>>,
    rest: Vec<u8>,
}

impl EarlyTranscriber {
    pub fn new(
        stt: Arc<dyn Stt>,
        rate: u32,
        noise_db: f64,
        mut config: EarlyTranscriberConfig,
    ) -> Self {
        config.noise_db = noise_db;
        Self {
            stt,
            rate: rate.max(1),
            config,
            noise_db,
            stats: EarlyStats::default(),
            heard: false,
            silent_samples: 0,
            snap_noise_db: None,
            valid: false,
            task: None,
            rest: Vec::new(),
        }
    }

    pub fn stats(&self) -> &EarlyStats {
        &self.stats
    }

    pub fn noise_db(&self) -> f64 {
        self.noise_db
    }

    fn window_bytes(&self) -> usize {
        let samples = (u64::from(self.rate) * u64::from(EARLY_WINDOW_MS) / 1000) as usize;
        (samples * 2).max(2)
    }

    fn level(&mut self, window: &[u8]) -> WindowLevel {
        let db = rms_dbfs(window);
        if db
            > self
                .config
                .min_db
                .max(self.noise_db + self.config.margin_db)
        {
            return WindowLevel::Voice;
        }
        let sound = db
            > self
                .config
                .after_min_db
                .max(self.noise_db + self.config.after_margin_db);
        if !self.heard || !sound {
            self.noise_db = 0.95 * self.noise_db + 0.05 * db;
            if let Some(cap) = self.snap_noise_db {
                self.noise_db = self.noise_db.min(cap);
            }
        }
        if sound {
            WindowLevel::Sound
        } else {
            WindowLevel::Quiet
        }
    }

    /// Feeds the latest chunk. `audio_snapshot` is invoked lazily only when an early run starts.
    pub fn feed<F>(&mut self, chunk: &[u8], audio_snapshot: F)
    where
        F: FnOnce() -> Vec<u8>,
    {
        let mut data = std::mem::take(&mut self.rest);
        data.extend_from_slice(chunk);

        let step = self.window_bytes();
        let whole = data.len() - (data.len() % step);

        for window in data[..whole].chunks_exact(step) {
            let level = self.level(window);
            if level == WindowLevel::Quiet || (level == WindowLevel::Sound && !self.heard) {
                self.silent_samples += (step / 2) as u64;
                continue;
            }
            if level == WindowLevel::Voice {
                self.heard = true;
            }
            self.silent_samples = 0;
            if self.valid {
                self.valid = false;
                self.stats.discarded += 1;
            }
        }

        // Reuse `data`'s buffer for the trailing incomplete window.
        data.drain(..whole);
        self.rest = data;

        let task_idle = self.task.as_ref().is_none_or(JoinHandle::is_finished);
        if self.heard
            && u128::from(self.silent_samples) * 1000
                >= u128::from(self.config.pause_ms) * u128::from(self.rate)
            && !self.valid
            && task_idle
        {
            self.start(audio_snapshot());
        }
    }

    fn start(&mut self, pcm: Vec<u8>) {
        if tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        self.snap_noise_db = Some(self.noise_db);
        self.valid = true;
        self.stats.started += 1;
        let stt = Arc::clone(&self.stt);
        let rate = self.rate;
        self.task = Some(tokio::spawn(
            async move { stt.transcribe(&pcm, rate).await },
        ));
        // The incomplete window carried so far is part of the snapshot.
        self.rest.clear();
    }

    /// Returns the early transcript if it covers the entire utterance, else `None`.
    ///
    /// Also returns `None` when the early run failed so the caller falls back to full STT and
    /// reports the error through the normal path.
    pub async fn take(&mut self) -> Option<String> {
        let task = self.task.take();
        let valid = self.valid;
        self.valid = false;
        self.snap_noise_db = None;

        let task = task?;
        if !valid {
            task.abort();
            let _ = task.await;
            return None;
        }
        if !self.rest.is_empty() {
            let tail = std::mem::take(&mut self.rest);
            if self.level(&tail) != WindowLevel::Quiet {
                task.abort();
                let _ = task.await;
                self.stats.discarded += 1;
                return None;
            }
        }
        let t0 = Instant::now();
        let text = match task.await {
            Ok(Ok(t)) => t,
            Ok(Err(_)) | Err(_) => return None,
        };
        if text.trim().is_empty() {
            return None;
        }
        self.stats.used += 1;
        self.stats.wait_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Some(text)
    }

    /// Drops any in-flight early transcription (when the recording is discarded).
    pub fn cancel(&mut self) {
        if let Some(task) = self.task.take() {
            task.abort();
        }
        self.valid = false;
        self.snap_noise_db = None;
    }
}

impl Drop for EarlyTranscriber {
    fn drop(&mut self) {
        self.cancel();
    }
}

// ---------------------------------------------------------------------------
// Clock, audio chunks, callbacks, and pipeline configuration
// ---------------------------------------------------------------------------

/// One chunk of mono signed 16-bit little-endian PCM audio.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioChunk {
    pub pcm: Vec<u8>,
    pub rate: u32,
}

impl AudioChunk {
    pub fn new(pcm: Vec<u8>, rate: u32) -> Self {
        Self { pcm, rate }
    }
}

impl From<(Vec<u8>, u32)> for AudioChunk {
    fn from((pcm, rate): (Vec<u8>, u32)) -> Self {
        Self { pcm, rate }
    }
}

/// Injectable monotonic clock (in seconds) for deterministic scheduling tests.
pub trait VoiceClock: Send + Sync {
    fn now_s(&self) -> f64;
}

/// Default wall-monotonic clock backed by `tokio::time::Instant`.
#[derive(Debug)]
pub struct MonotonicClock {
    origin: Instant,
}

impl MonotonicClock {
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self::new()
    }
}

impl VoiceClock for MonotonicClock {
    fn now_s(&self) -> f64 {
        self.origin.elapsed().as_secs_f64()
    }
}

/// Async utterance callback type.
pub type VoiceCallback = Arc<dyn Fn(String) -> BoxFuture<'static, ()> + Send + Sync>;

/// Optional callbacks invoked on early intent and final transcript delivery.
#[derive(Clone, Default)]
pub struct VoicePipelineCallbacks {
    pub on_intent: Option<VoiceCallback>,
    pub on_final: Option<VoiceCallback>,
}

impl VoicePipelineCallbacks {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_on_intent<F, Fut>(mut self, cb: F) -> Self
    where
        F: Fn(String) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        self.on_intent = Some(Arc::new(move |text| Box::pin(cb(text))));
        self
    }

    pub fn with_on_intent_sync<F>(mut self, cb: F) -> Self
    where
        F: Fn(String) + Send + Sync + 'static,
    {
        self.on_intent = Some(Arc::new(move |text| {
            cb(text);
            Box::pin(async {})
        }));
        self
    }

    pub fn with_on_final<F, Fut>(mut self, cb: F) -> Self
    where
        F: Fn(String) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        self.on_final = Some(Arc::new(move |text| Box::pin(cb(text))));
        self
    }

    pub fn with_on_final_sync<F>(mut self, cb: F) -> Self
    where
        F: Fn(String) + Send + Sync + 'static,
    {
        self.on_final = Some(Arc::new(move |text| {
            cb(text);
            Box::pin(async {})
        }));
        self
    }
}

/// Configuration for [`VoicePipeline`], matching Freefall's `VoicePipeline` defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct VoicePipelineConfig {
    pub partial_every_s: f64,
    pub act_threshold: f64,
    pub min_words_for_intent: usize,
    pub final_accept_threshold: f64,
    pub decider_timeout: Duration,
    /// Transcribe the final utterance during the VAD hangover pause.
    pub early: bool,
    pub early_config: EarlyTranscriberConfig,
    pub vad_config: VadConfig,
}

impl Default for VoicePipelineConfig {
    fn default() -> Self {
        Self {
            partial_every_s: DEFAULT_PARTIAL_EVERY_S,
            act_threshold: DEFAULT_ACT_THRESHOLD,
            min_words_for_intent: DEFAULT_MIN_WORDS_FOR_INTENT,
            final_accept_threshold: DEFAULT_FINAL_ACCEPT_THRESHOLD,
            decider_timeout: DEFAULT_DECIDER_TIMEOUT,
            early: false,
            early_config: EarlyTranscriberConfig::default(),
            vad_config: VadConfig::default(),
        }
    }
}

// ---------------------------------------------------------------------------
// Shared mutable state guarded without holding locks across `.await`
// ---------------------------------------------------------------------------

struct SharedState {
    accept_partials: bool,
    utterance_gen: u64,
    fired: bool,
    pending_fired: bool,
    events: Vec<VoiceEvent>,
}

impl SharedState {
    fn new() -> Self {
        Self {
            accept_partials: false,
            utterance_gen: 0,
            fired: false,
            pending_fired: false,
            events: Vec::new(),
        }
    }
}

struct PendingPartial {
    handle: JoinHandle<()>,
    cancel_tx: watch::Sender<bool>,
}

impl PendingPartial {
    fn is_finished(&self) -> bool {
        self.handle.is_finished()
    }

    async fn cancel_and_join(self) {
        let _ = self.cancel_tx.send(true);
        let _ = self.handle.await;
    }

    async fn join(self) {
        let _ = self.handle.await;
    }
}

/// Optional observer notified whenever the VAD emits a speech snapshot byte length.
pub type SnapshotObserver = Arc<dyn Fn(usize) + Send + Sync>;

// ---------------------------------------------------------------------------
// VoicePipeline
// ---------------------------------------------------------------------------

/// Streaming voice pipeline matching Freefall's `audio/voice.py::VoicePipeline`.
pub struct VoicePipeline {
    stt: Arc<dyn Stt>,
    decider: Option<Arc<dyn Decider>>,
    config: VoicePipelineConfig,
    callbacks: VoicePipelineCallbacks,
    clock: Arc<dyn VoiceClock>,
    snapshot_observer: Option<SnapshotObserver>,
    state: Arc<Mutex<SharedState>>,
    stt_failures: Vec<String>,
    had_final_decision_failure: Arc<AtomicBool>,
}

impl VoicePipeline {
    /// Creates a new pipeline using the default monotonic clock and empty callbacks.
    pub fn new(
        stt: Arc<dyn Stt>,
        decider: Option<Arc<dyn Decider>>,
        config: VoicePipelineConfig,
    ) -> Self {
        Self {
            stt,
            decider,
            config,
            callbacks: VoicePipelineCallbacks::default(),
            clock: Arc::new(MonotonicClock::new()),
            snapshot_observer: None,
            state: Arc::new(Mutex::new(SharedState::new())),
            stt_failures: Vec::new(),
            had_final_decision_failure: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn with_callbacks(mut self, callbacks: VoicePipelineCallbacks) -> Self {
        self.callbacks = callbacks;
        self
    }

    pub fn with_clock(mut self, clock: Arc<dyn VoiceClock>) -> Self {
        self.clock = clock;
        self
    }

    pub fn with_snapshot_observer(mut self, observer: SnapshotObserver) -> Self {
        self.snapshot_observer = Some(observer);
        self
    }

    pub fn config(&self) -> &VoicePipelineConfig {
        &self.config
    }

    /// Snapshot of all events recorded so far (preserved even if `run()` returns an error).
    pub fn events(&self) -> Vec<VoiceEvent> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .events
            .clone()
    }

    /// Sanitized failure reasons for final transcriptions that failed.
    pub fn stt_failures(&self) -> &[String] {
        &self.stt_failures
    }

    /// `true` if any configured decider call on a final transcript failed, timed out, or returned
    /// malformed/incomplete answers during the last `run()`.
    pub fn had_final_decision_failure(&self) -> bool {
        self.had_final_decision_failure.load(Ordering::Acquire)
    }

    /// Evaluates `addressed_to_agent` (and `intent_complete` when `partial` is `true`).
    ///
    /// Returns `(probability, decide_ms)`. `probability` is `Some(1.0)` when no decider is
    /// configured, `None` when the configured decider times out, errors, or fails to answer
    /// every expected `(name, kind)` question exactly once with a valid `[0.0, 1.0]` probability.
    pub async fn addressed(&self, text: &str, partial: bool) -> (Option<f64>, f64) {
        evaluate_addressed(
            self.decider.as_deref(),
            self.config.decider_timeout,
            text,
            partial,
        )
        .await
    }

    /// Runs the voice pipeline over a stream of `(pcm, rate)` chunks.
    ///
    /// Returns all recorded [`VoiceEvent`]s on clean stream completion, or the stream's error
    /// after cancelling any pending partial or early transcription.
    pub async fn run<S>(&mut self, mut chunks: S) -> Result<Vec<VoiceEvent>, BoxError>
    where
        S: Stream<Item = Result<AudioChunk, BoxError>> + Unpin,
    {
        let start = self.clock.now_s();
        self.had_final_decision_failure
            .store(false, Ordering::Release);
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.accept_partials = false;
            st.utterance_gen = st.utterance_gen.wrapping_add(1);
            st.fired = false;
            st.pending_fired = false;
        }

        let mut vad: Option<EnergyVad> = None;
        let mut last_rate = DEFAULT_SAMPLE_RATE_HZ;
        let mut last_partial = 0.0f64;
        let mut pending: Option<PendingPartial> = None;
        let mut early: Option<EarlyTranscriber> = None;

        let result: Result<(), BoxError> = async {
            while let Some(item) = chunks.next().await {
                let chunk = item?;
                last_rate = chunk.rate.max(1);
                let active_vad = vad.get_or_insert_with(|| {
                    EnergyVad::new(last_rate, self.config.vad_config.clone())
                });

                let accept_partials = self
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .accept_partials;
                let pending_idle = pending.as_ref().is_none_or(PendingPartial::is_finished);
                let partial_due = accept_partials
                    && pending_idle
                    && (self.clock.now_s() - last_partial) >= self.config.partial_every_s;

                let vad_events = active_vad.feed(&chunk.pcm, partial_due);
                let has_end = vad_events.iter().any(|e| e.kind == VadEventKind::End);
                let mut fed = false;

                for ev in vad_events {
                    match ev.kind {
                        VadEventKind::Start => {
                            if self.config.early {
                                early = Some(EarlyTranscriber::new(
                                    Arc::clone(&self.stt),
                                    last_rate,
                                    active_vad.noise_db(),
                                    self.config.early_config.clone(),
                                ));
                            }
                            fed = true; // pre-roll chunk, not the trailing pause
                            {
                                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                                st.accept_partials = true;
                                st.utterance_gen = st.utterance_gen.wrapping_add(1);
                                st.fired = false;
                                st.pending_fired = false;
                            }
                            last_partial = self.clock.now_s();
                        }
                        VadEventKind::Speech => {
                            if let Some(observer) = &self.snapshot_observer {
                                observer(ev.pcm.len());
                            }
                            if !has_end {
                                if let Some(e) = early.as_mut()
                                    && !fed
                                {
                                    let snap = ev.pcm.clone();
                                    e.feed(&chunk.pcm, move || snap);
                                    fed = true;
                                }
                                last_partial = self.clock.now_s();
                                let utterance_gen = {
                                    let mut st =
                                        self.state.lock().unwrap_or_else(|e| e.into_inner());
                                    st.pending_fired = false;
                                    st.utterance_gen
                                };
                                if let Some(prev) = pending.take()
                                    && prev.is_finished()
                                {
                                    prev.join().await;
                                }
                                pending = Some(self.spawn_partial(
                                    ev.pcm,
                                    last_rate,
                                    start,
                                    utterance_gen,
                                ));
                            } else if let Some(e) = early.as_mut()
                                && !fed
                            {
                                e.feed(&chunk.pcm, move || ev.pcm);
                                fed = true;
                            }
                        }
                        VadEventKind::End => {
                            if let Some(e) = early.as_mut()
                                && !fed
                            {
                                let snap = ev.pcm.clone();
                                e.feed(&chunk.pcm, move || snap);
                                fed = true;
                            }
                            self.finish_utterance(
                                ev.pcm,
                                last_rate,
                                start,
                                &mut pending,
                                early.take(),
                            )
                            .await;
                        }
                    }
                }

                if let Some(e) = early.as_mut()
                    && !fed
                {
                    e.feed(&chunk.pcm, || active_vad.utterance());
                }
            }

            if let Some(active_vad) = vad.as_mut() {
                for ev in active_vad.flush() {
                    self.finish_utterance(ev.pcm, last_rate, start, &mut pending, early.take())
                        .await;
                }
            }

            if let Some(p) = pending.take() {
                p.join().await;
            }
            Ok(())
        }
        .await;

        // Always cancel dangling work on exit or input error (mirrors Python `finally`).
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.accept_partials = false;
            st.utterance_gen = st.utterance_gen.wrapping_add(1);
        }
        if let Some(p) = pending.take() {
            p.cancel_and_join().await;
        }
        if let Some(mut e) = early.take() {
            e.cancel();
        }

        result?;
        Ok(self.events())
    }

    fn spawn_partial(
        &self,
        pcm: Vec<u8>,
        rate: u32,
        start: f64,
        utterance_gen: u64,
    ) -> PendingPartial {
        let (cancel_tx, mut cancel_rx) = watch::channel(false);
        let stt = Arc::clone(&self.stt);
        let decider = self.decider.clone();
        let clock = Arc::clone(&self.clock);
        let state = Arc::clone(&self.state);
        let on_intent = self.callbacks.on_intent.clone();
        let act_threshold = self.config.act_threshold;
        let min_words = self.config.min_words_for_intent;
        let decider_timeout = self.config.decider_timeout;

        let handle = tokio::spawn(async move {
            let t0 = Instant::now();
            let raw_text = tokio::select! {
                biased;
                _ = cancel_rx.changed() => return,
                res = stt.transcribe(&pcm, rate) => match res {
                    Ok(t) => t,
                    Err(_) => return,
                },
            };
            let text = clean_transcript(&raw_text);
            let stt_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let should_decide = {
                let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                if !st.accept_partials || st.utterance_gen != utterance_gen {
                    return;
                }
                let t = clock.now_s() - start;
                st.events.push(VoiceEvent::new(
                    VoiceEventKind::Partial,
                    text.clone(),
                    t,
                    None,
                    stt_ms,
                    0.0,
                ));
                !st.fired && text.split_whitespace().count() >= min_words
            };

            if !should_decide {
                return;
            }

            let (prob, dms) = tokio::select! {
                biased;
                _ = cancel_rx.changed() => return,
                res = evaluate_addressed(decider.as_deref(), decider_timeout, &text, true) => res,
            };

            let Some(p) = prob else {
                return;
            };
            if p < act_threshold {
                return;
            }

            let fire = {
                let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                if st.accept_partials && st.utterance_gen == utterance_gen && !st.fired {
                    st.fired = true;
                    st.pending_fired = true;
                    let t = clock.now_s() - start;
                    st.events.push(VoiceEvent::new(
                        VoiceEventKind::Intent,
                        text.clone(),
                        t,
                        Some(p),
                        stt_ms,
                        dms,
                    ));
                    true
                } else {
                    false
                }
            };

            if fire && let Some(cb) = on_intent {
                cb(text).await;
            }
        });

        PendingPartial { handle, cancel_tx }
    }

    async fn finish_utterance(
        &mut self,
        pcm: Vec<u8>,
        rate: u32,
        start: f64,
        pending: &mut Option<PendingPartial>,
        early: Option<EarlyTranscriber>,
    ) {
        let pending_fired = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.accept_partials = false;
            st.utterance_gen = st.utterance_gen.wrapping_add(1);
            st.pending_fired
        };

        // Cancel unpublished partials. An intent callback that already started may need the
        // final transcript before it can return, so keep it running.
        if !pending_fired && let Some(p) = pending.take() {
            if p.is_finished() {
                p.join().await;
            } else {
                p.cancel_and_join().await;
            }
        }

        self.finalize_transcript(&pcm, rate, start, early).await;

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.fired = false;
    }

    async fn finalize_transcript(
        &mut self,
        pcm: &[u8],
        rate: u32,
        start: f64,
        mut early: Option<EarlyTranscriber>,
    ) {
        let t0 = Instant::now();
        let early_text = if let Some(e) = early.as_mut() {
            e.take().await
        } else {
            None
        };
        let raw_text = match early_text {
            Some(t) => t,
            None => match self.stt.transcribe(pcm, rate).await {
                Ok(t) => t,
                Err(err) => {
                    let reason = stt_failure_reason(err.as_ref());
                    self.stt_failures.push(reason.clone());
                    let t = self.clock.now_s() - start;
                    self.state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .events
                        .push(VoiceEvent::new(
                            VoiceEventKind::SttError,
                            reason,
                            t,
                            None,
                            0.0,
                            0.0,
                        ));
                    return;
                }
            },
        };
        let text = clean_transcript(&raw_text);
        let stt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if text.is_empty() {
            return;
        }

        let already_fired = self.state.lock().unwrap_or_else(|e| e.into_inner()).fired;
        let (p, dms) = if already_fired {
            (Some(1.0), 0.0)
        } else {
            self.addressed(&text, false).await
        };

        // `p` is `None` only when a configured decider failed, timed out, or returned invalid
        // answers: fail closed so unjudged speech never starts a task.
        if p.is_none() {
            self.had_final_decision_failure
                .store(true, Ordering::Release);
        }
        let kind = if p.is_some_and(|v| v >= self.config.final_accept_threshold) {
            VoiceEventKind::Final
        } else {
            VoiceEventKind::Ignored
        };
        let t = self.clock.now_s() - start;
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .events
            .push(VoiceEvent::new(kind, text.clone(), t, p, stt_ms, dms));

        if kind == VoiceEventKind::Final {
            let emit_intent = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if !st.fired {
                    st.fired = true;
                    true
                } else {
                    false
                }
            };
            if emit_intent && let Some(cb) = &self.callbacks.on_intent {
                cb(text.clone()).await;
            }
            if let Some(cb) = &self.callbacks.on_final {
                cb(text).await;
            }
        }
    }
}

async fn evaluate_addressed(
    decider: Option<&dyn Decider>,
    timeout: Duration,
    text: &str,
    partial: bool,
) -> (Option<f64>, f64) {
    let Some(decider) = decider else {
        return (Some(1.0), 0.0);
    };
    let mut questions = Vec::with_capacity(if partial { 2 } else { 1 });
    questions.push(addressed_to_agent_question());
    if partial {
        questions.push(intent_complete_question());
    }
    let expected_len = questions.len();
    let t0 = Instant::now();
    let outcome = tokio::time::timeout(timeout, decider.decide(&questions, text)).await;
    let probability = match outcome {
        Ok(Ok(answers)) if answers.len() == expected_len => {
            let mut seen_addressed = false;
            let mut seen_complete = false;
            let mut min_p = f64::INFINITY;
            let mut valid = true;
            for ans in &answers {
                if ans.kind != DecisionKind::Predicate {
                    valid = false;
                    break;
                }
                if ans.name == ADDRESSED_TO_AGENT_NAME {
                    if seen_addressed {
                        valid = false;
                        break;
                    }
                    seen_addressed = true;
                } else if partial && ans.name == INTENT_COMPLETE_NAME {
                    if seen_complete {
                        valid = false;
                        break;
                    }
                    seen_complete = true;
                } else {
                    valid = false;
                    break;
                }
                match decision_number(ans.probability, 1.0) {
                    Ok(v) => {
                        if v < min_p {
                            min_p = v;
                        }
                    }
                    Err(_) => {
                        valid = false;
                        break;
                    }
                }
            }
            if valid && seen_addressed && (!partial || seen_complete) {
                Some(min_p)
            } else {
                None
            }
        }
        _ => None,
    };
    (probability, t0.elapsed().as_secs_f64() * 1000.0)
}

// ---------------------------------------------------------------------------
// Tests (mirroring Freefall's voice unit & regression test suites)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicUsize;
    use tokio::sync::Notify;

    const RATE: u32 = 16_000;

    fn pcm_speech(samples: usize) -> Vec<u8> {
        // 0x1f40 = 8000 (~ -12 dBFS)
        let mut out = Vec::with_capacity(samples * 2);
        for _ in 0..samples {
            out.extend_from_slice(&0x1f40i16.to_le_bytes());
        }
        out
    }

    fn pcm_silence(samples: usize) -> Vec<u8> {
        vec![0u8; samples * 2]
    }

    fn answered_addressed(p: Option<f64>) -> DecisionAnswer {
        DecisionAnswer::predicate(ADDRESSED_TO_AGENT_NAME, p)
    }

    fn answered_complete(p: Option<f64>) -> DecisionAnswer {
        DecisionAnswer::predicate(INTENT_COMPLETE_NAME, p)
    }

    struct FixedDecider {
        responses: Mutex<VecDeque<Result<Vec<DecisionAnswer>, BoxError>>>,
        texts: Arc<Mutex<Vec<String>>>,
    }

    impl FixedDecider {
        fn single(answers: Vec<DecisionAnswer>) -> Self {
            Self::sequence(vec![Ok(answers)])
        }

        fn sequence(responses: Vec<Result<Vec<DecisionAnswer>, BoxError>>) -> Self {
            Self {
                responses: Mutex::new(responses.into()),
                texts: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn texts(&self) -> Arc<Mutex<Vec<String>>> {
            Arc::clone(&self.texts)
        }
    }

    impl Decider for FixedDecider {
        fn name(&self) -> &str {
            "fixed"
        }

        fn decide<'a>(
            &'a self,
            _questions: &'a [DecisionQuestion],
            text: &'a str,
        ) -> BoxFuture<'a, Result<Vec<DecisionAnswer>, BoxError>> {
            self.texts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(text.to_owned());
            let next = self
                .responses
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop_front()
                .unwrap_or_else(|| {
                    Err(Box::new(MalformedDecision("no response queued".to_owned())))
                });
            Box::pin(async move { next })
        }
    }

    struct SeqStt {
        outputs: Mutex<VecDeque<Result<String, BoxError>>>,
        calls: Arc<AtomicUsize>,
    }

    impl SeqStt {
        fn new(outputs: Vec<Result<String, BoxError>>) -> Self {
            Self {
                outputs: Mutex::new(outputs.into()),
                calls: Arc::new(AtomicUsize::new(0)),
            }
        }
    }

    impl Stt for SeqStt {
        fn name(&self) -> &str {
            "seq"
        }

        fn transcribe<'a>(
            &'a self,
            _pcm: &'a [u8],
            _rate: u32,
        ) -> BoxFuture<'a, Result<String, BoxError>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let next = self
                .outputs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop_front()
                .unwrap_or_else(|| Ok(String::new()));
            Box::pin(async move { next })
        }
    }

    struct ManualClock {
        tick: Arc<Mutex<f64>>,
    }

    impl VoiceClock for ManualClock {
        fn now_s(&self) -> f64 {
            *self.tick.lock().unwrap_or_else(|e| e.into_inner())
        }
    }

    struct CancelFlagGuard(Arc<AtomicBool>);
    impl Drop for CancelFlagGuard {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn rms_dbfs_handles_empty_odd_silence_and_loud() {
        assert_eq!(rms_dbfs(&[]), MIN_DBFS);
        assert_eq!(rms_dbfs(&[0x7f]), MIN_DBFS);
        assert_eq!(rms_dbfs(&pcm_silence(100)), MIN_DBFS);
        let speech_db = rms_dbfs(&pcm_speech(100));
        assert!(speech_db > -20.0 && speech_db < -10.0, "got {speech_db}");
    }

    #[test]
    fn clean_transcript_drops_noise_tags_and_preserves_dictated_brackets() {
        assert_eq!(clean_transcript("[BLANK_AUDIO]"), "");
        assert_eq!(clean_transcript(" [ Silence ] "), "");
        assert_eq!(clean_transcript("(coughing)"), "");
        assert_eq!(clean_transcript("[gunshot]"), "");
        assert_eq!(clean_transcript("*cough*"), "");
        assert_eq!(clean_transcript("♪ ♪"), "");
        assert_eq!(clean_transcript("..."), "");
        assert_eq!(clean_transcript(""), "");
        assert_eq!(clean_transcript("(2)"), "");
        assert_eq!(
            clean_transcript("Open the notes. [BLANK_AUDIO]"),
            "Open the notes."
        );
        assert_eq!(clean_transcript("translate (hello)"), "translate (hello)");
        assert_eq!(
            clean_transcript("search for (2024) revenue"),
            "search for (2024) revenue"
        );
        assert_eq!(clean_transcript("open （音楽） now"), "open now");
        assert_eq!(clean_transcript("افتح الملاحظات"), "افتح الملاحظات");
    }

    #[test]
    fn stt_failure_reason_sanitizes_without_leaking_body() {
        assert_eq!(stt_failure_reason(&SttError::timeout()), "timed out");
        assert_eq!(
            stt_failure_reason(&SttError::connect_error()),
            "no server answered"
        );
        assert_eq!(
            stt_failure_reason(&SttError::transport_error()),
            "network error"
        );
        assert_eq!(stt_failure_reason(&SttError::http_status(429)), "HTTP 429");
        assert_eq!(
            stt_failure_reason(&SttError::missing_api_key()),
            "no API key"
        );

        let with_body = TranscriptionFailed::new("STT HTTP 503: secret provider transcript");
        assert_eq!(stt_failure_reason(&with_body), "HTTP 503");
        assert!(!stt_failure_reason(&with_body).contains("secret"));

        let missing_key = TranscriptionFailed::new("no API key for STT openai:whisper");
        assert_eq!(stt_failure_reason(&missing_key), "no API key");

        let generic = TranscriptionFailed::new("something opaque");
        assert_eq!(stt_failure_reason_for(&generic), "TranscriptionFailed");
    }

    #[test]
    fn decision_number_validates_bounds_and_finiteness() {
        assert_eq!(decision_number(Some(0.0), 1.0).unwrap(), 0.0);
        assert_eq!(decision_number(Some(0.75), 1.0).unwrap(), 0.75);
        assert_eq!(decision_number(Some(1.0), 1.0).unwrap(), 1.0);
        assert!(decision_number(None, 1.0).is_err());
        assert!(decision_number(Some(f64::NAN), 1.0).is_err());
        assert!(decision_number(Some(f64::INFINITY), 1.0).is_err());
        assert!(decision_number(Some(-0.01), 1.0).is_err());
        assert!(decision_number(Some(1.1), 1.0).is_err());
    }

    #[tokio::test]
    async fn voice_requires_one_probability_per_question() {
        let addressed = answered_addressed(Some(0.95));
        let complete = answered_complete(Some(0.8));
        let wrong_kind = DecisionAnswer {
            name: INTENT_COMPLETE_NAME.to_owned(),
            kind: DecisionKind::Score,
            probability: Some(0.9),
            choice: None,
            probabilities: None,
            score: None,
            latency_ms: 0.0,
            backend: String::new(),
            confidence: None,
        };

        let cases: Vec<(Vec<DecisionAnswer>, bool, Option<f64>)> = vec![
            (vec![addressed.clone()], true, None),
            (vec![addressed.clone(), addressed.clone()], true, None),
            (
                vec![addressed.clone(), complete.clone(), complete.clone()],
                true,
                None,
            ),
            (vec![addressed.clone(), answered_complete(None)], true, None),
            (
                vec![addressed.clone(), answered_complete(Some(f64::NAN))],
                true,
                None,
            ),
            (vec![addressed.clone(), wrong_kind], true, None),
            (vec![complete.clone()], false, None),
            (vec![answered_addressed(Some(1.1))], false, None),
            (vec![answered_addressed(Some(0.0))], false, Some(0.0)),
            (vec![complete, addressed], true, Some(0.8)),
        ];

        for (answers, partial, expected) in cases {
            let stt: Arc<dyn Stt> = Arc::new(FakeStt::new(""));
            let decider: Arc<dyn Decider> = Arc::new(FixedDecider::single(answers.clone()));
            let pipe = VoicePipeline::new(stt, Some(decider), VoicePipelineConfig::default());
            let (prob, _ms) = pipe.addressed("open my notes app", partial).await;
            assert_eq!(prob, expected, "answers={answers:?} partial={partial}");
        }
    }

    #[tokio::test]
    async fn incomplete_partial_leaves_final_transcript_to_be_judged() {
        for addressed in [false, true] {
            let partial = "open my notes app";
            let final_text = if addressed {
                "open my notes app please"
            } else {
                "open my notes app is what she said"
            };
            let verdict = answered_addressed(Some(if addressed { 0.9 } else { 0.1 }));
            let decider_impl = Arc::new(FixedDecider::sequence(vec![
                Ok(vec![answered_complete(Some(0.8))]),
                Ok(vec![verdict]),
            ]));
            let decider_texts = decider_impl.texts();
            let decider: Arc<dyn Decider> = decider_impl;
            let stt: Arc<dyn Stt> = Arc::new(SeqStt::new(vec![
                Ok(partial.to_owned()),
                Ok(final_text.to_owned()),
            ]));

            let intents = Arc::new(Mutex::new(Vec::new()));
            let finals = Arc::new(Mutex::new(Vec::new()));
            let i_cb = Arc::clone(&intents);
            let f_cb = Arc::clone(&finals);

            let mut pipe = VoicePipeline::new(
                stt,
                Some(decider),
                VoicePipelineConfig {
                    partial_every_s: 0.0,
                    ..Default::default()
                },
            )
            .with_callbacks(
                VoicePipelineCallbacks::new()
                    .with_on_intent_sync(move |t| {
                        i_cb.lock().unwrap().push(t);
                    })
                    .with_on_final_sync(move |t| {
                        f_cb.lock().unwrap().push(t);
                    }),
            );

            let stream = futures_util::stream::unfold(0u8, move |step| {
                async move {
                    match step {
                        0 | 1 => Some((Ok(AudioChunk::new(pcm_speech(1440), RATE)), step + 1)),
                        2 => {
                            // Let the partial task run before end-of-speech silence arrives.
                            tokio::time::sleep(Duration::from_millis(20)).await;
                            Some((Ok(AudioChunk::new(pcm_silence(8000), RATE)), step + 1))
                        }
                        _ => None,
                    }
                }
            });
            let stream = Box::pin(stream);
            pipe.run(stream).await.unwrap();

            assert_eq!(
                *decider_texts.lock().unwrap(),
                vec![partial.to_owned(), final_text.to_owned()]
            );
            let expected = if addressed {
                vec![final_text.to_owned()]
            } else {
                Vec::new()
            };
            assert_eq!(*intents.lock().unwrap(), expected);
            assert_eq!(*finals.lock().unwrap(), expected);
        }
    }

    #[tokio::test]
    async fn late_partial_cannot_emit_intent_after_final() {
        struct DelayedPartialStt {
            started: Arc<Notify>,
            resume: Arc<Notify>,
            calls: AtomicUsize,
        }

        impl Stt for DelayedPartialStt {
            fn name(&self) -> &str {
                "delayed"
            }

            fn transcribe<'a>(
                &'a self,
                _pcm: &'a [u8],
                _rate: u32,
            ) -> BoxFuture<'a, Result<String, BoxError>> {
                let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
                let started = Arc::clone(&self.started);
                let resume = Arc::clone(&self.resume);
                Box::pin(async move {
                    if call != 1 {
                        return Ok("the final verified transcript".to_owned());
                    }
                    started.notify_one();
                    resume.notified().await;
                    Ok("an outdated partial transcript".to_owned())
                })
            }
        }

        let started = Arc::new(Notify::new());
        let resume = Arc::new(Notify::new());
        let stt: Arc<dyn Stt> = Arc::new(DelayedPartialStt {
            started: Arc::clone(&started),
            resume: Arc::clone(&resume),
            calls: AtomicUsize::new(0),
        });
        let intents = Arc::new(Mutex::new(Vec::new()));
        let finals = Arc::new(Mutex::new(Vec::new()));
        let i_cb = Arc::clone(&intents);
        let f_cb = Arc::clone(&finals);

        let mut pipe = VoicePipeline::new(
            stt,
            None,
            VoicePipelineConfig {
                partial_every_s: 0.0,
                ..Default::default()
            },
        )
        .with_callbacks(
            VoicePipelineCallbacks::new()
                .with_on_intent_sync(move |t| i_cb.lock().unwrap().push(t))
                .with_on_final_sync(move |t| f_cb.lock().unwrap().push(t)),
        );

        let stream = Box::pin(futures_util::stream::unfold(0u8, move |step| {
            let started = Arc::clone(&started);
            let resume = Arc::clone(&resume);
            async move {
                match step {
                    0 | 1 => Some((Ok(AudioChunk::new(pcm_speech(1440), RATE)), step + 1)),
                    2 => {
                        started.notified().await;
                        resume.notify_one();
                        Some((Ok(AudioChunk::new(pcm_silence(8000), RATE)), step + 1))
                    }
                    _ => None,
                }
            }
        }));

        let events = pipe.run(stream).await.unwrap();
        assert_eq!(
            *intents.lock().unwrap(),
            vec!["the final verified transcript".to_owned()]
        );
        assert_eq!(
            *finals.lock().unwrap(),
            vec!["the final verified transcript".to_owned()]
        );
        assert_eq!(
            events.iter().map(|e| e.kind).collect::<Vec<_>>(),
            vec![VoiceEventKind::Final]
        );
    }

    #[tokio::test]
    async fn input_failure_cancels_pending_partial() {
        struct HangingStt {
            started: Arc<Notify>,
            cancelled: Arc<AtomicBool>,
        }

        impl Stt for HangingStt {
            fn name(&self) -> &str {
                "hanging"
            }

            fn transcribe<'a>(
                &'a self,
                _pcm: &'a [u8],
                _rate: u32,
            ) -> BoxFuture<'a, Result<String, BoxError>> {
                let started = Arc::clone(&self.started);
                let cancelled = Arc::clone(&self.cancelled);
                Box::pin(async move {
                    let _guard = CancelFlagGuard(cancelled);
                    started.notify_one();
                    std::future::pending::<()>().await;
                    Ok(String::new())
                })
            }
        }

        let started = Arc::new(Notify::new());
        let cancelled = Arc::new(AtomicBool::new(false));
        let stt: Arc<dyn Stt> = Arc::new(HangingStt {
            started: Arc::clone(&started),
            cancelled: Arc::clone(&cancelled),
        });

        let mut pipe = VoicePipeline::new(
            stt,
            None,
            VoicePipelineConfig {
                partial_every_s: 0.0,
                ..Default::default()
            },
        );

        let stream = Box::pin(futures_util::stream::unfold(0u8, move |step| {
            let started = Arc::clone(&started);
            async move {
                match step {
                    0 | 1 => Some((Ok(AudioChunk::new(pcm_speech(1440), RATE)), step + 1)),
                    2 => {
                        started.notified().await;
                        Some((
                            Err(Box::new(std::io::Error::other("synthetic input failure"))
                                as BoxError),
                            step + 1,
                        ))
                    }
                    _ => None,
                }
            }
        }));

        let err = pipe.run(stream).await.unwrap_err();
        assert!(err.to_string().contains("synthetic input failure"));
        assert!(cancelled.load(Ordering::SeqCst));
        assert!(pipe.events().is_empty());
    }

    #[tokio::test]
    async fn running_intent_callback_can_receive_final_before_finishing() {
        let intent_started = Arc::new(Notify::new());
        let final_seen = Arc::new(Notify::new());
        let intent_done = Arc::new(AtomicBool::new(false));

        let is_cb = Arc::clone(&intent_started);
        let fs_cb = Arc::clone(&final_seen);
        let id_cb = Arc::clone(&intent_done);
        let fs_final = Arc::clone(&final_seen);

        let stt: Arc<dyn Stt> = Arc::new(SeqStt::new(vec![
            Ok("open the notes app".to_owned()),
            Ok("open the notes app now".to_owned()),
        ]));

        let mut pipe = VoicePipeline::new(
            stt,
            None,
            VoicePipelineConfig {
                partial_every_s: 0.0,
                ..Default::default()
            },
        )
        .with_callbacks(
            VoicePipelineCallbacks::new()
                .with_on_intent(move |_| {
                    let is_cb = Arc::clone(&is_cb);
                    let fs_cb = Arc::clone(&fs_cb);
                    let id_cb = Arc::clone(&id_cb);
                    async move {
                        is_cb.notify_one();
                        fs_cb.notified().await;
                        id_cb.store(true, Ordering::SeqCst);
                    }
                })
                .with_on_final_sync(move |_| fs_final.notify_one()),
        );

        let stream = Box::pin(futures_util::stream::unfold(0u8, move |step| {
            let intent_started = Arc::clone(&intent_started);
            async move {
                match step {
                    0 | 1 => Some((Ok(AudioChunk::new(pcm_speech(1440), RATE)), step + 1)),
                    2 => {
                        intent_started.notified().await;
                        Some((Ok(AudioChunk::new(pcm_silence(8000), RATE)), step + 1))
                    }
                    _ => None,
                }
            }
        }));

        pipe.run(stream).await.unwrap();
        assert!(intent_done.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn cancelled_decision_cannot_start_request() {
        struct HangingDecider {
            waiting: Arc<Notify>,
            cancelled: Arc<AtomicBool>,
            judged: Arc<Mutex<Vec<String>>>,
        }

        impl Decider for HangingDecider {
            fn name(&self) -> &str {
                "hanging"
            }

            fn decide<'a>(
                &'a self,
                questions: &'a [DecisionQuestion],
                text: &'a str,
            ) -> BoxFuture<'a, Result<Vec<DecisionAnswer>, BoxError>> {
                self.judged.lock().unwrap().push(text.to_owned());
                let waiting = Arc::clone(&self.waiting);
                let cancelled = Arc::clone(&self.cancelled);
                let text = text.to_owned();
                let qs = questions.to_vec();
                Box::pin(async move {
                    if text == "open my notes app" {
                        let _guard = CancelFlagGuard(cancelled);
                        waiting.notify_one();
                        std::future::pending::<()>().await;
                    }
                    Ok(qs
                        .into_iter()
                        .map(|q| DecisionAnswer::predicate(q.name, Some(0.05)))
                        .collect())
                })
            }
        }

        let waiting = Arc::new(Notify::new());
        let cancelled = Arc::new(AtomicBool::new(false));
        let judged = Arc::new(Mutex::new(Vec::new()));
        let decider: Arc<dyn Decider> = Arc::new(HangingDecider {
            waiting: Arc::clone(&waiting),
            cancelled: Arc::clone(&cancelled),
            judged: Arc::clone(&judged),
        });
        let stt: Arc<dyn Stt> = Arc::new(SeqStt::new(vec![
            Ok("open my notes app".to_owned()),
            Ok("open my notes app is what she said".to_owned()),
        ]));
        let intents = Arc::new(Mutex::new(Vec::new()));
        let finals = Arc::new(Mutex::new(Vec::new()));
        let i_cb = Arc::clone(&intents);
        let f_cb = Arc::clone(&finals);

        let mut pipe = VoicePipeline::new(
            stt,
            Some(decider),
            VoicePipelineConfig {
                partial_every_s: 0.0,
                ..Default::default()
            },
        )
        .with_callbacks(
            VoicePipelineCallbacks::new()
                .with_on_intent_sync(move |t| i_cb.lock().unwrap().push(t))
                .with_on_final_sync(move |t| f_cb.lock().unwrap().push(t)),
        );

        let stream = Box::pin(futures_util::stream::unfold(0u8, move |step| {
            let waiting = Arc::clone(&waiting);
            async move {
                match step {
                    0 | 1 => Some((Ok(AudioChunk::new(pcm_speech(1440), RATE)), step + 1)),
                    2 => {
                        waiting.notified().await;
                        Some((Ok(AudioChunk::new(pcm_silence(8000), RATE)), step + 1))
                    }
                    _ => None,
                }
            }
        }));

        pipe.run(stream).await.unwrap();
        assert!(cancelled.load(Ordering::SeqCst));
        assert!(intents.lock().unwrap().is_empty());
        assert!(finals.lock().unwrap().is_empty());
        assert_eq!(
            judged.lock().unwrap().last().map(String::as_str),
            Some("open my notes app is what she said")
        );
    }

    #[tokio::test]
    async fn each_new_utterance_can_still_start_early() {
        let early = Arc::new(Notify::new());
        let early_cb = Arc::clone(&early);
        let stt: Arc<dyn Stt> = Arc::new(FakeStt::new("scroll"));

        let mut pipe = VoicePipeline::new(
            stt,
            None,
            VoicePipelineConfig {
                partial_every_s: 0.0,
                min_words_for_intent: 1,
                ..Default::default()
            },
        )
        .with_callbacks(
            VoicePipelineCallbacks::new().with_on_intent_sync(move |_| early_cb.notify_one()),
        );

        let stream = Box::pin(futures_util::stream::unfold(0u8, move |step| {
            let early = Arc::clone(&early);
            async move {
                match step {
                    0 | 1 | 3 | 4 => Some((Ok(AudioChunk::new(pcm_speech(1440), RATE)), step + 1)),
                    2 | 5 => {
                        early.notified().await;
                        Some((Ok(AudioChunk::new(pcm_silence(8000), RATE)), step + 1))
                    }
                    _ => None,
                }
            }
        }));

        let events = pipe.run(stream).await.unwrap();
        let kinds: Vec<VoiceEventKind> = events
            .into_iter()
            .map(|e| e.kind)
            .filter(|&k| k != VoiceEventKind::Partial)
            .collect();
        assert_eq!(
            kinds,
            vec![
                VoiceEventKind::Intent,
                VoiceEventKind::Final,
                VoiceEventKind::Intent,
                VoiceEventKind::Final,
            ]
        );
    }

    #[tokio::test]
    async fn pipeline_requests_snapshots_only_when_partial_can_start() {
        for blocked in [false, true] {
            for trailing_silence in [false, true] {
                struct RecordingStt {
                    blocked: bool,
                    requests: Arc<Mutex<Vec<usize>>>,
                }

                impl Stt for RecordingStt {
                    fn name(&self) -> &str {
                        "recording"
                    }

                    fn transcribe<'a>(
                        &'a self,
                        pcm: &'a [u8],
                        _rate: u32,
                    ) -> BoxFuture<'a, Result<String, BoxError>> {
                        let count = {
                            let mut r = self.requests.lock().unwrap();
                            r.push(pcm.len());
                            r.len()
                        };
                        let should_block = self.blocked && count == 1;
                        Box::pin(async move {
                            if should_block {
                                std::future::pending::<()>().await;
                            }
                            Ok("speech".to_owned())
                        })
                    }
                }

                let tick = Arc::new(Mutex::new(0.0f64));
                let requests = Arc::new(Mutex::new(Vec::new()));
                let snapshots = Arc::new(Mutex::new(Vec::new()));
                let finals = Arc::new(Mutex::new(Vec::new()));
                let snap_cb = Arc::clone(&snapshots);
                let final_cb = Arc::clone(&finals);

                let stt: Arc<dyn Stt> = Arc::new(RecordingStt {
                    blocked,
                    requests: Arc::clone(&requests),
                });

                let mut pipe = VoicePipeline::new(
                    stt,
                    None,
                    VoicePipelineConfig {
                        partial_every_s: 3.0,
                        ..Default::default()
                    },
                )
                .with_clock(Arc::new(ManualClock {
                    tick: Arc::clone(&tick),
                }))
                .with_snapshot_observer(Arc::new(move |len| snap_cb.lock().unwrap().push(len)))
                .with_callbacks(
                    VoicePipelineCallbacks::new()
                        .with_on_final_sync(move |t| final_cb.lock().unwrap().push(t)),
                );

                let speech = pcm_speech(1600);
                let speech_len = speech.len();
                let silence = pcm_silence(8000);
                let silence_len = silence.len();

                let stream = Box::pin(futures_util::stream::unfold(0u8, move |step| {
                    let tick = Arc::clone(&tick);
                    let speech = speech.clone();
                    let silence = silence.clone();
                    async move {
                        if step < 11 {
                            *tick.lock().unwrap() += 1.0;
                            tokio::task::yield_now().await;
                            return Some((Ok(AudioChunk::new(speech, RATE)), step + 1));
                        }
                        if step == 11 && trailing_silence {
                            *tick.lock().unwrap() += 1.0;
                            tokio::task::yield_now().await;
                            return Some((Ok(AudioChunk::new(silence, RATE)), step + 1));
                        }
                        None
                    }
                }));

                pipe.run(stream).await.unwrap();

                let expected_partials = if blocked {
                    vec![speech_len * 4]
                } else {
                    vec![speech_len * 4, speech_len * 7, speech_len * 10]
                };
                let mut expected_requests = expected_partials.clone();
                expected_requests
                    .push(speech_len * 11 + if trailing_silence { silence_len } else { 0 });

                assert_eq!(
                    *requests.lock().unwrap(),
                    expected_requests,
                    "blocked={blocked} trailing_silence={trailing_silence}"
                );
                assert_eq!(
                    *snapshots.lock().unwrap(),
                    expected_partials,
                    "blocked={blocked} trailing_silence={trailing_silence}"
                );
                assert_eq!(*finals.lock().unwrap(), vec!["speech".to_owned()]);
            }
        }
    }

    #[tokio::test]
    async fn failed_decision_fails_closed_without_blocking_later_utterance() {
        let decider: Arc<dyn Decider> = Arc::new(FixedDecider::sequence(vec![
            Err(Box::new(VoiceDecisionFailed::new("backend error"))),
            Ok(vec![answered_addressed(Some(1.0))]),
        ]));
        let stt: Arc<dyn Stt> = Arc::new(SeqStt::new(vec![
            Ok("private transcript".to_owned()),
            Ok("next request".to_owned()),
        ]));
        let finals = Arc::new(Mutex::new(Vec::new()));
        let f_cb = Arc::clone(&finals);

        let mut pipe = VoicePipeline::new(stt, Some(decider), VoicePipelineConfig::default())
            .with_callbacks(
                VoicePipelineCallbacks::new()
                    .with_on_final_sync(move |t| f_cb.lock().unwrap().push(t)),
            );

        let chunks = vec![
            Ok(AudioChunk::new(pcm_speech(4800), RATE)),
            Ok(AudioChunk::new(pcm_silence(9600), RATE)),
            Ok(AudioChunk::new(pcm_speech(4800), RATE)),
            Ok(AudioChunk::new(pcm_silence(9600), RATE)),
        ];
        let events = pipe
            .run(Box::pin(futures_util::stream::iter(chunks)))
            .await
            .unwrap();

        assert!(pipe.had_final_decision_failure());
        assert!(pipe.stt_failures().is_empty());
        assert_eq!(*finals.lock().unwrap(), vec!["next request".to_owned()]);
        assert_eq!(
            events
                .iter()
                .filter(|e| e.kind != VoiceEventKind::Partial)
                .map(|e| e.kind)
                .collect::<Vec<_>>(),
            vec![VoiceEventKind::Ignored, VoiceEventKind::Final]
        );
    }

    #[tokio::test]
    async fn final_stt_error_records_sanitized_reason_only() {
        let stt: Arc<dyn Stt> = Arc::new(SeqStt::new(vec![Err(Box::new(
            TranscriptionFailed::new("STT HTTP 502: raw upstream payload"),
        ))]));
        let mut pipe = VoicePipeline::new(stt, None, VoicePipelineConfig::default());
        let chunks = vec![
            Ok(AudioChunk::new(pcm_speech(4800), RATE)),
            Ok(AudioChunk::new(pcm_silence(9600), RATE)),
        ];
        let events = pipe
            .run(Box::pin(futures_util::stream::iter(chunks)))
            .await
            .unwrap();

        assert!(!pipe.had_final_decision_failure());
        assert_eq!(pipe.stt_failures(), &["HTTP 502".to_owned()]);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].kind, VoiceEventKind::SttError);
        assert_eq!(events[0].text, "HTTP 502");
    }

    #[tokio::test]
    async fn early_transcriber_uses_result_on_clean_hangover_and_discards_on_resume() {
        // Case 1: clean hangover uses early transcript.
        let stt_calls = Arc::new(AtomicUsize::new(0));
        let stt: Arc<dyn Stt> = Arc::new(SeqStt {
            outputs: Mutex::new(VecDeque::from([Ok("early transcript".to_owned())])),
            calls: Arc::clone(&stt_calls),
        });
        let mut early = EarlyTranscriber::new(
            stt,
            RATE,
            DEFAULT_NOISE_DB,
            EarlyTranscriberConfig::default(),
        );
        let speech = pcm_speech(4800); // 300 ms
        let pause = pcm_silence(4800); // 300 ms (> 250 ms)
        early.feed(&speech, || speech.clone());
        assert_eq!(early.stats().started, 0);
        early.feed(&pause, || [speech.clone(), pause.clone()].concat());
        assert_eq!(early.stats().started, 1);
        let taken = early.take().await;
        assert_eq!(taken.as_deref(), Some("early transcript"));
        assert_eq!(early.stats().used, 1);
        assert_eq!(stt_calls.load(Ordering::SeqCst), 1);

        // Case 2: speech resuming after early start discards it.
        let stt2: Arc<dyn Stt> = Arc::new(SeqStt::new(vec![Ok("incomplete".to_owned())]));
        let mut early2 = EarlyTranscriber::new(
            stt2,
            RATE,
            DEFAULT_NOISE_DB,
            EarlyTranscriberConfig::default(),
        );
        early2.feed(&speech, || speech.clone());
        early2.feed(&pause, || speech.clone());
        assert_eq!(early2.stats().started, 1);
        early2.feed(&pcm_speech(960), || speech.clone());
        assert_eq!(early2.stats().discarded, 1);
        assert!(early2.take().await.is_none());

        // Case 3: incomplete trailing voiced window discards the early run.
        let stt3: Arc<dyn Stt> = Arc::new(SeqStt::new(vec![Ok("missing tail".to_owned())]));
        let mut early3 = EarlyTranscriber::new(
            stt3,
            RATE,
            DEFAULT_NOISE_DB,
            EarlyTranscriberConfig::default(),
        );
        early3.feed(&speech, || speech.clone());
        early3.feed(&pause, || speech.clone());
        early3.feed(&pcm_speech(160), || speech.clone()); // 10 ms < 30 ms window
        assert!(early3.take().await.is_none());
        assert_eq!(early3.stats().discarded, 1);
    }

    #[test]
    fn energy_vad_noise_escape_closes_steady_hum_and_raises_floor() {
        let mut vad = EnergyVad::new(RATE, VadConfig::default());
        let loud = pcm_speech(2400); // 150 ms
        let evs = vad.feed(&loud, true);
        assert_eq!(evs[0].kind, VadEventKind::Start);

        // Steady hum at ~-30 dBFS (amplitude 1036), >10 dB below peak (~-12 dBFS).
        let mut hum = Vec::with_capacity(4800 * 2);
        for _ in 0..4800 {
            hum.extend_from_slice(&1036i16.to_le_bytes());
        }
        let mut saw_end = false;
        for _ in 0..4 {
            for ev in vad.feed(&hum, false) {
                if ev.kind == VadEventKind::End {
                    saw_end = true;
                }
            }
        }
        assert!(saw_end);
        assert!(vad.noise_db() > -35.0);
    }

    #[test]
    fn energy_vad_flush_and_preroll() {
        let mut vad = EnergyVad::new(RATE, VadConfig::default());
        assert!(vad.flush().is_empty());
        let pre = pcm_silence(320);
        assert!(vad.feed(&pre, false).is_empty());
        let speech = pcm_speech(1600);
        let evs = vad.feed(&speech, false);
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].kind, VadEventKind::Start);
        let flushed = vad.flush();
        assert_eq!(flushed.len(), 1);
        assert_eq!(flushed[0].kind, VadEventKind::End);
        assert_eq!(flushed[0].pcm.len(), pre.len() + speech.len());
    }

    #[test]
    fn event_kind_serde_matches_freefall_names() {
        let ev = VoiceEvent::new(VoiceEventKind::SttError, "HTTP 500", 1.25, None, 10.0, 0.0);
        let json = serde_json::to_string(&ev).unwrap();
        assert!(json.contains("\"kind\":\"stt_error\""));
        let decoded: VoiceEvent = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, ev);
    }

    #[tokio::test]
    async fn voice_pipeline_with_early_enabled_uses_early_transcript() {
        let calls = Arc::new(AtomicUsize::new(0));
        let stt: Arc<dyn Stt> = Arc::new(SeqStt {
            outputs: Mutex::new(VecDeque::from([Ok("hello world".to_owned())])),
            calls: Arc::clone(&calls),
        });
        let mut pipe = VoicePipeline::new(
            stt,
            None,
            VoicePipelineConfig {
                early: true,
                partial_every_s: 99.0,
                ..Default::default()
            },
        );
        let chunks = vec![
            Ok(AudioChunk::new(pcm_speech(3200), RATE)),
            Ok(AudioChunk::new(pcm_speech(3200), RATE)),
            Ok(AudioChunk::new(pcm_silence(4800), RATE)),
            Ok(AudioChunk::new(pcm_silence(4800), RATE)),
        ];
        let events = pipe
            .run(Box::pin(futures_util::stream::iter(chunks)))
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].kind, VoiceEventKind::Final);
        assert_eq!(events[0].text, "hello world");
    }
}
