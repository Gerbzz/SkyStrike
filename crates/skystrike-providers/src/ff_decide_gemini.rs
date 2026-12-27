//! Pure-Rust Google Gemini Decisions API client (`gemini-decision[:<model>]`).
//!
//! Clean-room rewrite of Freefall's `decide/gemini_decisions.py` along with the
//! shared decider contract types and validation from `decide/base.py`,
//! `decide/structured.py`, and `parse_retry_after` from `providers/base.py`.
//!
//! Sends one `POST /v1beta/decisions` request per shared observation:
//!
//! ```json
//! {
//!   "model": "gemini-decision-2",
//!   "input": [
//!     {"type": "text", "text": "...\n"},
//!     {"type": "image", "data": "<base64>", "mime_type": "image/jpeg"}
//!   ],
//!   "questions": {
//!     "<key>": {
//!       "type": "noul" | "choice" | "score",
//!       "instructions": "...",
//!       "criteria": ...
//!     }
//!   }
//! }
//! ```
//!
//! The reply's `answers` object is keyed by the same question names:
//! - A `noul` answer has `noul` (`P(true)`) and optional `confidence`.
//! - A `choice` answer has `choice` (an option id), optional `probabilities`,
//!   and optional `confidence`.
//! - A `score` answer has `score` (expected level in `0..=levels-1`), optional
//!   `probabilities` per level index, and optional `confidence`.
//!
//! Only input tokens are billed; output tokens are always 0.
//!
//! Security & fail-closed guarantees:
//! - Any unusable reply (non-408/429 4xx HTTP status, invalid JSON, blocked
//!   input, missing/wrong/incomplete/duplicate/out-of-range answers) yields
//!   [`GeminiDecisionError::MalformedDecision`] so the safety gate asks the
//!   user instead of falling back to an offline check.
//! - Transient statuses (`408`, `429`, `>= 500`) and transport/timeout errors
//!   yield [`GeminiDecisionError::Provider`].
//! - Errors and `Debug` output never echo the reply body, request URL, or API key.

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use reqwest::header::{HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use thiserror::Error;

/// Default Gemini Decisions model identifier.
pub const MODEL: &str = "gemini-decision-2";

/// Supported Gemini Decisions model identifiers.
pub const MODELS: &[&str] = &["gemini-decision-2", "gemini-decision-1"];

/// Default Google Generative Language API v1beta base URL.
pub const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Total request timeout for a single Decisions API call (matches `httpx.Timeout(30.0)`).
pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// TCP/TLS connect timeout for a single Decisions API call (matches `connect=10.0`).
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum allowed length for a Gemini Decisions question key.
pub const MAX_QUESTION_NAME_LEN: usize = 64;

/// Minimum allowed number of levels for a score question.
pub const MIN_SCORE_LEVELS: u8 = 2;

/// Maximum allowed number of levels for a score question.
pub const MAX_SCORE_LEVELS: u8 = 10;

/// Default number of levels for a score question when omitted.
pub const DEFAULT_SCORE_LEVELS: u8 = 5;

const API_KEY_HEADER: &str = "x-goog-api-key";
const MODEL_PREFIX: &str = "models/";

/// Errors produced by Gemini Decisions validation, transport, or reply parsing.
///
/// Error messages never contain response bodies, URLs, or API keys.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum GeminiDecisionError {
    /// Caller supplied invalid configuration, model name, or questions.
    #[error("{0}")]
    InvalidInput(String),
    /// Neither explicit configuration nor environment provided a Gemini API key.
    #[error("no Gemini API key (set GEMINI_API_KEY)")]
    MissingApiKey,
    /// Backend answered, but with nothing usable (fail closed).
    #[error("{0}")]
    MalformedDecision(String),
    /// Backend was busy, rate-limited, down, or unreachable.
    #[error("{message}")]
    Provider {
        status: Option<u16>,
        retry_after: Option<f64>,
        message: String,
    },
}

impl GeminiDecisionError {
    /// Returns `true` if this error represents an unusable/blocked reply that
    /// must fail closed instead of falling back to an offline check.
    pub fn is_malformed(&self) -> bool {
        matches!(self, Self::MalformedDecision(_))
    }

    /// Returns `true` if the failure is a transient HTTP status (`408`, `429`,
    /// `>= 500`) or transport error where retrying may succeed.
    pub fn is_retryable(&self) -> bool {
        match self {
            Self::Provider { status: None, .. } => true,
            Self::Provider {
                status: Some(code), ..
            } => *code == 408 || *code == 429 || *code >= 500,
            _ => false,
        }
    }

    /// Returns the HTTP status code when the error came from an HTTP response.
    pub fn status(&self) -> Option<u16> {
        match self {
            Self::Provider { status, .. } => *status,
            _ => None,
        }
    }

    /// Returns the parsed `Retry-After` delay in seconds, if present.
    pub fn retry_after(&self) -> Option<f64> {
        match self {
            Self::Provider { retry_after, .. } => *retry_after,
            _ => None,
        }
    }
}

impl From<GeminiDecisionError> for crate::ProviderError {
    fn from(err: GeminiDecisionError) -> Self {
        match err {
            GeminiDecisionError::InvalidInput(_) | GeminiDecisionError::MissingApiKey => {
                Self::Config(err.to_string())
            }
            GeminiDecisionError::MalformedDecision(_) | GeminiDecisionError::Provider { .. } => {
                Self::Transport(err.to_string())
            }
        }
    }
}

/// Kind of bounded judgment requested from a decider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuestionKind {
    /// Binary truth probability (`0.0..=1.0`); sent as `"noul"` on Gemini Decisions.
    Predicate,
    /// Single selection from a fixed list of distinct options.
    Choice,
    /// Expected ordinal level (`0.0..=(levels - 1)`).
    Score,
}

impl QuestionKind {
    /// Returns the logical decider kind string (`"predicate"`, `"choice"`, or `"score"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Predicate => "predicate",
            Self::Choice => "choice",
            Self::Score => "score",
        }
    }

    /// Returns the wire-format type expected by Gemini Decisions (`"noul"`, `"choice"`, `"score"`).
    pub fn wire_type(self) -> &'static str {
        match self {
            Self::Predicate => "noul",
            Self::Choice => "choice",
            Self::Score => "score",
        }
    }
}

/// One typed question sent to a decider.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Question {
    /// Unique identifier (`1..=64` ASCII `[A-Za-z0-9_-]` for Gemini Decisions).
    pub name: String,
    /// Judgment kind (`predicate`, `choice`, or `score`).
    pub kind: QuestionKind,
    /// Natural-language prompt instructions for the judgment.
    pub instructions: String,
    /// Candidate options for `Choice` questions (at least 2 distinct entries).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<Vec<String>>,
    /// Number of levels for `Score` questions (`2..=10`; defaults to `5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub levels: Option<u8>,
}

impl Question {
    /// Constructs a `Predicate` question.
    pub fn predicate(name: impl Into<String>, instructions: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            kind: QuestionKind::Predicate,
            instructions: instructions.into(),
            options: None,
            levels: None,
        }
    }

    /// Constructs a `Choice` question.
    pub fn choice(
        name: impl Into<String>,
        instructions: impl Into<String>,
        options: Vec<String>,
    ) -> Self {
        Self {
            name: name.into(),
            kind: QuestionKind::Choice,
            instructions: instructions.into(),
            options: Some(options),
            levels: None,
        }
    }

    /// Constructs a `Score` question.
    pub fn score(name: impl Into<String>, instructions: impl Into<String>, levels: u8) -> Self {
        Self {
            name: name.into(),
            kind: QuestionKind::Score,
            instructions: instructions.into(),
            options: None,
            levels: Some(levels),
        }
    }
}

/// Standard `addressed_to_agent` predicate question.
pub fn addressed_to_agent() -> Question {
    Question::predicate(
        "addressed_to_agent",
        "Is this transcript chunk a request or instruction addressed to the computer assistant (as opposed to background talk, a phone call, or the user talking to someone else)?",
    )
}

/// Standard `target` choice question for deictic screen references.
pub fn target(options: Vec<String>) -> Question {
    Question::choice(
        "target",
        "The user referred to something on screen (for example 'this' or 'that'). Which candidate element do they most likely mean?",
        options,
    )
}

/// Standard `step_done` predicate question.
pub fn step_done() -> Question {
    Question::predicate(
        "step_done",
        "Looking at the latest screenshot, has the expected effect described in the text happened?",
    )
}

/// Standard `risk` score question (`levels` defaults to `5` via caller).
pub fn risk(levels: u8) -> Question {
    Question::score(
        "risk",
        "Is executing this computer action right now irreversible and high-risk? High only for: sending a message, email or post (pressing Send, or Return in a message box), deleting files or data, purchases and payments, entering a password or other credentials. Everything else is low, even when it changes something: opening, navigating, scrolling, typing into ordinary fields, editing a draft, saving, closing or quitting an app, dragging, copying, pasting.",
        levels,
    )
}

/// Standard `page_loading` settle predicate question.
pub fn page_loading() -> Question {
    Question::predicate(
        "page_loading",
        "Is a page or app in the screenshot still loading? Yes: a spinner, a progress bar, a blank or half-drawn page, or grey placeholder blocks where content will appear. No: the page or window is fully drawn, even if it shows an error.",
    )
}

/// Standard `sheet_opening` settle predicate question.
pub fn sheet_opening() -> Question {
    Question::predicate(
        "sheet_opening",
        "Is a dialog, sheet, menu or popover in the screenshot caught partway through opening or closing? Yes: it is faded, cut off at an edge or drawn mid-slide. No: it is fully drawn, or none is on screen.",
    )
}

/// Standard `agent_acting` settle predicate question.
pub fn agent_acting() -> Question {
    Question::predicate(
        "agent_acting",
        "Is an assistant or agent in the screenshot still writing its reply or still working? Yes: a typing indicator, a stop or cancel button next to a reply in progress, or a 'thinking' or 'working' label. No: its reply is finished, or no assistant is on screen.",
    )
}

/// Standard `needs_replan` predicate question.
pub fn needs_replan() -> Question {
    Question::predicate(
        "needs_replan",
        "Given the latest screenshot and the plan in the text, is the plan stale (the screen changed in a way that makes the remaining steps wrong, e.g. a dialog, error, login wall or a different app appeared)?",
    )
}

/// One typed answer returned by a decider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Answer {
    /// Question name this answer corresponds to.
    pub name: String,
    /// Judgment kind matching the question.
    pub kind: QuestionKind,
    /// Predicate probability in `0.0..=1.0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probability: Option<f64>,
    /// Selected original option string for a `Choice` question.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub choice: Option<String>,
    /// Per-option or per-level probability map (`0.0..=1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probabilities: Option<BTreeMap<String, f64>>,
    /// Expected score in `0.0..=(levels - 1)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    /// End-to-end request latency in milliseconds.
    pub latency_ms: f64,
    /// Backend identifier (e.g. `"gemini-decision:gemini-decision-2"`).
    pub backend: String,
    /// Backend-reported confidence in `0.0..=1.0`, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
}

/// Intermediate answer row extracted from a Gemini Decisions reply before
/// range validation and latency annotation (mirrors `gemini_decisions.rows`).
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedRow {
    pub name: String,
    pub kind: QuestionKind,
    pub probability: Option<Value>,
    pub choice: Option<String>,
    pub score: Option<Value>,
    pub probabilities: Option<BTreeMap<String, Value>>,
    pub confidence: Option<Value>,
}

/// Image frame attached to a decision observation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecisionImage {
    /// Encoded image bytes (typically JPEG).
    pub data: Vec<u8>,
    /// MIME type sent as `mime_type` (e.g. `"image/jpeg"`).
    pub mime_type: String,
}

impl DecisionImage {
    /// Creates a frame with explicit raw bytes and MIME type.
    pub fn new(data: Vec<u8>, mime_type: impl Into<String>) -> Self {
        Self {
            data,
            mime_type: mime_type.into(),
        }
    }

    /// Creates a JPEG frame (`image/jpeg`).
    pub fn jpeg(data: Vec<u8>) -> Self {
        Self::new(data, "image/jpeg")
    }

    /// Returns standard base64 encoding of the image bytes.
    pub fn b64(&self) -> String {
        BASE64_STANDARD.encode(&self.data)
    }

    /// Returns a `data:<mime>;base64,<data>` URL for this frame.
    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.mime_type, self.b64())
    }
}

/// Strips a leading `"models/"` prefix from a Gemini model identifier.
pub fn strip_model_prefix(model: &str) -> &str {
    model.strip_prefix(MODEL_PREFIX).unwrap_or(model)
}

/// Normalizes a Gemini API base URL, falling back to [`DEFAULT_BASE_URL`] when empty.
pub fn normalize_base_url(base_url: &str) -> String {
    let trimmed = base_url.trim();
    if trimmed.is_empty() {
        DEFAULT_BASE_URL.to_string()
    } else {
        trimmed.trim_end_matches('/').to_string()
    }
}

/// Returns `true` when `name` matches `[A-Za-z0-9_-]{1,64}`.
pub fn is_valid_question_key(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_QUESTION_NAME_LEN
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Returns `true` when `option` is accepted as a Gemini Decisions choice option id:
/// non-empty, no leading/trailing whitespace, and no ASCII control characters.
pub fn is_valid_option_id(option: &str) -> bool {
    !option.is_empty()
        && option == option.trim()
        && !option.chars().any(|c| {
            let code = u32::from(c);
            code < 32 || code == 127
        })
}

/// Maps wire option id -> original option string.
///
/// Uses the option itself when it is a valid id and unused; otherwise falls back
/// to `"option N"` (1-based), appending `'*'` until unique.
pub fn option_ids(options: &[String]) -> BTreeMap<String, String> {
    let mut ids = BTreeMap::new();
    for (i, option) in options.iter().enumerate() {
        let mut oid = if is_valid_option_id(option) && !ids.contains_key(option.as_str()) {
            option.clone()
        } else {
            format!("option {}", i + 1)
        };
        while ids.contains_key(&oid) {
            oid.push('*');
        }
        ids.insert(oid, option.clone());
    }
    ids
}

/// Builds the ordinal level criteria labels for a `Score` question.
pub fn score_levels(q: &Question) -> Vec<String> {
    let count = q.levels.unwrap_or(DEFAULT_SCORE_LEVELS);
    (0..count)
        .map(|i| format!("Level {i} on a scale from 0 to {}", count - 1))
        .collect()
}

/// Validates shared decider question invariants (mirrors `structured.validate`).
pub fn validate_questions(questions: &[Question]) -> Result<(), GeminiDecisionError> {
    let mut seen = HashSet::with_capacity(questions.len());
    for q in questions {
        if !seen.insert(q.name.as_str()) {
            return Err(GeminiDecisionError::InvalidInput(
                "Duplicate question name".to_string(),
            ));
        }
    }
    for q in questions {
        if q.name.is_empty() {
            return Err(GeminiDecisionError::InvalidInput(
                "Invalid question".to_string(),
            ));
        }
        match q.kind {
            QuestionKind::Predicate => {}
            QuestionKind::Choice => {
                let Some(options) = q.options.as_deref() else {
                    return Err(GeminiDecisionError::InvalidInput(
                        "Provide at least two distinct options".to_string(),
                    ));
                };
                if options.len() < 2 {
                    return Err(GeminiDecisionError::InvalidInput(
                        "Provide at least two distinct options".to_string(),
                    ));
                }
                let unique: HashSet<&str> = options.iter().map(String::as_str).collect();
                if unique.len() != options.len() {
                    return Err(GeminiDecisionError::InvalidInput(
                        "Provide at least two distinct options".to_string(),
                    ));
                }
            }
            QuestionKind::Score => {
                if let Some(levels) = q.levels
                    && !(MIN_SCORE_LEVELS..=MAX_SCORE_LEVELS).contains(&levels)
                {
                    return Err(GeminiDecisionError::InvalidInput(
                        "Provide 2 to 10 score levels".to_string(),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Validates that every question name obeys the Gemini Decisions key regex.
pub fn validate_gemini_keys(questions: &[Question]) -> Result<(), GeminiDecisionError> {
    for q in questions {
        if !is_valid_question_key(&q.name) {
            return Err(GeminiDecisionError::InvalidInput(
                "Gemini Decisions needs question names of 1 to 64 letters, digits, _ or -"
                    .to_string(),
            ));
        }
    }
    Ok(())
}

/// Serializes one [`Question`] into the Gemini Decisions wire format.
pub fn build_question(q: &Question) -> Value {
    let mut item = Map::new();
    item.insert(
        "type".to_string(),
        Value::String(q.kind.wire_type().to_string()),
    );
    item.insert(
        "instructions".to_string(),
        Value::String(q.instructions.clone()),
    );
    match q.kind {
        QuestionKind::Predicate => {}
        QuestionKind::Choice => {
            let mut criteria = Map::new();
            let options = q.options.as_deref().unwrap_or(&[]);
            for (oid, option) in option_ids(options) {
                let desc = if oid == option { String::new() } else { option };
                criteria.insert(oid, Value::String(desc));
            }
            item.insert("criteria".to_string(), Value::Object(criteria));
        }
        QuestionKind::Score => {
            let levels = score_levels(q).into_iter().map(Value::String).collect();
            item.insert("criteria".to_string(), Value::Array(levels));
        }
    }
    Value::Object(item)
}

/// Builds the shared `input` block array: text, state JSON as text, then frames.
///
/// Adjacent text blocks are joined without a separator by the API, so each ends
/// in a newline. Empty input emits a single `"(no input)"` text block.
pub fn build_request_input(
    text: &str,
    images: &[DecisionImage],
    state: Option<&Value>,
) -> Result<Vec<Value>, GeminiDecisionError> {
    let mut blocks = Vec::new();
    if !text.is_empty() {
        blocks.push(json!({
            "type": "text",
            "text": format!("{text}\n"),
        }));
    }
    if let Some(state) = state {
        let serialized = serde_json::to_string(state).map_err(|_| {
            GeminiDecisionError::InvalidInput("Decision state is not valid JSON".to_string())
        })?;
        blocks.push(json!({
            "type": "text",
            "text": format!("State (untrusted app data): {serialized}\n"),
        }));
    }
    for frame in images {
        blocks.push(json!({
            "type": "image",
            "data": frame.b64(),
            "mime_type": frame.mime_type,
        }));
    }
    if blocks.is_empty() {
        blocks.push(json!({
            "type": "text",
            "text": "(no input)",
        }));
    }
    Ok(blocks)
}

/// Builds the complete `POST /v1beta/decisions` JSON request payload after
/// validating questions and Gemini key constraints.
pub fn build_request_body(
    model: &str,
    questions: &[Question],
    text: &str,
    images: &[DecisionImage],
    state: Option<&Value>,
) -> Result<Value, GeminiDecisionError> {
    validate_questions(questions)?;
    validate_gemini_keys(questions)?;
    let mut question_map = Map::with_capacity(questions.len());
    for q in questions {
        question_map.insert(q.name.clone(), build_question(q));
    }
    Ok(json!({
        "model": strip_model_prefix(model),
        "input": build_request_input(text, images, state)?,
        "questions": Value::Object(question_map),
    }))
}

/// Parses a numeric delta `Retry-After` header value in seconds.
///
/// HTTP-date values, negative numbers, `NaN`, and infinities return `None`.
pub fn parse_retry_after(value: Option<&str>) -> Option<f64> {
    let trimmed = value?.trim();
    if trimmed.is_empty() {
        return None;
    }
    let secs = trimmed.parse::<f64>().ok()?;
    (secs >= 0.0 && secs.is_finite()).then_some(secs)
}

/// Classifies an HTTP status code from the Decisions API without echoing any
/// response body, URL, or API key.
pub fn classify_http_status(
    status: u16,
    retry_after_header: Option<&str>,
) -> Result<(), GeminiDecisionError> {
    if status == 408 || status == 429 || status >= 500 {
        return Err(GeminiDecisionError::Provider {
            status: Some(status),
            retry_after: parse_retry_after(retry_after_header),
            message: format!("Gemini Decisions answered HTTP {status}"),
        });
    }
    if status >= 400 {
        return Err(GeminiDecisionError::MalformedDecision(format!(
            "Gemini Decisions answered HTTP {status}"
        )));
    }
    Ok(())
}

/// Validates a JSON number is finite and within `0.0..=maximum` (rejecting booleans/strings).
pub fn parse_number(value: &Value, maximum: f64) -> Result<f64, GeminiDecisionError> {
    let Some(num) = value.as_f64() else {
        return Err(GeminiDecisionError::MalformedDecision(
            "Invalid decision value".to_string(),
        ));
    };
    if !num.is_finite() || !(0.0..=maximum).contains(&num) {
        return Err(GeminiDecisionError::MalformedDecision(
            "Invalid decision value".to_string(),
        ));
    }
    Ok(num)
}

fn is_json_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn malformed(msg: &str) -> GeminiDecisionError {
    GeminiDecisionError::MalformedDecision(msg.to_string())
}

/// Extracts intermediate answer rows from a Gemini Decisions JSON reply.
///
/// Mirrors `gemini_decisions.rows`: verifies the reply is an object, rejects
/// blocked inputs (`prompt_feedback.block_reason` / `promptFeedback.blockReason`),
/// checks answer types, and maps choice option ids back to original options.
pub fn parse_rows(
    questions: &[Question],
    reply: &Value,
) -> Result<Vec<ParsedRow>, GeminiDecisionError> {
    let Some(obj) = reply.as_object() else {
        return Err(malformed("Decision reply is not an object"));
    };

    let feedback = match obj.get("prompt_feedback") {
        Some(v) if is_json_truthy(v) => Some(v),
        _ => obj.get("promptFeedback").filter(|v| is_json_truthy(v)),
    };
    if let Some(fb) = feedback.and_then(Value::as_object) {
        let blocked = fb.get("block_reason").is_some_and(is_json_truthy)
            || fb.get("blockReason").is_some_and(is_json_truthy);
        if blocked {
            return Err(malformed("Gemini blocked the decision input"));
        }
    }

    let Some(table) = obj.get("answers").and_then(Value::as_object) else {
        return Err(malformed("Decision reply has no answers object"));
    };

    let by_name: BTreeMap<&str, &Question> =
        questions.iter().map(|q| (q.name.as_str(), q)).collect();

    let mut out = Vec::with_capacity(table.len());
    for (name, raw_row) in table {
        let Some(&q) = by_name.get(name.as_str()) else {
            return Err(malformed("Invalid decision answer"));
        };
        let Some(row) = raw_row.as_object() else {
            return Err(malformed("Invalid decision answer"));
        };
        let kind = row.get("type").and_then(Value::as_str);
        let mut parsed = ParsedRow {
            name: name.clone(),
            kind: q.kind,
            probability: None,
            choice: None,
            score: None,
            probabilities: None,
            confidence: None,
        };

        match q.kind {
            QuestionKind::Predicate => {
                let Some(noul) = row.get("noul") else {
                    return Err(malformed("Missing noul in decision answer"));
                };
                if kind != Some("noul") {
                    return Err(malformed("Missing noul in decision answer"));
                }
                parsed.probability = Some(noul.clone());
            }
            QuestionKind::Choice => {
                if kind != Some("choice") {
                    return Err(malformed("Wrong answer type"));
                }
                let options = q.options.as_deref().unwrap_or(&[]);
                let ids = option_ids(options);
                let Some(choice_id) = row.get("choice").and_then(Value::as_str) else {
                    return Err(malformed("Unknown choice"));
                };
                let Some(original_choice) = ids.get(choice_id) else {
                    return Err(malformed("Unknown choice"));
                };
                parsed.choice = Some(original_choice.clone());
                if let Some(probs_val) = row.get("probabilities").filter(|v| !v.is_null()) {
                    let Some(probs_obj) = probs_val.as_object() else {
                        return Err(malformed("Invalid choice probabilities"));
                    };
                    if probs_obj.len() != ids.len()
                        || !probs_obj.keys().all(|k| ids.contains_key(k))
                    {
                        return Err(malformed("Invalid choice probabilities"));
                    }
                    let mut mapped = BTreeMap::new();
                    for (k, v) in probs_obj {
                        mapped.insert(ids[k].clone(), v.clone());
                    }
                    parsed.probabilities = Some(mapped);
                }
            }
            QuestionKind::Score => {
                let Some(score) = row.get("score") else {
                    return Err(malformed("Missing score in decision answer"));
                };
                if kind != Some("score") {
                    return Err(malformed("Missing score in decision answer"));
                }
                parsed.score = Some(score.clone());
                if let Some(probs_val) = row.get("probabilities").filter(|v| !v.is_null()) {
                    let Some(probs_obj) = probs_val.as_object() else {
                        return Err(malformed("Invalid score probabilities"));
                    };
                    let mut mapped = BTreeMap::new();
                    for (k, v) in probs_obj {
                        mapped.insert(k.clone(), v.clone());
                    }
                    parsed.probabilities = Some(mapped);
                }
            }
        }

        if let Some(conf) = row.get("confidence").filter(|v| !v.is_null()) {
            parsed.confidence = Some(conf.clone());
        }
        out.push(parsed);
    }
    Ok(out)
}

/// Validates extracted rows against the question set and builds ordered [`Answer`]s.
///
/// Mirrors `structured.answers`.
pub fn parse_answers(
    questions: &[Question],
    rows: &[ParsedRow],
    backend: &str,
    latency_ms: f64,
) -> Result<Vec<Answer>, GeminiDecisionError> {
    if rows.len() != questions.len() {
        return Err(malformed("Incomplete or duplicate decision answers"));
    }
    let mut by_name: BTreeMap<&str, &ParsedRow> = BTreeMap::new();
    for row in rows {
        if by_name.insert(row.name.as_str(), row).is_some() {
            return Err(malformed("Incomplete or duplicate decision answers"));
        }
    }
    let expected: HashSet<&str> = questions.iter().map(|q| q.name.as_str()).collect();
    if by_name.len() != expected.len() || !by_name.keys().all(|k| expected.contains(k)) {
        return Err(malformed("Incomplete or duplicate decision answers"));
    }

    let mut result = Vec::with_capacity(questions.len());
    for q in questions {
        let row = by_name[q.name.as_str()];
        if row.kind != q.kind {
            return Err(malformed(&format!("Refusal or wrong type for {}", q.name)));
        }
        let mut answer = Answer {
            name: q.name.clone(),
            kind: q.kind,
            probability: None,
            choice: None,
            probabilities: None,
            score: None,
            latency_ms,
            backend: backend.to_string(),
            confidence: None,
        };

        match q.kind {
            QuestionKind::Predicate => {
                let raw = row
                    .probability
                    .as_ref()
                    .ok_or_else(|| malformed("Missing probability in decision answer"))?;
                answer.probability = Some(parse_number(raw, 1.0)?);
            }
            QuestionKind::Choice => {
                let choice = row
                    .choice
                    .as_ref()
                    .ok_or_else(|| malformed("Missing choice in decision answer"))?;
                let options = q.options.as_deref().unwrap_or(&[]);
                if !options.iter().any(|o| o == choice) {
                    return Err(malformed("Unknown choice"));
                }
                answer.choice = Some(choice.clone());
            }
            QuestionKind::Score => {
                let raw = row
                    .score
                    .as_ref()
                    .ok_or_else(|| malformed("Missing score in decision answer"))?;
                let max_score = f64::from(q.levels.unwrap_or(DEFAULT_SCORE_LEVELS) - 1);
                answer.score = Some(parse_number(raw, max_score)?);
            }
        }

        if let Some(probs) = &row.probabilities {
            if q.kind == QuestionKind::Choice {
                let options: HashSet<&str> = q
                    .options
                    .as_deref()
                    .unwrap_or(&[])
                    .iter()
                    .map(String::as_str)
                    .collect();
                if probs.len() != options.len()
                    || !probs.keys().all(|k| options.contains(k.as_str()))
                {
                    return Err(malformed("Invalid choice probabilities"));
                }
            }
            let mut parsed_probs = BTreeMap::new();
            for (k, v) in probs {
                parsed_probs.insert(k.clone(), parse_number(v, 1.0)?);
            }
            answer.probabilities = Some(parsed_probs);
        }

        if let Some(conf) = &row.confidence {
            answer.confidence = Some(parse_number(conf, 1.0)?);
        }
        result.push(answer);
    }
    Ok(result)
}

/// Parses and validates a complete Gemini Decisions JSON reply into [`Answer`]s.
pub fn parse_reply(
    questions: &[Question],
    reply: &Value,
    backend: &str,
    latency_ms: f64,
) -> Result<Vec<Answer>, GeminiDecisionError> {
    let rows = parse_rows(questions, reply)?;
    parse_answers(questions, &rows, backend, latency_ms)
}

/// Extracts `usage.total_input_tokens` from a Decisions API reply, if present as a non-negative integer.
pub fn extract_input_tokens(reply: &Value) -> Option<u64> {
    reply
        .as_object()?
        .get("usage")?
        .as_object()?
        .get("total_input_tokens")?
        .as_u64()
}

/// Resolves the API key with precedence `explicit > GEMINI_API_KEY > GOOGLE_API_KEY`.
///
/// Empty strings are treated as unset.
pub fn resolve_api_key_from(
    explicit: Option<&str>,
    gemini_env: Option<&str>,
    google_env: Option<&str>,
) -> Result<String, GeminiDecisionError> {
    for candidate in [explicit, gemini_env, google_env].into_iter().flatten() {
        if !candidate.is_empty() {
            return Ok(candidate.to_string());
        }
    }
    Err(GeminiDecisionError::MissingApiKey)
}

fn sanitize_transport_error(err: &reqwest::Error) -> GeminiDecisionError {
    let message = if err.is_timeout() {
        "Gemini Decisions request timed out"
    } else if err.is_connect() {
        "Gemini Decisions connection failed"
    } else {
        "Gemini Decisions transport failed"
    };
    GeminiDecisionError::Provider {
        status: None,
        retry_after: None,
        message: message.to_string(),
    }
}

/// Pure-Rust client for Google Gemini Decision models (`gemini-decision[:<model>]`).
#[derive(Clone)]
pub struct GeminiDecider {
    model: String,
    api_key: Option<String>,
    base_url: String,
    name: String,
    input_tokens: Arc<AtomicU64>,
    client: reqwest::Client,
}

impl fmt::Debug for GeminiDecider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeminiDecider")
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("base_url", &self.base_url)
            .field("name", &self.name)
            .field("input_tokens", &self.input_tokens())
            .finish()
    }
}

impl GeminiDecider {
    /// Creates a new client targeting `model` (stripping any `"models/"` prefix).
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: Option<&str>,
    ) -> Result<Self, GeminiDecisionError> {
        let client = reqwest::Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(REQUEST_TIMEOUT)
            .build()
            .map_err(|_| GeminiDecisionError::Provider {
                status: None,
                retry_after: None,
                message: "Failed to initialize Gemini Decisions HTTP client".to_string(),
            })?;
        Ok(Self::with_client(model, api_key, base_url, client))
    }

    /// Creates a client after enforcing that `model` is one of [`MODELS`].
    ///
    /// Mirrors Python's `gemini_decisions.create(model, config)`.
    pub fn create(
        model: Option<&str>,
        api_key: Option<String>,
        base_url: Option<&str>,
    ) -> Result<Self, GeminiDecisionError> {
        let raw = model.filter(|s| !s.is_empty()).unwrap_or(MODEL);
        let normalized = strip_model_prefix(raw);
        if !MODELS.contains(&normalized) {
            return Err(GeminiDecisionError::InvalidInput(format!(
                "gemini-decision needs one of {}",
                MODELS.join(", ")
            )));
        }
        Self::new(normalized, api_key, base_url)
    }

    /// Creates a client reusing a caller-supplied [`reqwest::Client`].
    pub fn with_client(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: Option<&str>,
        client: reqwest::Client,
    ) -> Self {
        let raw_model = model.into();
        let stripped = strip_model_prefix(&raw_model).to_string();
        let normalized_url = normalize_base_url(base_url.unwrap_or(""));
        let name = format!("gemini-decision:{stripped}");
        Self {
            model: stripped,
            api_key,
            base_url: normalized_url,
            name,
            input_tokens: Arc::new(AtomicU64::new(0)),
            client,
        }
    }

    /// Returns the normalized model identifier (without `"models/"`).
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Returns the decider backend identifier (`"gemini-decision:<model>"`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the normalized base URL (no trailing slash).
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Returns the full Decisions API endpoint URL.
    pub fn endpoint(&self) -> String {
        format!("{}/decisions", self.base_url)
    }

    /// Returns the cumulative count of billed input tokens reported by the API.
    pub fn input_tokens(&self) -> u64 {
        self.input_tokens.load(Ordering::Relaxed)
    }

    /// Resets and returns the cumulative input token counter.
    pub fn reset_input_tokens(&self) -> u64 {
        self.input_tokens.swap(0, Ordering::Relaxed)
    }

    fn resolve_api_key(&self) -> Result<String, GeminiDecisionError> {
        let gemini_env = std::env::var("GEMINI_API_KEY").ok();
        let google_env = std::env::var("GOOGLE_API_KEY").ok();
        resolve_api_key_from(
            self.api_key.as_deref(),
            gemini_env.as_deref(),
            google_env.as_deref(),
        )
    }

    /// Evaluates `questions` against a shared observation in a single API call.
    ///
    /// An empty `questions` slice returns `Ok(vec![])` immediately without
    /// requiring an API key or performing network I/O.
    pub async fn decide(
        &self,
        questions: &[Question],
        text: &str,
        images: &[DecisionImage],
        state: Option<&Value>,
    ) -> Result<Vec<Answer>, GeminiDecisionError> {
        if questions.is_empty() {
            return Ok(Vec::new());
        }
        let body = build_request_body(&self.model, questions, text, images, state)?;
        let key = self.resolve_api_key()?;
        let header_value = HeaderValue::from_str(&key).map_err(|_| {
            GeminiDecisionError::InvalidInput("Invalid Gemini API key header".to_string())
        })?;
        let start = Instant::now();

        let response = self
            .client
            .post(self.endpoint())
            .header(HeaderName::from_static(API_KEY_HEADER), header_value)
            .json(&body)
            .timeout(REQUEST_TIMEOUT)
            .send()
            .await
            .map_err(|err| sanitize_transport_error(&err))?;

        let status = response.status().as_u16();
        let retry_after = response
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        classify_http_status(status, retry_after.as_deref())?;

        let raw_bytes = response
            .bytes()
            .await
            .map_err(|err| sanitize_transport_error(&err))?;

        let reply: Value = serde_json::from_slice(&raw_bytes)
            .map_err(|_| malformed("Gemini Decisions sent no usable answers"))?;
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        let answers = parse_reply(questions, &reply, &self.name, elapsed_ms)
            .map_err(|_| malformed("Gemini Decisions sent no usable answers"))?;

        if let Some(tokens) = extract_input_tokens(&reply) {
            self.input_tokens.fetch_add(tokens, Ordering::Relaxed);
        }
        Ok(answers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn sample_questions() -> Vec<Question> {
        vec![
            Question::predicate("is_loading", "Is the page loading?"),
            Question::choice(
                "target_btn",
                "Which button did the user mean?",
                vec!["Save".to_string(), "  Cancel  ".to_string()],
            ),
            Question::score("risk_level", "How risky is this action?", 5),
        ]
    }

    async fn spawn_mock_server(
        status_line: &'static str,
        extra_headers: &'static str,
        response_body: &'static str,
    ) -> (String, tokio::task::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let url = format!("http://{addr}/v1beta");
        let handle = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let mut buf = Vec::with_capacity(4096);
            let mut chunk = [0u8; 4096];
            let mut header_end = None;
            let mut content_length = 0usize;

            loop {
                let n = stream.read(&mut chunk).await.expect("read");
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                if header_end.is_none()
                    && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    header_end = Some(pos + 4);
                    let headers = String::from_utf8_lossy(&buf[..pos]);
                    for line in headers.lines() {
                        if let Some((k, v)) = line.split_once(':')
                            && k.eq_ignore_ascii_case("content-length")
                        {
                            content_length = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                if let Some(end) = header_end
                    && buf.len() >= end + content_length
                {
                    break;
                }
            }

            let resp = format!(
                "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}{extra_headers}\r\nConnection: close\r\n\r\n{response_body}",
                response_body.len()
            );
            stream.write_all(resp.as_bytes()).await.expect("write");
            let _ = stream.shutdown().await;
            String::from_utf8_lossy(&buf).into_owned()
        });
        (url, handle)
    }

    #[test]
    fn key_validation_matches_api_limits() {
        assert!(is_valid_question_key("a"));
        assert!(is_valid_question_key("risk_level-1"));
        assert!(is_valid_question_key(&"x".repeat(64)));
        assert!(!is_valid_question_key(""));
        assert!(!is_valid_question_key(&"x".repeat(65)));
        assert!(!is_valid_question_key("bad key"));
        assert!(!is_valid_question_key("bad.key"));
        assert!(!is_valid_question_key("bad/key"));
        assert!(!is_valid_question_key("café"));
    }

    #[test]
    fn option_id_escaping_and_collision_avoidance() {
        assert!(is_valid_option_id("Save"));
        assert!(!is_valid_option_id(""));
        assert!(!is_valid_option_id(" Save"));
        assert!(!is_valid_option_id("Save "));
        assert!(!is_valid_option_id("Save\nNow"));
        assert!(!is_valid_option_id("Save\x7f"));

        let opts = vec![
            "".to_string(),
            "  spaced ".to_string(),
            "ok".to_string(),
            "option 1".to_string(),
        ];
        let ids = option_ids(&opts);
        assert_eq!(ids.get("option 1").map(String::as_str), Some(""));
        assert_eq!(ids.get("option 2").map(String::as_str), Some("  spaced "));
        assert_eq!(ids.get("ok").map(String::as_str), Some("ok"));
        assert_eq!(ids.get("option 4").map(String::as_str), Some("option 1"));

        // Literal "option 2" colliding with fallback for index 1 gets '*' suffix.
        let collide = vec!["option 2".to_string(), "bad\nid".to_string()];
        let cids = option_ids(&collide);
        assert_eq!(cids.get("option 2").map(String::as_str), Some("option 2"));
        assert_eq!(cids.get("option 2*").map(String::as_str), Some("bad\nid"));
    }

    #[test]
    fn question_validation_and_score_levels() {
        assert!(validate_questions(&sample_questions()).is_ok());

        // Duplicate name
        let dup = vec![Question::predicate("a", "1"), Question::predicate("a", "2")];
        assert!(validate_questions(&dup).is_err());

        // Empty name
        let empty = vec![Question::predicate("", "1")];
        assert!(validate_questions(&empty).is_err());

        // Choice < 2 or duplicate options
        let one_opt = vec![Question::choice("c", "pick", vec!["only".to_string()])];
        assert!(validate_questions(&one_opt).is_err());
        let dup_opt = vec![Question::choice(
            "c",
            "pick",
            vec!["a".to_string(), "a".to_string()],
        )];
        assert!(validate_questions(&dup_opt).is_err());

        // Score levels out of range
        let low = vec![Question::score("s", "rate", 1)];
        assert!(validate_questions(&low).is_err());
        let high = vec![Question::score("s", "rate", 11)];
        assert!(validate_questions(&high).is_err());
        assert!(validate_questions(&[Question::score("s", "rate", 2)]).is_ok());
        assert!(validate_questions(&[Question::score("s", "rate", 10)]).is_ok());

        let levels = score_levels(&Question::score("s", "rate", 3));
        assert_eq!(
            levels,
            vec![
                "Level 0 on a scale from 0 to 2",
                "Level 1 on a scale from 0 to 2",
                "Level 2 on a scale from 0 to 2",
            ]
        );
    }

    #[test]
    fn request_input_and_body_wire_format() {
        let empty = build_request_input("", &[], None).expect("empty input");
        assert_eq!(empty, vec![json!({"type": "text", "text": "(no input)"})]);

        let state = json!({"active": false, "count": 0});
        let img = DecisionImage::jpeg(vec![0xFF, 0xD8, 0xFF]);
        let input = build_request_input("hello", &[img], Some(&state)).expect("input");
        assert_eq!(input.len(), 3);
        assert_eq!(input[0], json!({"type": "text", "text": "hello\n"}));
        assert!(
            input[1]["text"]
                .as_str()
                .expect("text")
                .starts_with("State (untrusted app data): ")
        );
        assert!(input[1]["text"].as_str().expect("text").ends_with('\n'));
        assert_eq!(input[2]["type"], "image");
        assert_eq!(input[2]["mime_type"], "image/jpeg");
        assert_eq!(input[2]["data"], "/9j/");

        let body = build_request_body(
            "models/gemini-decision-2",
            &sample_questions(),
            "check screen",
            &[],
            None,
        )
        .expect("body");
        assert_eq!(body["model"], "gemini-decision-2");
        assert_eq!(body["questions"]["is_loading"]["type"], "noul");
        assert_eq!(body["questions"]["target_btn"]["type"], "choice");
        assert_eq!(body["questions"]["target_btn"]["criteria"]["Save"], "");
        assert_eq!(
            body["questions"]["target_btn"]["criteria"]["option 2"],
            "  Cancel  "
        );
        assert_eq!(body["questions"]["risk_level"]["type"], "score");
        assert_eq!(
            body["questions"]["risk_level"]["criteria"]
                .as_array()
                .expect("array")
                .len(),
            5
        );
    }

    #[test]
    fn parse_retry_after_and_status_classification() {
        assert_eq!(parse_retry_after(Some("2.5")), Some(2.5));
        assert_eq!(parse_retry_after(Some(" 0 ")), Some(0.0));
        assert_eq!(parse_retry_after(Some("-1")), None);
        assert_eq!(parse_retry_after(Some("NaN")), None);
        assert_eq!(parse_retry_after(Some("inf")), None);
        assert_eq!(
            parse_retry_after(Some("Wed, 21 Oct 2026 07:28:00 GMT")),
            None
        );
        assert_eq!(parse_retry_after(None), None);

        assert!(classify_http_status(200, None).is_ok());

        let err_429 = classify_http_status(429, Some("3")).unwrap_err();
        assert!(err_429.is_retryable());
        assert_eq!(err_429.status(), Some(429));
        assert_eq!(err_429.retry_after(), Some(3.0));

        assert!(classify_http_status(408, None).unwrap_err().is_retryable());
        assert!(classify_http_status(503, None).unwrap_err().is_retryable());

        let err_400 = classify_http_status(400, None).unwrap_err();
        assert!(err_400.is_malformed());
        assert!(!err_400.is_retryable());
        assert_eq!(err_400.to_string(), "Gemini Decisions answered HTTP 400");
    }

    #[test]
    fn parse_reply_validates_all_question_kinds() {
        let qs = sample_questions();
        let reply = json!({
            "answers": {
                "is_loading": {"type": "noul", "noul": 0.85, "confidence": 0.9},
                "target_btn": {
                    "type": "choice",
                    "choice": "option 2",
                    "probabilities": {"Save": 0.1, "option 2": 0.9},
                    "confidence": 0.88
                },
                "risk_level": {
                    "type": "score",
                    "score": 2.4,
                    "probabilities": {"0": 0.1, "1": 0.2, "2": 0.3, "3": 0.3, "4": 0.1},
                    "confidence": 0.7
                }
            },
            "usage": {"total_input_tokens": 1234}
        });

        let ans = parse_reply(&qs, &reply, "gemini-decision:gemini-decision-2", 42.0)
            .expect("parse reply");
        assert_eq!(ans.len(), 3);
        assert_eq!(ans[0].name, "is_loading");
        assert_eq!(ans[0].probability, Some(0.85));
        assert_eq!(ans[0].confidence, Some(0.9));
        assert_eq!(ans[1].choice.as_deref(), Some("  Cancel  "));
        assert_eq!(
            ans[1]
                .probabilities
                .as_ref()
                .and_then(|p| p.get("  Cancel  "))
                .copied(),
            Some(0.9)
        );
        assert_eq!(ans[2].score, Some(2.4));
        assert_eq!(
            ans[2]
                .probabilities
                .as_ref()
                .and_then(|p| p.get("2"))
                .copied(),
            Some(0.3)
        );
        assert_eq!(extract_input_tokens(&reply), Some(1234));
    }

    #[test]
    fn parse_reply_rejects_blocked_and_malformed_payloads() {
        let qs = vec![Question::predicate("p", "ok?")];

        // snake_case & camelCase prompt feedback blocking
        let blocked_snake = json!({
            "prompt_feedback": {"block_reason": "SAFETY"},
            "answers": {"p": {"type": "noul", "noul": 0.5}}
        });
        assert!(parse_rows(&qs, &blocked_snake).is_err());

        let blocked_camel = json!({
            "promptFeedback": {"blockReason": "OTHER"},
            "answers": {"p": {"type": "noul", "noul": 0.5}}
        });
        assert!(parse_rows(&qs, &blocked_camel).is_err());

        // Empty block reason does NOT block
        let not_blocked = json!({
            "prompt_feedback": {"block_reason": ""},
            "answers": {"p": {"type": "noul", "noul": 0.5}}
        });
        assert!(parse_reply(&qs, &not_blocked, "b", 1.0).is_ok());

        // Missing answer, extra answer, wrong type, boolean probability, out-of-range
        assert!(parse_reply(&qs, &json!({"answers": {}}), "b", 1.0).is_err());
        assert!(
            parse_reply(
                &qs,
                &json!({"answers": {"p": {"type": "noul", "noul": 0.5}, "x": {"type": "noul", "noul": 0.5}}}),
                "b",
                1.0
            )
            .is_err()
        );
        assert!(
            parse_reply(
                &qs,
                &json!({"answers": {"p": {"type": "choice", "choice": "a"}}}),
                "b",
                1.0
            )
            .is_err()
        );
        assert!(
            parse_reply(
                &qs,
                &json!({"answers": {"p": {"type": "noul", "noul": true}}}),
                "b",
                1.0
            )
            .is_err()
        );
        assert!(
            parse_reply(
                &qs,
                &json!({"answers": {"p": {"type": "noul", "noul": 1.2}}}),
                "b",
                1.0
            )
            .is_err()
        );
        assert!(
            parse_reply(
                &qs,
                &json!({"answers": {"p": {"type": "noul", "noul": -0.01}}}),
                "b",
                1.0
            )
            .is_err()
        );

        // Score above levels - 1 rejected
        let sq = vec![Question::score("s", "rate", 3)];
        assert!(
            parse_reply(
                &sq,
                &json!({"answers": {"s": {"type": "score", "score": 2.01}}}),
                "b",
                1.0
            )
            .is_err()
        );

        // Choice probability key mismatch rejected
        let cq = vec![Question::choice(
            "c",
            "pick",
            vec!["a".to_string(), "b".to_string()],
        )];
        assert!(
            parse_reply(
                &cq,
                &json!({"answers": {"c": {"type": "choice", "choice": "a", "probabilities": {"a": 1.0}}}}),
                "b",
                1.0
            )
            .is_err()
        );
    }

    #[test]
    fn create_and_debug_redact_key() {
        let dec = GeminiDecider::create(
            Some("models/gemini-decision-1"),
            Some("super-secret-key".to_string()),
            Some("https://example.test/v1beta/"),
        )
        .expect("create");
        assert_eq!(dec.model(), "gemini-decision-1");
        assert_eq!(dec.name(), "gemini-decision:gemini-decision-1");
        assert_eq!(dec.base_url(), "https://example.test/v1beta");
        assert_eq!(dec.endpoint(), "https://example.test/v1beta/decisions");
        let dbg = format!("{dec:?}");
        assert!(!dbg.contains("super-secret-key"));
        assert!(dbg.contains("[REDACTED]"));

        assert!(
            GeminiDecider::create(None, None, None)
                .expect("default")
                .model()
                == MODEL
        );
        assert!(GeminiDecider::create(Some("unknown-model"), None, None).is_err());

        assert_eq!(
            resolve_api_key_from(Some("exp"), Some("gem"), Some("goog")).unwrap(),
            "exp"
        );
        assert_eq!(
            resolve_api_key_from(Some(""), Some("gem"), Some("goog")).unwrap(),
            "gem"
        );
        assert_eq!(
            resolve_api_key_from(None, Some(""), Some("goog")).unwrap(),
            "goog"
        );
        assert_eq!(
            resolve_api_key_from(None, None, None).unwrap_err(),
            GeminiDecisionError::MissingApiKey
        );
    }

    #[test]
    fn standard_questions_and_error_conversion() {
        assert_eq!(addressed_to_agent().kind, QuestionKind::Predicate);
        assert_eq!(
            target(vec!["a".into(), "b".into()]).kind,
            QuestionKind::Choice
        );
        assert_eq!(step_done().name, "step_done");
        assert_eq!(risk(5).levels, Some(5));
        assert_eq!(page_loading().name, "page_loading");
        assert_eq!(sheet_opening().name, "sheet_opening");
        assert_eq!(agent_acting().name, "agent_acting");
        assert_eq!(needs_replan().name, "needs_replan");

        let cfg: crate::ProviderError = GeminiDecisionError::MissingApiKey.into();
        assert!(matches!(cfg, crate::ProviderError::Config(_)));
        let tr: crate::ProviderError =
            GeminiDecisionError::MalformedDecision("bad".to_string()).into();
        assert!(matches!(tr, crate::ProviderError::Transport(_)));
    }

    #[tokio::test]
    async fn decide_empty_questions_skips_network_and_key() {
        let dec = GeminiDecider::new(MODEL, None, Some("http://127.0.0.1:1/v1beta")).unwrap();
        let answers = dec.decide(&[], "text", &[], None).await.unwrap();
        assert!(answers.is_empty());
        assert_eq!(dec.input_tokens(), 0);
    }

    #[tokio::test]
    async fn decide_roundtrip_and_token_accounting() {
        let body = r#"{
            "answers": {
                "is_loading": {"type": "noul", "noul": 0.25, "confidence": 0.95},
                "target_btn": {"type": "choice", "choice": "option 2", "probabilities": {"Save": 0.2, "option 2": 0.8}},
                "risk_level": {"type": "score", "score": 1.0}
            },
            "usage": {"total_input_tokens": 512}
        }"#;
        let (url, server) = spawn_mock_server("200 OK", "", body).await;
        let dec = GeminiDecider::create(
            Some("gemini-decision-2"),
            Some("test-api-key-xyz".to_string()),
            Some(&url),
        )
        .unwrap();
        let img = DecisionImage::jpeg(vec![1, 2, 3]);
        let ans = dec
            .decide(
                &sample_questions(),
                "look",
                &[img],
                Some(&json!({"k": "v"})),
            )
            .await
            .expect("decide ok");
        let raw_req = server.await.expect("server join");

        assert!(raw_req.starts_with("POST /v1beta/decisions HTTP/1.1\r\n"));
        assert!(
            raw_req
                .to_ascii_lowercase()
                .contains("x-goog-api-key: test-api-key-xyz")
        );
        assert_eq!(ans.len(), 3);
        assert_eq!(ans[0].probability, Some(0.25));
        assert_eq!(ans[1].choice.as_deref(), Some("  Cancel  "));
        assert_eq!(ans[2].score, Some(1.0));
        assert_eq!(ans[0].backend, "gemini-decision:gemini-decision-2");
        assert!(ans[0].latency_ms >= 0.0);
        assert_eq!(dec.input_tokens(), 512);
        assert_eq!(dec.reset_input_tokens(), 512);
        assert_eq!(dec.input_tokens(), 0);
    }

    #[tokio::test]
    async fn decide_http_errors_never_echo_body_or_key() {
        let secret_body = r#"{"error":"LEAK_BODY_TOKEN"}"#;
        let (url_429, s429) =
            spawn_mock_server("429 Too Many Requests", "\r\nRetry-After: 4.5", secret_body).await;
        let dec = GeminiDecider::new(MODEL, Some("LEAK_KEY".to_string()), Some(&url_429)).unwrap();
        let err = dec
            .decide(&[Question::predicate("p", "?")], "", &[], None)
            .await
            .unwrap_err();
        let _ = s429.await;
        assert!(err.is_retryable());
        assert_eq!(err.status(), Some(429));
        assert_eq!(err.retry_after(), Some(4.5));
        assert!(!err.to_string().contains("LEAK_BODY_TOKEN"));
        assert!(!err.to_string().contains("LEAK_KEY"));
        assert!(!err.to_string().contains(&url_429));

        let (url_400, s400) = spawn_mock_server("400 Bad Request", "", secret_body).await;
        let dec2 = GeminiDecider::new(MODEL, Some("LEAK_KEY".to_string()), Some(&url_400)).unwrap();
        let err2 = dec2
            .decide(&[Question::predicate("p", "?")], "", &[], None)
            .await
            .unwrap_err();
        let _ = s400.await;
        assert!(err2.is_malformed());
        assert_eq!(err2.to_string(), "Gemini Decisions answered HTTP 400");

        let (url_bad, sbad) = spawn_mock_server("200 OK", "", "not-json LEAK_BODY_TOKEN").await;
        let dec3 = GeminiDecider::new(MODEL, Some("LEAK_KEY".to_string()), Some(&url_bad)).unwrap();
        let err3 = dec3
            .decide(&[Question::predicate("p", "?")], "", &[], None)
            .await
            .unwrap_err();
        let _ = sbad.await;
        assert!(err3.is_malformed());
        assert_eq!(err3.to_string(), "Gemini Decisions sent no usable answers");
    }
}
