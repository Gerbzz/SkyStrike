//! Pure-Rust OpenAI Decisions API client (`openai:gpt-6-luna`).
//!
//! Clean-room implementation of Freefall's `decide/openai_decisions.py` plus its shared contract
//! semantics (`decide/base.py`, `decide/structured.py`, `providers/_http.py`,
//! `providers/openai_responses.py`):
//! - Single batched `POST {base_url}/decisions` request per shared observation (`text`, `state`,
//!   and base64 JPEG `images`).
//! - Typed `predicate`, `choice`, and `score` questions with strict pre-flight validation.
//! - Fail-closed [`DecisionError::MalformedDecision`] parsing: any HTTP 200 body that is not a
//!   valid, complete, in-range answers object fails closed without leaking the response body or
//!   endpoint URL, allowing callers (such as the safety gate) to ask the user instead of silently
//!   falling back to offline heuristics.
//! - Persistent keep-alive `reqwest::Client` pooling (`HTTP_KEEPALIVE_SECS`), loopback proxy
//!   bypass, redirect prohibition, credential-redacted error reporting, and optional origin
//!   pre-warming.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use skyproto::transport::{HTTP_KEEPALIVE_SECS, is_loopback_url, url_origin};
use thiserror::Error;

use crate::ProviderError;
use crate::router::redact_provider_text;

/// Canonical backend identifier reported on every returned [`Answer`].
pub const DECIDER_NAME: &str = "openai:gpt-6-luna";
/// Only model supported by the OpenAI Decisions endpoint.
pub const REQUIRED_MODEL: &str = "gpt-6-luna";
/// Default OpenAI API base URL.
pub const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
/// Default number of levels for `score` questions when `levels` is omitted.
pub const DEFAULT_SCORE_LEVELS: u8 = 5;
/// Minimum allowed level count for `score` questions.
pub const MIN_SCORE_LEVELS: u8 = 2;
/// Maximum allowed level count for `score` questions.
pub const MAX_SCORE_LEVELS: u8 = 10;
/// Total per-request timeout matching Freefall's `httpx.Timeout(30.0, connect=10.0)`.
pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Connect timeout matching Freefall's `httpx.Timeout(30.0, connect=10.0)`.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Default User-Agent header sent on Decisions API HTTP requests.
pub const USER_AGENT: &str = "skystrike-freefall/0.4";

const WARM_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_ERROR_BODY_CHARS: usize = 400;

/// Kind of bounded judgment requested from the Decisions backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuestionKind {
    Predicate,
    Choice,
    Score,
}

impl QuestionKind {
    /// Returns the wire-format type string expected by the OpenAI Decisions API.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Predicate => "predicate",
            Self::Choice => "choice",
            Self::Score => "score",
        }
    }
}

/// One typed judgment question evaluated against a shared observation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Question {
    pub name: String,
    pub kind: QuestionKind,
    pub instructions: String,
    /// Distinct candidate values required for [`QuestionKind::Choice`] (at least 2).
    pub options: Option<Vec<String>>,
    /// Scale level count for [`QuestionKind::Score`] (`2..=10`; defaults to `5`).
    pub levels: Option<u8>,
}

impl Question {
    /// Creates a boolean probability question (`0.0..=1.0`).
    pub fn predicate(name: impl Into<String>, instructions: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            kind: QuestionKind::Predicate,
            instructions: instructions.into(),
            options: None,
            levels: None,
        }
    }

    /// Creates a mutually exclusive choice question over `options`.
    pub fn choice(
        name: impl Into<String>,
        instructions: impl Into<String>,
        options: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self {
            name: name.into(),
            kind: QuestionKind::Choice,
            instructions: instructions.into(),
            options: Some(options.into_iter().map(Into::into).collect()),
            levels: None,
        }
    }

    /// Creates a numeric score question spanning `0..=(levels - 1)`.
    pub fn score(
        name: impl Into<String>,
        instructions: impl Into<String>,
        levels: Option<u8>,
    ) -> Self {
        Self {
            name: name.into(),
            kind: QuestionKind::Score,
            instructions: instructions.into(),
            options: None,
            levels,
        }
    }

    /// Standard question: is this transcript chunk addressed to the assistant?
    pub fn addressed_to_agent() -> Self {
        Self::predicate(
            "addressed_to_agent",
            "Is this transcript chunk a request or instruction addressed to the computer \
             assistant (as opposed to background talk, a phone call, or the user talking \
             to someone else)?",
        )
    }

    /// Standard question: which candidate on-screen element did the user refer to?
    pub fn target(options: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self::choice(
            "target",
            "The user referred to something on screen (for example 'this' or 'that'). \
             Which candidate element do they most likely mean?",
            options,
        )
    }

    /// Standard question: has the expected effect of the step occurred on screen?
    pub fn step_done() -> Self {
        Self::predicate(
            "step_done",
            "Looking at the latest screenshot, has the expected effect described in the text happened?",
        )
    }

    /// Standard question: is executing the pending action irreversible and high-risk?
    pub fn risk(levels: u8) -> Self {
        Self::score(
            "risk",
            "Is executing this computer action right now irreversible and high-risk? High \
             only for: sending a message, email or post (pressing Send, or Return in a \
             message box), deleting files or data, purchases and payments, entering a \
             password or other credentials. Everything else is low, even when it changes \
             something: opening, navigating, scrolling, typing into ordinary fields, \
             editing a draft, saving, closing or quitting an app, dragging, copying, pasting.",
            Some(levels),
        )
    }

    /// Standard settle question: is a page or app still loading in the screenshot?
    pub fn page_loading() -> Self {
        Self::predicate(
            "page_loading",
            "Is a page or app in the screenshot still loading? Yes: a spinner, a progress bar, a \
             blank or half-drawn page, or grey placeholder blocks where content will appear. No: \
             the page or window is fully drawn, even if it shows an error.",
        )
    }

    /// Standard settle question: is a dialog, sheet, menu, or popover mid-animation?
    pub fn sheet_opening() -> Self {
        Self::predicate(
            "sheet_opening",
            "Is a dialog, sheet, menu or popover in the screenshot caught partway through opening or \
             closing? Yes: it is faded, cut off at an edge or drawn mid-slide. No: it is fully drawn, \
             or none is on screen.",
        )
    }

    /// Standard settle question: is an assistant or agent still working or typing?
    pub fn agent_acting() -> Self {
        Self::predicate(
            "agent_acting",
            "Is an assistant or agent in the screenshot still writing its reply or still working? \
             Yes: a typing indicator, a stop or cancel button next to a reply in progress, or a \
             'thinking' or 'working' label. No: its reply is finished, or no assistant is on screen.",
        )
    }

    /// Standard question: has the screen changed enough to invalidate the remaining plan?
    pub fn needs_replan() -> Self {
        Self::predicate(
            "needs_replan",
            "Given the latest screenshot and the plan in the text, is the plan stale \
             (the screen changed in a way that makes the remaining steps wrong, e.g. a \
             dialog, error, login wall or a different app appeared)?",
        )
    }
}

/// One typed answer returned by the OpenAI Decisions backend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Answer {
    pub name: String,
    pub kind: QuestionKind,
    pub probability: Option<f64>,
    pub choice: Option<String>,
    pub probabilities: Option<BTreeMap<String, f64>>,
    pub score: Option<f64>,
    pub latency_ms: f64,
    pub backend: String,
    pub confidence: Option<f64>,
}

/// One captured, JPEG-encoded screen frame attached to a Decisions request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecisionFrame {
    pub jpeg: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

impl DecisionFrame {
    /// Creates a JPEG-encoded screenshot frame.
    pub fn jpeg(jpeg: Vec<u8>, width: u32, height: u32) -> Self {
        Self {
            jpeg,
            width,
            height,
        }
    }

    /// Base64-encodes the raw JPEG payload without line wrapping.
    pub fn base64(&self) -> String {
        BASE64_STANDARD.encode(&self.jpeg)
    }

    /// Formats the frame as a JPEG `data:` URL matching OpenAI `input_image` parts.
    pub fn data_url(&self) -> String {
        format!("data:image/jpeg;base64,{}", self.base64())
    }
}

/// Errors returned by [`OpenAIDecisions`] validation, transport, and strict response parsing.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum DecisionError {
    #[error("invalid decision question: {0}")]
    InvalidQuestion(String),
    #[error("Decisions requires gpt-6-luna, got {0}")]
    UnsupportedModel(String),
    #[error("no OpenAI API key (set OPENAI_API_KEY)")]
    MissingApiKey,
    #[error("HTTP {status} from {host}: {message}")]
    HttpStatus {
        status: u16,
        host: String,
        message: String,
    },
    /// The backend responded, but its payload was unusable (fail-closed contract).
    /// Messages never include the response body or request URL.
    #[error("malformed decision: {0}")]
    MalformedDecision(String),
    #[error("OpenAI Decisions transport error: {0}")]
    Transport(String),
}

impl DecisionError {
    /// Returns `true` when the backend answered with an unreadable, incomplete, or invalid reply.
    pub fn is_malformed(&self) -> bool {
        matches!(self, Self::MalformedDecision(_))
    }
}

impl From<DecisionError> for ProviderError {
    fn from(err: DecisionError) -> Self {
        match err {
            DecisionError::InvalidQuestion(_)
            | DecisionError::UnsupportedModel(_)
            | DecisionError::MissingApiKey => ProviderError::Config(err.to_string()),
            other => ProviderError::Transport(other.to_string()),
        }
    }
}

/// Validates a batch of [`Question`] items before issuing a Decisions request.
pub fn validate_questions(questions: &[Question]) -> Result<(), DecisionError> {
    let mut seen_names = HashSet::with_capacity(questions.len());
    for q in questions {
        if !seen_names.insert(q.name.as_str()) {
            return Err(DecisionError::InvalidQuestion(
                "Duplicate question name".to_string(),
            ));
        }
    }
    for q in questions {
        if q.name.is_empty() {
            return Err(DecisionError::InvalidQuestion(
                "Invalid question".to_string(),
            ));
        }
        match q.kind {
            QuestionKind::Predicate => {}
            QuestionKind::Choice => {
                let Some(options) = q.options.as_deref() else {
                    return Err(DecisionError::InvalidQuestion(
                        "Provide at least two distinct options".to_string(),
                    ));
                };
                if options.len() < 2 {
                    return Err(DecisionError::InvalidQuestion(
                        "Provide at least two distinct options".to_string(),
                    ));
                }
                let unique: HashSet<&str> = options.iter().map(String::as_str).collect();
                if unique.len() != options.len() {
                    return Err(DecisionError::InvalidQuestion(
                        "Provide at least two distinct options".to_string(),
                    ));
                }
            }
            QuestionKind::Score => {
                if let Some(levels) = q.levels
                    && !(MIN_SCORE_LEVELS..=MAX_SCORE_LEVELS).contains(&levels)
                {
                    return Err(DecisionError::InvalidQuestion(
                        "Provide 2 to 10 score levels".to_string(),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Generates the ordered level descriptions for a `score` question.
pub fn score_levels(q: &Question) -> Vec<String> {
    let count = q.levels.unwrap_or(DEFAULT_SCORE_LEVELS);
    let max_level = count.saturating_sub(1);
    (0..count)
        .map(|i| format!("Level {i} on a scale from 0 to {max_level}"))
        .collect()
}

/// Serializes one [`Question`] into the OpenAI Decisions API wire schema.
pub fn serialize_question(q: &Question) -> Value {
    let mut item = serde_json::Map::new();
    item.insert("name".to_string(), Value::String(q.name.clone()));
    item.insert(
        "type".to_string(),
        Value::String(q.kind.as_str().to_string()),
    );
    item.insert(
        "instructions".to_string(),
        Value::String(q.instructions.clone()),
    );
    match q.kind {
        QuestionKind::Predicate => {}
        QuestionKind::Choice => {
            let choices: Vec<Value> = q
                .options
                .as_deref()
                .unwrap_or(&[])
                .iter()
                .map(|option| json!({ "value": option }))
                .collect();
            item.insert("choices".to_string(), Value::Array(choices));
        }
        QuestionKind::Score => {
            let levels: Vec<Value> = score_levels(q)
                .into_iter()
                .enumerate()
                .map(|(i, description)| {
                    json!({
                        "label": i.to_string(),
                        "description": description,
                    })
                })
                .collect();
            item.insert("levels".to_string(), Value::Array(levels));
        }
    }
    Value::Object(item)
}

/// Encodes a JPEG frame as an OpenAI Responses/Decisions `input_image` content part.
pub fn image_part(frame: &DecisionFrame) -> Value {
    json!({
        "type": "input_image",
        "image_url": frame.data_url(),
    })
}

/// Builds the full JSON request payload for `POST {base_url}/decisions`.
pub fn build_request_body(
    questions: &[Question],
    text: &str,
    images: &[DecisionFrame],
    state: Option<&Value>,
) -> Result<Value, DecisionError> {
    validate_questions(questions)?;
    let mut parts = Vec::with_capacity(
        usize::from(!text.is_empty()) + usize::from(state.is_some()) + images.len(),
    );
    if !text.is_empty() {
        parts.push(json!({ "type": "input_text", "text": text }));
    }
    if let Some(data) = state {
        parts.push(json!({ "type": "input_json", "data": data }));
    }
    for frame in images {
        parts.push(image_part(frame));
    }
    let wire_questions: Vec<Value> = questions.iter().map(serialize_question).collect();
    Ok(json!({
        "model": REQUIRED_MODEL,
        "input": [{ "role": "user", "content": parts }],
        "questions": wire_questions,
    }))
}

fn malformed(reason: &str) -> DecisionError {
    DecisionError::MalformedDecision(reason.to_string())
}

fn parse_bounded_number(value: &Value, maximum: f64) -> Result<f64, DecisionError> {
    let Some(num) = value.as_f64() else {
        return Err(malformed("Invalid decision value"));
    };
    if !num.is_finite() || num < 0.0 || num > maximum {
        return Err(malformed("Invalid decision value"));
    }
    Ok(num)
}

fn scalar_key(value: &Value) -> Result<String, DecisionError> {
    match value {
        Value::String(s) => Ok(s.clone()),
        Value::Number(n) => Ok(n.to_string()),
        Value::Bool(b) => Ok(b.to_string()),
        _ => Err(malformed("Invalid probabilities")),
    }
}

fn parse_probabilities(
    raw: &Value,
    question: &Question,
) -> Result<BTreeMap<String, f64>, DecisionError> {
    let entries: Vec<(String, &Value)> = match raw {
        Value::Array(items) => {
            let mut pairs = Vec::with_capacity(items.len());
            let mut seen = HashSet::with_capacity(items.len());
            for item in items {
                let obj = item
                    .as_object()
                    .ok_or_else(|| malformed("Invalid probabilities"))?;
                let key_val = obj
                    .get("value")
                    .ok_or_else(|| malformed("Invalid probabilities"))?;
                let prob_val = obj
                    .get("probability")
                    .ok_or_else(|| malformed("Invalid probabilities"))?;
                let key = scalar_key(key_val)?;
                if !seen.insert(key.clone()) {
                    return Err(malformed("Invalid probabilities"));
                }
                pairs.push((key, prob_val));
            }
            pairs
        }
        Value::Object(map) => map.iter().map(|(k, v)| (k.clone(), v)).collect(),
        _ => return Err(malformed("Invalid probabilities")),
    };

    if question.kind == QuestionKind::Choice {
        let expected: HashSet<&str> = question
            .options
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .map(String::as_str)
            .collect();
        let actual: HashSet<&str> = entries.iter().map(|(k, _)| k.as_str()).collect();
        if actual != expected {
            return Err(malformed("Invalid choice probabilities"));
        }
    }

    let mut parsed = BTreeMap::new();
    for (k, v) in entries {
        parsed.insert(k, parse_bounded_number(v, 1.0)?);
    }
    Ok(parsed)
}

/// Strictly validates and converts the JSON `answers` array into typed [`Answer`] structs.
///
/// Any structural error, missing/duplicate/extra answer, refusal, wrong type, unknown choice,
/// or out-of-range value fails closed with [`DecisionError::MalformedDecision`].
pub fn parse_answers(
    questions: &[Question],
    rows: &Value,
    backend: &str,
    elapsed_ms: f64,
) -> Result<Vec<Answer>, DecisionError> {
    let list = rows
        .as_array()
        .ok_or_else(|| malformed("Decision answers must be a list"))?;

    let mut by_name: HashMap<&str, &serde_json::Map<String, Value>> =
        HashMap::with_capacity(list.len());
    for row in list {
        let obj = row
            .as_object()
            .ok_or_else(|| malformed("Invalid decision answer"))?;
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| malformed("Invalid decision answer"))?;
        if by_name.insert(name, obj).is_some() {
            return Err(malformed("Incomplete or duplicate decision answers"));
        }
    }

    if list.len() != questions.len()
        || questions
            .iter()
            .any(|q| !by_name.contains_key(q.name.as_str()))
    {
        return Err(malformed("Incomplete or duplicate decision answers"));
    }

    let mut result = Vec::with_capacity(questions.len());
    for q in questions {
        let row = by_name[q.name.as_str()];
        if let Some(kind_val) = row.get("type")
            && kind_val.as_str() != Some(q.kind.as_str())
        {
            return Err(DecisionError::MalformedDecision(format!(
                "Refusal or wrong type for {}",
                q.name
            )));
        }

        let mut answer = Answer {
            name: q.name.clone(),
            kind: q.kind,
            probability: None,
            choice: None,
            probabilities: None,
            score: None,
            latency_ms: elapsed_ms,
            backend: backend.to_string(),
            confidence: None,
        };

        match q.kind {
            QuestionKind::Predicate => {
                let raw = row
                    .get("probability")
                    .ok_or_else(|| malformed("Missing probability in decision answer"))?;
                answer.probability = Some(parse_bounded_number(raw, 1.0)?);
            }
            QuestionKind::Choice => {
                let raw = row
                    .get("choice")
                    .ok_or_else(|| malformed("Missing choice in decision answer"))?;
                let choice = raw.as_str().ok_or_else(|| malformed("Unknown choice"))?;
                let valid = q
                    .options
                    .as_deref()
                    .is_some_and(|opts| opts.iter().any(|opt| opt == choice));
                if !valid {
                    return Err(malformed("Unknown choice"));
                }
                answer.choice = Some(choice.to_string());
            }
            QuestionKind::Score => {
                let raw = row
                    .get("score")
                    .ok_or_else(|| malformed("Missing score in decision answer"))?;
                let max_score = f64::from(q.levels.unwrap_or(DEFAULT_SCORE_LEVELS) - 1);
                answer.score = Some(parse_bounded_number(raw, max_score)?);
            }
        }

        if let Some(probs) = row.get("probabilities")
            && !probs.is_null()
        {
            answer.probabilities = Some(parse_probabilities(probs, q)?);
        }

        if let Some(confidence) = row.get("confidence")
            && !confidence.is_null()
        {
            answer.confidence = Some(parse_bounded_number(confidence, 1.0)?);
        }

        result.push(answer);
    }

    Ok(result)
}

/// Strictly parses a raw HTTP 200 body from `/decisions`.
///
/// Any non-JSON body or object lacking an `answers` array returns
/// [`DecisionError::MalformedDecision`] without echoing the raw body or URL.
pub fn parse_response_bytes(
    questions: &[Question],
    body: &[u8],
    backend: &str,
    elapsed_ms: f64,
) -> Result<Vec<Answer>, DecisionError> {
    let reply: Value =
        serde_json::from_slice(body).map_err(|_| malformed("Decisions reply is not JSON"))?;
    let obj = reply
        .as_object()
        .ok_or_else(|| malformed("Decisions reply is not an answers object"))?;
    let answers = obj
        .get("answers")
        .ok_or_else(|| malformed("Decisions reply is not an answers object"))?;
    parse_answers(questions, answers, backend, elapsed_ms)
}

/// Extracts the bare host name from a URL for safe error reporting (never includes path or query).
pub fn extract_host(url: &str) -> String {
    let trimmed = url.trim();
    let without_scheme = trimmed.split_once("://").map_or(trimmed, |(_, rest)| rest);
    let authority = without_scheme.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, hp)| hp);
    if host_port.starts_with('[') {
        host_port
            .split(']')
            .next()
            .unwrap_or("")
            .trim_start_matches('[')
            .to_string()
    } else {
        host_port.split(':').next().unwrap_or("").to_string()
    }
}

/// Extracts a concise, credential-redacted error message from a non-2xx HTTP response body.
pub fn safe_error_text(body: &[u8]) -> String {
    let raw = String::from_utf8_lossy(body);
    let mut message = raw.trim().to_string();
    if let Ok(parsed) = serde_json::from_str::<Value>(&raw) {
        let err_val = parsed
            .as_object()
            .and_then(|obj| obj.get("error"))
            .unwrap_or(&parsed);
        let err_val = err_val
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(|item| item.as_object().and_then(|o| o.get("error")).or(Some(item)))
            .unwrap_or(err_val);
        if let Some(obj) = err_val.as_object() {
            let text = obj
                .get("message")
                .or_else(|| obj.get("type"))
                .or_else(|| obj.get("status"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| err_val.to_string());
            let code = obj.get("code").or_else(|| obj.get("status")).and_then(|v| {
                v.as_str()
                    .map(ToOwned::to_owned)
                    .or_else(|| v.as_i64().map(|i| i.to_string()))
            });
            message = match code {
                Some(c) if !text.contains(&c) => format!("{text} ({c})"),
                _ => text,
            };
        } else if let Some(s) = err_val.as_str() {
            message = s.to_string();
        } else {
            message = err_val.to_string();
        }
    }
    // Scrub before truncating so a secret is never left partially visible at the boundary.
    redact_provider_text(&message)
        .chars()
        .take(MAX_ERROR_BODY_CHARS)
        .collect()
}

fn resolve_key_from(
    explicit: Option<&str>,
    env_val: Option<&str>,
) -> Result<String, DecisionError> {
    if let Some(k) = explicit.map(str::trim).filter(|k| !k.is_empty()) {
        return Ok(k.to_string());
    }
    if let Some(k) = env_val.map(str::trim).filter(|k| !k.is_empty()) {
        return Ok(k.to_string());
    }
    Err(DecisionError::MissingApiKey)
}

fn transport_error_summary(err: &reqwest::Error) -> String {
    // Emit only the error category rather than Display text, which carries the full endpoint URL.
    if err.is_timeout() {
        "timeout".to_string()
    } else if err.is_connect() {
        "connect error".to_string()
    } else if err.is_request() {
        "request error".to_string()
    } else if err.is_body() {
        "body error".to_string()
    } else if err.is_decode() {
        "decode error".to_string()
    } else {
        "http error".to_string()
    }
}

/// Builds a keep-alive `reqwest::Client` matching Freefall's pooling, loopback proxy bypass,
/// redirect prohibition, and `30 s` / `10 s` Decisions timeout settings.
pub fn build_http_client(base_url: &str) -> Result<reqwest::Client, DecisionError> {
    let mut builder = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(REQUEST_TIMEOUT)
        .connect_timeout(CONNECT_TIMEOUT)
        .pool_idle_timeout(Duration::from_secs(HTTP_KEEPALIVE_SECS))
        .redirect(reqwest::redirect::Policy::none())
        .tcp_nodelay(true);
    if is_loopback_url(base_url) {
        builder = builder.no_proxy();
    }
    builder
        .build()
        .map_err(|e| DecisionError::Transport(redact_provider_text(&e.to_string())))
}

/// Pure-Rust OpenAI Decisions API client (`openai:gpt-6-luna`).
///
/// Cloning shares the underlying `reqwest::Client` connection pool so batched `risk`,
/// `step_done`, and `needs_replan` calls reuse a warm TLS connection.
#[derive(Clone)]
pub struct OpenAIDecisions {
    api_key: Option<String>,
    base_url: String,
    client: reqwest::Client,
}

impl fmt::Debug for OpenAIDecisions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAIDecisions")
            .field("name", &Self::NAME)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("base_url", &self.base_url)
            .finish()
    }
}

impl OpenAIDecisions {
    /// Canonical decider identifier (`"openai:gpt-6-luna"`).
    pub const NAME: &'static str = DECIDER_NAME;
    /// Required Decisions API model identifier (`"gpt-6-luna"`).
    pub const MODEL: &'static str = REQUIRED_MODEL;

    /// Creates a client with a pooled keep-alive `reqwest::Client`.
    pub fn new(
        api_key: Option<String>,
        base_url: impl Into<String>,
    ) -> Result<Self, DecisionError> {
        let base_url = base_url.into();
        let client = build_http_client(&base_url)?;
        Ok(Self::with_client(api_key, base_url, client))
    }

    /// Creates a client reusing a caller-supplied `reqwest::Client` pool.
    pub fn with_client(
        api_key: Option<String>,
        base_url: impl Into<String>,
        client: reqwest::Client,
    ) -> Self {
        let cleaned_key = api_key
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty());
        Self {
            api_key: cleaned_key,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            client,
        }
    }

    /// Factory matching Freefall's `openai_decisions.create(model, config)`.
    ///
    /// Accepts `None`, `Some("")`, or `Some("gpt-6-luna")`; rejects any other model name.
    pub fn create(
        model: Option<&str>,
        api_key: Option<String>,
        base_url: Option<&str>,
    ) -> Result<Self, DecisionError> {
        if let Some(m) = model
            && !m.is_empty()
            && m != REQUIRED_MODEL
        {
            return Err(DecisionError::UnsupportedModel(m.to_string()));
        }
        let resolved_base = base_url
            .map(str::trim)
            .filter(|u| !u.is_empty())
            .unwrap_or(DEFAULT_BASE_URL);
        Self::new(api_key, resolved_base)
    }

    /// Canonical decider name (`"openai:gpt-6-luna"`).
    pub fn name(&self) -> &'static str {
        Self::NAME
    }

    /// Base URL without a trailing slash.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Resolves the bearer API key from the configured value or `OPENAI_API_KEY`.
    pub fn resolve_api_key(&self) -> Result<String, DecisionError> {
        let env_val = std::env::var("OPENAI_API_KEY").ok();
        resolve_key_from(self.api_key.as_deref(), env_val.as_deref())
    }

    /// Pre-warms DNS + TCP + TLS for a remote HTTPS origin with an unauthenticated `HEAD`.
    /// Returns `false` for non-HTTPS or loopback targets, or if the probe fails.
    pub async fn warm(&self) -> bool {
        if !self.base_url.to_ascii_lowercase().starts_with("https://")
            || is_loopback_url(&self.base_url)
        {
            return false;
        }
        let root = format!("{}/", url_origin(&self.base_url));
        tokio::time::timeout(WARM_TIMEOUT, self.client.head(root).send())
            .await
            .is_ok_and(|res| res.is_ok())
    }

    /// Evaluates one or more [`Question`] items against a shared observation in a single POST.
    ///
    /// Returns `Ok(Vec::new())` immediately without touching the network or requiring an API key
    /// when `questions` is empty. Validates questions before resolving the key or connecting.
    pub async fn decide(
        &self,
        questions: &[Question],
        text: &str,
        images: &[DecisionFrame],
        state: Option<&Value>,
    ) -> Result<Vec<Answer>, DecisionError> {
        if questions.is_empty() {
            return Ok(Vec::new());
        }
        let body = build_request_body(questions, text, images, state)?;
        let start = Instant::now();
        let key = self.resolve_api_key()?;
        let endpoint = format!("{}/decisions", self.base_url);
        let auth = format!("Bearer {key}");

        let response = self
            .client
            .post(&endpoint)
            .header(AUTHORIZATION, auth)
            .header(CONTENT_TYPE, "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| DecisionError::Transport(transport_error_summary(&e)))?;

        let status = response.status();
        let bytes = response
            .bytes()
            .await
            .map_err(|e| DecisionError::Transport(transport_error_summary(&e)))?;

        if !status.is_success() {
            return Err(DecisionError::HttpStatus {
                status: status.as_u16(),
                host: extract_host(&self.base_url),
                message: safe_error_text(&bytes),
            });
        }

        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        parse_response_bytes(questions, &bytes, Self::NAME, elapsed_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn sample_frame() -> DecisionFrame {
        DecisionFrame::jpeg(b"abc".to_vec(), 2, 1)
    }

    fn sample_questions() -> Vec<Question> {
        vec![
            Question::predicate("done", "Open?"),
            Question::choice("target", "Which?", ["a", "b"]),
            Question::score("risk", "Risk?", Some(3)),
        ]
    }

    async fn spawn_one_shot_server(
        status_line: &'static str,
        content_type: &'static str,
        response_body: Vec<u8>,
    ) -> (String, tokio::task::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let mut header_end = None;
            let mut content_length = 0usize;

            loop {
                let n = socket.read(&mut chunk).await.unwrap();
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                if header_end.is_none()
                    && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    let end = pos + 4;
                    header_end = Some(end);
                    let headers = String::from_utf8_lossy(&buf[..pos]);
                    for line in headers.lines() {
                        if let Some((k, v)) = line.split_once(':')
                            && k.trim().eq_ignore_ascii_case("content-length")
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

            let resp_head = format!(
                "HTTP/1.1 {status_line}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                response_body.len()
            );
            socket.write_all(resp_head.as_bytes()).await.unwrap();
            socket.write_all(&response_body).await.unwrap();
            socket.flush().await.unwrap();
            String::from_utf8_lossy(&buf).into_owned()
        });
        (format!("http://127.0.0.1:{}/v1", addr.port()), handle)
    }

    #[test]
    fn standard_question_builders_have_expected_shapes() {
        let q1 = Question::addressed_to_agent();
        assert_eq!(q1.name, "addressed_to_agent");
        assert_eq!(q1.kind, QuestionKind::Predicate);

        let q2 = Question::target(["ok", "cancel"]);
        assert_eq!(q2.name, "target");
        assert_eq!(q2.kind, QuestionKind::Choice);
        assert_eq!(
            q2.options.as_deref(),
            Some(["ok".to_string(), "cancel".to_string()].as_slice())
        );

        assert_eq!(Question::step_done().kind, QuestionKind::Predicate);
        assert_eq!(Question::risk(5).levels, Some(5));
        assert_eq!(Question::page_loading().name, "page_loading");
        assert_eq!(Question::sheet_opening().name, "sheet_opening");
        assert_eq!(Question::agent_acting().name, "agent_acting");
        assert_eq!(Question::needs_replan().name, "needs_replan");
    }

    #[test]
    fn validate_questions_accepts_valid_and_rejects_invalid() {
        assert!(validate_questions(&sample_questions()).is_ok());
        assert!(validate_questions(&[]).is_ok());

        let dup = vec![Question::predicate("x", "a"), Question::predicate("x", "b")];
        assert!(matches!(
            validate_questions(&dup),
            Err(DecisionError::InvalidQuestion(_))
        ));

        let empty_name = vec![Question::predicate("", "a")];
        assert!(matches!(
            validate_questions(&empty_name),
            Err(DecisionError::InvalidQuestion(_))
        ));

        let one_opt = vec![Question::choice("c", "?", ["only"])];
        assert!(matches!(
            validate_questions(&one_opt),
            Err(DecisionError::InvalidQuestion(_))
        ));

        let dup_opt = vec![Question::choice("c", "?", ["a", "a"])];
        assert!(matches!(
            validate_questions(&dup_opt),
            Err(DecisionError::InvalidQuestion(_))
        ));

        let none_opt = vec![Question {
            name: "c".into(),
            kind: QuestionKind::Choice,
            instructions: "?".into(),
            options: None,
            levels: None,
        }];
        assert!(matches!(
            validate_questions(&none_opt),
            Err(DecisionError::InvalidQuestion(_))
        ));

        assert!(matches!(
            validate_questions(&[Question::score("s", "?", Some(1))]),
            Err(DecisionError::InvalidQuestion(_))
        ));
        assert!(matches!(
            validate_questions(&[Question::score("s", "?", Some(11))]),
            Err(DecisionError::InvalidQuestion(_))
        ));
        assert!(validate_questions(&[Question::score("s", "?", Some(2))]).is_ok());
        assert!(validate_questions(&[Question::score("s", "?", Some(10))]).is_ok());
        assert!(validate_questions(&[Question::score("s", "?", None)]).is_ok());
    }

    #[test]
    fn score_levels_and_request_body_match_wire_schema() {
        let default_score = Question::score("risk", "Risk?", None);
        assert_eq!(
            score_levels(&default_score),
            vec![
                "Level 0 on a scale from 0 to 4",
                "Level 1 on a scale from 0 to 4",
                "Level 2 on a scale from 0 to 4",
                "Level 3 on a scale from 0 to 4",
                "Level 4 on a scale from 0 to 4",
            ]
        );

        let state = json!({ "a": 1 });
        let body = build_request_body(&sample_questions(), "test", &[sample_frame()], Some(&state))
            .unwrap();

        assert_eq!(body["model"], "gpt-6-luna");
        assert_eq!(body["input"][0]["role"], "user");
        assert_eq!(
            body["input"][0]["content"][0],
            json!({ "type": "input_text", "text": "test" })
        );
        assert_eq!(
            body["input"][0]["content"][1],
            json!({ "type": "input_json", "data": { "a": 1 } })
        );
        assert_eq!(
            body["input"][0]["content"][2],
            json!({ "type": "input_image", "image_url": "data:image/jpeg;base64,YWJj" })
        );
        assert_eq!(body["questions"][0]["type"], "predicate");
        assert_eq!(
            body["questions"][1]["choices"],
            json!([{ "value": "a" }, { "value": "b" }])
        );
        assert_eq!(body["questions"][2]["levels"].as_array().unwrap().len(), 3);
        assert_eq!(body["questions"][2]["levels"][0]["label"], "0");
        assert_eq!(
            body["questions"][2]["levels"][2]["description"],
            "Level 2 on a scale from 0 to 2"
        );

        // Empty text and no state/images produce an empty content array.
        let minimal = build_request_body(&sample_questions()[..1], "", &[], None).unwrap();
        assert_eq!(minimal["input"][0]["content"], json!([]));
    }

    #[test]
    fn parse_answers_supports_out_of_order_batch_and_both_probability_shapes() {
        let qs = sample_questions();
        let rows = json!([
            { "name": "risk", "type": "score", "score": 1.25 },
            {
                "name": "target",
                "type": "choice",
                "choice": "a",
                "confidence": 0.91,
                "probabilities": [
                    { "value": "a", "probability": 0.8 },
                    { "value": "b", "probability": 0.2 }
                ]
            },
            { "name": "done", "probability": 0.3 }
        ]);
        let parsed = parse_answers(&qs, &rows, DECIDER_NAME, 12.5).unwrap();
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0].name, "done");
        assert_eq!(parsed[0].probability, Some(0.3));
        assert_eq!(parsed[0].backend, DECIDER_NAME);
        assert_eq!(parsed[0].latency_ms, 12.5);

        assert_eq!(parsed[1].choice.as_deref(), Some("a"));
        assert_eq!(parsed[1].confidence, Some(0.91));
        let probs = parsed[1].probabilities.as_ref().unwrap();
        assert_eq!(probs.get("a"), Some(&0.8));
        assert_eq!(probs.get("b"), Some(&0.2));

        assert_eq!(parsed[2].score, Some(1.25));

        // Object-form probabilities also parse cleanly.
        let obj_rows = json!([{
            "name": "target",
            "type": "choice",
            "choice": "b",
            "probabilities": { "a": 0.1, "b": 0.9 }
        }]);
        let single = parse_answers(&qs[1..2], &obj_rows, DECIDER_NAME, 1.0).unwrap();
        assert_eq!(
            single[0].probabilities.as_ref().unwrap().get("b"),
            Some(&0.9)
        );
    }

    #[test]
    fn parse_response_bytes_fails_closed_on_malformed_replies() {
        let risk = vec![Question::predicate("risk", "how risky is this action")];
        let malformed_bodies: &[(&str, &[u8])] = &[
            ("not-json", b"<html>502 Bad Gateway</html>"),
            ("answers-not-a-list", br#"{"answers": 5}"#),
            ("answers-object", br#"{"answers": {}}"#),
            ("body-is-a-list", br#"["answers"]"#),
            ("no-answers-key", br#"{"ok": true}"#),
            ("empty-body", b""),
            (
                "prob-is-text",
                br#"{"answers": [{"name": "risk", "type": "predicate", "probability": "high"}]}"#,
            ),
            (
                "prob-is-bool",
                br#"{"answers": [{"name": "risk", "type": "predicate", "probability": false}]}"#,
            ),
            (
                "prob-negative",
                br#"{"answers": [{"name": "risk", "type": "predicate", "probability": -1}]}"#,
            ),
            (
                "prob-too-high",
                br#"{"answers": [{"name": "risk", "type": "predicate", "probability": 4}]}"#,
            ),
            (
                "no-name",
                br#"{"answers": [{"type": "predicate", "probability": 0.1}]}"#,
            ),
            (
                "wrong-name",
                br#"{"answers": [{"name": "other", "type": "predicate", "probability": 0.1}]}"#,
            ),
            (
                "refusal",
                br#"{"answers": [{"name": "risk", "type": "refusal"}]}"#,
            ),
            (
                "duplicate-answer",
                br#"{"answers": [{"name": "risk", "probability": 0.1}, {"name": "risk", "probability": 0.2}]}"#,
            ),
            (
                "missing-probability",
                br#"{"answers": [{"name": "risk", "type": "predicate"}]}"#,
            ),
            (
                "bad-confidence",
                br#"{"answers": [{"name": "risk", "probability": 0.5, "confidence": 1.5}]}"#,
            ),
        ];

        for (label, body) in malformed_bodies {
            let err = parse_response_bytes(&risk, body, DECIDER_NAME, 1.0)
                .expect_err(&format!("expected malformed error for {label}"));
            assert!(
                err.is_malformed(),
                "expected MalformedDecision for {label}: {err}"
            );
            assert!(
                !err.to_string().contains("502"),
                "error leaked body for {label}: {err}"
            );
        }

        // Choice and score specific malformed cases.
        let choice = vec![Question::choice("target", "?", ["a", "b"])];
        let unknown_choice =
            br#"{"answers": [{"name": "target", "type": "choice", "choice": "c"}]}"#;
        assert!(
            parse_response_bytes(&choice, unknown_choice, DECIDER_NAME, 1.0)
                .unwrap_err()
                .is_malformed()
        );

        let missing_prob_key = br#"{"answers": [{"name": "target", "type": "choice", "choice": "a", "probabilities": {"a": 1.0}}]}"#;
        assert!(
            parse_response_bytes(&choice, missing_prob_key, DECIDER_NAME, 1.0)
                .unwrap_err()
                .is_malformed()
        );

        let dup_prob_arr = br#"{"answers": [{"name": "target", "type": "choice", "choice": "a", "probabilities": [{"value":"a","probability":0.5},{"value":"a","probability":0.5}]}]}"#;
        assert!(
            parse_response_bytes(&choice, dup_prob_arr, DECIDER_NAME, 1.0)
                .unwrap_err()
                .is_malformed()
        );

        let score = vec![Question::score("risk", "?", Some(3))];
        let score_oob = br#"{"answers": [{"name": "risk", "type": "score", "score": 2.5}]}"#;
        assert!(
            parse_response_bytes(&score, score_oob, DECIDER_NAME, 1.0)
                .unwrap_err()
                .is_malformed()
        );
    }

    #[test]
    fn create_enforces_model_and_redacts_debug_key() {
        let d = OpenAIDecisions::create(None, Some("sk-secret123".into()), None).unwrap();
        assert_eq!(d.name(), "openai:gpt-6-luna");
        assert_eq!(d.base_url(), "https://api.openai.com/v1");
        let dbg = format!("{d:?}");
        assert!(dbg.contains("[REDACTED]"));
        assert!(!dbg.contains("sk-secret123"));

        let d2 = OpenAIDecisions::create(
            Some("gpt-6-luna"),
            Some("k".into()),
            Some("https://example.test/v1/"),
        )
        .unwrap();
        assert_eq!(d2.base_url(), "https://example.test/v1");

        let d3 = OpenAIDecisions::create(Some(""), None, None).unwrap();
        assert_eq!(d3.base_url(), DEFAULT_BASE_URL);

        let err = OpenAIDecisions::create(Some("gpt-5"), None, None).unwrap_err();
        assert_eq!(err, DecisionError::UnsupportedModel("gpt-5".into()));
    }

    #[test]
    fn extract_host_and_safe_error_text_scrub_sensitive_details() {
        assert_eq!(
            extract_host("https://api.openai.com/v1/decisions?x=1"),
            "api.openai.com"
        );
        assert_eq!(extract_host("http://127.0.0.1:8080/v1"), "127.0.0.1");
        assert_eq!(extract_host("http://[::1]:1234/v1"), "::1");
        assert_eq!(
            extract_host("https://user:pass@proxy.local:443/v1"),
            "proxy.local"
        );

        let body = br#"{"error":{"message":"Incorrect API key provided: sk-1234567890abcdefghijklmnop","code":"invalid_api_key"}}"#;
        let scrubbed = safe_error_text(body);
        assert!(!scrubbed.contains("sk-1234567890abcdefghijklmnop"));
        assert!(scrubbed.contains("invalid_api_key"));
    }

    #[test]
    fn resolve_key_from_prefers_explicit_then_env_and_rejects_blank() {
        assert_eq!(
            resolve_key_from(Some("  exp  "), Some("env")).unwrap(),
            "exp"
        );
        assert_eq!(resolve_key_from(Some("   "), Some("env")).unwrap(), "env");
        assert_eq!(resolve_key_from(None, Some("env")).unwrap(), "env");
        assert_eq!(
            resolve_key_from(None, Some("")).unwrap_err(),
            DecisionError::MissingApiKey
        );
        assert_eq!(
            resolve_key_from(None, None).unwrap_err(),
            DecisionError::MissingApiKey
        );
    }

    #[tokio::test]
    async fn decide_loopback_batch_roundtrip() {
        let reply = serde_json::to_vec(&json!({
            "answers": [
                { "name": "risk", "type": "score", "score": 1.25 },
                {
                    "name": "target",
                    "type": "choice",
                    "choice": "a",
                    "probabilities": [
                        { "value": "a", "probability": 0.8 },
                        { "value": "b", "probability": 0.2 }
                    ]
                },
                { "name": "done", "type": "predicate", "probability": 0.3 }
            ]
        }))
        .unwrap();

        let (base_url, server) = spawn_one_shot_server("200 OK", "application/json", reply).await;
        let client = OpenAIDecisions::new(Some("test-key".into()), base_url).unwrap();
        let state = json!({ "a": 1 });
        let answers = client
            .decide(&sample_questions(), "test", &[sample_frame()], Some(&state))
            .await
            .unwrap();

        let raw_req = server.await.unwrap();
        let (head, body_str) = raw_req.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("POST /v1/decisions HTTP/1.1\r\n"));
        assert!(
            head.to_ascii_lowercase()
                .contains("authorization: bearer test-key")
        );
        let sent: Value = serde_json::from_str(body_str).unwrap();
        assert_eq!(
            sent["input"][0]["content"][1],
            json!({ "type": "input_json", "data": { "a": 1 } })
        );
        assert_eq!(sent["questions"][1]["choices"][0]["value"], "a");
        assert_eq!(sent["questions"][2]["levels"].as_array().unwrap().len(), 3);

        assert_eq!(answers[0].probability, Some(0.3));
        assert_eq!(
            answers[1].probabilities.as_ref().unwrap().get("a"),
            Some(&0.8)
        );
        assert_eq!(
            answers[1].probabilities.as_ref().unwrap().get("b"),
            Some(&0.2)
        );
        assert_eq!(answers[2].score, Some(1.25));
        assert_eq!(answers[0].backend, "openai:gpt-6-luna");
        assert!(answers[0].latency_ms > 0.0);
    }

    #[tokio::test]
    async fn decide_loopback_malformed_and_http_error_distinction() {
        let (base_url, server) = spawn_one_shot_server(
            "200 OK",
            "text/html",
            b"<html>502 Bad Gateway</html>".to_vec(),
        )
        .await;
        let client = OpenAIDecisions::new(Some("k".into()), base_url).unwrap();
        let err = client
            .decide(&[Question::predicate("risk", "risky?")], "", &[], None)
            .await
            .unwrap_err();
        let _ = server.await.unwrap();
        assert!(err.is_malformed());
        assert!(!err.to_string().contains("502"));
        assert!(!err.to_string().contains("127.0.0.1"));

        let (err_url, err_server) = spawn_one_shot_server(
            "503 Service Unavailable",
            "application/json",
            br#"{"error":{"message":"service unavailable","code":"overloaded"}}"#.to_vec(),
        )
        .await;
        let err_client = OpenAIDecisions::new(Some("k".into()), err_url).unwrap();
        let http_err = err_client
            .decide(&[Question::predicate("risk", "risky?")], "", &[], None)
            .await
            .unwrap_err();
        let _ = err_server.await.unwrap();
        assert!(!http_err.is_malformed());
        assert!(matches!(
            http_err,
            DecisionError::HttpStatus { status: 503, ref host, ref message }
                if host == "127.0.0.1" && message.contains("service unavailable")
        ));
    }

    #[tokio::test]
    async fn decide_empty_and_invalid_do_not_connect() {
        let client = OpenAIDecisions::new(None, "http://127.0.0.1:1/v1").unwrap();
        assert!(client.decide(&[], "", &[], None).await.unwrap().is_empty());

        let dup = vec![Question::predicate("x", "a"), Question::predicate("x", "b")];
        assert!(matches!(
            client.decide(&dup, "", &[], None).await,
            Err(DecisionError::InvalidQuestion(_))
        ));

        let bad_score = vec![Question::score("x", "?", Some(11))];
        assert!(matches!(
            client.decide(&bad_score, "", &[], None).await,
            Err(DecisionError::InvalidQuestion(_))
        ));
    }
}
