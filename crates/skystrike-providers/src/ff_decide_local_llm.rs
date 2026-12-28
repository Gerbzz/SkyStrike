//! Pure-Rust System One decision adapters for TypeSafe Jev and local NVIDIA Nemotron 3.5 Decision.
//!
//! Clean-room Rust 2024 implementation of Freefall's `decide/jev.py` and `decide/nemotron.py`
//! built directly on the shared question/answer validation contract in [`crate::ff_decide_struct`]:
//! - [`systemone_questions`] and [`systemone_answers`] implement the shared System One wire format
//!   (`noul` <-> `predicate`, `choice` criteria map, `score` level descriptions, and strict
//!   fail-closed answer validation).
//! - [`JevDecider`] talks directly to TypeSafe (`POST {base_url}/systemone`, optional base64 JPEG
//!   `assets` + `TypeSafe-Danger-Zone-Images: true`) or through OpenRouter's Decisions API
//!   (`POST {base_url}/decisions` with inline `image_url` parts in a `state` array).
//! - [`NemotronDecider`] talks to a local vLLM or SGLang server (`POST {base_url}/systemone`)
//!   with zero authentication headers, text-only enforcement (`TEXT_ONLY = true`), fail-closed
//!   [`LocalLlmDecisionError::MalformedDecision`] on any HTTP `>= 400` or unreadable/incomplete
//!   reply (never echoing reply bodies, URLs, hosts, or ports), and transport errors on
//!   unreachable/timed-out servers.

use std::collections::hash_map::RandomState;
use std::fmt;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderName, HeaderValue};
use serde_json::{Map, Value, json};
use skyproto::transport::{HTTP_KEEPALIVE_SECS, is_loopback_url, url_origin};
use thiserror::Error;

use crate::ProviderError;
pub use crate::ff_decide_struct::{Answer, DecisionKind, Question, StructuredImage};
use crate::ff_decide_struct::{DecisionError, levels, parse_answers_with_latency, validate};
use crate::router::redact_provider_text;

/// Default model name for direct TypeSafe Jev (`jev`).
pub const JEV_DEFAULT_MODEL: &str = "jev-latest";
/// Default TypeSafe System One API base URL.
pub const DEFAULT_TYPESAFE_BASE_URL: &str = "https://api.typesafe.ai/v1";
/// Default OpenRouter API base URL for `jev:openrouter:<model>`.
pub const DEFAULT_OPENROUTER_BASE_URL: &str = "https://openrouter.ai/api/v1";
/// Environment variable holding the direct TypeSafe API key.
pub const TYPESAFE_API_KEY_ENV: &str = "TYPESAFE_API_KEY";
/// Environment variable holding the OpenRouter API key.
pub const OPENROUTER_API_KEY_ENV: &str = "OPENROUTER_API_KEY";
/// Opt-in header sent to TypeSafe direct `/systemone` when image assets are attached.
pub const TYPESAFE_IMAGES_HEADER: &str = "typesafe-danger-zone-images";
/// Total per-request timeout for Jev / OpenRouter calls (matches `httpx.Timeout(30.0)`).
pub const JEV_TIMEOUT: Duration = Duration::from_secs(30);

/// Default model name for local NVIDIA Nemotron 3.5 Decision (`nemotron`).
pub const NEMOTRON_DEFAULT_MODEL: &str = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4";
/// Default loopback vLLM/SGLang base URL for Nemotron Decision.
pub const DEFAULT_NEMOTRON_BASE_URL: &str = "http://127.0.0.1:8000/v1";
/// Environment variable overriding the Nemotron server base URL.
pub const NEMOTRON_BASE_URL_ENV: &str = "FREEFALL_NEMOTRON_BASE_URL";
/// Total per-request timeout for local Nemotron calls (matches `timeout=10`).
pub const NEMOTRON_TIMEOUT: Duration = Duration::from_secs(10);

/// TCP/TLS connect timeout for System One decision calls.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Default User-Agent header sent on System One HTTP requests.
pub const USER_AGENT: &str = "skystrike-freefall/0.4";

const WARM_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_ERROR_BODY_CHARS: usize = 400;
const HEADER_TYPESAFE_IMAGES: HeaderName = HeaderName::from_static("typesafe-danger-zone-images");

static ASSET_UUID_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Errors returned by [`JevDecider`], [`NemotronDecider`], and System One parsing helpers.
///
/// [`LocalLlmDecisionError::MalformedDecision`] and [`LocalLlmDecisionError::Transport`] messages
/// never echo response bodies, endpoint URLs, host/port pairs, or API keys.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum LocalLlmDecisionError {
    /// Caller supplied invalid questions, spec, or text-only input (mirrors Python `ValueError`).
    #[error("{0}")]
    InvalidInput(String),
    /// Neither explicit configuration nor the expected environment variable provided an API key.
    #[error("no {vendor} API key (set {env_var})")]
    MissingApiKey {
        vendor: &'static str,
        env_var: &'static str,
    },
    /// Non-2xx HTTP status returned by Jev or OpenRouter with credential-redacted summary.
    #[error("HTTP {status} from {host}: {message}")]
    HttpStatus {
        status: u16,
        host: String,
        message: String,
    },
    /// Backend answered, but with nothing usable (fail-closed contract).
    #[error("{0}")]
    MalformedDecision(String),
    /// Unreachable server, connect failure, timeout, or HTTP transport error.
    #[error("local LLM decision transport error: {0}")]
    Transport(String),
}

impl LocalLlmDecisionError {
    /// Returns `true` when the backend answered with an unreadable, incomplete, or invalid reply.
    pub fn is_malformed(&self) -> bool {
        matches!(self, Self::MalformedDecision(_))
    }
}

impl From<DecisionError> for LocalLlmDecisionError {
    fn from(err: DecisionError) -> Self {
        match err {
            DecisionError::InvalidQuestion(msg) => Self::InvalidInput(msg),
            DecisionError::MalformedDecision(msg) => Self::MalformedDecision(msg),
            DecisionError::Provider(msg) => Self::Transport(msg),
        }
    }
}

impl From<LocalLlmDecisionError> for ProviderError {
    fn from(err: LocalLlmDecisionError) -> Self {
        match err {
            LocalLlmDecisionError::InvalidInput(_)
            | LocalLlmDecisionError::MissingApiKey { .. } => Self::Config(err.to_string()),
            LocalLlmDecisionError::HttpStatus { .. }
            | LocalLlmDecisionError::MalformedDecision(_)
            | LocalLlmDecisionError::Transport(_) => Self::Transport(err.to_string()),
        }
    }
}

/// Optional endpoint and API key overrides used by [`JevDecider::create`],
/// [`NemotronDecider::create`], and [`LocalLlmDecider::create_from_spec`].
#[derive(Clone, Default, PartialEq, Eq)]
pub struct LocalLlmDeciderConfig {
    pub typesafe_api_key: Option<String>,
    pub typesafe_base_url: Option<String>,
    pub openrouter_api_key: Option<String>,
    pub openrouter_base_url: Option<String>,
    pub nemotron_base_url: Option<String>,
}

impl fmt::Debug for LocalLlmDeciderConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalLlmDeciderConfig")
            .field(
                "typesafe_api_key",
                &self.typesafe_api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("typesafe_base_url", &self.typesafe_base_url)
            .field(
                "openrouter_api_key",
                &self.openrouter_api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("openrouter_base_url", &self.openrouter_base_url)
            .field("nemotron_base_url", &self.nemotron_base_url)
            .finish()
    }
}

impl LocalLlmDeciderConfig {
    /// Populates configuration overrides from standard Freefall environment variables.
    ///
    /// Note that Nemotron reads no API key environment variable by design.
    pub fn from_env() -> Self {
        let non_empty = |var: &str| {
            std::env::var(var)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        Self {
            typesafe_api_key: non_empty(TYPESAFE_API_KEY_ENV),
            typesafe_base_url: non_empty("FREEFALL_TYPESAFE_BASE_URL"),
            openrouter_api_key: non_empty(OPENROUTER_API_KEY_ENV),
            openrouter_base_url: non_empty("FREEFALL_OPENROUTER_BASE_URL"),
            nemotron_base_url: non_empty(NEMOTRON_BASE_URL_ENV),
        }
    }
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

fn is_empty_state(state: Option<&Value>) -> bool {
    match state {
        None => true,
        Some(v) => !is_json_truthy(v),
    }
}

fn context_or_empty(state: Option<&Value>) -> Value {
    match state {
        Some(v) if is_json_truthy(v) => v.clone(),
        _ => json!({}),
    }
}

fn image_format(mime: &str) -> &'static str {
    let trimmed = mime.trim();
    if trimmed.eq_ignore_ascii_case("image/png") {
        "png"
    } else if trimmed.eq_ignore_ascii_case("image/webp") {
        "webp"
    } else {
        "jpg"
    }
}

fn image_data_url(frame: &StructuredImage) -> String {
    let mime = frame.mime.trim();
    let effective_mime = if mime.is_empty() { "image/jpeg" } else { mime };
    let encoded_len = frame.data.len().div_ceil(3) * 4;
    let mut url = String::with_capacity(5 + effective_mime.len() + 8 + encoded_len);
    url.push_str("data:");
    url.push_str(effective_mime);
    url.push_str(";base64,");
    BASE64_STANDARD.encode_string(&frame.data, &mut url);
    url
}

/// Generates an RFC 4122 version-4 UUID string without external dependencies.
fn generate_uuid_v4() -> String {
    let seq = ASSET_UUID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let hi = RandomState::new().hash_one((seq, nanos));
    let lo = RandomState::new().hash_one((nanos, seq.wrapping_mul(0x9e37_79b9_7f4a_7c15)));
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&hi.to_be_bytes());
    bytes[8..].copy_from_slice(&lo.to_be_bytes());
    bytes[6] = (bytes[6] & 0x0f) | 0x40; // UUID version 4
    bytes[8] = (bytes[8] & 0x3f) | 0x80; // RFC 4122 variant 1
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15],
    )
}

/// Serializes `questions` into the System One `"questions"` map shared by Jev and Nemotron.
///
/// Mirrors `freefall.decide.jev.systemone_questions`:
/// - `Predicate` -> `{"instructions": ..., "type": "noul"}`
/// - `Choice` -> `{"instructions": ..., "type": "choice", "criteria": {opt: opt, ...}}`
/// - `Score` -> `{"instructions": ..., "type": "score", "criteria": ["Level 0 on a scale from 0 to N-1", ...]}`
pub fn systemone_questions(questions: &[Question]) -> Map<String, Value> {
    let mut items = Map::with_capacity(questions.len());
    for q in questions {
        let mut item = Map::with_capacity(if matches!(q.kind, DecisionKind::Predicate) {
            2
        } else {
            3
        });
        item.insert(
            "instructions".to_string(),
            Value::String(q.instructions.clone()),
        );
        match q.kind {
            DecisionKind::Predicate => {
                item.insert("type".to_string(), Value::String("noul".to_string()));
            }
            DecisionKind::Choice => {
                item.insert("type".to_string(), Value::String("choice".to_string()));
                let mut criteria =
                    Map::with_capacity(q.options.as_deref().map_or(0, <[String]>::len));
                if let Some(options) = q.options.as_deref() {
                    for option in options {
                        criteria.insert(option.clone(), Value::String(option.clone()));
                    }
                }
                item.insert("criteria".to_string(), Value::Object(criteria));
            }
            DecisionKind::Score => {
                item.insert("type".to_string(), Value::String("score".to_string()));
                let criteria = levels(q).into_iter().map(Value::String).collect();
                item.insert("criteria".to_string(), Value::Array(criteria));
            }
        }
        items.insert(q.name.clone(), Value::Object(item));
    }
    items
}

/// Parses and validates a System One JSON reply using an explicit latency in milliseconds.
///
/// Mirrors `freefall.decide.jev.systemone_answers`, translating `"noul"` rows into
/// `{"type": "predicate", "probability": row["noul"]}` and delegating strict completeness,
/// type, choice, probability, and numeric range checks to [`parse_answers_with_latency`].
pub fn systemone_answers_with_latency(
    questions: &[Question],
    reply: &Value,
    backend: &str,
    latency_ms: f64,
) -> Result<Vec<Answer>, LocalLlmDecisionError> {
    let Some(table) = reply
        .as_object()
        .and_then(|obj| obj.get("answers"))
        .and_then(Value::as_object)
    else {
        return Err(LocalLlmDecisionError::MalformedDecision(
            "System One reply has no answers object".to_string(),
        ));
    };

    let mut rows = Vec::with_capacity(table.len());
    for (name, raw_row) in table {
        let Some(row_obj) = raw_row.as_object() else {
            return Err(LocalLlmDecisionError::MalformedDecision(
                "Invalid decision answer".to_string(),
            ));
        };
        let mut normalized = if row_obj.get("type").and_then(Value::as_str) == Some("noul") {
            let Some(noul) = row_obj.get("noul") else {
                return Err(LocalLlmDecisionError::MalformedDecision(
                    "Missing noul in decision answer".to_string(),
                ));
            };
            let mut pred = Map::with_capacity(3);
            pred.insert("type".to_string(), Value::String("predicate".to_string()));
            pred.insert("probability".to_string(), noul.clone());
            pred
        } else {
            row_obj.clone()
        };
        normalized.insert("name".to_string(), Value::String(name.clone()));
        rows.push(Value::Object(normalized));
    }

    parse_answers_with_latency(questions, &rows, backend, latency_ms)
        .map_err(LocalLlmDecisionError::from)
}

/// Parses and validates a System One JSON reply, measuring elapsed latency since `start`.
pub fn systemone_answers(
    questions: &[Question],
    reply: &Value,
    backend: &str,
    start: Instant,
) -> Result<Vec<Answer>, LocalLlmDecisionError> {
    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    systemone_answers_with_latency(questions, reply, backend, latency_ms)
}

/// Validates questions and builds the JSON request body for [`JevDecider`].
///
/// - When `openrouter` is `true`, emits `state` as an array `[json_evidence, image_url_parts...]`
///   suitable for `POST {base_url}/decisions` with no `assets` object.
/// - When `openrouter` is `false`, emits `state` as an evidence object suitable for
///   `POST {base_url}/systemone`; if `images` is non-empty, populates UUID-keyed `assets` and
///   lists their IDs in `state.frames`.
pub fn build_jev_request_body(
    model: &str,
    openrouter: bool,
    questions: &[Question],
    text: &str,
    images: &[StructuredImage],
    state: Option<&Value>,
) -> Result<Value, LocalLlmDecisionError> {
    validate(questions)?;
    let has_direct_images = !openrouter && !images.is_empty();
    let mut evidence = Map::with_capacity(if has_direct_images { 3 } else { 2 });
    evidence.insert("text".to_string(), Value::String(text.to_owned()));
    evidence.insert("context".to_string(), context_or_empty(state));

    let wire_questions = Value::Object(systemone_questions(questions));
    let mut body = Map::with_capacity(if has_direct_images { 4 } else { 3 });
    body.insert("model".to_string(), Value::String(model.to_owned()));

    if openrouter {
        let evidence_json = serde_json::to_string(&Value::Object(evidence)).map_err(|err| {
            LocalLlmDecisionError::InvalidInput(format!(
                "Failed to serialize decision state: {err}"
            ))
        })?;
        let mut parts = Vec::with_capacity(1 + images.len());
        parts.push(Value::String(evidence_json));
        for frame in images {
            parts.push(json!({
                "type": "image_url",
                "image_url": { "url": image_data_url(frame) },
            }));
        }
        body.insert("state".to_string(), Value::Array(parts));
    } else {
        if !images.is_empty() {
            let mut assets = Map::with_capacity(images.len());
            let mut frame_ids = Vec::with_capacity(images.len());
            for frame in images {
                let id = generate_uuid_v4();
                assets.insert(
                    id.clone(),
                    json!({
                        "type": "image",
                        "format": image_format(&frame.mime),
                        "data_base64": BASE64_STANDARD.encode(&frame.data),
                    }),
                );
                frame_ids.push(Value::String(id));
            }
            evidence.insert("frames".to_string(), Value::Array(frame_ids));
            body.insert("assets".to_string(), Value::Object(assets));
        }
        body.insert("state".to_string(), Value::Object(evidence));
    }

    body.insert("questions".to_string(), wire_questions);
    Ok(Value::Object(body))
}

/// Validates questions and text-only input rules, then builds the JSON request body for
/// [`NemotronDecider`] (`POST {base_url}/systemone`).
///
/// Images are never serialized; if `images` is non-empty while both `text` and `state` are empty,
/// returns [`LocalLlmDecisionError::InvalidInput`].
pub fn build_nemotron_request_body(
    model: &str,
    questions: &[Question],
    text: &str,
    images: &[StructuredImage],
    state: Option<&Value>,
) -> Result<Value, LocalLlmDecisionError> {
    validate(questions)?;
    if !images.is_empty() && text.is_empty() && is_empty_state(state) {
        return Err(LocalLlmDecisionError::InvalidInput(
            "Nemotron Decision reads text only and got only a screenshot".to_string(),
        ));
    }
    Ok(json!({
        "model": model,
        "state": {
            "text": text,
            "context": context_or_empty(state),
        },
        "questions": Value::Object(systemone_questions(questions)),
    }))
}

/// Extracts the bare host name from a URL for safe error reporting (never includes path, query,
/// userinfo, or port).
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
    let message = if let Ok(parsed) = serde_json::from_str::<Value>(&raw) {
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
            match code {
                Some(c) if !text.contains(&c) => format!("{text} ({c})"),
                _ => text,
            }
        } else if let Some(s) = err_val.as_str() {
            s.to_string()
        } else {
            err_val.to_string()
        }
    } else {
        raw.trim().to_string()
    };
    // Scrub before truncating so a secret is never left partially visible at the boundary.
    redact_provider_text(&message)
        .chars()
        .take(MAX_ERROR_BODY_CHARS)
        .collect()
}

fn resolve_key_from(
    explicit: Option<&str>,
    env_val: Option<&str>,
    vendor: &'static str,
    env_var: &'static str,
) -> Result<String, LocalLlmDecisionError> {
    if let Some(k) = explicit.map(str::trim).filter(|k| !k.is_empty()) {
        return Ok(k.to_string());
    }
    if let Some(k) = env_val.map(str::trim).filter(|k| !k.is_empty()) {
        return Ok(k.to_string());
    }
    Err(LocalLlmDecisionError::MissingApiKey { vendor, env_var })
}

fn transport_error_summary(err: &reqwest::Error) -> String {
    // Emit only the category so URLs, host/port pairs, and query params are never echoed.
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

/// Builds a keep-alive `reqwest::Client` with redirect prohibition, `HTTP_KEEPALIVE_SECS` idle
/// pooling, and automatic proxy bypass for loopback targets.
pub fn build_http_client(
    base_url: &str,
    timeout: Duration,
) -> Result<reqwest::Client, LocalLlmDecisionError> {
    let mut builder = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(timeout)
        .connect_timeout(CONNECT_TIMEOUT)
        .pool_idle_timeout(Duration::from_secs(HTTP_KEEPALIVE_SECS))
        .redirect(reqwest::redirect::Policy::none())
        .tcp_nodelay(true);
    if is_loopback_url(base_url) {
        builder = builder.no_proxy();
    }
    builder
        .build()
        .map_err(|e| LocalLlmDecisionError::Transport(redact_provider_text(&e.to_string())))
}

/// Opt-in TypeSafe System One adapter (`jev[:<model>]` or `jev:openrouter:<model>`).
///
/// Cloning shares the underlying pooled `reqwest::Client` so repeated decisions reuse one
/// warm TCP/TLS connection. No network access occurs until [`JevDecider::decide`] or
/// [`JevDecider::warm`].
#[derive(Clone)]
pub struct JevDecider {
    model: String,
    api_key: Option<String>,
    base_url: String,
    openrouter: bool,
    name: String,
    client: reqwest::Client,
}

impl fmt::Debug for JevDecider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JevDecider")
            .field("name", &self.name)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("base_url", &self.base_url)
            .field("openrouter", &self.openrouter)
            .finish()
    }
}

impl JevDecider {
    /// Jev accepts screenshots (via TypeSafe `assets` or OpenRouter inline `image_url`).
    pub const TEXT_ONLY: bool = false;

    /// Creates a [`JevDecider`] with a pooled keep-alive `reqwest::Client` (`30 s` timeout).
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
        openrouter: bool,
    ) -> Result<Self, LocalLlmDecisionError> {
        let base_url = base_url.into();
        let client = build_http_client(&base_url, JEV_TIMEOUT)?;
        Ok(Self::with_client(
            model, api_key, base_url, openrouter, client,
        ))
    }

    /// Creates a [`JevDecider`] reusing a caller-supplied `reqwest::Client` pool.
    pub fn with_client(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
        openrouter: bool,
        client: reqwest::Client,
    ) -> Self {
        let model = model.into();
        let cleaned_key = api_key
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty());
        let name = if openrouter {
            format!("openrouter:{model}")
        } else {
            format!("typesafe:{model}")
        };
        Self {
            model,
            api_key: cleaned_key,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            openrouter,
            name,
            client,
        }
    }

    /// Factory matching Freefall's `jev.create(model, config)`.
    ///
    /// - `"openrouter:<model>"` routes to OpenRouter's `POST /decisions` endpoint.
    /// - `None` or `Some("")` defaults to `jev-latest` on TypeSafe's `POST /systemone`.
    pub fn create(
        model: Option<&str>,
        config: &LocalLlmDeciderConfig,
    ) -> Result<Self, LocalLlmDecisionError> {
        if let Some(raw) = model
            && let Some(or_model) = raw.strip_prefix("openrouter:")
        {
            let trimmed_model = or_model.trim();
            if trimmed_model.is_empty() {
                return Err(LocalLlmDecisionError::InvalidInput(
                    "OpenRouter Jev model must not be empty".to_string(),
                ));
            }
            let base = config
                .openrouter_base_url
                .as_deref()
                .map(str::trim)
                .filter(|u| !u.is_empty())
                .unwrap_or(DEFAULT_OPENROUTER_BASE_URL);
            return Self::new(trimmed_model, config.openrouter_api_key.clone(), base, true);
        }

        let resolved_model = model
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .unwrap_or(JEV_DEFAULT_MODEL);
        let base = config
            .typesafe_base_url
            .as_deref()
            .map(str::trim)
            .filter(|u| !u.is_empty())
            .unwrap_or(DEFAULT_TYPESAFE_BASE_URL);
        Self::new(resolved_model, config.typesafe_api_key.clone(), base, false)
    }

    /// Canonical decider identifier (`"typesafe:<model>"` or `"openrouter:<model>"`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Configured model identifier.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Base URL without a trailing slash.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Returns `true` when routed via OpenRouter's Decisions API (`POST /decisions`).
    pub fn is_openrouter(&self) -> bool {
        self.openrouter
    }

    /// Always `false`: Jev supports image evidence.
    pub fn text_only(&self) -> bool {
        Self::TEXT_ONLY
    }

    /// Resolves the bearer API key from explicit config or `OPENROUTER_API_KEY` / `TYPESAFE_API_KEY`.
    pub fn resolve_api_key(&self) -> Result<String, LocalLlmDecisionError> {
        let (vendor, env_var) = if self.openrouter {
            ("OpenRouter", OPENROUTER_API_KEY_ENV)
        } else {
            ("TypeSafe", TYPESAFE_API_KEY_ENV)
        };
        let env_val = std::env::var(env_var).ok();
        resolve_key_from(self.api_key.as_deref(), env_val.as_deref(), vendor, env_var)
    }

    /// Pre-warms DNS + TCP + TLS for a remote HTTPS origin with an unauthenticated `HEAD`.
    /// Returns `false` for non-HTTPS or loopback targets, or if the probe fails.
    pub async fn warm(&self) -> bool {
        if !self
            .base_url
            .as_bytes()
            .get(..8)
            .is_some_and(|p| p.eq_ignore_ascii_case(b"https://"))
            || is_loopback_url(&self.base_url)
        {
            return false;
        }
        let root = format!("{}/", url_origin(&self.base_url));
        tokio::time::timeout(WARM_TIMEOUT, self.client.head(root).send())
            .await
            .is_ok_and(|res| res.is_ok())
    }

    /// Evaluates `questions` against `text`, optional `images`, and optional `state`.
    ///
    /// Returns `Ok(Vec::new())` immediately without touching the network or requiring an API key
    /// when `questions` is empty.
    pub async fn decide(
        &self,
        questions: &[Question],
        text: &str,
        images: &[StructuredImage],
        state: Option<&Value>,
    ) -> Result<Vec<Answer>, LocalLlmDecisionError> {
        if questions.is_empty() {
            return Ok(Vec::new());
        }
        let body =
            build_jev_request_body(&self.model, self.openrouter, questions, text, images, state)?;
        let key = self.resolve_api_key()?;
        let start = Instant::now();
        let path = if self.openrouter {
            "decisions"
        } else {
            "systemone"
        };
        let endpoint = format!("{}/{path}", self.base_url);

        let mut auth = HeaderValue::from_str(&format!("Bearer {key}")).map_err(|_| {
            LocalLlmDecisionError::InvalidInput("API key contains invalid header characters".into())
        })?;
        auth.set_sensitive(true);

        let mut req = self
            .client
            .post(&endpoint)
            .header(AUTHORIZATION, auth)
            .header(CONTENT_TYPE, "application/json");
        if !images.is_empty() && !self.openrouter {
            req = req.header(HEADER_TYPESAFE_IMAGES, HeaderValue::from_static("true"));
        }

        let response = req
            .json(&body)
            .send()
            .await
            .map_err(|e| LocalLlmDecisionError::Transport(transport_error_summary(&e)))?;

        let status = response.status();
        let bytes = response
            .bytes()
            .await
            .map_err(|e| LocalLlmDecisionError::Transport(transport_error_summary(&e)))?;

        if !status.is_success() {
            return Err(LocalLlmDecisionError::HttpStatus {
                status: status.as_u16(),
                host: extract_host(&self.base_url),
                message: safe_error_text(&bytes),
            });
        }

        let reply: Value = serde_json::from_slice(&bytes).map_err(|_| {
            LocalLlmDecisionError::MalformedDecision("System One reply is not JSON".to_string())
        })?;
        systemone_answers(questions, &reply, &self.name, start)
    }
}

/// Local NVIDIA Nemotron 3.5 Decision adapter for self-hosted vLLM or SGLang servers
/// (`nemotron[:<model>]`).
///
/// Key invariants (matching `freefall/src/freefall/decide/nemotron.py`):
/// - `TEXT_ONLY = true`: frames are never sent, and screenshot-only calls (images with empty text
///   and empty/missing state) are rejected with [`LocalLlmDecisionError::InvalidInput`].
/// - No authentication key is ever read or transmitted.
/// - Any HTTP `>= 400` status or unreadable/incomplete/out-of-range reply returns
///   [`LocalLlmDecisionError::MalformedDecision`] so callers fail closed without echoing the
///   response body, URL, host, or port.
/// - An unreachable or timed-out server returns [`LocalLlmDecisionError::Transport`], allowing
///   callers to treat it like any other unavailable decider.
#[derive(Debug, Clone)]
pub struct NemotronDecider {
    model: String,
    base_url: String,
    name: String,
    client: reqwest::Client,
}

impl NemotronDecider {
    /// Nemotron Decision reads text only; safety gates retain their offline floor for visual clicks.
    pub const TEXT_ONLY: bool = true;

    /// Creates a [`NemotronDecider`] with a pooled keep-alive `reqwest::Client` (`10 s` timeout).
    pub fn new(
        model: impl Into<String>,
        base_url: impl Into<String>,
    ) -> Result<Self, LocalLlmDecisionError> {
        let base_url = base_url.into();
        let client = build_http_client(&base_url, NEMOTRON_TIMEOUT)?;
        Ok(Self::with_client(model, base_url, client))
    }

    /// Creates a [`NemotronDecider`] reusing a caller-supplied `reqwest::Client` pool.
    pub fn with_client(
        model: impl Into<String>,
        base_url: impl Into<String>,
        client: reqwest::Client,
    ) -> Self {
        let model = model.into();
        let name = format!("nemotron:{model}");
        Self {
            model,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            name,
            client,
        }
    }

    /// Factory matching Freefall's `nemotron.create(model, config)`.
    pub fn create(
        model: Option<&str>,
        config: &LocalLlmDeciderConfig,
    ) -> Result<Self, LocalLlmDecisionError> {
        let resolved_model = model
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .unwrap_or(NEMOTRON_DEFAULT_MODEL);
        let base = config
            .nemotron_base_url
            .as_deref()
            .map(str::trim)
            .filter(|u| !u.is_empty())
            .unwrap_or(DEFAULT_NEMOTRON_BASE_URL);
        Self::new(resolved_model, base)
    }

    /// Canonical decider identifier (`"nemotron:<model>"`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Configured model identifier.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Base URL without a trailing slash.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Always `true`: Nemotron Decision does not process image frames.
    pub fn text_only(&self) -> bool {
        Self::TEXT_ONLY
    }

    /// Evaluates `questions` against text and optional `state` via `POST {base_url}/systemone`.
    ///
    /// Returns `Ok(Vec::new())` immediately without touching the network when `questions` is empty.
    pub async fn decide(
        &self,
        questions: &[Question],
        text: &str,
        images: &[StructuredImage],
        state: Option<&Value>,
    ) -> Result<Vec<Answer>, LocalLlmDecisionError> {
        if questions.is_empty() {
            return Ok(Vec::new());
        }
        let body = build_nemotron_request_body(&self.model, questions, text, images, state)?;
        let start = Instant::now();
        let endpoint = format!("{}/systemone", self.base_url);

        let response = self
            .client
            .post(&endpoint)
            .header(CONTENT_TYPE, "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| LocalLlmDecisionError::Transport(transport_error_summary(&e)))?;

        let status = response.status();
        if status.as_u16() >= 400 {
            return Err(LocalLlmDecisionError::MalformedDecision(format!(
                "Nemotron server answered HTTP {}",
                status.as_u16()
            )));
        }

        let bytes = response
            .bytes()
            .await
            .map_err(|e| LocalLlmDecisionError::Transport(transport_error_summary(&e)))?;

        let reply: Value = serde_json::from_slice(&bytes).map_err(|_| {
            LocalLlmDecisionError::MalformedDecision(
                "Nemotron server sent no usable answers".to_string(),
            )
        })?;

        systemone_answers(questions, &reply, &self.name, start).map_err(|err| match err {
            LocalLlmDecisionError::MalformedDecision(_) => {
                LocalLlmDecisionError::MalformedDecision(
                    "Nemotron server sent no usable answers".to_string(),
                )
            }
            other => other,
        })
    }
}

/// Unified System One decider dispatching between [`JevDecider`] and [`NemotronDecider`].
#[derive(Debug, Clone)]
pub enum LocalLlmDecider {
    Jev(JevDecider),
    Nemotron(NemotronDecider),
}

impl LocalLlmDecider {
    /// Instantiates a decider from a Freefall decider spec string:
    /// - `"jev"`, `"jev:<model>"`, `"jev:openrouter:<model>"`
    /// - `"typesafe"`, `"typesafe:<model>"`, `"typesafe:openrouter:<model>"`
    /// - `"nemotron"`, `"nemotron:<model>"`
    pub fn create_from_spec(
        spec: &str,
        config: &LocalLlmDeciderConfig,
    ) -> Result<Self, LocalLlmDecisionError> {
        let trimmed = spec.trim();
        let (raw_kind, rest) = match trimmed.split_once(':') {
            Some((k, r)) => (k.trim(), Some(r.trim())),
            None => (trimmed, None),
        };
        let rest = rest.filter(|r| !r.is_empty());
        if raw_kind.eq_ignore_ascii_case("jev") || raw_kind.eq_ignore_ascii_case("typesafe") {
            Ok(Self::Jev(JevDecider::create(rest, config)?))
        } else if raw_kind.eq_ignore_ascii_case("nemotron") {
            Ok(Self::Nemotron(NemotronDecider::create(rest, config)?))
        } else {
            let other = raw_kind.to_ascii_lowercase();
            Err(LocalLlmDecisionError::InvalidInput(format!(
                "unknown local LLM decider '{other}'; expected jev, typesafe, or nemotron"
            )))
        }
    }

    /// Canonical decider identifier.
    pub fn name(&self) -> &str {
        match self {
            Self::Jev(d) => d.name(),
            Self::Nemotron(d) => d.name(),
        }
    }

    /// Returns `true` for text-only backends (`NemotronDecider`).
    pub fn text_only(&self) -> bool {
        match self {
            Self::Jev(d) => d.text_only(),
            Self::Nemotron(d) => d.text_only(),
        }
    }

    /// Evaluates `questions` against `text`, optional `images`, and optional `state`.
    pub async fn decide(
        &self,
        questions: &[Question],
        text: &str,
        images: &[StructuredImage],
        state: Option<&Value>,
    ) -> Result<Vec<Answer>, LocalLlmDecisionError> {
        match self {
            Self::Jev(d) => d.decide(questions, text, images, state).await,
            Self::Nemotron(d) => d.decide(questions, text, images, state).await,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn sample_frame() -> StructuredImage {
        StructuredImage::jpeg(b"abc".to_vec())
    }

    fn sample_questions() -> Vec<Question> {
        vec![
            Question::predicate("done", "Open?"),
            Question::choice("target", "Which?", vec!["a".into(), "b".into()]),
            Question::score("risk", "Risk?", Some(3)),
        ]
    }

    fn good_systemone_reply() -> Value {
        json!({
            "answers": {
                "done": {"type": "noul", "noul": 0.9, "probabilities": {"yes": 0.9, "no": 0.1}},
                "target": {"type": "choice", "choice": "b", "probabilities": {"a": 0.2, "b": 0.8}},
                "risk": {"type": "score", "score": 0.4, "legend": {"0": "x"}, "confidence": 0.7}
            }
        })
    }

    async fn read_http_request(socket: &mut tokio::net::TcpStream) -> Option<String> {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let mut header_end = None;
        let mut content_length = 0usize;

        loop {
            let n = socket.read(&mut chunk).await.ok()?;
            if n == 0 {
                if buf.is_empty() {
                    return None;
                }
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
        Some(String::from_utf8_lossy(&buf).into_owned())
    }

    fn split_http_request(raw: &str) -> (String, Vec<(String, String)>, String) {
        let (head, body) = raw.split_once("\r\n\r\n").unwrap_or((raw, ""));
        let mut lines = head.lines();
        let request_line = lines.next().unwrap_or("").to_string();
        let headers = lines
            .filter_map(|line| {
                let (k, v) = line.split_once(':')?;
                Some((k.trim().to_ascii_lowercase(), v.trim().to_string()))
            })
            .collect();
        (request_line, headers, body.to_string())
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
            let raw = read_http_request(&mut socket).await.unwrap_or_default();
            let resp_head = format!(
                "HTTP/1.1 {status_line}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                response_body.len()
            );
            socket.write_all(resp_head.as_bytes()).await.unwrap();
            socket.write_all(&response_body).await.unwrap();
            socket.flush().await.unwrap();
            raw
        });
        (format!("http://127.0.0.1:{}/v1", addr.port()), handle)
    }

    #[test]
    fn systemone_questions_maps_predicate_choice_and_score() {
        let mut qs = sample_questions();
        qs.push(Question::score("default_score", "Default?", None));

        let wire = systemone_questions(&qs);
        assert_eq!(wire["done"]["type"], "noul");
        assert_eq!(wire["done"]["instructions"], "Open?");
        assert!(wire["done"].get("criteria").is_none());

        assert_eq!(wire["target"]["type"], "choice");
        assert_eq!(wire["target"]["criteria"], json!({"a": "a", "b": "b"}));

        assert_eq!(wire["risk"]["type"], "score");
        assert_eq!(
            wire["risk"]["criteria"],
            json!([
                "Level 0 on a scale from 0 to 2",
                "Level 1 on a scale from 0 to 2",
                "Level 2 on a scale from 0 to 2",
            ])
        );
        assert_eq!(
            wire["default_score"]["criteria"].as_array().unwrap().len(),
            5
        );
    }

    #[test]
    fn systemone_answers_parses_good_reply_in_question_order() {
        let qs = sample_questions();
        let ans = systemone_answers_with_latency(
            &qs,
            &good_systemone_reply(),
            "typesafe:jev-latest",
            12.5,
        )
        .unwrap();

        assert_eq!(ans.len(), 3);
        assert_eq!(ans[0].name, "done");
        assert_eq!(ans[0].kind, DecisionKind::Predicate);
        assert_eq!(ans[0].probability, Some(0.9));
        assert_eq!(ans[0].probabilities, None);
        assert_eq!(ans[0].backend, "typesafe:jev-latest");
        assert_eq!(ans[0].latency_ms, 12.5);

        assert_eq!(ans[1].name, "target");
        assert_eq!(ans[1].kind, DecisionKind::Choice);
        assert_eq!(ans[1].choice.as_deref(), Some("b"));
        assert_eq!(ans[1].probabilities.as_ref().unwrap()["a"], 0.2);
        assert_eq!(ans[1].probabilities.as_ref().unwrap()["b"], 0.8);

        assert_eq!(ans[2].name, "risk");
        assert_eq!(ans[2].kind, DecisionKind::Score);
        assert_eq!(ans[2].score, Some(0.4));
        assert_eq!(ans[2].confidence, Some(0.7));
    }

    #[test]
    fn systemone_answers_rejects_malformed_shapes() {
        let risk_only = vec![Question::score("risk", "Risk?", Some(3))];
        let bad_replies = [
            json!([]),
            json!(null),
            json!({}),
            json!({"answers": {}}),
            json!({"answers": [{"name": "risk", "type": "score", "score": 0}]}),
            json!({"answers": {"risk": "low"}}),
            json!({"answers": {"risk": {"type": "score"}}}),
            json!({"answers": {"risk": {"type": "score", "score": 9}}}),
            json!({"answers": {"risk": {"type": "score", "score": -1}}}),
            json!({"answers": {"risk": {"type": "score", "score": "0"}}}),
            json!({"answers": {"risk": {"type": "score", "score": false}}}),
            json!({"answers": {"risk": {"type": "noul", "noul": 0.0}}}),
            json!({"answers": {"risk": {"type": "noul"}}}),
            json!({"answers": {"other": {"type": "score", "score": 0}}}),
            json!({"answers": {"risk": {"type": "score", "score": 0}, "other": {"type": "score", "score": 0}}}),
        ];

        for reply in bad_replies {
            let err = systemone_answers_with_latency(&risk_only, &reply, "test", 1.0).unwrap_err();
            assert!(
                err.is_malformed(),
                "expected MalformedDecision for {reply}, got {err:?}"
            );
        }
    }

    #[test]
    fn build_jev_request_body_direct_and_openrouter() {
        let qs = vec![Question::predicate("done", "Open?")];

        // Direct text-only: no assets, no frames.
        let direct_text =
            build_jev_request_body("jev-latest", false, &qs, "hi", &[], None).unwrap();
        assert_eq!(direct_text["model"], "jev-latest");
        assert_eq!(direct_text["state"], json!({"text": "hi", "context": {}}));
        assert!(direct_text.get("assets").is_none());

        // Direct with images: UUID-keyed assets matching state.frames order.
        let frames = vec![sample_frame(), StructuredImage::jpeg(b"xyz".to_vec())];
        let direct_img = build_jev_request_body(
            "jev-latest",
            false,
            &qs,
            "",
            &frames,
            Some(&json!({"app": "Mail"})),
        )
        .unwrap();
        let frame_ids = direct_img["state"]["frames"].as_array().unwrap();
        assert_eq!(frame_ids.len(), 2);
        let id0 = frame_ids[0].as_str().unwrap();
        let id1 = frame_ids[1].as_str().unwrap();
        assert_ne!(id0, id1);
        assert_eq!(id0.len(), 36);
        assert_eq!(direct_img["assets"][id0]["type"], "image");
        assert_eq!(direct_img["assets"][id0]["format"], "jpg");
        assert_eq!(direct_img["assets"][id0]["data_base64"], "YWJj");
        assert_eq!(direct_img["assets"][id1]["data_base64"], "eHl6");
        assert_eq!(direct_img["state"]["context"], json!({"app": "Mail"}));

        // OpenRouter with image: inline image_url array, no assets.
        let or_body = build_jev_request_body(
            "typesafe/jev-1.14",
            true,
            &qs,
            "hi",
            &[sample_frame()],
            None,
        )
        .unwrap();
        assert_eq!(or_body["model"], "typesafe/jev-1.14");
        assert!(or_body.get("assets").is_none());
        let state_arr = or_body["state"].as_array().unwrap();
        assert_eq!(state_arr.len(), 2);
        let parsed_ev: Value = serde_json::from_str(state_arr[0].as_str().unwrap()).unwrap();
        assert_eq!(parsed_ev, json!({"text": "hi", "context": {}}));
        assert_eq!(state_arr[1]["type"], "image_url");
        assert_eq!(
            state_arr[1]["image_url"]["url"],
            "data:image/jpeg;base64,YWJj"
        );
    }

    #[test]
    fn build_nemotron_request_body_enforces_text_only_and_omits_images() {
        let qs = sample_questions();

        // Screenshot alone fails with InvalidInput.
        let err = build_nemotron_request_body(
            NEMOTRON_DEFAULT_MODEL,
            &qs[..1],
            "",
            &[sample_frame()],
            None,
        )
        .unwrap_err();
        assert!(matches!(err, LocalLlmDecisionError::InvalidInput(_)));
        assert!(!err.is_malformed());

        // Empty state object counts as no state.
        let empty_state = json!({});
        let err = build_nemotron_request_body(
            NEMOTRON_DEFAULT_MODEL,
            &qs[..1],
            "",
            &[sample_frame()],
            Some(&empty_state),
        )
        .unwrap_err();
        assert!(matches!(err, LocalLlmDecisionError::InvalidInput(_)));

        // Non-empty state or text is allowed; images are never sent.
        let body =
            build_nemotron_request_body(NEMOTRON_DEFAULT_MODEL, &qs, "hi", &[sample_frame()], None)
                .unwrap();
        assert_eq!(body["model"], NEMOTRON_DEFAULT_MODEL);
        assert_eq!(body["state"], json!({"text": "hi", "context": {}}));
        assert!(body.get("assets").is_none());
        assert_eq!(
            body["questions"]["target"]["criteria"],
            json!({"a": "a", "b": "b"})
        );
        assert_eq!(
            body["questions"]["risk"]["criteria"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
    }

    #[test]
    fn factory_create_and_spec_dispatch() {
        let cfg = LocalLlmDeciderConfig {
            typesafe_api_key: Some("ts-secret".into()),
            typesafe_base_url: None,
            openrouter_api_key: Some("or-secret".into()),
            openrouter_base_url: None,
            nemotron_base_url: Some("http://127.0.0.1:18004/v1/".into()),
        };

        // Debug redacts secrets.
        let cfg_dbg = format!("{cfg:?}");
        assert!(!cfg_dbg.contains("ts-secret"));
        assert!(!cfg_dbg.contains("or-secret"));
        assert!(cfg_dbg.contains("[REDACTED]"));

        let or_jev =
            LocalLlmDecider::create_from_spec("jev:openrouter:typesafe/jev-1.14", &cfg).unwrap();
        assert_eq!(or_jev.name(), "openrouter:typesafe/jev-1.14");
        assert!(!or_jev.text_only());
        match or_jev {
            LocalLlmDecider::Jev(d) => {
                assert!(d.is_openrouter());
                assert_eq!(d.model(), "typesafe/jev-1.14");
                assert_eq!(d.base_url(), DEFAULT_OPENROUTER_BASE_URL);
                let dbg = format!("{d:?}");
                assert!(!dbg.contains("or-secret"));
            }
            _ => panic!("expected Jev"),
        }

        let direct_jev = LocalLlmDecider::create_from_spec("jev", &cfg).unwrap();
        assert_eq!(direct_jev.name(), "typesafe:jev-latest");
        match direct_jev {
            LocalLlmDecider::Jev(d) => {
                assert!(!d.is_openrouter());
                assert_eq!(d.base_url(), DEFAULT_TYPESAFE_BASE_URL);
            }
            _ => panic!("expected Jev"),
        }

        let nemo = LocalLlmDecider::create_from_spec("nemotron", &cfg).unwrap();
        assert_eq!(nemo.name(), format!("nemotron:{NEMOTRON_DEFAULT_MODEL}"));
        assert!(nemo.text_only());
        match nemo {
            LocalLlmDecider::Nemotron(d) => {
                assert_eq!(d.model(), NEMOTRON_DEFAULT_MODEL);
                assert_eq!(d.base_url(), "http://127.0.0.1:18004/v1");
            }
            _ => panic!("expected Nemotron"),
        }

        assert!(matches!(
            LocalLlmDecider::create_from_spec("jev:openrouter:", &cfg),
            Err(LocalLlmDecisionError::InvalidInput(_))
        ));
        assert!(matches!(
            LocalLlmDecider::create_from_spec("unknown:x", &cfg),
            Err(LocalLlmDecisionError::InvalidInput(_))
        ));
    }

    #[test]
    fn key_resolution_host_extraction_and_error_redaction() {
        assert_eq!(
            resolve_key_from(Some(" k1 "), Some("k2"), "TypeSafe", TYPESAFE_API_KEY_ENV).unwrap(),
            "k1"
        );
        assert_eq!(
            resolve_key_from(None, Some(" k2 "), "OpenRouter", OPENROUTER_API_KEY_ENV).unwrap(),
            "k2"
        );
        assert_eq!(
            resolve_key_from(Some("  "), None, "OpenRouter", OPENROUTER_API_KEY_ENV).unwrap_err(),
            LocalLlmDecisionError::MissingApiKey {
                vendor: "OpenRouter",
                env_var: OPENROUTER_API_KEY_ENV,
            }
        );

        assert_eq!(
            extract_host("https://api.typesafe.ai/v1"),
            "api.typesafe.ai"
        );
        assert_eq!(
            extract_host("http://user:pass@127.0.0.1:18004/v1?k=secret"),
            "127.0.0.1"
        );
        assert_eq!(extract_host("http://[::1]:8000/v1"), "::1");

        let secret = format!("sk-{}", "nemotron".repeat(4));
        let body = format!(r#"{{"error":{{"message":"bad key {secret}","code":"invalid_key"}}}}"#);
        let scrubbed = safe_error_text(body.as_bytes());
        assert!(!scrubbed.contains(&secret));
        assert!(scrubbed.contains("invalid_key"));
    }

    #[tokio::test]
    async fn jev_direct_with_image_and_text_only_headers() {
        let body_bytes =
            serde_json::to_vec(&json!({"answers": {"done": {"type": "noul", "noul": 0.9}}}))
                .unwrap();
        let (base_url, handle) =
            spawn_one_shot_server("200 OK", "application/json", body_bytes).await;
        let decider =
            JevDecider::new("jev-latest", Some("test-key".into()), &base_url, false).unwrap();

        let result = decider
            .decide(&sample_questions()[..1], "", &[sample_frame()], None)
            .await
            .unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].probability, Some(0.9));
        assert_eq!(result[0].backend, "typesafe:jev-latest");

        let raw_req = handle.await.unwrap();
        let (req_line, headers, req_body) = split_http_request(&raw_req);
        assert!(req_line.starts_with("POST /v1/systemone "));
        assert!(
            headers
                .iter()
                .any(|(k, v)| k == "authorization" && v == "Bearer test-key")
        );
        assert!(
            headers
                .iter()
                .any(|(k, v)| k == TYPESAFE_IMAGES_HEADER && v == "true")
        );
        let parsed: Value = serde_json::from_str(&req_body).unwrap();
        assert_eq!(parsed["questions"]["done"]["type"], "noul");
        let fid = parsed["state"]["frames"][0].as_str().unwrap();
        assert_eq!(parsed["assets"][fid]["data_base64"], "YWJj");

        // Text-only omits TypeSafe-Danger-Zone-Images and assets.
        let body_bytes =
            serde_json::to_vec(&json!({"answers": {"done": {"type": "noul", "noul": 0.4}}}))
                .unwrap();
        let (base_url2, handle2) =
            spawn_one_shot_server("200 OK", "application/json", body_bytes).await;
        let decider2 =
            JevDecider::new("jev-latest", Some("test-key".into()), &base_url2, false).unwrap();
        let result2 = decider2
            .decide(&sample_questions()[..1], "hi", &[], None)
            .await
            .unwrap();
        assert_eq!(result2[0].probability, Some(0.4));

        let raw_req2 = handle2.await.unwrap();
        let (_, headers2, req_body2) = split_http_request(&raw_req2);
        assert!(!headers2.iter().any(|(k, _)| k == TYPESAFE_IMAGES_HEADER));
        let parsed2: Value = serde_json::from_str(&req_body2).unwrap();
        assert!(parsed2.get("assets").is_none());
    }

    #[tokio::test]
    async fn jev_openrouter_posts_to_decisions_with_inline_image() {
        let body_bytes =
            serde_json::to_vec(&json!({"answers": {"done": {"type": "noul", "noul": 0.7}}}))
                .unwrap();
        let (base_url, handle) =
            spawn_one_shot_server("200 OK", "application/json", body_bytes).await;
        let decider =
            JevDecider::new("typesafe/jev-1.14", Some("or-test".into()), &base_url, true).unwrap();

        let result = decider
            .decide(&sample_questions()[..1], "hi", &[sample_frame()], None)
            .await
            .unwrap();
        assert_eq!(result[0].probability, Some(0.7));
        assert_eq!(result[0].backend, "openrouter:typesafe/jev-1.14");

        let raw_req = handle.await.unwrap();
        let (req_line, headers, req_body) = split_http_request(&raw_req);
        assert!(req_line.starts_with("POST /v1/decisions "));
        assert!(
            headers
                .iter()
                .any(|(k, v)| k == "authorization" && v == "Bearer or-test")
        );
        assert!(!headers.iter().any(|(k, _)| k == TYPESAFE_IMAGES_HEADER));
        let parsed: Value = serde_json::from_str(&req_body).unwrap();
        assert_eq!(parsed["model"], "typesafe/jev-1.14");
        assert!(parsed.get("assets").is_none());
        let ev: Value = serde_json::from_str(parsed["state"][0].as_str().unwrap()).unwrap();
        assert_eq!(ev["text"], "hi");
        assert_eq!(
            parsed["state"][1]["image_url"]["url"],
            "data:image/jpeg;base64,YWJj"
        );
    }

    #[tokio::test]
    async fn jev_reuses_single_keepalive_connection() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let mut accepts = 0usize;
            let (mut socket, _) = listener.accept().await.unwrap();
            accepts += 1;
            let body =
                serde_json::to_vec(&json!({"answers": {"done": {"type": "noul", "noul": 0.9}}}))
                    .unwrap();
            for _ in 0..2 {
                let req = read_http_request(&mut socket).await;
                assert!(req.is_some());
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                    body.len()
                );
                socket.write_all(resp.as_bytes()).await.unwrap();
                socket.write_all(&body).await.unwrap();
                socket.flush().await.unwrap();
            }
            accepts
        });

        let base_url = format!("http://127.0.0.1:{}/v1", addr.port());
        let decider =
            JevDecider::new("jev-latest", Some("test-key".into()), &base_url, false).unwrap();
        let q = &sample_questions()[..1];
        for _ in 0..2 {
            let ans = decider.decide(q, "hi", &[], None).await.unwrap();
            assert_eq!(ans[0].probability, Some(0.9));
        }
        assert_eq!(server.await.unwrap(), 1);
    }

    #[tokio::test]
    async fn nemotron_matches_jev_answer_shape_and_sends_no_auth_or_assets() {
        let body_bytes = serde_json::to_vec(&good_systemone_reply()).unwrap();
        let (nemo_url, nemo_handle) =
            spawn_one_shot_server("200 OK", "application/json", body_bytes.clone()).await;
        let (jev_url, _jev_handle) =
            spawn_one_shot_server("200 OK", "application/json", body_bytes).await;

        let nemo_decider = NemotronDecider::new(NEMOTRON_DEFAULT_MODEL, &nemo_url).unwrap();
        let jev_decider =
            JevDecider::new("jev-latest", Some("test-key".into()), &jev_url, false).unwrap();

        let qs = sample_questions();
        let nemo = nemo_decider
            .decide(&qs, "hi", &[sample_frame()], None)
            .await
            .unwrap();
        let jev = jev_decider.decide(&qs, "hi", &[], None).await.unwrap();

        assert_eq!(nemo.len(), jev.len());
        for (a, b) in nemo.iter().zip(jev.iter()) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.kind, b.kind);
            assert_eq!(a.probability, b.probability);
            assert_eq!(a.choice, b.choice);
            assert_eq!(a.probabilities, b.probabilities);
            assert_eq!(a.score, b.score);
            assert_eq!(a.confidence, b.confidence);
            assert_eq!(a.backend, format!("nemotron:{NEMOTRON_DEFAULT_MODEL}"));
        }

        let raw_req = nemo_handle.await.unwrap();
        let (req_line, headers, req_body) = split_http_request(&raw_req);
        assert!(req_line.starts_with("POST /v1/systemone "));
        assert!(!headers.iter().any(|(k, _)| k == "authorization"));
        assert!(!headers.iter().any(|(k, _)| k == "x-api-key"));
        assert!(!headers.iter().any(|(k, _)| k == TYPESAFE_IMAGES_HEADER));
        let parsed: Value = serde_json::from_str(&req_body).unwrap();
        assert!(parsed.get("assets").is_none());
        assert_eq!(parsed["state"], json!({"text": "hi", "context": {}}));
    }

    #[tokio::test]
    async fn nemotron_fails_closed_on_bad_http_and_never_leaks_body_or_url() {
        let secret = format!("sk-{}", "nemotron".repeat(4));
        let cases: Vec<(&'static str, Vec<u8>)> = vec![
            (
                "500 Internal Server Error",
                format!(r#"{{"error":{{"message":"bad key {secret}"}}}}"#).into_bytes(),
            ),
            ("400 Bad Request", br#"{"error":"bad request"}"#.to_vec()),
            ("200 OK", Vec::new()),
            ("200 OK", b"<html>502 Bad Gateway</html>".to_vec()),
            (
                "200 OK",
                br#"{"answers": {"risk": {"type": "score", "score": NaN}}}"#.to_vec(),
            ),
            ("200 OK", br#"{"answers": 5}"#.to_vec()),
        ];

        let q = vec![Question::score("risk", "Risk?", Some(3))];
        for (status, body) in cases {
            let (base_url, handle) = spawn_one_shot_server(status, "application/json", body).await;
            let port = base_url
                .trim_start_matches("http://127.0.0.1:")
                .trim_end_matches("/v1")
                .to_string();
            let decider = NemotronDecider::new(NEMOTRON_DEFAULT_MODEL, &base_url).unwrap();
            let err = decider.decide(&q, "hi", &[], None).await.unwrap_err();
            let _ = handle.await;

            assert!(
                err.is_malformed(),
                "expected MalformedDecision for {status}"
            );
            let msg = err.to_string();
            assert!(!msg.contains(&secret), "leaked secret: {msg}");
            assert!(!msg.contains("bad key"), "leaked body: {msg}");
            assert!(!msg.contains("502"), "leaked HTML body: {msg}");
            assert!(!msg.contains("127.0.0.1"), "leaked host: {msg}");
            assert!(!msg.contains(&port), "leaked port: {msg}");
        }
    }

    #[tokio::test]
    async fn jev_fails_closed_on_non_json_200_and_redacts_http_500() {
        let q = vec![Question::predicate("risk", "Risky?")];
        let (base_url, handle) = spawn_one_shot_server(
            "200 OK",
            "text/html",
            b"<html>502 Bad Gateway</html>".to_vec(),
        )
        .await;
        let decider =
            JevDecider::new("jev-latest", Some("test-key".into()), &base_url, false).unwrap();
        let err = decider.decide(&q, "hi", &[], None).await.unwrap_err();
        let _ = handle.await;
        assert!(err.is_malformed());
        assert!(!err.to_string().contains("502"));
        assert!(!err.to_string().contains("127.0.0.1"));

        let secret = format!("sk-{}", "typesafe".repeat(4));
        let err_body = format!(r#"{{"error":{{"message":"rejected {secret}"}}}}"#).into_bytes();
        let (base_url2, handle2) =
            spawn_one_shot_server("500 Internal Server Error", "application/json", err_body).await;
        let decider2 =
            JevDecider::new("jev-latest", Some("test-key".into()), &base_url2, false).unwrap();
        let err2 = decider2.decide(&q, "hi", &[], None).await.unwrap_err();
        let _ = handle2.await;
        assert!(matches!(
            err2,
            LocalLlmDecisionError::HttpStatus { status: 500, .. }
        ));
        assert!(!err2.is_malformed());
        assert!(!err2.to_string().contains(&secret));
    }

    #[tokio::test]
    async fn unreachable_nemotron_server_returns_transport_error_not_malformed() {
        // Bind and immediately drop a loopback listener to obtain an unused closed port.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let base_url = format!("http://127.0.0.1:{port}/v1");
        let decider = NemotronDecider::new(NEMOTRON_DEFAULT_MODEL, &base_url).unwrap();
        let err = decider
            .decide(&sample_questions()[..1], "hi", &[], None)
            .await
            .unwrap_err();
        assert!(matches!(err, LocalLlmDecisionError::Transport(_)));
        assert!(!err.is_malformed());
        assert!(!err.to_string().contains("127.0.0.1"));
        assert!(!err.to_string().contains(&port.to_string()));
    }

    #[tokio::test]
    async fn empty_questions_short_circuit_without_network_or_key() {
        let jev = JevDecider::new("jev-latest", None, "http://127.0.0.1:1/v1", false).unwrap();
        assert!(jev.decide(&[], "", &[], None).await.unwrap().is_empty());

        let nemo = NemotronDecider::new(NEMOTRON_DEFAULT_MODEL, "http://127.0.0.1:1/v1").unwrap();
        assert!(
            nemo.decide(&[], "", &[sample_frame()], None)
                .await
                .unwrap()
                .is_empty()
        );
    }
}
