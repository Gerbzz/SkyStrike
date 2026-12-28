//! OpenSky provider connection verification, gateway inspection, and start-at-login lifecycle.
//!
//! Pure-Rust port of OpenSky's `app/connections.js` and `app/login.js`, including:
//! - Provider API key verification (`check_key`) with certificate and Google geo-restriction checks
//! - OpenAI-compatible gateway URL normalization, model discovery, and vision probing (`inspect_server`)
//! - Cross-platform start-at-login lifecycle management (`LoginManager`) with Linux XDG `.desktop`
//!   entry management, AppImage repair, and pluggable macOS/Windows native login-item backends
//! - High-level provider connection state machine (`ConnectionLifecycle`)

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs;
use std::future::Future;
use std::io;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use thiserror::Error;

/// Red on the left, blue on the right (64x32 PNG). Only a model that sees can say so.
pub const TEST_PICTURE_DATA_URI: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAAAgCAIAAAAt/+nTAAAAO0lEQVR42u3PMQ0AAAgDMKRMCv5VIAUNHHxNaqA1yav0vCoBAQEBAQEBAQEBAQEBAQEBAQEBAQEBgasFzfqAiJsnL68AAAAASUVORK5CYII=";

/// CLI flag passed when launched automatically at OS login.
pub const LOGIN_FLAG: &str = "--login";

/// User-facing message when start-at-login is requested in an unpackaged macOS/Windows build.
pub const LOGIN_UNAVAILABLE_MESSAGE: &str = "Start at login is available in the installed app.";

/// Desktop entry marker identifying autostart files managed by OpenSky/SkyStrike.
pub const MANAGED_DESKTOP_MARKER: &str = "X-Opensky-Managed=true";

/// Default timeout for provider API key verification requests (10 seconds).
pub const KEY_CHECK_TIMEOUT: Duration = Duration::from_secs(10);

/// Default timeout for custom gateway metadata requests (8 seconds).
pub const SERVER_REQUEST_TIMEOUT: Duration = Duration::from_secs(8);

/// Default timeout for multimodal vision probe requests (60 seconds).
pub const VISION_PROBE_TIMEOUT: Duration = Duration::from_secs(60);

/// Maximum error envelope size read when checking Google 400 geo-restriction responses.
pub const MAX_GOOGLE_ERROR_BYTES: usize = 4096;

/// Maximum number of models returned from a server catalogue.
pub const MAX_LISTED_MODELS: usize = 200;

/// Maximum number of models actively probed for vision on hosted catalogues.
pub const MAX_HOSTED_VISION_PROBES: usize = 4;

/// Maximum response body size read by the default `reqwest` transport (2 MiB).
const MAX_TRANSPORT_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

/// TrustedRouter fallback endpoint for key verification when no dedicated read endpoint exists.
const TRUSTEDROUTER_CHAT_URL: &str = "https://api.trustedrouter.com/v1/chat/completions";

/// User-facing message when Gemini rejects a key check due to unsupported region.
const GEMINI_LOCATION_UNAVAILABLE: &str =
    "Gemini isn’t available in your location. Choose another AI.";

/// TLS certificate error codes that indicate the server answered but its certificate was untrusted.
const UNTRUSTED_CERT_CODES: &[&str] = &[
    "CERT_NOT_YET_VALID",
    "CERT_HAS_EXPIRED",
    "CERT_REVOKED",
    "CERT_UNTRUSTED",
    "CERT_REJECTED",
    "CERT_SIGNATURE_FAILURE",
    "DEPTH_ZERO_SELF_SIGNED_CERT",
    "SELF_SIGNED_CERT_IN_CHAIN",
    "UNABLE_TO_GET_ISSUER_CERT",
    "UNABLE_TO_GET_ISSUER_CERT_LOCALLY",
    "UNABLE_TO_VERIFY_LEAF_SIGNATURE",
    "ERR_TLS_CERT_ALTNAME_INVALID",
];

/// Structured user-facing refusal error carrying the original template and interpolation values.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefusedError {
    pub template: String,
    pub values: BTreeMap<String, String>,
    pub message: String,
}

impl RefusedError {
    /// Creates a refusal with no template placeholders.
    pub fn plain(template: impl Into<String>) -> Self {
        let template = template.into();
        Self {
            message: template.clone(),
            template,
            values: BTreeMap::new(),
        }
    }

    /// Creates a refusal with `{key}` placeholders substituted from `values`.
    pub fn with_values(
        template: impl Into<String>,
        values: impl IntoIterator<Item = (String, String)>,
    ) -> Self {
        let template = template.into();
        let values: BTreeMap<String, String> = values.into_iter().collect();
        let message = format_template(&template, &values);
        Self {
            template,
            values,
            message,
        }
    }

    /// Creates a refusal with a single `{key}` placeholder.
    pub fn with_value(
        template: impl Into<String>,
        key: impl Into<String>,
        value: impl Into<String>,
    ) -> Self {
        Self::with_values(template, [(key.into(), value.into())])
    }
}

impl fmt::Display for RefusedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RefusedError {}

/// Errors produced by connection key verification and gateway inspection.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ConnectionError {
    /// The server or provider refused the request or key with a user-facing explanation.
    #[error("{0}")]
    Refused(#[from] RefusedError),

    /// The server is temporarily busy, out of credit, or rate-limited during a model probe.
    #[error("{0}")]
    Busy(RefusedError),

    /// The server returned a malformed, empty, or unsupported reply.
    #[error("The server returned an unusable response.")]
    Unusable,

    /// The server returned a non-2xx HTTP status code.
    #[error("The server returned {status}")]
    HttpStatus { status: u16 },

    /// The provided gateway base URL failed validation.
    #[error("{0}")]
    InvalidUrl(String),
}

impl ConnectionError {
    /// Returns the underlying `RefusedError` if this error is `Refused` or `Busy`.
    pub fn as_refused(&self) -> Option<&RefusedError> {
        match self {
            Self::Refused(err) | Self::Busy(err) => Some(err),
            _ => None,
        }
    }

    /// Returns `true` if this error represents a `Refused` (including `Busy`) outcome.
    pub fn is_refused(&self) -> bool {
        matches!(self, Self::Refused(_) | Self::Busy(_))
    }

    /// Returns `true` if this error is specifically `Busy`.
    pub fn is_busy(&self) -> bool {
        matches!(self, Self::Busy(_))
    }

    /// Returns the HTTP status code if this is an `HttpStatus` error.
    pub fn status(&self) -> Option<u16> {
        match self {
            Self::HttpStatus { status } => Some(*status),
            _ => None,
        }
    }
}

/// Replaces `{name}` tokens in `template` using `values`, leaving unknown placeholders intact.
pub fn format_template(template: &str, values: &BTreeMap<String, String>) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        if let Some(close) = after_open.find('}') {
            let name = &after_open[..close];
            let is_word =
                !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
            if is_word {
                if let Some(val) = values.get(name) {
                    out.push_str(val);
                } else {
                    out.push('{');
                    out.push_str(name);
                    out.push('}');
                }
                rest = &after_open[close + 1..];
                continue;
            }
        }
        out.push('{');
        rest = after_open;
    }
    out.push_str(rest);
    out
}

/// Maps an OpenSky connection identifier to its user-facing service name.
pub fn service_name(connection: &str) -> &'static str {
    match connection {
        "chatgpt" => "ChatGPT",
        "custom" => "Your server",
        "ollama" => "Ollama",
        "studio" => "MonstarX Studio",
        "minicpm" => "MiniCPM",
        "here" => "On-device AI",
        "openai" | "api" => "OpenAI",
        "gemini" | "google" => "Google",
        "openrouter" | "routerlive" => "OpenRouter",
        "vercel" => "Vercel",
        "deepseek" => "DeepSeek",
        "trustedrouter" => "TrustedRouter",
        _ => "ChatGPT",
    }
}

/// Returns `true` if `code` is a known TLS certificate trust refusal code.
pub fn is_untrusted_cert_code(code: &str) -> bool {
    UNTRUSTED_CERT_CODES.contains(&code)
}

/// Detects Google's geo-restriction error message and maps it to a safe user-facing string.
pub fn google_location_error(reason: &str) -> Option<&'static str> {
    let trimmed = reason.trim();
    let without_dot = trimmed.strip_suffix('.').unwrap_or(trimmed);
    if without_dot.eq_ignore_ascii_case("User location is not supported for the API use") {
        Some(GEMINI_LOCATION_UNAVAILABLE)
    } else {
        None
    }
}

/// Parses a bounded Google 400 JSON error body for a geo-restriction rejection.
pub fn parse_google_rejection(body: &[u8]) -> Option<&'static str> {
    if body.len() > MAX_GOOGLE_ERROR_BYTES {
        return None;
    }
    let parsed: Value = serde_json::from_slice(body).ok()?;
    let message = parsed.get("error")?.get("message")?.as_str()?;
    google_location_error(message)
}

/// Returns `true` if `host` is a loopback address (`localhost`, `127.0.0.1`, or `[::1]`).
pub fn is_loopback(host: &str) -> bool {
    matches!(host, "localhost" | "127.0.0.1" | "[::1]")
}

/// Returns `true` if `host` is an RFC1918 IPv4 address, IPv6 ULA/link-local address, or `.local` name.
pub fn is_private_host(host: &str) -> bool {
    if let Some((a, b)) = parse_ipv4_first_two(host) {
        return a == 10 || (a == 172 && (16..=31).contains(&b)) || (a == 192 && b == 168);
    }

    // fc00::/7 and fe80::/10. URL drops leading zeros, so a shorter first group
    // like fd:: is 00fd:: and belongs to the internet.
    if let Some(inner) = host.strip_prefix('[')
        && let Some(colon) = inner.find(':')
    {
        let first = &inner[..colon];
        if first.len() == 4 && first.bytes().all(|b| b.is_ascii_hexdigit()) {
            let b = first.as_bytes();
            let is_ula = b[0] == b'f'
                && (b[1] == b'c' || b[1] == b'd')
                && is_lower_hex(b[2])
                && is_lower_hex(b[3]);
            let is_link_local = b[0] == b'f'
                && b[1] == b'e'
                && matches!(b[2], b'8' | b'9' | b'a' | b'b')
                && is_lower_hex(b[3]);
            if is_ula || is_link_local {
                return true;
            }
        }
    }

    if let Some(label) = host.strip_suffix(".local")
        && !label.is_empty()
        && label
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    {
        return true;
    }

    false
}

fn is_lower_hex(byte: u8) -> bool {
    byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)
}

fn parse_ipv4_first_two(host: &str) -> Option<(u16, u16)> {
    let mut parts = host.split('.');
    let p1 = parts.next()?;
    let p2 = parts.next()?;
    let p3 = parts.next()?;
    let p4 = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    if [p1, p2, p3, p4]
        .iter()
        .any(|p| p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    let a = p1.parse::<u16>().ok()?;
    let b = p2.parse::<u16>().ok()?;
    let _c = p3.parse::<u16>().ok()?;
    let _d = p4.parse::<u16>().ok()?;
    Some((a, b))
}

/// Validates and normalizes a custom gateway base URL.
///
/// Rejects embedded credentials, query strings, fragments, whitespace, backslashes,
/// non-HTTPS public hosts, and repeated `/chat/completions` suffixes.
pub fn normalize_base_url(value: &str) -> Result<String, ConnectionError> {
    let input = value.trim();
    let lower_scheme_ok = (input.len() > 7
        && input[..7].eq_ignore_ascii_case("http://")
        && !input[7..].starts_with('/'))
        || (input.len() > 8
            && input[..8].eq_ignore_ascii_case("https://")
            && !input[8..].starts_with('/'));

    let has_forbidden = input
        .chars()
        .any(|c| c.is_whitespace() || matches!(c, '\\' | '?' | '#'));

    if !lower_scheme_ok || has_forbidden {
        return Err(ConnectionError::InvalidUrl(
            "Enter a base URL like https://gateway.example.com/v1 without credentials, a query or a fragment."
                .to_string(),
        ));
    }

    let parsed = reqwest::Url::parse(input).ok();
    let Some(url) = parsed else {
        return Err(ConnectionError::InvalidUrl(
            "Enter a base URL like https://gateway.example.com/v1 without credentials, a query or a fragment."
                .to_string(),
        ));
    };

    if !url.username().is_empty() || url.password().is_some() || url.host_str().is_none() {
        return Err(ConnectionError::InvalidUrl(
            "Enter a base URL like https://gateway.example.com/v1 without credentials, a query or a fragment."
                .to_string(),
        ));
    }

    let hostname = url.host_str().unwrap_or_default();
    if url.scheme() == "http" && !is_loopback(hostname) && !is_private_host(hostname) {
        return Err(ConnectionError::InvalidUrl(
            "Use an address that starts with https://. Without it, only servers on your own network are allowed."
                .to_string(),
        ));
    }

    let mut path = url.path().trim_end_matches('/');
    if let Some(stripped) = path.strip_suffix("/chat/completions") {
        path = stripped.trim_end_matches('/');
    }
    if path.ends_with("/chat/completions") {
        return Err(ConnectionError::InvalidUrl(
            "Enter the base URL without repeated /chat/completions paths.".to_string(),
        ));
    }

    let origin = url.origin().ascii_serialization();
    Ok(format!("{origin}{path}"))
}

/// Returns the Chat Completions path for a normalized gateway root URL.
pub fn chat_completions_path(root: &str) -> &'static str {
    if let Some(host) = root.strip_prefix("https://")
        && let Some(prefix) = host.strip_suffix(".openai.azure.com")
        && !prefix.is_empty()
        && prefix
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    {
        return "/openai/v1/chat/completions";
    }
    "/chat/completions"
}

/// Returns `true` if `root` points to a loopback or private-network server.
pub fn local_server(root: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(root) else {
        return false;
    };
    let Some(host) = url.host_str() else {
        return false;
    };
    is_loopback(host) || is_private_host(host)
}

/// Validates a model identifier: 1..=256 characters and no Unicode control characters.
pub fn is_valid_model_id(id: &str) -> bool {
    let mut count = 0usize;
    for ch in id.chars() {
        if ch.is_control() {
            return false;
        }
        count += 1;
        if count > 256 {
            return false;
        }
    }
    count >= 1
}

fn find_ascii_ignore_case_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if needle.len() > haystack.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|w| w.eq_ignore_ascii_case(needle))
}

/// Heuristic indicating whether a model ID is likely multimodal / vision-capable.
pub fn likely_sighted(id: &str) -> bool {
    let bytes = id.as_bytes();
    const TOKENS: &[&[u8]] = &[
        b"vl",
        b"vision",
        b"llava",
        b"gemma",
        b"pixtral",
        b"minicpm",
        b"mini-cpm",
        b"gpt-",
        b"claude",
        b"gemini",
        b"moondream",
        b"internvl",
        b"llama4",
        b"llama-4",
        b"qwen3.5",
        b"omni",
    ];
    if TOKENS
        .iter()
        .any(|token| find_ascii_ignore_case_bytes(bytes, token).is_some())
    {
        return true;
    }
    if let Some(pos) = find_ascii_ignore_case_bytes(bytes, b"glm")
        && bytes[pos + 3..]
            .iter()
            .any(|b| b.eq_ignore_ascii_case(&b'v'))
    {
        return true;
    }
    false
}

/// Heuristic indicating whether a model ID is unlikely to be a chat/vision model.
pub fn unlikely_model(id: &str) -> bool {
    let bytes = id.as_bytes();
    const TOKENS: &[&[u8]] = &[
        b"embed",
        b"whisper",
        b"tts",
        b"rerank",
        b"moderation",
        b"dall-e",
        b"speech",
        b"guard",
    ];
    TOKENS
        .iter()
        .any(|token| find_ascii_ignore_case_bytes(bytes, token).is_some())
}

/// Checks whether a vision probe answer names "red" before "blue" (matching `/red\b[\s\S]*\bblue/i`).
pub fn saw_red_then_blue(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut search_from = 0usize;

    while let Some(rel) = find_ascii_ignore_case_bytes(&bytes[search_from..], b"red") {
        let red_end = search_from + rel + 3;
        let red_boundary = red_end == bytes.len() || !is_js_word_byte(bytes[red_end]);
        if red_boundary {
            let mut blue_from = red_end;
            while let Some(brel) = find_ascii_ignore_case_bytes(&bytes[blue_from..], b"blue") {
                let blue_start = blue_from + brel;
                let blue_boundary = blue_start == 0 || !is_js_word_byte(bytes[blue_start - 1]);
                if blue_boundary {
                    return true;
                }
                blue_from = blue_start + 1;
            }
            return false;
        }
        search_from = search_from + rel + 1;
    }
    false
}

fn is_js_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// Extracts the assistant message from a non-streaming Chat Completions JSON reply,
/// enforcing the same validity rules as OpenSky's `chat-stream.js::wholeMessage`.
pub fn extract_whole_message(
    result: &Value,
) -> Result<Option<&Map<String, Value>>, ConnectionError> {
    if result.is_null() {
        return Ok(None);
    }
    let Some(obj) = result.as_object() else {
        return Err(ConnectionError::Unusable);
    };
    if !is_null_or_absent(obj.get("error"))
        || obj.get("type").and_then(Value::as_str) == Some("error")
    {
        return Err(ConnectionError::Unusable);
    }
    let Some(choices_val) = obj.get("choices") else {
        return Ok(None);
    };
    let Some(choices) = choices_val.as_array() else {
        return Err(ConnectionError::Unusable);
    };
    if choices.len() > 1 {
        return Err(ConnectionError::Unusable);
    }
    if choices.is_empty() {
        return Ok(None);
    }
    let Some(choice) = choices[0].as_object() else {
        return Err(ConnectionError::Unusable);
    };

    let message = match choice.get("message") {
        None | Some(Value::Null) => None,
        Some(Value::Object(map)) => Some(map),
        Some(_) => return Err(ConnectionError::Unusable),
    };

    let has_tool_calls = message
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array)
        .is_some_and(|calls| !calls.is_empty());
    let expected = if has_tool_calls { "tool_calls" } else { "stop" };
    let finish_reason = choice.get("finish_reason");
    let finish_str = finish_reason.and_then(Value::as_str);
    let cut = matches!(finish_str, Some("length" | "insufficient_system_resource"));

    let index_bad = choice.get("index").is_some_and(|v| v.as_i64() != Some(0));
    let finish_bad = match finish_reason {
        None => false,
        Some(_) => finish_str != Some(expected) && !cut,
    };
    if !is_null_or_absent(choice.get("error")) || index_bad || finish_bad {
        return Err(ConnectionError::Unusable);
    }

    if message.is_none() && !cut {
        return Ok(None);
    }

    if let Some(msg) = message {
        let refusal_truthy = match msg.get("refusal") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(Value::String(s)) => !s.is_empty(),
            Some(_) => true,
        };
        let role_bad = match msg.get("role") {
            None | Some(Value::Null) => false,
            Some(Value::String(s)) => s != "assistant",
            Some(_) => true,
        };
        let tool_calls_bad = match msg.get("tool_calls") {
            None | Some(Value::Null) | Some(Value::Array(_)) => false,
            Some(_) => true,
        };
        if !is_null_or_absent(msg.get("error"))
            || refusal_truthy
            || role_bad
            || !is_null_or_absent(msg.get("function_call"))
            || tool_calls_bad
        {
            return Err(ConnectionError::Unusable);
        }
    }

    if cut {
        return Err(ConnectionError::Unusable);
    }
    Ok(message)
}

fn is_null_or_absent(value: Option<&Value>) -> bool {
    matches!(value, None | Some(Value::Null))
}

/// Extracts a non-empty text answer from a Chat Completions reply, rejecting tool calls.
pub fn extract_vision_answer(reply: &Value) -> Result<&str, ConnectionError> {
    let message = extract_whole_message(reply)?.ok_or(ConnectionError::Unusable)?;
    let has_tool_calls = message
        .get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|calls| !calls.is_empty());
    if has_tool_calls {
        return Err(ConnectionError::Unusable);
    }
    let text = message
        .get("content")
        .and_then(Value::as_str)
        .ok_or(ConnectionError::Unusable)?;
    if text.trim().is_empty() {
        return Err(ConnectionError::Unusable);
    }
    Ok(text)
}

/// HTTP method used by [`HttpTransport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpMethod {
    Get,
    Post,
}

/// Outbound HTTP request sent by [`check_key`] and [`inspect_server`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpRequest {
    pub method: HttpMethod,
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Option<String>,
    pub timeout: Duration,
}

/// Inbound HTTP response returned by [`HttpTransport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpResponse {
    pub status: u16,
    pub body: Vec<u8>,
}

/// Low-level transport error (network failure, timeout, redirect refusal, or TLS error).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct TransportError {
    pub message: String,
    pub cert_code: Option<String>,
}

impl TransportError {
    pub fn network(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            cert_code: None,
        }
    }

    pub fn with_cert_code(message: impl Into<String>, cert_code: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            cert_code: Some(cert_code.into()),
        }
    }
}

/// Boxed future alias used by [`HttpTransport`].
pub type TransportFuture<'a> =
    Pin<Box<dyn Future<Output = Result<HttpResponse, TransportError>> + Send + 'a>>;

/// Pluggable HTTP transport for provider key checks and gateway inspection.
pub trait HttpTransport: Send + Sync {
    fn send(&self, request: HttpRequest) -> TransportFuture<'_>;
}

/// Production [`HttpTransport`] backed by `reqwest::Client` with redirects disabled.
#[derive(Debug, Clone)]
pub struct ReqwestTransport {
    client: reqwest::Client,
}

impl ReqwestTransport {
    /// Builds a `reqwest` client with redirects strictly rejected (matching `redirect: "error"`).
    pub fn new() -> Result<Self, reqwest::Error> {
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        Ok(Self { client })
    }

    /// Wraps a caller-provided `reqwest::Client`.
    pub fn from_client(client: reqwest::Client) -> Self {
        Self { client }
    }
}

impl HttpTransport for ReqwestTransport {
    fn send(&self, request: HttpRequest) -> TransportFuture<'_> {
        Box::pin(async move {
            let method = match request.method {
                HttpMethod::Get => reqwest::Method::GET,
                HttpMethod::Post => reqwest::Method::POST,
            };
            let mut builder = self
                .client
                .request(method, &request.url)
                .timeout(request.timeout);
            for (name, value) in &request.headers {
                builder = builder.header(name.as_str(), value.as_str());
            }
            if let Some(body) = request.body {
                builder = builder.body(body);
            }

            let mut response = builder.send().await.map_err(classify_reqwest_error)?;
            let status = response.status().as_u16();
            if (300..400).contains(&status)
                && response.headers().contains_key(reqwest::header::LOCATION)
            {
                return Err(TransportError::network("unexpected redirect response"));
            }

            let initial_cap = response.content_length().map_or(0, |len| {
                usize::try_from(len).unwrap_or(64 * 1024).min(64 * 1024)
            });
            let mut body = Vec::with_capacity(initial_cap);
            while let Some(chunk) = response.chunk().await.map_err(classify_reqwest_error)? {
                let remaining = MAX_TRANSPORT_RESPONSE_BYTES.saturating_sub(body.len());
                if remaining == 0 {
                    break;
                }
                let take = chunk.len().min(remaining);
                body.extend_from_slice(&chunk[..take]);
                if body.len() >= MAX_TRANSPORT_RESPONSE_BYTES {
                    break;
                }
            }
            Ok(HttpResponse { status, body })
        })
    }
}

fn classify_reqwest_error(err: reqwest::Error) -> TransportError {
    let message = err.to_string();
    let msg_bytes = message.as_bytes();
    let cert_code = if find_ascii_ignore_case_bytes(msg_bytes, b"certificate").is_some()
        || find_ascii_ignore_case_bytes(msg_bytes, b"unknownissuer").is_some()
    {
        Some("CERT_UNTRUSTED".to_string())
    } else if find_ascii_ignore_case_bytes(msg_bytes, b"expired").is_some()
        && find_ascii_ignore_case_bytes(msg_bytes, b"cert").is_some()
    {
        Some("CERT_HAS_EXPIRED".to_string())
    } else {
        None
    };
    TransportError { message, cert_code }
}

/// Precomputed key-check endpoint and request shape for a given provider connection ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyCheckPlan {
    pub url: String,
    pub method: HttpMethod,
    pub auth_header: Option<&'static str>,
    pub body: Option<String>,
}

/// Percent-encodes a string identically to JavaScript's `encodeURIComponent`.
pub fn encode_uri_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.as_bytes() {
        let unescaped = byte.is_ascii_alphanumeric()
            || matches!(
                byte,
                b'-' | b'_' | b'.' | b'!' | b'~' | b'*' | b'\'' | b'(' | b')'
            );
        if unescaped {
            out.push(*byte as char);
        } else {
            out.push('%');
            out.push(hex_upper(byte >> 4));
            out.push(hex_upper(byte & 0x0f));
        }
    }
    out
}

fn hex_upper(nibble: u8) -> char {
    match nibble {
        0..=9 => (b'0' + nibble) as char,
        10..=15 => (b'A' + (nibble - 10)) as char,
        _ => '0',
    }
}

/// Builds the zero-cost verification request plan for a provider connection ID and model.
pub fn build_key_check_plan(connection_id: &str, model: &str) -> KeyCheckPlan {
    match connection_id {
        "openai" | "api" => {
            let encoded_model = encode_uri_component(model);
            KeyCheckPlan {
                url: format!("https://api.openai.com/v1/models/{encoded_model}"),
                method: HttpMethod::Get,
                auth_header: None,
                body: None,
            }
        }
        "gemini" | "google" => {
            let encoded_model = encode_uri_component(model);
            KeyCheckPlan {
                url: format!(
                    "https://generativelanguage.googleapis.com/v1beta/models/{encoded_model}"
                ),
                method: HttpMethod::Get,
                auth_header: Some("x-goog-api-key"),
                body: None,
            }
        }
        "openrouter" | "routerlive" => KeyCheckPlan {
            url: "https://openrouter.ai/api/v1/key".to_string(),
            method: HttpMethod::Get,
            auth_header: None,
            body: None,
        },
        "vercel" => KeyCheckPlan {
            url: "https://ai-gateway.vercel.sh/v1/credits".to_string(),
            method: HttpMethod::Get,
            auth_header: None,
            body: None,
        },
        "deepseek" => KeyCheckPlan {
            url: "https://api.deepseek.com/models".to_string(),
            method: HttpMethod::Get,
            auth_header: None,
            body: None,
        },
        _ => {
            let body = json!({
                "model": model,
                "max_tokens": 1,
                "messages": [{ "role": "user", "content": "Hi" }],
            })
            .to_string();
            KeyCheckPlan {
                url: TRUSTEDROUTER_CHAT_URL.to_string(),
                method: HttpMethod::Post,
                auth_header: None,
                body: Some(body),
            }
        }
    }
}

fn unanswered_refusal(
    cert_code: Option<&str>,
    provider: &str,
    template: &str,
    values: impl IntoIterator<Item = (String, String)>,
) -> RefusedError {
    if cert_code.is_some_and(is_untrusted_cert_code) {
        RefusedError::with_value(
            "Could not verify the {provider} server certificate. Check your device clock or contact your network administrator.",
            "provider",
            provider,
        )
    } else {
        RefusedError::with_values(template, values)
    }
}

/// Verifies that an API key works for the given provider connection ID and model.
pub async fn check_key<T: HttpTransport>(
    transport: &T,
    connection_id: &str,
    model: &str,
    key: &str,
) -> Result<(), ConnectionError> {
    let service = service_name(connection_id);
    let plan = build_key_check_plan(connection_id, model);
    let mut headers = Vec::with_capacity(2);
    if let Some(header_name) = plan.auth_header {
        headers.push((header_name.to_string(), key.to_string()));
    } else {
        headers.push(("Authorization".to_string(), format!("Bearer {key}")));
    }
    if plan.body.is_some() {
        headers.push(("Content-Type".to_string(), "application/json".to_string()));
    }

    let response = transport
        .send(HttpRequest {
            method: plan.method,
            url: plan.url,
            headers,
            body: plan.body,
            timeout: KEY_CHECK_TIMEOUT,
        })
        .await
        .map_err(|err| {
            ConnectionError::Refused(unanswered_refusal(
                err.cert_code.as_deref(),
                service,
                "Couldn’t reach {service}. Check your internet connection, then try again.",
                [("service".to_string(), service.to_string())],
            ))
        })?;

    let status = response.status;
    if plan.auth_header == Some("x-goog-api-key")
        && status == 400
        && let Some(location) = parse_google_rejection(&response.body)
    {
        return Err(ConnectionError::Refused(RefusedError::plain(location)));
    }

    if status == 401 || status == 403 || (plan.auth_header.is_some() && status == 400) {
        return Err(ConnectionError::Refused(RefusedError::with_value(
            "{service} didn’t accept this key. Copy the whole key and try again.",
            "service",
            service,
        )));
    }
    if status == 404 {
        return Err(ConnectionError::Refused(RefusedError::with_value(
            "This key can’t use that model. Choose another one.",
            "service",
            service,
        )));
    }
    if status == 402 || status == 429 {
        return Err(ConnectionError::Refused(RefusedError::with_value(
            "{service} accepted the key, but the account is out of credit or over its limit.",
            "service",
            service,
        )));
    }
    if status >= 500 {
        return Err(ConnectionError::Refused(RefusedError::with_value(
            "{service} isn’t answering. Try again soon.",
            "service",
            service,
        )));
    }
    if !(200..300).contains(&status) {
        return Err(ConnectionError::Refused(RefusedError::with_value(
            "{service} didn’t accept the request. Check your access or try again.",
            "service",
            service,
        )));
    }

    Ok(())
}

/// A model discovered or tested on an OpenAI-compatible gateway server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectedModel {
    pub id: String,
    /// `Some(true)` if vision probe passed, `Some(false)` if failed, `None` if untested/deferred/busy.
    pub sees: Option<bool>,
    /// `true` when the user explicitly typed this model name.
    pub named: bool,
    /// `true` when the server was busy or rate-limited during vision probing.
    pub busy: bool,
}

/// Result of inspecting an OpenAI-compatible gateway server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerInspection {
    pub root: String,
    /// `true` when using unencrypted `http:` to a non-loopback (LAN) server.
    pub open: bool,
    /// `true` when vision probing was deferred because the server is local/LAN.
    pub deferred: bool,
    pub models: Vec<InspectedModel>,
}

enum ServerRequestFailure {
    Connection(ConnectionError),
    Transport(TransportError),
}

async fn server_request<T: HttpTransport>(
    transport: &T,
    root: &str,
    path: &str,
    key: Option<&str>,
    data: Option<&Value>,
    timeout: Duration,
) -> Result<Value, ServerRequestFailure> {
    let mut headers = Vec::with_capacity(2);
    if let Some(k) = key.filter(|s| !s.is_empty()) {
        headers.push(("Authorization".to_string(), format!("Bearer {k}")));
    }
    let (method, body) = match data {
        Some(payload) => {
            headers.push(("Content-Type".to_string(), "application/json".to_string()));
            (HttpMethod::Post, Some(payload.to_string()))
        }
        None => (HttpMethod::Get, None),
    };

    let response = transport
        .send(HttpRequest {
            method,
            url: format!("{root}{path}"),
            headers,
            body,
            timeout,
        })
        .await
        .map_err(ServerRequestFailure::Transport)?;

    if response.status == 401 || response.status == 403 {
        return Err(ServerRequestFailure::Connection(ConnectionError::Refused(
            RefusedError::plain("This server needs a key, or didn’t accept the one you entered."),
        )));
    }

    let limit = response.status == 402 || response.status == 429;
    if data.is_some() && (limit || response.status > 501) {
        let host = reqwest::Url::parse(root)
            .ok()
            .and_then(|u| u.host_str().map(str::to_string))
            .unwrap_or_default();
        let has_key = key.is_some_and(|k| !k.is_empty());
        let template = if has_key && limit {
            "{service} accepted the key, but the account is out of credit or over its limit."
        } else {
            "{service} isn’t answering. Try again soon."
        };
        return Err(ServerRequestFailure::Connection(ConnectionError::Busy(
            RefusedError::with_value(template, "service", host),
        )));
    }

    if !(200..300).contains(&response.status) {
        return Err(ServerRequestFailure::Connection(
            ConnectionError::HttpStatus {
                status: response.status,
            },
        ));
    }

    serde_json::from_slice(&response.body)
        .map_err(|_| ServerRequestFailure::Connection(ConnectionError::Unusable))
}

async fn look<T: HttpTransport>(
    transport: &T,
    root: &str,
    model: &str,
    key: Option<&str>,
) -> Result<bool, ServerRequestFailure> {
    let path = chat_completions_path(root);
    let build_payload = |max_tokens: Option<u32>| {
        let mut obj = Map::new();
        obj.insert("model".to_string(), Value::String(model.to_string()));
        if let Some(tokens) = max_tokens {
            obj.insert("max_tokens".to_string(), json!(tokens));
        }
        obj.insert(
            "messages".to_string(),
            json!([{
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "This picture has two colors side by side. Name the color on the left, then the color on the right. Answer with two words."
                    },
                    {
                        "type": "image_url",
                        "image_url": { "url": TEST_PICTURE_DATA_URI }
                    }
                ]
            }]),
        );
        Value::Object(obj)
    };

    let mut limited = true;
    let first_payload = build_payload(Some(300));
    let mut reply = match server_request(
        transport,
        root,
        path,
        key,
        Some(&first_payload),
        VISION_PROBE_TIMEOUT,
    )
    .await
    {
        Ok(val) => val,
        Err(ServerRequestFailure::Connection(ConnectionError::HttpStatus { status: 400 })) => {
            limited = false;
            let unlimited_payload = build_payload(None);
            server_request(
                transport,
                root,
                path,
                key,
                Some(&unlimited_payload),
                VISION_PROBE_TIMEOUT,
            )
            .await?
        }
        Err(err) => return Err(err),
    };

    let cut_by_length = reply
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|choice| choice.get("finish_reason"))
        .and_then(Value::as_str)
        == Some("length");

    if limited && cut_by_length {
        let larger_payload = build_payload(Some(4000));
        reply = server_request(
            transport,
            root,
            path,
            key,
            Some(&larger_payload),
            VISION_PROBE_TIMEOUT,
        )
        .await?;
    }

    let text = extract_vision_answer(&reply).map_err(ServerRequestFailure::Connection)?;
    Ok(saw_red_then_blue(text))
}

/// Discovers models on an OpenAI-compatible gateway and probes vision capability.
///
/// When `model_name` is `Some(non_empty)`, tests that explicit model directly (needed for
/// Azure deployments or servers that do not expose `/models`). Otherwise queries `/models`,
/// defers vision probing for local/LAN servers, or probes up to 4 candidate models on hosted
/// gateways.
pub async fn inspect_server<T: HttpTransport>(
    transport: &T,
    address: &str,
    key: Option<&str>,
    model_name: Option<&str>,
) -> Result<ServerInspection, ConnectionError> {
    let root = normalize_base_url(address)?;
    let parsed =
        reqwest::Url::parse(&root).map_err(|e| ConnectionError::InvalidUrl(e.to_string()))?;
    let hostname = parsed.host_str().unwrap_or_default();
    let open = root.starts_with("http:") && !is_loopback(hostname);

    if let Some(raw_name) = model_name.filter(|s| !s.is_empty()) {
        let id = raw_name.trim();
        if !is_valid_model_id(id) {
            return Err(ConnectionError::Refused(RefusedError::plain(
                "That model name can’t be used.",
            )));
        }
        match look(transport, &root, id, key).await {
            Ok(passed) => {
                return Ok(ServerInspection {
                    root,
                    open,
                    deferred: false,
                    models: vec![InspectedModel {
                        id: id.to_string(),
                        sees: if passed { Some(true) } else { None },
                        named: true,
                        busy: false,
                    }],
                });
            }
            Err(ServerRequestFailure::Connection(err)) if err.is_refused() => {
                return Err(err);
            }
            Err(ServerRequestFailure::Connection(err)) => {
                let template = if matches!(
                    err,
                    ConnectionError::Unusable | ConnectionError::HttpStatus { status: 500 }
                ) {
                    "“{name}” didn’t give a usable answer. Check the name, or try another model."
                } else if err.status().is_some() {
                    "The server didn’t accept “{name}”. Check the name."
                } else {
                    "No answer from this address."
                };
                return Err(ConnectionError::Refused(RefusedError::with_value(
                    template, "name", id,
                )));
            }
            Err(ServerRequestFailure::Transport(err)) => {
                return Err(ConnectionError::Refused(unanswered_refusal(
                    err.cert_code.as_deref(),
                    hostname,
                    "No answer from this address.",
                    [("name".to_string(), id.to_string())],
                )));
            }
        }
    }

    let list_path = if chat_completions_path(&root) == "/openai/v1/chat/completions" {
        "/openai/v1/models"
    } else {
        "/models"
    };
    let list = match server_request(
        transport,
        &root,
        list_path,
        key,
        None,
        SERVER_REQUEST_TIMEOUT,
    )
    .await
    {
        Ok(val) => val,
        Err(ServerRequestFailure::Connection(err)) if err.is_refused() => return Err(err),
        Err(ServerRequestFailure::Connection(ConnectionError::HttpStatus {
            status: 400 | 404 | 405 | 422 | 501,
        })) => json!({}),
        Err(ServerRequestFailure::Connection(_)) => {
            return Err(ConnectionError::Refused(RefusedError::plain(
                "No answer from this address.",
            )));
        }
        Err(ServerRequestFailure::Transport(err)) => {
            return Err(ConnectionError::Refused(unanswered_refusal(
                err.cert_code.as_deref(),
                hostname,
                "No answer from this address.",
                [],
            )));
        }
    };

    let deferred = is_loopback(hostname) || is_private_host(hostname);
    let mut ids: Vec<String> = Vec::new();
    if let Some(entries) = list.get("data").and_then(Value::as_array) {
        let mut seen: HashSet<&str> = HashSet::with_capacity(entries.len());
        ids.reserve(entries.len().min(MAX_LISTED_MODELS));
        for entry in entries {
            let Some(id) = entry.get("id").and_then(Value::as_str) else {
                continue;
            };
            if !is_valid_model_id(id) {
                continue;
            }
            if deferred && id != id.trim() {
                continue;
            }
            if unlikely_model(id) {
                continue;
            }
            if seen.insert(id) {
                ids.push(id.to_string());
            }
        }
    }

    if ids.is_empty() {
        return Err(ConnectionError::Refused(RefusedError::plain(
            "This server didn’t list any models. Load one, or type its name.",
        )));
    }

    ids.sort_by_cached_key(|id| !likely_sighted(id));

    if deferred {
        let models = ids
            .into_iter()
            .take(MAX_LISTED_MODELS)
            .map(|id| InspectedModel {
                id,
                sees: None,
                named: false,
                busy: false,
            })
            .collect();
        return Ok(ServerInspection {
            root,
            open,
            deferred,
            models,
        });
    }

    let probe_count = ids.len().min(MAX_HOSTED_VISION_PROBES);
    let mut models = Vec::with_capacity(ids.len().min(MAX_LISTED_MODELS));
    let mut refused: Vec<ConnectionError> = Vec::new();
    let mut id_iter = ids.into_iter();

    for id in id_iter.by_ref().take(probe_count) {
        let model = match look(transport, &root, &id, key).await {
            Ok(sees) => InspectedModel {
                id,
                sees: Some(sees),
                named: false,
                busy: false,
            },
            Err(ServerRequestFailure::Connection(ConnectionError::Busy(_))) => InspectedModel {
                id,
                sees: None,
                named: false,
                busy: true,
            },
            Err(ServerRequestFailure::Connection(err)) if err.is_refused() => {
                refused.push(err);
                InspectedModel {
                    id,
                    sees: Some(false),
                    named: false,
                    busy: false,
                }
            }
            Err(_) => InspectedModel {
                id,
                sees: Some(false),
                named: false,
                busy: false,
            },
        };
        models.push(model);
    }

    if refused.len() == probe_count && !refused.is_empty() {
        return Err(refused.remove(0));
    }

    for id in id_iter.take(MAX_LISTED_MODELS.saturating_sub(probe_count)) {
        models.push(InspectedModel {
            id,
            sees: None,
            named: false,
            busy: false,
        });
    }

    models.sort_by(|a, b| {
        let rank = |sees: Option<bool>| match sees {
            Some(true) => 2u8,
            None => 1u8,
            Some(false) => 0u8,
        };
        rank(b.sees)
            .cmp(&rank(a.sees))
            .then_with(|| a.id.cmp(&b.id))
    });

    Ok(ServerInspection {
        root,
        open,
        deferred: false,
        models,
    })
}

// ============================================================================
// Part 2: Sign-In / Start-at-Login Lifecycle Manager (`app/login.js`)
// ============================================================================

/// Errors produced by start-at-login configuration and `.desktop` entry handling.
#[derive(Debug, Error)]
pub enum LoginError {
    #[error("{0}")]
    Message(String),

    #[error(transparent)]
    Io(#[from] io::Error),
}

impl LoginError {
    fn msg(message: impl Into<String>) -> Self {
        Self::Message(message.into())
    }
}

/// Target operating system platform for start-at-login behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoginPlatform {
    Linux,
    Darwin,
    Win32,
    Other,
}

impl LoginPlatform {
    /// Returns the compile-time host platform.
    pub fn current() -> Self {
        if cfg!(target_os = "linux") {
            Self::Linux
        } else if cfg!(target_os = "macos") {
            Self::Darwin
        } else if cfg!(target_os = "windows") {
            Self::Win32
        } else {
            Self::Other
        }
    }
}

/// Quotes one `Exec=` argument according to the freedesktop Desktop Entry specification.
///
/// Rejects ASCII control characters (`0x00..=0x1f`), escapes `\`, `"`, `` ` ``, and `$`,
/// and doubles every `%`.
pub fn quote_desktop_exec_arg(value: &str) -> Result<String, LoginError> {
    if value.bytes().any(|b| b <= 0x1f) {
        return Err(LoginError::msg("Unsupported character in the login path."));
    }
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '\\' | '"' | '`' | '$' => {
                out.push('\\');
                out.push(ch);
            }
            '%' => out.push_str("%%"),
            _ => out.push(ch),
        }
    }
    out.push('"');
    Ok(out)
}

/// Escapes backslashes for a freedesktop desktop entry string value before `Exec` unquoting.
pub fn escape_desktop_entry_value(value: &str) -> String {
    value.replace('\\', "\\\\")
}

/// Resolves a POSIX path without prepending Windows drive letters.
pub fn resolve_posix_path(path: &str, posix_cwd: &str) -> String {
    let mut stack: Vec<&str> = Vec::new();
    let segments = if path.starts_with('/') {
        "".split('/').chain(path.split('/'))
    } else {
        posix_cwd.split('/').chain(path.split('/'))
    };
    for segment in segments {
        match segment {
            "" | "." => {}
            ".." => {
                stack.pop();
            }
            other => stack.push(other),
        }
    }

    if stack.is_empty() {
        return "/".to_string();
    }
    let total_len: usize = stack.iter().map(|s| s.len() + 1).sum();
    let mut out = String::with_capacity(total_len);
    for seg in stack {
        out.push('/');
        out.push_str(seg);
    }
    out
}

/// Builds the unescaped `Exec` command string for a Linux autostart entry.
pub fn build_desktop_command(
    exec_path: &str,
    default_app: bool,
    argv: &[String],
    appimage: Option<&str>,
    posix_cwd: &str,
) -> Result<String, LoginError> {
    let primary = appimage.filter(|s| !s.is_empty()).unwrap_or(exec_path);
    let mut out = quote_desktop_exec_arg(primary)?;
    if default_app && let Some(arg1) = argv.get(1).filter(|s| !s.is_empty()) {
        let resolved = resolve_posix_path(arg1, posix_cwd);
        let quoted_arg = quote_desktop_exec_arg(&resolved)?;
        out.push(' ');
        out.push_str(&quoted_arg);
    }
    out.push(' ');
    out.push_str(LOGIN_FLAG);
    Ok(out)
}

/// Extracts the target executable path from a managed `Exec=...` line, or `None` if modified.
pub fn parse_managed_exec_program(line: &str) -> Option<String> {
    let raw = line.strip_prefix("Exec=")?;
    let unescaped_entry = raw.replace("\\\\", "\\");
    let quoted = unescaped_entry
        .strip_suffix(LOGIN_FLAG)?
        .strip_suffix(' ')?;
    let inner = quoted.strip_prefix('"')?.strip_suffix('"')?;

    let mut result = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            let escaped = chars.next()?;
            result.push(escaped);
        } else if ch == '"' {
            return None;
        } else {
            result.push(ch);
        }
    }
    Some(result.replace("%%", "%"))
}

/// Returns `true` if a `.desktop` entry is disabled via `Hidden` or `X-GNOME-Autostart-enabled`.
pub fn is_desktop_entry_disabled(text: &str) -> bool {
    text.split('\n').any(|line| {
        let mut parts = line.splitn(2, '=');
        let key = parts.next().unwrap_or_default().trim();
        let value = parts.next().unwrap_or_default().trim();
        (key == "Hidden" && (value.eq_ignore_ascii_case("true") || value == "1"))
            || (key == "X-GNOME-Autostart-enabled"
                && (value.eq_ignore_ascii_case("false") || value == "0"))
    })
}

/// Returns `true` if a `.desktop` entry carries the OpenSky managed marker line.
pub fn is_desktop_entry_owned(text: &str) -> bool {
    text.split('\n')
        .any(|line| line.trim() == MANAGED_DESKTOP_MARKER)
}

/// Query parameters passed to OS login-item APIs (used on Windows to match Run entries).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoginItemQuery {
    pub path: String,
    pub args: Vec<String>,
}

/// Snapshot of OS login-item settings returned by a native macOS/Windows backend.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoginItemSettings {
    pub open_at_login: bool,
    pub was_opened_at_login: bool,
    pub executable_will_launch_at_login: Option<bool>,
}

/// Non-throwing status summary for UI settings pages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoginStatus {
    pub available: bool,
    pub enabled: bool,
    pub error: String,
}

/// Inspection state of an existing Linux `.desktop` autostart file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DesktopEntryState {
    pub foreign: bool,
    pub disabled: bool,
}

/// Pluggable OS integration backend for macOS/Windows login items and packaging state.
pub trait NativeLoginBackend: Send + Sync {
    fn is_packaged(&self) -> bool;
    fn get_login_item_settings(
        &self,
        query: Option<&LoginItemQuery>,
    ) -> Result<LoginItemSettings, LoginError>;
    fn set_login_item_settings(
        &self,
        open_at_login: bool,
        query: Option<&LoginItemQuery>,
    ) -> Result<(), LoginError>;
}

/// Default no-op backend representing an unpackaged or headless environment.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopLoginBackend {
    pub packaged: bool,
}

impl NativeLoginBackend for NoopLoginBackend {
    fn is_packaged(&self) -> bool {
        self.packaged
    }

    fn get_login_item_settings(
        &self,
        _query: Option<&LoginItemQuery>,
    ) -> Result<LoginItemSettings, LoginError> {
        Ok(LoginItemSettings::default())
    }

    fn set_login_item_settings(
        &self,
        _open_at_login: bool,
        _query: Option<&LoginItemQuery>,
    ) -> Result<(), LoginError> {
        Ok(())
    }
}

/// Configuration for [`LoginManager`].
#[derive(Debug, Clone)]
pub struct LoginConfig {
    pub platform: LoginPlatform,
    pub exec_path: String,
    pub argv: Vec<String>,
    pub default_app: bool,
    pub home: PathBuf,
    pub xdg_config_home: Option<PathBuf>,
    pub appimage: Option<String>,
    pub posix_cwd: String,
}

impl LoginConfig {
    /// Creates a configuration from explicit paths with sensible defaults.
    pub fn new(
        platform: LoginPlatform,
        exec_path: impl Into<String>,
        home: impl Into<PathBuf>,
    ) -> Self {
        Self {
            platform,
            exec_path: exec_path.into(),
            argv: Vec::new(),
            default_app: false,
            home: home.into(),
            xdg_config_home: None,
            appimage: None,
            posix_cwd: "/".to_string(),
        }
    }
}

/// Manages start-at-login state across Linux (`.desktop` autostart), macOS, and Windows.
#[derive(Debug, Clone)]
pub struct LoginManager<B: NativeLoginBackend = NoopLoginBackend> {
    config: LoginConfig,
    backend: B,
    file: PathBuf,
}

impl<B: NativeLoginBackend> LoginManager<B> {
    /// Constructs a new `LoginManager`, computing the Linux XDG autostart file path.
    pub fn new(config: LoginConfig, backend: B) -> Self {
        let config_dir = match &config.xdg_config_home {
            Some(dir) if dir.is_absolute() => dir.clone(),
            _ => config.home.join(".config"),
        };
        let file = config_dir.join("autostart").join("opensky.desktop");
        Self {
            config,
            backend,
            file,
        }
    }

    /// Returns the path of the Linux XDG autostart `.desktop` file.
    pub fn autostart_file(&self) -> &Path {
        &self.file
    }

    /// Returns `true` if start-at-login is supported in this platform/packaging configuration.
    pub fn available(&self) -> bool {
        if self.config.platform == LoginPlatform::Linux {
            return true;
        }
        matches!(
            self.config.platform,
            LoginPlatform::Darwin | LoginPlatform::Win32
        ) && self.backend.is_packaged()
    }

    /// Returns `true` if the current process was launched at OS login.
    pub fn launched_at_login(&self) -> bool {
        if self.config.argv.iter().any(|arg| arg == LOGIN_FLAG) {
            return true;
        }
        if self.config.platform != LoginPlatform::Darwin || !self.available() {
            return false;
        }
        self.backend
            .get_login_item_settings(None)
            .map(|settings| settings.was_opened_at_login)
            .unwrap_or(false)
    }

    /// Returns the Windows Run-entry query pair, or `None` on non-Windows platforms.
    pub fn settings_query(&self) -> Option<LoginItemQuery> {
        if self.config.platform == LoginPlatform::Win32 {
            Some(LoginItemQuery {
                path: self.config.exec_path.clone(),
                args: vec![LOGIN_FLAG.to_string()],
            })
        } else {
            None
        }
    }

    fn read_entry_with_text(
        &self,
    ) -> Result<Option<(DesktopEntryState, Option<String>)>, LoginError> {
        let meta = match fs::symlink_metadata(&self.file) {
            Ok(meta) => meta,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(LoginError::Io(err)),
        };
        if !meta.is_file() || meta.file_type().is_symlink() {
            return Ok(Some((
                DesktopEntryState {
                    foreign: true,
                    disabled: false,
                },
                None,
            )));
        }
        let text = fs::read_to_string(&self.file)?;
        let state = DesktopEntryState {
            foreign: !is_desktop_entry_owned(&text),
            disabled: is_desktop_entry_disabled(&text),
        };
        Ok(Some((state, Some(text))))
    }

    /// Inspects the Linux autostart `.desktop` file without following symlinks.
    pub fn entry(&self) -> Result<Option<DesktopEntryState>, LoginError> {
        Ok(self.read_entry_with_text()?.map(|(state, _)| state))
    }

    /// Renders the `Exec=...` line for the Linux `.desktop` entry.
    pub fn exec_line(&self, appimage_override: Option<&str>) -> Result<String, LoginError> {
        let appimage = appimage_override.or(self.config.appimage.as_deref());
        let cmd = build_desktop_command(
            &self.config.exec_path,
            self.config.default_app,
            &self.config.argv,
            appimage,
            &self.config.posix_cwd,
        )?;
        Ok(format!("Exec={}", escape_desktop_entry_value(&cmd)))
    }

    /// Repairs a managed Linux autostart entry if its AppImage target was replaced by an update.
    ///
    /// Never fails; errors are swallowed so application startup can continue cleanly.
    pub fn repair(&self, appimage_override: Option<&str>) {
        if self.config.platform != LoginPlatform::Linux || !self.backend.is_packaged() {
            return;
        }
        let Ok(Some((entry, Some(text)))) = self.read_entry_with_text() else {
            return;
        };
        if entry.foreign || entry.disabled {
            return;
        }
        let Some(line) = text.split('\n').find(|l| l.starts_with("Exec=")) else {
            return;
        };
        let Some(target_file) = parse_managed_exec_program(line) else {
            return;
        };
        if Path::new(&target_file).exists() {
            return;
        }
        let Ok(new_exec) = self.exec_line(appimage_override) else {
            return;
        };
        let updated = text.replacen(line, &new_exec, 1);
        let _ = fs::write(&self.file, updated);
    }

    /// Returns `true` if start-at-login is currently enabled and active.
    pub fn enabled(&self) -> Result<bool, LoginError> {
        if !self.available() {
            return Ok(false);
        }
        if self.config.platform == LoginPlatform::Linux {
            let entry = self.entry()?;
            return Ok(matches!(
                entry,
                Some(DesktopEntryState {
                    foreign: false,
                    disabled: false,
                })
            ));
        }
        let query = self.settings_query();
        let settings = self.backend.get_login_item_settings(query.as_ref())?;
        Ok(settings.open_at_login && settings.executable_will_launch_at_login != Some(false))
    }

    /// Returns a non-throwing status snapshot suitable for rendering settings UI.
    pub fn status(&self) -> LoginStatus {
        let available = self.available();
        if !available {
            return LoginStatus {
                available,
                enabled: false,
                error: String::new(),
            };
        }
        match self.enabled() {
            Ok(enabled) => LoginStatus {
                available,
                enabled,
                error: String::new(),
            },
            Err(err) => LoginStatus {
                available,
                enabled: false,
                error: format!(
                    "Could not read {} ({}). Fix or move that path to use start at login.",
                    self.file.display(),
                    err
                ),
            },
        }
    }

    /// Enables or disables start-at-login and verifies that the change took effect.
    pub fn set_enabled(&self, enabled: bool) -> Result<(), LoginError> {
        if !self.available() {
            return Err(LoginError::msg(LOGIN_UNAVAILABLE_MESSAGE));
        }

        if self.config.platform == LoginPlatform::Linux {
            let entry = self.entry()?;
            if enabled && entry.is_some_and(|e| e.foreign) {
                return Err(LoginError::msg(format!(
                    "An autostart entry Opensky did not create is in the way. Move or remove {} to use this setting.",
                    self.file.display()
                )));
            }
            if enabled {
                if let Some(parent) = self.file.parent() {
                    fs::create_dir_all(parent)?;
                }
                let exec = self.exec_line(None)?;
                let content = [
                    "[Desktop Entry]",
                    "Type=Application",
                    "Name=Opensky",
                    "Comment=Control your desktop by voice or text",
                    &exec,
                    "Icon=opensky",
                    "Terminal=false",
                    "X-GNOME-Autostart-enabled=true",
                    MANAGED_DESKTOP_MARKER,
                    "",
                ]
                .join("\n");
                fs::write(&self.file, content)?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = fs::set_permissions(&self.file, fs::Permissions::from_mode(0o644));
                }
            } else if entry.is_some_and(|e| !e.foreign) {
                fs::remove_file(&self.file)?;
            }
        } else {
            let query = self.settings_query();
            self.backend
                .set_login_item_settings(enabled, query.as_ref())?;
        }

        if self.enabled()? != enabled {
            return Err(LoginError::msg(if enabled {
                "Opensky could not enable start at login."
            } else {
                "Opensky could not disable start at login."
            }));
        }
        Ok(())
    }
}

// ============================================================================
// Part 3: Provider Connection State Machine
// ============================================================================

/// Lifecycle state of an active provider connection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ConnectionState {
    #[default]
    Disconnected,
    Verifying {
        connection_id: String,
        service: String,
        model: String,
    },
    Connected {
        connection_id: String,
        service: String,
        model: String,
        endpoint: Option<String>,
        open_http: bool,
    },
    Failed {
        connection_id: String,
        service: String,
        reason: String,
    },
}

/// Tracks provider connection transitions and exposes atomic verify-then-replace operations.
#[derive(Debug, Clone, Default)]
pub struct ConnectionLifecycle {
    state: ConnectionState,
}

impl ConnectionLifecycle {
    /// Creates a new lifecycle manager in the `Disconnected` state.
    pub fn new() -> Self {
        Self {
            state: ConnectionState::Disconnected,
        }
    }

    /// Returns the current connection state.
    pub fn state(&self) -> &ConnectionState {
        &self.state
    }

    /// Resets the connection back to `Disconnected`.
    pub fn disconnect(&mut self) {
        self.state = ConnectionState::Disconnected;
    }

    /// Verifies an API key before replacing the active connection state.
    ///
    /// If verification fails, records `Failed` and returns the error.
    pub async fn connect_with_key<T: HttpTransport>(
        &mut self,
        transport: &T,
        connection_id: &str,
        model: &str,
        key: &str,
    ) -> Result<&ConnectionState, ConnectionError> {
        let service = service_name(connection_id).to_string();
        self.state = ConnectionState::Verifying {
            connection_id: connection_id.to_string(),
            service: service.clone(),
            model: model.to_string(),
        };
        match check_key(transport, connection_id, model, key).await {
            Ok(()) => {
                self.state = ConnectionState::Connected {
                    connection_id: connection_id.to_string(),
                    service,
                    model: model.to_string(),
                    endpoint: None,
                    open_http: false,
                };
                Ok(&self.state)
            }
            Err(err) => {
                self.state = ConnectionState::Failed {
                    connection_id: connection_id.to_string(),
                    service,
                    reason: err.to_string(),
                };
                Err(err)
            }
        }
    }

    /// Inspects a custom gateway server and promotes the top discovered model to `Connected`.
    pub async fn connect_custom_server<T: HttpTransport>(
        &mut self,
        transport: &T,
        address: &str,
        key: Option<&str>,
        model_name: Option<&str>,
    ) -> Result<ServerInspection, ConnectionError> {
        let service = service_name("custom").to_string();
        self.state = ConnectionState::Verifying {
            connection_id: "custom".to_string(),
            service: service.clone(),
            model: model_name.unwrap_or_default().to_string(),
        };
        match inspect_server(transport, address, key, model_name).await {
            Ok(inspection) => {
                let selected_model = inspection
                    .models
                    .first()
                    .map(|m| m.id.clone())
                    .unwrap_or_default();
                self.state = ConnectionState::Connected {
                    connection_id: "custom".to_string(),
                    service,
                    model: selected_model,
                    endpoint: Some(inspection.root.clone()),
                    open_http: inspection.open,
                };
                Ok(inspection)
            }
            Err(err) => {
                self.state = ConnectionState::Failed {
                    connection_id: "custom".to_string(),
                    service,
                    reason: err.to_string(),
                };
                Err(err)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "skystrike_os_connections_{prefix}_{}_{n}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    type MockHandler =
        Box<dyn Fn(&HttpRequest) -> Result<HttpResponse, TransportError> + Send + Sync>;

    struct MockTransport {
        requests: Mutex<Vec<HttpRequest>>,
        responses: Mutex<VecDeque<Result<HttpResponse, TransportError>>>,
        handler: Option<MockHandler>,
    }

    impl MockTransport {
        fn queued(responses: Vec<Result<HttpResponse, TransportError>>) -> Self {
            Self {
                requests: Mutex::new(Vec::new()),
                responses: Mutex::new(responses.into()),
                handler: None,
            }
        }

        fn with_handler<F>(f: F) -> Self
        where
            F: Fn(&HttpRequest) -> Result<HttpResponse, TransportError> + Send + Sync + 'static,
        {
            Self {
                requests: Mutex::new(Vec::new()),
                responses: Mutex::new(VecDeque::new()),
                handler: Some(Box::new(f)),
            }
        }

        fn recorded(&self) -> Vec<HttpRequest> {
            self.requests.lock().expect("lock requests").clone()
        }
    }

    impl HttpTransport for MockTransport {
        fn send(&self, request: HttpRequest) -> TransportFuture<'_> {
            self.requests
                .lock()
                .expect("lock requests")
                .push(request.clone());
            let result = if let Some(handler) = &self.handler {
                handler(&request)
            } else {
                self.responses
                    .lock()
                    .expect("lock responses")
                    .pop_front()
                    .unwrap_or_else(|| Err(TransportError::network("unexpected request")))
            };
            Box::pin(async move { result })
        }
    }

    fn json_response(status: u16, value: Value) -> Result<HttpResponse, TransportError> {
        Ok(HttpResponse {
            status,
            body: value.to_string().into_bytes(),
        })
    }

    fn ok_chat(content: &str, finish_reason: &str) -> Result<HttpResponse, TransportError> {
        json_response(
            200,
            json!({
                "choices": [{
                    "index": 0,
                    "finish_reason": finish_reason,
                    "message": {
                        "role": "assistant",
                        "content": content
                    }
                }]
            }),
        )
    }

    #[test]
    fn url_normalization_and_host_classification() {
        assert!(is_loopback("localhost"));
        assert!(is_loopback("127.0.0.1"));
        assert!(is_loopback("[::1]"));
        assert!(!is_loopback("example.com"));

        assert!(is_private_host("10.0.0.5"));
        assert!(is_private_host("172.16.0.1"));
        assert!(is_private_host("172.31.255.254"));
        assert!(!is_private_host("172.15.0.1"));
        assert!(!is_private_host("172.32.0.1"));
        assert!(is_private_host("192.168.1.42"));
        assert!(is_private_host("[fd12::1]"));
        assert!(is_private_host("[fe80::1]"));
        assert!(!is_private_host("[fd::1]"));
        assert!(is_private_host("mac-mini.local"));
        assert!(!is_private_host("api.openai.com"));

        assert_eq!(
            normalize_base_url("https://gateway.example.com/v1/chat/completions/").unwrap(),
            "https://gateway.example.com/v1"
        );
        assert_eq!(
            normalize_base_url("http://127.0.0.1:11434/v1").unwrap(),
            "http://127.0.0.1:11434/v1"
        );
        assert_eq!(
            normalize_base_url("http://192.168.1.10:8080/v1").unwrap(),
            "http://192.168.1.10:8080/v1"
        );
        assert!(normalize_base_url("http://gateway.example.com/v1").is_err());
        assert!(normalize_base_url("https://user:pass@gateway.example.com/v1").is_err());
        assert!(normalize_base_url("https://gateway.example.com/v1?x=1").is_err());
        assert!(normalize_base_url("https://gateway.example.com/v1#frag").is_err());
        assert!(
            normalize_base_url("https://gateway.example.com/v1/chat/completions/chat/completions")
                .is_err()
        );

        assert_eq!(
            chat_completions_path("https://my-resource.openai.azure.com"),
            "/openai/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_path("https://gateway.example.com/v1"),
            "/chat/completions"
        );
        assert!(local_server("http://127.0.0.1:11434/v1"));
        assert!(local_server("http://studio.local:1234/v1"));
        assert!(!local_server("https://api.openai.com/v1"));
    }

    #[test]
    fn model_heuristics_and_vision_matching() {
        assert!(is_valid_model_id("gpt-6.1-terra"));
        assert!(!is_valid_model_id(""));
        assert!(!is_valid_model_id("bad\nmodel"));
        assert!(!is_valid_model_id(&"a".repeat(257)));

        assert!(likely_sighted("qwen3.5-vl"));
        assert!(likely_sighted("glm-4.5v"));
        assert!(likely_sighted("llama-4-scout"));
        assert!(likely_sighted("minicpm-v"));
        assert!(!likely_sighted("deepseek-r1"));

        assert!(unlikely_model("text-embedding-3-large"));
        assert!(unlikely_model("whisper-large-v3"));
        assert!(!unlikely_model("gpt-4o"));

        assert!(saw_red_then_blue("Red, blue."));
        assert!(saw_red_then_blue("Left is RED and right is BLUE"));
        assert!(!saw_red_then_blue("Blue red"));
        assert!(!saw_red_then_blue("reddish blue"));
        assert!(!saw_red_then_blue("red skyblue"));
    }

    #[tokio::test]
    async fn check_key_openai_gemini_and_error_mappings() {
        let transport = MockTransport::queued(vec![Ok(HttpResponse {
            status: 200,
            body: Vec::new(),
        })]);
        check_key(&transport, "openai", "gpt-6.1/terra", "sk-proj-test")
            .await
            .expect("openai key ok");
        let reqs = transport.recorded();
        assert_eq!(reqs.len(), 1);
        assert_eq!(
            reqs[0].url,
            "https://api.openai.com/v1/models/gpt-6.1%2Fterra"
        );
        assert!(reqs[0].headers.contains(&(
            "Authorization".to_string(),
            "Bearer sk-proj-test".to_string()
        )));

        // Gemini geo-restriction 400
        let geo_transport = MockTransport::queued(vec![json_response(
            400,
            json!({ "error": { "message": "User location is not supported for the API use." } }),
        )]);
        let err = check_key(&geo_transport, "gemini", "gemini-4-live", "AIzaTest")
            .await
            .expect_err("geo blocked");
        assert_eq!(err.to_string(), GEMINI_LOCATION_UNAVAILABLE);

        // Gemini invalid key 400 (non-location)
        let bad_gemini = MockTransport::queued(vec![json_response(
            400,
            json!({ "error": { "message": "API key not valid." } }),
        )]);
        let err = check_key(&bad_gemini, "google", "gemini-4-neon", "AIzaBad")
            .await
            .expect_err("invalid key");
        assert!(err.to_string().contains("Google didn’t accept this key."));

        // Untrusted certificate error
        let cert_transport = MockTransport::queued(vec![Err(TransportError::with_cert_code(
            "tls failed",
            "SELF_SIGNED_CERT_IN_CHAIN",
        ))]);
        let err = check_key(
            &cert_transport,
            "openrouter",
            "openai/gpt-6.1-terra",
            "sk-or-1",
        )
        .await
        .expect_err("cert refused");
        assert!(err.to_string().contains("OpenRouter server certificate"));

        // 404 model not allowed & 429 quota exceeded
        let not_found = MockTransport::queued(vec![Ok(HttpResponse {
            status: 404,
            body: Vec::new(),
        })]);
        let err = check_key(&not_found, "openai", "gpt-unknown", "sk-1")
            .await
            .expect_err("404");
        assert!(err.to_string().contains("can’t use that model"));

        let quota = MockTransport::queued(vec![Ok(HttpResponse {
            status: 429,
            body: Vec::new(),
        })]);
        let err = check_key(&quota, "deepseek", "deepseek-flash", "sk-ds")
            .await
            .expect_err("429");
        assert!(err.to_string().contains("out of credit or over its limit"));

        // TrustedRouter fallback POST
        let tr = MockTransport::queued(vec![Ok(HttpResponse {
            status: 200,
            body: Vec::new(),
        })]);
        check_key(
            &tr,
            "trustedrouter",
            "anthropic/claude-haiku-5.5",
            "sk-tr-v1-x",
        )
        .await
        .expect("trustedrouter ok");
        let tr_reqs = tr.recorded();
        assert_eq!(tr_reqs[0].method, HttpMethod::Post);
        assert_eq!(tr_reqs[0].url, TRUSTEDROUTER_CHAT_URL);
        assert!(
            tr_reqs[0]
                .body
                .as_deref()
                .unwrap()
                .contains("\"max_tokens\":1")
        );
    }

    #[tokio::test]
    async fn inspect_server_local_defers_and_hosted_probes_vision() {
        // Local LAN server: deferred=true, open=true (http on private IP)
        let local_transport = MockTransport::queued(vec![json_response(
            200,
            json!({
                "data": [
                    { "id": "text-embedding-3" },
                    { "id": "deepseek-r1" },
                    { "id": "qwen3.5-vl" },
                    { "id": " padded-id " },
                    { "id": "qwen3.5-vl" }
                ]
            }),
        )]);
        let local = inspect_server(&local_transport, "http://192.168.1.50:11434/v1", None, None)
            .await
            .expect("local inspect");
        assert!(local.deferred);
        assert!(local.open);
        assert_eq!(local.models.len(), 2);
        assert_eq!(local.models[0].id, "qwen3.5-vl");
        assert_eq!(local.models[0].sees, None);
        assert_eq!(local.models[1].id, "deepseek-r1");

        // Hosted server: probes vision, retries on 400 without max_tokens, retries on length
        let hosted_transport = MockTransport::with_handler(|req| {
            if req.url.ends_with("/models") {
                return json_response(
                    200,
                    json!({
                        "data": [
                            { "id": "vision-ok" },
                            { "id": "vision-retry-400" },
                            { "id": "vision-blind" },
                            { "id": "vision-busy" },
                            { "id": "unprobed-5th" }
                        ]
                    }),
                );
            }
            let body: Value = serde_json::from_str(req.body.as_deref().unwrap()).unwrap();
            let model = body["model"].as_str().unwrap();
            match model {
                "vision-ok" => {
                    if body.get("max_tokens").and_then(Value::as_u64) == Some(300) {
                        ok_chat("Thinking...", "length")
                    } else {
                        ok_chat("Red blue", "stop")
                    }
                }
                "vision-retry-400" => {
                    if body.get("max_tokens").is_some() {
                        Ok(HttpResponse {
                            status: 400,
                            body: Vec::new(),
                        })
                    } else {
                        ok_chat("red, blue", "stop")
                    }
                }
                "vision-blind" => ok_chat("I cannot see images.", "stop"),
                "vision-busy" => Ok(HttpResponse {
                    status: 429,
                    body: Vec::new(),
                }),
                _ => unreachable!("only first 4 models should be probed"),
            }
        });

        let hosted = inspect_server(
            &hosted_transport,
            "https://gateway.example.com/v1",
            Some("sk-test"),
            None,
        )
        .await
        .expect("hosted inspect");
        assert!(!hosted.deferred);
        assert!(!hosted.open);
        assert_eq!(hosted.models.len(), 5);
        // Sorted: sees=Some(true) first (alpha), then None (alpha), then Some(false)
        assert_eq!(hosted.models[0].id, "vision-ok");
        assert_eq!(hosted.models[0].sees, Some(true));
        assert_eq!(hosted.models[1].id, "vision-retry-400");
        assert_eq!(hosted.models[1].sees, Some(true));
        assert_eq!(hosted.models[2].id, "unprobed-5th");
        assert_eq!(hosted.models[2].sees, None);
        assert_eq!(hosted.models[3].id, "vision-busy");
        assert!(hosted.models[3].busy);
        assert_eq!(hosted.models[4].id, "vision-blind");
        assert_eq!(hosted.models[4].sees, Some(false));
    }

    #[tokio::test]
    async fn inspect_server_named_model_and_lifecycle() {
        let transport = MockTransport::queued(vec![ok_chat("Red on left, blue on right", "stop")]);
        let mut lifecycle = ConnectionLifecycle::new();
        let res = lifecycle
            .connect_custom_server(
                &transport,
                "https://my-az.openai.azure.com",
                Some("az-key"),
                Some("  my-deployment  "),
            )
            .await
            .expect("named model ok");

        assert_eq!(res.models.len(), 1);
        assert_eq!(res.models[0].id, "my-deployment");
        assert_eq!(res.models[0].sees, Some(true));
        assert!(res.models[0].named);
        assert_eq!(
            transport.recorded()[0].url,
            "https://my-az.openai.azure.com/openai/v1/chat/completions"
        );
        assert!(matches!(
            lifecycle.state(),
            ConnectionState::Connected {
                connection_id,
                model,
                ..
            } if connection_id == "custom" && model == "my-deployment"
        ));
    }

    #[test]
    fn desktop_entry_quoting_parsing_and_linux_lifecycle() {
        let quoted = quote_desktop_exec_arg(r#"/opt/My "App" $100%/bin\run"#).unwrap();
        assert_eq!(quoted, r#""/opt/My \"App\" \$100%%/bin\\run""#);
        assert!(quote_desktop_exec_arg("/opt/bad\npath").is_err());

        let cmd = build_desktop_command(
            "/usr/bin/opensky",
            true,
            &["opensky".to_string(), "app/main.js".to_string()],
            None,
            "/home/user/project",
        )
        .unwrap();
        assert_eq!(
            cmd,
            "\"/usr/bin/opensky\" \"/home/user/project/app/main.js\" --login"
        );

        let exec = format!(
            "Exec={}",
            escape_desktop_entry_value(&format!("{quoted} --login"))
        );
        assert_eq!(
            parse_managed_exec_program(&exec).as_deref(),
            Some(r#"/opt/My "App" $100%/bin\run"#)
        );

        let dir = TempDir::new("linux_login");
        let appimage_old = dir.path.join("Opensky-0.1.AppImage");
        let appimage_new = dir.path.join("Opensky-0.2.AppImage");
        fs::write(&appimage_new, b"binary").unwrap();

        let mut cfg = LoginConfig::new(LoginPlatform::Linux, "/usr/bin/opensky", &dir.path);
        cfg.appimage = Some(appimage_old.to_string_lossy().into_owned());
        let manager = LoginManager::new(cfg, NoopLoginBackend { packaged: true });

        assert!(manager.available());
        assert!(!manager.enabled().unwrap());
        manager.set_enabled(true).expect("enable linux autostart");
        assert!(manager.enabled().unwrap());
        assert!(manager.status().enabled);

        // Repair replaces missing old AppImage path with the new AppImage path
        manager.repair(Some(&appimage_new.to_string_lossy()));
        let content = fs::read_to_string(manager.autostart_file()).unwrap();
        assert!(content.contains("Opensky-0.2.AppImage"));
        assert!(is_desktop_entry_owned(&content));
        assert!(!is_desktop_entry_disabled(&content));

        manager.set_enabled(false).expect("disable linux autostart");
        assert!(!manager.enabled().unwrap());
        assert!(!manager.autostart_file().exists());

        // Foreign entry must never be overwritten or deleted
        fs::create_dir_all(manager.autostart_file().parent().unwrap()).unwrap();
        fs::write(
            manager.autostart_file(),
            "[Desktop Entry]\nType=Application\nExec=/custom/bin\n",
        )
        .unwrap();
        assert!(!manager.enabled().unwrap());
        assert!(manager.set_enabled(true).is_err());
        manager.set_enabled(false).expect("no-op on foreign entry");
        assert!(manager.autostart_file().exists());
    }

    struct MockNativeBackend {
        packaged: bool,
        state: Mutex<LoginItemSettings>,
        last_query: Mutex<Option<LoginItemQuery>>,
    }

    impl NativeLoginBackend for MockNativeBackend {
        fn is_packaged(&self) -> bool {
            self.packaged
        }

        fn get_login_item_settings(
            &self,
            query: Option<&LoginItemQuery>,
        ) -> Result<LoginItemSettings, LoginError> {
            *self.last_query.lock().unwrap() = query.cloned();
            Ok(self.state.lock().unwrap().clone())
        }

        fn set_login_item_settings(
            &self,
            open_at_login: bool,
            query: Option<&LoginItemQuery>,
        ) -> Result<(), LoginError> {
            *self.last_query.lock().unwrap() = query.cloned();
            self.state.lock().unwrap().open_at_login = open_at_login;
            Ok(())
        }
    }

    #[test]
    fn windows_and_macos_login_lifecycle() {
        let dir = TempDir::new("win_login");
        let backend = MockNativeBackend {
            packaged: true,
            state: Mutex::new(LoginItemSettings {
                open_at_login: false,
                was_opened_at_login: false,
                executable_will_launch_at_login: Some(true),
            }),
            last_query: Mutex::new(None),
        };
        let mut cfg = LoginConfig::new(
            LoginPlatform::Win32,
            r"C:\Program Files\SkyStrike\skystrike.exe",
            &dir.path,
        );
        cfg.argv = vec!["skystrike.exe".to_string(), LOGIN_FLAG.to_string()];
        let win = LoginManager::new(cfg, backend);

        assert!(win.available());
        assert!(win.launched_at_login());
        win.set_enabled(true).expect("enable windows login");
        assert!(win.enabled().unwrap());
        let query = win.settings_query().unwrap();
        assert_eq!(query.args, vec![LOGIN_FLAG.to_string()]);

        // Unpackaged macOS is unavailable
        let mac_cfg = LoginConfig::new(LoginPlatform::Darwin, "/Applications/SkyStrike", &dir.path);
        let mac = LoginManager::new(mac_cfg, NoopLoginBackend { packaged: false });
        assert!(!mac.available());
        assert!(!mac.launched_at_login());
        assert_eq!(
            mac.set_enabled(true).unwrap_err().to_string(),
            LOGIN_UNAVAILABLE_MESSAGE
        );
    }
}
