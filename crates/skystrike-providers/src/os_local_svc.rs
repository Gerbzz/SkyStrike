//! Loopback-only local service discovery, health probing, model verification, and
//! local Whisper speech transcription.
//!
//! Pure-Rust port of OpenSky's `app/local-services.js`:
//! - Only the TCP port of a local endpoint (`http://127.0.0.1:<port>`) is configurable.
//! - Local requests never follow redirects, send API credentials, use proxies, or
//!   route through a hosted fallback.
//! - Supports `studio`, `whisper`, `minicpm`, and `ollama` service probes, packaged
//!   Whisper lifecycle integration, batched vision-model recommendation (`local_setup`),
//!   and multipart `/inference` transcription with language-weighted auto-detection.

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD as BASE64_STANDARD, STANDARD_NO_PAD};
use futures_util::future::BoxFuture;
use reqwest::header::CONTENT_TYPE;
use reqwest::multipart::{Form, Part};
use reqwest::redirect::Policy;
use reqwest::{Client, Method};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::sync::Notify;
use tokio::time::{Instant, timeout};

use crate::ProviderError;

/// Default loopback TCP port for MonstarX Studio.
pub const DEFAULT_STUDIO_PORT: u16 = 8080;

/// Default loopback TCP port for local `whisper-server`.
pub const DEFAULT_WHISPER_PORT: u16 = 8178;

/// Default loopback TCP port for the local MiniCPM server.
pub const DEFAULT_MINICPM_PORT: u16 = 9060;

/// Default loopback TCP port for Ollama.
pub const DEFAULT_OLLAMA_PORT: u16 = 11434;

/// Default timeout applied to metadata and health probes (3 seconds).
pub const PROBE_TIMEOUT: Duration = Duration::from_millis(3_000);

/// Timeout budget per 30-second segment of audio sent to Whisper (30 seconds).
pub const WHISPER_TIMEOUT: Duration = Duration::from_millis(30_000);

/// Maximum number of Ollama models verified concurrently per batch in [`LocalServices::local_setup`].
pub const LOCAL_SETUP_BATCH_SIZE: usize = 4;

/// Preferred Ollama vision models checked ahead of other installed tags.
pub const PREFERRED_OLLAMA_MODELS: &[&str] = &["qwen3-vl:2b-instruct", "qwen3-vl:4b-instruct"];

/// Default template used when `whisper-server` does not report ready.
pub const DEFAULT_WHISPER_UNAVAILABLE_TEXT: &str =
    "The service at {url} did not report ready. Check the whisper-server port and model.";

const WHISPER_MISSING_TEXT: &str =
    "Part of Opensky’s voice is missing. Install Opensky again to use it. You can still type.";
const WHISPER_START_FAILED_TEXT: &str =
    "Voice couldn’t start. Try again, or reopen Opensky. You can still type.";
const WHISPER_TIMEOUT_PROBE_TEXT: &str =
    "whisper-server at {url} timed out. Wait for the model to load, then refresh.";
const WHISPER_UNREACHABLE_TEXT: &str =
    "Cannot reach whisper-server at {url}. Start it on this computer. You can still type.";
const WHISPER_TRANSCRIBE_TIMEOUT_TEXT: &str = "Local Whisper took more than {seconds} seconds. Try a shorter command or a smaller Whisper model.";
const STUDIO_NO_VISION_TEXT: &str =
    "This Studio model can’t see the screen. For Qwen4, choose 10 GB Memory Saver or turn it off.";

/// Noun-only Whisper vocabulary hints for scripts prone to homophones or romanization.
/// Words of one language pull a clip toward it, so they are only sent with that language.
pub const WHISPER_VOCABULARY: &[(&str, &str)] = &[
    (
        "en",
        "Chrome, Gmail, Google Docs, Excel, Slack, YouTube, Spotify, browser, tab, window, folder, desktop, spreadsheet, document, calendar, settings, button, workflow.",
    ),
    (
        "ar",
        "الحاسوب، الآلة الحاسبة، المتصفح، البريد، الإعدادات، التقويم.",
    ),
    ("hi", "डेस्कटॉप, कैलकुलेटर, ब्राउज़र, ईमेल, सेटिंग्स, कैलेंडर।"),
    (
        "ja",
        "デスクトップ、電卓、ブラウザ、メール、設定、カレンダー。",
    ),
    ("ko", "데스크톱, 계산기, 브라우저, 메일, 설정, 달력."),
];

/// Closed list of language tokens supported by the bundled Whisper vocabulary.
const WHISPER_CODES: &[&str] = &[
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs", "cy", "da",
    "de", "el", "en", "es", "et", "eu", "fa", "fi", "fr", "gl", "gu", "ha", "haw", "he", "hi",
    "hr", "ht", "hu", "hy", "id", "is", "it", "ja", "jw", "ka", "kk", "km", "kn", "ko", "la", "lb",
    "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "nn",
    "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru", "sa", "sd", "si", "sk", "sl", "sn", "so", "sq",
    "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur", "uz", "vi",
    "yi", "yo", "zh", "fo",
];

/// Languages supported by text/native-audio models even when Whisper lacks a token.
const OTHER_LANGUAGE_CODES: &[&str] = &[
    "ab", "ace", "ak", "ast", "awa", "az-Arab", "bal", "ban", "bem", "bho", "bm", "brx", "ckb",
    "co", "cv", "doi", "dyo", "dv", "dz", "ee", "eo", "ff", "fil", "fon", "fy", "ga", "gd", "gom",
    "gsw", "hil", "hmn", "ig", "ilo", "jv", "kab", "kam", "kg", "ki", "kok", "kr", "ks", "ku",
    "ky", "lg", "lu", "lua", "luo", "mai", "mni", "mos", "nd", "nds", "new", "nso", "ny", "om",
    "or", "os", "pcm", "raj", "rn", "rw", "sat", "sc", "scn", "se", "sg", "ss", "st", "syr", "ti",
    "tn", "ts", "ug", "ve", "wal", "wo", "xh", "yue", "za", "zgh", "zu", "zh-Hans", "zh-Hant",
    "pt-BR", "pt-PT", "sr-Latn", "pa-Arab", "nb",
];

/// Shortcut key aliases matching `opensky/app/commands.js` for the literal-period check.
const SHORTCUT_KEY_ALIASES: &[(&str, &str)] = &[
    ("control", "ctrl"),
    ("ctl", "ctrl"),
    ("cmd", "primary"),
    ("command", "primary"),
    ("win", "meta"),
    ("windows", "meta"),
    ("super", "meta"),
    ("os", "meta"),
    ("gui", "meta"),
    ("option", "alt"),
    ("opt", "alt"),
    ("return", "enter"),
    ("cr", "enter"),
    ("esc", "escape"),
    ("del", "delete"),
    ("bs", "backspace"),
    ("spacebar", "space"),
    ("space bar", "space"),
    ("period", "."),
    ("dot", "."),
];

/// Supported loopback local services.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LocalService {
    Studio,
    Whisper,
    Minicpm,
    Ollama,
}

impl LocalService {
    /// Canonical lowercase name matching OpenSky's service keys.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Studio => "studio",
            Self::Whisper => "whisper",
            Self::Minicpm => "minicpm",
            Self::Ollama => "ollama",
        }
    }

    /// Default loopback TCP port for this service.
    pub const fn default_port(self) -> u16 {
        match self {
            Self::Studio => DEFAULT_STUDIO_PORT,
            Self::Whisper => DEFAULT_WHISPER_PORT,
            Self::Minicpm => DEFAULT_MINICPM_PORT,
            Self::Ollama => DEFAULT_OLLAMA_PORT,
        }
    }

    /// Environment variable name that overrides this service's TCP port.
    pub const fn env_port_var(self) -> &'static str {
        match self {
            Self::Studio => "OPENSKY_STUDIO_PORT",
            Self::Whisper => "OPENSKY_WHISPER_PORT",
            Self::Minicpm => "OPENSKY_MINICPM_PORT",
            Self::Ollama => "OPENSKY_OLLAMA_PORT",
        }
    }

    /// Whether this service is valid for [`LocalServices::discover`].
    pub const fn is_discoverable_provider(self) -> bool {
        matches!(self, Self::Ollama | Self::Studio | Self::Minicpm)
    }
}

impl fmt::Display for LocalService {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LocalService {
    type Err = LocalServiceError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "studio" => Ok(Self::Studio),
            "whisper" => Ok(Self::Whisper),
            "minicpm" => Ok(Self::Minicpm),
            "ollama" => Ok(Self::Ollama),
            _ => Err(LocalServiceError::UnknownService),
        }
    }
}

/// Structured error returned when local Whisper is unavailable or fails to start.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct WhisperUnavailableError {
    /// Uninterpolated English message template (e.g., containing `{url}`).
    pub text: String,
    /// Rendered English message with `{url}` substituted.
    pub message: String,
}

impl WhisperUnavailableError {
    /// Creates a new error rendering `{url}` against `whisper_url`.
    pub fn new(text: impl Into<String>, whisper_url: &str) -> Self {
        let text = text.into();
        let message = translate_en(&text, &[("url", whisper_url)]);
        Self { text, message }
    }

    /// Creates an error with [`DEFAULT_WHISPER_UNAVAILABLE_TEXT`].
    pub fn default_for(whisper_url: &str) -> Self {
        Self::new(DEFAULT_WHISPER_UNAVAILABLE_TEXT, whisper_url)
    }
}

/// Errors produced by local service probing, discovery, verification, and transcription.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LocalServiceError {
    #[error("Unknown local service.")]
    UnknownService,
    #[error("Unknown local provider.")]
    UnknownProvider,
    #[error("Invalid local port for {service}.")]
    InvalidPort { service: String },
    #[error("{0}")]
    WhisperUnavailable(#[from] WhisperUnavailableError),
    #[error("{service} returned {status}")]
    HttpStatus { service: String, status: u16 },
    #[error("{message}")]
    Timeout { message: String },
    #[error("local service request aborted")]
    Aborted,
    #[error("invalid JSON response: {0}")]
    InvalidJson(String),
    #[error("local service connection failed: {0}")]
    ConnectFailed(String),
    #[error("{0}")]
    Transport(String),
    #[error("{0}")]
    Message(String),
}

impl LocalServiceError {
    /// Returns `true` when this error represents a local request timeout.
    pub fn is_timeout(&self) -> bool {
        matches!(self, Self::Timeout { .. })
    }
}

impl From<LocalServiceError> for ProviderError {
    fn from(err: LocalServiceError) -> Self {
        match err {
            LocalServiceError::UnknownService
            | LocalServiceError::UnknownProvider
            | LocalServiceError::InvalidPort { .. } => ProviderError::Config(err.to_string()),
            other => ProviderError::Transport(other.to_string()),
        }
    }
}

/// Cooperative cancellation token mirroring JavaScript `AbortSignal`.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    aborted: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl CancelToken {
    /// Creates an uncancelled token.
    pub fn new() -> Self {
        Self::default()
    }

    /// Cancels this token and wakes all awaiting callers.
    pub fn cancel(&self) {
        self.aborted.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    /// Returns `true` if [`Self::cancel`] has been called.
    pub fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::SeqCst)
    }

    /// Returns [`LocalServiceError::Aborted`] if cancelled.
    pub fn check(&self) -> Result<(), LocalServiceError> {
        if self.is_aborted() {
            Err(LocalServiceError::Aborted)
        } else {
            Ok(())
        }
    }

    /// Resolves once [`Self::cancel`] is called.
    pub async fn cancelled(&self) {
        if self.is_aborted() {
            return;
        }
        let notified = self.notify.notified();
        if self.is_aborted() {
            return;
        }
        notified.await;
    }
}

/// Interface for a packaged speech server managed alongside the application.
pub trait PackagedWhisper: Send + Sync {
    /// Returns `true` when the packaged installation is missing files.
    fn incomplete(&self) -> bool;

    /// Last measured inference latency in milliseconds (or startup silence probe time).
    fn inference_ms(&self) -> f64;

    /// Updates the measured inference latency in milliseconds.
    fn set_inference_ms(&self, ms: f64);

    /// Last successfully recognized Whisper language token, if any.
    fn spoken(&self) -> Option<String>;

    /// Remembers the most recently recognized Whisper language token.
    fn set_spoken(&self, language: Option<String>);

    /// Starts the packaged Whisper server and returns its loopback base URL.
    fn start(&self) -> BoxFuture<'_, Result<String, String>>;
}

/// HTTP response returned by [`LocalHttpTransport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpResponse {
    pub status: u16,
    pub body: Vec<u8>,
}

impl HttpResponse {
    /// Returns `true` for HTTP 2xx status codes.
    pub const fn is_ok(&self) -> bool {
        self.status >= 200 && self.status < 300
    }

    /// Parses the response body as JSON.
    pub fn json(&self) -> Result<Value, LocalServiceError> {
        serde_json::from_slice(&self.body)
            .map_err(|e| LocalServiceError::InvalidJson(e.to_string()))
    }
}

/// Multipart request payload sent to Whisper's `/inference` endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WhisperMultipartRequest {
    pub audio: Vec<u8>,
    pub audio_ctx: Option<String>,
    pub response_format: String,
    pub temperature: String,
    pub language: String,
    pub translate: bool,
    pub prompt: Option<String>,
}

/// Pluggable HTTP transport for loopback local service calls.
pub trait LocalHttpTransport: Send + Sync {
    /// Sends a JSON `GET` or `POST` request without following redirects.
    fn request_json<'a>(
        &'a self,
        url: &'a str,
        body: Option<&'a Value>,
        timeout_duration: Duration,
        cancel: Option<&'a CancelToken>,
    ) -> BoxFuture<'a, Result<HttpResponse, LocalServiceError>>;

    /// Sends a `POST` multipart audio request to Whisper `/inference` without following redirects.
    fn post_whisper_multipart<'a>(
        &'a self,
        url: &'a str,
        form: WhisperMultipartRequest,
        timeout_duration: Duration,
        cancel: Option<&'a CancelToken>,
    ) -> BoxFuture<'a, Result<HttpResponse, LocalServiceError>>;
}

/// Default loopback-hardened [`LocalHttpTransport`] backed by `reqwest`.
#[derive(Debug, Clone)]
pub struct ReqwestLocalTransport {
    client: Client,
}

impl ReqwestLocalTransport {
    /// Builds a `reqwest` client with redirects and proxies disabled.
    pub fn new() -> Result<Self, LocalServiceError> {
        let client = Client::builder()
            .redirect(Policy::none())
            .no_proxy()
            .build()
            .map_err(|e| LocalServiceError::Transport(e.to_string()))?;
        Ok(Self { client })
    }
}

impl Default for ReqwestLocalTransport {
    fn default() -> Self {
        Self::new().expect("failed to build loopback reqwest client")
    }
}

async fn run_with_deadline_and_cancel<T, F>(
    fut: F,
    timeout_duration: Duration,
    cancel: Option<&CancelToken>,
) -> Result<T, LocalServiceError>
where
    F: std::future::Future<Output = Result<T, LocalServiceError>>,
{
    if let Some(token) = cancel {
        token.check()?;
        tokio::select! {
            biased;
            _ = token.cancelled() => Err(LocalServiceError::Aborted),
            res = timeout(timeout_duration, fut) => match res {
                Ok(inner) => inner,
                Err(_) => Err(LocalServiceError::Timeout {
                    message: format!("request timed out after {} ms", timeout_duration.as_millis()),
                }),
            }
        }
    } else {
        match timeout(timeout_duration, fut).await {
            Ok(inner) => inner,
            Err(_) => Err(LocalServiceError::Timeout {
                message: format!(
                    "request timed out after {} ms",
                    timeout_duration.as_millis()
                ),
            }),
        }
    }
}

fn map_reqwest_error(err: reqwest::Error) -> LocalServiceError {
    if err.is_timeout() {
        LocalServiceError::Timeout {
            message: err.to_string(),
        }
    } else if err.is_connect() {
        LocalServiceError::ConnectFailed(err.to_string())
    } else {
        LocalServiceError::Transport(err.to_string())
    }
}

impl LocalHttpTransport for ReqwestLocalTransport {
    fn request_json<'a>(
        &'a self,
        url: &'a str,
        body: Option<&'a Value>,
        timeout_duration: Duration,
        cancel: Option<&'a CancelToken>,
    ) -> BoxFuture<'a, Result<HttpResponse, LocalServiceError>> {
        Box::pin(async move {
            let fut = async {
                let req = match body {
                    Some(data) => {
                        let encoded = serde_json::to_vec(data)
                            .map_err(|e| LocalServiceError::Transport(e.to_string()))?;
                        self.client
                            .request(Method::POST, url)
                            .header(CONTENT_TYPE, "application/json")
                            .body(encoded)
                    }
                    None => self.client.request(Method::GET, url),
                };
                let res = req.send().await.map_err(map_reqwest_error)?;
                let status = res.status().as_u16();
                if res.status().is_redirection() {
                    return Err(LocalServiceError::Transport(format!(
                        "unexpected redirect ({status}) from local service"
                    )));
                }
                let bytes = res.bytes().await.map_err(map_reqwest_error)?;
                Ok(HttpResponse {
                    status,
                    body: bytes.to_vec(),
                })
            };
            run_with_deadline_and_cancel(fut, timeout_duration, cancel).await
        })
    }

    fn post_whisper_multipart<'a>(
        &'a self,
        url: &'a str,
        payload: WhisperMultipartRequest,
        timeout_duration: Duration,
        cancel: Option<&'a CancelToken>,
    ) -> BoxFuture<'a, Result<HttpResponse, LocalServiceError>> {
        Box::pin(async move {
            let fut = async {
                let file_part = Part::bytes(payload.audio)
                    .file_name("command.wav")
                    .mime_str("audio/wav")
                    .map_err(|e| LocalServiceError::Transport(e.to_string()))?;
                let mut form = Form::new().part("file", file_part);
                if let Some(ctx) = payload.audio_ctx {
                    form = form.text("audio_ctx", ctx);
                }
                form = form
                    .text("response_format", payload.response_format)
                    .text("temperature", payload.temperature)
                    .text("language", payload.language)
                    .text(
                        "translate",
                        if payload.translate { "true" } else { "false" },
                    );
                if let Some(prompt) = payload.prompt {
                    form = form.text("prompt", prompt);
                }
                let res = self
                    .client
                    .post(url)
                    .multipart(form)
                    .send()
                    .await
                    .map_err(map_reqwest_error)?;
                let status = res.status().as_u16();
                if res.status().is_redirection() {
                    return Err(LocalServiceError::Transport(format!(
                        "unexpected redirect ({status}) from local service"
                    )));
                }
                let bytes = res.bytes().await.map_err(map_reqwest_error)?;
                Ok(HttpResponse {
                    status,
                    body: bytes.to_vec(),
                })
            };
            run_with_deadline_and_cancel(fut, timeout_duration, cancel).await
        })
    }
}

/// Result returned by [`LocalServices::discover`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoverResult {
    pub models: Vec<String>,
    pub error: String,
    pub speech: bool,
}

/// Result returned by [`LocalServices::local_setup`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalSetupResult {
    pub speech: bool,
    pub ollama: String,
    pub studio: String,
}

/// Optional text-translation callback matching `tr(text, values)` in `local-services.js`.
pub type TranslateFn<'a> = &'a (dyn Fn(&str, &[(&str, &str)]) -> String + Send + Sync);

/// Substitutes `{key}` placeholders in an English message template.
pub fn translate_en(text: &str, values: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        if let Some(close) = after_open.find('}') {
            let key = &after_open[..close];
            if !key.is_empty() && key.bytes().all(|b| b.is_ascii_lowercase()) {
                if let Some((_, val)) = values.iter().find(|(k, _)| *k == key) {
                    out.push_str(val);
                } else {
                    out.push('{');
                    out.push_str(key);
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

/// Resolves the loopback HTTP endpoint for a local service from the process environment.
pub fn endpoint(service: LocalService) -> Result<String, LocalServiceError> {
    let var = service.env_port_var();
    let value = std::env::var(var).ok();
    endpoint_from_port_value(service, value.as_deref())
}

/// Resolves the loopback HTTP endpoint for a named service using an explicit env map.
pub fn endpoint_with_env(
    name: &str,
    env: &BTreeMap<String, String>,
) -> Result<String, LocalServiceError> {
    let service = LocalService::from_str(name)?;
    let value = env.get(service.env_port_var()).map(String::as_str);
    endpoint_from_port_value(service, value)
}

fn endpoint_from_port_value(
    service: LocalService,
    override_port: Option<&str>,
) -> Result<String, LocalServiceError> {
    match override_port {
        Some(raw) if !raw.is_empty() => {
            if !is_valid_port_str(raw) {
                return Err(LocalServiceError::InvalidPort {
                    service: service.as_str().to_string(),
                });
            }
            Ok(format!("http://127.0.0.1:{raw}"))
        }
        _ => Ok(format!("http://127.0.0.1:{}", service.default_port())),
    }
}

fn is_valid_port_str(port: &str) -> bool {
    let bytes = port.as_bytes();
    if bytes.is_empty() || bytes.len() > 5 {
        return false;
    }
    if !(b'1'..=b'9').contains(&bytes[0]) {
        return false;
    }
    if !bytes[1..].iter().all(|b| b.is_ascii_digit()) {
        return false;
    }
    port.parse::<u32>().is_ok_and(|n| n <= 65_535)
}

/// Returns `true` if `model` is a valid local Ollama model identifier without a `cloud` segment.
///
/// Mirrors `localModel()` in `local-services.js`:
/// `/^[\w][\w.:/-]{0,159}$/` and not `/(?:^|[-:/.])cloud(?:$|[:/.-])/i`.
pub fn local_model(model: &str) -> bool {
    let bytes = model.as_bytes();
    if bytes.is_empty() || bytes.len() > 160 {
        return false;
    }
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    if !is_word(bytes[0]) {
        return false;
    }
    if !bytes[1..]
        .iter()
        .all(|&b| is_word(b) || matches!(b, b'.' | b':' | b'/' | b'-'))
    {
        return false;
    }
    !model
        .split(['-', ':', '/', '.'])
        .any(|segment| segment.eq_ignore_ascii_case("cloud"))
}

/// Returns `true` if `id` is a valid MonstarX Studio model identifier.
///
/// Mirrors `studioId()` in `local-services.js`:
/// `/^[\p{L}\p{N}][\p{L}\p{N} ._+:()/-]{0,159}$/u`.
pub fn studio_id(id: &str) -> bool {
    let mut chars = id.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_alphanumeric() {
        return false;
    }
    let mut count = 1usize;
    for ch in chars {
        count += 1;
        if count > 160 {
            return false;
        }
        if !(ch.is_alphanumeric()
            || matches!(ch, ' ' | '.' | '_' | '+' | ':' | '(' | ')' | '/' | '-'))
        {
            return false;
        }
    }
    true
}

/// Returns the Whisper vocabulary hint for a language token, if one is defined.
pub fn vocabulary_hint(token: &str) -> Option<&'static str> {
    WHISPER_VOCABULARY
        .iter()
        .find(|(code, _)| *code == token)
        .map(|(_, hint)| *hint)
}

fn whisper_code_set() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| WHISPER_CODES.iter().copied().collect())
}

fn other_language_code_set() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| OTHER_LANGUAGE_CODES.iter().copied().collect())
}

/// Maps a language setting to a closed-list Whisper language token, `"auto"`, or `None`.
///
/// Mirrors `whisperLanguage()` in `opensky/app/languages.js`.
pub fn whisper_language(value: &str) -> Option<&'static str> {
    if matches!(value, "tl" | "jw" | "no") {
        return Some("auto");
    }
    let whisper_codes = whisper_code_set();
    if let Some(&code) = whisper_codes.get(value) {
        return Some(code);
    }
    if !other_language_code_set().contains(value) {
        return Some("auto");
    }
    let base = value.split('-').next().unwrap_or(value);
    let token = match base {
        "fil" => "tl",
        "jv" => "jw",
        "nb" => "no",
        other => other,
    };
    whisper_codes.get(token).copied()
}

/// Computes the weighted likeliest language token from Whisper probability outputs.
///
/// When the computer has any non-English language in `own`, English receives weight `3`,
/// the computer's own languages receive weight `10`, and all other languages receive weight `1`.
pub fn likeliest_language(odds: &BTreeMap<String, f64>, own: &[String]) -> Option<String> {
    let weighed = own.iter().any(|token| token != "en");
    let mut best: Option<&str> = None;
    let mut most = 0.0_f64;
    for (token, &odd) in odds {
        let weight = if !weighed {
            1.0
        } else if token == "en" {
            3.0
        } else if own.iter().any(|t| t == token) {
            10.0
        } else {
            1.0
        };
        let score = odd * weight;
        if score > most {
            best = Some(token.as_str());
            most = score;
        }
    }
    best.map(str::to_string)
}

/// Computes the number of 30-second Whisper decoding parts required for a WAV buffer.
pub fn audio_parts(audio: &[u8]) -> usize {
    if audio.len() <= 44 {
        return 1;
    }
    let byte_rate = u32::from_le_bytes([audio[28], audio[29], audio[30], audio[31]]) as u64;
    if byte_rate == 0 {
        return 1;
    }
    let chunk = byte_rate.saturating_mul(30);
    let data_len = (audio.len() - 44) as u64;
    data_len.div_ceil(chunk).max(1) as usize
}

/// Computes a shortened `audio_ctx` window for mono 16 kHz PCM16 WAV clips.
///
/// Returns `Some(positions)` only when `positions < 1500` (with a floor of `1024`
/// and at least `512` positions of padding at one position per 20 ms).
pub fn speech_window(audio: &[u8]) -> Option<String> {
    if audio.len() <= 44 {
        return None;
    }
    let data_len = (audio.len() - 44) as u32;
    let chunk_size = u32::from_le_bytes([audio[16], audio[17], audio[18], audio[19]]);
    let audio_format = u16::from_le_bytes([audio[20], audio[21]]);
    let channels = u16::from_le_bytes([audio[22], audio[23]]);
    let sample_rate = u32::from_le_bytes([audio[24], audio[25], audio[26], audio[27]]);
    let bits_per_sample = u16::from_le_bytes([audio[34], audio[35]]);
    let declared_data_len = u32::from_le_bytes([audio[40], audio[41], audio[42], audio[43]]);

    if &audio[0..4] != b"RIFF"
        || &audio[8..16] != b"WAVEfmt "
        || chunk_size != 16
        || audio_format != 1
        || channels != 1
        || sample_rate != 16_000
        || bits_per_sample != 16
        || &audio[36..40] != b"data"
        || declared_data_len != data_len
    {
        return None;
    }

    let positions = ((audio.len() - 44).div_ceil(640) + 512).max(1024);
    (positions < 1500).then(|| positions.to_string())
}

/// Rewrites a timeout error into a user-facing duration message when not cancelled.
pub fn timeout_error(
    error: LocalServiceError,
    cancel: Option<&CancelToken>,
    duration: Duration,
    text: &str,
    tr: Option<TranslateFn<'_>>,
) -> LocalServiceError {
    if !error.is_timeout() || cancel.is_some_and(CancelToken::is_aborted) {
        return error;
    }
    let seconds = format_seconds(duration);
    let values = [("seconds", seconds.as_str())];
    let message = match tr {
        Some(translator) => translator(text, &values),
        None => translate_en(text, &values),
    };
    LocalServiceError::Message(message)
}

fn format_seconds(duration: Duration) -> String {
    let millis = duration.as_millis();
    if millis.is_multiple_of(1000) {
        (millis / 1000).to_string()
    } else {
        let secs = duration.as_secs_f64();
        let formatted = format!("{secs:.3}");
        formatted
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

/// Cleans a Whisper transcript while preserving literal `.` shortcuts and `run workflow ... with`.
pub fn clean_transcript(input: &str) -> String {
    let line = input.trim();
    if ends_with_literal_period_shortcut(line) {
        return line.to_string();
    }
    let cleaned = line.trim_end_matches(['.', '!', '?', '。']).trim_end();
    let without_prefix = strip_command_prefix(cleaned);
    if has_trailing_with_word(cleaned) && starts_with_run_workflow(without_prefix) {
        return line.to_string();
    }
    cleaned.to_string()
}

fn ends_with_literal_period_shortcut(line: &str) -> bool {
    let bytes = line.as_bytes();
    if bytes.len() < 2 || bytes[bytes.len() - 1] != b'.' {
        return false;
    }
    let prev = bytes[bytes.len() - 2];
    if !(prev == b'+' || prev.is_ascii_whitespace()) {
        return false;
    }
    let spaced = collapse_ascii_whitespace(line);
    let candidates = [line, strip_command_prefix(&spaced)];
    candidates.into_iter().any(|candidate| {
        let Some(raw) = strip_ascii_prefix_ci(candidate, "press ") else {
            return false;
        };
        let normalized = normalize_shortcut_for_period_check(raw);
        let mut parts: Vec<&str> = normalized.split('+').collect();
        if parts.len() == 1 && normalized.contains(' ') {
            let words: Vec<&str> = normalized.split(' ').collect();
            let mut mods = Vec::new();
            let mut idx = 0usize;
            while mods.len() < 4 && words.len() - idx > 1 {
                let mapped = map_shortcut_alias(words[idx]);
                if !is_modifier(mapped) {
                    break;
                }
                mods.push(mapped);
                idx += 1;
            }
            let tail = words[idx..].join(" ");
            let tail_mapped = map_shortcut_alias(&tail);
            return tail_mapped == "." && mods.len() <= 4;
        }
        let Some(last) = parts.pop() else {
            return false;
        };
        last == "." && parts.len() <= 4 && parts.iter().all(|p| is_modifier(p))
    })
}

fn normalize_shortcut_for_period_check(raw: &str) -> String {
    let lower = raw.to_ascii_lowercase();
    let mut joined = String::with_capacity(lower.len());
    let chars: Vec<char> = lower.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_ascii_alphabetic()
            && i + 2 < chars.len()
            && chars[i + 1] == '-'
            && chars[i + 2].is_ascii_alphanumeric()
        {
            joined.push(ch);
            joined.push(' ');
            i += 2;
        } else {
            joined.push(ch);
            i += 1;
        }
    }
    let collapsed = collapse_ascii_whitespace(joined.trim());
    let mut compact = String::with_capacity(collapsed.len());
    let mut pending_space = false;
    for ch in collapsed.chars() {
        if ch == '+' {
            pending_space = false;
            compact.push('+');
        } else if ch == ' ' {
            pending_space = !compact.is_empty() && !compact.ends_with('+');
        } else {
            if pending_space {
                compact.push(' ');
                pending_space = false;
            }
            compact.push(ch);
        }
    }
    compact
        .split('+')
        .map(map_shortcut_alias)
        .collect::<Vec<_>>()
        .join("+")
}

fn map_shortcut_alias(part: &str) -> &str {
    SHORTCUT_KEY_ALIASES
        .iter()
        .find(|(alias, _)| *alias == part)
        .map_or(part, |(_, canonical)| *canonical)
}

fn is_modifier(part: &str) -> bool {
    matches!(part, "primary" | "ctrl" | "alt" | "shift" | "meta")
}

fn collapse_ascii_whitespace(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for word in input.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

fn strip_ascii_prefix_ci<'a>(input: &'a str, prefix: &str) -> Option<&'a str> {
    let head = input.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix)
        .then(|| &input[prefix.len()..])
}

fn strip_command_prefix(input: &str) -> &str {
    let mut s = input;
    // Strip optional "hey[,] opensky[,.!] "
    if let Some(after_hey) = strip_ascii_prefix_ci(s, "hey") {
        let after_comma = after_hey.strip_prefix(',').unwrap_or(after_hey);
        let after_ws = after_comma.trim_start();
        if after_ws.len() < after_comma.len()
            && let Some(after_os) = strip_opensky_prefix(after_ws)
        {
            s = after_os;
        }
    } else if let Some(after_os) = strip_opensky_prefix(s) {
        s = after_os;
    }
    // Strip optional "please[,] (can|could) you "
    let polite = if let Some(after_please) = strip_ascii_prefix_ci(s, "please") {
        let after_comma = after_please.strip_prefix(',').unwrap_or(after_please);
        let after_ws = after_comma.trim_start();
        if after_ws.len() < after_comma.len() {
            after_ws
        } else {
            s
        }
    } else {
        s
    };
    if let Some(after_modal) =
        strip_ascii_prefix_ci(polite, "can").or_else(|| strip_ascii_prefix_ci(polite, "could"))
    {
        let after_ws = after_modal.trim_start();
        if after_ws.len() < after_modal.len()
            && let Some(after_you) = strip_ascii_prefix_ci(after_ws, "you")
        {
            let rest = after_you.trim_start();
            if rest.len() < after_you.len() {
                return rest;
            }
        }
    }
    // Strip leading "please[,] "
    if let Some(after_please) = strip_ascii_prefix_ci(s, "please") {
        let after_comma = after_please.strip_prefix(',').unwrap_or(after_please);
        let after_ws = after_comma.trim_start();
        if after_ws.len() < after_comma.len() {
            return after_ws;
        }
    }
    s
}

fn strip_opensky_prefix(input: &str) -> Option<&str> {
    let after_open = strip_ascii_prefix_ci(input, "open")?;
    let after_ws = after_open.trim_start();
    let after_sky = strip_ascii_prefix_ci(after_ws, "sky")?;
    let after_punct = after_sky.strip_prefix([',', '.', '!']).unwrap_or(after_sky);
    let rest = after_punct.trim_start();
    (rest.len() < after_punct.len()).then_some(rest)
}

fn has_trailing_with_word(s: &str) -> bool {
    let Some(start) = s.len().checked_sub(4) else {
        return false;
    };
    let tail_ok = s
        .get(start..)
        .is_some_and(|t| t.eq_ignore_ascii_case("with"));
    tail_ok
        && s[..start]
            .chars()
            .next_back()
            .is_some_and(char::is_whitespace)
}

fn starts_with_run_workflow(s: &str) -> bool {
    let Some(after_run) = strip_ascii_prefix_ci(s, "run") else {
        return false;
    };
    let after_ws1 = after_run.trim_start();
    if after_ws1.len() == after_run.len() {
        return false;
    }
    let Some(after_wf) = strip_ascii_prefix_ci(after_ws1, "workflow") else {
        return false;
    };
    after_wf.starts_with(char::is_whitespace)
}

/// Returns `true` when a cleaned Whisper transcript is empty boilerplate or a prompt echo.
pub fn is_empty_transcript(trimmed: &str, hint: Option<&str>) -> bool {
    if let Some(h) = hint
        && h.trim_end_matches(['.', '。']) == trimmed
    {
        return true;
    }
    (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (trimmed.starts_with('(') && trimmed.ends_with(')'))
        || trimmed.starts_with('♪')
        || trimmed.eq_ignore_ascii_case("you")
        || trimmed.eq_ignore_ascii_case("thank you")
        || trimmed.eq_ignore_ascii_case("thanks for watching")
}

fn is_js_truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.0 && !x.is_nan()),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(_)) | Some(Value::Object(_)) => true,
    }
}

fn decode_wav_data_url(wav: &str) -> Result<Vec<u8>, LocalServiceError> {
    let (_, encoded) = wav
        .split_once(',')
        .ok_or_else(|| LocalServiceError::Message("Invalid WAV data URL.".to_string()))?;
    let decode_bytes = |bytes: &[u8]| {
        BASE64_STANDARD
            .decode(bytes)
            .or_else(|_| {
                let end = bytes
                    .iter()
                    .rposition(|&b| b != b'=')
                    .map_or(0, |idx| idx + 1);
                STANDARD_NO_PAD.decode(&bytes[..end])
            })
            .map_err(|e| LocalServiceError::Message(format!("Invalid base64 WAV payload: {e}")))
    };
    if !encoded.bytes().any(|b| b.is_ascii_whitespace()) {
        return decode_bytes(encoded.as_bytes());
    }
    let mut compact = Vec::with_capacity(encoded.len());
    compact.extend(encoded.bytes().filter(|b| !b.is_ascii_whitespace()));
    decode_bytes(&compact)
}

struct ReadOutcome {
    text: String,
    odds: BTreeMap<String, f64>,
}

/// Stateful coordinator for loopback-only local AI and speech services.
pub struct LocalServices {
    transport: Arc<dyn LocalHttpTransport>,
    env: BTreeMap<String, String>,
    use_process_env: bool,
    packaged: Option<Arc<dyn PackagedWhisper>>,
    own_languages: Vec<String>,
}

impl LocalServices {
    /// Creates a new [`LocalServices`] instance backed by the hardened `reqwest` transport
    /// reading port overrides from the process environment.
    pub fn new() -> Result<Self, LocalServiceError> {
        Ok(Self {
            transport: Arc::new(ReqwestLocalTransport::new()?),
            env: BTreeMap::new(),
            use_process_env: true,
            packaged: None,
            own_languages: Vec::new(),
        })
    }

    /// Creates an isolated instance with a custom transport and explicit environment map.
    pub fn with_transport(
        transport: Arc<dyn LocalHttpTransport>,
        env: BTreeMap<String, String>,
    ) -> Self {
        Self {
            transport,
            env,
            use_process_env: false,
            packaged: None,
            own_languages: Vec::new(),
        }
    }

    /// Registers or clears the packaged Whisper speech server.
    pub fn use_packaged_whisper(&mut self, server: Option<Arc<dyn PackagedWhisper>>) {
        self.packaged = server;
    }

    /// Updates the computer's preferred locale tags, normalized to unique Whisper tokens.
    pub fn expect_languages(&mut self, tags: &[&str]) {
        let mut seen = HashSet::with_capacity(tags.len());
        let mut own = Vec::with_capacity(tags.len());
        for tag in tags {
            let base = tag.split('-').next().unwrap_or(tag);
            if let Some(token) = whisper_language(base)
                && token != "auto"
                && seen.insert(token)
            {
                own.push(token.to_string());
            }
        }
        self.own_languages = own;
    }

    /// Returns the currently configured computer language tokens.
    pub fn own_languages(&self) -> &[String] {
        &self.own_languages
    }

    /// Returns `true` if the packaged server's measured inference latency is below `interval_ms`.
    pub fn can_preview_speech(&self, interval_ms: f64) -> bool {
        let measured = self.packaged.as_ref().map_or(0.0, |s| s.inference_ms());
        measured < interval_ms
    }

    /// Resolves the loopback base URL for `service`.
    pub fn endpoint(&self, service: LocalService) -> Result<String, LocalServiceError> {
        if self.use_process_env {
            endpoint(service)
        } else {
            let override_port = self.env.get(service.env_port_var()).map(String::as_str);
            endpoint_from_port_value(service, override_port)
        }
    }

    async fn request_json(
        &self,
        service: LocalService,
        path: &str,
        body: Option<&Value>,
        cancel: Option<&CancelToken>,
    ) -> Result<Value, LocalServiceError> {
        let base = self.endpoint(service)?;
        let url = format!("{base}{path}");
        let res = self
            .transport
            .request_json(&url, body, PROBE_TIMEOUT, cancel)
            .await?;
        if !res.is_ok() {
            if service == LocalService::Whisper {
                return Err(WhisperUnavailableError::default_for(&base).into());
            }
            return Err(LocalServiceError::HttpStatus {
                service: service.as_str().to_string(),
                status: res.status,
            });
        }
        res.json()
    }

    /// Queries MonstarX Studio `/v1/models` and validates its active vision model.
    pub async fn studio_model(
        &self,
        cancel: Option<&CancelToken>,
    ) -> Result<String, LocalServiceError> {
        let studio_url = self.endpoint(LocalService::Studio)?;
        let fail = || {
            LocalServiceError::Message(format!(
                "Load a vision model in MonstarX Studio and check its local API on {studio_url}."
            ))
        };
        let data = self
            .request_json(LocalService::Studio, "/v1/models", None, cancel)
            .await
            .map_err(|_| fail())?;
        let entry = data
            .get("data")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first());
        let Some(entry) = entry else {
            return Err(fail());
        };
        let owned_by = entry.get("owned_by").and_then(Value::as_str);
        let id = entry.get("id").and_then(Value::as_str);
        let (Some("monstarx-studio"), Some(id)) = (owned_by, id) else {
            return Err(fail());
        };
        if !studio_id(id) {
            return Err(fail());
        }
        if entry
            .get("capabilities")
            .and_then(|caps| caps.get("vision"))
            .and_then(Value::as_bool)
            == Some(false)
        {
            return Err(LocalServiceError::Message(
                STUDIO_NO_VISION_TEXT.to_string(),
            ));
        }
        Ok(id.to_string())
    }

    /// Verifies that an Ollama model is locally installed (not cloud) and supports vision.
    pub async fn verify_ollama(
        &self,
        model: &str,
        cancel: Option<&CancelToken>,
    ) -> Result<(), LocalServiceError> {
        if !local_model(model) {
            return Err(LocalServiceError::Message(
                "Choose a locally installed Ollama model.".to_string(),
            ));
        }
        let body = json!({ "model": model });
        let info = self
            .request_json(LocalService::Ollama, "/api/show", Some(&body), cancel)
            .await
            .map_err(|_| {
                LocalServiceError::Message(format!(
                    "Start Ollama and install {model} before sending a screenshot."
                ))
            })?;
        if is_js_truthy(info.get("remote_host")) || is_js_truthy(info.get("remote_model")) {
            return Err(LocalServiceError::Message(
                "Ollama cloud models are disabled in local mode.".to_string(),
            ));
        }
        let has_vision = info
            .get("capabilities")
            .and_then(Value::as_array)
            .is_some_and(|caps| caps.iter().any(|c| c.as_str() == Some("vision")));
        if !has_vision {
            return Err(LocalServiceError::Message(
                "Choose an installed Ollama model with vision support.".to_string(),
            ));
        }
        Ok(())
    }

    /// Checks whether a local service is ready. Returns the started URL for packaged Whisper.
    pub async fn ready(
        &self,
        service: LocalService,
        cancel: Option<&CancelToken>,
    ) -> Result<Option<String>, LocalServiceError> {
        if service == LocalService::Whisper
            && let Some(server) = self.packaged.as_ref()
        {
            let whisper_url = self.endpoint(LocalService::Whisper)?;
            if server.incomplete() {
                return Err(
                    WhisperUnavailableError::new(WHISPER_MISSING_TEXT, &whisper_url).into(),
                );
            }
            let url = server.start().await.map_err(|_| {
                LocalServiceError::from(WhisperUnavailableError::new(
                    WHISPER_START_FAILED_TEXT,
                    &whisper_url,
                ))
            })?;
            if let Some(token) = cancel {
                token.check()?;
            }
            return Ok(Some(url));
        }

        let health = match self.request_json(service, "/health", None, cancel).await {
            Ok(data) => Some(data),
            Err(error) => {
                if service != LocalService::Whisper {
                    None
                } else {
                    if let Some(token) = cancel {
                        token.check()?;
                    }
                    let whisper_url = self.endpoint(LocalService::Whisper)?;
                    match error {
                        LocalServiceError::WhisperUnavailable(w) => return Err(w.into()),
                        LocalServiceError::InvalidJson(_) => {
                            return Err(WhisperUnavailableError::default_for(&whisper_url).into());
                        }
                        LocalServiceError::Timeout { .. } => {
                            return Err(WhisperUnavailableError::new(
                                WHISPER_TIMEOUT_PROBE_TEXT,
                                &whisper_url,
                            )
                            .into());
                        }
                        _ => {
                            return Err(WhisperUnavailableError::new(
                                WHISPER_UNREACHABLE_TEXT,
                                &whisper_url,
                            )
                            .into());
                        }
                    }
                }
            }
        };

        let status_ok = health
            .as_ref()
            .and_then(|h| h.get("status"))
            .and_then(Value::as_str)
            == Some("ok");

        if service == LocalService::Whisper {
            if !status_ok {
                let whisper_url = self.endpoint(LocalService::Whisper)?;
                return Err(WhisperUnavailableError::default_for(&whisper_url).into());
            }
            return Ok(None);
        }

        let minicpm_ok = service != LocalService::Minicpm
            || health.as_ref().is_some_and(|h| {
                h.get("engine").and_then(Value::as_str) == Some("comni")
                    && h.get("opensky_local").and_then(Value::as_bool) == Some(true)
            });

        if !status_ok || !minicpm_ok {
            let service_url = self.endpoint(service)?;
            return Err(LocalServiceError::Message(format!(
                "Start Studio’s loopback-only MiniCPM server on {service_url} first. See the local setup guide."
            )));
        }
        Ok(None)
    }

    /// Returns `true` when the Whisper speech server reports ready.
    pub async fn whisper_ready(&self) -> bool {
        self.ready(LocalService::Whisper, None).await.is_ok()
    }

    /// Discovers models and readiness for a local provider (`ollama`, `studio`, or `minicpm`).
    pub async fn discover(
        &self,
        provider: LocalService,
        check_speech: bool,
    ) -> Result<DiscoverResult, LocalServiceError> {
        if !provider.is_discoverable_provider() {
            return Err(LocalServiceError::UnknownProvider);
        }

        let probe_speech = provider != LocalService::Minicpm && check_speech;
        let (provider_outcome, speech_ready) =
            tokio::join!(self.discover_provider_inner(provider), async {
                if probe_speech {
                    self.whisper_ready().await
                } else {
                    false
                }
            });

        let mut result = provider_outcome;
        result.speech = if provider == LocalService::Minicpm {
            result.error.is_empty()
        } else {
            speech_ready
        };
        Ok(result)
    }

    async fn discover_provider_inner(&self, provider: LocalService) -> DiscoverResult {
        let mut result = DiscoverResult::default();
        let outcome: Result<(), LocalServiceError> = match provider {
            LocalService::Studio => match self.studio_model(None).await {
                Ok(model) => {
                    result.models = vec![model];
                    Ok(())
                }
                Err(err) => Err(err),
            },
            LocalService::Ollama => match self
                .request_json(LocalService::Ollama, "/api/tags", None, None)
                .await
            {
                Ok(list) => {
                    let models = list
                        .get("models")
                        .and_then(Value::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|m| {
                                    let obj = m.as_object()?;
                                    let name = obj.get("name")?.as_str()?;
                                    if local_model(name)
                                        && !is_js_truthy(obj.get("remote_host"))
                                        && !is_js_truthy(obj.get("remote_model"))
                                    {
                                        Some(name.to_string())
                                    } else {
                                        None
                                    }
                                })
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default();
                    if models.is_empty() {
                        result.error = "Install a local vision model in Ollama.".to_string();
                    }
                    result.models = models;
                    Ok(())
                }
                Err(err) => Err(err),
            },
            LocalService::Minicpm => self.ready(LocalService::Minicpm, None).await.map(|_| ()),
            LocalService::Whisper => Err(LocalServiceError::UnknownProvider),
        };

        if let Err(err) = outcome {
            result.error = if provider == LocalService::Ollama {
                "Start Ollama to list installed models.".to_string()
            } else {
                err.to_string()
            };
        }
        result
    }

    /// Probes local Ollama, Studio, and Whisper availability and recommends the first
    /// verified vision-capable Ollama model within a shared [`PROBE_TIMEOUT`] budget.
    pub async fn local_setup(&self) -> LocalSetupResult {
        let (ollama_res, studio_res, speech) = tokio::join!(
            self.discover(LocalService::Ollama, false),
            self.discover(LocalService::Studio, false),
            self.whisper_ready()
        );
        let ollama = ollama_res.unwrap_or_default();
        let studio = studio_res.unwrap_or_default();

        let mut seen = HashSet::with_capacity(ollama.models.len());
        let mut tags: Vec<&str> = Vec::with_capacity(ollama.models.len());
        for &preferred in PREFERRED_OLLAMA_MODELS {
            if ollama.models.iter().any(|id| id == preferred) && seen.insert(preferred) {
                tags.push(preferred);
            }
        }
        for id in &ollama.models {
            if seen.insert(id.as_str()) {
                tags.push(id.as_str());
            }
        }

        let deadline = Instant::now() + PROBE_TIMEOUT;
        let mut chosen_ollama = String::new();
        for batch in tags.chunks(LOCAL_SETUP_BATCH_SIZE) {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let cancel = CancelToken::new();
            let batch_future = async {
                let futs: Vec<_> = batch
                    .iter()
                    .map(|&id| self.verify_ollama(id, Some(&cancel)))
                    .collect();
                let mut outcomes = Vec::with_capacity(futs.len());
                for (&id, outcome) in batch.iter().zip(join_all_bounded(futs).await) {
                    outcomes.push((id, outcome));
                }
                outcomes
            };
            match timeout(remaining, batch_future).await {
                Ok(outcomes) => {
                    if let Some((id, _)) = outcomes.into_iter().find(|(_, res)| res.is_ok()) {
                        chosen_ollama = id.to_string();
                        break;
                    }
                }
                Err(_) => {
                    cancel.cancel();
                    break;
                }
            }
        }

        LocalSetupResult {
            speech,
            ollama: chosen_ollama,
            studio: studio.models.into_iter().next().unwrap_or_default(),
        }
    }

    /// Transcribes a base64 WAV data URL via local or packaged `whisper-server`.
    pub async fn transcribe(
        &self,
        wav_data_url: &str,
        language: &str,
        cancel: Option<&CancelToken>,
        tr: Option<TranslateFn<'_>>,
    ) -> Result<String, LocalServiceError> {
        let token = whisper_language(language).ok_or_else(|| {
            LocalServiceError::Message(
                "Whisper has no speech model for this language. Type a command or choose another connection."
                    .to_string(),
            )
        })?;

        let server = self.packaged.clone();
        let url = if server.is_some() {
            self.ready(LocalService::Whisper, cancel)
                .await?
                .ok_or_else(|| LocalServiceError::Message("Voice couldn’t start.".to_string()))?
        } else {
            self.endpoint(LocalService::Whisper)?
        };

        let audio = decode_wav_data_url(wav_data_url)?;
        let limit = WHISPER_TIMEOUT.saturating_mul(audio_parts(&audio) as u32);
        let window = if server.as_ref().is_some_and(|s| s.inference_ms() >= 300.0) {
            speech_window(&audio)
        } else {
            None
        };

        let started = Instant::now();
        let text = if let Some(srv) = server.as_ref()
            && token == "auto"
        {
            let guess = srv
                .spoken()
                .or_else(|| self.own_languages.first().cloned())
                .unwrap_or_else(|| "en".to_string());
            let first = self
                .read_whisper(
                    &url,
                    audio.clone(),
                    window.as_deref(),
                    &guess,
                    true,
                    limit,
                    server.as_deref(),
                    cancel,
                    tr,
                )
                .await?;
            let spoken = likeliest_language(&first.odds, &self.own_languages);
            let result_text = if spoken.as_deref() == Some(guess.as_str()) {
                first.text
            } else {
                let retry_lang = spoken.as_deref().unwrap_or("auto");
                self.read_whisper(
                    &url,
                    audio,
                    window.as_deref(),
                    retry_lang,
                    false,
                    limit,
                    server.as_deref(),
                    cancel,
                    tr,
                )
                .await?
                .text
            };
            if !result_text.is_empty()
                && let Some(lang) = spoken
            {
                srv.set_spoken(Some(lang));
            }
            result_text
        } else {
            self.read_whisper(
                &url,
                audio,
                window.as_deref(),
                token,
                false,
                limit,
                server.as_deref(),
                cancel,
                tr,
            )
            .await?
            .text
        };

        if let Some(srv) = server.as_ref() {
            srv.set_inference_ms(started.elapsed().as_secs_f64() * 1000.0);
        }
        Ok(text)
    }

    #[allow(clippy::too_many_arguments)]
    async fn read_whisper(
        &self,
        url: &str,
        audio: Vec<u8>,
        window: Option<&str>,
        spoken: &str,
        report: bool,
        limit: Duration,
        server: Option<&dyn PackagedWhisper>,
        cancel: Option<&CancelToken>,
        tr: Option<TranslateFn<'_>>,
    ) -> Result<ReadOutcome, LocalServiceError> {
        let hint = vocabulary_hint(spoken);
        let payload = WhisperMultipartRequest {
            audio,
            audio_ctx: window.map(str::to_string),
            response_format: if report { "verbose_json" } else { "json" }.to_string(),
            temperature: "0".to_string(),
            language: spoken.to_string(),
            translate: false,
            prompt: hint.map(str::to_string),
        };
        let inference_url = format!("{url}/inference");
        let map_timeout = |err: LocalServiceError| {
            let caller_aborted = cancel.is_some_and(CancelToken::is_aborted);
            if let Some(srv) = server
                && !caller_aborted
                && err.is_timeout()
            {
                srv.set_inference_ms(limit.as_millis() as f64);
            }
            timeout_error(err, cancel, limit, WHISPER_TRANSCRIBE_TIMEOUT_TEXT, tr)
        };

        let res = match self
            .transport
            .post_whisper_multipart(&inference_url, payload, limit, cancel)
            .await
        {
            Ok(res) => res,
            Err(LocalServiceError::ConnectFailed(_)) => {
                return Err(LocalServiceError::Message(
                    if server.is_some() {
                        "Voice stopped unexpectedly. Try again."
                    } else {
                        "Local Whisper disconnected. Restart whisper-server and try again."
                    }
                    .to_string(),
                ));
            }
            Err(err) => return Err(map_timeout(err)),
        };

        if let Some(token) = cancel
            && token.is_aborted()
        {
            return Err(map_timeout(LocalServiceError::Aborted));
        }
        if !res.is_ok() {
            return Err(LocalServiceError::Message(
                "Local speech recognition failed. Check whisper-server.".to_string(),
            ));
        }
        let data = match res.json() {
            Ok(val) => val,
            Err(err) => {
                if cancel.is_some_and(CancelToken::is_aborted) || err.is_timeout() {
                    return Err(map_timeout(err));
                }
                return Err(LocalServiceError::Message(
                    "Local speech recognition failed. Check whisper-server.".to_string(),
                ));
            }
        };
        if let Some(token) = cancel
            && token.is_aborted()
        {
            return Err(map_timeout(LocalServiceError::Aborted));
        }
        let raw_text = data
            .get("text")
            .and_then(Value::as_str)
            .ok_or_else(|| LocalServiceError::Message("Missing local transcript.".to_string()))?;

        let line = collapse_ascii_whitespace(raw_text);
        let trimmed = clean_transcript(&line);
        let text = if is_empty_transcript(&trimmed, hint) {
            String::new()
        } else {
            trimmed
        };
        let odds = data
            .get("language_probabilities")
            .and_then(Value::as_object)
            .map(|obj| {
                obj.iter()
                    .filter_map(|(k, v)| v.as_f64().map(|p| (k.clone(), p)))
                    .collect()
            })
            .unwrap_or_default();

        Ok(ReadOutcome { text, odds })
    }
}

/// Runs a batch of at most [`LOCAL_SETUP_BATCH_SIZE`] futures concurrently while preserving order.
async fn join_all_bounded<F>(futs: Vec<F>) -> Vec<Result<(), LocalServiceError>>
where
    F: std::future::Future<Output = Result<(), LocalServiceError>>,
{
    let mut iter = futs.into_iter();
    let f0 = iter.next();
    let f1 = iter.next();
    let f2 = iter.next();
    let f3 = iter.next();
    let (r0, r1, r2, r3) = tokio::join!(
        async {
            match f0 {
                Some(f) => Some(f.await),
                None => None,
            }
        },
        async {
            match f1 {
                Some(f) => Some(f.await),
                None => None,
            }
        },
        async {
            match f2 {
                Some(f) => Some(f.await),
                None => None,
            }
        },
        async {
            match f3 {
                Some(f) => Some(f.await),
                None => None,
            }
        },
    );
    [r0, r1, r2, r3].into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::Mutex;

    type JsonHandler = Box<
        dyn Fn(
                &str,
                Option<&Value>,
                Duration,
                Option<&CancelToken>,
            ) -> Result<HttpResponse, LocalServiceError>
            + Send
            + Sync,
    >;
    type WhisperHandler = Box<
        dyn Fn(
                &str,
                &WhisperMultipartRequest,
                Duration,
                Option<&CancelToken>,
            ) -> Result<HttpResponse, LocalServiceError>
            + Send
            + Sync,
    >;

    struct MockTransport {
        json_handler: JsonHandler,
        whisper_handler: WhisperHandler,
        json_calls: Mutex<Vec<(String, Option<Value>)>>,
        whisper_calls: Mutex<Vec<(String, WhisperMultipartRequest, Duration)>>,
    }

    impl MockTransport {
        fn json_only<F>(handler: F) -> Arc<Self>
        where
            F: Fn(
                    &str,
                    Option<&Value>,
                    Duration,
                    Option<&CancelToken>,
                ) -> Result<HttpResponse, LocalServiceError>
                + Send
                + Sync
                + 'static,
        {
            Arc::new(Self {
                json_handler: Box::new(handler),
                whisper_handler: Box::new(|_, _, _, _| {
                    Err(LocalServiceError::Transport(
                        "unexpected whisper call".into(),
                    ))
                }),
                json_calls: Mutex::new(Vec::new()),
                whisper_calls: Mutex::new(Vec::new()),
            })
        }

        fn with_whisper<F, W>(json_handler: F, whisper_handler: W) -> Arc<Self>
        where
            F: Fn(
                    &str,
                    Option<&Value>,
                    Duration,
                    Option<&CancelToken>,
                ) -> Result<HttpResponse, LocalServiceError>
                + Send
                + Sync
                + 'static,
            W: Fn(
                    &str,
                    &WhisperMultipartRequest,
                    Duration,
                    Option<&CancelToken>,
                ) -> Result<HttpResponse, LocalServiceError>
                + Send
                + Sync
                + 'static,
        {
            Arc::new(Self {
                json_handler: Box::new(json_handler),
                whisper_handler: Box::new(whisper_handler),
                json_calls: Mutex::new(Vec::new()),
                whisper_calls: Mutex::new(Vec::new()),
            })
        }
    }

    impl LocalHttpTransport for MockTransport {
        fn request_json<'a>(
            &'a self,
            url: &'a str,
            body: Option<&'a Value>,
            timeout_duration: Duration,
            cancel: Option<&'a CancelToken>,
        ) -> BoxFuture<'a, Result<HttpResponse, LocalServiceError>> {
            self.json_calls
                .lock()
                .unwrap()
                .push((url.to_string(), body.cloned()));
            let result = (self.json_handler)(url, body, timeout_duration, cancel);
            Box::pin(async move { result })
        }

        fn post_whisper_multipart<'a>(
            &'a self,
            url: &'a str,
            form: WhisperMultipartRequest,
            timeout_duration: Duration,
            cancel: Option<&'a CancelToken>,
        ) -> BoxFuture<'a, Result<HttpResponse, LocalServiceError>> {
            self.whisper_calls.lock().unwrap().push((
                url.to_string(),
                form.clone(),
                timeout_duration,
            ));
            let result = (self.whisper_handler)(url, &form, timeout_duration, cancel);
            Box::pin(async move { result })
        }
    }

    struct MockPackagedWhisper {
        incomplete: bool,
        inference_ms: Mutex<f64>,
        spoken: Mutex<Option<String>>,
        start_result: Result<String, String>,
    }

    impl MockPackagedWhisper {
        fn new(url: &str, inference_ms: f64) -> Arc<Self> {
            Arc::new(Self {
                incomplete: false,
                inference_ms: Mutex::new(inference_ms),
                spoken: Mutex::new(None),
                start_result: Ok(url.to_string()),
            })
        }
    }

    impl PackagedWhisper for MockPackagedWhisper {
        fn incomplete(&self) -> bool {
            self.incomplete
        }

        fn inference_ms(&self) -> f64 {
            *self.inference_ms.lock().unwrap()
        }

        fn set_inference_ms(&self, ms: f64) {
            *self.inference_ms.lock().unwrap() = ms;
        }

        fn spoken(&self) -> Option<String> {
            self.spoken.lock().unwrap().clone()
        }

        fn set_spoken(&self, language: Option<String>) {
            *self.spoken.lock().unwrap() = language;
        }

        fn start(&self) -> BoxFuture<'_, Result<String, String>> {
            let res = self.start_result.clone();
            Box::pin(async move { res })
        }
    }

    fn json_ok(value: Value) -> Result<HttpResponse, LocalServiceError> {
        Ok(HttpResponse {
            status: 200,
            body: serde_json::to_vec(&value).unwrap(),
        })
    }

    fn make_pcm16_wav(data_bytes: usize, sample_rate: u32, channels: u16, bits: u16) -> Vec<u8> {
        let mut buf = Vec::with_capacity(44 + data_bytes);
        let byte_rate = sample_rate * u32::from(channels) * u32::from(bits) / 8;
        let block_align = channels * bits / 8;
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_bytes as u32).to_le_bytes());
        buf.extend_from_slice(b"WAVEfmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&channels.to_le_bytes());
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&byte_rate.to_le_bytes());
        buf.extend_from_slice(&block_align.to_le_bytes());
        buf.extend_from_slice(&bits.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&(data_bytes as u32).to_le_bytes());
        buf.resize(44 + data_bytes, 0);
        buf
    }

    fn wav_data_url(bytes: &[u8]) -> String {
        format!("data:audio/wav;base64,{}", BASE64_STANDARD.encode(bytes))
    }

    #[test]
    fn endpoint_defaults_overrides_and_validation() {
        let empty = BTreeMap::new();
        assert_eq!(
            endpoint_with_env("studio", &empty).unwrap(),
            "http://127.0.0.1:8080"
        );
        assert_eq!(
            endpoint_with_env("whisper", &empty).unwrap(),
            "http://127.0.0.1:8178"
        );
        assert_eq!(
            endpoint_with_env("minicpm", &empty).unwrap(),
            "http://127.0.0.1:9060"
        );
        assert_eq!(
            endpoint_with_env("ollama", &empty).unwrap(),
            "http://127.0.0.1:11434"
        );
        assert_eq!(
            endpoint_with_env("unknown", &empty),
            Err(LocalServiceError::UnknownService)
        );

        let mut env = BTreeMap::new();
        env.insert("OPENSKY_OLLAMA_PORT".into(), "12345".into());
        assert_eq!(
            endpoint_with_env("ollama", &env).unwrap(),
            "http://127.0.0.1:12345"
        );
        env.insert("OPENSKY_OLLAMA_PORT".into(), "".into());
        assert_eq!(
            endpoint_with_env("ollama", &env).unwrap(),
            "http://127.0.0.1:11434"
        );

        for bad in ["0", "08080", "65536", "100000", "-1", "8080a", "abc", " 80"] {
            env.insert("OPENSKY_STUDIO_PORT".into(), bad.into());
            assert_eq!(
                endpoint_with_env("studio", &env),
                Err(LocalServiceError::InvalidPort {
                    service: "studio".into()
                }),
                "expected port {bad:?} to be rejected"
            );
        }
    }

    #[test]
    fn local_model_and_studio_id_rules() {
        assert!(local_model("qwen3-vl:2b-instruct"));
        assert!(local_model("hf.co/org/model_1.0"));
        assert!(local_model("cloudy:7b"));
        assert!(local_model("mycloud"));
        assert!(local_model(&"a".repeat(160)));

        assert!(!local_model(""));
        assert!(!local_model("-bad"));
        assert!(!local_model(&"a".repeat(161)));
        assert!(!local_model("cloud"));
        assert!(!local_model("qwen3:cloud"));
        assert!(!local_model("qwen3-Cloud-7b"));
        assert!(!local_model("org/cloud.model"));
        assert!(!local_model("model with spaces"));

        assert!(studio_id("Qwen3-VL (10 GB) + Vision"));
        assert!(studio_id("모델_v1.0:beta/2"));
        assert!(studio_id(&"x".repeat(160)));
        assert!(!studio_id(""));
        assert!(!studio_id(" leading-space"));
        assert!(!studio_id("-leading-dash"));
        assert!(!studio_id(&"x".repeat(161)));
        assert!(!studio_id("bad@id"));
    }

    #[test]
    fn whisper_language_and_weighting() {
        assert_eq!(whisper_language("auto"), Some("auto"));
        assert_eq!(whisper_language("en"), Some("en"));
        assert_eq!(whisper_language("zh-Hans"), Some("zh"));
        assert_eq!(whisper_language("zh-Hant"), Some("zh"));
        assert_eq!(whisper_language("pt-BR"), Some("pt"));
        assert_eq!(whisper_language("fil"), Some("tl"));
        assert_eq!(whisper_language("jv"), Some("jw"));
        assert_eq!(whisper_language("nb"), Some("no"));
        // Removed bare codes fall back to "auto"
        assert_eq!(whisper_language("tl"), Some("auto"));
        assert_eq!(whisper_language("jw"), Some("auto"));
        assert_eq!(whisper_language("no"), Some("auto"));
        assert_eq!(whisper_language("not-a-lang"), Some("auto"));
        // Supported non-Whisper codes return None
        assert_eq!(whisper_language("yue"), None);
        assert_eq!(whisper_language("ckb"), None);

        let mut odds = BTreeMap::new();
        odds.insert("pl".into(), 0.40);
        odds.insert("es".into(), 0.10);
        odds.insert("en".into(), 0.20);
        // English-only computer: unweighed
        assert_eq!(
            likeliest_language(&odds, &["en".to_string()]).as_deref(),
            Some("pl")
        );
        // Spanish computer: es = 1.0, en = 0.6, pl = 0.4
        assert_eq!(
            likeliest_language(&odds, &["es".to_string()]).as_deref(),
            Some("es")
        );
        assert_eq!(likeliest_language(&BTreeMap::new(), &[]), None);
    }

    #[test]
    fn audio_parts_and_speech_window_calculation() {
        assert_eq!(audio_parts(&[]), 1);
        assert_eq!(audio_parts(&[0u8; 44]), 1);
        let one_sec = make_pcm16_wav(32_000, 16_000, 1, 16);
        assert_eq!(audio_parts(&one_sec), 1);
        assert_eq!(speech_window(&one_sec), Some("1024".to_string()));

        // 15 seconds = 480,000 bytes -> 750 + 512 = 1262 < 1500
        let fifteen_sec = make_pcm16_wav(480_000, 16_000, 1, 16);
        assert_eq!(speech_window(&fifteen_sec), Some("1262".to_string()));

        // 20 seconds = 640,000 bytes -> 1000 + 512 = 1512 >= 1500 -> None
        let twenty_sec = make_pcm16_wav(640_000, 16_000, 1, 16);
        assert_eq!(speech_window(&twenty_sec), None);

        // 31 seconds -> 2 parts
        let thirty_one_sec = make_pcm16_wav(32_000 * 31, 16_000, 1, 16);
        assert_eq!(audio_parts(&thirty_one_sec), 2);

        // Wrong sample rate / channels / declared size rejected
        assert_eq!(speech_window(&make_pcm16_wav(32_000, 44_100, 1, 16)), None);
        assert_eq!(speech_window(&make_pcm16_wav(32_000, 16_000, 2, 16)), None);
        let mut bad_len = one_sec.clone();
        bad_len[40] ^= 0xff;
        assert_eq!(speech_window(&bad_len), None);
    }

    #[test]
    fn clean_transcript_and_empty_filtering() {
        assert_eq!(clean_transcript("Scroll down."), "Scroll down");
        assert_eq!(clean_transcript("打开 Chrome。"), "打开 Chrome");
        assert_eq!(clean_transcript("press primary+."), "press primary+.");
        assert_eq!(clean_transcript("press ."), "press .");
        assert_eq!(
            clean_transcript("Hey Opensky, press cmd+."),
            "Hey Opensky, press cmd+."
        );
        assert_eq!(
            clean_transcript("run workflow note with."),
            "run workflow note with."
        );
        assert_eq!(
            clean_transcript("please run workflow note with."),
            "please run workflow note with."
        );

        let en_hint = vocabulary_hint("en");
        assert!(is_empty_transcript(
            en_hint.unwrap().trim_end_matches('.'),
            en_hint
        ));
        assert!(is_empty_transcript("[Music]", None));
        assert!(is_empty_transcript("(applause)", None));
        assert!(is_empty_transcript("♪ ла-ла", None));
        assert!(is_empty_transcript("Thank you", None));
        assert!(is_empty_transcript("thanks for watching", None));
        assert!(is_empty_transcript("you", None));
        assert!(!is_empty_transcript("Open Chrome", en_hint));
    }

    #[test]
    fn timeout_error_formatting_and_abort_passthrough() {
        let cancel = CancelToken::new();
        let err = LocalServiceError::Timeout {
            message: "timed out".into(),
        };
        let mapped = timeout_error(
            err.clone(),
            Some(&cancel),
            Duration::from_secs(30),
            WHISPER_TRANSCRIBE_TIMEOUT_TEXT,
            None,
        );
        assert_eq!(
            mapped.to_string(),
            "Local Whisper took more than 30 seconds. Try a shorter command or a smaller Whisper model."
        );

        let custom = timeout_error(
            err.clone(),
            Some(&cancel),
            Duration::from_millis(1500),
            "Timed out ({seconds}s)",
            Some(&|t, vals| format!("CUSTOM: {}", translate_en(t, vals))),
        );
        assert_eq!(custom.to_string(), "CUSTOM: Timed out (1.5s)");

        cancel.cancel();
        assert_eq!(
            timeout_error(
                err.clone(),
                Some(&cancel),
                Duration::from_secs(30),
                "x",
                None
            ),
            err
        );
    }

    #[tokio::test]
    async fn studio_model_and_verify_ollama_checks() {
        let transport = MockTransport::json_only(|url, body, _, _| match url {
            "http://127.0.0.1:8080/v1/models" => json_ok(json!({
                "data": [{
                    "id": "Qwen3-VL-8B",
                    "owned_by": "monstarx-studio",
                    "capabilities": { "vision": true }
                }]
            })),
            "http://127.0.0.1:11434/api/show" => {
                let model = body.and_then(|b| b.get("model")).and_then(Value::as_str);
                match model {
                    Some("llava:latest") => json_ok(json!({ "capabilities": ["vision"] })),
                    Some("remote:7b") => json_ok(json!({
                        "remote_host": "https://example.com",
                        "capabilities": ["vision"]
                    })),
                    Some("text:7b") => json_ok(json!({ "capabilities": ["completion"] })),
                    _ => Err(LocalServiceError::ConnectFailed("not found".into())),
                }
            }
            _ => Err(LocalServiceError::Transport(url.into())),
        });
        let svc = LocalServices::with_transport(transport, BTreeMap::new());
        assert_eq!(svc.studio_model(None).await.unwrap(), "Qwen3-VL-8B");
        assert!(svc.verify_ollama("llava:latest", None).await.is_ok());
        assert_eq!(
            svc.verify_ollama("qwen3:cloud", None)
                .await
                .unwrap_err()
                .to_string(),
            "Choose a locally installed Ollama model."
        );
        assert_eq!(
            svc.verify_ollama("remote:7b", None)
                .await
                .unwrap_err()
                .to_string(),
            "Ollama cloud models are disabled in local mode."
        );
        assert_eq!(
            svc.verify_ollama("text:7b", None)
                .await
                .unwrap_err()
                .to_string(),
            "Choose an installed Ollama model with vision support."
        );
    }

    #[tokio::test]
    async fn studio_model_rejects_non_vision_and_bad_owner() {
        let no_vision = MockTransport::json_only(|_, _, _, _| {
            json_ok(json!({
                "data": [{
                    "id": "Qwen4",
                    "owned_by": "monstarx-studio",
                    "capabilities": { "vision": false }
                }]
            }))
        });
        let svc = LocalServices::with_transport(no_vision, BTreeMap::new());
        assert_eq!(
            svc.studio_model(None).await.unwrap_err().to_string(),
            STUDIO_NO_VISION_TEXT
        );

        let wrong_owner = MockTransport::json_only(|_, _, _, _| {
            json_ok(json!({
                "data": [{ "id": "Qwen4", "owned_by": "other" }]
            }))
        });
        let svc2 = LocalServices::with_transport(wrong_owner, BTreeMap::new());
        assert!(
            svc2.studio_model(None)
                .await
                .unwrap_err()
                .to_string()
                .contains("http://127.0.0.1:8080")
        );
    }

    #[tokio::test]
    async fn ready_handles_packaged_and_health_checks() {
        let transport = MockTransport::json_only(|url, _, _, _| match url {
            "http://127.0.0.1:8178/health" => json_ok(json!({ "status": "ok" })),
            "http://127.0.0.1:9060/health" => {
                json_ok(json!({ "status": "ok", "engine": "comni", "opensky_local": true }))
            }
            _ => Err(LocalServiceError::ConnectFailed("down".into())),
        });
        let mut svc = LocalServices::with_transport(transport, BTreeMap::new());
        assert_eq!(svc.ready(LocalService::Whisper, None).await.unwrap(), None);
        assert_eq!(svc.ready(LocalService::Minicpm, None).await.unwrap(), None);

        let pkg = MockPackagedWhisper::new("http://127.0.0.1:9999", 120.0);
        svc.use_packaged_whisper(Some(pkg));
        assert!(svc.can_preview_speech(500.0));
        assert!(!svc.can_preview_speech(100.0));
        assert_eq!(
            svc.ready(LocalService::Whisper, None).await.unwrap(),
            Some("http://127.0.0.1:9999".to_string())
        );

        let broken = Arc::new(MockPackagedWhisper {
            incomplete: true,
            inference_ms: Mutex::new(0.0),
            spoken: Mutex::new(None),
            start_result: Ok("http://127.0.0.1:9999".into()),
        });
        svc.use_packaged_whisper(Some(broken));
        let err = svc.ready(LocalService::Whisper, None).await.unwrap_err();
        assert!(matches!(err, LocalServiceError::WhisperUnavailable(_)));
        assert_eq!(err.to_string(), WHISPER_MISSING_TEXT);
    }

    #[tokio::test]
    async fn discover_and_local_setup_prefer_recommended_ollama_models() {
        let transport = MockTransport::json_only(|url, body, _, _| match url {
            "http://127.0.0.1:11434/api/tags" => json_ok(json!({
                "models": [
                    { "name": "llama3:8b" },
                    { "name": "qwen3:cloud" },
                    { "name": "remote:1", "remote_host": "https://x.test" },
                    { "name": "qwen3-vl:4b-instruct" },
                    { "name": "qwen3-vl:2b-instruct" }
                ]
            })),
            "http://127.0.0.1:11434/api/show" => {
                let model = body.and_then(|b| b.get("model")).and_then(Value::as_str);
                match model {
                    Some("qwen3-vl:2b-instruct") | Some("qwen3-vl:4b-instruct") => {
                        json_ok(json!({ "capabilities": ["vision"] }))
                    }
                    _ => json_ok(json!({ "capabilities": ["completion"] })),
                }
            }
            "http://127.0.0.1:8080/v1/models" => json_ok(json!({
                "data": [{ "id": "StudioVision", "owned_by": "monstarx-studio" }]
            })),
            "http://127.0.0.1:8178/health" => json_ok(json!({ "status": "ok" })),
            _ => Err(LocalServiceError::ConnectFailed("unused".into())),
        });
        let svc = LocalServices::with_transport(transport, BTreeMap::new());
        let disc = svc.discover(LocalService::Ollama, true).await.unwrap();
        assert_eq!(
            disc.models,
            vec!["llama3:8b", "qwen3-vl:4b-instruct", "qwen3-vl:2b-instruct"]
        );
        assert!(disc.speech);
        assert!(disc.error.is_empty());

        let setup = svc.local_setup().await;
        assert!(setup.speech);
        assert_eq!(setup.ollama, "qwen3-vl:2b-instruct");
        assert_eq!(setup.studio, "StudioVision");
    }

    #[tokio::test]
    async fn transcribe_packaged_auto_rereads_and_sets_audio_ctx() {
        let replies = Mutex::new(VecDeque::from([
            json!({
                "text": "Abré Chrome",
                "language_probabilities": { "pl": 0.45, "es": 0.15, "en": 0.05 }
            }),
            json!({ "text": "Abre Chrome." }),
        ]));
        let transport = MockTransport::with_whisper(
            |_, _, _, _| Err(LocalServiceError::Transport("unexpected json call".into())),
            move |_, _, _, _| {
                let val = replies.lock().unwrap().pop_front().unwrap();
                json_ok(val)
            },
        );
        let mut svc = LocalServices::with_transport(transport.clone(), BTreeMap::new());
        let pkg = MockPackagedWhisper::new("http://127.0.0.1:9123", 450.0);
        pkg.set_spoken(Some("en".to_string()));
        svc.use_packaged_whisper(Some(pkg.clone()));
        svc.expect_languages(&["es-ES", "en-US", "es-MX", "xx-YY"]);
        assert_eq!(svc.own_languages(), &["es".to_string(), "en".to_string()]);

        let wav = make_pcm16_wav(32_000, 16_000, 1, 16);
        let text = svc
            .transcribe(&wav_data_url(&wav), "auto", None, None)
            .await
            .unwrap();
        assert_eq!(text, "Abre Chrome");
        assert_eq!(pkg.spoken().as_deref(), Some("es"));

        let calls = transport.whisper_calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "http://127.0.0.1:9123/inference");
        assert_eq!(calls[0].1.language, "en");
        assert_eq!(calls[0].1.response_format, "verbose_json");
        assert_eq!(calls[0].1.audio_ctx.as_deref(), Some("1024"));
        assert!(calls[0].1.prompt.is_some());
        assert_eq!(calls[1].1.language, "es");
        assert_eq!(calls[1].1.response_format, "json");
        assert!(calls[1].1.prompt.is_none());
        assert_eq!(calls[1].2, WHISPER_TIMEOUT);
    }

    #[tokio::test]
    async fn transcribe_timeout_updates_packaged_inference_ms() {
        let transport = MockTransport::with_whisper(
            |_, _, _, _| Err(LocalServiceError::Transport("unexpected json call".into())),
            |_, _, _, _| {
                Err(LocalServiceError::Timeout {
                    message: "timeout".into(),
                })
            },
        );
        let mut svc = LocalServices::with_transport(transport, BTreeMap::new());
        let pkg = MockPackagedWhisper::new("http://127.0.0.1:9123", 100.0);
        svc.use_packaged_whisper(Some(pkg.clone()));

        let wav = make_pcm16_wav(32_000, 16_000, 1, 16);
        let err = svc
            .transcribe(&wav_data_url(&wav), "en", None, None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("more than 30 seconds"));
        assert_eq!(pkg.inference_ms(), 30_000.0);
    }
}
