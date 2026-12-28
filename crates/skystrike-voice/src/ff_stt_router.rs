//! Pure-Rust port of Freefall's pluggable speech-to-text router (`audio/stt.py`).
//!
//! Supported specs:
//! - `openai:<model>` — OpenAI `/audio/transcriptions` (e.g. `gpt-4o-mini-transcribe`)
//! - `groq:<model>` — any OpenAI-compatible transcription endpoint via `base_urls`
//! - `gemini:<model>` — Google Gemini `generateContent` with inline WAV audio
//! - `whisper-local[:<model>]` — loopback-only local Whisper server (`127.0.0.0/8` or `::1`)
//! - `openai-compatible:<model>` — local or self-hosted OpenAI-compatible server; key is optional
//! - `deepseek:asr` — DeepSeek `/v1/tools/asr` (single model, capped at 120 s per request)
//! - `parakeet:v3`, `canary:180m-flash`, `whisper:small`, `whisper:turbo` — on-device speech models
//! - `off` — refuses every utterance before any audio leaves the machine
//! - `fake:<text>` — returns fixed text growing with audio length (for tests)
//!
//! `stt_language` is an ISO 639-1 code such as `"es"` sent as the transcription `language`
//! (for Gemini, named in its prompt); empty means the service detects the language.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::future::Future;
use std::net::IpAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use reqwest::Url;
use reqwest::multipart::{Form, Part};
use reqwest::redirect::Policy;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

/// Sample rate expected by local Whisper servers; resampling before upload keeps servers simple.
pub const LOCAL_RATE: u32 = 16_000;
/// Vendor prefix for loopback-only local Whisper servers.
pub const LOCAL_VENDOR: &str = "whisper-local";
/// Default model name sent to loopback Whisper servers (whisper.cpp ignores it; faster-whisper uses it).
pub const LOCAL_DEFAULT_MODEL: &str = "whisper-1";
/// Default Gemini STT model when none is specified after `gemini:`.
pub const GEMINI_DEFAULT_MODEL: &str = "gemini-3.5-flash-lite";
/// Output token cap for Gemini transcription requests (includes thinking tokens).
pub const GEMINI_MAX_OUTPUT_TOKENS: u32 = 1024;
/// Base prompt sent to Gemini for verbatim transcription.
pub const GEMINI_PROMPT: &str = "Transcribe this audio verbatim. Return only the spoken words, or an empty string if there is no speech.";
/// Per-request audio duration limit enforced before uploading to DeepSeek ASR.
pub const DEEPSEEK_MAX_SECONDS: f64 = 120.0;
/// Default request timeout for cloud STT endpoints.
pub const REMOTE_TIMEOUT_SECS: f64 = 30.0;
/// Default request timeout for loopback local Whisper servers.
pub const LOCAL_TIMEOUT_SECS: f64 = 60.0;
/// Connect timeout for loopback local Whisper servers.
pub const LOCAL_CONNECT_TIMEOUT_SECS: f64 = 2.0;
/// Default timeout for [`probe_local`].
pub const PROBE_TIMEOUT_SECS: f64 = 1.0;
/// Idle keep-alive pool expiry matching Freefall's shared HTTP helper.
pub const KEEPALIVE_SECS: u64 = 120;
/// User-Agent sent by pooled remote STT clients.
pub const USER_AGENT: &str = "freefall/0.1";
/// Marker replacing scrubbed secrets in error text and logs.
pub const REDACT_MARK: &str = "[redacted]";

/// Human-friendly label for messages referencing the local machine.
pub const THIS_COMPUTER: &str = if cfg!(target_os = "macos") {
    "this Mac"
} else {
    "this computer"
};

/// ISO 639-1 language codes advertised by Freefall's STT docs and UI.
pub const LANGUAGES: &[(&str, &str)] = &[
    ("en", "English"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("pt", "Portuguese"),
    ("ar", "Arabic"),
    ("hi", "Hindi"),
    ("zh", "Chinese"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("ru", "Russian"),
    ("it", "Italian"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("tr", "Turkish"),
    ("uk", "Ukrainian"),
];

/// Display labels for known STT vendors.
pub const VENDOR_LABELS: &[(&str, &str)] = &[
    ("openai", "OpenAI"),
    ("groq", "Groq"),
    ("deepseek", "DeepSeek"),
    ("gemini", "Gemini"),
];

/// Vendors that may run without an API key.
pub const KEYLESS_VENDORS: &[&str] = &["openai-compatible"];

/// Built-in on-device speech model specs handled by local runtimes.
pub const LOCAL_MODEL_SPECS: &[&str] = &[
    "parakeet:v3",
    "canary:180m-flash",
    "whisper:small",
    "whisper:turbo",
];

/// Default API key environment variable lookup table (matches `freefall/config.py`).
pub const DEFAULT_KEY_ENVS: &[(&str, &[&str])] = &[
    ("openai", &["OPENAI_API_KEY"]),
    ("anthropic", &["ANTHROPIC_API_KEY", "CLAUDE_API_KEY"]),
    ("gemini", &["GEMINI_API_KEY", "GOOGLE_API_KEY"]),
    ("openrouter", &["OPENROUTER_API_KEY"]),
    ("deepseek", &["DEEPSEEK_API_KEY"]),
    ("groq", &["GROQ_API_KEY"]),
    ("vercel", &["AI_GATEWAY_API_KEY"]),
    ("openai-compatible", &["OPENAI_COMPATIBLE_API_KEY"]),
    ("ollama", &["OLLAMA_API_KEY"]),
    ("deepgram", &["DEEPGRAM_API_KEY"]),
    ("typesafe", &["TYPESAFE_API_KEY"]),
    ("dashscope", &["DASHSCOPE_API_KEY"]),
    ("dexter", &["FREEFALL_DEXTER_KEY"]),
];

/// Default base URLs per vendor (matches `freefall/config.py`).
pub const DEFAULT_BASE_URLS: &[(&str, &str)] = &[
    ("openai", "https://api.openai.com/v1"),
    ("anthropic", "https://api.anthropic.com/v1"),
    ("gemini", "https://generativelanguage.googleapis.com/v1beta"),
    ("openrouter", "https://openrouter.ai/api/v1"),
    ("deepseek", "https://api.deepseek.com"),
    ("vercel", "https://ai-gateway.vercel.sh/v1"),
    ("ollama", "http://localhost:11434/v1"),
    ("lmstudio", "http://localhost:1234/v1"),
    ("vllm", "http://localhost:8000/v1"),
    ("openai-compatible", "http://localhost:8000/v1"),
    ("whisper-local", "http://127.0.0.1:8178/v1"),
];

const GENERIC_INVALID_ARGUMENT: &str = "request contains an invalid argument";
const MIN_SECRET_LEN: usize = 8;
const CUT_SECRET_LEN: usize = 12;
const MAX_REDACT_SCAN: usize = 64 * 1024;
const SECRET_ENV_SUFFIXES: &[&str] = &["_API_KEY", "_KEY", "_TOKEN", "_SECRET"];
const AUTH_SCHEMES: &[&str] = &[
    "token",
    "apikey",
    "api-key",
    "oauth",
    "digest",
    "negotiate",
    "hawk",
    "mutual",
    "hoba",
    "mac",
    "hmac",
    "aws4-hmac-sha256",
];

static POOLED_CLIENTS: LazyLock<Mutex<HashMap<String, reqwest::Client>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

static DEFAULT_KEY_ENV_SET: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    DEFAULT_KEY_ENVS
        .iter()
        .flat_map(|(_, vars)| vars.iter().copied())
        .collect()
});

fn ends_with_ascii_ignore_case(s: &str, suffix: &[u8]) -> bool {
    s.len() >= suffix.len() && s.as_bytes()[s.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
}

/// Errors returned by the Freefall speech-to-text router and backends.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum SttError {
    /// The configured speech-to-text vendor has no API key.
    #[error("no API key for STT {name}")]
    MissingKey { name: String, vendor_label: String },
    /// A local speech-to-text URL failed loopback validation.
    #[error("{0}")]
    LocalUrl(String),
    /// A local model or loopback Whisper server failed with a short overlay message and log detail.
    #[error("{message}")]
    LocalSpeech { message: String, detail: String },
    /// The recording exceeds the vendor's per-request audio cap; nothing was sent.
    #[error(
        "{vendor_label} speech-to-text takes at most {limit_s:.0} s at a time; this was {ceil_s} s, so nothing was sent",
        ceil_s = seconds.ceil() as u64
    )]
    AudioTooLong {
        vendor_label: String,
        seconds: f64,
        limit_s: f64,
    },
    /// Push to talk is disabled (`stt = "off"`).
    #[error("{0}")]
    SpeechOff(String),
    /// The configured `stt_language` is not a valid ISO 639-1/639-2 code or `auto`.
    #[error("{0}")]
    InvalidLanguage(String),
    /// A configured vendor base URL is invalid.
    #[error("{0}")]
    InvalidBaseUrl(String),
    /// The requested STT spec does not match any supported vendor or local model.
    #[error("unknown STT {0:?}")]
    UnknownSpec(String),
    /// A remote STT endpoint returned an HTTP error status.
    #[error("STT HTTP {status}: {detail}")]
    HttpStatus { status: u16, detail: String },
    /// The response body could not be parsed as JSON.
    #[error("{label} returned invalid JSON")]
    InvalidJson { label: String },
    /// The parsed JSON body was not an object.
    #[error("{label} returned unexpected JSON")]
    UnexpectedJson { label: String },
    /// Gemini hit `finishReason == "MAX_TOKENS"` while transcribing.
    #[error("Gemini cut off the transcription at the output limit")]
    GeminiTruncated,
    /// Network or HTTP client construction failure.
    #[error("STT transport error: {0}")]
    Transport(String),
    /// Generic runtime error.
    #[error("{0}")]
    Runtime(String),
}

impl SttError {
    /// Builds a [`SttError::MissingKey`] deriving `vendor_label` from `name`.
    pub fn missing_key(name: impl Into<String>) -> Self {
        let name = name.into();
        let (vendor, _) = split_spec(&name);
        let label = vendor_label(&vendor).to_string();
        Self::MissingKey {
            name,
            vendor_label: label,
        }
    }

    /// Builds a [`SttError::LocalSpeech`] with a short UI message and optional log detail.
    pub fn local_speech(message: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::LocalSpeech {
            message: message.into(),
            detail: detail.into(),
        }
    }

    /// Returns the detailed log message for [`SttError::LocalSpeech`], else `Display`.
    pub fn detail(&self) -> String {
        match self {
            Self::LocalSpeech { detail, .. } => detail.clone(),
            other => other.to_string(),
        }
    }

    /// Returns the human-friendly vendor label for [`SttError::MissingKey`] or [`SttError::AudioTooLong`].
    pub fn vendor_label(&self) -> Option<&str> {
        match self {
            Self::MissingKey { vendor_label, .. } | Self::AudioTooLong { vendor_label, .. } => {
                Some(vendor_label.as_str())
            }
            _ => None,
        }
    }
}

/// Boxed `Send` future returned by [`SttBackend::transcribe`].
pub type SttFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Callback used by [`LocalTranscription`] to run an on-device ASR model.
pub type LocalTranscribeFn =
    Arc<dyn Fn(&[u8], u32, &str) -> Result<String, SttError> + Send + Sync>;

/// Pluggable speech-to-text backend trait.
pub trait SttBackend: Send + Sync {
    /// Spec or backend identifier (e.g. `"openai:gpt-4o-mini-transcribe"`, `"fake"`, `"off"`).
    fn name(&self) -> &str;

    /// True when every utterance would be refused for want of an API key.
    fn key_missing(&self) -> bool {
        false
    }

    /// Wall-clock duration in milliseconds of the most recent transcription call.
    fn last_ms(&self) -> f64 {
        0.0
    }

    /// Transcribes mono 16-bit little-endian PCM at sample rate `rate` Hz.
    fn transcribe<'a>(
        &'a self,
        pcm: &'a [u8],
        rate: u32,
    ) -> SttFuture<'a, Result<String, SttError>>;
}

/// True when `stt` would refuse every utterance for want of a key.
///
/// Local, scripted, `off`, and keyless backends return `false`. Backends check
/// the same `key_missing()` inside `transcribe()`, so pre-flight checks and runtime
/// behavior never disagree.
pub fn missing_key(stt: &dyn SttBackend) -> bool {
    stt.key_missing()
}

/// Returns the display label for a vendor (e.g. `"openai"` -> `"OpenAI"`), or `vendor` itself.
pub fn vendor_label(vendor: &str) -> &str {
    VENDOR_LABELS
        .iter()
        .find(|(k, _)| *k == vendor)
        .map(|(_, v)| *v)
        .unwrap_or(vendor)
}

/// True when `vendor` may be called without an API key.
pub fn is_keyless_vendor(vendor: &str) -> bool {
    KEYLESS_VENDORS.contains(&vendor)
}

/// Splits `"vendor:model"` into `(lowercased_vendor, trimmed_model)`.
///
/// When no `:` is present, returns `(trimmed_lowercased_spec, "")`.
pub fn split_spec(spec: &str) -> (String, String) {
    match spec.split_once(':') {
        Some((vendor, rest)) => (vendor.trim().to_ascii_lowercase(), rest.trim().to_string()),
        None => (spec.trim().to_ascii_lowercase(), String::new()),
    }
}

/// Normalizes a spoken-language code (`"es"`, `"ES"`, `"pt-BR"`, `"pt_BR"` -> `"es"`, `"pt"`).
///
/// Empty string, `None`, `"auto"`, and `"detect"` normalize to `""` (auto-detect).
pub fn normalize_language(code: Option<&str>) -> Result<String, SttError> {
    let trimmed = code.unwrap_or("").trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("auto")
        || trimmed.eq_ignore_ascii_case("detect")
    {
        return Ok(String::new());
    }
    let base = trimmed.split(['-', '_']).next().unwrap_or("");
    let valid = (2..=3).contains(&base.len()) && base.bytes().all(|b| b.is_ascii_alphabetic());
    if !valid {
        return Err(SttError::InvalidLanguage(format!(
            "unknown language {:?}: use an ISO 639-1 code such as es, fr or pt-BR, or auto",
            code.unwrap_or("")
        )));
    }
    Ok(base.to_ascii_lowercase())
}

/// Returns the English display name for a normalized ISO 639-1 code, or the code itself.
pub fn language_name(code: Option<&str>) -> Result<String, SttError> {
    let base = normalize_language(code)?;
    Ok(LANGUAGES
        .iter()
        .find(|(k, _)| *k == base)
        .map(|(_, name)| (*name).to_string())
        .unwrap_or(base))
}

/// True when `spec` names a built-in on-device speech model.
pub fn is_local(spec: &str) -> bool {
    LOCAL_MODEL_SPECS.contains(&spec)
}

/// True when speech-to-text stays on this computer (loopback Whisper or on-device model).
pub fn voice_stays_local(stt_spec: &str) -> bool {
    split_spec(stt_spec).0 == LOCAL_VENDOR || is_local(stt_spec)
}

/// Duration in seconds of 16-bit mono PCM audio at sample rate `rate` Hz.
pub fn pcm_seconds(pcm: &[u8], rate: u32) -> f64 {
    if rate > 0 {
        pcm.len() as f64 / (2.0 * rate as f64)
    } else {
        0.0
    }
}

/// Wraps mono 16-bit little-endian PCM samples in a standard 44-byte RIFF/WAVE header.
pub fn pcm_to_wav(pcm: &[u8], rate: u32) -> Vec<u8> {
    let data_len = u32::try_from(pcm.len()).unwrap_or(u32::MAX);
    let riff_len = 36u32.saturating_add(data_len);
    let byte_rate = rate.saturating_mul(2);

    let mut out = Vec::with_capacity(44usize.saturating_add(pcm.len()));
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM format = 1
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align (1 ch * 2 bytes)
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm);
    out
}

/// Linearly resamples mono 16-bit little-endian PCM from `src_rate` to `dst_rate`.
///
/// Mirrors `freefall/src/freefall/audio/sources.py:resample`:
/// - exact integer decimation fast path when `src_rate > dst_rate && src_rate % dst_rate == 0`,
/// - exact 3:2 fast path (e.g. 24 kHz -> 16 kHz) with truncation-toward-zero midpoints,
/// - general linear interpolation fallback.
pub fn resample_pcm16_mono(pcm: &[u8], src_rate: u32, dst_rate: u32) -> Vec<u8> {
    if src_rate == dst_rate {
        return pcm.to_vec();
    }
    if src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    let sample_count = pcm.len() / 2;
    if sample_count == 0 {
        return Vec::new();
    }
    let chunks = pcm[..sample_count * 2].as_chunks::<2>().0;
    let out_len = ((sample_count as u128 * dst_rate as u128) / src_rate as u128) as usize;
    let mut out = Vec::with_capacity(out_len * 2);

    if src_rate > dst_rate && src_rate.is_multiple_of(dst_rate) {
        let step = (src_rate / dst_rate) as usize;
        for i in 0..out_len {
            out.extend_from_slice(&chunks[i * step]);
        }
        return out;
    }

    if 2 * src_rate as u64 == 3 * dst_rate as u64 {
        let mut produced = 0usize;
        let mut idx = 0usize;
        while produced < out_len && idx < chunks.len() {
            // Each triple yields its first sample and the midpoint of the other two.
            out.extend_from_slice(&chunks[idx]);
            produced += 1;
            if produced < out_len && idx + 2 < chunks.len() {
                let mid = (i16::from_le_bytes(chunks[idx + 1]) as i32
                    + i16::from_le_bytes(chunks[idx + 2]) as i32)
                    / 2;
                out.extend_from_slice(&(mid as i16).to_le_bytes());
                produced += 1;
            }
            idx += 3;
        }
        while produced < out_len {
            out.extend_from_slice(&0i16.to_le_bytes());
            produced += 1;
        }
        return out;
    }

    let src_f = src_rate as f64;
    let dst_f = dst_rate as f64;
    for i in 0..out_len {
        let pos = (i as f64) * src_f / dst_f;
        let j = pos as usize;
        let frac = pos - j as f64;
        let a = if j < chunks.len() {
            i16::from_le_bytes(chunks[j]) as f64
        } else {
            0.0
        };
        let b = if j + 1 < chunks.len() {
            i16::from_le_bytes(chunks[j + 1]) as f64
        } else {
            a
        };
        let interp = (a + (b - a) * frac).clamp(i16::MIN as f64, i16::MAX as f64) as i16;
        out.extend_from_slice(&interp.to_le_bytes());
    }
    out
}

/// Validates that `url` points at a literal loopback address (`127.0.0.0/8` or `::1`).
///
/// Rejects hostnames such as `"localhost"` (which `/etc/hosts` could redirect), non-loopback
/// IP addresses, IPv4-mapped IPv6 addresses, schemes other than `http`/`https`, and userinfo.
pub fn loopback_url(url: &str) -> Result<String, SttError> {
    let parsed = Url::parse(url)
        .map_err(|_| SttError::LocalUrl(format!("bad local speech-to-text URL {url:?}")))?;
    let scheme = parsed.scheme();
    let host_raw = parsed.host_str().unwrap_or("");
    if (scheme != "http" && scheme != "https") || host_raw.is_empty() {
        return Err(SttError::LocalUrl(format!(
            "local speech-to-text URL must be http://127.0.0.1:PORT/v1, got {url:?}"
        )));
    }
    let ip_str = host_raw
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host_raw);
    let is_loopback = ip_str
        .parse::<IpAddr>()
        .map(|addr| addr.is_loopback())
        .unwrap_or(false);
    if !is_loopback {
        return Err(SttError::LocalUrl(format!(
            "local speech-to-text must listen on 127.0.0.1 ({THIS_COMPUTER} only), got host {ip_str:?}"
        )));
    }
    if has_authority_userinfo(url, &parsed) {
        return Err(SttError::LocalUrl(
            "local speech-to-text URL must not carry a user name or password".to_string(),
        ));
    }
    Ok(parsed.as_str().trim_end_matches('/').to_string())
}

fn has_authority_userinfo(raw: &str, parsed: &Url) -> bool {
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return true;
    }
    if let Some((_, rest)) = raw.split_once("://") {
        let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        return rest[..authority_end].contains('@');
    }
    false
}

/// Formats `url` as `scheme://host[:port]/path`, stripping userinfo, query, and fragment.
///
/// Returns `"(URL hidden)"` if `url` does not parse with a host.
pub fn safe_url(url: &str) -> String {
    let Ok(parsed) = Url::parse(url) else {
        return "(URL hidden)".to_string();
    };
    let Some(host_raw) = parsed.host_str() else {
        return "(URL hidden)".to_string();
    };
    if host_raw.is_empty() {
        return "(URL hidden)".to_string();
    }
    let ip_bare = host_raw
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host_raw);
    let host = if ip_bare.contains(':') {
        format!("[{ip_bare}]")
    } else {
        ip_bare.to_string()
    };
    let port = parsed.port().map(|p| format!(":{p}")).unwrap_or_default();
    let path = parsed.path().trim_end_matches('/');
    format!("{}://{host}{port}{path}", parsed.scheme())
}

/// Returns `scheme://host[:port]` (origin) with trailing slash for probe fallback.
fn url_origin(url: &Url) -> String {
    let host_raw = url.host_str().unwrap_or("");
    let ip_bare = host_raw
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host_raw);
    let host = if ip_bare.contains(':') {
        format!("[{ip_bare}]")
    } else {
        ip_bare.to_string()
    };
    let port = url.port().map(|p| format!(":{p}")).unwrap_or_default();
    format!("{}://{host}{port}/", url.scheme())
}

/// Returns `scheme://host[:port]` without path for client pooling.
fn pool_key(base_url: &str) -> String {
    match Url::parse(base_url) {
        Ok(u) if u.host_str().is_some() => url_origin(&u),
        _ => base_url.to_string(),
    }
}

/// True when `url` targets a loopback address (`localhost`, `127.0.0.0/8`, `::1`).
fn is_loopback_host(host: &str) -> bool {
    let bare = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host);
    if bare.eq_ignore_ascii_case("localhost") || ends_with_ascii_ignore_case(bare, b".localhost") {
        return true;
    }
    bare.parse::<IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

/// Sanitizes a refused speech setting's reason for logs and UI error display.
///
/// Reduces `raw_url` (quoted or bare) and any credential-bearing URL in `detail` to
/// [`safe_url`], then scrubs configured secrets and token shapes via [`redact_text`].
pub fn setting_detail(detail: &str, raw_url: &str, extra_secrets: &[String]) -> String {
    let mut out = detail.to_string();
    if !raw_url.is_empty() {
        let safe = safe_url(raw_url);
        let debug_raw = format!("{raw_url:?}");
        let debug_safe = format!("{safe:?}");
        out = out.replace(&debug_raw, &debug_safe).replace(raw_url, &safe);
    }
    out = scrub_credential_urls_in_text(&out);
    redact_text(&out, extra_secrets)
}

fn scrub_credential_urls_in_text(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < bytes.len() {
        if let Some((start, end)) = find_scheme_url_at(text, i) {
            out.push_str(&text[i..start]);
            let candidate = &text[start..end];
            if candidate.contains('@') || candidate.contains('?') || candidate.contains('#') {
                out.push_str(&safe_url(candidate));
            } else {
                out.push_str(candidate);
            }
            i = end;
        } else {
            let ch = text[i..].chars().next().unwrap_or('\0');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn find_scheme_url_at(text: &str, pos: usize) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    if pos >= bytes.len() || !bytes[pos].is_ascii_alphabetic() {
        return None;
    }
    if pos > 0 {
        let prev = bytes[pos - 1];
        if prev.is_ascii_alphanumeric() || prev == b'_' {
            return None;
        }
    }
    let mut j = pos + 1;
    while j < bytes.len()
        && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'+' | b'.' | b'-'))
    {
        j += 1;
    }
    if j + 3 > bytes.len() || &bytes[j..j + 3] != b"://" {
        return None;
    }
    let mut end = j + 3;
    while end < bytes.len() {
        let b = bytes[end];
        if b.is_ascii_whitespace() || matches!(b, b'\'' | b'"' | b'<' | b'>') {
            break;
        }
        end += 1;
    }
    if end == j + 3 {
        return None;
    }
    Some((pos, end))
}

fn percent_encode_secret(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(hex_upper(b >> 4));
            out.push(hex_upper(b & 0x0f));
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

fn is_key_shaped(value: &str) -> bool {
    if value.len() < 16 {
        return false;
    }
    let mut has_digit = false;
    let mut has_alpha = false;
    for b in value.bytes() {
        if b.is_ascii_digit() {
            has_digit = true;
        } else if b.is_ascii_alphabetic() {
            has_alpha = true;
        } else if !matches!(b, b'.' | b'_' | b'~' | b'+' | b'/' | b'=' | b'-') {
            return false;
        }
    }
    has_digit && has_alpha
}

fn collect_secret_values(extra: &[String]) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut push_secret = |raw: &str| {
        for v in [raw, raw.trim()] {
            if v.len() >= MIN_SECRET_LEN {
                seen.insert(v.to_string());
                let enc = percent_encode_secret(v);
                if enc.len() >= MIN_SECRET_LEN {
                    seen.insert(enc);
                }
            }
        }
    };

    for s in extra {
        push_secret(s);
    }

    for (k, v) in std::env::vars() {
        if DEFAULT_KEY_ENV_SET.contains(k.as_str())
            || SECRET_ENV_SUFFIXES
                .iter()
                .any(|suf| ends_with_ascii_ignore_case(&k, suf.as_bytes()))
        {
            push_secret(&v);
        }
    }

    let mut out: Vec<String> = seen.into_iter().collect();
    out.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    out
}

fn replace_ascii_case_insensitive(
    text: &str,
    needle_lower: &str,
    replacement: &str,
) -> Option<String> {
    if needle_lower.is_empty() {
        return None;
    }
    if !text.is_ascii() && needle_lower.is_ascii() {
        // Fall back to char-safe lowercase scan when text has non-ASCII UTF-8.
        let lowered = text.to_lowercase();
        if !lowered.contains(needle_lower) {
            return None;
        }
        let mut out = String::with_capacity(text.len());
        let mut src_idx = 0usize;
        let mut low_idx = 0usize;
        let n_len = needle_lower.len();
        while let Some(rel) = lowered[low_idx..].find(needle_lower) {
            let match_low = low_idx + rel;
            // Only replace when byte offsets align cleanly on char boundaries.
            if text.is_char_boundary(match_low) && text.is_char_boundary(match_low + n_len) {
                out.push_str(&text[src_idx..match_low]);
                out.push_str(replacement);
                src_idx = match_low + n_len;
                low_idx = match_low + n_len;
            } else {
                out.push_str(&text[src_idx..]);
                return Some(out);
            }
        }
        out.push_str(&text[src_idx..]);
        return Some(out);
    }

    let n_bytes = needle_lower.as_bytes();
    let t_bytes = text.as_bytes();
    if n_bytes.len() > t_bytes.len() {
        return None;
    }
    let mut out: Option<String> = None;
    let mut start = 0usize;
    let mut i = 0usize;
    while i + n_bytes.len() <= t_bytes.len() {
        if t_bytes[i..i + n_bytes.len()].eq_ignore_ascii_case(n_bytes) {
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
            buf.push_str(&text[start..i]);
            buf.push_str(replacement);
            i += n_bytes.len();
            start = i;
        } else {
            i += 1;
        }
    }
    if let Some(mut buf) = out {
        buf.push_str(&text[start..]);
        Some(buf)
    } else {
        None
    }
}

fn scrub_cut_secret(text: &str, value: &str) -> Option<String> {
    if value.len() < CUT_SECRET_LEN {
        return None;
    }
    let head = &value[..CUT_SECRET_LEN];
    let tail = &value[value.len() - CUT_SECRET_LEN..];
    if !text.contains(head) && !text.contains(tail) {
        return None;
    }
    let mut out = text.to_string();

    let mut search_from = 0usize;
    while let Some(rel) = out[search_from..].find(head) {
        let i = search_from + rel;
        let mut j = i + CUT_SECRET_LEN;
        let ob = out.as_bytes();
        let vb = value.as_bytes();
        while j < ob.len() && j - i < vb.len() && ob[j] == vb[j - i] {
            j += 1;
        }
        out.replace_range(i..j, REDACT_MARK);
        search_from = i + REDACT_MARK.len();
    }

    let mut search_from = 0usize;
    while let Some(rel) = out[search_from..].find(tail) {
        let i = search_from + rel;
        let mut j = i;
        let mut k = value.len() - CUT_SECRET_LEN;
        let ob = out.as_bytes();
        let vb = value.as_bytes();
        while j > 0 && k > 0 && ob[j - 1] == vb[k - 1] {
            j -= 1;
            k -= 1;
        }
        out.replace_range(j..i + CUT_SECRET_LEN, REDACT_MARK);
        search_from = j + REDACT_MARK.len();
    }

    Some(out)
}

fn scrub_url_userinfo_tokens(text: &str) -> String {
    if !text.contains("://") {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    let bytes = text.as_bytes();
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let token = &text[start..i];
        if let Some(scheme_pos) = token.find("://")
            && let Some(at_pos) = token.rfind('@')
            && at_pos >= scheme_pos + 3
        {
            out.push_str(&token[..scheme_pos + 3]);
            out.push_str(REDACT_MARK);
            out.push_str(&token[at_pos..]);
            continue;
        }
        out.push_str(token);
    }
    out
}

fn is_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'~' | b'+' | b'/' | b'=' | b'-')
}

fn is_header_value_stop(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b'"' | b'\'' | b',' | b';' | b'&' | b'}' | b'<' | b'>')
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn scrub_auth_schemes(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let mut matched = false;
        if i == 0 || !is_word_byte(bytes[i - 1]) {
            for scheme in ["Bearer", "Basic"] {
                let s_len = scheme.len();
                if i + s_len < bytes.len()
                    && bytes[i..i + s_len].eq_ignore_ascii_case(scheme.as_bytes())
                    && bytes[i + s_len].is_ascii_whitespace()
                {
                    let mut ws_end = i + s_len;
                    while ws_end < bytes.len() && bytes[ws_end].is_ascii_whitespace() {
                        ws_end += 1;
                    }
                    let mut tok_end = ws_end;
                    while tok_end < bytes.len() && is_token_char(bytes[tok_end]) {
                        tok_end += 1;
                    }
                    if tok_end - ws_end >= 6 {
                        out.push_str(&text[i..ws_end]);
                        out.push_str(REDACT_MARK);
                        i = tok_end;
                        matched = true;
                        break;
                    }
                }
            }
        }
        if !matched {
            let ch = text[i..].chars().next().unwrap_or('\0');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn scrub_query_secrets(text: &str) -> String {
    const KEYS: &[&str] = &[
        "x-amz-security-token",
        "x-amz-credential",
        "x-amz-signature",
        "x-goog-credential",
        "x-goog-signature",
        "access_token",
        "access-token",
        "api_key",
        "api-key",
        "apikey",
        "signature",
        "token",
        "secret",
        "key",
        "sig",
    ];
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let mut matched = false;
        if matches!(bytes[i], b'?' | b'&' | b';') {
            let after = i + 1;
            for key in KEYS {
                let k_len = key.len();
                if after + k_len < bytes.len()
                    && bytes[after..after + k_len].eq_ignore_ascii_case(key.as_bytes())
                    && bytes[after + k_len] == b'='
                {
                    let val_start = after + k_len + 1;
                    let mut val_end = val_start;
                    while val_end < bytes.len()
                        && !bytes[val_end].is_ascii_whitespace()
                        && !matches!(bytes[val_end], b'&' | b'"' | b'\'' | b'<' | b'>')
                    {
                        val_end += 1;
                    }
                    if val_end > val_start {
                        out.push_str(&text[i..val_start]);
                        out.push_str(REDACT_MARK);
                        i = val_end;
                        matched = true;
                        break;
                    }
                }
            }
        }
        if !matched {
            let ch = text[i..].chars().next().unwrap_or('\0');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn scrub_header_secrets(text: &str) -> String {
    const HEADERS: &[&str] = &[
        "x-goog-api-key",
        "x-api-key",
        "authorization",
        "access_token",
        "access-token",
        "api_key",
        "api-key",
        "apikey",
    ];
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let mut matched = false;
        if i == 0 || !is_word_byte(bytes[i - 1]) {
            for name in HEADERS {
                let n_len = name.len();
                if i + n_len < bytes.len()
                    && bytes[i..i + n_len].eq_ignore_ascii_case(name.as_bytes())
                {
                    let mut p = i + n_len;
                    if p < bytes.len() && matches!(bytes[p], b'"' | b'\'') {
                        p += 1;
                    }
                    while p < bytes.len() && bytes[p].is_ascii_whitespace() {
                        p += 1;
                    }
                    if p < bytes.len() && matches!(bytes[p], b':' | b'=') {
                        p += 1;
                        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
                            p += 1;
                        }
                        if p < bytes.len() && matches!(bytes[p], b'"' | b'\'') {
                            p += 1;
                        }
                        let mut val_start = p;
                        let is_auth = *name == "authorization";
                        let mut unknown_auth_scheme = false;
                        if is_auth {
                            let rest_bytes = &bytes[val_start..];
                            if let Some(scheme) = AUTH_SCHEMES.iter().find(|s| {
                                rest_bytes.len() >= s.len()
                                    && rest_bytes[..s.len()].eq_ignore_ascii_case(s.as_bytes())
                            }) {
                                let after_scheme = val_start + scheme.len();
                                if after_scheme < bytes.len()
                                    && bytes[after_scheme].is_ascii_whitespace()
                                {
                                    val_start = after_scheme;
                                    while val_start < bytes.len()
                                        && bytes[val_start].is_ascii_whitespace()
                                    {
                                        val_start += 1;
                                    }
                                } else {
                                    unknown_auth_scheme = true;
                                }
                            } else if rest_bytes.len() >= 6
                                && rest_bytes[..6].eq_ignore_ascii_case(b"bearer")
                            {
                                if val_start + 6 < bytes.len()
                                    && bytes[val_start + 6].is_ascii_whitespace()
                                {
                                    // Handled by scrub_auth_schemes.
                                    break;
                                }
                                unknown_auth_scheme = true;
                            } else if rest_bytes.len() >= 5
                                && rest_bytes[..5].eq_ignore_ascii_case(b"basic")
                            {
                                if val_start + 5 < bytes.len()
                                    && bytes[val_start + 5].is_ascii_whitespace()
                                {
                                    // Handled by scrub_auth_schemes.
                                    break;
                                }
                                unknown_auth_scheme = true;
                            } else {
                                unknown_auth_scheme = true;
                            }
                        }
                        let mut val_end = val_start;
                        if unknown_auth_scheme {
                            while val_end < bytes.len()
                                && !matches!(bytes[val_end], b'\r' | b'\n' | b'"' | b'\'')
                            {
                                val_end += 1;
                            }
                        } else {
                            while val_end < bytes.len() && !is_header_value_stop(bytes[val_end]) {
                                val_end += 1;
                            }
                        }
                        if val_end - val_start >= 6 {
                            out.push_str(&text[i..val_start]);
                            out.push_str(REDACT_MARK);
                            i = val_end;
                            matched = true;
                            break;
                        }
                    }
                }
            }
        }
        if !matched {
            let ch = text[i..].chars().next().unwrap_or('\0');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn scrub_token_shapes(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if (i == 0 || !is_word_byte(bytes[i - 1]))
            && let Some(end) = match_token_shape_at(bytes, i)
        {
            out.push_str(REDACT_MARK);
            i = end;
            continue;
        }
        let ch = text[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn match_token_shape_at(bytes: &[u8], i: usize) -> Option<usize> {
    let rest = &bytes[i..];
    // OpenAI / OpenRouter / Anthropic / DashScope keys: sk-...
    if rest.starts_with(b"sk-") {
        let mut j = i + 3;
        while j < bytes.len()
            && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'_' | b'-'))
        {
            j += 1;
        }
        if j - (i + 3) >= 8 {
            return Some(j);
        }
    }
    // Groq keys: gsk_...
    if rest.starts_with(b"gsk_") {
        let mut j = i + 4;
        while j < bytes.len()
            && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'_' | b'-'))
        {
            j += 1;
        }
        if j - (i + 4) >= 8 {
            return Some(j);
        }
    }
    // Slack tokens: xox[abposr]-...
    if rest.len() > 5
        && rest.starts_with(b"xox")
        && matches!(rest[3], b'a' | b'b' | b'p' | b'o' | b's' | b'r')
        && rest[4] == b'-'
    {
        let mut j = i + 5;
        while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'-') {
            j += 1;
        }
        if j - (i + 5) >= 8 {
            return Some(j);
        }
    }
    // Vercel AI Gateway keys: vck_...
    if rest.starts_with(b"vck_") {
        let mut j = i + 4;
        while j < bytes.len()
            && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'_' | b'-'))
        {
            j += 1;
        }
        if j - (i + 4) >= 16 {
            return Some(j);
        }
    }
    // Google API keys: AIza...
    if rest.starts_with(b"AIza") {
        let mut j = i + 4;
        while j < bytes.len()
            && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'_' | b'-'))
        {
            j += 1;
        }
        if j - (i + 4) >= 30 {
            return Some(j);
        }
    }
    // JWT: eyJ<8+>.<4+>.<4+>
    if rest.starts_with(b"eyJ") {
        let mut j = i + 3;
        while j < bytes.len()
            && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'_' | b'-'))
        {
            j += 1;
        }
        if j - (i + 3) >= 8 && j < bytes.len() && bytes[j] == b'.' {
            let p2_start = j + 1;
            let mut p2 = p2_start;
            while p2 < bytes.len()
                && (bytes[p2].is_ascii_alphanumeric() || matches!(bytes[p2], b'_' | b'-'))
            {
                p2 += 1;
            }
            if p2 - p2_start >= 4 && p2 < bytes.len() && bytes[p2] == b'.' {
                let p3_start = p2 + 1;
                let mut p3 = p3_start;
                while p3 < bytes.len()
                    && (bytes[p3].is_ascii_alphanumeric() || matches!(bytes[p3], b'_' | b'-'))
                {
                    p3 += 1;
                }
                if p3 - p3_start >= 4 {
                    return Some(p3);
                }
            }
        }
    }
    None
}

/// Scrubs configured secrets, URL credentials, auth headers, query keys, and token shapes.
///
/// Scans at most `MAX_REDACT_SCAN` bytes, matching `freefall/src/freefall/redact.py`.
pub fn redact_text(text: &str, extra_secrets: &[String]) -> String {
    if text.is_empty() {
        return String::new();
    }
    let slice = if text.len() > MAX_REDACT_SCAN {
        let mut end = MAX_REDACT_SCAN;
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        &text[..end]
    } else {
        text
    };

    let secrets = collect_secret_values(extra_secrets);
    let mut out = slice.to_string();
    let mut low_owned = String::new();
    for secret in &secrets {
        let needle = if out.is_ascii() && secret.is_ascii() {
            secret.as_str()
        } else {
            low_owned.clear();
            low_owned.extend(secret.chars().flat_map(char::to_lowercase));
            low_owned.as_str()
        };
        if let Some(updated) = replace_ascii_case_insensitive(&out, needle, REDACT_MARK) {
            out = updated;
        }
    }
    for secret in &secrets {
        if is_key_shaped(secret)
            && let Some(updated) = scrub_cut_secret(&out, secret)
        {
            out = updated;
        }
    }
    out = scrub_url_userinfo_tokens(&out);
    out = scrub_auth_schemes(&out);
    out = scrub_query_secrets(&out);
    out = scrub_header_secrets(&out);
    out = scrub_token_shapes(&out);
    out
}

/// Extracts a concise error message from an HTTP error body, scrubs credentials, then truncates.
///
/// Scrubbing runs BEFORE truncation so a secret can never be left half-visible at `limit`.
pub fn safe_error_text(body: &[u8], limit: usize, extra_secrets: &[String]) -> String {
    let mut text = String::from_utf8_lossy(body).into_owned();
    if let Ok(data) = serde_json::from_str::<Value>(&text) {
        let mut err = match &data {
            Value::Object(map) => map.get("error").unwrap_or(&data),
            _ => &data,
        };
        if let Value::Array(items) = err
            && let Some(first @ Value::Object(map)) = items.first()
        {
            err = map.get("error").unwrap_or(first);
        }
        if let Value::Object(map) = err {
            let msg = map
                .get("message")
                .or_else(|| map.get("type"))
                .or_else(|| map.get("status"))
                .map(json_scalar_or_compact)
                .unwrap_or_else(|| err.to_string());
            text = msg;
            if let Some(code_val) = map.get("code").or_else(|| map.get("status")) {
                let code_str = match code_val {
                    Value::String(s) => Some(s.clone()),
                    Value::Number(n) => Some(n.to_string()),
                    _ => None,
                };
                if let Some(code) = code_str
                    && !text.contains(&code)
                {
                    text = format!("{text} ({code})");
                }
            }
        } else {
            text = json_scalar_or_compact(err);
        }
    }
    let scrubbed = redact_text(&text, extra_secrets);
    scrubbed.chars().take(limit).collect()
}

fn json_scalar_or_compact(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Null => "null".to_string(),
        other => other.to_string(),
    }
}

fn parse_json_object(body: &[u8], label: &str) -> Result<serde_json::Map<String, Value>, SttError> {
    let value: Value = serde_json::from_slice(body).map_err(|_| SttError::InvalidJson {
        label: label.to_string(),
    })?;
    match value {
        Value::Object(map) => Ok(map),
        _ => Err(SttError::UnexpectedJson {
            label: label.to_string(),
        }),
    }
}

/// Lowest-latency Gemini `thinkingConfig` parameter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GeminiThinking {
    Budget(u32),
    Level(String),
}

impl GeminiThinking {
    /// Serializes to Gemini's `generationConfig.thinkingConfig` JSON object.
    pub fn to_json(&self) -> Value {
        match self {
            Self::Budget(n) => json!({ "thinkingBudget": n }),
            Self::Level(level) => json!({ "thinkingLevel": level }),
        }
    }
}

/// Computes the lowest-latency Gemini thinking setting for transcription.
///
/// Mirrors `freefall/src/freefall/providers/gemini.py:default_thinking`:
/// - Gemini 4+ (except live/image/tts/embedding/decision): `thinkingLevel: "low"`
/// - Non-Flash Gemini 2/3 (e.g. Pro): `None` (model default)
/// - Gemini 2.x Flash: `thinkingBudget: 0`
/// - Gemini 3.8+ Flash: `thinkingLevel: "low"`
/// - Other Gemini 3.x Flash: `thinkingLevel: "minimal"`
pub fn gemini_default_thinking(model: &str) -> Option<GeminiThinking> {
    let (major, minor) = parse_gemini_version(model);
    if major >= 4 {
        if ["live", "image", "tts", "embedding", "decision"]
            .iter()
            .any(|tag| model.contains(tag))
        {
            return None;
        }
        return Some(GeminiThinking::Level("low".to_string()));
    }
    if !model.contains("flash") {
        return None;
    }
    if major < 3 {
        return Some(GeminiThinking::Budget(0));
    }
    if major == 3 && minor >= 8 {
        return Some(GeminiThinking::Level("low".to_string()));
    }
    Some(GeminiThinking::Level("minimal".to_string()))
}

fn parse_gemini_version(model: &str) -> (u32, u32) {
    let bytes = model.as_bytes();
    let needle = b"gemini-";
    if let Some(pos) = bytes.windows(needle.len()).position(|w| w == needle) {
        let mut i = pos + needle.len();
        let maj_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i > maj_start {
            let major = model[maj_start..i].parse::<u32>().unwrap_or(2);
            let mut minor = 0u32;
            if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                let min_start = i + 1;
                let mut j = min_start;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                minor = model[min_start..j].parse::<u32>().unwrap_or(0);
            }
            return (major, minor);
        }
    }
    (2, 0)
}

/// True when an HTTP 400 error message rejects the Gemini thinking configuration.
///
/// Matches `freefall/src/freefall/providers/gemini.py:is_thinking_rejection`.
pub fn is_thinking_rejection(err_text: &str) -> bool {
    if !err_text.contains("HTTP 400") {
        return false;
    }
    let raw_lower = err_text.to_lowercase();
    let trimmed = raw_lower.trim_end();
    // Strip a single trailing parenthesized error code such as " (400)".
    let lower = if let Some(without_close) = trimmed.strip_suffix(')') {
        if let Some(open_idx) = without_close.rfind('(') {
            let inner = &without_close[open_idx + 1..];
            if !inner.contains('(') && !inner.contains(')') {
                without_close[..open_idx].trim_end()
            } else {
                trimmed
            }
        } else {
            trimmed
        }
    } else {
        trimmed
    };
    lower.contains("think")
        || lower
            .trim_end()
            .trim_end_matches('.')
            .ends_with(GENERIC_INVALID_ARGUMENT)
}

/// Parses Gemini `generateContent` JSON candidates into the first non-empty transcript.
///
/// Ignores `thought: true` parts and fails with [`SttError::GeminiTruncated`] if a
/// candidate (or the whole reply with no text) hit `finishReason == "MAX_TOKENS"`.
pub fn parse_gemini_response(data: &serde_json::Map<String, Value>) -> Result<String, SttError> {
    let Some(candidates) = data.get("candidates").and_then(Value::as_array) else {
        return Ok(String::new());
    };
    let mut cut = false;
    for candidate in candidates {
        let Some(cand_obj) = candidate.as_object() else {
            continue;
        };
        let is_max_tokens = cand_obj
            .get("finishReason")
            .and_then(Value::as_str)
            .is_some_and(|r| r == "MAX_TOKENS");
        cut = cut || is_max_tokens;
        let parts = cand_obj
            .get("content")
            .and_then(Value::as_object)
            .and_then(|c| c.get("parts"))
            .and_then(Value::as_array);
        let mut combined = String::new();
        if let Some(parts) = parts {
            for part in parts {
                let Some(part_obj) = part.as_object() else {
                    continue;
                };
                let is_thought = part_obj
                    .get("thought")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if is_thought {
                    continue;
                }
                if let Some(text) = part_obj.get("text").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    combined.push_str(text);
                }
            }
        }
        let text = combined.trim();
        if !text.is_empty() {
            if is_max_tokens {
                return Err(SttError::GeminiTruncated);
            }
            return Ok(text.to_string());
        }
    }
    if cut {
        return Err(SttError::GeminiTruncated);
    }
    Ok(String::new())
}

fn pooled_remote_client(base_url: &str) -> Result<reqwest::Client, SttError> {
    let key = pool_key(base_url);
    {
        let guard = POOLED_CLIENTS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.get(&key) {
            return Ok(existing.clone());
        }
    }
    let loopback = Url::parse(base_url)
        .ok()
        .and_then(|u| u.host_str().map(is_loopback_host))
        .unwrap_or(false);
    let mut builder = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .pool_idle_timeout(Duration::from_secs(KEEPALIVE_SECS));
    if loopback {
        builder = builder.no_proxy();
    }
    let client = builder
        .build()
        .map_err(|e| SttError::Transport(redact_text(&e.to_string(), &[])))?;
    let mut guard = POOLED_CLIENTS.lock().unwrap_or_else(|e| e.into_inner());
    let entry = guard.entry(key).or_insert_with(|| client.clone());
    Ok(entry.clone())
}

fn build_local_client(timeout_s: f64, connect_timeout_s: f64) -> Result<reqwest::Client, SttError> {
    reqwest::Client::builder()
        .no_proxy()
        .redirect(Policy::none())
        .connect_timeout(Duration::from_secs_f64(connect_timeout_s.max(0.05)))
        .timeout(Duration::from_secs_f64(timeout_s.max(0.05)))
        .build()
        .map_err(|e| SttError::Transport(redact_text(&e.to_string(), &[])))
}

fn load_ms_atomic(slot: &AtomicU64) -> f64 {
    f64::from_bits(slot.load(Ordering::Relaxed))
}

fn store_ms_atomic(slot: &AtomicU64, ms: f64) {
    slot.store(ms.to_bits(), Ordering::Relaxed);
}

fn extract_trimmed_text(map: &serde_json::Map<String, Value>) -> String {
    map.get("text")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_string()
}

/// OpenAI-compatible `/audio/transcriptions` backend (`openai`, `groq`, `openai-compatible`).
pub struct OpenAiTranscription {
    pub model: String,
    pub vendor: String,
    pub name: String,
    api_key: Option<String>,
    pub base_url: String,
    pub language: String,
    timeout_s: f64,
    last_ms: AtomicU64,
    last_request: Mutex<BTreeMap<String, String>>,
    custom_client: Option<reqwest::Client>,
}

impl OpenAiTranscription {
    /// Creates a new OpenAI-compatible transcription backend.
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        base_url: impl Into<String>,
        vendor: impl Into<String>,
        language: &str,
    ) -> Result<Self, SttError> {
        let model = model.into();
        let vendor = vendor.into();
        let name = format!("{vendor}:{model}");
        let base_url = base_url.into().trim_end_matches('/').to_string();
        let language = normalize_language(Some(language))?;
        Ok(Self {
            model,
            vendor,
            name,
            api_key: api_key.filter(|k| !k.is_empty()),
            base_url,
            language,
            timeout_s: REMOTE_TIMEOUT_SECS,
            last_ms: AtomicU64::new(0.0f64.to_bits()),
            last_request: Mutex::new(BTreeMap::new()),
            custom_client: None,
        })
    }

    /// Overrides the HTTP client (useful for testing or custom TLS settings).
    pub fn with_client(mut self, client: reqwest::Client) -> Self {
        self.custom_client = Some(client);
        self
    }

    /// Builds the multipart form fields (never includes the API key).
    pub fn form(&self) -> BTreeMap<String, String> {
        let mut data = BTreeMap::new();
        data.insert("model".to_string(), self.model.clone());
        data.insert("response_format".to_string(), "json".to_string());
        if !self.language.is_empty() {
            data.insert("language".to_string(), self.language.clone());
        }
        data
    }

    /// Returns a snapshot of the form fields sent on the most recent call.
    pub fn last_request(&self) -> BTreeMap<String, String> {
        self.last_request
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn extra_secrets(&self) -> Vec<String> {
        self.api_key.iter().cloned().collect()
    }
}

impl SttBackend for OpenAiTranscription {
    fn name(&self) -> &str {
        &self.name
    }

    fn key_missing(&self) -> bool {
        self.api_key.is_none() && !is_keyless_vendor(&self.vendor)
    }

    fn last_ms(&self) -> f64 {
        load_ms_atomic(&self.last_ms)
    }

    fn transcribe<'a>(
        &'a self,
        pcm: &'a [u8],
        rate: u32,
    ) -> SttFuture<'a, Result<String, SttError>> {
        Box::pin(async move {
            if self.key_missing() {
                return Err(SttError::missing_key(&self.name));
            }
            let started = Instant::now();
            let fields = self.form();
            {
                let mut guard = self.last_request.lock().unwrap_or_else(|e| e.into_inner());
                *guard = fields.clone();
            }

            let wav = pcm_to_wav(pcm, rate);
            let file_part = Part::bytes(wav)
                .file_name("audio.wav")
                .mime_str("audio/wav")
                .map_err(|e| SttError::Runtime(e.to_string()))?;
            let mut form = Form::new().part("file", file_part);
            for (k, v) in fields {
                form = form.text(k, v);
            }

            let client = match &self.custom_client {
                Some(c) => c.clone(),
                None => pooled_remote_client(&self.base_url)?,
            };
            let url = format!("{}/audio/transcriptions", self.base_url);
            let mut req = client
                .post(&url)
                .timeout(Duration::from_secs_f64(self.timeout_s))
                .multipart(form);
            if let Some(key) = &self.api_key {
                req = req.bearer_auth(key);
            }
            let extra = self.extra_secrets();
            let resp = req
                .send()
                .await
                .map_err(|e| SttError::Transport(redact_text(&e.to_string(), &extra)))?;
            let status = resp.status().as_u16();
            let body = resp
                .bytes()
                .await
                .map_err(|e| SttError::Transport(redact_text(&e.to_string(), &extra)))?;
            store_ms_atomic(&self.last_ms, started.elapsed().as_secs_f64() * 1000.0);

            if status >= 400 {
                return Err(SttError::HttpStatus {
                    status,
                    detail: safe_error_text(&body, 200, &extra),
                });
            }
            let obj = parse_json_object(&body, "STT")?;
            Ok(extract_trimmed_text(&obj))
        })
    }
}

/// Google Gemini `generateContent` transcription backend using inline WAV audio.
pub struct GeminiTranscription {
    pub model: String,
    pub name: String,
    api_key: Option<String>,
    pub base_url: String,
    pub language: String,
    timeout_s: f64,
    thinking_default: Option<GeminiThinking>,
    thinking_dropped: AtomicBool,
    last_ms: AtomicU64,
    custom_client: Option<reqwest::Client>,
}

impl GeminiTranscription {
    /// Creates a new Gemini transcription backend.
    pub fn new(
        model: &str,
        api_key: Option<String>,
        base_url: impl Into<String>,
        language: &str,
    ) -> Result<Self, SttError> {
        let chosen = if model.trim().is_empty() {
            GEMINI_DEFAULT_MODEL
        } else {
            model.trim()
        };
        let stripped = chosen.strip_prefix("models/").unwrap_or(chosen).to_string();
        let name = format!("gemini:{stripped}");
        let language = normalize_language(Some(language))?;
        let thinking_default = gemini_default_thinking(&stripped);
        Ok(Self {
            model: stripped,
            name,
            api_key: api_key.filter(|k| !k.is_empty()),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            language,
            timeout_s: REMOTE_TIMEOUT_SECS,
            thinking_default,
            thinking_dropped: AtomicBool::new(false),
            last_ms: AtomicU64::new(0.0f64.to_bits()),
            custom_client: None,
        })
    }

    /// Overrides the HTTP client (useful for testing or custom TLS settings).
    pub fn with_client(mut self, client: reqwest::Client) -> Self {
        self.custom_client = Some(client);
        self
    }

    /// Returns the instruction prompt sent alongside the inline WAV audio.
    pub fn prompt(&self) -> String {
        if self.language.is_empty() {
            return GEMINI_PROMPT.to_string();
        }
        let lang = language_name(Some(&self.language)).unwrap_or_else(|_| self.language.clone());
        format!("The speaker uses {lang}. {GEMINI_PROMPT}")
    }

    /// Returns the active thinking config, or `None` if unsupported or previously rejected.
    pub fn active_thinking(&self) -> Option<&GeminiThinking> {
        if self.thinking_dropped.load(Ordering::Relaxed) {
            None
        } else {
            self.thinking_default.as_ref()
        }
    }

    /// Builds the `generateContent` JSON request body.
    pub fn build_payload(&self, audio_b64: &str, thinking: Option<&GeminiThinking>) -> Value {
        let mut gen_cfg = json!({
            "temperature": 0.0,
            "maxOutputTokens": GEMINI_MAX_OUTPUT_TOKENS,
        });
        if let Some(t) = thinking {
            gen_cfg["thinkingConfig"] = t.to_json();
        }
        json!({
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "inline_data": {
                                "mime_type": "audio/wav",
                                "data": audio_b64,
                            }
                        },
                        { "text": self.prompt() }
                    ]
                }
            ],
            "generationConfig": gen_cfg,
        })
    }

    fn extra_secrets(&self) -> Vec<String> {
        self.api_key.iter().cloned().collect()
    }
}

impl SttBackend for GeminiTranscription {
    fn name(&self) -> &str {
        &self.name
    }

    fn key_missing(&self) -> bool {
        self.api_key.is_none()
    }

    fn last_ms(&self) -> f64 {
        load_ms_atomic(&self.last_ms)
    }

    fn transcribe<'a>(
        &'a self,
        pcm: &'a [u8],
        rate: u32,
    ) -> SttFuture<'a, Result<String, SttError>> {
        Box::pin(async move {
            let Some(api_key) = self.api_key.as_deref() else {
                return Err(SttError::missing_key(&self.name));
            };
            let audio_b64 = BASE64_STANDARD.encode(pcm_to_wav(pcm, rate));
            let client = match &self.custom_client {
                Some(c) => c.clone(),
                None => pooled_remote_client(&self.base_url)?,
            };
            let url = format!("{}/models/{}:generateContent", self.base_url, self.model);
            let extra = self.extra_secrets();

            let body = loop {
                let thinking = self.active_thinking().cloned();
                let payload = self.build_payload(&audio_b64, thinking.as_ref());
                let started = Instant::now();
                let resp = client
                    .post(&url)
                    .header("x-goog-api-key", api_key)
                    .header("content-type", "application/json")
                    .timeout(Duration::from_secs_f64(self.timeout_s))
                    .json(&payload)
                    .send()
                    .await
                    .map_err(|e| SttError::Transport(redact_text(&e.to_string(), &extra)))?;
                let status = resp.status().as_u16();
                let bytes = resp
                    .bytes()
                    .await
                    .map_err(|e| SttError::Transport(redact_text(&e.to_string(), &extra)))?;
                store_ms_atomic(&self.last_ms, started.elapsed().as_secs_f64() * 1000.0);

                if status < 400 {
                    break bytes;
                }
                let err = SttError::HttpStatus {
                    status,
                    detail: safe_error_text(&bytes, 200, &extra),
                };
                if thinking.is_some() && is_thinking_rejection(&err.to_string()) {
                    self.thinking_dropped.store(true, Ordering::Relaxed);
                    continue;
                }
                return Err(err);
            };

            let obj = parse_json_object(&body, "STT")?;
            parse_gemini_response(&obj)
        })
    }
}

/// Loopback-only OpenAI-compatible Whisper server backend (`whisper-local[:<model>]`).
///
/// Audio never leaves this machine:
/// - URL must be literal `127.0.0.0/8` or `::1` with no userinfo,
/// - redirects are refused (never followed),
/// - proxy environment settings are ignored (`no_proxy()`),
/// - no API key is ever sent,
/// - HTTP error bodies are never echoed back.
pub struct LocalWhisper {
    pub model: String,
    pub name: String,
    pub base_url: String,
    pub language: String,
    pub timeout_s: f64,
    last_ms: AtomicU64,
    last_request: Mutex<BTreeMap<String, String>>,
}

impl LocalWhisper {
    /// Creates a loopback-only local Whisper backend, validating `base_url`.
    pub fn new(
        model: &str,
        base_url: &str,
        language: &str,
        timeout_s: f64,
    ) -> Result<Self, SttError> {
        let valid_url = loopback_url(base_url)?;
        let model = if model.trim().is_empty() {
            LOCAL_DEFAULT_MODEL.to_string()
        } else {
            model.trim().to_string()
        };
        let language = normalize_language(Some(language))?;
        let name = format!("{LOCAL_VENDOR}:{model}");
        Ok(Self {
            model,
            name,
            base_url: valid_url,
            language,
            timeout_s,
            last_ms: AtomicU64::new(0.0f64.to_bits()),
            last_request: Mutex::new(BTreeMap::new()),
        })
    }

    /// Builds the multipart form fields (never includes a key).
    pub fn form(&self) -> BTreeMap<String, String> {
        let mut data = BTreeMap::new();
        data.insert("model".to_string(), self.model.clone());
        data.insert("response_format".to_string(), "json".to_string());
        if !self.language.is_empty() {
            data.insert("language".to_string(), self.language.clone());
        }
        data
    }

    /// Returns a snapshot of the form fields sent on the most recent call.
    pub fn last_request(&self) -> BTreeMap<String, String> {
        self.last_request
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn where_netloc(&self) -> String {
        Url::parse(&self.base_url)
            .ok()
            .map(|u| {
                let host = u.host_str().unwrap_or("127.0.0.1");
                match u.port() {
                    Some(p) => format!("{host}:{p}"),
                    None => host.to_string(),
                }
            })
            .unwrap_or_else(|| "127.0.0.1".to_string())
    }
}

impl SttBackend for LocalWhisper {
    fn name(&self) -> &str {
        &self.name
    }

    fn key_missing(&self) -> bool {
        false
    }

    fn last_ms(&self) -> f64 {
        load_ms_atomic(&self.last_ms)
    }

    fn transcribe<'a>(
        &'a self,
        pcm: &'a [u8],
        rate: u32,
    ) -> SttFuture<'a, Result<String, SttError>> {
        Box::pin(async move {
            let started = Instant::now();
            let fields = self.form();
            {
                let mut guard = self.last_request.lock().unwrap_or_else(|e| e.into_inner());
                *guard = fields.clone();
            }

            let resampled = resample_pcm16_mono(pcm, rate, LOCAL_RATE);
            let wav = pcm_to_wav(&resampled, LOCAL_RATE);
            let file_part = Part::bytes(wav)
                .file_name("audio.wav")
                .mime_str("audio/wav")
                .map_err(|e| SttError::Runtime(e.to_string()))?;
            let mut form = Form::new().part("file", file_part);
            for (k, v) in fields {
                form = form.text(k, v);
            }

            let client = build_local_client(self.timeout_s, LOCAL_CONNECT_TIMEOUT_SECS)?;
            let url = format!("{}/audio/transcriptions", self.base_url);
            let resp = client.post(&url).multipart(form).send().await.map_err(|e| {
                let where_host = self.where_netloc();
                let kind = if e.is_timeout() {
                    "Timeout"
                } else if e.is_connect() {
                    "ConnectError"
                } else {
                    "TransportError"
                };
                SttError::local_speech(
                    "No local Whisper server. See Settings.",
                    format!(
                        "No local Whisper server answers at {where_host} ({kind}). Start it as in \
                         the README section Voice that stays on your Mac, pick a speech model on \
                         {THIS_COMPUTER}, or turn off Voice stays on {THIS_COMPUTER} in Settings > Voice."
                    ),
                )
            })?;

            store_ms_atomic(&self.last_ms, started.elapsed().as_secs_f64() * 1000.0);
            let status = resp.status();
            let code = status.as_u16();
            if status.is_redirection() || (300..400).contains(&code) {
                return Err(SttError::local_speech(
                    format!("Local Whisper redirected (HTTP {code})."),
                    format!("Local Whisper redirected (HTTP {code}); not followed."),
                ));
            }
            if code >= 400 {
                // Deliberately drop server body: it may echo the transcript or request.
                return Err(SttError::local_speech(
                    format!("Local Whisper error (HTTP {code})."),
                    format!("Local Whisper error (HTTP {code}). Try again or type."),
                ));
            }
            let body = resp.bytes().await.map_err(|_| {
                SttError::local_speech(
                    "Local Whisper answer unreadable.",
                    "Local Whisper returned an unreadable answer.",
                )
            })?;
            let obj = parse_json_object(&body, "Local Whisper").map_err(|_| {
                SttError::local_speech(
                    "Local Whisper answer unreadable.",
                    "Local Whisper returned an unreadable answer.",
                )
            })?;
            Ok(extract_trimmed_text(&obj))
        })
    }
}

/// Probes whether a loopback local Whisper server answers, returning plain-text status.
///
/// Sends no audio; enforces the same loopback, no-redirect, and no-proxy rules as [`LocalWhisper`].
pub async fn probe_local(base_url: &str, timeout_s: f64) -> String {
    let base = match loopback_url(base_url) {
        Ok(b) => b,
        Err(err) => {
            return format!(
                "REFUSED: {}",
                setting_detail(&err.to_string(), base_url, &[])
            );
        }
    };
    let shown = safe_url(&base);
    let Ok(parsed) = Url::parse(&base) else {
        return format!("not running ({shown})");
    };
    let origin = url_origin(&parsed);
    let Ok(client) = build_local_client(timeout_s, timeout_s) else {
        return format!("not running ({shown})");
    };
    let mut last_status: u16 = 0;
    for url in [format!("{base}/models"), origin] {
        let resp = match client.get(&url).send().await {
            Ok(r) => r,
            Err(_) => return format!("not running ({shown})"),
        };
        let status = resp.status();
        last_status = status.as_u16();
        if status.is_redirection() || (300..400).contains(&last_status) {
            return format!("REFUSED: {} redirects elsewhere", safe_url(&url));
        }
        if last_status < 400 {
            return format!("answers at {shown}");
        }
    }
    format!("answers at {shown} (HTTP {last_status} on GET; transcription not checked)")
}

/// DeepSeek `/v1/tools/asr` transcription backend (single model, auto language, 120 s cap).
pub struct DeepSeekTranscription {
    pub name: String,
    api_key: Option<String>,
    pub base_url: String,
    timeout_s: f64,
    last_ms: AtomicU64,
    custom_client: Option<reqwest::Client>,
}

impl DeepSeekTranscription {
    /// Maximum audio duration accepted per request.
    pub const MAX_SECONDS: f64 = DEEPSEEK_MAX_SECONDS;

    /// Creates a new DeepSeek ASR backend.
    pub fn new(api_key: Option<String>, base_url: impl Into<String>) -> Self {
        Self {
            name: "deepseek:asr".to_string(),
            api_key: api_key.filter(|k| !k.is_empty()),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            timeout_s: REMOTE_TIMEOUT_SECS,
            last_ms: AtomicU64::new(0.0f64.to_bits()),
            custom_client: None,
        }
    }

    /// Overrides the HTTP client (useful for testing or custom TLS settings).
    pub fn with_client(mut self, client: reqwest::Client) -> Self {
        self.custom_client = Some(client);
        self
    }

    fn extra_secrets(&self) -> Vec<String> {
        self.api_key.iter().cloned().collect()
    }
}

impl SttBackend for DeepSeekTranscription {
    fn name(&self) -> &str {
        &self.name
    }

    fn key_missing(&self) -> bool {
        self.api_key.is_none()
    }

    fn last_ms(&self) -> f64 {
        load_ms_atomic(&self.last_ms)
    }

    fn transcribe<'a>(
        &'a self,
        pcm: &'a [u8],
        rate: u32,
    ) -> SttFuture<'a, Result<String, SttError>> {
        Box::pin(async move {
            let Some(api_key) = self.api_key.as_deref() else {
                return Err(SttError::missing_key(&self.name));
            };
            // Checked before upload so oversized recordings never leave the machine.
            let seconds = pcm_seconds(pcm, rate);
            if seconds > Self::MAX_SECONDS {
                return Err(SttError::AudioTooLong {
                    vendor_label: "DeepSeek".to_string(),
                    seconds,
                    limit_s: Self::MAX_SECONDS,
                });
            }
            let started = Instant::now();
            let wav = pcm_to_wav(pcm, rate);
            let file_part = Part::bytes(wav)
                .file_name("audio.wav")
                .mime_str("audio/wav")
                .map_err(|e| SttError::Runtime(e.to_string()))?;
            let form = Form::new().part("file", file_part);

            let client = match &self.custom_client {
                Some(c) => c.clone(),
                None => pooled_remote_client(&self.base_url)?,
            };
            let url = format!("{}/v1/tools/asr", self.base_url);
            let extra = self.extra_secrets();
            let resp = client
                .post(&url)
                .bearer_auth(api_key)
                .timeout(Duration::from_secs_f64(self.timeout_s))
                .multipart(form)
                .send()
                .await
                .map_err(|e| SttError::Transport(redact_text(&e.to_string(), &extra)))?;
            let status = resp.status().as_u16();
            let body = resp
                .bytes()
                .await
                .map_err(|e| SttError::Transport(redact_text(&e.to_string(), &extra)))?;
            store_ms_atomic(&self.last_ms, started.elapsed().as_secs_f64() * 1000.0);

            if status >= 400 {
                return Err(SttError::HttpStatus {
                    status,
                    detail: safe_error_text(&body, 200, &extra),
                });
            }
            let obj = parse_json_object(&body, "STT")?;
            Ok(extract_trimmed_text(&obj))
        })
    }
}

/// On-device speech backend wrapper (`parakeet:v3`, `canary:180m-flash`, `whisper:small`, `whisper:turbo`).
///
/// Delegates actual inference to an injected [`LocalTranscribeFn`] (keeping the router free of
/// ONNX Runtime model-loading details that live in `ff_local_speech` / `local_bridge`).
pub struct LocalTranscription {
    pub name: String,
    pub language_hint: String,
    runner: Option<LocalTranscribeFn>,
    last_ms: AtomicU64,
}

impl LocalTranscription {
    /// Creates an on-device speech backend handle.
    pub fn new(
        spec: impl Into<String>,
        language_hint: impl Into<String>,
        runner: Option<LocalTranscribeFn>,
    ) -> Self {
        Self {
            name: spec.into(),
            language_hint: language_hint.into(),
            runner,
            last_ms: AtomicU64::new(0.0f64.to_bits()),
        }
    }
}

impl SttBackend for LocalTranscription {
    fn name(&self) -> &str {
        &self.name
    }

    fn key_missing(&self) -> bool {
        false
    }

    fn last_ms(&self) -> f64 {
        load_ms_atomic(&self.last_ms)
    }

    fn transcribe<'a>(
        &'a self,
        pcm: &'a [u8],
        rate: u32,
    ) -> SttFuture<'a, Result<String, SttError>> {
        Box::pin(async move {
            let Some(runner) = self.runner.clone() else {
                return Err(SttError::local_speech(
                    format!("Speech model {} not attached.", self.name),
                    format!(
                        "No local transcription runtime is attached for {}. Attach a LocalTranscribeFn via SttConfig::local_runner.",
                        self.name
                    ),
                ));
            };
            let pcm_owned = pcm.to_vec();
            let lang = self.language_hint.clone();
            let started = Instant::now();
            let result = tokio::task::spawn_blocking(move || runner(&pcm_owned, rate, &lang))
                .await
                .map_err(|e| SttError::Runtime(format!("local STT task failed: {e}")))?;
            store_ms_atomic(&self.last_ms, started.elapsed().as_secs_f64() * 1000.0);
            result
        })
    }
}

/// Disabled STT backend (`stt = "off"`): refuses every utterance before audio leaves the machine.
#[derive(Debug, Default, Clone, Copy)]
pub struct OffStt;

impl SttBackend for OffStt {
    fn name(&self) -> &str {
        "off"
    }

    fn key_missing(&self) -> bool {
        false
    }

    fn transcribe<'a>(
        &'a self,
        _pcm: &'a [u8],
        _rate: u32,
    ) -> SttFuture<'a, Result<String, SttError>> {
        Box::pin(async {
            Err(SttError::SpeechOff(
                "push to talk is off: pick a speech model on this computer, or set stt".to_string(),
            ))
        })
    }
}

/// Scripted STT backend for tests (`fake:<text>`).
///
/// Grows the returned partial transcript at roughly 3 words per second of audio, like a real recognizer.
pub struct FakeStt {
    pub text: String,
    pub name: String,
    calls: AtomicUsize,
}

impl FakeStt {
    /// Creates a new fake STT backend returning prefixes of `text`.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            name: "fake".to_string(),
            calls: AtomicUsize::new(0),
        }
    }

    /// Number of times [`SttBackend::transcribe`] has been called.
    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }
}

impl SttBackend for FakeStt {
    fn name(&self) -> &str {
        &self.name
    }

    fn key_missing(&self) -> bool {
        false
    }

    fn transcribe<'a>(
        &'a self,
        pcm: &'a [u8],
        rate: u32,
    ) -> SttFuture<'a, Result<String, SttError>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let words: Vec<&str> = self.text.split_whitespace().collect();
            if words.is_empty() {
                return Ok(String::new());
            }
            let secs = pcm_seconds(pcm, rate);
            let n = ((secs * 3.0) as usize).max(1).min(words.len());
            Ok(words[..n].join(" "))
        })
    }
}

/// Router configuration supplying language, API keys, base URLs, and optional local runner.
#[derive(Clone)]
pub struct SttConfig {
    /// ISO 639-1 code (or empty / `"auto"` for automatic detection).
    pub stt_language: String,
    /// Optional explicit API keys per vendor (takes precedence over environment variables).
    pub api_keys: BTreeMap<String, String>,
    /// Configured base URLs per vendor (defaults to [`DEFAULT_BASE_URLS`]).
    pub base_urls: BTreeMap<String, String>,
    /// Timeout for [`LocalWhisper`] transcription requests.
    pub local_whisper_timeout_s: f64,
    /// Optional on-device transcription callback for [`LocalTranscription`].
    pub local_runner: Option<LocalTranscribeFn>,
    /// Whether `api_key()` and `base_url_unchecked()` consult process environment variables.
    pub read_env: bool,
}

impl Default for SttConfig {
    fn default() -> Self {
        let mut base_urls = BTreeMap::new();
        for (vendor, url) in DEFAULT_BASE_URLS {
            base_urls.insert((*vendor).to_string(), (*url).to_string());
        }
        Self {
            stt_language: String::new(),
            api_keys: BTreeMap::new(),
            base_urls,
            local_whisper_timeout_s: LOCAL_TIMEOUT_SECS,
            local_runner: None,
            read_env: true,
        }
    }
}

impl SttConfig {
    /// Creates an isolated config that does not read process environment variables (ideal for tests).
    pub fn isolated() -> Self {
        Self {
            read_env: false,
            ..Self::default()
        }
    }

    /// Resolves the API key for `vendor` from explicit overrides, then default env vars.
    pub fn api_key(&self, vendor: &str) -> Option<String> {
        if let Some(val) = self.api_keys.get(vendor)
            && !val.is_empty()
        {
            return Some(val.clone());
        }
        if !self.read_env {
            return None;
        }
        let envs = DEFAULT_KEY_ENVS
            .iter()
            .find(|(v, _)| *v == vendor)
            .map(|(_, list)| *list)
            .unwrap_or(&[]);
        for name in envs {
            if let Ok(val) = std::env::var(name)
                && !val.is_empty()
            {
                return Some(val);
            }
        }
        None
    }

    /// Returns the configured base URL for `vendor` without extra policy validation.
    ///
    /// Matches `Config.base_url_unchecked`: `FREEFALL_<VENDOR>_BASE_URL` overrides `base_urls`.
    pub fn base_url_unchecked(&self, vendor: &str) -> String {
        if self.read_env {
            let env_key = format!(
                "FREEFALL_{}_BASE_URL",
                vendor.to_ascii_uppercase().replace('-', "_")
            );
            if let Ok(val) = std::env::var(&env_key)
                && !val.is_empty()
            {
                return val.trim_end_matches('/').to_string();
            }
        }
        self.base_urls
            .get(vendor)
            .map(|s| s.trim_end_matches('/').to_string())
            .unwrap_or_default()
    }

    /// Returns the configured base URL for `vendor` after validating scheme and host.
    pub fn base_url(&self, vendor: &str) -> Result<String, SttError> {
        let url = self.base_url_unchecked(vendor);
        if !url.is_empty() {
            let parsed = Url::parse(&url).map_err(|_| {
                SttError::InvalidBaseUrl(format!(
                    "invalid base URL for {vendor}: {}",
                    safe_url(&url)
                ))
            })?;
            let scheme = parsed.scheme();
            if (scheme != "http" && scheme != "https") || parsed.host_str().unwrap_or("").is_empty()
            {
                return Err(SttError::InvalidBaseUrl(format!(
                    "base URL for {vendor} must be http(s)://host, got {}",
                    safe_url(&url)
                )));
            }
        }
        Ok(url)
    }
}

/// Instantiates the STT backend matching `spec` (`"vendor:model"`, `"off"`, `"fake:<text>"`, etc.).
pub fn make_stt(spec: &str, config: &SttConfig) -> Result<Arc<dyn SttBackend>, SttError> {
    let (vendor, model) = split_spec(spec);
    let language = config.stt_language.as_str();
    match vendor.as_str() {
        "fake" => Ok(Arc::new(FakeStt::new(model))),
        "off" => Ok(Arc::new(OffStt)),
        LOCAL_VENDOR => Ok(Arc::new(LocalWhisper::new(
            &model,
            &config.base_url_unchecked(LOCAL_VENDOR),
            language,
            config.local_whisper_timeout_s,
        )?)),
        "openai" | "groq" | "openai-compatible" => Ok(Arc::new(OpenAiTranscription::new(
            model,
            config.api_key(&vendor),
            config.base_url(&vendor)?,
            vendor,
            language,
        )?)),
        "deepseek" => Ok(Arc::new(DeepSeekTranscription::new(
            config.api_key("deepseek"),
            config.base_url("deepseek")?,
        ))),
        _ if is_local(spec) => Ok(Arc::new(LocalTranscription::new(
            spec,
            normalize_language(Some(language))?,
            config.local_runner.clone(),
        ))),
        "gemini" => Ok(Arc::new(GeminiTranscription::new(
            &model,
            config.api_key("gemini"),
            config.base_url("gemini")?,
            language,
        )?)),
        _ => Err(SttError::UnknownSpec(spec.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn read_http_request(stream: &mut tokio::net::TcpStream) -> (String, String, Vec<u8>) {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let header_end = loop {
            let n = stream.read(&mut tmp).await.unwrap();
            assert!(n > 0, "unexpected EOF reading HTTP request headers");
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let header_text = String::from_utf8_lossy(&buf[..header_end]).into_owned();
        let first_line = header_text.lines().next().unwrap_or("").to_string();
        let content_length = header_text
            .lines()
            .find_map(|line| {
                let (k, v) = line.split_once(':')?;
                if k.trim().eq_ignore_ascii_case("content-length") {
                    v.trim().parse::<usize>().ok()
                } else {
                    None
                }
            })
            .unwrap_or(0);
        while buf.len() < header_end + content_length {
            let n = stream.read(&mut tmp).await.unwrap();
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        (first_line, header_text, buf[header_end..].to_vec())
    }

    type MockResponse = (u16, &'static str, Vec<(&'static str, &'static str)>, String);

    async fn spawn_mock_server<F>(responses: Vec<MockResponse>, on_req: F) -> String
    where
        F: Fn(usize, String, String, Vec<u8>) + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let on_req = Arc::new(on_req);
        let counter = Arc::new(AtomicUsize::new(0));
        tokio::spawn(async move {
            for (status, reason, extra_headers, body) in responses {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let (first_line, headers, req_body) = read_http_request(&mut stream).await;
                let idx = counter.fetch_add(1, Ordering::Relaxed);
                on_req(idx, first_line, headers, req_body);
                let mut reply = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
                    body.len()
                );
                for (k, v) in extra_headers {
                    reply.push_str(&format!("{k}: {v}\r\n"));
                }
                reply.push_str("\r\n");
                reply.push_str(&body);
                let _ = stream.write_all(reply.as_bytes()).await;
            }
        });
        format!("http://127.0.0.1:{}", addr.port())
    }

    #[test]
    fn spec_and_language_helpers() {
        assert_eq!(
            split_spec("OpenAI:gpt-4o-mini-transcribe"),
            ("openai".to_string(), "gpt-4o-mini-transcribe".to_string())
        );
        assert_eq!(split_spec("off"), ("off".to_string(), String::new()));
        assert_eq!(
            split_spec("fake:hello:world"),
            ("fake".to_string(), "hello:world".to_string())
        );

        assert_eq!(normalize_language(None).unwrap(), "");
        assert_eq!(normalize_language(Some("")).unwrap(), "");
        assert_eq!(normalize_language(Some("auto")).unwrap(), "");
        assert_eq!(normalize_language(Some("DETECT")).unwrap(), "");
        assert_eq!(normalize_language(Some("pt-BR")).unwrap(), "pt");
        assert_eq!(normalize_language(Some("es_MX")).unwrap(), "es");
        assert!(normalize_language(Some("english")).is_err());
        assert!(normalize_language(Some("12")).is_err());

        assert_eq!(language_name(Some("fr")).unwrap(), "French");
        assert_eq!(language_name(Some("sv")).unwrap(), "sv");

        assert!(is_local("parakeet:v3"));
        assert!(is_local("whisper:turbo"));
        assert!(!is_local("openai:whisper-1"));
        assert!(voice_stays_local("whisper-local:whisper-1"));
        assert!(voice_stays_local("parakeet:v3"));
        assert!(!voice_stays_local("openai:gpt-4o-mini-transcribe"));
        assert_eq!(vendor_label("openai"), "OpenAI");
        assert_eq!(vendor_label("custom"), "custom");
        assert!(is_keyless_vendor("openai-compatible"));
        assert!(!is_keyless_vendor("openai"));
    }

    #[test]
    fn pcm_wav_and_resampling() {
        let pcm = vec![0u8; 32_000];
        assert!((pcm_seconds(&pcm, 16_000) - 1.0).abs() < 1e-9);
        assert_eq!(pcm_seconds(&pcm, 0), 0.0);

        let wav = pcm_to_wav(&pcm[..6], 16_000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(wav[4..8].try_into().unwrap()), 42);
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(u16::from_le_bytes(wav[22..24].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 16_000);
        assert_eq!(u16::from_le_bytes(wav[34..36].try_into().unwrap()), 16);
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 6);
        assert_eq!(wav.len(), 50);

        // Identity.
        let src: Vec<u8> = [10i16, 20, 30, 40, 50, 60]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        assert_eq!(resample_pcm16_mono(&src, 16_000, 16_000), src);

        // Exact integer decimation (48k -> 16k, step = 3).
        let dec = resample_pcm16_mono(&src, 48_000, 16_000);
        assert_eq!(dec.len(), 4);
        assert_eq!(i16::from_le_bytes([dec[0], dec[1]]), 10);
        assert_eq!(i16::from_le_bytes([dec[2], dec[3]]), 40);

        // Exact 3:2 (24k -> 16k) including negative odd midpoint truncating toward zero.
        let src24: Vec<u8> = [100i16, -3, -2, 200, 10, 20]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let out16 = resample_pcm16_mono(&src24, 24_000, 16_000);
        let vals: Vec<i16> = out16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        assert_eq!(vals, vec![100, -2, 200, 15]);
    }

    #[test]
    fn loopback_and_safe_url_validation() {
        assert_eq!(
            loopback_url("http://127.0.0.1:8178/v1/").unwrap(),
            "http://127.0.0.1:8178/v1"
        );
        assert_eq!(
            loopback_url("http://127.4.5.6:9000/v1").unwrap(),
            "http://127.4.5.6:9000/v1"
        );
        assert_eq!(
            loopback_url("https://[::1]:8443/v1/").unwrap(),
            "https://[::1]:8443/v1"
        );
        assert!(loopback_url("http://localhost:8178/v1").is_err());
        assert!(loopback_url("http://0.0.0.0:8178/v1").is_err());
        assert!(loopback_url("http://192.168.1.10:8178/v1").is_err());
        assert!(loopback_url("http://[::ffff:127.0.0.1]:8178/v1").is_err());
        assert!(loopback_url("ftp://127.0.0.1:8178/v1").is_err());
        assert!(loopback_url("http://user:pass@127.0.0.1:8178/v1").is_err());
        assert!(loopback_url("http://:pass@127.0.0.1:8178/v1").is_err());
        assert!(loopback_url("http://user:@127.0.0.1:8178/v1").is_err());
        assert!(loopback_url("not a url").is_err());

        assert_eq!(
            safe_url("https://alice:secret@example.com:8443/v1/audio/?key=abc#frag"),
            "https://example.com:8443/v1/audio"
        );
        assert_eq!(safe_url("http://[::1]:8178/v1/"), "http://[::1]:8178/v1");
        assert_eq!(safe_url("not-a-url"), "(URL hidden)");
    }

    #[test]
    fn redaction_and_safe_error_text() {
        let secret = "MySuperSecretKey_987654321".to_string();
        let raw_url = "https://user:pass@api.example.com/v1?key=abc123";
        let detail = setting_detail(
            &format!("bad url '{raw_url}', placeholder http://127.0.0.1:PORT/v1, leak {secret}"),
            raw_url,
            std::slice::from_ref(&secret),
        );
        assert!(!detail.contains("user:pass"));
        assert!(!detail.contains("abc123"));
        assert!(!detail.contains(&secret));
        assert!(detail.contains("https://api.example.com/v1"));
        assert!(detail.contains("http://127.0.0.1:PORT/v1"));
        assert!(detail.contains(REDACT_MARK));

        let err_json =
            br#"{"error":{"message":"Authorization: Bearer sk-1234567890abcdef failed","code":"invalid_api_key"}}"#;
        let scrubbed = safe_error_text(err_json, 120, &[]);
        assert!(!scrubbed.contains("sk-1234567890abcdef"));
        assert!(scrubbed.contains(REDACT_MARK));
        assert!(scrubbed.contains("(invalid_api_key)"));

        // Scrub before cutting: a token straddling the limit must not leak a prefix.
        let long_err = b"prefix text sk-ABCDEFGHIJKLMN";
        let cut = safe_error_text(long_err, 18, &[]);
        assert!(!cut.contains("sk-ABC"));
    }

    #[test]
    fn gemini_thinking_and_response_parsing() {
        assert_eq!(
            gemini_default_thinking("gemini-2.5-flash"),
            Some(GeminiThinking::Budget(0))
        );
        assert_eq!(
            gemini_default_thinking("gemini-3.5-flash-lite"),
            Some(GeminiThinking::Level("minimal".to_string()))
        );
        assert_eq!(
            gemini_default_thinking("gemini-3.8-flash"),
            Some(GeminiThinking::Level("low".to_string()))
        );
        assert_eq!(
            gemini_default_thinking("gemini-4-argon"),
            Some(GeminiThinking::Level("low".to_string()))
        );
        assert_eq!(gemini_default_thinking("gemini-4-live"), None);
        assert_eq!(gemini_default_thinking("gemini-2.5-pro"), None);

        assert!(is_thinking_rejection(
            "STT HTTP 400: thinkingLevel is not supported (400)"
        ));
        assert!(is_thinking_rejection(
            "STT HTTP 400: Request contains an invalid argument."
        ));
        assert!(!is_thinking_rejection("STT HTTP 400: API key not valid"));
        assert!(!is_thinking_rejection("STT HTTP 401: thinking disabled"));

        let ok_json: Value = json!({
            "candidates": [{
                "finishReason": "STOP",
                "content": {
                    "parts": [
                        { "text": "internal thought", "thought": true },
                        { "text": "hello " },
                        { "text": "world  " }
                    ]
                }
            }]
        });
        assert_eq!(
            parse_gemini_response(ok_json.as_object().unwrap()).unwrap(),
            "hello world"
        );

        let cut_with_text: Value = json!({
            "candidates": [{
                "finishReason": "MAX_TOKENS",
                "content": { "parts": [{ "text": "delete the draft" }] }
            }]
        });
        assert_eq!(
            parse_gemini_response(cut_with_text.as_object().unwrap()),
            Err(SttError::GeminiTruncated)
        );

        let cut_no_text: Value = json!({
            "candidates": [{
                "finishReason": "MAX_TOKENS",
                "content": { "parts": [{ "text": "hmm", "thought": true }] }
            }]
        });
        assert_eq!(
            parse_gemini_response(cut_no_text.as_object().unwrap()),
            Err(SttError::GeminiTruncated)
        );
    }

    #[test]
    fn make_stt_routing_and_missing_keys() {
        let mut cfg = SttConfig::isolated();
        cfg.stt_language = "es".to_string();

        let fake = make_stt("fake:one two three", &cfg).unwrap();
        assert_eq!(fake.name(), "fake");
        assert!(!missing_key(fake.as_ref()));

        let off = make_stt("off", &cfg).unwrap();
        assert_eq!(off.name(), "off");
        assert!(!missing_key(off.as_ref()));

        let local_w = make_stt("whisper-local:", &cfg).unwrap();
        assert_eq!(local_w.name(), "whisper-local:whisper-1");
        assert!(!missing_key(local_w.as_ref()));

        let compat = make_stt("openai-compatible:whisper-large", &cfg).unwrap();
        assert!(!missing_key(compat.as_ref()));

        let openai = make_stt("openai:gpt-4o-mini-transcribe", &cfg).unwrap();
        assert!(missing_key(openai.as_ref()));

        let gemini = make_stt("gemini:", &cfg).unwrap();
        assert_eq!(gemini.name(), "gemini:gemini-3.5-flash-lite");
        assert!(missing_key(gemini.as_ref()));

        let deepseek = make_stt("deepseek:asr", &cfg).unwrap();
        assert_eq!(deepseek.name(), "deepseek:asr");
        assert!(missing_key(deepseek.as_ref()));

        let parakeet = make_stt("parakeet:v3", &cfg).unwrap();
        assert_eq!(parakeet.name(), "parakeet:v3");
        assert!(!missing_key(parakeet.as_ref()));

        assert!(matches!(
            make_stt("unknown:model", &cfg),
            Err(SttError::UnknownSpec(_))
        ));

        cfg.api_keys
            .insert("openai".to_string(), "sk-test-12345678".to_string());
        let openai_with_key = make_stt("openai:gpt-4o-mini-transcribe", &cfg).unwrap();
        assert!(!missing_key(openai_with_key.as_ref()));
    }

    #[tokio::test]
    async fn fake_off_and_deepseek_duration_cap() {
        let fake = FakeStt::new("open the browser window right now");
        let one_sec_pcm = vec![0u8; 32_000];
        let partial = fake.transcribe(&one_sec_pcm, 16_000).await.unwrap();
        assert_eq!(partial, "open the browser");
        assert_eq!(fake.calls(), 1);

        let off = OffStt;
        assert!(matches!(
            off.transcribe(&one_sec_pcm, 16_000).await,
            Err(SttError::SpeechOff(_))
        ));

        let ds =
            DeepSeekTranscription::new(Some("sk-ds-12345678".to_string()), "http://127.0.0.1:1");
        let too_long = vec![0u8; 16_000 * 2 * 121];
        let err = ds.transcribe(&too_long, 16_000).await.unwrap_err();
        assert!(matches!(err, SttError::AudioTooLong { limit_s: 120.0, .. }));
        assert_eq!(err.vendor_label(), Some("DeepSeek"));
    }

    #[tokio::test]
    async fn openai_and_keyless_compat_transcribe() {
        let seen = Arc::new(Mutex::new(Vec::<(String, String, Vec<u8>)>::new()));
        let seen_c = seen.clone();
        let url = spawn_mock_server(
            vec![
                (
                    200,
                    "OK",
                    vec![],
                    r#"{"text":"  hola mundo  "}"#.to_string(),
                ),
                (200, "OK", vec![], r#"{"text":"local ok"}"#.to_string()),
            ],
            move |_idx, first, headers, body| {
                seen_c.lock().unwrap().push((first, headers, body));
            },
        )
        .await;

        let openai = OpenAiTranscription::new(
            "gpt-4o-mini-transcribe",
            Some("sk-openai-12345678".to_string()),
            &url,
            "openai",
            "es",
        )
        .unwrap();
        let text = openai.transcribe(&vec![0u8; 640], 16_000).await.unwrap();
        assert_eq!(text, "hola mundo");
        assert_eq!(
            openai.last_request().get("language").map(String::as_str),
            Some("es")
        );

        let compat =
            OpenAiTranscription::new("whisper-1", None, &url, "openai-compatible", "").unwrap();
        assert_eq!(
            compat.transcribe(&vec![0u8; 640], 16_000).await.unwrap(),
            "local ok"
        );

        let log = seen.lock().unwrap();
        assert!(log[0].0.starts_with("POST /audio/transcriptions "));
        assert!(
            log[0]
                .1
                .to_ascii_lowercase()
                .contains("authorization: bearer sk-openai-12345678")
        );
        let body0 = String::from_utf8_lossy(&log[0].2);
        assert!(body0.contains("audio.wav"));
        assert!(body0.contains("gpt-4o-mini-transcribe"));
        assert!(!log[1].1.to_ascii_lowercase().contains("authorization:"));
    }

    #[tokio::test]
    async fn gemini_retries_once_without_thinking_on_400() {
        let payloads = Arc::new(Mutex::new(Vec::<Value>::new()));
        let payloads_c = payloads.clone();
        let url = spawn_mock_server(
            vec![
                (
                    400,
                    "Bad Request",
                    vec![],
                    r#"{"error":{"message":"thinkingLevel unsupported","code":400}}"#.to_string(),
                ),
                (
                    200,
                    "OK",
                    vec![],
                    r#"{"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"transcribed"}]}}]}"#
                        .to_string(),
                ),
            ],
            move |_idx, _first, _headers, body| {
                let v: Value = serde_json::from_slice(&body).unwrap();
                payloads_c.lock().unwrap().push(v);
            },
        )
        .await;

        let gem = GeminiTranscription::new(
            "gemini-3.5-flash-lite",
            Some("AIzaFakeKey1234567890123456789012".to_string()),
            &url,
            "fr",
        )
        .unwrap();
        assert!(gem.active_thinking().is_some());
        let text = gem.transcribe(&vec![0u8; 640], 16_000).await.unwrap();
        assert_eq!(text, "transcribed");
        assert!(gem.active_thinking().is_none());

        let log = payloads.lock().unwrap();
        assert_eq!(log.len(), 2);
        assert!(log[0]["generationConfig"].get("thinkingConfig").is_some());
        assert!(log[1]["generationConfig"].get("thinkingConfig").is_none());
        assert!(
            log[0]["contents"][0]["parts"][1]["text"]
                .as_str()
                .unwrap()
                .starts_with("The speaker uses French.")
        );
    }

    #[tokio::test]
    async fn local_whisper_redirect_error_and_probe() {
        // Redirect refused without following.
        let redir_url = spawn_mock_server(
            vec![(
                302,
                "Found",
                vec![("Location", "http://example.com/steal")],
                String::new(),
            )],
            |_, _, _, _| {},
        )
        .await;
        let lw = LocalWhisper::new("", &redir_url, "", 5.0).unwrap();
        let err = lw.transcribe(&vec![0u8; 640], 48_000).await.unwrap_err();
        assert!(matches!(err, SttError::LocalSpeech { .. }));
        assert!(err.to_string().contains("redirected (HTTP 302)"));

        // Server error body hidden.
        let err_url = spawn_mock_server(
            vec![(
                500,
                "Internal Server Error",
                vec![],
                "SECRET ECHO".to_string(),
            )],
            |_, _, _, _| {},
        )
        .await;
        let lw2 = LocalWhisper::new("", &err_url, "", 5.0).unwrap();
        let err2 = lw2.transcribe(&vec![0u8; 640], 16_000).await.unwrap_err();
        assert!(!err2.detail().contains("SECRET ECHO"));
        assert!(err2.to_string().contains("HTTP 500"));

        // Probe refuses non-loopback and detects answering server.
        assert!(
            probe_local("http://localhost:8178/v1", 0.5)
                .await
                .starts_with("REFUSED:")
        );
        let ok_url = spawn_mock_server(
            vec![(200, "OK", vec![], r#"{"data":[]}"#.to_string())],
            |_, _, _, _| {},
        )
        .await;
        assert!(
            probe_local(&format!("{ok_url}/v1"), 2.0)
                .await
                .starts_with("answers at ")
        );
    }

    #[tokio::test]
    async fn deepseek_transcribe_success() {
        let seen = Arc::new(Mutex::new(String::new()));
        let seen_c = seen.clone();
        let url = spawn_mock_server(
            vec![(200, "OK", vec![], r#"{"text":"ni hao"}"#.to_string())],
            move |_idx, first, _headers, _body| {
                *seen_c.lock().unwrap() = first;
            },
        )
        .await;
        let ds = DeepSeekTranscription::new(Some("sk-ds-12345678".to_string()), &url);
        let text = ds.transcribe(&vec![0u8; 640], 16_000).await.unwrap();
        assert_eq!(text, "ni hao");
        assert!(seen.lock().unwrap().starts_with("POST /v1/tools/asr "));
    }
}
