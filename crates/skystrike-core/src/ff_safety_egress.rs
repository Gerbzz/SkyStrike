//! Cloud egress allowlist and destination verifier.
//!
//! Clean-room pure-Rust port of Freefall's `safety/egress.py` together with the
//! destination/URL verification helpers it depends on (`config.py`'s
//! `split_spec`, `_is_loopback`, `host_kind`, `ws_proxy`, `check_base_url`,
//! `CWD_CONFIG_ALLOWED`; `audio/local_speech.py`'s `LOCAL_VENDOR` and
//! `is_local`; and `point/__init__.py` / `point/dexter.py`'s `pointer_url`,
//! `check_url`, and `cleartext_remote`).
//!
//! # Security & Privacy Guarantees
//!
//! An MCP caller can name a provider or decider for a task, and a session
//! client names the Live provider. Both decide where screen frames and
//! microphone audio go, so callers are checked against the user's own config:
//!
//! - The spec the brain itself runs with (`provider`, `decider`,
//!   `live_provider`), from user config, environment, or launch flags.
//! - The specs listed in `allowed_providers` / `allowed_deciders` (user config
//!   or environment only; a cloned repo's config must never add any, see
//!   [`CWD_CONFIG_ALLOWED`]). A bare vendor entry (`"openrouter"`) allows any
//!   model of that vendor **except** an Ollama cloud tag (`*:cloud`, `*-cloud`),
//!   which passes only on its exact entry (`"ollama:gemma4:cloud"`). `"*"`
//!   allows any spec (explicit user opt-out).
//! - Local backends that send nothing off this computer: offline deciders, the
//!   scripted `fake` provider, and self-hosted servers (`openai-compatible`,
//!   `ollama`, `lmstudio`, `vllm`, `nemotron`) whose configured base URL is
//!   loopback.
//!
//! Anything else is refused with [`EgressError::NotAllowed`]. It is never
//! silently downgraded or replaced by another backend. Error messages for URLs
//! never echo the raw URL, which may carry embedded credentials.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum allowed length (in Unicode scalar values) of a provider/decider spec.
pub const MAX_SPEC_LEN: usize = 256;

/// Deciders that never make network calls: offline keyword/heuristic checks and the test fake.
pub const OFFLINE_DECIDERS: &[&str] = &["local", "heuristic", "none", "fake"];

/// Providers that replay a script and send nothing off this computer.
pub const OFFLINE_PROVIDERS: &[&str] = &["fake"];

/// Vendors that talk to a server the user runs: local only when the configured base URL is loopback.
pub const SELF_HOSTED_VENDORS: &[&str] = &[
    "openai-compatible",
    "ollama",
    "lmstudio",
    "vllm",
    "nemotron",
];

/// Speech-to-text specs that send no audio anywhere.
pub const OFFLINE_STT: &[&str] = &["fake", "off"];

/// Vendor name of the loopback Whisper speech-to-text server.
pub const LOCAL_STT_VENDOR: &str = "whisper-local";

/// On-device ONNX speech-to-text model specs (`audio/local_speech.py:MODELS`).
pub const LOCAL_SPEECH_MODELS: &[&str] = &[
    "parakeet:v3",
    "canary:180m-flash",
    "whisper:small",
    "whisper:turbo",
];

/// Default base URL used by `nemotron` when none is configured (`decide/nemotron.py`).
pub const NEMOTRON_DEFAULT_BASE_URL: &str = "http://127.0.0.1:8000/v1";

/// Built-in default provider base URLs (`config.py:DEFAULT_BASE_URLS`).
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

/// Config keys that a working-directory config file (`./freefall.toml`) is allowed to set.
///
/// Every other key (including `provider`, `decider`, `live_provider`, `stt`,
/// `base_urls`, `allowed_providers`, `allowed_deciders`, `pointer`,
/// `dexter_url`, and `dexter_allow_cleartext`) is untrusted in a cloned repo
/// and must be ignored.
pub const CWD_CONFIG_ALLOWED: &[&str] = &[
    "exclude_bundle_ids",
    "stt_language",
    "live_silence_ms",
    "ring_size",
    "jpeg_quality",
];

/// Default planner provider spec (`config.py:Config.provider`).
pub const DEFAULT_PROVIDER: &str = "openrouter:anthropic/claude-haiku-5.5";
/// Default safety decider spec (`config.py:Config.decider`).
pub const DEFAULT_DECIDER: &str = "openai:gpt-6-luna";
/// Default Live mode provider spec (`config.py:Config.live_provider`).
pub const DEFAULT_LIVE_PROVIDER: &str = "gemini-live:gemini-live-1";
/// Default speech-to-text spec (`config.py:Config.stt`).
pub const DEFAULT_STT: &str = "openai:gpt-4o-mini-transcribe";

/// Which backend role is being checked against the egress allowlist.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EgressKind {
    /// Planner model (`provider` / `allowed_providers`).
    Provider,
    /// Safety risk checker (`decider` / `allowed_deciders`).
    Decider,
    /// Live mode streaming model (`live_provider` / `allowed_providers`).
    LiveProvider,
}

impl EgressKind {
    /// Exact Freefall string label for this kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Provider => "provider",
            Self::Decider => "decider",
            Self::LiveProvider => "live provider",
        }
    }

    /// Name of the config allowlist key corresponding to this kind.
    #[must_use]
    pub const fn allowlist_setting(self) -> &'static str {
        match self {
            Self::Decider => "allowed_deciders",
            Self::Provider | Self::LiveProvider => "allowed_providers",
        }
    }
}

impl fmt::Display for EgressKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Network locality classification matching `config.py:host_kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HostKind {
    /// Strictly this computer (`localhost`, `127.0.0.0/8`, `::1`, `::ffff:127.0.0.0/8`).
    Loopback,
    /// RFC 1918, IPv4 link-local, IPv6 ULA / link-local, or `<name>.local`.
    Lan,
    /// Anything else, including `0.0.0.0`, `::`, and arbitrary DNS hostnames.
    Remote,
}

/// Errors produced by egress allowlist and destination verification.
///
/// URL-related variants intentionally omit the full raw URL so embedded
/// credentials can never leak into logs or error responses.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum EgressError {
    /// Spec was empty, whitespace-only, or longer than [`MAX_SPEC_LEN`] characters.
    #[error("invalid {kind}")]
    InvalidSpec { kind: EgressKind },

    /// Requested backend spec is neither local nor authorized by the user's config.
    #[error(
        "{kind} {spec:?} is not allowed: a caller can choose only {} (add others to {setting} in your config) or one that stays on this computer",
        format_allowed(.allowed)
    )]
    NotAllowed {
        kind: EgressKind,
        spec: String,
        allowed: Vec<String>,
        setting: &'static str,
    },

    /// Provider base URL failed structural URL parsing.
    #[error("base URL for {vendor:?} is not a valid URL")]
    InvalidUrl { vendor: String },

    /// Provider base URL contained embedded credentials (`user:pass@` or `@`).
    #[error("base URL for {vendor:?} must not contain credentials")]
    CredentialsInUrl { vendor: String },

    /// Provider base URL used a scheme other than `http://`/`https://`, or had no host.
    #[error("base URL for {vendor:?} must be an http:// or https:// URL")]
    UnsupportedScheme { vendor: String },

    /// Provider base URL used unencrypted `http://` to a non-loopback host without opt-in.
    #[error(
        "base URL for {vendor:?} uses cleartext http:// to {host:?}, which would send keys and screenshots unencrypted; use https://, an SSH tunnel to a local port, or set FREEFALL_ALLOW_CLEARTEXT_BASE_URL=1"
    )]
    CleartextRemote { vendor: String, host: String },

    /// Pointer lane specification or Dexter WebSocket URL was invalid or unsafe.
    #[error("{reason}")]
    InvalidPointer { reason: String },
}

fn format_allowed(allowed: &[String]) -> String {
    allowed
        .iter()
        .map(|a| format!("{a:?}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Configuration subset read by the egress allowlist and destination verifier.
///
/// Mirrors the relevant fields of Freefall's `config.Config`. Pure and free of
/// hidden global environment reads; use [`EgressConfig::with_env_overrides`]
/// when applying `FREEFALL_*` environment variables explicitly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct EgressConfig {
    pub provider: String,
    pub decider: String,
    pub live_provider: String,
    pub stt: String,
    pub pointer: String,
    pub dexter_url: String,
    pub dexter_allow_cleartext: bool,
    pub allowed_providers: Vec<String>,
    pub allowed_deciders: Vec<String>,
    pub base_urls: BTreeMap<String, String>,
    /// Settings explicitly chosen by the user (user config, env var, or CLI flag).
    ///
    /// Never trust this field from an untrusted config file; see
    /// [`EgressConfig::clear_internal`].
    pub named: BTreeSet<String>,
    /// Equivalent of `FREEFALL_ALLOW_CLEARTEXT_BASE_URL=1`.
    pub allow_cleartext_base_url: bool,
}

impl Default for EgressConfig {
    fn default() -> Self {
        Self {
            provider: DEFAULT_PROVIDER.to_string(),
            decider: DEFAULT_DECIDER.to_string(),
            live_provider: DEFAULT_LIVE_PROVIDER.to_string(),
            stt: DEFAULT_STT.to_string(),
            pointer: String::new(),
            dexter_url: String::new(),
            dexter_allow_cleartext: false,
            allowed_providers: Vec::new(),
            allowed_deciders: Vec::new(),
            base_urls: default_base_urls(),
            named: BTreeSet::new(),
            allow_cleartext_base_url: false,
        }
    }
}

impl EgressConfig {
    /// Clears internal-only fields (such as `named`) that external config files must never set.
    pub fn clear_internal(&mut self) {
        self.named.clear();
    }

    /// Returns a copy with explicit environment-variable overrides applied via `env_lookup`.
    ///
    /// Reads:
    /// - `FREEFALL_<VENDOR>_BASE_URL` for every known default/self-hosted/configured vendor
    /// - `FREEFALL_ALLOW_CLEARTEXT_BASE_URL` (`"1"`)
    /// - `FREEFALL_DEXTER_URL` (non-empty)
    /// - `FREEFALL_DEXTER_ALLOW_CLEARTEXT` (`"1" | "true" | "yes" | "on"`, case-insensitive)
    /// - `FREEFALL_POINTER` (non-empty)
    #[must_use]
    pub fn with_env_overrides(&self, env_lookup: impl Fn(&str) -> Option<String>) -> Self {
        let mut out = self.clone();
        let mut vendors: BTreeSet<String> = self.base_urls.keys().cloned().collect();
        for &(v, _) in DEFAULT_BASE_URLS {
            vendors.insert(v.to_string());
        }
        for &v in SELF_HOSTED_VENDORS {
            vendors.insert(v.to_string());
        }
        for vendor in vendors {
            let key = base_url_env_key(&vendor);
            if let Some(val) = env_lookup(&key).filter(|s| !s.is_empty()) {
                out.base_urls.insert(vendor, val);
                out.named.insert("base_urls".to_string());
            }
        }
        if let Some(val) = env_lookup("FREEFALL_ALLOW_CLEARTEXT_BASE_URL") {
            out.allow_cleartext_base_url = val == "1";
        }
        if let Some(val) = env_lookup("FREEFALL_POINTER").filter(|s| !s.is_empty()) {
            out.pointer = val;
            out.named.insert("pointer".to_string());
        }
        if let Some(val) = env_lookup("FREEFALL_DEXTER_URL").filter(|s| !s.is_empty()) {
            out.dexter_url = val;
            out.named.insert("dexter_url".to_string());
        }
        if let Some(val) = env_lookup("FREEFALL_DEXTER_ALLOW_CLEARTEXT").filter(|s| !s.is_empty()) {
            out.dexter_allow_cleartext = parse_env_bool(&val);
            out.named.insert("dexter_allow_cleartext".to_string());
        }
        out
    }

    /// Returns the configured base URL for `vendor` (trailing slashes removed) without validation.
    ///
    /// Matches `Config.base_url_unchecked` (minus implicit process env access; use
    /// [`Self::base_url_unchecked_with_env`] to check an env lookup).
    #[must_use]
    pub fn base_url_unchecked(&self, vendor: &str) -> String {
        self.base_urls
            .get(vendor)
            .map(|s| s.trim_end_matches('/').to_string())
            .unwrap_or_default()
    }

    /// Returns the configured base URL for `vendor`, preferring `FREEFALL_<VENDOR>_BASE_URL`.
    #[must_use]
    pub fn base_url_unchecked_with_env(
        &self,
        vendor: &str,
        env_lookup: impl Fn(&str) -> Option<String>,
    ) -> String {
        let key = base_url_env_key(vendor);
        if let Some(val) = env_lookup(&key).filter(|s| !s.is_empty()) {
            return val.trim_end_matches('/').to_string();
        }
        self.base_url_unchecked(vendor)
    }

    /// Returns and validates the configured base URL for `vendor`.
    ///
    /// Matches `Config.base_url`: returns `Ok("")` when no base URL is configured.
    pub fn base_url(&self, vendor: &str) -> Result<String, EgressError> {
        let url = self.base_url_unchecked(vendor);
        if !url.is_empty() {
            check_base_url(vendor, &url, self.allow_cleartext_base_url)?;
        }
        Ok(url)
    }

    /// Returns and validates the configured base URL for `vendor`, applying an env lookup.
    pub fn base_url_with_env(
        &self,
        vendor: &str,
        env_lookup: impl Fn(&str) -> Option<String>,
    ) -> Result<String, EgressError> {
        let url = self.base_url_unchecked_with_env(vendor, env_lookup);
        if !url.is_empty() {
            check_base_url(vendor, &url, self.allow_cleartext_base_url)?;
        }
        Ok(url)
    }
}

/// Returns a map populated with [`DEFAULT_BASE_URLS`].
#[must_use]
pub fn default_base_urls() -> BTreeMap<String, String> {
    DEFAULT_BASE_URLS
        .iter()
        .map(|&(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

/// Returns the environment variable name overriding `vendor`'s base URL.
///
/// Example: `"openai-compatible"` -> `"FREEFALL_OPENAI_COMPATIBLE_BASE_URL"`.
#[must_use]
pub fn base_url_env_key(vendor: &str) -> String {
    format!(
        "FREEFALL_{}_BASE_URL",
        vendor.to_uppercase().replace('-', "_")
    )
}

/// Returns `true` when `key` may be set by an untrusted working-directory config file.
///
/// Normalizes `-` to `_` before checking [`CWD_CONFIG_ALLOWED`], matching
/// `config.py:_untrusted`.
#[must_use]
pub fn is_cwd_config_key_allowed(key: &str) -> bool {
    let normalized = key.replace('-', "_");
    CWD_CONFIG_ALLOWED.contains(&normalized.as_str())
}

fn parse_env_bool(raw: &str) -> bool {
    matches!(
        raw.to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Splits a spec into `(vendor, rest)` matching `config.py:split_spec`.
///
/// Example: `"openrouter:google/gemini-2.5-flash"` -> `("openrouter", "google/gemini-2.5-flash")`.
/// Bare specs like `" Local "` return `("local", "")`.
#[must_use]
pub fn split_spec(spec: &str) -> (String, String) {
    match spec.split_once(':') {
        None => (spec.trim().to_lowercase(), String::new()),
        Some((vendor, rest)) => (vendor.trim().to_lowercase(), rest.trim().to_string()),
    }
}

/// Parsed URL components required for egress and destination verification.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedUrl {
    scheme: String,
    has_userinfo: bool,
    host: Option<String>,
    path: String,
    has_query: bool,
    has_fragment: bool,
}

/// Strict, dependency-free URL splitter tailored for egress checks.
///
/// Rejects embedded ASCII control characters, whitespace, backslashes in the
/// authority component, malformed IPv6 brackets, and invalid/out-of-range ports
/// so host-confusion tricks fail closed.
fn parse_url(raw: &str) -> Result<ParsedUrl, ()> {
    if raw.is_empty()
        || raw
            .chars()
            .any(|c| c.is_control() || c.is_ascii_whitespace())
    {
        return Err(());
    }

    // Locate scheme separator before any authority/path/query/fragment delimiter.
    let mut scheme = String::new();
    let mut rest = raw;
    if let Some(colon) = raw.find(':') {
        let candidate = &raw[..colon];
        let valid_scheme = !candidate.is_empty()
            && candidate.as_bytes()[0].is_ascii_alphabetic()
            && candidate
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'));
        let before_delim = raw[..colon].find(['/', '?', '#']).is_none();
        if valid_scheme && before_delim {
            scheme = candidate.to_ascii_lowercase();
            rest = &raw[colon + 1..];
        }
    }

    // Optional authority starting with "//".
    let (has_userinfo, host, rest) = if let Some(after_slashes) = rest.strip_prefix("//") {
        let auth_end = after_slashes
            .find(['/', '?', '#'])
            .unwrap_or(after_slashes.len());
        let authority = &after_slashes[..auth_end];
        let tail = &after_slashes[auth_end..];

        if authority.contains('\\') {
            return Err(());
        }

        let (has_userinfo, hostport) = match authority.rsplit_once('@') {
            Some((_, hp)) => (true, hp),
            None => (false, authority),
        };

        let host = parse_hostport(hostport)?;
        (has_userinfo, host, tail)
    } else {
        (false, None, rest)
    };

    // Fragment, query, path.
    let (before_frag, has_fragment) = match rest.split_once('#') {
        Some((b, _)) => (b, true),
        None => (rest, false),
    };
    let (path, has_query) = match before_frag.split_once('?') {
        Some((p, _)) => (p.to_string(), true),
        None => (before_frag.to_string(), false),
    };

    Ok(ParsedUrl {
        scheme,
        has_userinfo,
        host,
        path,
        has_query,
        has_fragment,
    })
}

fn parse_hostport(hostport: &str) -> Result<Option<String>, ()> {
    if hostport.is_empty() {
        return Ok(None);
    }
    if let Some(after_open) = hostport.strip_prefix('[') {
        let close = after_open.find(']').ok_or(())?;
        let inner = &after_open[..close];
        if inner.is_empty() {
            return Err(());
        }
        let trailing = &after_open[close + 1..];
        if !trailing.is_empty() {
            let port_str = trailing.strip_prefix(':').ok_or(())?;
            validate_port(port_str)?;
        }
        return Ok(Some(inner.to_ascii_lowercase()));
    }

    match hostport.split_once(':') {
        Some((host, port_str)) => {
            if port_str.contains(':') {
                // Unbracketed IPv6 literal or malformed host:port:extra.
                return Err(());
            }
            validate_port(port_str)?;
            if host.is_empty() {
                Ok(None)
            } else {
                Ok(Some(host.to_ascii_lowercase()))
            }
        }
        None => Ok(Some(hostport.to_ascii_lowercase())),
    }
}

fn validate_port(port_str: &str) -> Result<(), ()> {
    if port_str.is_empty() {
        return Ok(());
    }
    if !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(());
    }
    port_str.parse::<u16>().map(|_| ()).map_err(|_| ())
}

fn normalize_host(host: &str) -> String {
    host.trim_matches(|c| c == '[' || c == ']')
        .to_lowercase()
        .trim_end_matches('.')
        .to_string()
}

fn unwrap_ipv4_mapped(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(IpAddr::V6(v6), IpAddr::V4),
        v4 => v4,
    }
}

fn is_lan_v4(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    o[0] == 10
        || (o[0] == 172 && (16..=31).contains(&o[1]))
        || (o[0] == 192 && o[1] == 168)
        || (o[0] == 169 && o[1] == 254)
}

fn is_lan_v6(ip: Ipv6Addr) -> bool {
    let s = ip.segments();
    (s[0] & 0xfe00) == 0xfc00 || (s[0] & 0xffc0) == 0xfe80
}

/// Returns `true` strictly when `host` resolves solely to this computer (`config.py:_is_loopback`).
///
/// Accepts `localhost` (with optional trailing `.`), any IPv4 loopback literal
/// (`127.0.0.0/8`), IPv6 loopback (`::1`, `[::1]`), and IPv4-mapped IPv6
/// loopback (`::ffff:127.0.0.1`). Any other DNS name or non-canonical numeric
/// representation returns `false` (fail-closed).
#[must_use]
pub fn is_loopback_host(host: Option<&str>) -> bool {
    let Some(raw) = host else {
        return false;
    };
    if raw.is_empty() {
        return false;
    }
    let name = normalize_host(raw);
    if name == "localhost" {
        return true;
    }
    let Ok(ip) = name.parse::<IpAddr>() else {
        return false;
    };
    unwrap_ipv4_mapped(ip).is_loopback()
}

/// Classifies `host` as loopback, LAN, or remote (`config.py:host_kind`).
///
/// `0.0.0.0`, `::`, and arbitrary DNS hostnames are classified as [`HostKind::Remote`].
#[must_use]
pub fn host_kind(host: Option<&str>) -> HostKind {
    if is_loopback_host(host) {
        return HostKind::Loopback;
    }
    let Some(raw) = host else {
        return HostKind::Remote;
    };
    let name = normalize_host(raw);
    if let Ok(ip) = name.parse::<IpAddr>() {
        return match unwrap_ipv4_mapped(ip) {
            IpAddr::V4(v4) if is_lan_v4(v4) => HostKind::Lan,
            IpAddr::V6(v6) if is_lan_v6(v6) => HostKind::Lan,
            _ => HostKind::Remote,
        };
    }
    if let Some(label) = name.strip_suffix(".local")
        && !label.is_empty()
        && label
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '.')
    {
        return HostKind::Lan;
    }
    HostKind::Remote
}

/// Returns `true` when WebSocket connections to `url` should use the system proxy.
///
/// Loopback destinations connect directly (`false`) so local frames/keys never
/// transit a proxy (`config.py:ws_proxy`).
#[must_use]
pub fn ws_proxy_needed(url: &str) -> bool {
    let Ok(parts) = parse_url(url) else {
        return true;
    };
    !is_loopback_host(parts.host.as_deref())
}

/// Validates a provider base URL (`config.py:check_base_url`).
///
/// Refuses malformed URLs, embedded credentials, non-`http(s)` schemes, missing
/// hosts, and cleartext `http://` to non-loopback hosts unless `allow_cleartext`
/// is `true`. Errors never echo the raw URL.
pub fn check_base_url(vendor: &str, url: &str, allow_cleartext: bool) -> Result<(), EgressError> {
    let parts = parse_url(url).map_err(|()| EgressError::InvalidUrl {
        vendor: vendor.to_string(),
    })?;
    if parts.has_userinfo {
        return Err(EgressError::CredentialsInUrl {
            vendor: vendor.to_string(),
        });
    }
    let Some(host) = parts.host.as_deref().filter(|h| !h.is_empty()) else {
        return Err(EgressError::UnsupportedScheme {
            vendor: vendor.to_string(),
        });
    };
    if !matches!(parts.scheme.as_str(), "http" | "https") {
        return Err(EgressError::UnsupportedScheme {
            vendor: vendor.to_string(),
        });
    }
    if parts.scheme == "http" && !is_loopback_host(Some(host)) && !allow_cleartext {
        return Err(EgressError::CleartextRemote {
            vendor: vendor.to_string(),
            host: host.to_string(),
        });
    }
    Ok(())
}

/// Validates a provider base URL and returns its classified [`HostKind`].
pub fn verify_destination(
    vendor: &str,
    url: &str,
    allow_cleartext: bool,
) -> Result<HostKind, EgressError> {
    check_base_url(vendor, url, allow_cleartext)?;
    let parts = parse_url(url).map_err(|()| EgressError::InvalidUrl {
        vendor: vendor.to_string(),
    })?;
    Ok(host_kind(parts.host.as_deref()))
}

/// Validates a Dexter pointer-lane WebSocket URL (`point/dexter.py:check_url`).
///
/// Errors never echo the raw URL because it may carry credentials.
pub fn check_dexter_url(url: &str) -> Result<(), EgressError> {
    let before_ws = url.split_once("/ws").map_or(url, |(b, _)| b);
    let parts = match parse_url(url) {
        Ok(p) => p,
        Err(()) => {
            if before_ws.contains('@') {
                return Err(EgressError::InvalidPointer {
                    reason:
                        "dexter url must not carry a user or password; set FREEFALL_DEXTER_KEY instead"
                            .to_string(),
                });
            }
            return Err(EgressError::InvalidPointer {
                reason: "dexter url is not a valid URL".to_string(),
            });
        }
    };
    if parts.has_userinfo || before_ws.contains('@') {
        return Err(EgressError::InvalidPointer {
            reason: "dexter url must not carry a user or password; set FREEFALL_DEXTER_KEY instead"
                .to_string(),
        });
    }
    if !matches!(parts.scheme.as_str(), "ws" | "wss")
        || parts.host.as_deref().is_none_or(str::is_empty)
    {
        let scheme = if parts.scheme.is_empty() {
            "none"
        } else {
            &parts.scheme
        };
        return Err(EgressError::InvalidPointer {
            reason: format!(
                "dexter url must be ws:// or wss://host:port/ws (got scheme {scheme:?})"
            ),
        });
    }
    if parts.path != "/ws" || parts.has_query || parts.has_fragment {
        return Err(EgressError::InvalidPointer {
            reason: "dexter-server speaks on the /ws path only".to_string(),
        });
    }
    Ok(())
}

/// Returns `true` when `url` is `ws://` targeting a non-loopback host (`point/dexter.py:cleartext_remote`).
#[must_use]
pub fn cleartext_remote_ws(url: &str) -> bool {
    let Ok(parts) = parse_url(url) else {
        return false;
    };
    parts.scheme == "ws" && !is_loopback_host(parts.host.as_deref())
}

/// Resolves and validates the Dexter pointer-lane URL (`point/__init__.py:pointer_url`).
pub fn pointer_url(spec: &str, cfg: &EgressConfig) -> Result<String, EgressError> {
    let (vendor, rest) = split_spec(spec);
    if vendor != "dexter" {
        return Err(EgressError::InvalidPointer {
            reason: format!("unknown pointer {spec:?} (use dexter or dexter:ws://host:port/ws)"),
        });
    }
    let url = if rest.is_empty() {
        cfg.dexter_url.as_str()
    } else {
        rest.as_str()
    };
    if url.is_empty() {
        return Err(EgressError::InvalidPointer {
            reason: "pointer dexter needs FREEFALL_DEXTER_URL (for example ws://127.0.0.1:8770/ws)"
                .to_string(),
        });
    }
    check_dexter_url(url)?;
    if cleartext_remote_ws(url) && !cfg.dexter_allow_cleartext {
        return Err(EgressError::InvalidPointer {
            reason: format!(
                "{url} would send app frames to another host unencrypted. Use wss:// or an SSH tunnel to a 127.0.0.1 port, or set FREEFALL_DEXTER_ALLOW_CLEARTEXT=1 on a network you trust"
            ),
        });
    }
    Ok(url.to_string())
}

/// Returns `true` when `spec` is an Ollama cloud model tag (`*:cloud` or `*-cloud`).
///
/// The local Ollama (or `openai-compatible`) server forwards these requests to
/// Ollama's cloud servers, so they never count as local regardless of host.
#[must_use]
pub fn is_ollama_cloud(spec: &str) -> bool {
    let lower = spec.trim().to_lowercase();
    lower.ends_with(":cloud") || lower.ends_with("-cloud")
}

/// Returns `true` when `spec` names an on-device speech-to-text model (`audio/local_speech.py:is_local`).
#[must_use]
pub fn is_local_speech_model(spec: &str) -> bool {
    LOCAL_SPEECH_MODELS.contains(&spec)
}

fn loopback_server(cfg: &EgressConfig, vendor: &str) -> bool {
    let Ok(mut url) = cfg.base_url(vendor) else {
        return false;
    };
    if url.is_empty() && vendor == "nemotron" {
        url = NEMOTRON_DEFAULT_BASE_URL.to_string();
    }
    let Ok(parts) = parse_url(&url) else {
        return false;
    };
    is_loopback_host(parts.host.as_deref())
}

/// Returns `true` when `spec` keeps all screen/prompt data on this computer (`egress.py:is_local`).
///
/// An Ollama cloud tag never returns `true`, whatever server answers it.
#[must_use]
pub fn is_local(kind: EgressKind, spec: &str, cfg: &EgressConfig) -> bool {
    if is_ollama_cloud(spec) {
        return false;
    }
    let (vendor, rest) = split_spec(spec);
    if kind == EgressKind::Decider {
        if OFFLINE_DECIDERS.contains(&vendor.as_str()) {
            return true;
        }
        if vendor == "structured" {
            return !rest.is_empty() && is_local(EgressKind::Provider, &rest, cfg);
        }
        return SELF_HOSTED_VENDORS.contains(&vendor.as_str()) && loopback_server(cfg, &vendor);
    }
    if OFFLINE_PROVIDERS.contains(&vendor.as_str()) {
        return true;
    }
    SELF_HOSTED_VENDORS.contains(&vendor.as_str()) && loopback_server(cfg, &vendor)
}

/// Returns `true` when speech-to-text `spec` keeps voice audio on this computer (`egress.py:stt_is_local`).
#[must_use]
pub fn stt_is_local(spec: &str, cfg: &EgressConfig) -> bool {
    let (vendor, _) = split_spec(spec);
    if OFFLINE_STT.contains(&vendor.as_str())
        || vendor == LOCAL_STT_VENDOR
        || is_local_speech_model(spec)
    {
        return true;
    }
    vendor == "openai-compatible" && loopback_server(cfg, &vendor)
}

/// Returns `true` when the configured STT is the loopback Whisper server or an on-device model.
///
/// Matches `audio/local_speech.py:voice_stays_local`.
#[must_use]
pub fn voice_stays_local(cfg: &EgressConfig) -> bool {
    split_spec(&cfg.stt).0 == LOCAL_STT_VENDOR || is_local_speech_model(&cfg.stt)
}

/// Returns `true` when the pointer lane is off or points strictly to loopback.
#[must_use]
pub fn pointer_is_local(cfg: &EgressConfig) -> bool {
    let trimmed = cfg.pointer.trim().to_lowercase();
    if trimmed.is_empty() || trimmed == "off" || trimmed == "none" {
        return true;
    }
    let Ok(url) = pointer_url(&cfg.pointer, cfg) else {
        return false;
    };
    let Ok(parts) = parse_url(&url) else {
        return false;
    };
    is_loopback_host(parts.host.as_deref())
}

/// Returns the specs the user configured for `kind` (`egress.py:configured`).
#[must_use]
pub fn configured(kind: EgressKind, cfg: &EgressConfig) -> Vec<&str> {
    let mut out = Vec::new();
    match kind {
        EgressKind::Decider => {
            out.push(cfg.decider.as_str());
            out.extend(cfg.allowed_deciders.iter().map(String::as_str));
        }
        EgressKind::LiveProvider => {
            out.push(cfg.live_provider.as_str());
            out.extend(cfg.allowed_providers.iter().map(String::as_str));
        }
        EgressKind::Provider => {
            out.push(cfg.provider.as_str());
            out.extend(cfg.allowed_providers.iter().map(String::as_str));
        }
    }
    out
}

/// Returns `true` when, outside Live mode, no screen frame or app text can leave this computer.
///
/// Matches `egress.py:screen_stays_local` (public #2045): read-only, never
/// mutates `cfg`, and treats anything unclear as `false`.
#[must_use]
pub fn screen_stays_local(cfg: &EgressConfig) -> bool {
    let planners: Vec<&str> = configured(EgressKind::Provider, cfg)
        .into_iter()
        .filter(|s| !s.trim().is_empty())
        .collect();
    let deciders: Vec<&str> = configured(EgressKind::Decider, cfg)
        .into_iter()
        .filter(|s| !s.trim().is_empty())
        .collect();

    !planners.is_empty()
        && !planners.iter().any(|s| is_ollama_cloud(s))
        && !deciders.iter().any(|s| is_ollama_cloud(s))
        && planners
            .iter()
            .all(|s| is_local(EgressKind::Provider, s, cfg))
        && deciders
            .iter()
            .all(|s| is_local(EgressKind::Decider, s, cfg))
        && pointer_is_local(cfg)
}

/// Keeps unnamed safety check and STT jobs local when the planner runs on this computer.
///
/// Matches `egress.py:keep_local` (public #1220). Mutates `cfg` and returns
/// plain-language notes describing each change.
pub fn keep_local(cfg: &mut EgressConfig) -> Vec<String> {
    if !is_local(EgressKind::Provider, &cfg.provider, cfg) {
        return Vec::new();
    }
    let why = format!("your model {} runs on this computer", cfg.provider);
    keep_unnamed_local(cfg, &why, "Settings > Voice, or --stt parakeet:v3")
}

/// Moves unnamed safety check (`decider`) and voice (`stt`) jobs to local/off defaults.
///
/// Matches `egress.py:keep_unnamed_local`. Jobs present in `cfg.named` keep
/// the user's explicit choice.
pub fn keep_unnamed_local(cfg: &mut EgressConfig, why: &str, voice_hint: &str) -> Vec<String> {
    let mut notes = Vec::new();
    if !cfg.named.contains("decider") && !is_local(EgressKind::Decider, &cfg.decider, cfg) {
        notes.push(format!(
            "{why}, so the safety check uses the offline 'local' checker instead of {} (set decider to choose a hosted one)",
            cfg.decider
        ));
        cfg.decider = "local".to_string();
    }
    if !cfg.named.contains("stt") && !stt_is_local(&cfg.stt, cfg) {
        notes.push(format!(
            "{why}, so push to talk does not send your voice to {}: pick a speech model on this computer ({voice_hint}), or set stt to choose a hosted one",
            cfg.stt
        ));
        cfg.stt = "off".to_string();
    }
    notes
}

fn same_spec(spec: &str, allowed: &str) -> bool {
    let allowed_trimmed = allowed.trim();
    if allowed_trimmed == "*" {
        return true;
    }
    if is_ollama_cloud(spec) {
        // A bare vendor entry ("ollama") is about a server the user runs: it
        // never authorizes a cloud tag that server forwards off this computer.
        return spec == allowed_trimmed;
    }
    let (vendor, rest) = split_spec(spec);
    let (a_vendor, a_rest) = split_spec(allowed);
    if a_vendor.is_empty() || vendor != a_vendor {
        return false;
    }
    a_rest.is_empty() || rest == a_rest
}

/// Verifies that a caller may pick `spec` for `kind` under `cfg` (`egress.py:check`).
///
/// Returns the trimmed `spec` when it is configured, matched by the user's
/// allowlist, or strictly local; otherwise returns [`EgressError::InvalidSpec`]
/// or [`EgressError::NotAllowed`].
pub fn check(kind: EgressKind, spec: &str, cfg: &EgressConfig) -> Result<String, EgressError> {
    let trimmed = spec.trim();
    if trimmed.is_empty() || spec.chars().count() > MAX_SPEC_LEN {
        return Err(EgressError::InvalidSpec { kind });
    }
    let allowed: Vec<&str> = configured(kind, cfg)
        .into_iter()
        .filter(|s| !s.trim().is_empty())
        .collect();
    if allowed.iter().any(|a| same_spec(trimmed, a)) || is_local(kind, trimmed, cfg) {
        return Ok(trimmed.to_string());
    }
    Err(EgressError::NotAllowed {
        kind,
        spec: trimmed.to_string(),
        allowed: allowed.into_iter().map(str::to_string).collect(),
        setting: kind.allowlist_setting(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg() -> EgressConfig {
        EgressConfig {
            provider: "fake:demo".to_string(),
            decider: "local".to_string(),
            live_provider: "gemini-live:gemini-4-live".to_string(),
            ..EgressConfig::default()
        }
    }

    fn local_screen_cfg() -> EgressConfig {
        EgressConfig {
            provider: "ollama:qwen2.5vl:7b".to_string(),
            decider: "local".to_string(),
            stt: DEFAULT_STT.to_string(),
            ..EgressConfig::default()
        }
    }

    #[test]
    fn split_spec_handles_bare_and_qualified_specs() {
        assert_eq!(
            split_spec("openrouter:google/gemini-2.5-flash"),
            (
                "openrouter".to_string(),
                "google/gemini-2.5-flash".to_string()
            )
        );
        assert_eq!(
            split_spec("  Ollama : gemma4:cloud  "),
            ("ollama".to_string(), "gemma4:cloud".to_string())
        );
        assert_eq!(split_spec(" Local "), ("local".to_string(), String::new()));
        assert_eq!(split_spec(""), (String::new(), String::new()));
    }

    #[test]
    fn configured_and_local_choices_are_allowed() {
        let cfg = test_cfg();
        let cases = [
            (EgressKind::Provider, "fake:demo"),
            (EgressKind::Provider, "fake:other"),
            (EgressKind::Decider, "local"),
            (EgressKind::Decider, "heuristic"),
            (EgressKind::Decider, "none"),
            (EgressKind::Decider, "fake"),
            (EgressKind::Provider, "ollama:llama3"),
            (EgressKind::Provider, "lmstudio:x"),
            (EgressKind::Provider, "vllm:x"),
            (EgressKind::Provider, "openai-compatible:x"),
            (EgressKind::Decider, "nemotron"),
            (EgressKind::Decider, "structured:ollama:llama3"),
            (EgressKind::LiveProvider, "gemini-live:gemini-4-live"),
        ];
        for (kind, spec) in cases {
            assert_eq!(
                check(kind, spec, &cfg).expect("should be allowed"),
                spec,
                "failed for {kind} {spec}"
            );
        }
    }

    #[test]
    fn unconfigured_cloud_backends_are_refused() {
        let cfg = test_cfg();
        let cases = [
            (
                EgressKind::Provider,
                "openrouter:google/gemini-3.1-flash-lite",
            ),
            (EgressKind::Provider, "openai:gpt-5"),
            (EgressKind::Provider, "anthropic:claude"),
            (EgressKind::Provider, "gemini:x"),
            (EgressKind::Provider, "deepseek:x"),
            (EgressKind::Decider, "jev"),
            (EgressKind::Decider, "typesafe"),
            (EgressKind::Decider, "jev:openrouter:typesafe/jev-1.14"),
            (EgressKind::Decider, "openai:gpt-6-luna"),
            (
                EgressKind::Decider,
                "structured:openrouter:google/gemini-2.5-flash",
            ),
            (EgressKind::Decider, "structured:"),
            (EgressKind::LiveProvider, "openai-realtime:gpt-realtime"),
            (EgressKind::LiveProvider, "gemini-live:another-model"),
        ];
        for (kind, spec) in cases {
            let err = check(kind, spec, &cfg).unwrap_err();
            assert!(
                matches!(err, EgressError::NotAllowed { .. }),
                "expected NotAllowed for {kind} {spec}, got {err:?}"
            );
            assert!(err.to_string().contains("not allowed"));
        }
    }

    #[test]
    fn self_hosted_server_off_loopback_is_not_local() {
        let mut cfg = test_cfg();
        cfg.base_urls
            .insert("ollama".to_string(), "http://10.0.0.5:11434/v1".to_string());
        assert!(matches!(
            check(EgressKind::Provider, "ollama:llama3", &cfg),
            Err(EgressError::NotAllowed { .. })
        ));

        cfg.base_urls.insert(
            "nemotron".to_string(),
            "https://decide.example.com/v1".to_string(),
        );
        assert!(matches!(
            check(EgressKind::Decider, "nemotron", &cfg),
            Err(EgressError::NotAllowed { .. })
        ));
    }

    #[test]
    fn allowlist_widens_choices_and_star_opts_out() {
        let mut cfg = test_cfg();
        cfg.allowed_providers = vec!["openrouter".to_string(), "anthropic:claude-x".to_string()];
        cfg.allowed_deciders = vec!["jev".to_string()];

        assert!(check(EgressKind::Provider, "openrouter:any/model", &cfg).is_ok());
        assert!(check(EgressKind::Provider, "anthropic:claude-x", &cfg).is_ok());
        assert!(check(EgressKind::Provider, "anthropic:claude-y", &cfg).is_err());
        assert!(check(EgressKind::Decider, "jev:typesafe/jev-1.14", &cfg).is_ok());
        assert!(check(EgressKind::LiveProvider, "openrouter:x", &cfg).is_ok());

        let mut anything = test_cfg();
        anything.allowed_providers = vec!["*".to_string()];
        anything.allowed_deciders = vec!["*".to_string()];
        assert!(check(EgressKind::Provider, "openai:gpt-5", &anything).is_ok());
        assert!(check(EgressKind::Decider, "jev", &anything).is_ok());
    }

    #[test]
    fn malformed_specs_are_refused() {
        let cfg = test_cfg();
        let long_spec = "x".repeat(MAX_SPEC_LEN + 1);
        for bad in ["", "   ", "\t\n", long_spec.as_str()] {
            let err = check(EgressKind::Provider, bad, &cfg).unwrap_err();
            assert_eq!(
                err,
                EgressError::InvalidSpec {
                    kind: EgressKind::Provider
                }
            );
        }
        // Exactly MAX_SPEC_LEN Unicode scalar values passes the length check.
        let exact_unicode = format!("fake:{}", "é".repeat(MAX_SPEC_LEN - 5));
        assert_eq!(exact_unicode.chars().count(), MAX_SPEC_LEN);
        assert!(check(EgressKind::Provider, &exact_unicode, &cfg).is_ok());
    }

    #[test]
    fn check_trims_valid_spec() {
        let cfg = test_cfg();
        assert_eq!(
            check(EgressKind::Provider, "  fake:demo  ", &cfg).unwrap(),
            "fake:demo"
        );
    }

    #[test]
    fn ollama_cloud_tags_require_exact_entry() {
        let cloud_tags = [
            "ollama:gemma4:cloud",
            "ollama:qwen3-vl:235b-cloud",
            "ollama:gpt-oss:120b-cloud",
        ];

        for spec in cloud_tags {
            assert!(is_ollama_cloud(spec));
            let base = local_screen_cfg();
            assert!(!is_local(EgressKind::Provider, spec, &base));
            assert!(check(EgressKind::Provider, spec, &base).is_err());

            // Bare vendor entry must NOT authorize cloud tags.
            let mut bare_provider = local_screen_cfg();
            bare_provider.allowed_providers = vec!["ollama".to_string()];
            assert!(check(EgressKind::Provider, spec, &bare_provider).is_err());
            assert!(screen_stays_local(&bare_provider));
            assert!(check(EgressKind::Provider, "ollama:llama3", &bare_provider).is_ok());

            let mut bare_decider = local_screen_cfg();
            bare_decider.allowed_deciders = vec!["ollama".to_string()];
            assert!(check(EgressKind::Decider, spec, &bare_decider).is_err());
            assert!(screen_stays_local(&bare_decider));

            // Exact entry DOES authorize it (and makes screen_stays_local false).
            let mut exact = local_screen_cfg();
            exact.allowed_providers = vec!["ollama".to_string(), spec.to_string()];
            assert_eq!(check(EgressKind::Provider, spec, &exact).unwrap(), spec);
            assert!(!screen_stays_local(&exact));
        }

        // Wrapped structured:ollama:*:cloud is also blocked by bare "structured".
        let mut wrapped = local_screen_cfg();
        wrapped.allowed_deciders = vec!["structured".to_string()];
        assert!(
            check(
                EgressKind::Decider,
                "structured:ollama:gemma4:cloud",
                &wrapped
            )
            .is_err()
        );
        wrapped
            .allowed_deciders
            .push("structured:ollama:gemma4:cloud".to_string());
        assert!(
            check(
                EgressKind::Decider,
                "structured:ollama:gemma4:cloud",
                &wrapped
            )
            .is_ok()
        );

        // Case-insensitive detection, suffix-only (cloud-vl:7b is local).
        assert!(is_ollama_cloud("ollama:Qwen3-VL:235B-Cloud"));
        assert!(!is_ollama_cloud("ollama:cloud-vl:7b"));
        assert!(is_local(
            EgressKind::Provider,
            "ollama:cloud-vl:7b",
            &local_screen_cfg()
        ));
    }

    #[test]
    fn screen_stays_local_matches_freefall_matrix() {
        assert!(screen_stays_local(&local_screen_cfg()));

        let mut c = local_screen_cfg();
        c.stt = "whisper-local".to_string();
        assert!(screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.decider = "structured:ollama:qwen2.5vl:7b".to_string();
        assert!(screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.allowed_providers = vec!["lmstudio".to_string()];
        c.allowed_deciders = vec!["heuristic".to_string()];
        assert!(screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.pointer = "dexter:ws://127.0.0.1:8770/ws".to_string();
        assert!(screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.pointer = "dexter".to_string();
        c.dexter_url = "ws://127.0.0.1:8770/ws".to_string();
        assert!(screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.pointer = "off".to_string();
        assert!(screen_stays_local(&c));

        // Remote / uncertain cases must all return false.
        let mut c = local_screen_cfg();
        c.provider = "openai:gpt-6-luna".to_string();
        assert!(!screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.provider = "chatgpt:default".to_string();
        assert!(!screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.decider = "openai:gpt-6-luna".to_string();
        assert!(!screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.decider = "structured:openai:gpt-6-luna".to_string();
        assert!(!screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.allowed_providers = vec!["openrouter".to_string()];
        assert!(!screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.allowed_deciders = vec!["*".to_string()];
        assert!(!screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.base_urls.insert(
            "ollama".to_string(),
            "http://gpu-box.lan:11434/v1".to_string(),
        );
        assert!(!screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.provider = "openai-compatible:gemma4:cloud".to_string();
        c.base_urls.insert(
            "openai-compatible".to_string(),
            "http://127.0.0.1:11434/v1".to_string(),
        );
        assert!(!screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.pointer = "dexter:wss://pointer.example.com/ws".to_string();
        assert!(!screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.pointer = "dexter".to_string();
        assert!(!screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.pointer = "someone-new".to_string();
        assert!(!screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.pointer = "dexter:ws://pointer.lan:8770/ws".to_string();
        c.dexter_allow_cleartext = true;
        assert!(!screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.allowed_providers = vec!["ollama".to_string(), "openai:gpt-6-luna".to_string()];
        assert!(!screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.allowed_deciders = vec!["structured:openrouter".to_string()];
        assert!(!screen_stays_local(&c));

        let mut c = local_screen_cfg();
        c.provider = "lmstudio:qwen".to_string();
        c.base_urls.insert(
            "lmstudio".to_string(),
            "http://192.168.1.9:1234/v1".to_string(),
        );
        assert!(!screen_stays_local(&c));

        // Blank provider list.
        let mut c = local_screen_cfg();
        c.provider = "   ".to_string();
        assert!(!screen_stays_local(&c));
    }

    #[test]
    fn screen_stays_local_respects_env_override_without_mutating_cfg() {
        let cfg = local_screen_cfg();
        let before = cfg.clone();
        assert!(screen_stays_local(&cfg));
        let overridden = cfg.with_env_overrides(|k| {
            (k == "FREEFALL_OLLAMA_BASE_URL").then(|| "http://gpu-box.lan:11434/v1".to_string())
        });
        assert!(!screen_stays_local(&overridden));
        assert_eq!(cfg, before);
    }

    #[test]
    fn keep_local_downgrades_unnamed_hosted_jobs() {
        for provider in [
            "ollama:qwen3-vl:8b",
            "lmstudio:m",
            "vllm:m",
            "openai-compatible:m",
        ] {
            let mut cfg = EgressConfig {
                provider: provider.to_string(),
                ..EgressConfig::default()
            };
            let notes = keep_local(&mut cfg);
            assert_eq!(cfg.decider, "local");
            assert_eq!(cfg.stt, "off");
            assert_eq!(notes.len(), 2);
            assert!(notes[0].contains(&format!("instead of {DEFAULT_DECIDER}")));
            assert!(notes[1].contains(DEFAULT_STT));
        }

        // Hosted planner leaves everything untouched.
        let mut hosted = EgressConfig {
            provider: "openrouter:google/gemini-3.1-flash-lite".to_string(),
            ..EgressConfig::default()
        };
        assert!(keep_local(&mut hosted).is_empty());
        assert_eq!(hosted.decider, DEFAULT_DECIDER);
        assert_eq!(hosted.stt, DEFAULT_STT);

        // User-named hosted jobs are preserved.
        let mut named = EgressConfig {
            provider: "ollama:m".to_string(),
            named: ["decider", "stt"].into_iter().map(str::to_string).collect(),
            ..EgressConfig::default()
        };
        assert!(keep_local(&mut named).is_empty());
        assert_eq!(named.decider, DEFAULT_DECIDER);
        assert_eq!(named.stt, DEFAULT_STT);

        // Local STT and structured local decider are kept even when unnamed.
        for stt in ["parakeet:v3", "whisper-local:base", "fake:hello", "off"] {
            let mut cfg = EgressConfig {
                provider: "ollama:m".to_string(),
                decider: "structured:ollama:m".to_string(),
                stt: stt.to_string(),
                ..EgressConfig::default()
            };
            assert!(keep_local(&mut cfg).is_empty());
            assert_eq!(cfg.decider, "structured:ollama:m");
            assert_eq!(cfg.stt, stt);
        }

        // Remote Ollama with cleartext allowed is NOT local.
        let mut remote = EgressConfig {
            provider: "ollama:m".to_string(),
            allow_cleartext_base_url: true,
            ..EgressConfig::default()
        };
        remote.base_urls.insert(
            "ollama".to_string(),
            "http://gpu-box.lan:11434/v1".to_string(),
        );
        assert!(keep_local(&mut remote).is_empty());
        assert_eq!(remote.decider, DEFAULT_DECIDER);
        assert_eq!(remote.stt, DEFAULT_STT);
    }

    #[test]
    fn voice_stays_local_checks_whisper_and_on_device_models() {
        let mut cfg = EgressConfig::default();
        assert!(!voice_stays_local(&cfg));
        cfg.stt = "whisper-local:base".to_string();
        assert!(voice_stays_local(&cfg));
        cfg.stt = "parakeet:v3".to_string();
        assert!(voice_stays_local(&cfg));
        cfg.stt = "fake:hello".to_string();
        assert!(!voice_stays_local(&cfg));
        assert!(stt_is_local("fake:hello", &cfg));
        assert!(stt_is_local("off", &cfg));
        assert!(stt_is_local("openai-compatible:whisper-1", &cfg));
    }

    #[test]
    fn host_locality_and_classification() {
        for h in [
            "localhost",
            "LOCALHOST.",
            "127.0.0.1",
            "127.42.0.1",
            "::1",
            "[::1]",
            "::ffff:127.0.0.1",
            "[::ffff:127.0.0.1]",
        ] {
            assert!(is_loopback_host(Some(h)), "expected loopback: {h}");
            assert_eq!(host_kind(Some(h)), HostKind::Loopback);
        }

        for h in [
            "10.0.0.5",
            "172.16.0.1",
            "172.31.255.255",
            "192.168.1.9",
            "169.254.1.2",
            "fd12::1",
            "fe80::1",
            "::ffff:192.168.1.9",
            "macbook.local",
            "macbook.local.",
        ] {
            assert!(!is_loopback_host(Some(h)), "not loopback: {h}");
            assert_eq!(host_kind(Some(h)), HostKind::Lan, "expected LAN: {h}");
        }

        for h in [
            "0.0.0.0",
            "::",
            "api.openai.com",
            "127.0.0.1.evil.com",
            "sub.localhost",
            ".local",
            "2130706433",
            "0x7f000001",
            "172.32.0.1",
        ] {
            assert!(!is_loopback_host(Some(h)), "not loopback: {h}");
            assert_eq!(host_kind(Some(h)), HostKind::Remote, "expected Remote: {h}");
        }

        assert!(!is_loopback_host(None));
        assert_eq!(host_kind(None), HostKind::Remote);
    }

    #[test]
    fn base_url_verification_blocks_credentials_bad_schemes_and_cleartext() {
        assert_eq!(
            verify_destination("ollama", "http://127.0.0.1:11434/v1", false).unwrap(),
            HostKind::Loopback
        );
        assert_eq!(
            verify_destination("openai", "https://api.openai.com/v1", false).unwrap(),
            HostKind::Remote
        );
        assert_eq!(
            verify_destination("ollama", "http://10.0.0.5:11434/v1", true).unwrap(),
            HostKind::Lan
        );

        let err =
            check_base_url("ollama", "http://user:s3cr3t@127.0.0.1:11434/v1", false).unwrap_err();
        assert_eq!(
            err,
            EgressError::CredentialsInUrl {
                vendor: "ollama".to_string()
            }
        );
        assert!(!err.to_string().contains("s3cr3t"));

        assert!(matches!(
            check_base_url("ollama", "http://10.0.0.5:11434/v1", false),
            Err(EgressError::CleartextRemote { .. })
        ));
        assert!(matches!(
            check_base_url("ollama", "ftp://127.0.0.1:21/v1", false),
            Err(EgressError::UnsupportedScheme { .. })
        ));
        assert!(matches!(
            check_base_url("ollama", "http://127.0.0.1\\@evil.com/v1", false),
            Err(EgressError::InvalidUrl { .. })
        ));
        assert!(matches!(
            check_base_url("ollama", "http://[::1]:99999/v1", false),
            Err(EgressError::InvalidUrl { .. })
        ));
    }

    #[test]
    fn dexter_url_and_ws_proxy_verification() {
        assert!(check_dexter_url("ws://127.0.0.1:8770/ws").is_ok());
        assert!(check_dexter_url("wss://dexter.example.com:8770/ws").is_ok());
        assert!(!ws_proxy_needed("ws://127.0.0.1:8770/ws"));
        assert!(!ws_proxy_needed("ws://[::1]:8770/ws"));
        assert!(ws_proxy_needed("wss://dexter.example.com/ws"));

        assert!(cleartext_remote_ws("ws://10.0.0.5:8770/ws"));
        assert!(!cleartext_remote_ws("ws://127.0.0.1:8770/ws"));
        assert!(!cleartext_remote_ws("wss://10.0.0.5:8770/ws"));

        let cred_err = check_dexter_url("ws://user:topsecret@127.0.0.1:8770/ws").unwrap_err();
        assert!(!cred_err.to_string().contains("topsecret"));
        assert!(check_dexter_url("ws://127.0.0.1:8770/other").is_err());
        assert!(check_dexter_url("ws://127.0.0.1:8770/ws?k=v").is_err());
        assert!(check_dexter_url("ws://127.0.0.1:8770/ws#frag").is_err());
        assert!(check_dexter_url("https://127.0.0.1:8770/ws").is_err());
    }

    #[test]
    fn cwd_config_allowlist_blocks_egress_keys() {
        assert!(is_cwd_config_key_allowed("exclude_bundle_ids"));
        assert!(is_cwd_config_key_allowed("jpeg-quality"));
        for forbidden in [
            "allowed_providers",
            "allowed_deciders",
            "provider",
            "decider",
            "live_provider",
            "base_urls",
            "stt",
            "pointer",
            "dexter_url",
            "dexter_allow_cleartext",
            "named",
        ] {
            assert!(
                !is_cwd_config_key_allowed(forbidden),
                "must forbid {forbidden}"
            );
        }
    }

    #[test]
    fn env_key_and_clear_internal_work() {
        assert_eq!(
            base_url_env_key("openai-compatible"),
            "FREEFALL_OPENAI_COMPATIBLE_BASE_URL"
        );
        let mut cfg = EgressConfig::default();
        cfg.named.insert("decider".to_string());
        cfg.clear_internal();
        assert!(cfg.named.is_empty());
    }
}
