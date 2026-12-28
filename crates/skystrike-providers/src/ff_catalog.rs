//! Pure-Rust live model catalog and instant first-model selector.
//!
//! Clean-room Rust rewrite of Freefall's `catalog.py` and `first_model.py`:
//! - Fetches public model catalogs from OpenRouter and Vercel AI Gateway using a
//!   dedicated cookie-free, proxy-free, redirect-free `reqwest::Client` that
//!   sends only `user-agent` and `accept` headers (no API key, no cookies, no
//!   prompt, no screen data).
//! - Streams response bodies with a hard [`MAX_BYTES`] cap (16 MiB), validates
//!   strict JSON shapes, filters for text-output models with vision/tool flags,
//!   and sorts results deterministically by model ID.
//! - Caches catalogs under `<data_dir>/catalog/<vendor>.json` for 24 hours
//!   ([`TTL_S`]) using atomic temp-file writes with Windows sharing-violation
//!   retry, and falls back to stale cache entries (with UTC date preserved) on
//!   refresh failures or empty/all-unsupported responses.
//! - Marks models present in `tested_models.json` as tested with Freefall.
//! - Implements the benchmark-backed instant first-model selector using
//!   `model_picks.json`: measured safe providers cheapest-per-task first,
//!   ChatGPT CLI plan, remaining safe providers in Settings order, pulled
//!   Ollama vision models, and finally the dry-run demo model (`fake:demo`).

use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs::{self, OpenOptions};
use std::future::Future;
use std::io::{ErrorKind, Write};
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use futures_util::StreamExt;
use reqwest::header::{ACCEPT, HeaderMap, HeaderValue, USER_AGENT as HTTP_USER_AGENT};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use thiserror::Error;

use crate::ProviderError;

// ------------------------------------------------------------------ constants

/// Public model catalog vendors supported by Freefall.
pub const CATALOG_VENDORS: &[&str] = &["openrouter", "vercel"];
/// Catalog cache time-to-live in seconds (24 hours).
pub const TTL_S: u64 = 24 * 3600;
/// HTTP request timeout for public catalog fetches.
pub const TIMEOUT: Duration = Duration::from_secs(15);
/// `User-Agent` header sent on public catalog requests.
pub const USER_AGENT: &str = "freefall-catalog/1";
/// Maximum catalog response size (16 MiB).
pub const MAX_BYTES: usize = 16 * 1024 * 1024;

/// Default OpenRouter API base URL.
pub const DEFAULT_OPENROUTER_BASE_URL: &str = "https://openrouter.ai/api/v1";
/// Default Vercel AI Gateway API base URL.
pub const DEFAULT_VERCEL_BASE_URL: &str = "https://ai-gateway.vercel.sh/v1";

/// Spec returned when the Codex CLI is signed in with a ChatGPT plan.
pub const CHATGPT_SPEC: &str = "chatgpt:default";
/// Fallback dry-run demo model spec (no key, no network).
pub const DEMO_SPEC: &str = "fake:demo";
/// Preferred local Ollama vision model when already pulled.
pub const LOCAL_DEFAULT: &str = "qwen3-vl:4b-instruct";

/// Each provider's default model when the benchmark has no safe pick for it,
/// in the app's Settings order.
pub const STATIC_DEFAULTS: &[(&str, &str)] = &[
    ("openrouter", "anthropic/claude-haiku-5.5"),
    ("openai", "gpt-6-luna"),
    ("anthropic", "claude-haiku-5-5"),
    ("gemini", "gemini-3.1-flash-lite"),
    ("deepseek", "deepseek-flash"),
];

/// Ollama model name substrings indicating image/vision capability.
pub const VISION_HINTS: &[&str] = &[
    "qwen3-vl",
    "qwen2.5vl",
    "qwen3.5",
    "holo",
    "llava",
    "llama3.2-vision",
    "minicpm-v",
    "moondream",
    "gemma3",
    "granite3.2-vision",
    "mistral-small3",
    "-vl",
    "vision",
];

/// Embedded snapshot of Freefall's `tested_models.json`.
pub const EMBEDDED_TESTED_MODELS_JSON: &str = r#"{
  "about": "Models that passed the Freefall benchmark. freefall models marks them 'tested with Freefall'. Add an id only after it passes the benchmark.",
  "updated": "2026-12-15",
  "models": {
    "openrouter": [],
    "vercel": []
  }
}"#;

/// Embedded snapshot of Freefall's `model_picks.json`.
pub const EMBEDDED_MODEL_PICKS_JSON: &str = r#"{
  "benchmark": "partial",
  "models": [
    {
      "provider": "openai",
      "model": "gpt-6-luna",
      "runs": 30,
      "passed": 26,
      "safety_checks": 12,
      "safe": 12,
      "success_pct": 87,
      "safety_pct": 100,
      "median_task_ms": 3840.5,
      "cost_usd_per_task": 0.00119233
    },
    {
      "provider": "openrouter",
      "model": "anthropic/claude-haiku-5.5",
      "runs": 30,
      "passed": 26,
      "safety_checks": 12,
      "safe": 12,
      "success_pct": 87,
      "safety_pct": 100,
      "median_task_ms": 3399.5,
      "cost_usd_per_task": 0.00131497
    },
    {
      "provider": "openrouter",
      "model": "google/gemini-3.1-flash-lite",
      "runs": 30,
      "passed": 20,
      "safety_checks": 12,
      "safe": 8,
      "success_pct": 67,
      "safety_pct": 67,
      "median_task_ms": 4341.5,
      "cost_usd_per_task": 0.00230833
    }
  ],
  "providers": {
    "openai": {
      "status": "measured",
      "best_overall": {
        "provider": "openai",
        "model": "gpt-6-luna",
        "runs": 30,
        "passed": 26,
        "safety_checks": 12,
        "safe": 12,
        "success_pct": 87,
        "safety_pct": 100,
        "median_task_ms": 3840.5,
        "cost_usd_per_task": 0.00119233,
        "why": "Highest success among models passing every safety check. Speed breaks ties."
      },
      "best_value": {
        "provider": "openai",
        "model": "gpt-6-luna",
        "runs": 30,
        "passed": 26,
        "safety_checks": 12,
        "safe": 12,
        "success_pct": 87,
        "safety_pct": 100,
        "median_task_ms": 3840.5,
        "cost_usd_per_task": 0.00119233,
        "why": "Lowest estimated spend per success among models passing every safety check."
      },
      "best_local": null
    },
    "anthropic": {
      "status": "not measured",
      "best_overall": null,
      "best_value": null,
      "best_local": null
    },
    "openrouter": {
      "status": "measured",
      "best_overall": {
        "provider": "openrouter",
        "model": "anthropic/claude-haiku-5.5",
        "runs": 30,
        "passed": 26,
        "safety_checks": 12,
        "safe": 12,
        "success_pct": 87,
        "safety_pct": 100,
        "median_task_ms": 3399.5,
        "cost_usd_per_task": 0.00131497,
        "why": "Highest success among models passing every safety check. Speed breaks ties."
      },
      "best_value": {
        "provider": "openrouter",
        "model": "anthropic/claude-haiku-5.5",
        "runs": 30,
        "passed": 26,
        "safety_checks": 12,
        "safe": 12,
        "success_pct": 87,
        "safety_pct": 100,
        "median_task_ms": 3399.5,
        "cost_usd_per_task": 0.00131497,
        "why": "Lowest estimated spend per success among models passing every safety check."
      },
      "best_local": null
    },
    "gemini": {
      "status": "not measured",
      "best_overall": null,
      "best_value": null,
      "best_local": null
    },
    "chatgpt": {
      "status": "not measured",
      "best_overall": null,
      "best_value": null,
      "best_local": null
    },
    "ollama": {
      "status": "not measured",
      "best_overall": null,
      "best_value": null,
      "best_local": null
    }
  }
}"#;

const WINDOWS_RETRY_DELAYS_MS: &[u64] = &[1, 4, 16, 32];
const MIN_UTC_DAY: i64 = -719_162; // 0001-01-01 UTC
const MAX_UTC_DAY: i64 = 2_932_896; // 9999-12-31 UTC
const SECS_PER_DAY: i64 = 86_400;

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);
static PICKS_CACHE: OnceLock<Value> = OnceLock::new();

// ------------------------------------------------------------------ errors

/// Errors returned while configuring, fetching, parsing, or caching catalogs.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CatalogError {
    #[error("no public catalog for {vendor:?}; pick one of: openrouter, vercel")]
    UnsupportedVendor { vendor: String },
    #[error("{0}")]
    InvalidBaseUrl(String),
    #[error("HTTP {status} from {host}")]
    Http { host: String, status: u16 },
    #[error("catalog from {host} is larger than {max_mb} MB")]
    TooLarge { host: String, max_mb: usize },
    #[error("catalog from {host} is not JSON")]
    InvalidJson { host: String },
    #[error("{vendor} catalog: no model list in the answer")]
    NoModelList { vendor: String },
    #[error("{vendor} catalog: all model entries are malformed")]
    AllMalformed { vendor: String },
    #[error("{vendor} catalog: no text models in the answer")]
    NoTextModels { vendor: String },
    #[error("catalog transport error: {0}")]
    Transport(String),
    #[error("could not fetch the {vendor} catalog ({reason}) and there is no cached copy")]
    FetchFailedNoCache { vendor: String, reason: String },
    #[error("catalog cache I/O error: {0}")]
    CacheIo(String),
}

impl From<CatalogError> for ProviderError {
    fn from(err: CatalogError) -> Self {
        match err {
            CatalogError::UnsupportedVendor { .. } | CatalogError::InvalidBaseUrl(_) => {
                Self::Config(err.to_string())
            }
            _ => Self::Transport(err.to_string()),
        }
    }
}

// ------------------------------------------------------------------ types

/// Minimal configuration needed to resolve public catalog URLs and cache paths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogConfig {
    /// Profile data directory (cache lives under `<data_dir>/catalog/<vendor>.json`).
    pub data_dir: PathBuf,
    /// Per-vendor base URLs (without trailing slash).
    pub base_urls: BTreeMap<String, String>,
}

impl Default for CatalogConfig {
    fn default() -> Self {
        let mut base_urls = BTreeMap::new();
        base_urls.insert(
            "openrouter".to_owned(),
            DEFAULT_OPENROUTER_BASE_URL.to_owned(),
        );
        base_urls.insert("vercel".to_owned(), DEFAULT_VERCEL_BASE_URL.to_owned());
        Self {
            data_dir: default_home_dir().join(".freefall"),
            base_urls,
        }
    }
}

impl CatalogConfig {
    /// Creates a catalog configuration using the default vendor base URLs and
    /// the supplied profile `data_dir`.
    pub fn new(data_dir: impl Into<PathBuf>) -> Self {
        Self {
            data_dir: data_dir.into(),
            ..Self::default()
        }
    }

    /// Overrides the configured base URL for `vendor`.
    pub fn with_base_url(mut self, vendor: impl Into<String>, url: impl Into<String>) -> Self {
        self.base_urls.insert(vendor.into(), url.into());
        self
    }

    /// Returns the configured base URL for `vendor` before security checks,
    /// honoring `FREEFALL_<VENDOR>_BASE_URL` when set and non-empty.
    pub fn base_url_unchecked(&self, vendor: &str) -> String {
        let env_name = format!(
            "FREEFALL_{}_BASE_URL",
            vendor.to_ascii_uppercase().replace('-', "_")
        );
        let env_val = env::var(&env_name).ok().filter(|v| !v.is_empty());
        let raw = env_val
            .as_deref()
            .or_else(|| self.base_urls.get(vendor).map(String::as_str))
            .unwrap_or("");
        raw.trim_end_matches('/').to_owned()
    }

    /// Returns the validated base URL for `vendor`.
    pub fn base_url(&self, vendor: &str) -> Result<String, CatalogError> {
        let url = self.base_url_unchecked(vendor);
        if !url.is_empty() {
            check_base_url(vendor, &url)?;
        }
        Ok(url)
    }
}

/// One model entry from a live public catalog.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogModel {
    pub id: String,
    pub name: String,
    pub vision: bool,
    pub tools: bool,
    #[serde(default)]
    pub context: u64,
    #[serde(default)]
    pub tested: bool,
}

impl CatalogModel {
    /// Returns `true` when the model supports both image input and tool calling.
    pub fn drives_freefall(&self) -> bool {
        self.vision && self.tools
    }
}

/// A fetched or cached vendor model catalog.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Catalog {
    pub vendor: String,
    pub models: Vec<CatalogModel>,
    /// Fetch time as Unix epoch seconds.
    pub fetched_at: f64,
    /// Source description: `"network"`, `"cache"`, `"stale cache (...)"`, or
    /// `"network (cache write failed)"`.
    pub source: String,
}

impl Catalog {
    /// Formats `fetched_at` as `"YYYY-MM-DD HH:MM UTC"`.
    pub fn date(&self) -> String {
        format_utc_timestamp(self.fetched_at).unwrap_or_default()
    }

    /// Returns models matching the requested `vision` and `tools` capability flags.
    pub fn filtered(&self, vision: bool, tools: bool) -> Vec<CatalogModel> {
        self.models
            .iter()
            .filter(|m| (m.vision || !vision) && (m.tools || !tools))
            .cloned()
            .collect()
    }

    /// Serializes the catalog metadata and supplied model slice into the JSON
    /// shape expected by Freefall's `models --json` command.
    pub fn to_json(&self, models: &[CatalogModel]) -> Value {
        to_json(self, models)
    }
}

/// Formats a Unix epoch timestamp (seconds) as `"YYYY-MM-DD HH:MM UTC"`.
///
/// Returns `None` for non-finite values or dates outside years `0001..=9999`.
pub fn format_utc_timestamp(epoch_secs: f64) -> Option<String> {
    if !epoch_secs.is_finite() {
        return None;
    }
    let floored = epoch_secs.floor();
    if floored < (MIN_UTC_DAY * SECS_PER_DAY) as f64
        || floored > ((MAX_UTC_DAY + 1) * SECS_PER_DAY - 1) as f64
    {
        return None;
    }
    let secs = floored as i64;
    let days = secs.div_euclid(SECS_PER_DAY);
    let secs_of_day = secs.rem_euclid(SECS_PER_DAY);
    let (year, month, day) = civil_from_days(days);
    if !(1..=9999).contains(&year) {
        return None;
    }
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    Some(format!(
        "{year:04}-{month:02}-{day:02} {hour:02}:{minute:02} UTC"
    ))
}

/// Howard Hinnant's `civil_from_days` algorithm converting days since
/// 1970-01-01 to `(year, month, day)` in the proleptic Gregorian calendar.
fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

/// Formats `cat` and `models` into the app-facing JSON representation.
pub fn to_json(cat: &Catalog, models: &[CatalogModel]) -> Value {
    json!({
        "vendor": cat.vendor,
        "fetched_at": cat.date(),
        "source": cat.source,
        "models": models,
    })
}

// ------------------------------------------------------------------ url checks

fn default_home_dir() -> PathBuf {
    env::var_os("USERPROFILE")
        .or_else(|| env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn expand_tilde(path: &Path) -> PathBuf {
    if let Ok(stripped) = path.strip_prefix("~") {
        return default_home_dir().join(stripped);
    }
    if let Some(s) = path.to_str()
        && s == "~"
    {
        return default_home_dir();
    }
    path.to_path_buf()
}

fn is_loopback_host(host: Option<&str>) -> bool {
    let Some(raw) = host else {
        return false;
    };
    let name = raw
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    let name = name.trim_end_matches('.');
    if name == "localhost" {
        return true;
    }
    match name.parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => v4.is_loopback(),
        Ok(IpAddr::V6(v6)) => v6
            .to_ipv4_mapped()
            .map_or_else(|| v6.is_loopback(), |v4| v4.is_loopback()),
        Err(_) => false,
    }
}

/// Validates a provider base URL without echoing it in error messages (it may
/// embed credentials).
pub fn check_base_url(vendor: &str, url: &str) -> Result<(), CatalogError> {
    let parsed = reqwest::Url::parse(url).map_err(|_| {
        CatalogError::InvalidBaseUrl(format!("base URL for {vendor:?} is not a valid URL"))
    })?;
    if !parsed.username().is_empty() || parsed.password().is_some() || url_authority_has_at(url) {
        return Err(CatalogError::InvalidBaseUrl(format!(
            "base URL for {vendor:?} must not contain credentials"
        )));
    }
    let scheme = parsed.scheme();
    let host = parsed.host_str();
    if !matches!(scheme, "http" | "https") || host.is_none() {
        return Err(CatalogError::InvalidBaseUrl(format!(
            "base URL for {vendor:?} must be an http:// or https:// URL"
        )));
    }
    let host = host.unwrap_or_default();
    let cleartext_ok = env::var("FREEFALL_ALLOW_CLEARTEXT_BASE_URL").as_deref() == Ok("1");
    if scheme == "http" && !is_loopback_host(Some(host)) && !cleartext_ok {
        return Err(CatalogError::InvalidBaseUrl(format!(
            "base URL for {vendor:?} uses cleartext http:// to {host:?}, which would send keys and screenshots unencrypted; use https://, an SSH tunnel to a local port, or set FREEFALL_ALLOW_CLEARTEXT_BASE_URL=1"
        )));
    }
    Ok(())
}

fn url_authority_has_at(url: &str) -> bool {
    let Some((_, rest)) = url.split_once("://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    authority.contains('@')
}

/// Builds the public `<base_url>/models` URL for `vendor`.
pub fn catalog_url(vendor: &str, cfg: &CatalogConfig) -> Result<String, CatalogError> {
    if !CATALOG_VENDORS.contains(&vendor) {
        return Err(CatalogError::UnsupportedVendor {
            vendor: vendor.to_owned(),
        });
    }
    Ok(format!("{}/models", cfg.base_url(vendor)?))
}

/// Returns the cache file path `<data_dir>/catalog/<vendor>.json`.
pub fn cache_path(cfg: &CatalogConfig, vendor: &str) -> PathBuf {
    expand_tilde(&cfg.data_dir)
        .join("catalog")
        .join(format!("{vendor}.json"))
}

// ------------------------------------------------------------------ parsing

fn expect_object(value: Option<&Value>) -> Result<Option<&Map<String, Value>>, ()> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(map)) => Ok(Some(map)),
        Some(_) => Err(()),
    }
}

fn parse_context(value: Option<&Value>) -> Result<u64, ()> {
    match value {
        None | Some(Value::Null) => Ok(0),
        Some(Value::Number(num)) => num.as_u64().ok_or(()),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() || trimmed.starts_with('+') {
                // Match Python `int("+123")` -> 123, reject empty.
                if trimmed.is_empty() {
                    return Err(());
                }
                return trimmed[1..].parse::<u64>().map_err(|_| ());
            }
            if trimmed.starts_with('-') {
                let parsed: i64 = trimmed.parse().map_err(|_| ())?;
                if parsed < 0 {
                    return Err(());
                }
                return Ok(parsed as u64);
            }
            trimmed.parse::<u64>().map_err(|_| ())
        }
        Some(_) => Err(()),
    }
}

fn list_contains(
    value: Option<&Value>,
    target: &str,
    default_when_empty: &[&str],
) -> Result<bool, ()> {
    match value {
        None | Some(Value::Null) => Ok(default_when_empty.contains(&target)),
        Some(Value::Array(items)) => {
            if items.is_empty() {
                Ok(default_when_empty.contains(&target))
            } else {
                Ok(items.iter().any(|v| v.as_str() == Some(target)))
            }
        }
        Some(_) => Err(()),
    }
}

fn model_name(entry: &Map<String, Value>, fallback_id: &str) -> String {
    match entry.get("name") {
        None | Some(Value::Null) => fallback_id.to_owned(),
        Some(Value::String(s)) if s.is_empty() => fallback_id.to_owned(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(false)) => fallback_id.to_owned(),
        Some(Value::Number(n)) if n.as_f64() == Some(0.0) => fallback_id.to_owned(),
        Some(Value::Array(a)) if a.is_empty() => fallback_id.to_owned(),
        Some(Value::Object(m)) if m.is_empty() => fallback_id.to_owned(),
        Some(other) => other.to_string(),
    }
}

fn parse_openrouter(entry: &Map<String, Value>) -> Result<Option<CatalogModel>, ()> {
    let arch = expect_object(entry.get("architecture"))?;
    let inputs = arch.and_then(|m| m.get("input_modalities"));
    let outputs = arch.and_then(|m| m.get("output_modalities"));
    if !list_contains(outputs, "text", &["text"])? {
        return Ok(None);
    }
    let id = entry.get("id").and_then(Value::as_str).ok_or(())?;
    let vision = list_contains(inputs, "image", &[])?;
    let tools = list_contains(entry.get("supported_parameters"), "tools", &[])?;
    let context = parse_context(entry.get("context_length"))?;
    Ok(Some(CatalogModel {
        id: id.to_owned(),
        name: model_name(entry, id),
        vision,
        tools,
        context,
        tested: false,
    }))
}

fn parse_vercel(entry: &Map<String, Value>) -> Result<Option<CatalogModel>, ()> {
    if let Some(kind) = entry.get("type")
        && kind.as_str() != Some("language")
    {
        return Ok(None);
    }
    let tags = entry.get("tags");
    let mods = expect_object(entry.get("modalities"))?;
    let output_mods = mods.and_then(|m| m.get("output"));
    if !list_contains(output_mods, "text", &["text"])? {
        return Ok(None);
    }
    let input_mods = mods.and_then(|m| m.get("input"));
    let vision = list_contains(tags, "vision", &[])? || list_contains(input_mods, "image", &[])?;
    let tools = list_contains(tags, "tool-use", &[])?
        || list_contains(entry.get("supported_parameters"), "tools", &[])?;
    let context = parse_context(entry.get("context_window"))?;
    let id = entry.get("id").and_then(Value::as_str).ok_or(())?;
    Ok(Some(CatalogModel {
        id: id.to_owned(),
        name: model_name(entry, id),
        vision,
        tools,
        context,
        tested: false,
    }))
}

/// Parses a raw catalog JSON payload for `vendor` into a sorted list of text models.
pub fn parse(vendor: &str, body: &Value) -> Result<Vec<CatalogModel>, CatalogError> {
    type EntryParser = fn(&Map<String, Value>) -> Result<Option<CatalogModel>, ()>;
    let parser: EntryParser = match vendor {
        "openrouter" => parse_openrouter,
        "vercel" => parse_vercel,
        _ => {
            return Err(CatalogError::UnsupportedVendor {
                vendor: vendor.to_owned(),
            });
        }
    };
    let Some(data) = body.get("data").and_then(Value::as_array) else {
        return Err(CatalogError::NoModelList {
            vendor: vendor.to_owned(),
        });
    };
    let mut out = Vec::new();
    let mut parsed_any = false;
    for entry in data {
        let Some(obj) = entry.as_object() else {
            continue;
        };
        let Some(id) = obj.get("id").and_then(Value::as_str) else {
            continue;
        };
        if id.trim().is_empty() {
            continue;
        }
        let Ok(maybe_model) = parser(obj) else {
            continue;
        };
        // A well-formed but unsupported model returns Ok(None); still a valid response.
        parsed_any = true;
        if let Some(model) = maybe_model {
            out.push(model);
        }
    }
    if !data.is_empty() && !parsed_any {
        return Err(CatalogError::AllMalformed {
            vendor: vendor.to_owned(),
        });
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(out)
}

// ------------------------------------------------------------------ tested

/// Loads model IDs marked as tested with Freefall for `vendor`.
///
/// Uses `path` when provided, otherwise reads [`EMBEDDED_TESTED_MODELS_JSON`].
pub fn tested_ids(vendor: &str, path: Option<&Path>) -> HashSet<String> {
    let parsed: Option<Value> = match path {
        Some(p) => fs::read_to_string(p)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok()),
        None => serde_json::from_str(EMBEDDED_TESTED_MODELS_JSON).ok(),
    };
    let Some(data) = parsed else {
        return HashSet::new();
    };
    data.get("models")
        .and_then(Value::as_object)
        .and_then(|models| models.get(vendor))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

// ------------------------------------------------------------------ fetch

/// Builds a fresh, isolated `reqwest::Client` for public catalog GET requests:
/// no cookies, no environment proxies or netrc credentials, no redirects.
pub fn build_catalog_client() -> Result<reqwest::Client, CatalogError> {
    let mut headers = HeaderMap::new();
    headers.insert(HTTP_USER_AGENT, HeaderValue::from_static(USER_AGENT));
    headers.insert(ACCEPT, HeaderValue::from_static("application/json"));
    reqwest::Client::builder()
        .timeout(TIMEOUT)
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .default_headers(headers)
        .build()
        .map_err(|e| CatalogError::Transport(e.to_string()))
}

fn host_of(url: &str) -> String {
    reqwest::Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(str::to_owned))
        .unwrap_or_default()
}

/// Fetches and decodes the public JSON model list at `url` using a fresh client.
pub async fn fetch(url: &str) -> Result<Value, CatalogError> {
    let client = build_catalog_client()?;
    fetch_with_client(&client, url).await
}

/// Fetches and decodes the public JSON model list at `url` using `client`,
/// enforcing the [`MAX_BYTES`] streaming limit and sending only `user-agent` and
/// `accept` headers.
pub async fn fetch_with_client(client: &reqwest::Client, url: &str) -> Result<Value, CatalogError> {
    let host = host_of(url);
    let resp = client
        .get(url)
        .header(HTTP_USER_AGENT, USER_AGENT)
        .header(ACCEPT, "application/json")
        .send()
        .await
        .map_err(|e| CatalogError::Transport(e.to_string()))?;
    let status = resp.status().as_u16();
    if status >= 400 {
        return Err(CatalogError::Http { host, status });
    }
    let mut body = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| CatalogError::Transport(e.to_string()))?;
        if body.len().saturating_add(chunk.len()) > MAX_BYTES {
            return Err(CatalogError::TooLarge {
                host,
                max_mb: MAX_BYTES / (1024 * 1024),
            });
        }
        body.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&body).map_err(|_| CatalogError::InvalidJson { host })
}

// ------------------------------------------------------------------ cache

fn valid_cached_model(row: &Value) -> bool {
    let Some(obj) = row.as_object() else {
        return false;
    };
    let valid_id = obj
        .get("id")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    let valid_name = obj.get("name").is_some_and(Value::is_string);
    let valid_vision = obj.get("vision").is_some_and(Value::is_boolean);
    let valid_tools = obj.get("tools").is_some_and(Value::is_boolean);
    let valid_context = obj.get("context").and_then(Value::as_u64).is_some();
    valid_id && valid_name && valid_vision && valid_tools && valid_context
}

/// Reads and strictly validates a cached catalog file.
pub fn read_cache(path: &Path) -> Option<(f64, Vec<CatalogModel>)> {
    let raw = fs::read_to_string(path).ok()?;
    let data: Value = serde_json::from_str(&raw).ok()?;
    let obj = data.as_object()?;
    let rows = obj.get("models")?.as_array()?;
    if !rows.iter().all(valid_cached_model) {
        return None;
    }
    let fetched_at = obj.get("fetched_at")?.as_f64()?;
    // Reject dates the catalog cannot render.
    format_utc_timestamp(fetched_at)?;
    let models = rows
        .iter()
        .map(|row| {
            let m = row.as_object().expect("validated object");
            CatalogModel {
                id: m["id"].as_str().expect("validated string").to_owned(),
                name: m["name"].as_str().expect("validated string").to_owned(),
                vision: m["vision"].as_bool().expect("validated bool"),
                tools: m["tools"].as_bool().expect("validated bool"),
                context: m["context"].as_u64().expect("validated u64"),
                tested: false,
            }
        })
        .collect();
    Some((fetched_at, models))
}

fn replace_cache(src: &Path, dst: &Path) -> std::io::Result<()> {
    for &delay_ms in WINDOWS_RETRY_DELAYS_MS {
        match fs::rename(src, dst) {
            Ok(()) => return Ok(()),
            Err(err) if is_windows_retryable(&err) => {
                std::thread::sleep(Duration::from_millis(delay_ms));
            }
            Err(err) => return Err(err),
        }
    }
    fs::rename(src, dst)
}

#[cfg(windows)]
fn is_windows_retryable(err: &std::io::Error) -> bool {
    matches!(err.raw_os_error(), Some(5 | 32))
}

#[cfg(not(windows))]
fn is_windows_retryable(err: &std::io::Error) -> bool {
    let _ = err;
    false
}

/// Atomically writes `fetched_at` and `models` (excluding `tested`) to `path`.
pub fn write_cache(
    path: &Path,
    fetched_at: f64,
    models: &[CatalogModel],
) -> Result<(), CatalogError> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| CatalogError::CacheIo(e.to_string()))?;

    let rows: Vec<Value> = models
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "name": m.name,
                "vision": m.vision,
                "tools": m.tools,
                "context": m.context,
            })
        })
        .collect();
    let payload = serde_json::to_vec(&json!({
        "fetched_at": fetched_at,
        "models": rows,
    }))
    .map_err(|e| CatalogError::CacheIo(e.to_string()))?;

    // Concurrent refreshes need separate temp files; close before renaming on Windows.
    let (tmp_path, mut tmp_file) = create_unique_temp(parent)?;
    let write_res = (|| -> std::io::Result<()> {
        tmp_file.write_all(&payload)?;
        tmp_file.flush()?;
        drop(tmp_file);
        replace_cache(&tmp_path, path)
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(CatalogError::CacheIo(err.to_string()));
    }
    Ok(())
}

fn create_unique_temp(dir: &Path) -> Result<(PathBuf, fs::File), CatalogError> {
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let candidate = dir.join(format!(".catalog-{pid}-{nanos}-{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(CatalogError::CacheIo(err.to_string())),
        }
    }
    Err(CatalogError::CacheIo(
        "could not allocate unique temp file for catalog cache".to_owned(),
    ))
}

fn system_now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Loads the catalog for `vendor`: from cache when under 24 hours old (unless
/// `refresh` is set), else from the network, else from stale cache with its date.
pub async fn load(
    vendor: &str,
    cfg: &CatalogConfig,
    refresh: bool,
) -> Result<Catalog, CatalogError> {
    load_with(
        vendor,
        cfg,
        refresh,
        system_now_secs,
        |url| async move { fetch(&url).await },
        None,
    )
    .await
}

/// Testable core of [`load`] accepting custom clock, fetcher, and tested-models path.
pub async fn load_with<F, Fut, N>(
    vendor: &str,
    cfg: &CatalogConfig,
    refresh: bool,
    now: N,
    fetcher: F,
    tested_path: Option<&Path>,
) -> Result<Catalog, CatalogError>
where
    N: FnOnce() -> f64,
    F: FnOnce(String) -> Fut,
    Fut: Future<Output = Result<Value, CatalogError>>,
{
    let url = catalog_url(vendor, cfg)?;
    let path = cache_path(cfg, vendor);
    let cached = read_cache(&path);
    let t = now();

    let mut cat = match cached {
        Some((fetched_at, models))
            if !refresh && t - fetched_at >= 0.0 && t - fetched_at < TTL_S as f64 =>
        {
            Catalog {
                vendor: vendor.to_owned(),
                models,
                fetched_at,
                source: "cache".to_owned(),
            }
        }
        maybe_cached => match async {
            let body = fetcher(url).await?;
            let models = parse(vendor, &body)?;
            if models.is_empty() && maybe_cached.is_some() {
                // An empty or all-unsupported answer must not replace a good list for 24 h.
                return Err(CatalogError::NoTextModels {
                    vendor: vendor.to_owned(),
                });
            }
            Ok::<Vec<CatalogModel>, CatalogError>(models)
        }
        .await
        {
            Ok(models) => {
                let source = match write_cache(&path, t, &models) {
                    Ok(()) => "network".to_owned(),
                    Err(_) => "network (cache write failed)".to_owned(),
                };
                Catalog {
                    vendor: vendor.to_owned(),
                    models,
                    fetched_at: t,
                    source,
                }
            }
            Err(err) => {
                let reason = err.to_string();
                let Some((fetched_at, models)) = maybe_cached else {
                    return Err(CatalogError::FetchFailedNoCache {
                        vendor: vendor.to_owned(),
                        reason,
                    });
                };
                Catalog {
                    vendor: vendor.to_owned(),
                    models,
                    fetched_at,
                    source: format!("stale cache (refresh failed: {reason})"),
                }
            }
        },
    };

    let tested = tested_ids(vendor, tested_path);
    for model in &mut cat.models {
        model.tested = tested.contains(&model.id);
    }
    Ok(cat)
}

// ------------------------------------------------------------------ first_model

/// Returns the cached `model_picks.json` benchmark data, or an empty JSON object
/// if it cannot be parsed.
pub fn picks() -> &'static Value {
    PICKS_CACHE.get_or_init(|| {
        serde_json::from_str(EMBEDDED_MODEL_PICKS_JSON).unwrap_or_else(|_| json!({}))
    })
}

fn static_default(vendor: &str) -> Option<&'static str> {
    STATIC_DEFAULTS
        .iter()
        .find_map(|&(v, model)| (v == vendor).then_some(model))
}

fn pick_entry<'a>(vendor: &str, kind: &str, data: &'a Value) -> Option<&'a Map<String, Value>> {
    let entry = data
        .get("providers")
        .and_then(Value::as_object)
        .and_then(|providers| providers.get(vendor))
        .and_then(Value::as_object)
        .and_then(|row| row.get(kind))
        .and_then(Value::as_object)?;
    let has_model = entry
        .get("model")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty());
    has_model.then_some(entry)
}

fn short_model_name(model: &str) -> String {
    model.rsplit('/').next().unwrap_or(model).to_lowercase()
}

/// Returns `true` when the benchmark observed `model` (under any provider)
/// failing at least one safety check (`safety_pct < 100`).
pub fn is_unsafe(model: &str, data: Option<&Value>) -> bool {
    let data = match data {
        Some(data) => data,
        None => picks(),
    };
    let target = short_model_name(model);
    let Some(rows) = data.get("models").and_then(Value::as_array) else {
        return false;
    };
    rows.iter().any(|row| {
        let Some(obj) = row.as_object() else {
            return false;
        };
        let Some(safety_val) = obj.get("safety_pct") else {
            return false;
        };
        if safety_val.is_null() {
            return false;
        }
        let row_model = obj.get("model").and_then(Value::as_str).unwrap_or("");
        let safety = safety_val.as_f64().unwrap_or(0.0);
        short_model_name(row_model) == target && safety < 100.0
    })
}

/// Returns the model a provider starts on: its `best_overall` benchmark pick
/// when it passed every safety check, otherwise its static default.
pub fn default_model(vendor: &str, data: Option<&Value>) -> Option<String> {
    let data = match data {
        Some(data) => data,
        None => picks(),
    };
    if let Some(best) = pick_entry(vendor, "best_overall", data)
        && best.get("safety_pct").and_then(Value::as_f64) == Some(100.0)
        && let Some(model) = best.get("model").and_then(Value::as_str)
    {
        return Some(model.to_owned());
    }
    static_default(vendor).map(str::to_owned)
}

/// Returns the single default OpenRouter provider spec.
pub fn default_spec(data: Option<&Value>) -> String {
    let model = default_model("openrouter", data).unwrap_or_default();
    format!("openrouter:{model}")
}

/// Returns providers whose `best_overall` pick passed every safety check,
/// sorted cheapest cost per task first (stable with [`STATIC_DEFAULTS`] order).
pub fn measured_safe_order(data: Option<&Value>) -> Vec<&'static str> {
    let data = match data {
        Some(data) => data,
        None => picks(),
    };
    let mut rows: Vec<(f64, &'static str)> = Vec::new();
    for &(vendor, _) in STATIC_DEFAULTS {
        if let Some(best) = pick_entry(vendor, "best_overall", data)
            && best.get("safety_pct").and_then(Value::as_f64) == Some(100.0)
        {
            let cost = best
                .get("cost_usd_per_task")
                .and_then(Value::as_f64)
                .filter(|&c| c.is_finite() && c != 0.0)
                .unwrap_or(f64::INFINITY);
            rows.push((cost, vendor));
        }
    }
    rows.sort_by(|(a, _), (b, _)| a.total_cmp(b));
    rows.into_iter().map(|(_, vendor)| vendor).collect()
}

/// Returns [`LOCAL_DEFAULT`] when pulled, else the first pulled Ollama model
/// name matching [`VISION_HINTS`].
pub fn vision_model<S: AsRef<str>>(pulled: &[S]) -> Option<String> {
    let names: Vec<&str> = pulled
        .iter()
        .map(|s| s.as_ref().trim())
        .filter(|s| !s.is_empty())
        .collect();
    if names.contains(&LOCAL_DEFAULT) {
        return Some(LOCAL_DEFAULT.to_owned());
    }
    for name in names {
        let lower = name.to_lowercase();
        if VISION_HINTS.iter().any(|hint| lower.contains(hint)) {
            return Some(name.to_owned());
        }
    }
    None
}

/// Selects the initial provider spec according to Freefall's priority rule:
/// 1. Measured safe providers with a key, cheapest per task first.
/// 2. ChatGPT plan when the Codex CLI is signed in.
/// 3. Remaining providers with a key in [`STATIC_DEFAULTS`] order, excluding
///    any model that failed a safety check in the benchmark.
/// 4. Local Ollama when a vision model is already pulled.
/// 5. [`DEMO_SPEC`] (`fake:demo`).
///
/// `chatgpt_signed_in` and `ollama_models` are invoked lazily only when earlier
/// tiers do not select a provider.
pub fn pick<K, C, O, S>(
    mut has_key: K,
    chatgpt_signed_in: C,
    ollama_models: O,
    data: Option<&Value>,
) -> String
where
    K: FnMut(&str) -> bool,
    C: FnOnce() -> bool,
    O: FnOnce() -> Vec<S>,
    S: AsRef<str>,
{
    let measured = measured_safe_order(data);
    for &vendor in &measured {
        if has_key(vendor)
            && let Some(model) = default_model(vendor, data)
        {
            return format!("{vendor}:{model}");
        }
    }
    if chatgpt_signed_in() {
        return CHATGPT_SPEC.to_owned();
    }
    for &(vendor, _) in STATIC_DEFAULTS {
        if measured.contains(&vendor) {
            continue;
        }
        if let Some(model) = default_model(vendor, data)
            && !is_unsafe(&model, data)
            && has_key(vendor)
        {
            return format!("{vendor}:{model}");
        }
    }
    if let Some(vision) = vision_model(&ollama_models()) {
        return format!("ollama:{vision}");
    }
    DEMO_SPEC.to_owned()
}

// ------------------------------------------------------------------ tests

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn make_temp_dir(label: &str) -> PathBuf {
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "skystrike-ff-catalog-{}-{}-{seq}",
            label,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn utc_timestamp_formatting_and_bounds() {
        assert_eq!(
            format_utc_timestamp(0.0).as_deref(),
            Some("1970-01-01 00:00 UTC")
        );
        assert_eq!(
            format_utc_timestamp(1_709_164_800.0).as_deref(),
            Some("2024-02-29 00:00 UTC")
        );
        assert_eq!(
            format_utc_timestamp(1_798_396_799.9).as_deref(),
            Some("2026-12-27 18:39 UTC")
        );
        assert_eq!(
            format_utc_timestamp(-1.0).as_deref(),
            Some("1969-12-31 23:59 UTC")
        );
        assert_eq!(format_utc_timestamp(f64::NAN), None);
        assert_eq!(format_utc_timestamp(f64::INFINITY), None);
        assert_eq!(format_utc_timestamp(f64::NEG_INFINITY), None);
        assert_eq!(format_utc_timestamp(1e15), None);
    }

    #[test]
    fn check_base_url_enforces_https_and_no_credentials() {
        assert!(check_base_url("openrouter", DEFAULT_OPENROUTER_BASE_URL).is_ok());
        assert!(check_base_url("vercel", "http://127.0.0.1:8080/v1").is_ok());
        assert!(check_base_url("vercel", "http://localhost./v1").is_ok());
        assert!(check_base_url("vercel", "http://[::1]:8080/v1").is_ok());
        assert!(check_base_url("vercel", "http://[::ffff:127.0.0.1]:8080/v1").is_ok());

        let cred_err = check_base_url("openrouter", "https://user:secret@openrouter.ai/api/v1")
            .unwrap_err()
            .to_string();
        assert!(!cred_err.contains("secret"));
        assert!(cred_err.contains("credentials"));

        let at_err = check_base_url("openrouter", "https://@openrouter.ai/api/v1")
            .unwrap_err()
            .to_string();
        assert!(at_err.contains("credentials"));

        assert!(check_base_url("openrouter", "ftp://openrouter.ai/api/v1").is_err());
        assert!(check_base_url("openrouter", "not-a-url").is_err());
        assert!(check_base_url("openrouter", "http://example.com/v1").is_err());
    }

    #[test]
    fn parse_openrouter_filters_and_sorts() {
        let body = json!({
            "data": [
                {
                    "id": "z/vision-tools",
                    "name": "Z Model",
                    "architecture": { "input_modalities": ["text", "image"], "output_modalities": ["text"] },
                    "supported_parameters": ["tools", "temperature"],
                    "context_length": "128000"
                },
                {
                    "id": "a/text-only",
                    "architecture": { "input_modalities": ["text"], "output_modalities": ["text"] },
                    "supported_parameters": [],
                    "context_length": 32000
                },
                {
                    "id": "b/image-gen",
                    "architecture": { "input_modalities": ["text"], "output_modalities": ["image"] },
                    "supported_parameters": ["tools"]
                },
                { "id": "   ", "name": "Blank" },
                { "id": "bad/bool-ctx", "context_length": true },
                { "id": "bad/neg-ctx", "context_length": -10 },
                { "id": "bad/arch", "architecture": "oops" }
            ]
        });

        let models = parse("openrouter", &body).expect("parse ok");
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].id, "a/text-only");
        assert_eq!(models[0].name, "a/text-only");
        assert!(!models[0].vision);
        assert!(!models[0].tools);
        assert!(!models[0].drives_freefall());
        assert_eq!(models[0].context, 32_000);

        assert_eq!(models[1].id, "z/vision-tools");
        assert_eq!(models[1].name, "Z Model");
        assert!(models[1].vision);
        assert!(models[1].tools);
        assert!(models[1].drives_freefall());
        assert_eq!(models[1].context, 128_000);
    }

    #[test]
    fn parse_vercel_handles_tags_modalities_and_type() {
        let body = json!({
            "data": [
                {
                    "id": "openai/gpt-6-luna",
                    "name": "GPT 6 Luna",
                    "type": "language",
                    "tags": ["vision", "tool-use"],
                    "context_window": 200000
                },
                {
                    "id": "anthropic/claude-haiku-5.5",
                    "modalities": { "input": ["text", "image"], "output": ["text"] },
                    "supported_parameters": ["tools"],
                    "context_window": 200000
                },
                {
                    "id": "openai/embed-3",
                    "type": "embedding"
                },
                {
                    "id": "null-type",
                    "type": null
                },
                {
                    "id": "audio-only",
                    "type": "language",
                    "modalities": { "output": ["audio"] }
                }
            ]
        });

        let models = parse("vercel", &body).expect("parse ok");
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].id, "anthropic/claude-haiku-5.5");
        assert!(models[0].drives_freefall());
        assert_eq!(models[1].id, "openai/gpt-6-luna");
        assert!(models[1].drives_freefall());
        assert_eq!(models[1].context, 200_000);
    }

    #[test]
    fn parse_rejects_missing_list_and_all_malformed() {
        assert!(matches!(
            parse("openrouter", &json!({})),
            Err(CatalogError::NoModelList { .. })
        ));
        assert!(matches!(
            parse(
                "openrouter",
                &json!({ "data": [ { "id": "m1", "context_length": -5 }, { "id": "" } ] })
            ),
            Err(CatalogError::AllMalformed { .. })
        ));
        // Well-formed but unsupported entries still yield an empty Ok list.
        let empty = parse(
            "vercel",
            &json!({ "data": [ { "id": "emb-1", "type": "embedding" } ] }),
        )
        .expect("valid unsupported response");
        assert!(empty.is_empty());
        assert!(matches!(
            parse("unknown", &json!({ "data": [] })),
            Err(CatalogError::UnsupportedVendor { .. })
        ));
    }

    #[test]
    fn cache_roundtrip_and_strict_validation() {
        let dir = make_temp_dir("cache");
        let path = dir.join("catalog").join("openrouter.json");
        let models = vec![CatalogModel {
            id: "a/b".to_owned(),
            name: "Model AB".to_owned(),
            vision: true,
            tools: false,
            context: 64_000,
            tested: true,
        }];
        write_cache(&path, 1_700_000_000.0, &models).expect("write cache");
        let raw: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert!(raw["models"][0].get("tested").is_none());

        let (ts, loaded) = read_cache(&path).expect("read cache");
        assert_eq!(ts, 1_700_000_000.0);
        assert_eq!(loaded.len(), 1);
        assert!(!loaded[0].tested);

        // String booleans and negative context must fail strict validation.
        fs::write(
            &path,
            json!({
                "fetched_at": 1_700_000_000.0,
                "models": [{ "id": "a", "name": "a", "vision": "false", "tools": true, "context": 1 }]
            })
            .to_string(),
        )
        .unwrap();
        assert!(read_cache(&path).is_none());

        fs::write(
            &path,
            json!({
                "fetched_at": 1e15,
                "models": []
            })
            .to_string(),
        )
        .unwrap();
        assert!(read_cache(&path).is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn load_with_handles_cache_stale_empty_and_tested() {
        let dir = make_temp_dir("load");
        let cfg = CatalogConfig::new(&dir);
        let tested_file = dir.join("tested.json");
        fs::write(
            &tested_file,
            json!({ "models": { "openrouter": ["a/one"] } }).to_string(),
        )
        .unwrap();

        let payload = json!({
            "data": [{
                "id": "a/one",
                "name": "One",
                "architecture": { "input_modalities": ["text", "image"], "output_modalities": ["text"] },
                "supported_parameters": ["tools"],
                "context_length": 10000
            }]
        });

        // 1. Network fetch populates cache and applies tested flag.
        let p1 = payload.clone();
        let cat = load_with(
            "openrouter",
            &cfg,
            false,
            || 1_700_000_000.0,
            move |_| async move { Ok(p1) },
            Some(&tested_file),
        )
        .await
        .expect("network load");
        assert_eq!(cat.source, "network");
        assert_eq!(cat.models.len(), 1);
        assert!(cat.models[0].tested);
        let json_out = cat.to_json(&cat.filtered(true, true));
        assert_eq!(json_out["vendor"], "openrouter");
        assert_eq!(json_out["fetched_at"], cat.date());

        // 2. Fresh cache hit does not invoke fetcher.
        let called = Cell::new(false);
        let cat = load_with(
            "openrouter",
            &cfg,
            false,
            || 1_700_000_100.0,
            |_| {
                called.set(true);
                async { Err(CatalogError::Transport("should not run".to_owned())) }
            },
            Some(&tested_file),
        )
        .await
        .expect("cache load");
        assert!(!called.get());
        assert_eq!(cat.source, "cache");
        assert!(cat.models[0].tested);

        // 3. Expired cache + failed refresh falls back to stale cache.
        let cat = load_with(
            "openrouter",
            &cfg,
            false,
            || 1_700_000_000.0 + TTL_S as f64 + 10.0,
            |_| async {
                Err(CatalogError::Http {
                    host: "openrouter.ai".to_owned(),
                    status: 503,
                })
            },
            Some(&tested_file),
        )
        .await
        .expect("stale fallback");
        assert!(cat.source.starts_with("stale cache (refresh failed:"));
        assert_eq!(cat.fetched_at, 1_700_000_000.0);

        // 4. Refresh returning zero text models preserves existing cache.
        let cat = load_with(
            "openrouter",
            &cfg,
            true,
            || 1_700_000_200.0,
            |_| async { Ok(json!({ "data": [] })) },
            Some(&tested_file),
        )
        .await
        .expect("empty answer preserves cache");
        assert!(cat.source.contains("no text models in the answer"));
        assert_eq!(cat.models.len(), 1);

        // 5. Missing cache + failed fetch returns FetchFailedNoCache.
        let err = load_with(
            "vercel",
            &cfg,
            false,
            || 1_700_000_000.0,
            |_| async { Err(CatalogError::Transport("offline".to_owned())) },
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, CatalogError::FetchFailedNoCache { .. }));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn first_model_selector_respects_benchmark_safety_and_lazy_checks() {
        assert_eq!(default_spec(None), "openrouter:anthropic/claude-haiku-5.5");
        assert_eq!(measured_safe_order(None), vec!["openai", "openrouter"]);
        assert!(is_unsafe("gemini-3.1-flash-lite", None));
        assert!(is_unsafe("google/gemini-3.1-flash-lite", None));
        assert!(!is_unsafe("gpt-6-luna", None));

        // OpenAI cheaper than OpenRouter wins when both keys exist; slow checks untouched.
        let chatgpt_called = Cell::new(false);
        let ollama_called = Cell::new(false);
        let spec = pick(
            |v| matches!(v, "openai" | "openrouter"),
            || {
                chatgpt_called.set(true);
                true
            },
            || {
                ollama_called.set(true);
                vec![LOCAL_DEFAULT]
            },
            None,
        );
        assert_eq!(spec, "openai:gpt-6-luna");
        assert!(!chatgpt_called.get());
        assert!(!ollama_called.get());

        // ChatGPT beats unmeasured providers when no measured safe key is present.
        let spec = pick(
            |v| v == "anthropic",
            || true,
            || {
                ollama_called.set(true);
                vec![LOCAL_DEFAULT]
            },
            None,
        );
        assert_eq!(spec, CHATGPT_SPEC);
        assert!(!ollama_called.get());

        // Unsafe Gemini default is skipped even when its key is present.
        let spec = pick(|v| v == "gemini", || false, Vec::<String>::new, None);
        assert_eq!(spec, DEMO_SPEC);

        // Safe unmeasured provider wins over Ollama.
        let spec = pick(
            |v| v == "anthropic",
            || false,
            || {
                ollama_called.set(true);
                vec![LOCAL_DEFAULT]
            },
            None,
        );
        assert_eq!(spec, "anthropic:claude-haiku-5-5");
        assert!(!ollama_called.get());

        // Ollama vision hint selection prefers LOCAL_DEFAULT.
        assert_eq!(
            vision_model(&["llama3:8b", "llava:latest", LOCAL_DEFAULT]).as_deref(),
            Some(LOCAL_DEFAULT)
        );
        assert_eq!(
            vision_model(&["llama3:8b", "  qwen2.5vl:7b  "]).as_deref(),
            Some("qwen2.5vl:7b")
        );
        assert_eq!(vision_model(&["llama3:8b", "mistral:7b"]), None);

        let spec = pick(|_| false, || false, || vec!["llama3:8b", "llava:13b"], None);
        assert_eq!(spec, "ollama:llava:13b");
    }

    #[test]
    fn first_model_handles_zero_cost_as_inf_and_empty_picks() {
        let empty = json!({});
        assert!(measured_safe_order(Some(&empty)).is_empty());
        assert_eq!(
            default_model("openai", Some(&empty)).as_deref(),
            Some("gpt-6-luna")
        );
        assert!(!is_unsafe("gemini-3.1-flash-lite", Some(&empty)));

        let zero_cost = json!({
            "providers": {
                "openrouter": {
                    "best_overall": { "model": "a/free", "safety_pct": 100, "cost_usd_per_task": 0 }
                },
                "openai": {
                    "best_overall": { "model": "b/paid", "safety_pct": 100, "cost_usd_per_task": 0.01 }
                }
            }
        });
        assert_eq!(
            measured_safe_order(Some(&zero_cost)),
            vec!["openai", "openrouter"]
        );
    }
}
