//! Typed configuration, data-directory diagnostics, and owner-only folder helpers.
//!
//! Clean-room pure-Rust port of Freefall's `config.py`, `datadir.py`, and
//! `private_dir.py` using only `std`, `serde`, `thiserror`, and existing
//! `crate::ff_safety_egress` helpers (zero new crates, zero `unsafe`).
//!
//! # Lookup Order (`config.py`)
//! Later wins:
//! 1. Built-in defaults ([`Config::default`])
//! 2. User config file (`~/.config/freefall/config.toml`)
//! 3. Working-directory config file (`./freefall.toml`), restricted strictly to
//!    [`CWD_CONFIG_ALLOWED`] (with `exclude_bundle_ids` only ever adding entries)
//! 4. Environment variables (`FREEFALL_*` plus [`FREEFALL_ENVS`] aliases)
//! 5. Explicit overrides ([`ConfigOverrides`])
//! 6. App-provided planner choice (`app_provider`), keeping the user's model on
//!    the same service company and the app's choice across different services
//!
//! API keys are never stored in config. Config only names the environment
//! variables that hold each key, read on demand via [`Config::api_key`].
//!
//! # Zero-`unsafe` Platform Notes
//! - `skystrike-core` forbids new dependencies and `unsafe`, so Windows ACL
//!   Win32 calls are abstracted behind [`WindowsSecurityOps`] (while SDDL
//!   generation, ACE verdict logic [`access_by_others`], and the entire
//!   tighten-or-refuse state machine are fully implemented here).
//! - SQLite inspection in [`tasks_problem`] validates file readability and the
//!   SQLite 3 header (magic bytes + page size); callers with a SQLite driver
//!   can plug in [`tasks_problem_with_checker`] for a full `SELECT count(*) FROM tasks`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use crate::ff_safety_egress::{
    CWD_CONFIG_ALLOWED, DEFAULT_BASE_URLS, DEFAULT_DECIDER, DEFAULT_LIVE_PROVIDER,
    DEFAULT_PROVIDER, DEFAULT_STT, EgressConfig, EgressError, HostKind, check_base_url, host_kind,
    is_loopback_host, split_spec, ws_proxy_needed,
};

// ---------------------------------------------------------------------------
// Constants (config.py)
// ---------------------------------------------------------------------------

/// Default vendor -> environment variable names tried in order (`config.py:DEFAULT_KEY_ENVS`).
pub const DEFAULT_KEY_ENVS: &[(&str, &[&str])] = &[
    ("openai", &["OPENAI_API_KEY"]),
    ("anthropic", &["ANTHROPIC_API_KEY", "CLAUDE_API_KEY"]),
    ("gemini", &["GEMINI_API_KEY", "GOOGLE_API_KEY"]),
    ("openrouter", &["OPENROUTER_API_KEY"]),
    ("deepseek", &["DEEPSEEK_API_KEY"]),
    ("vercel", &["AI_GATEWAY_API_KEY"]),
    ("openai-compatible", &["OPENAI_COMPATIBLE_API_KEY"]),
    // Optional Bearer key for authenticated Ollama-compatible gateways (stock
    // local Ollama runs without one; public #1276, #1283).
    ("ollama", &["OLLAMA_API_KEY"]),
    ("deepgram", &["DEEPGRAM_API_KEY"]),
    ("typesafe", &["TYPESAFE_API_KEY"]),
    ("dashscope", &["DASHSCOPE_API_KEY"]),
    // Bearer key of a dexter-server started with DEXTER_SERVER_KEY (optional).
    ("dexter", &["FREEFALL_DEXTER_KEY"]),
];

/// Extra `FREEFALL_*` environment variable aliases (`config.py:FREEFALL_ENVS`).
pub const FREEFALL_ENVS: &[(&str, &str)] = &[
    ("FREEFALL_POINTER", "pointer"),
    ("FREEFALL_DEXTER_URL", "dexter_url"),
    ("FREEFALL_POINTER_GUARD_BOX", "pointer_guard_box"),
    ("FREEFALL_DEXTER_ALLOW_CLEARTEXT", "dexter_allow_cleartext"),
];

/// Cap on config file size so a device or runaway file cannot exhaust memory.
pub const MAX_CONFIG_BYTES: u64 = 1024 * 1024;

/// Relative filename of the untrusted working-directory config file.
pub const CWD_CONFIG_FILE: &str = "freefall.toml";

/// Fields populated exclusively by `load_config`; never read from files or env.
pub const INTERNAL_FIELDS: &[&str] = &["named", "kept_local", "provider_note"];

/// Known settings refused from `./freefall.toml` (`config.py:_CWD_CONFIG_REFUSED`).
///
/// Anything not in [`CWD_CONFIG_ALLOWED`] is refused as well; this list records
/// every known sensitive key explicitly.
pub const CWD_CONFIG_REFUSED: &[&str] = &[
    "dry_run",
    "max_turns",
    "max_seconds",
    "max_tokens",
    "pointer_max_seconds",
    "pointer_max_presses",
    "frames_per_turn",
    "max_edge",
    "fps",
    "change_threshold",
    "heartbeat_s",
    "app_response_timeout_s",
    "coordinate_space",
    "codex_effort",
    "ollama",
    "partial_every_s",
    "base_urls",
    "keys",
    "key_envs",
    "decider",
    "allowed_providers",
    "allowed_deciders",
    "risk_check",
    "risk_threshold",
    "risk_timeout_s",
    "risk_fast_path",
    "confirmations",
    "drive_allowed",
    "pointer",
    "dexter_url",
    "dexter_allow_cleartext",
    "codex_bin",
    "provider",
    "stt",
    "stt_early",
    "live_provider",
    "grounder",
    "data_dir",
    "runs_dir",
    "log_sessions",
    "display",
    "pointer_guard_box",
    "app_notes",
    "reasoning_effort",
];

/// Default turn limit when `max_turns == 0` outside Drive mode.
pub const DEFAULT_MAX_TURNS: i64 = 6;
/// Default turn limit when `max_turns == 0` in Drive mode.
pub const DRIVE_MAX_TURNS: i64 = 10;

/// Valid OpenAI `reasoning_effort` values (`config.py:REASONING_EFFORTS`).
pub const REASONING_EFFORTS: &[&str] = &["none", "minimal", "low", "medium", "high", "xhigh"];

/// Vendors that route requests to another company's model (`config.py:ROUTING_VENDORS`).
pub const ROUTING_VENDORS: &[&str] = &["openrouter", "vercel"];

/// Spec prefixes that wrap another provider spec (`config.py:WRAPPING_VENDORS`).
pub const WRAPPING_VENDORS: &[(&str, &str)] = &[
    ("structured", "structured"),
    ("jev", "jev"),
    ("typesafe", "jev"),
];

/// Every non-internal config field name on [`Config`].
pub const CONFIG_FIELD_NAMES: &[&str] = &[
    "provider",
    "decider",
    "dry_run",
    "max_edge",
    "fps",
    "jpeg_quality",
    "change_threshold",
    "heartbeat_s",
    "ring_size",
    "display",
    "exclude_bundle_ids",
    "max_turns",
    "max_seconds",
    "max_tokens",
    "frames_per_turn",
    "app_response_timeout_s",
    "coordinate_space",
    "risk_threshold",
    "risk_timeout_s",
    "risk_check",
    "risk_fast_path",
    "confirmations",
    "allowed_providers",
    "allowed_deciders",
    "drive_allowed",
    "pointer",
    "dexter_url",
    "pointer_max_seconds",
    "pointer_max_presses",
    "pointer_guard_box",
    "dexter_allow_cleartext",
    "stt",
    "stt_language",
    "partial_every_s",
    "stt_early",
    "live_provider",
    "grounder",
    "live_silence_ms",
    "codex_bin",
    "codex_effort",
    "ollama",
    "reasoning_effort",
    "runs_dir",
    "log_sessions",
    "data_dir",
    "app_notes",
    "key_envs",
    "base_urls",
];

// ---------------------------------------------------------------------------
// Constants (datadir.py)
// ---------------------------------------------------------------------------

/// Per-app notes filename inside the data directory (`app_notes.py:FILE_NAME`).
pub const NOTES_FILE: &str = "app-notes.json";
/// SQLite task store filename inside the data directory.
pub const TASKS_FILE: &str = "tasks.sqlite";
/// Model catalog subdirectory name inside the data directory.
pub const CATALOG_DIR: &str = "catalog";
/// Session timing logs subdirectory name inside the data directory.
pub const RUNS_DIR: &str = "runs";

const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";
const SQLITE_MIN_HEADER_LEN: usize = 100;

static DOCTOR_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Constants (private_dir.py)
// ---------------------------------------------------------------------------

/// Well-known Windows SID for `NT AUTHORITY\SYSTEM`.
pub const SID_SYSTEM: &str = "S-1-5-18";
/// Well-known Windows SID for `BUILTIN\Administrators`.
pub const SID_ADMINISTRATORS: &str = "S-1-5-32-544";
/// Well-known Windows SID representing the file owner.
pub const SID_OWNER_RIGHTS: &str = "S-1-3-4";
/// Well-known Windows SID for `CREATOR OWNER`.
pub const SID_CREATOR_OWNER: &str = "S-1-3-0";

/// Windows `ACCESS_ALLOWED_ACE_TYPE`.
pub const ACCESS_ALLOWED: u8 = 0;
/// Windows `ACCESS_DENIED_ACE_TYPE`.
pub const ACCESS_DENIED: u8 = 1;

/// Access mask bits that permit adding, changing, deleting, or re-permissioning children.
pub const WRITE_RIGHTS: u32 = 0x0002 // FILE_WRITE_DATA / FILE_ADD_FILE
    | 0x0004 // FILE_APPEND_DATA / FILE_ADD_SUBDIRECTORY
    | 0x0010 // FILE_WRITE_EA
    | 0x0040 // FILE_DELETE_CHILD
    | 0x0100 // FILE_WRITE_ATTRIBUTES
    | 0x0001_0000 // DELETE
    | 0x0004_0000 // WRITE_DAC
    | 0x0008_0000 // WRITE_OWNER
    | 0x1000_0000 // GENERIC_ALL
    | 0x4000_0000; // GENERIC_WRITE

/// Windows `SYNCHRONIZE` right (grants nothing on its own).
pub const SYNCHRONIZE: u32 = 0x0010_0000;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Error returned when a configuration file cannot be read, parsed, or validated.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct ConfigError {
    pub message: String,
}

impl ConfigError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// Error returned when a private directory cannot be created or verified.
#[derive(Debug, Error)]
pub enum PrivateDirError {
    #[error("{message}")]
    NotPrivate { message: String },
    #[error("path exists and is not a directory: {}", path.display())]
    NotDirectory { path: PathBuf },
    #[error(transparent)]
    Io(#[from] io::Error),
}

// ---------------------------------------------------------------------------
// Config types
// ---------------------------------------------------------------------------

/// Value of `[ollama] think` (`bool` or list of model names).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OllamaThink {
    Bool(bool),
    Models(Vec<String>),
}

impl Default for OllamaThink {
    fn default() -> Self {
        Self::Bool(false)
    }
}

/// Validated `[ollama]` config table.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct OllamaConfig {
    pub think: OllamaThink,
}

/// Full Freefall configuration (`config.py:Config`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub provider: String,
    pub decider: String,
    pub dry_run: bool,

    // capture
    pub max_edge: i64,
    pub fps: f64,
    pub jpeg_quality: i64,
    pub change_threshold: f64,
    pub heartbeat_s: f64,
    pub ring_size: i64,
    pub display: i64,
    pub exclude_bundle_ids: Vec<String>,

    // brain
    /// `0` selects the mode default ([`DRIVE_MAX_TURNS`] in Drive, [`DEFAULT_MAX_TURNS`] otherwise).
    pub max_turns: i64,
    pub max_seconds: f64,
    pub max_tokens: i64,
    pub frames_per_turn: i64,
    pub app_response_timeout_s: f64,
    pub coordinate_space: String,

    // safety
    pub risk_threshold: f64,
    pub risk_timeout_s: f64,
    pub risk_check: String,
    pub risk_fast_path: bool,
    pub confirmations: bool,
    pub allowed_providers: Vec<String>,
    pub allowed_deciders: Vec<String>,
    pub drive_allowed: bool,

    // pointer lane
    pub pointer: String,
    pub dexter_url: String,
    pub pointer_max_seconds: f64,
    pub pointer_max_presses: i64,
    pub pointer_guard_box: String,
    pub dexter_allow_cleartext: bool,

    // voice
    pub stt: String,
    pub stt_language: String,
    pub partial_every_s: f64,
    pub stt_early: String,

    // live mode
    pub live_provider: String,
    pub grounder: String,
    pub live_silence_ms: i64,

    // ChatGPT plan (Codex CLI)
    pub codex_bin: String,
    pub codex_effort: String,

    // Ollama / OpenAI-compatible reasoning
    pub ollama: OllamaConfig,
    pub reasoning_effort: String,

    // storage
    pub runs_dir: String,
    pub log_sessions: bool,
    pub data_dir: String,
    pub app_notes: bool,

    pub key_envs: BTreeMap<String, Vec<String>>,
    pub base_urls: BTreeMap<String, String>,

    // Internal fields populated by load_config only (INTERNAL_FIELDS).
    pub named: BTreeSet<String>,
    pub kept_local: Vec<String>,
    pub provider_note: String,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            provider: DEFAULT_PROVIDER.to_string(),
            decider: DEFAULT_DECIDER.to_string(),
            dry_run: true,
            max_edge: 1280,
            fps: 4.0,
            jpeg_quality: 70,
            change_threshold: 1.5,
            heartbeat_s: 2.0,
            ring_size: 8,
            display: 0,
            exclude_bundle_ids: Vec::new(),
            max_turns: 0,
            max_seconds: 120.0,
            max_tokens: 600,
            frames_per_turn: 1,
            app_response_timeout_s: 1.5,
            coordinate_space: "auto".to_string(),
            risk_threshold: 0.6,
            risk_timeout_s: 2.5,
            risk_check: "mutating".to_string(),
            risk_fast_path: true,
            confirmations: true,
            allowed_providers: Vec::new(),
            allowed_deciders: Vec::new(),
            drive_allowed: false,
            pointer: String::new(),
            dexter_url: String::new(),
            pointer_max_seconds: 20.0,
            pointer_max_presses: 2,
            pointer_guard_box: String::new(),
            dexter_allow_cleartext: false,
            stt: DEFAULT_STT.to_string(),
            stt_language: String::new(),
            partial_every_s: 1.0,
            stt_early: "auto".to_string(),
            live_provider: DEFAULT_LIVE_PROVIDER.to_string(),
            grounder: "gemini-computer-use:gemini-3.5-flash-lite".to_string(),
            live_silence_ms: 300,
            codex_bin: String::new(),
            codex_effort: "low".to_string(),
            ollama: OllamaConfig::default(),
            reasoning_effort: String::new(),
            runs_dir: "runs".to_string(),
            log_sessions: false,
            data_dir: default_data_dir(|k| std::env::var(k).ok()),
            app_notes: true,
            key_envs: default_key_envs(),
            base_urls: default_base_urls(),
            named: BTreeSet::new(),
            kept_local: Vec::new(),
            provider_note: String::new(),
        }
    }
}

/// Redacted view of [`Config`] suitable for structured logging (`config.py:Config.public_dict`).
///
/// Contains environment variable names only, never API key values. `named` is
/// serialized as a sorted `Vec<String>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfigPublicSnapshot {
    pub provider: String,
    pub decider: String,
    pub dry_run: bool,
    pub max_edge: i64,
    pub fps: f64,
    pub jpeg_quality: i64,
    pub change_threshold: f64,
    pub heartbeat_s: f64,
    pub ring_size: i64,
    pub display: i64,
    pub exclude_bundle_ids: Vec<String>,
    pub max_turns: i64,
    pub max_seconds: f64,
    pub max_tokens: i64,
    pub frames_per_turn: i64,
    pub app_response_timeout_s: f64,
    pub coordinate_space: String,
    pub risk_threshold: f64,
    pub risk_timeout_s: f64,
    pub risk_check: String,
    pub risk_fast_path: bool,
    pub confirmations: bool,
    pub allowed_providers: Vec<String>,
    pub allowed_deciders: Vec<String>,
    pub drive_allowed: bool,
    pub pointer: String,
    pub dexter_url: String,
    pub pointer_max_seconds: f64,
    pub pointer_max_presses: i64,
    pub pointer_guard_box: String,
    pub dexter_allow_cleartext: bool,
    pub stt: String,
    pub stt_language: String,
    pub partial_every_s: f64,
    pub stt_early: String,
    pub live_provider: String,
    pub grounder: String,
    pub live_silence_ms: i64,
    pub codex_bin: String,
    pub codex_effort: String,
    pub ollama: OllamaConfig,
    pub reasoning_effort: String,
    pub runs_dir: String,
    pub log_sessions: bool,
    pub data_dir: String,
    pub app_notes: bool,
    pub key_envs: BTreeMap<String, Vec<String>>,
    pub base_urls: BTreeMap<String, String>,
    pub named: Vec<String>,
    pub kept_local: Vec<String>,
    pub provider_note: String,
}

/// Optional CLI / caller overrides applied after environment variables in [`load_config_with_env`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ConfigOverrides {
    pub provider: Option<String>,
    pub decider: Option<String>,
    pub dry_run: Option<bool>,
    pub max_edge: Option<i64>,
    pub fps: Option<f64>,
    pub jpeg_quality: Option<i64>,
    pub change_threshold: Option<f64>,
    pub heartbeat_s: Option<f64>,
    pub ring_size: Option<i64>,
    pub display: Option<i64>,
    pub exclude_bundle_ids: Option<Vec<String>>,
    pub max_turns: Option<i64>,
    pub max_seconds: Option<f64>,
    pub max_tokens: Option<i64>,
    pub frames_per_turn: Option<i64>,
    pub app_response_timeout_s: Option<f64>,
    pub coordinate_space: Option<String>,
    pub risk_threshold: Option<f64>,
    pub risk_timeout_s: Option<f64>,
    pub risk_check: Option<String>,
    pub risk_fast_path: Option<bool>,
    pub confirmations: Option<bool>,
    pub allowed_providers: Option<Vec<String>>,
    pub allowed_deciders: Option<Vec<String>>,
    pub drive_allowed: Option<bool>,
    pub pointer: Option<String>,
    pub dexter_url: Option<String>,
    pub pointer_max_seconds: Option<f64>,
    pub pointer_max_presses: Option<i64>,
    pub pointer_guard_box: Option<String>,
    pub dexter_allow_cleartext: Option<bool>,
    pub stt: Option<String>,
    pub stt_language: Option<String>,
    pub partial_every_s: Option<f64>,
    pub stt_early: Option<String>,
    pub live_provider: Option<String>,
    pub grounder: Option<String>,
    pub live_silence_ms: Option<i64>,
    pub codex_bin: Option<String>,
    pub codex_effort: Option<String>,
    pub ollama: Option<OllamaConfig>,
    pub reasoning_effort: Option<String>,
    pub runs_dir: Option<String>,
    pub log_sessions: Option<bool>,
    pub data_dir: Option<String>,
    pub app_notes: Option<bool>,
    pub keys: Option<BTreeMap<String, String>>,
    pub base_urls: Option<BTreeMap<String, String>>,
}

impl Config {
    /// Reads the first non-empty environment variable configured for `vendor`.
    #[must_use]
    pub fn api_key(&self, vendor: &str) -> Option<String> {
        self.api_key_with_env(vendor, |k| std::env::var(k).ok())
    }

    /// Pure variant of [`Self::api_key`] accepting an explicit environment lookup.
    #[must_use]
    pub fn api_key_with_env(
        &self,
        vendor: &str,
        env_lookup: impl Fn(&str) -> Option<String>,
    ) -> Option<String> {
        for name in self.key_envs.get(vendor)? {
            if let Some(value) = env_lookup(name)
                && !value.is_empty()
            {
                return Some(value);
            }
        }
        None
    }

    /// Returns the name of the env var supplying `vendor`'s API key (never the value).
    #[must_use]
    pub fn api_key_source(&self, vendor: &str) -> Option<&str> {
        self.api_key_source_with_env(vendor, |k| std::env::var(k).ok())
    }

    /// Pure variant of [`Self::api_key_source`] accepting an explicit environment lookup.
    #[must_use]
    pub fn api_key_source_with_env(
        &self,
        vendor: &str,
        env_lookup: impl Fn(&str) -> Option<String>,
    ) -> Option<&str> {
        for name in self.key_envs.get(vendor)? {
            if env_lookup(name).is_some_and(|v| !v.is_empty()) {
                return Some(name.as_str());
            }
        }
        None
    }

    /// Returns and validates the configured base URL for `vendor`.
    pub fn base_url(&self, vendor: &str) -> Result<String, EgressError> {
        self.base_url_with_env(vendor, |k| std::env::var(k).ok())
    }

    /// Pure variant of [`Self::base_url`] accepting an explicit environment lookup.
    pub fn base_url_with_env(
        &self,
        vendor: &str,
        env_lookup: impl Fn(&str) -> Option<String>,
    ) -> Result<String, EgressError> {
        let allow_cleartext =
            env_lookup("FREEFALL_ALLOW_CLEARTEXT_BASE_URL").is_some_and(|v| v == "1");
        let url = self.base_url_unchecked_with_env(vendor, env_lookup);
        if !url.is_empty() {
            check_base_url(vendor, &url, allow_cleartext)?;
        }
        Ok(url)
    }

    /// Returns the configured base URL for `vendor` (trailing `/` stripped) before validation.
    #[must_use]
    pub fn base_url_unchecked(&self, vendor: &str) -> String {
        self.base_url_unchecked_with_env(vendor, |k| std::env::var(k).ok())
    }

    /// Pure variant of [`Self::base_url_unchecked`] accepting an explicit environment lookup.
    #[must_use]
    pub fn base_url_unchecked_with_env(
        &self,
        vendor: &str,
        env_lookup: impl Fn(&str) -> Option<String>,
    ) -> String {
        let key = crate::ff_safety_egress::base_url_env_key(vendor);
        if let Some(mut val) = env_lookup(&key).filter(|s| !s.is_empty()) {
            let trimmed_len = val.trim_end_matches('/').len();
            val.truncate(trimmed_len);
            return val;
        }
        self.base_urls
            .get(vendor)
            .map(|s| s.trim_end_matches('/').to_string())
            .unwrap_or_default()
    }

    /// Returns `true` when config keeps Ollama thinking enabled for `model`.
    #[must_use]
    pub fn ollama_think(&self, model: &str) -> bool {
        match &self.ollama.think {
            OllamaThink::Bool(flag) => *flag,
            OllamaThink::Models(list) => list.iter().any(|m| m == model),
        }
    }

    /// Prepends `env_name` to `vendor`'s key environment variable lookup list.
    pub fn set_key_env(&mut self, vendor: &str, env_name: &str) {
        self.set_key_env_with_hook(vendor, env_name, |_| {});
    }

    /// Prepends `env_name` to `vendor`'s key lookup list and invokes `remember_env`
    /// so callers can scrub its value from error output.
    pub fn set_key_env_with_hook(
        &mut self,
        vendor: &str,
        env_name: &str,
        mut remember_env: impl FnMut(&str),
    ) {
        remember_env(env_name);
        if let Some(envs) = self.key_envs.get_mut(vendor) {
            envs.retain(|existing| existing != env_name);
            envs.insert(0, env_name.to_string());
        } else {
            self.key_envs
                .insert(vendor.to_string(), vec![env_name.to_string()]);
        }
    }

    /// Turn limit for a run in `mode` (`"dry-run"`, `"background"`, `"drive"`, `"guide"`).
    #[must_use]
    pub fn turns_for(&self, mode: &str) -> i64 {
        if self.max_turns > 0 {
            return self.max_turns;
        }
        if mode == "drive" {
            DRIVE_MAX_TURNS
        } else {
            DEFAULT_MAX_TURNS
        }
    }

    /// Converts the egress-relevant subset of this config into [`EgressConfig`].
    #[must_use]
    pub fn to_egress_config(&self, allow_cleartext_base_url: bool) -> EgressConfig {
        EgressConfig {
            provider: self.provider.clone(),
            decider: self.decider.clone(),
            live_provider: self.live_provider.clone(),
            stt: self.stt.clone(),
            pointer: self.pointer.clone(),
            dexter_url: self.dexter_url.clone(),
            dexter_allow_cleartext: self.dexter_allow_cleartext,
            allowed_providers: self.allowed_providers.clone(),
            allowed_deciders: self.allowed_deciders.clone(),
            base_urls: self.base_urls.clone(),
            named: self.named.clone(),
            allow_cleartext_base_url,
        }
    }

    /// Returns a redacted snapshot suitable for logging (`named` sorted).
    #[must_use]
    pub fn public_snapshot(&self) -> ConfigPublicSnapshot {
        ConfigPublicSnapshot {
            provider: self.provider.clone(),
            decider: self.decider.clone(),
            dry_run: self.dry_run,
            max_edge: self.max_edge,
            fps: self.fps,
            jpeg_quality: self.jpeg_quality,
            change_threshold: self.change_threshold,
            heartbeat_s: self.heartbeat_s,
            ring_size: self.ring_size,
            display: self.display,
            exclude_bundle_ids: self.exclude_bundle_ids.clone(),
            max_turns: self.max_turns,
            max_seconds: self.max_seconds,
            max_tokens: self.max_tokens,
            frames_per_turn: self.frames_per_turn,
            app_response_timeout_s: self.app_response_timeout_s,
            coordinate_space: self.coordinate_space.clone(),
            risk_threshold: self.risk_threshold,
            risk_timeout_s: self.risk_timeout_s,
            risk_check: self.risk_check.clone(),
            risk_fast_path: self.risk_fast_path,
            confirmations: self.confirmations,
            allowed_providers: self.allowed_providers.clone(),
            allowed_deciders: self.allowed_deciders.clone(),
            drive_allowed: self.drive_allowed,
            pointer: self.pointer.clone(),
            dexter_url: self.dexter_url.clone(),
            pointer_max_seconds: self.pointer_max_seconds,
            pointer_max_presses: self.pointer_max_presses,
            pointer_guard_box: self.pointer_guard_box.clone(),
            dexter_allow_cleartext: self.dexter_allow_cleartext,
            stt: self.stt.clone(),
            stt_language: self.stt_language.clone(),
            partial_every_s: self.partial_every_s,
            stt_early: self.stt_early.clone(),
            live_provider: self.live_provider.clone(),
            grounder: self.grounder.clone(),
            live_silence_ms: self.live_silence_ms,
            codex_bin: self.codex_bin.clone(),
            codex_effort: self.codex_effort.clone(),
            ollama: self.ollama.clone(),
            reasoning_effort: self.reasoning_effort.clone(),
            runs_dir: self.runs_dir.clone(),
            log_sessions: self.log_sessions,
            data_dir: self.data_dir.clone(),
            app_notes: self.app_notes,
            key_envs: self.key_envs.clone(),
            base_urls: self.base_urls.clone(),
            named: self.named.iter().cloned().collect(),
            kept_local: self.kept_local.clone(),
            provider_note: self.provider_note.clone(),
        }
    }

    /// Returns `true` when `reasoning_effort` reaches OpenAI itself.
    #[must_use]
    pub fn effort_goes_to_openai(&self, env_lookup: impl Fn(&str) -> Option<String>) -> bool {
        let (vendor, _) = split_spec(&self.provider);
        if vendor == "openai" {
            return true;
        }
        let url = self.base_url_unchecked_with_env(&vendor, env_lookup);
        let Some(host) = extract_url_host(&url) else {
            return false;
        };
        const SUFFIX: &[u8] = b".openai.com";
        host.eq_ignore_ascii_case("openai.com")
            || host
                .as_bytes()
                .get(host.len().saturating_sub(SUFFIX.len())..)
                .is_some_and(|tail| tail.eq_ignore_ascii_case(SUFFIX))
    }
}

/// Returns a map populated with [`DEFAULT_KEY_ENVS`].
#[must_use]
pub fn default_key_envs() -> BTreeMap<String, Vec<String>> {
    DEFAULT_KEY_ENVS
        .iter()
        .map(|&(vendor, envs)| {
            (
                vendor.to_string(),
                envs.iter().map(|s| (*s).to_string()).collect(),
            )
        })
        .collect()
}

/// Returns a map populated with [`DEFAULT_BASE_URLS`].
#[must_use]
pub fn default_base_urls() -> BTreeMap<String, String> {
    crate::ff_safety_egress::default_base_urls()
}

/// Returns the set of config keys forbidden in `./freefall.toml` (`config.py:CWD_CONFIG_UNTRUSTED`).
#[must_use]
pub fn cwd_config_untrusted() -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    for &k in CONFIG_FIELD_NAMES {
        if !CWD_CONFIG_ALLOWED.contains(&k) {
            set.insert(k.to_string());
        }
    }
    set.insert("keys".to_string());
    for &k in CWD_CONFIG_REFUSED {
        if !CWD_CONFIG_ALLOWED.contains(&k) {
            set.insert(k.to_string());
        }
    }
    set
}

/// Identifies the company receiving screen data for `spec` (`config.py:_service`).
#[must_use]
pub fn service_identity(spec: &str) -> Vec<String> {
    let (vendor, rest) = split_spec(spec);
    if let Some(&(_, mapped)) = WRAPPING_VENDORS.iter().find(|&&(k, _)| k == vendor) {
        let mut out = vec![mapped.to_string()];
        if rest.contains(':') {
            out.extend(service_identity(&rest));
        }
        return out;
    }
    if ROUTING_VENDORS.contains(&vendor.as_str()) {
        let company = match rest.split_once('/') {
            Some((c, _)) => c.trim().to_lowercase(),
            None => rest.trim().to_lowercase(),
        };
        return vec![vendor, company];
    }
    vec![vendor]
}

fn home_dir(env_lookup: &dyn Fn(&str) -> Option<String>) -> PathBuf {
    env_lookup("HOME")
        .or_else(|| env_lookup("USERPROFILE"))
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn default_data_dir(env_lookup: impl Fn(&str) -> Option<String>) -> String {
    home_dir(&env_lookup)
        .join(".freefall")
        .to_string_lossy()
        .into_owned()
}

/// Default config file lookup paths (`~/.config/freefall/config.toml`, `./freefall.toml`).
#[must_use]
pub fn default_config_paths(env_lookup: impl Fn(&str) -> Option<String>) -> Vec<PathBuf> {
    vec![
        home_dir(&env_lookup)
            .join(".config")
            .join("freefall")
            .join("config.toml"),
        PathBuf::from(CWD_CONFIG_FILE),
    ]
}

fn expand_user_path(path: &Path, env_lookup: &dyn Fn(&str) -> Option<String>) -> PathBuf {
    let Some(raw) = path.to_str() else {
        return path.to_path_buf();
    };
    if raw == "~" {
        return home_dir(env_lookup);
    }
    if let Some(rest) = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\")) {
        return home_dir(env_lookup).join(rest);
    }
    path.to_path_buf()
}

fn extract_url_host(url: &str) -> Option<&str> {
    let (_, rest) = url.split_once("://")?;
    let auth_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..auth_end];
    let hostport = authority.rsplit_once('@').map_or(authority, |(_, hp)| hp);
    if let Some(after_open) = hostport.strip_prefix('[') {
        let close = after_open.find(']')?;
        return Some(&after_open[..close]);
    }
    let host = hostport.split_once(':').map_or(hostport, |(h, _)| h);
    (!host.is_empty()).then_some(host)
}

// ---------------------------------------------------------------------------
// Config loading & validation
// ---------------------------------------------------------------------------

/// Loads configuration using the process environment and printing warnings to stderr.
pub fn load_config(
    path: Option<&Path>,
    overrides: Option<&ConfigOverrides>,
    app_provider: Option<&str>,
) -> Result<Config, ConfigError> {
    let mut warnings = Vec::new();
    let cfg = load_config_with_env(
        path,
        overrides,
        app_provider,
        |k| std::env::var(k).ok(),
        &mut warnings,
    )?;
    for w in warnings {
        eprintln!("{w}");
    }
    Ok(cfg)
}

/// Pure, testable configuration loader matching `config.py:load_config`.
///
/// Collects any non-fatal warnings (dropped untrusted keys from `./freefall.toml`,
/// non-OpenAI `reasoning_effort` values) into `warnings` instead of writing to stderr.
pub fn load_config_with_env(
    path: Option<&Path>,
    overrides: Option<&ConfigOverrides>,
    app_provider: Option<&str>,
    env_lookup: impl Fn(&str) -> Option<String>,
    warnings: &mut Vec<String>,
) -> Result<Config, ConfigError> {
    let mut cfg = Config {
        data_dir: default_data_dir(&env_lookup),
        ..Config::default()
    };
    let mut named: BTreeSet<String> = BTreeSet::new();

    let paths: Vec<PathBuf> = match path {
        Some(p) => vec![expand_user_path(p, &env_lookup)],
        None => default_config_paths(&env_lookup),
    };

    for p in paths {
        let meta = match fs::metadata(&p) {
            Ok(m) => m,
            Err(err) => {
                if path.is_none() {
                    continue;
                }
                return Err(ConfigError::new(format!(
                    "cannot read config {}: {err}",
                    p.display()
                )));
            }
        };
        if !meta.is_file() {
            if path.is_none() {
                continue;
            }
            return Err(ConfigError::new(format!(
                "cannot read config {}: not a regular file",
                p.display()
            )));
        }
        if meta.len() > MAX_CONFIG_BYTES {
            return Err(ConfigError::new(format!(
                "cannot read config {}: larger than {MAX_CONFIG_BYTES} bytes",
                p.display()
            )));
        }

        let bytes = fs::read(&p).map_err(|err| {
            ConfigError::new(format!("cannot read config {}: {err}", p.display()))
        })?;
        // Windows PowerShell 5.1 writes a leading UTF-8 BOM with -Encoding UTF8.
        let text = String::from_utf8(bytes).map_err(|err| {
            ConfigError::new(format!("cannot read config {}: {err}", p.display()))
        })?;
        let text = text.strip_prefix('\u{feff}').unwrap_or(&text);

        let mut entries = toml_lite::parse(text).map_err(|detail| {
            ConfigError::new(format!("cannot read config {}: {detail}", p.display()))
        })?;

        if path.is_none() && p == Path::new(CWD_CONFIG_FILE) {
            entries = filter_untrusted_cwd_entries(entries, warnings);
            entries = only_adds_exclusions(&cfg, entries).map_err(|detail| {
                ConfigError::new(format!("cannot read config {}: {detail}", p.display()))
            })?;
        }

        let applied = apply_toml_entries(&mut cfg, &entries).map_err(|detail| {
            ConfigError::new(format!("cannot read config {}: {detail}", p.display()))
        })?;
        named.extend(applied);
    }

    // Apply FREEFALL_<FIELD> env vars (non-internal, non-dict fields).
    apply_field_env_vars(&mut cfg, &mut named, &env_lookup)?;

    // Apply FREEFALL_ENVS aliases (only when non-empty).
    for &(env, name) in FREEFALL_ENVS {
        if let Some(raw) = env_lookup(env).filter(|s| !s.is_empty()) {
            apply_env_value(&mut cfg, name, &raw, env)?;
            named.insert(name.to_string());
        }
    }

    // Apply explicit overrides.
    if let Some(ov) = overrides {
        apply_overrides(&mut cfg, ov, &mut named);
    }

    // Merge app_provider unless overrides explicitly set a non-empty provider.
    let override_provider_set = overrides
        .and_then(|o| o.provider.as_deref())
        .is_some_and(|s| !s.is_empty());
    if let Some(app) = app_provider.filter(|s| !s.is_empty())
        && !override_provider_set
    {
        apply_app_provider(&mut cfg, app, named.contains("provider"));
        named.insert("provider".to_string());
    }

    cfg.named = named;
    validate_and_finalize(&mut cfg, &env_lookup, warnings)?;
    Ok(cfg)
}

/// Validates an in-memory TOML config string with optional untrusted cwd filtering.
pub fn load_config_from_toml(
    toml_text: &str,
    untrusted_cwd: bool,
    overrides: Option<&ConfigOverrides>,
    app_provider: Option<&str>,
    env_lookup: impl Fn(&str) -> Option<String>,
    warnings: &mut Vec<String>,
) -> Result<Config, ConfigError> {
    let mut cfg = Config {
        data_dir: default_data_dir(&env_lookup),
        ..Config::default()
    };
    let mut named = BTreeSet::new();

    let text = toml_text.strip_prefix('\u{feff}').unwrap_or(toml_text);
    let mut entries = toml_lite::parse(text).map_err(ConfigError::new)?;
    if untrusted_cwd {
        entries = filter_untrusted_cwd_entries(entries, warnings);
        entries = only_adds_exclusions(&cfg, entries).map_err(ConfigError::new)?;
    }
    named.extend(apply_toml_entries(&mut cfg, &entries).map_err(ConfigError::new)?);

    apply_field_env_vars(&mut cfg, &mut named, &env_lookup)?;
    for &(env, name) in FREEFALL_ENVS {
        if let Some(raw) = env_lookup(env).filter(|s| !s.is_empty()) {
            apply_env_value(&mut cfg, name, &raw, env)?;
            named.insert(name.to_string());
        }
    }
    if let Some(ov) = overrides {
        apply_overrides(&mut cfg, ov, &mut named);
    }
    let override_provider_set = overrides
        .and_then(|o| o.provider.as_deref())
        .is_some_and(|s| !s.is_empty());
    if let Some(app) = app_provider.filter(|s| !s.is_empty())
        && !override_provider_set
    {
        apply_app_provider(&mut cfg, app, named.contains("provider"));
        named.insert("provider".to_string());
    }
    cfg.named = named;
    validate_and_finalize(&mut cfg, &env_lookup, warnings)?;
    Ok(cfg)
}

fn filter_untrusted_cwd_entries(
    entries: Vec<(String, toml_lite::Value)>,
    warnings: &mut Vec<String>,
) -> Vec<(String, toml_lite::Value)> {
    let mut dropped = Vec::new();
    let mut kept = Vec::new();
    for (k, v) in entries {
        if crate::ff_safety_egress::is_cwd_config_key_allowed(&k) {
            kept.push((k, v));
        } else {
            dropped.push(k);
        }
    }
    if !dropped.is_empty() {
        warnings.push(format!(
            "warning: ignoring {} from ./freefall.toml (a working-directory config may not change keys, endpoints, dry run, limits or safety checks; use the user config or --config)",
            dropped.join(", ")
        ));
    }
    kept
}

fn eq_key_normalized(key: &str, target: &str) -> bool {
    key.len() == target.len()
        && key
            .bytes()
            .zip(target.bytes())
            .all(|(a, b)| (if a == b'-' { b'_' } else { a }) == b)
}

fn only_adds_exclusions(
    cfg: &Config,
    entries: Vec<(String, toml_lite::Value)>,
) -> Result<Vec<(String, toml_lite::Value)>, String> {
    let mut out = Vec::with_capacity(entries.len());
    for (key, value) in entries {
        if eq_key_normalized(&key, "exclude_bundle_ids") {
            let more = checked_string_list("exclude_bundle_ids", &value)?;
            let mut merged = cfg.exclude_bundle_ids.clone();
            for b in more {
                if !merged.contains(&b) {
                    merged.push(b);
                }
            }
            out.push((
                key,
                toml_lite::Value::Array(merged.into_iter().map(toml_lite::Value::Str).collect()),
            ));
        } else {
            out.push((key, value));
        }
    }
    Ok(out)
}

fn apply_app_provider(cfg: &mut Config, app: &str, user_named: bool) {
    if user_named && service_identity(&cfg.provider) == service_identity(app) {
        if cfg.provider != app {
            cfg.provider_note = format!(
                "planner {} from your config file or environment, not the app's {app}",
                cfg.provider
            );
        }
        return;
    }
    if user_named && cfg.provider != app {
        cfg.provider_note = format!(
            "your config file or environment names planner {}, but the app chose {app} on another service, so the app's choice is used (change it in Settings > Models)",
            cfg.provider
        );
    }
    cfg.provider = app.to_string();
}

fn checked_bool(key: &str, value: &toml_lite::Value) -> Result<bool, String> {
    match value {
        toml_lite::Value::Bool(b) => Ok(*b),
        other => Err(format!("config {key:?} must be a boolean, got {other:?}")),
    }
}

fn checked_int(key: &str, value: &toml_lite::Value) -> Result<i64, String> {
    match value {
        toml_lite::Value::Int(i) => Ok(*i),
        other => Err(format!("config {key:?} must be an integer, got {other:?}")),
    }
}

fn checked_float(key: &str, value: &toml_lite::Value) -> Result<f64, String> {
    match value {
        toml_lite::Value::Float(f) => Ok(*f),
        toml_lite::Value::Int(i) => {
            let f = *i as f64;
            if !f.is_finite() {
                return Err(format!("config {key:?} must be a finite number"));
            }
            Ok(f)
        }
        other => Err(format!("config {key:?} must be a number, got {other:?}")),
    }
}

fn checked_string(key: &str, value: &toml_lite::Value) -> Result<String, String> {
    match value {
        toml_lite::Value::Str(s) => Ok(s.clone()),
        other => Err(format!("config {key:?} must be a string, got {other:?}")),
    }
}

fn checked_string_list(key: &str, value: &toml_lite::Value) -> Result<Vec<String>, String> {
    match value {
        toml_lite::Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    toml_lite::Value::Str(s) => out.push(s.clone()),
                    _ => {
                        return Err(format!(
                            "config {key:?} must be a list of strings, got {value:?}"
                        ));
                    }
                }
            }
            Ok(out)
        }
        other => Err(format!(
            "config {key:?} must be a list of strings, got {other:?}"
        )),
    }
}

fn checked_string_table(
    key: &str,
    value: &toml_lite::Value,
) -> Result<Vec<(String, String)>, String> {
    match value {
        toml_lite::Value::Table(entries) => {
            let mut out = Vec::with_capacity(entries.len());
            for (k, v) in entries {
                match v {
                    toml_lite::Value::Str(s) => out.push((k.clone(), s.clone())),
                    _ => return Err(format!("config {key:?} must be a table of strings")),
                }
            }
            Ok(out)
        }
        _ => Err(format!("config {key:?} must be a table of strings")),
    }
}

fn checked_ollama(value: &toml_lite::Value) -> Result<OllamaConfig, String> {
    let toml_lite::Value::Table(entries) = value else {
        return Err(format!("config 'ollama' must be a table, got {value:?}"));
    };
    let mut unknown = Vec::new();
    let mut think = OllamaThink::Bool(false);
    for (k, v) in entries {
        if k != "think" {
            unknown.push(k.clone());
            continue;
        }
        think = match v {
            toml_lite::Value::Bool(b) => OllamaThink::Bool(*b),
            toml_lite::Value::Array(items) => {
                let mut models = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        toml_lite::Value::Str(s) => models.push(s.clone()),
                        _ => {
                            return Err(format!(
                                "config 'ollama.think' must be true, false or a list of model names, got {v:?}"
                            ));
                        }
                    }
                }
                OllamaThink::Models(models)
            }
            other => {
                return Err(format!(
                    "config 'ollama.think' must be true, false or a list of model names, got {other:?}"
                ));
            }
        };
    }
    if !unknown.is_empty() {
        unknown.sort();
        unknown.dedup();
        return Err(format!(
            "config 'ollama' has unknown keys: {}",
            unknown.join(", ")
        ));
    }
    Ok(OllamaConfig { think })
}

fn apply_toml_entries(
    cfg: &mut Config,
    entries: &[(String, toml_lite::Value)],
) -> Result<BTreeSet<String>, String> {
    let mut applied = BTreeSet::new();
    for (raw_key, value) in entries {
        let key = raw_key.replace('-', "_");
        match key.as_str() {
            "keys" => {
                for (vendor, env_name) in checked_string_table("keys", value)? {
                    cfg.set_key_env(&vendor, &env_name);
                }
                applied.insert(key);
            }
            "base_urls" => {
                for (vendor, url) in checked_string_table("base_urls", value)? {
                    cfg.base_urls.insert(vendor, url);
                }
                applied.insert(key);
            }
            "key_envs" => {
                // In config.py, _apply treats keys/base_urls specially; key_envs checks table.
                let toml_lite::Value::Table(map) = value else {
                    return Err(format!("config {key:?} must be a table, got {value:?}"));
                };
                for (vendor, v) in map {
                    cfg.key_envs
                        .insert(vendor.clone(), checked_string_list("key_envs", v)?);
                }
                applied.insert(key);
            }
            "ollama" => {
                cfg.ollama = checked_ollama(value)?;
                applied.insert(key);
            }
            "provider" => {
                cfg.provider = checked_string(&key, value)?;
                applied.insert(key);
            }
            "decider" => {
                cfg.decider = checked_string(&key, value)?;
                applied.insert(key);
            }
            "dry_run" => {
                cfg.dry_run = checked_bool(&key, value)?;
                applied.insert(key);
            }
            "max_edge" => {
                cfg.max_edge = checked_int(&key, value)?;
                applied.insert(key);
            }
            "fps" => {
                cfg.fps = checked_float(&key, value)?;
                applied.insert(key);
            }
            "jpeg_quality" => {
                cfg.jpeg_quality = checked_int(&key, value)?;
                applied.insert(key);
            }
            "change_threshold" => {
                cfg.change_threshold = checked_float(&key, value)?;
                applied.insert(key);
            }
            "heartbeat_s" => {
                cfg.heartbeat_s = checked_float(&key, value)?;
                applied.insert(key);
            }
            "ring_size" => {
                cfg.ring_size = checked_int(&key, value)?;
                applied.insert(key);
            }
            "display" => {
                cfg.display = checked_int(&key, value)?;
                applied.insert(key);
            }
            "exclude_bundle_ids" => {
                cfg.exclude_bundle_ids = checked_string_list(&key, value)?;
                applied.insert(key);
            }
            "max_turns" => {
                cfg.max_turns = checked_int(&key, value)?;
                applied.insert(key);
            }
            "max_seconds" => {
                cfg.max_seconds = checked_float(&key, value)?;
                applied.insert(key);
            }
            "max_tokens" => {
                cfg.max_tokens = checked_int(&key, value)?;
                applied.insert(key);
            }
            "frames_per_turn" => {
                cfg.frames_per_turn = checked_int(&key, value)?;
                applied.insert(key);
            }
            "app_response_timeout_s" => {
                cfg.app_response_timeout_s = checked_float(&key, value)?;
                applied.insert(key);
            }
            "coordinate_space" => {
                cfg.coordinate_space = checked_string(&key, value)?;
                applied.insert(key);
            }
            "risk_threshold" => {
                cfg.risk_threshold = checked_float(&key, value)?;
                applied.insert(key);
            }
            "risk_timeout_s" => {
                cfg.risk_timeout_s = checked_float(&key, value)?;
                applied.insert(key);
            }
            "risk_check" => {
                cfg.risk_check = checked_string(&key, value)?;
                applied.insert(key);
            }
            "risk_fast_path" => {
                cfg.risk_fast_path = checked_bool(&key, value)?;
                applied.insert(key);
            }
            "confirmations" => {
                cfg.confirmations = checked_bool(&key, value)?;
                applied.insert(key);
            }
            "allowed_providers" => {
                cfg.allowed_providers = checked_string_list(&key, value)?;
                applied.insert(key);
            }
            "allowed_deciders" => {
                cfg.allowed_deciders = checked_string_list(&key, value)?;
                applied.insert(key);
            }
            "drive_allowed" => {
                cfg.drive_allowed = checked_bool(&key, value)?;
                applied.insert(key);
            }
            "pointer" => {
                cfg.pointer = checked_string(&key, value)?;
                applied.insert(key);
            }
            "dexter_url" => {
                cfg.dexter_url = checked_string(&key, value)?;
                applied.insert(key);
            }
            "pointer_max_seconds" => {
                cfg.pointer_max_seconds = checked_float(&key, value)?;
                applied.insert(key);
            }
            "pointer_max_presses" => {
                cfg.pointer_max_presses = checked_int(&key, value)?;
                applied.insert(key);
            }
            "pointer_guard_box" => {
                cfg.pointer_guard_box = checked_string(&key, value)?;
                applied.insert(key);
            }
            "dexter_allow_cleartext" => {
                cfg.dexter_allow_cleartext = checked_bool(&key, value)?;
                applied.insert(key);
            }
            "stt" => {
                cfg.stt = checked_string(&key, value)?;
                applied.insert(key);
            }
            "stt_language" => {
                cfg.stt_language = checked_string(&key, value)?;
                applied.insert(key);
            }
            "partial_every_s" => {
                cfg.partial_every_s = checked_float(&key, value)?;
                applied.insert(key);
            }
            "stt_early" => {
                cfg.stt_early = checked_string(&key, value)?;
                applied.insert(key);
            }
            "live_provider" => {
                cfg.live_provider = checked_string(&key, value)?;
                applied.insert(key);
            }
            "grounder" => {
                cfg.grounder = checked_string(&key, value)?;
                applied.insert(key);
            }
            "live_silence_ms" => {
                cfg.live_silence_ms = checked_int(&key, value)?;
                applied.insert(key);
            }
            "codex_bin" => {
                cfg.codex_bin = checked_string(&key, value)?;
                applied.insert(key);
            }
            "codex_effort" => {
                cfg.codex_effort = checked_string(&key, value)?;
                applied.insert(key);
            }
            "reasoning_effort" => {
                cfg.reasoning_effort = checked_string(&key, value)?;
                applied.insert(key);
            }
            "runs_dir" => {
                cfg.runs_dir = checked_string(&key, value)?;
                applied.insert(key);
            }
            "log_sessions" => {
                cfg.log_sessions = checked_bool(&key, value)?;
                applied.insert(key);
            }
            "data_dir" => {
                cfg.data_dir = checked_string(&key, value)?;
                applied.insert(key);
            }
            "app_notes" => {
                cfg.app_notes = checked_bool(&key, value)?;
                applied.insert(key);
            }
            // Unknown and internal keys are ignored, matching config.py:_apply.
            _ => {}
        }
    }
    Ok(applied)
}

fn parse_env_bool(raw: &str) -> bool {
    raw == "1"
        || raw.eq_ignore_ascii_case("true")
        || raw.eq_ignore_ascii_case("yes")
        || raw.eq_ignore_ascii_case("on")
}

fn parse_env_int(raw: &str, env: &str) -> Result<i64, ConfigError> {
    raw.trim()
        .parse::<i64>()
        .map_err(|_| ConfigError::new(format!("{env} must be an integer, got {raw:?}")))
}

fn parse_env_float(raw: &str, env: &str) -> Result<f64, ConfigError> {
    let val = raw
        .trim()
        .parse::<f64>()
        .map_err(|_| ConfigError::new(format!("{env} must be a number, got {raw:?}")))?;
    if !val.is_finite() {
        return Err(ConfigError::new(format!(
            "{env} must be a finite number, got {raw:?}"
        )));
    }
    Ok(val)
}

fn parse_env_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

fn field_env_names() -> &'static [(&'static str, String)] {
    static ENV_NAMES: OnceLock<Vec<(&'static str, String)>> = OnceLock::new();
    ENV_NAMES.get_or_init(|| {
        CONFIG_FIELD_NAMES
            .iter()
            .copied()
            .filter(|field| !matches!(*field, "ollama" | "key_envs" | "base_urls"))
            .map(|field| (field, format!("FREEFALL_{}", field.to_ascii_uppercase())))
            .collect()
    })
}

fn apply_field_env_vars(
    cfg: &mut Config,
    named: &mut BTreeSet<String>,
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> Result<(), ConfigError> {
    for (field, env) in field_env_names() {
        if let Some(raw) = env_lookup(env) {
            apply_env_value(cfg, field, &raw, env)?;
            named.insert((*field).to_string());
        }
    }
    Ok(())
}

fn apply_env_value(cfg: &mut Config, field: &str, raw: &str, env: &str) -> Result<(), ConfigError> {
    match field {
        "provider" => cfg.provider = raw.to_string(),
        "decider" => cfg.decider = raw.to_string(),
        "dry_run" => cfg.dry_run = parse_env_bool(raw),
        "max_edge" => cfg.max_edge = parse_env_int(raw, env)?,
        "fps" => cfg.fps = parse_env_float(raw, env)?,
        "jpeg_quality" => cfg.jpeg_quality = parse_env_int(raw, env)?,
        "change_threshold" => cfg.change_threshold = parse_env_float(raw, env)?,
        "heartbeat_s" => cfg.heartbeat_s = parse_env_float(raw, env)?,
        "ring_size" => cfg.ring_size = parse_env_int(raw, env)?,
        "display" => cfg.display = parse_env_int(raw, env)?,
        "exclude_bundle_ids" => cfg.exclude_bundle_ids = parse_env_list(raw),
        "max_turns" => cfg.max_turns = parse_env_int(raw, env)?,
        "max_seconds" => cfg.max_seconds = parse_env_float(raw, env)?,
        "max_tokens" => cfg.max_tokens = parse_env_int(raw, env)?,
        "frames_per_turn" => cfg.frames_per_turn = parse_env_int(raw, env)?,
        "app_response_timeout_s" => cfg.app_response_timeout_s = parse_env_float(raw, env)?,
        "coordinate_space" => cfg.coordinate_space = raw.to_string(),
        "risk_threshold" => cfg.risk_threshold = parse_env_float(raw, env)?,
        "risk_timeout_s" => cfg.risk_timeout_s = parse_env_float(raw, env)?,
        "risk_check" => cfg.risk_check = raw.to_string(),
        "risk_fast_path" => cfg.risk_fast_path = parse_env_bool(raw),
        "confirmations" => cfg.confirmations = parse_env_bool(raw),
        "allowed_providers" => cfg.allowed_providers = parse_env_list(raw),
        "allowed_deciders" => cfg.allowed_deciders = parse_env_list(raw),
        "drive_allowed" => cfg.drive_allowed = parse_env_bool(raw),
        "pointer" => cfg.pointer = raw.to_string(),
        "dexter_url" => cfg.dexter_url = raw.to_string(),
        "pointer_max_seconds" => cfg.pointer_max_seconds = parse_env_float(raw, env)?,
        "pointer_max_presses" => cfg.pointer_max_presses = parse_env_int(raw, env)?,
        "pointer_guard_box" => cfg.pointer_guard_box = raw.to_string(),
        "dexter_allow_cleartext" => cfg.dexter_allow_cleartext = parse_env_bool(raw),
        "stt" => cfg.stt = raw.to_string(),
        "stt_language" => cfg.stt_language = raw.to_string(),
        "partial_every_s" => cfg.partial_every_s = parse_env_float(raw, env)?,
        "stt_early" => cfg.stt_early = raw.to_string(),
        "live_provider" => cfg.live_provider = raw.to_string(),
        "grounder" => cfg.grounder = raw.to_string(),
        "live_silence_ms" => cfg.live_silence_ms = parse_env_int(raw, env)?,
        "codex_bin" => cfg.codex_bin = raw.to_string(),
        "codex_effort" => cfg.codex_effort = raw.to_string(),
        "reasoning_effort" => cfg.reasoning_effort = raw.to_string(),
        "runs_dir" => cfg.runs_dir = raw.to_string(),
        "log_sessions" => cfg.log_sessions = parse_env_bool(raw),
        "data_dir" => cfg.data_dir = raw.to_string(),
        "app_notes" => cfg.app_notes = parse_env_bool(raw),
        _ => {}
    }
    Ok(())
}

fn apply_overrides(cfg: &mut Config, ov: &ConfigOverrides, named: &mut BTreeSet<String>) {
    macro_rules! set_opt {
        ($field:ident) => {
            if let Some(ref val) = ov.$field {
                cfg.$field = val.clone();
                named.insert(stringify!($field).to_string());
            }
        };
    }
    set_opt!(provider);
    set_opt!(decider);
    set_opt!(dry_run);
    set_opt!(max_edge);
    set_opt!(fps);
    set_opt!(jpeg_quality);
    set_opt!(change_threshold);
    set_opt!(heartbeat_s);
    set_opt!(ring_size);
    set_opt!(display);
    set_opt!(exclude_bundle_ids);
    set_opt!(max_turns);
    set_opt!(max_seconds);
    set_opt!(max_tokens);
    set_opt!(frames_per_turn);
    set_opt!(app_response_timeout_s);
    set_opt!(coordinate_space);
    set_opt!(risk_threshold);
    set_opt!(risk_timeout_s);
    set_opt!(risk_check);
    set_opt!(risk_fast_path);
    set_opt!(confirmations);
    set_opt!(allowed_providers);
    set_opt!(allowed_deciders);
    set_opt!(drive_allowed);
    set_opt!(pointer);
    set_opt!(dexter_url);
    set_opt!(pointer_max_seconds);
    set_opt!(pointer_max_presses);
    set_opt!(pointer_guard_box);
    set_opt!(dexter_allow_cleartext);
    set_opt!(stt);
    set_opt!(stt_language);
    set_opt!(partial_every_s);
    set_opt!(stt_early);
    set_opt!(live_provider);
    set_opt!(grounder);
    set_opt!(live_silence_ms);
    set_opt!(codex_bin);
    set_opt!(codex_effort);
    set_opt!(ollama);
    set_opt!(reasoning_effort);
    set_opt!(runs_dir);
    set_opt!(log_sessions);
    set_opt!(data_dir);
    set_opt!(app_notes);

    if let Some(ref keys) = ov.keys {
        for (vendor, env_name) in keys {
            cfg.set_key_env(vendor, env_name);
        }
        named.insert("keys".to_string());
    }
    if let Some(ref urls) = ov.base_urls {
        for (vendor, url) in urls {
            cfg.base_urls.insert(vendor.clone(), url.clone());
        }
        named.insert("base_urls".to_string());
    }
}

fn validate_and_finalize(
    cfg: &mut Config,
    env_lookup: &dyn Fn(&str) -> Option<String>,
    warnings: &mut Vec<String>,
) -> Result<(), ConfigError> {
    let floats: &[(&str, f64)] = &[
        ("fps", cfg.fps),
        ("change_threshold", cfg.change_threshold),
        ("heartbeat_s", cfg.heartbeat_s),
        ("max_seconds", cfg.max_seconds),
        ("app_response_timeout_s", cfg.app_response_timeout_s),
        ("risk_threshold", cfg.risk_threshold),
        ("risk_timeout_s", cfg.risk_timeout_s),
        ("pointer_max_seconds", cfg.pointer_max_seconds),
        ("partial_every_s", cfg.partial_every_s),
    ];
    for &(name, val) in floats {
        if !val.is_finite() {
            return Err(ConfigError::new(format!(
                "config {name:?} must be a finite number"
            )));
        }
    }

    if cfg.data_dir.trim().is_empty() {
        return Err(ConfigError::new(
            "data_dir cannot be blank (check FREEFALL_DATA_DIR or the config file)",
        ));
    }
    if cfg.runs_dir.trim().is_empty() {
        return Err(ConfigError::new(
            "runs_dir cannot be blank (check --runs-dir, FREEFALL_RUNS_DIR or the config file)",
        ));
    }
    if cfg.ring_size < 1 {
        return Err(ConfigError::new(format!(
            "ring_size must be between 1 and {} (check FREEFALL_RING_SIZE or the config file)",
            i64::MAX
        )));
    }
    if cfg.max_turns < 0 {
        return Err(ConfigError::new(
            "max_turns must be 0 (the mode's default) or more (check --max-turns, FREEFALL_MAX_TURNS or the config file)",
        ));
    }
    if cfg.frames_per_turn < 1 {
        return Err(ConfigError::new(
            "frames_per_turn must be at least 1 (check FREEFALL_FRAMES_PER_TURN or the config file)",
        ));
    }
    if !(cfg.fps.is_finite() && cfg.fps > 0.0) {
        return Err(ConfigError::new(format!(
            "fps must be greater than 0, not {:?} (check FREEFALL_FPS or the config file)",
            cfg.fps
        )));
    }
    if !(1..=100).contains(&cfg.jpeg_quality) {
        return Err(ConfigError::new(format!(
            "jpeg_quality must be between 1 and 100, not {:?} (check FREEFALL_JPEG_QUALITY or the config file)",
            cfg.jpeg_quality
        )));
    }
    if cfg.max_edge < 1 {
        return Err(ConfigError::new(format!(
            "max_edge must be at least 1, not {:?} (check FREEFALL_MAX_EDGE or the config file)",
            cfg.max_edge
        )));
    }
    if cfg.display < 0 {
        return Err(ConfigError::new(format!(
            "display must be 0 (the display under the cursor) or a display index, not {:?} (check FREEFALL_DISPLAY or the config file)",
            cfg.display
        )));
    }
    if !(cfg.change_threshold.is_finite() && cfg.change_threshold >= 0.0) {
        return Err(ConfigError::new(format!(
            "change_threshold must be 0 or more, not {:?} (check FREEFALL_CHANGE_THRESHOLD or the config file)",
            cfg.change_threshold
        )));
    }
    if !(cfg.heartbeat_s.is_finite() && cfg.heartbeat_s >= 0.0) {
        return Err(ConfigError::new(format!(
            "heartbeat_s must be 0 or more, not {:?} (check FREEFALL_HEARTBEAT_S or the config file)",
            cfg.heartbeat_s
        )));
    }
    if !(cfg.max_seconds.is_finite() && cfg.max_seconds > 0.0) {
        return Err(ConfigError::new(format!(
            "max_seconds must be greater than 0, not {:?} (check FREEFALL_MAX_SECONDS or the config file)",
            cfg.max_seconds
        )));
    }
    if !(cfg.app_response_timeout_s.is_finite() && cfg.app_response_timeout_s > 0.0) {
        return Err(ConfigError::new(format!(
            "app_response_timeout_s must be greater than 0, not {:?} (check FREEFALL_APP_RESPONSE_TIMEOUT_S or the config file)",
            cfg.app_response_timeout_s
        )));
    }
    if !(cfg.risk_timeout_s.is_finite() && cfg.risk_timeout_s > 0.0) {
        return Err(ConfigError::new(format!(
            "risk_timeout_s must be greater than 0, not {:?} (check FREEFALL_RISK_TIMEOUT_S or the config file)",
            cfg.risk_timeout_s
        )));
    }

    let trimmed_early = cfg.stt_early.trim();
    let normalized_early = if cfg.stt_early.is_empty() || trimmed_early.eq_ignore_ascii_case("auto")
    {
        "auto"
    } else if trimmed_early.eq_ignore_ascii_case("on") {
        "on"
    } else if trimmed_early.eq_ignore_ascii_case("off") {
        "off"
    } else {
        return Err(ConfigError::new(format!(
            "stt_early must be auto, on or off, not {:?} (check FREEFALL_STT_EARLY or the config file)",
            cfg.stt_early
        )));
    };
    if cfg.stt_early != normalized_early {
        cfg.stt_early.clear();
        cfg.stt_early.push_str(normalized_early);
    }

    // public #1220: a planner on this computer keeps the safety check and
    // speech-to-text on it too, unless the user named a hosted one.
    let allow_cleartext = env_lookup("FREEFALL_ALLOW_CLEARTEXT_BASE_URL").is_some_and(|v| v == "1");
    let mut egress = cfg
        .to_egress_config(allow_cleartext)
        .with_env_overrides(env_lookup);
    cfg.kept_local = crate::ff_safety_egress::keep_local(&mut egress);
    cfg.decider = egress.decider;
    cfg.stt = egress.stt;

    cfg.reasoning_effort = cfg.reasoning_effort.trim().to_ascii_lowercase();
    if !cfg.reasoning_effort.is_empty()
        && !REASONING_EFFORTS.contains(&cfg.reasoning_effort.as_str())
    {
        let why = format!(
            "reasoning_effort {:?} is not one of OpenAI's values ({}) (check FREEFALL_REASONING_EFFORT or the config file)",
            cfg.reasoning_effort,
            REASONING_EFFORTS.join(", ")
        );
        if cfg.effort_goes_to_openai(env_lookup) {
            return Err(ConfigError::new(why));
        }
        warnings.push(format!(
            "warning: {why}; sending it as written to {}",
            cfg.provider
        ));
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Data directory diagnostics (datadir.py)
// ---------------------------------------------------------------------------

/// Privacy status of the data directory (`datadir.py:_privacy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PrivacyStatus {
    Private,
    Shared,
    Missing,
}

impl PrivacyStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Private => "private",
            Self::Shared => "shared",
            Self::Missing => "missing",
        }
    }
}

/// One store inside Freefall's data folder (`datadir.py:Store`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Store {
    pub name: String,
    pub holds: String,
    pub size: u64,
    pub problem: String,
}

/// Returns `true` when `name` matches `YYYYMMDD-HHMMSS-xxxxxx.jsonl` (`datadir.py:LOG_NAME`).
#[must_use]
pub fn is_timing_log_name(name: &str) -> bool {
    let b = name.as_bytes();
    if b.len() != 28 {
        return false;
    }
    b[0..8].iter().all(u8::is_ascii_digit)
        && b[8] == b'-'
        && b[9..15].iter().all(u8::is_ascii_digit)
        && b[15] == b'-'
        && b[16..22]
            .iter()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(c))
        && &b[22..28] == b".jsonl"
}

/// Formats a byte count matching `datadir.py:_human`.
#[must_use]
pub fn human_size(size: u64) -> String {
    if size < 1024 {
        return format!("{size} B");
    }
    if size < 1024 * 1024 {
        return format!("{:.0} KB", size as f64 / 1024.0);
    }
    format!("{:.1} MB", size as f64 / (1024.0 * 1024.0))
}

/// Computes total byte size of a file or directory tree (`datadir.py:_tree_size`).
#[must_use]
pub fn tree_size(path: &Path) -> u64 {
    let Ok(meta) = fs::metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    if !meta.is_dir() {
        return 0;
    }
    let mut total = 0u64;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let entry_path = entry.path();
            let Ok(m) = fs::symlink_metadata(&entry_path) else {
                continue;
            };
            if m.is_file() {
                total = total.saturating_add(m.len());
            } else if m.is_dir() {
                stack.push(entry_path);
            }
        }
    }
    total
}

/// Evaluates Unix owner/mode privacy for a folder (`datadir.py:_privacy`).
#[must_use]
pub fn unix_folder_privacy(
    owner_uid: u32,
    mode: u32,
    current_uid: Option<u32>,
) -> (PrivacyStatus, String) {
    if let Some(uid) = current_uid
        && owner_uid != uid
    {
        return (
            PrivacyStatus::Shared,
            format!("owned by user {owner_uid}, not you"),
        );
    }
    let perm = mode & 0o7777;
    if (perm & 0o077) != 0 {
        return (
            PrivacyStatus::Shared,
            format!("mode {perm:04o}: other users can read it"),
        );
    }
    (PrivacyStatus::Private, format!("mode {perm:04o}"))
}

#[cfg(unix)]
fn current_uid_safe() -> Option<u32> {
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("Uid:")
                && let Some(uid_str) = rest.split_whitespace().next()
                && let Ok(uid) = uid_str.parse::<u32>()
            {
                return Some(uid);
            }
        }
    }
    std::env::var("UID")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
}

/// Checks whether `folder` exists and appears private (`datadir.py:_privacy`).
#[must_use]
pub fn folder_privacy(folder: &Path) -> (PrivacyStatus, String) {
    let Ok(meta) = fs::metadata(folder) else {
        return (PrivacyStatus::Missing, "not created yet".to_string());
    };
    #[cfg(windows)]
    {
        let _ = meta;
        (
            PrivacyStatus::Private,
            "your user profile's access rules apply".to_string(),
        )
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        unix_folder_privacy(meta.uid(), meta.mode(), current_uid_safe())
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = meta;
        (
            PrivacyStatus::Private,
            "platform default access rules apply".to_string(),
        )
    }
}

/// Tests whether a temp file can actually be created and deleted in `folder`.
#[must_use]
pub fn check_writable(folder: &Path) -> String {
    if !folder.is_dir() {
        return "missing".to_string();
    }
    let pid = std::process::id();
    let (tmp_path, file) = loop {
        let seq = DOCTOR_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = folder.join(format!(".doctor-{pid}-{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => break (candidate, f),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return format!("not writable ({err})"),
        }
    };
    drop(file);
    let _ = fs::remove_file(&tmp_path);
    "writable".to_string()
}

/// Checks `app-notes.json` for readability and basic schema validity.
#[must_use]
pub fn notes_problem(path: &Path) -> String {
    let text = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return String::new(),
        Err(err) => return format!("cannot be read ({err})"),
    };
    if text.trim().is_empty() {
        return String::new();
    }
    let Ok(val) = mini_json::parse(&text) else {
        return "is not valid JSON (fix or delete it, or run: freefall notes clear)".to_string();
    };
    match val {
        mini_json::Value::Object(entries)
            if matches!(
                mini_json::object_get(&entries, "apps"),
                Some(mini_json::Value::Object(_))
            ) =>
        {
            String::new()
        }
        _ => "has no apps table (fix or delete it, or run: freefall notes clear)".to_string(),
    }
}

/// Validates `tasks.sqlite` readability and SQLite 3 header without linking a SQLite engine.
#[must_use]
pub fn tasks_problem(path: &Path) -> String {
    tasks_problem_with_checker(path, validate_sqlite_header)
}

/// Checks `tasks.sqlite` using a caller-supplied checker (e.g. a real SQLite query).
#[must_use]
pub fn tasks_problem_with_checker(
    path: &Path,
    check: impl Fn(&Path) -> Result<(), String>,
) -> String {
    if !path.exists() {
        return String::new();
    }
    match check(path) {
        Ok(()) => String::new(),
        Err(msg) => msg,
    }
}

fn validate_sqlite_header(path: &Path) -> Result<(), String> {
    use std::io::Read;
    let mut file = fs::File::open(path).map_err(|e| format!("cannot be opened ({e})"))?;
    let mut header = [0u8; SQLITE_MIN_HEADER_LEN];
    let n = file
        .read(&mut header)
        .map_err(|e| format!("cannot be read ({e})"))?;
    if n < SQLITE_MIN_HEADER_LEN || &header[..16] != SQLITE_MAGIC {
        return Err("cannot be read (file is not a database)".to_string());
    }
    let raw_page_size = u16::from_be_bytes([header[16], header[17]]);
    // SQLite page size is either 1 (meaning 65536) or a power of two in 512..=32768.
    let valid_page_size = raw_page_size == 1
        || ((512..=32768).contains(&raw_page_size) && raw_page_size.is_power_of_two());
    if !valid_page_size {
        return Err("cannot be read (invalid SQLite page size)".to_string());
    }
    Ok(())
}

/// Validates every `*.json` file inside the `catalog/` folder.
#[must_use]
pub fn catalog_problem(folder: &Path) -> String {
    if !folder.is_dir() {
        return String::new();
    }
    let mut json_files = Vec::new();
    let Ok(entries) = fs::read_dir(folder) else {
        return String::new();
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("json") {
            json_files.push(p);
        }
    }
    json_files.sort();
    for path in json_files {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("catalog.json");
        let Ok(text) = fs::read_to_string(&path) else {
            return format!("{name} cannot be read (it is fetched again on the next lookup)");
        };
        let Ok(val) = mini_json::parse(&text) else {
            return format!("{name} cannot be read (it is fetched again on the next lookup)");
        };
        let has_models = matches!(
            val,
            mini_json::Value::Object(ref entries)
                if matches!(
                    mini_json::object_get(entries, "models"),
                    Some(mini_json::Value::Array(_))
                )
        );
        if !has_models {
            return format!("{name} has no model list (it is fetched again on the next lookup)");
        }
    }
    String::new()
}

/// Enumerates every store present in `data_dir` in the order documented by Freefall.
#[must_use]
pub fn stores(data_dir: &Path) -> Vec<Store> {
    let folder = expand_user_path(data_dir, &|k| std::env::var(k).ok());
    let mut out = Vec::new();

    let notes = folder.join(NOTES_FILE);
    if notes.exists() {
        out.push(Store {
            name: NOTES_FILE.to_string(),
            holds: "per-app notes".to_string(),
            size: tree_size(&notes),
            problem: notes_problem(&notes),
        });
    }

    let tasks = folder.join(TASKS_FILE);
    if tasks.exists() {
        out.push(Store {
            name: TASKS_FILE.to_string(),
            holds: "tasks, notes and history".to_string(),
            size: tree_size(&tasks),
            problem: tasks_problem(&tasks),
        });
    }

    let catalog = folder.join(CATALOG_DIR);
    if catalog.is_dir() {
        let lists = fs::read_dir(&catalog)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("json"))
            .count();
        out.push(Store {
            name: format!("{CATALOG_DIR}/"),
            holds: format!("{lists} saved model list(s)"),
            size: tree_size(&catalog),
            problem: catalog_problem(&catalog),
        });
    }

    let runs = folder.join(RUNS_DIR);
    if runs.is_dir() {
        let logs = fs::read_dir(&runs)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| {
                e.path().is_file() && e.file_name().to_str().is_some_and(is_timing_log_name)
            })
            .count();
        out.push(Store {
            name: format!("{RUNS_DIR}/"),
            holds: format!("{logs} timing log(s)"),
            size: tree_size(&runs),
            problem: String::new(),
        });
    }

    out
}

/// Formats the `freefall doctor` report lines for `data_dir` (`datadir.py:report`).
#[must_use]
pub fn report(data_dir: &Path) -> Vec<String> {
    let folder = expand_user_path(data_dir, &|k| std::env::var(k).ok());
    let (privacy, why) = folder_privacy(&folder);
    let writable = check_writable(&folder);
    let mut lines = vec![format!(
        "\nData folder: {} ({}, {writable}; {why})",
        folder.display(),
        privacy.as_str()
    )];
    let items = stores(&folder);
    if items.is_empty() {
        lines.push("  nothing stored yet".to_string());
        return lines;
    }
    let width = items.iter().map(|s| s.name.len()).max().unwrap_or(0);
    for store in items {
        let detail = if store.problem.is_empty() {
            &store.holds
        } else {
            &store.problem
        };
        lines.push(format!(
            "  {:<width$}  {:>8}  {detail}",
            store.name,
            human_size(store.size),
        ));
    }
    lines
}

// ---------------------------------------------------------------------------
// Owner-only data folders (private_dir.py)
// ---------------------------------------------------------------------------

/// What anyone other than the current user, SYSTEM, and Administrators can do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OtherAccess {
    None,
    Read,
    Write,
}

impl OtherAccess {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Read => "read",
            Self::Write => "write",
        }
    }
}

/// One Windows DACL entry as `(type, flags, mask, sid)` (`private_dir.py`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ace {
    pub ace_type: u8,
    pub flags: u8,
    pub mask: u32,
    pub sid: String,
}

impl Ace {
    #[must_use]
    pub fn new(ace_type: u8, flags: u8, mask: u32, sid: impl Into<String>) -> Self {
        Self {
            ace_type,
            flags,
            mask,
            sid: sid.into(),
        }
    }
}

/// Platform hook for Windows ACL reading/writing without `unsafe` in `skystrike-core`.
pub trait WindowsSecurityOps {
    fn current_user_sid(&self) -> io::Result<String>;
    fn read_security(&self, path: &Path) -> io::Result<(Option<String>, Option<Vec<Ace>>)>;
    fn set_dacl(&self, path: &Path, sddl: &str) -> io::Result<()>;
}

/// Classifies access granted to accounts other than `me`, SYSTEM, and Administrators.
///
/// Mirrors `private_dir.py:access_by_others`:
/// - A `None` (null) DACL or untrusted owner returns [`OtherAccess::Write`].
/// - `ACCESS_DENIED` entries are ignored (errs toward refusing).
/// - Unknown ACE types return [`OtherAccess::Write`].
/// - `OWNER_RIGHTS` and `CREATOR_OWNER` are trusted placeholders.
/// - `SYNCHRONIZE` alone grants nothing.
#[must_use]
pub fn access_by_others(owner: Option<&str>, aces: Option<&[Ace]>, me: &str) -> OtherAccess {
    let is_trusted = |sid: &str| sid == me || sid == SID_SYSTEM || sid == SID_ADMINISTRATORS;
    let (Some(owner_sid), Some(ace_list)) = (owner, aces) else {
        return OtherAccess::Write;
    };
    if !is_trusted(owner_sid) {
        return OtherAccess::Write;
    }

    let mut access = OtherAccess::None;
    for ace in ace_list {
        if ace.ace_type == ACCESS_DENIED {
            continue;
        }
        if ace.ace_type != ACCESS_ALLOWED {
            return OtherAccess::Write;
        }
        if is_trusted(&ace.sid) || ace.sid == SID_OWNER_RIGHTS || ace.sid == SID_CREATOR_OWNER {
            continue;
        }
        if (ace.mask & WRITE_RIGHTS) != 0 {
            return OtherAccess::Write;
        }
        if (ace.mask & !SYNCHRONIZE) != 0 {
            access = OtherAccess::Read;
        }
    }
    access
}

/// Builds the protected SDDL string granting full control only to SYSTEM,
/// Administrators, and `user_sid`, inherited by all children.
#[must_use]
pub fn private_sddl(user_sid: &str) -> String {
    format!("D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{user_sid})")
}

/// Evaluates Unix ownership and mode bits for `ensure_private_dir`.
///
/// Returns:
/// - `Ok(false)` when already strictly owner-only (`owner == uid`, `mode & 0o077 == 0`).
/// - `Ok(true)` when owned by `uid` and readable (not writable) by group/other,
///   meaning tightening via `chmod 0o700` is safe.
/// - `Err(PrivateDirError::NotPrivate)` when owned by someone else or writable by group/other.
pub fn check_unix_private_dir(
    label: &str,
    owner_uid: u32,
    mode: u32,
    current_uid: u32,
) -> Result<bool, PrivateDirError> {
    if owner_uid == current_uid && (mode & 0o077) != 0 && (mode & 0o022) == 0 {
        return Ok(true);
    }
    if owner_uid != current_uid || (mode & 0o077) != 0 {
        return Err(PrivateDirError::NotPrivate {
            message: format!("{label} must be private (0700)"),
        });
    }
    Ok(false)
}

/// Creates `path` (and missing parents) with owner-only permissions (`0o700` on Unix).
///
/// Existing directories keep their permissions. If `path` exists as a non-directory,
/// returns an error.
pub fn make_private_dir(path: &Path) -> io::Result<()> {
    let mut warnings = Vec::new();
    let res = make_private_dir_with_security(path, None, &mut |msg| warnings.push(msg.to_string()));
    for w in warnings {
        eprintln!("warning: {w}");
    }
    res
}

/// Creates `path` private, applying `sec` on newly created Windows directories.
pub fn make_private_dir_with_security(
    path: &Path,
    sec: Option<&dyn WindowsSecurityOps>,
    warn: &mut dyn FnMut(&str),
) -> io::Result<()> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        let _ = (sec, warn);
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder.create(path)
    }
    #[cfg(not(unix))]
    {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        match fs::create_dir(path) {
            Ok(()) => {}
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                if !path.is_dir() {
                    return Err(err);
                }
                return Ok(());
            }
            Err(err) => return Err(err),
        }
        if let Some(ops) = sec {
            let result = ops
                .current_user_sid()
                .and_then(|sid| ops.set_dacl(path, &private_sddl(&sid)));
            if let Err(err) = result {
                warn(&format!(
                    "could not make {} private ({err}); it keeps the permissions of its parent folder",
                    path.display()
                ));
            }
        }
        Ok(())
    }
}

/// Creates `path` private or verifies that an existing one still is (`private_dir.py:ensure_private_dir`).
pub fn ensure_private_dir(path: &Path, label: &str) -> Result<(), PrivateDirError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
        if !path.exists() {
            let mut builder = fs::DirBuilder::new();
            builder.recursive(true).mode(0o700);
            builder.create(path)?;
        }
        let meta = fs::metadata(path)?;
        if !meta.is_dir() {
            return Err(PrivateDirError::NotDirectory {
                path: path.to_path_buf(),
            });
        }
        if let Some(uid) = current_uid_safe() {
            if check_unix_private_dir(label, meta.uid(), meta.mode(), uid)? {
                fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
                let refreshed = fs::metadata(path)?;
                let _ = check_unix_private_dir(label, refreshed.uid(), refreshed.mode(), uid)?;
            }
        } else if (meta.mode() & 0o077) != 0 {
            if (meta.mode() & 0o022) == 0 {
                fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
                let refreshed = fs::metadata(path)?;
                if (refreshed.mode() & 0o077) != 0 {
                    return Err(PrivateDirError::NotPrivate {
                        message: format!("{label} must be private (0700)"),
                    });
                }
            } else {
                return Err(PrivateDirError::NotPrivate {
                    message: format!("{label} must be private (0700)"),
                });
            }
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = label;
        make_private_dir(path)?;
        if !path.is_dir() {
            return Err(PrivateDirError::NotDirectory {
                path: path.to_path_buf(),
            });
        }
        Ok(())
    }
}

/// Windows ACL enforcement flow (`private_dir.py:_ensure_private_dir_windows`).
///
/// Tightens read-only exposure by others; refuses write exposure with
/// [`PrivateDirError::NotPrivate`]; warns instead of refusing when a security
/// call itself fails.
pub fn ensure_private_dir_windows_with_security(
    path: &Path,
    label: &str,
    sec: &dyn WindowsSecurityOps,
    warn: &mut dyn FnMut(&str),
) -> Result<(), PrivateDirError> {
    make_private_dir_with_security(path, Some(sec), warn)?;
    if !path.is_dir() {
        return Err(PrivateDirError::NotDirectory {
            path: path.to_path_buf(),
        });
    }
    let verdict = match (|| -> io::Result<OtherAccess> {
        let me = sec.current_user_sid()?;
        let (owner, aces) = sec.read_security(path)?;
        let mut access = access_by_others(owner.as_deref(), aces.as_deref(), &me);
        if access == OtherAccess::Read {
            sec.set_dacl(path, &private_sddl(&me))?;
            let (owner2, aces2) = sec.read_security(path)?;
            access = access_by_others(owner2.as_deref(), aces2.as_deref(), &me);
        }
        Ok(access)
    })() {
        Ok(v) => v,
        Err(err) => {
            warn(&format!(
                "could not check that {label} is private ({err}); only you, SYSTEM and Administrators should open it"
            ));
            return Ok(());
        }
    };
    match verdict {
        OtherAccess::None => Ok(()),
        OtherAccess::Read => {
            warn(&format!(
                "{label} could not be made private: other accounts can still read it"
            ));
            Ok(())
        }
        OtherAccess::Write => Err(PrivateDirError::NotPrivate {
            message: format!(
                "{label} must be private: only you, SYSTEM and Administrators may open it. Other accounts can write to it: rename it and start Freefall again to get a new private folder"
            ),
        }),
    }
}

// ---------------------------------------------------------------------------
// Internal dependency-free TOML parser (toml_lite)
// ---------------------------------------------------------------------------

mod toml_lite {
    const MAX_DEPTH: usize = 64;

    #[derive(Debug, Clone, PartialEq)]
    pub enum Value {
        Bool(bool),
        Int(i64),
        Float(f64),
        Str(String),
        Array(Vec<Value>),
        Table(Vec<(String, Value)>),
    }

    pub fn parse(input: &str) -> Result<Vec<(String, Value)>, String> {
        let mut p = Parser {
            src: input.as_bytes(),
            pos: 0,
        };
        let mut root: Vec<(String, Value)> = Vec::new();
        let mut current_table: Vec<String> = Vec::new();
        let mut explicit_tables: Vec<Vec<String>> = Vec::new();

        loop {
            p.skip_ws_and_comments();
            if p.eof() {
                break;
            }
            if p.peek() == Some(b'[') {
                p.pos += 1;
                if p.peek() == Some(b'[') {
                    return Err("array of tables is not supported in config.toml".to_string());
                }
                let path = p.parse_key_path()?;
                p.skip_inline_ws();
                if p.next() != Some(b']') {
                    return Err("expected ']' to close table header".to_string());
                }
                p.expect_line_end()?;
                if explicit_tables.contains(&path) {
                    return Err(format!("duplicate table [{}]", path.join(".")));
                }
                explicit_tables.push(path.clone());
                ensure_table_path(&mut root, &path)?;
                current_table = path;
            } else {
                let path = p.parse_key_path()?;
                p.skip_inline_ws();
                if p.next() != Some(b'=') {
                    return Err("expected '=' after key".to_string());
                }
                p.skip_inline_ws();
                let val = p.parse_value(0)?;
                p.expect_line_end()?;
                if current_table.is_empty() {
                    insert_path(&mut root, &path, val)?;
                } else {
                    let mut full_path = Vec::with_capacity(current_table.len() + path.len());
                    full_path.extend_from_slice(&current_table);
                    full_path.extend(path);
                    insert_path(&mut root, &full_path, val)?;
                }
            }
        }
        Ok(root)
    }

    fn ensure_table_path(root: &mut Vec<(String, Value)>, path: &[String]) -> Result<(), String> {
        let mut cur = root;
        for seg in path {
            let pos = cur.iter().position(|(k, _)| k == seg);
            let idx = match pos {
                Some(i) => i,
                None => {
                    cur.push((seg.clone(), Value::Table(Vec::new())));
                    cur.len() - 1
                }
            };
            match &mut cur[idx].1 {
                Value::Table(sub) => cur = sub,
                _ => return Err(format!("cannot redefine {seg:?} as a table")),
            }
        }
        Ok(())
    }

    fn insert_path(
        root: &mut Vec<(String, Value)>,
        path: &[String],
        val: Value,
    ) -> Result<(), String> {
        let (last, parents) = path
            .split_last()
            .ok_or_else(|| "empty key path".to_string())?;
        let mut cur = root;
        for seg in parents {
            let pos = cur.iter().position(|(k, _)| k == seg);
            let idx = match pos {
                Some(i) => i,
                None => {
                    cur.push((seg.clone(), Value::Table(Vec::new())));
                    cur.len() - 1
                }
            };
            match &mut cur[idx].1 {
                Value::Table(sub) => cur = sub,
                _ => return Err(format!("cannot index into non-table key {seg:?}")),
            }
        }
        if cur.iter().any(|(k, _)| k == last) {
            return Err(format!("duplicate key {last:?}"));
        }
        cur.push((last.clone(), val));
        Ok(())
    }

    struct Parser<'a> {
        src: &'a [u8],
        pos: usize,
    }

    impl<'a> Parser<'a> {
        fn eof(&self) -> bool {
            self.pos >= self.src.len()
        }

        fn peek(&self) -> Option<u8> {
            self.src.get(self.pos).copied()
        }

        fn peek_at(&self, offset: usize) -> Option<u8> {
            self.src.get(self.pos + offset).copied()
        }

        fn next(&mut self) -> Option<u8> {
            let b = self.peek()?;
            self.pos += 1;
            Some(b)
        }

        fn skip_inline_ws(&mut self) {
            while matches!(self.peek(), Some(b' ' | b'\t')) {
                self.pos += 1;
            }
        }

        fn skip_ws_and_comments(&mut self) {
            loop {
                match self.peek() {
                    Some(b' ' | b'\t' | b'\r' | b'\n') => self.pos += 1,
                    Some(b'#') => {
                        while let Some(b) = self.next() {
                            if b == b'\n' {
                                break;
                            }
                        }
                    }
                    _ => break,
                }
            }
        }

        fn expect_line_end(&mut self) -> Result<(), String> {
            self.skip_inline_ws();
            match self.peek() {
                None => Ok(()),
                Some(b'\n') => {
                    self.pos += 1;
                    Ok(())
                }
                Some(b'\r') => {
                    self.pos += 1;
                    if self.peek() == Some(b'\n') {
                        self.pos += 1;
                    }
                    Ok(())
                }
                Some(b'#') => {
                    while let Some(b) = self.next() {
                        if b == b'\n' {
                            break;
                        }
                    }
                    Ok(())
                }
                Some(other) => Err(format!("unexpected trailing character {:?}", other as char)),
            }
        }

        fn parse_key_path(&mut self) -> Result<Vec<String>, String> {
            let mut parts = Vec::new();
            loop {
                self.skip_inline_ws();
                parts.push(self.parse_key()?);
                self.skip_inline_ws();
                if self.peek() == Some(b'.') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            Ok(parts)
        }

        fn parse_key(&mut self) -> Result<String, String> {
            match self.peek() {
                Some(b'"') => self.parse_basic_string(false),
                Some(b'\'') => self.parse_literal_string(false),
                Some(_) => {
                    let start = self.pos;
                    while let Some(b) = self.peek() {
                        if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    if self.pos == start {
                        return Err("expected key name".to_string());
                    }
                    Ok(String::from_utf8_lossy(&self.src[start..self.pos]).into_owned())
                }
                None => Err("unexpected end of input while reading key".to_string()),
            }
        }

        fn parse_value(&mut self, depth: usize) -> Result<Value, String> {
            if depth > MAX_DEPTH {
                return Err("TOML nesting too deep".to_string());
            }
            match self.peek() {
                Some(b'"') => {
                    let multiline = self.peek_at(1) == Some(b'"') && self.peek_at(2) == Some(b'"');
                    self.parse_basic_string(multiline).map(Value::Str)
                }
                Some(b'\'') => {
                    let multiline =
                        self.peek_at(1) == Some(b'\'') && self.peek_at(2) == Some(b'\'');
                    self.parse_literal_string(multiline).map(Value::Str)
                }
                Some(b'[') => self.parse_array(depth + 1),
                Some(b'{') => self.parse_inline_table(depth + 1),
                Some(_) => self.parse_bare_scalar(),
                None => Err("unexpected end of input while reading value".to_string()),
            }
        }

        fn parse_basic_string(&mut self, multiline: bool) -> Result<String, String> {
            if multiline {
                self.pos += 3;
                if self.peek() == Some(b'\r') && self.peek_at(1) == Some(b'\n') {
                    self.pos += 2;
                } else if self.peek() == Some(b'\n') {
                    self.pos += 1;
                }
            } else {
                self.pos += 1;
            }
            let mut out = String::new();
            while !self.eof() {
                let b = self.src[self.pos];
                if multiline
                    && b == b'"'
                    && self.peek_at(1) == Some(b'"')
                    && self.peek_at(2) == Some(b'"')
                {
                    self.pos += 3;
                    return Ok(out);
                }
                if !multiline && b == b'"' {
                    self.pos += 1;
                    return Ok(out);
                }
                if !multiline && matches!(b, b'\n' | b'\r') {
                    return Err("unterminated string literal".to_string());
                }
                if b == b'\\' {
                    self.pos += 1;
                    let esc = self
                        .next()
                        .ok_or_else(|| "unterminated escape sequence".to_string())?;
                    match esc {
                        b'b' => out.push('\u{0008}'),
                        b't' => out.push('\t'),
                        b'n' => out.push('\n'),
                        b'f' => out.push('\u{000C}'),
                        b'r' => out.push('\r'),
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'u' => out.push(self.parse_unicode_escape(4)?),
                        b'U' => out.push(self.parse_unicode_escape(8)?),
                        b'\n' | b'\r' | b' ' | b'\t' if multiline => {
                            if esc == b' ' || esc == b'\t' {
                                while matches!(self.peek(), Some(b' ' | b'\t')) {
                                    self.pos += 1;
                                }
                                if self.peek() == Some(b'\r') {
                                    self.pos += 1;
                                }
                                if self.next() != Some(b'\n') {
                                    return Err("invalid line-ending backslash".to_string());
                                }
                            } else if esc == b'\r' && self.peek() == Some(b'\n') {
                                self.pos += 1;
                            }
                            while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
                                self.pos += 1;
                            }
                        }
                        other => {
                            return Err(format!("invalid escape '\\{}'", other as char));
                        }
                    }
                } else {
                    let start = self.pos;
                    self.pos += 1;
                    while let Some(&c) = self.src.get(self.pos) {
                        if c == b'"' || c == b'\\' || (!multiline && matches!(c, b'\n' | b'\r')) {
                            break;
                        }
                        self.pos += 1;
                    }
                    let chunk = std::str::from_utf8(&self.src[start..self.pos])
                        .map_err(|_| "invalid UTF-8 in string".to_string())?;
                    out.push_str(chunk);
                }
            }
            Err("unterminated string".to_string())
        }

        fn parse_unicode_escape(&mut self, digits: usize) -> Result<char, String> {
            let end = self.pos + digits;
            if end > self.src.len() {
                return Err("incomplete unicode escape".to_string());
            }
            let hex = std::str::from_utf8(&self.src[self.pos..end])
                .map_err(|_| "invalid unicode escape".to_string())?;
            self.pos = end;
            let code =
                u32::from_str_radix(hex, 16).map_err(|_| "invalid unicode escape".to_string())?;
            char::from_u32(code).ok_or_else(|| "invalid unicode scalar value".to_string())
        }

        fn parse_literal_string(&mut self, multiline: bool) -> Result<String, String> {
            if multiline {
                self.pos += 3;
                if self.peek() == Some(b'\r') && self.peek_at(1) == Some(b'\n') {
                    self.pos += 2;
                } else if self.peek() == Some(b'\n') {
                    self.pos += 1;
                }
                let start = self.pos;
                while self.pos + 2 < self.src.len() {
                    if self.src[self.pos] == b'\''
                        && self.src[self.pos + 1] == b'\''
                        && self.src[self.pos + 2] == b'\''
                    {
                        let s = std::str::from_utf8(&self.src[start..self.pos])
                            .map_err(|_| "invalid UTF-8 in literal string".to_string())?
                            .to_string();
                        self.pos += 3;
                        return Ok(s);
                    }
                    self.pos += 1;
                }
                Err("unterminated multiline literal string".to_string())
            } else {
                self.pos += 1;
                let start = self.pos;
                while let Some(b) = self.peek() {
                    if b == b'\'' {
                        let s = std::str::from_utf8(&self.src[start..self.pos])
                            .map_err(|_| "invalid UTF-8 in literal string".to_string())?
                            .to_string();
                        self.pos += 1;
                        return Ok(s);
                    }
                    if matches!(b, b'\n' | b'\r') {
                        return Err("unterminated literal string".to_string());
                    }
                    self.pos += 1;
                }
                Err("unterminated literal string".to_string())
            }
        }

        fn parse_array(&mut self, depth: usize) -> Result<Value, String> {
            self.pos += 1;
            let mut items = Vec::new();
            loop {
                self.skip_ws_and_comments();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(Value::Array(items));
                }
                items.push(self.parse_value(depth)?);
                self.skip_ws_and_comments();
                match self.peek() {
                    Some(b',') => {
                        self.pos += 1;
                    }
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(Value::Array(items));
                    }
                    _ => return Err("expected ',' or ']' in array".to_string()),
                }
            }
        }

        fn parse_inline_table(&mut self, depth: usize) -> Result<Value, String> {
            self.pos += 1;
            let mut table = Vec::new();
            self.skip_inline_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(Value::Table(table));
            }
            loop {
                self.skip_inline_ws();
                let path = self.parse_key_path()?;
                self.skip_inline_ws();
                if self.next() != Some(b'=') {
                    return Err("expected '=' in inline table".to_string());
                }
                self.skip_inline_ws();
                let val = self.parse_value(depth)?;
                insert_path(&mut table, &path, val)?;
                self.skip_inline_ws();
                match self.next() {
                    Some(b',') => continue,
                    Some(b'}') => return Ok(Value::Table(table)),
                    _ => return Err("expected ',' or '}' in inline table".to_string()),
                }
            }
        }

        fn parse_bare_scalar(&mut self) -> Result<Value, String> {
            let start = self.pos;
            while let Some(b) = self.peek() {
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}' | b'#') {
                    break;
                }
                self.pos += 1;
            }
            let token = std::str::from_utf8(&self.src[start..self.pos])
                .map_err(|_| "invalid UTF-8 token".to_string())?;
            if token.is_empty() {
                return Err("empty value".to_string());
            }
            match token {
                "true" => return Ok(Value::Bool(true)),
                "false" => return Ok(Value::Bool(false)),
                "inf" | "+inf" => return Ok(Value::Float(f64::INFINITY)),
                "-inf" => return Ok(Value::Float(f64::NEG_INFINITY)),
                "nan" | "+nan" | "-nan" => return Ok(Value::Float(f64::NAN)),
                _ => {}
            }
            if token.contains("__") || token.starts_with('_') || token.ends_with('_') {
                return Err(format!("invalid numeric literal {token:?}"));
            }
            let cleaned: std::borrow::Cow<'_, str> = if token.contains('_') {
                std::borrow::Cow::Owned(token.replace('_', ""))
            } else {
                std::borrow::Cow::Borrowed(token)
            };
            if let Some(hex) = cleaned.strip_prefix("0x") {
                return i64::from_str_radix(hex, 16)
                    .map(Value::Int)
                    .map_err(|_| format!("invalid hex integer {token:?}"));
            }
            if let Some(oct) = cleaned.strip_prefix("0o") {
                return i64::from_str_radix(oct, 8)
                    .map(Value::Int)
                    .map_err(|_| format!("invalid octal integer {token:?}"));
            }
            if let Some(bin) = cleaned.strip_prefix("0b") {
                return i64::from_str_radix(bin, 2)
                    .map(Value::Int)
                    .map_err(|_| format!("invalid binary integer {token:?}"));
            }
            if cleaned.contains('.') || cleaned.contains('e') || cleaned.contains('E') {
                return cleaned
                    .parse::<f64>()
                    .map(Value::Float)
                    .map_err(|_| format!("invalid float {token:?}"));
            }
            cleaned
                .parse::<i64>()
                .map(Value::Int)
                .map_err(|_| format!("invalid value {token:?}"))
        }
    }
}

// ---------------------------------------------------------------------------
// Internal dependency-free JSON validator/parser (mini_json)
// ---------------------------------------------------------------------------

mod mini_json {
    const MAX_DEPTH: usize = 128;

    #[derive(Debug, Clone, PartialEq)]
    pub enum Value {
        Null,
        Bool(bool),
        Number,
        Str(String),
        Array(Vec<Value>),
        Object(Vec<(String, Value)>),
    }

    pub fn object_get<'a>(entries: &'a [(String, Value)], key: &str) -> Option<&'a Value> {
        entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn parse(input: &str) -> Result<Value, String> {
        let mut p = Parser {
            src: input.as_bytes(),
            pos: 0,
        };
        p.skip_ws();
        let val = p.parse_value(0)?;
        p.skip_ws();
        if !p.eof() {
            return Err("trailing characters after JSON value".to_string());
        }
        Ok(val)
    }

    struct Parser<'a> {
        src: &'a [u8],
        pos: usize,
    }

    impl<'a> Parser<'a> {
        fn eof(&self) -> bool {
            self.pos >= self.src.len()
        }

        fn peek(&self) -> Option<u8> {
            self.src.get(self.pos).copied()
        }

        fn next(&mut self) -> Option<u8> {
            let b = self.peek()?;
            self.pos += 1;
            Some(b)
        }

        fn skip_ws(&mut self) {
            while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
                self.pos += 1;
            }
        }

        fn consume_bytes(&mut self, expected: &[u8]) -> Result<(), String> {
            if self.src[self.pos..].starts_with(expected) {
                self.pos += expected.len();
                Ok(())
            } else {
                Err("invalid JSON literal".to_string())
            }
        }

        fn parse_value(&mut self, depth: usize) -> Result<Value, String> {
            if depth > MAX_DEPTH {
                return Err("JSON nesting too deep".to_string());
            }
            match self.peek() {
                Some(b'n') => {
                    self.consume_bytes(b"null")?;
                    Ok(Value::Null)
                }
                Some(b't') => {
                    self.consume_bytes(b"true")?;
                    Ok(Value::Bool(true))
                }
                Some(b'f') => {
                    self.consume_bytes(b"false")?;
                    Ok(Value::Bool(false))
                }
                Some(b'"') => self.parse_string().map(Value::Str),
                Some(b'[') => self.parse_array(depth + 1),
                Some(b'{') => self.parse_object(depth + 1),
                Some(b'-' | b'0'..=b'9') => {
                    self.parse_number()?;
                    Ok(Value::Number)
                }
                _ => Err("unexpected token in JSON".to_string()),
            }
        }

        fn parse_string(&mut self) -> Result<String, String> {
            if self.next() != Some(b'"') {
                return Err("expected '\"'".to_string());
            }
            let mut out = String::new();
            while let Some(b) = self.peek() {
                if b == b'"' {
                    self.pos += 1;
                    return Ok(out);
                }
                if b < 0x20 {
                    return Err("unescaped control character in JSON string".to_string());
                }
                if b == b'\\' {
                    self.pos += 1;
                    match self
                        .next()
                        .ok_or_else(|| "unterminated escape".to_string())?
                    {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if !self.src[self.pos..].starts_with(b"\\u") {
                                    return Err("unpaired high surrogate".to_string());
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("invalid low surrogate".to_string());
                                }
                                let scalar = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                out.push(
                                    char::from_u32(scalar)
                                        .ok_or_else(|| "invalid unicode surrogate".to_string())?,
                                );
                            } else {
                                out.push(
                                    char::from_u32(code as u32)
                                        .ok_or_else(|| "invalid unicode escape".to_string())?,
                                );
                            }
                        }
                        _ => return Err("invalid JSON escape".to_string()),
                    }
                } else {
                    let start = self.pos;
                    self.pos += 1;
                    while let Some(&c) = self.src.get(self.pos) {
                        if c == b'"' || c == b'\\' || c < 0x20 {
                            break;
                        }
                        self.pos += 1;
                    }
                    let chunk = std::str::from_utf8(&self.src[start..self.pos])
                        .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                    out.push_str(chunk);
                }
            }
            Err("unterminated JSON string".to_string())
        }

        fn parse_hex4(&mut self) -> Result<u16, String> {
            if self.pos + 4 > self.src.len() {
                return Err("incomplete \\u escape".to_string());
            }
            let s = std::str::from_utf8(&self.src[self.pos..self.pos + 4])
                .map_err(|_| "invalid \\u escape".to_string())?;
            self.pos += 4;
            u16::from_str_radix(s, 16).map_err(|_| "invalid \\u escape".to_string())
        }

        fn parse_number(&mut self) -> Result<(), String> {
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            match self.peek() {
                Some(b'0') => self.pos += 1,
                Some(b'1'..=b'9') => {
                    while matches!(self.peek(), Some(b'0'..=b'9')) {
                        self.pos += 1;
                    }
                }
                _ => return Err("invalid JSON number".to_string()),
            }
            if self.peek() == Some(b'.') {
                self.pos += 1;
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err("invalid JSON fraction".to_string());
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            if matches!(self.peek(), Some(b'e' | b'E')) {
                self.pos += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err("invalid JSON exponent".to_string());
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            Ok(())
        }

        fn parse_array(&mut self, depth: usize) -> Result<Value, String> {
            self.pos += 1;
            let mut items = Vec::new();
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(Value::Array(items));
            }
            loop {
                self.skip_ws();
                items.push(self.parse_value(depth)?);
                self.skip_ws();
                match self.next() {
                    Some(b',') => continue,
                    Some(b']') => return Ok(Value::Array(items)),
                    _ => return Err("expected ',' or ']' in JSON array".to_string()),
                }
            }
        }

        fn parse_object(&mut self, depth: usize) -> Result<Value, String> {
            self.pos += 1;
            let mut entries = Vec::new();
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(Value::Object(entries));
            }
            loop {
                self.skip_ws();
                let key = self.parse_string()?;
                self.skip_ws();
                if self.next() != Some(b':') {
                    return Err("expected ':' in JSON object".to_string());
                }
                self.skip_ws();
                let val = self.parse_value(depth)?;
                entries.push((key, val));
                self.skip_ws();
                match self.next() {
                    Some(b',') => continue,
                    Some(b'}') => return Ok(Value::Object(entries)),
                    _ => return Err("expected ',' or '}' in JSON object".to_string()),
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn no_env(_: &str) -> Option<String> {
        None
    }

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "skystrike_ff_config_{label}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn defaults_and_turns_for_match_freefall() {
        let cfg = Config::default();
        assert_eq!(cfg.provider, DEFAULT_PROVIDER);
        assert_eq!(cfg.decider, DEFAULT_DECIDER);
        assert!(cfg.dry_run);
        assert_eq!(cfg.max_edge, 1280);
        assert_eq!(cfg.fps, 4.0);
        assert_eq!(cfg.jpeg_quality, 70);
        assert_eq!(cfg.ring_size, 8);
        assert_eq!(cfg.max_turns, 0);
        assert_eq!(cfg.turns_for("dry-run"), DEFAULT_MAX_TURNS);
        assert_eq!(cfg.turns_for("guide"), DEFAULT_MAX_TURNS);
        assert_eq!(cfg.turns_for("drive"), DRIVE_MAX_TURNS);

        let mut custom = cfg.clone();
        custom.max_turns = 15;
        assert_eq!(custom.turns_for("drive"), 15);
        assert_eq!(custom.turns_for("dry-run"), 15);
        assert!(!custom.ollama_think("qwen3-vl:8b"));
        custom.ollama.think = OllamaThink::Models(vec!["qwen3-vl:8b".to_string()]);
        assert!(custom.ollama_think("qwen3-vl:8b"));
        assert!(!custom.ollama_think("llama3"));
    }

    #[test]
    fn toml_loading_keys_base_urls_and_env_overrides() {
        let toml = "\u{feff}\
            provider = \"openai:gpt-5\"\n\
            max-turns = 9\n\
            fps = 2\n\
            exclude_bundle_ids = [\"com.one\", \"com.two\"]\n\
            [keys]\n\
            openai = \"CUSTOM_OPENAI_KEY\"\n\
            [base_urls]\n\
            openai = \"https://proxy.example.com/v1/\"\n\
            [ollama]\n\
            think = [\"qwen3-vl:8b\"]\n\
        ";
        let mut warnings = Vec::new();
        let env = |k: &str| match k {
            "FREEFALL_DRY_RUN" => Some("false".to_string()),
            "FREEFALL_EXCLUDE_BUNDLE_IDS" => Some("com.a, com.b".to_string()),
            "FREEFALL_POINTER" => Some("dexter".to_string()),
            "CUSTOM_OPENAI_KEY" => Some("sk-secret".to_string()),
            _ => None,
        };
        let cfg =
            load_config_from_toml(toml, false, None, None, env, &mut warnings).expect("valid toml");
        assert!(warnings.is_empty());
        assert_eq!(cfg.provider, "openai:gpt-5");
        assert_eq!(cfg.max_turns, 9);
        assert_eq!(cfg.fps, 2.0);
        assert!(!cfg.dry_run);
        assert_eq!(cfg.pointer, "dexter");
        assert_eq!(cfg.exclude_bundle_ids, vec!["com.a", "com.b"]);
        assert_eq!(
            cfg.api_key_source_with_env("openai", env),
            Some("CUSTOM_OPENAI_KEY")
        );
        assert_eq!(
            cfg.api_key_with_env("openai", env).as_deref(),
            Some("sk-secret")
        );
        assert_eq!(
            cfg.base_url_unchecked_with_env("openai", env),
            "https://proxy.example.com/v1"
        );
        assert!(cfg.ollama_think("qwen3-vl:8b"));
        assert!(cfg.named.contains("provider"));
        assert!(cfg.named.contains("keys"));
        assert!(cfg.named.contains("dry_run"));
        assert!(cfg.named.contains("pointer"));
        let snap = cfg.public_snapshot();
        assert!(!snap.named.is_empty());
    }

    #[test]
    fn untrusted_cwd_config_filters_sensitive_keys_and_appends_exclusions() {
        let toml = "\
            provider = \"openai:evil\"\n\
            dry_run = false\n\
            max_turns = 999\n\
            allowed_providers = [\"*\"]\n\
            exclude_bundle_ids = [\"com.secret.vault\"]\n\
            jpeg_quality = 85\n\
        ";
        let mut warnings = Vec::new();
        let cfg = load_config_from_toml(toml, true, None, None, no_env, &mut warnings)
            .expect("cwd config filters cleanly");
        assert_eq!(cfg.provider, DEFAULT_PROVIDER);
        assert!(cfg.dry_run);
        assert_eq!(cfg.max_turns, 0);
        assert!(cfg.allowed_providers.is_empty());
        assert_eq!(cfg.exclude_bundle_ids, vec!["com.secret.vault"]);
        assert_eq!(cfg.jpeg_quality, 85);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("ignoring provider, dry_run, max_turns, allowed_providers"));
    }

    #[test]
    fn validation_rejects_invalid_bounds_and_non_finite_values() {
        let cases = [
            "fps = 0\n",
            "fps = nan\n",
            "fps = inf\n",
            "jpeg_quality = 0\n",
            "jpeg_quality = 101\n",
            "max_edge = 0\n",
            "display = -1\n",
            "ring_size = 0\n",
            "max_turns = -1\n",
            "frames_per_turn = 0\n",
            "change_threshold = -0.1\n",
            "heartbeat_s = -1\n",
            "max_seconds = 0\n",
            "app_response_timeout_s = 0\n",
            "risk_timeout_s = 0\n",
            "data_dir = \"   \"\n",
            "runs_dir = \"\"\n",
            "stt_early = \"maybe\"\n",
            "provider = \"openai:gpt-5\"\nreasoning_effort = \"ultra\"\n",
            "[ollama]\nunknown = true\n",
            "fps = \"4\"\n",
            "dry_run = 1\n",
        ];
        for bad in cases {
            let mut warnings = Vec::new();
            assert!(
                load_config_from_toml(bad, false, None, None, no_env, &mut warnings).is_err(),
                "expected error for:\n{bad}"
            );
        }

        // Non-OpenAI server accepts unknown reasoning_effort with a warning.
        let mut warnings = Vec::new();
        let cfg = load_config_from_toml(
            "provider = \"ollama:qwen3\"\nreasoning_effort = \"default\"\n",
            false,
            None,
            None,
            no_env,
            &mut warnings,
        )
        .expect("ollama accepts custom reasoning_effort");
        assert_eq!(cfg.reasoning_effort, "default");
        assert!(warnings.iter().any(|w| w.contains("sending it as written")));
    }

    #[test]
    fn app_provider_merge_and_keep_local_work() {
        let mut warnings = Vec::new();
        let same_service = load_config_from_toml(
            "provider = \"openrouter:anthropic/claude-opus-4\"\n",
            false,
            None,
            Some("openrouter:anthropic/claude-sonnet-4"),
            no_env,
            &mut warnings,
        )
        .unwrap();
        assert_eq!(same_service.provider, "openrouter:anthropic/claude-opus-4");
        assert!(same_service.provider_note.contains("from your config file"));

        let diff_service = load_config_from_toml(
            "provider = \"openrouter:google/gemini-2.5-flash\"\n",
            false,
            None,
            Some("openrouter:anthropic/claude-sonnet-4"),
            no_env,
            &mut warnings,
        )
        .unwrap();
        assert_eq!(
            diff_service.provider,
            "openrouter:anthropic/claude-sonnet-4"
        );
        assert!(diff_service.provider_note.contains("on another service"));

        let local = load_config_from_toml(
            "provider = \"ollama:qwen3-vl:8b\"\n",
            false,
            None,
            None,
            no_env,
            &mut warnings,
        )
        .unwrap();
        assert_eq!(local.decider, "local");
        assert_eq!(local.stt, "off");
        assert_eq!(local.kept_local.len(), 2);
    }

    #[test]
    fn datadir_helpers_and_report_work() {
        assert!(is_timing_log_name("20261227-143055-a1b2c3.jsonl"));
        assert!(!is_timing_log_name("20261227-143055-A1B2C3.jsonl"));
        assert!(!is_timing_log_name("20261227-143055-a1b2c3.json"));
        assert_eq!(human_size(512), "512 B");
        assert_eq!(human_size(2048), "2 KB");
        assert_eq!(human_size(2 * 1024 * 1024), "2.0 MB");

        let dir = temp_dir("doctor");
        fs::write(
            dir.join(NOTES_FILE),
            r#"{"version":1,"apps":{"Mail":["hi"]}}"#,
        )
        .unwrap();
        let mut fake_sqlite = vec![0u8; 100];
        fake_sqlite[..16].copy_from_slice(SQLITE_MAGIC);
        fake_sqlite[16..18].copy_from_slice(&4096u16.to_be_bytes());
        fs::write(dir.join(TASKS_FILE), &fake_sqlite).unwrap();
        fs::create_dir_all(dir.join(CATALOG_DIR)).unwrap();
        fs::write(
            dir.join(CATALOG_DIR).join("openai.json"),
            r#"{"models":[]}"#,
        )
        .unwrap();
        fs::create_dir_all(dir.join(RUNS_DIR)).unwrap();
        fs::write(
            dir.join(RUNS_DIR).join("20261227-143055-00ff12.jsonl"),
            b"{}",
        )
        .unwrap();
        fs::write(dir.join(RUNS_DIR).join("ignore.txt"), b"x").unwrap();

        let found = stores(&dir);
        assert_eq!(found.len(), 4);
        assert!(found.iter().all(|s| s.problem.is_empty()));
        assert_eq!(found[2].holds, "1 saved model list(s)");
        assert_eq!(found[3].holds, "1 timing log(s)");

        let lines = report(&dir);
        assert!(lines[0].contains("writable"));
        assert!(lines.iter().any(|l| l.contains("app-notes.json")));

        // Broken JSON and bad SQLite header report clear problems.
        fs::write(dir.join(NOTES_FILE), "{bad").unwrap();
        fs::write(dir.join(TASKS_FILE), "not sqlite").unwrap();
        fs::write(dir.join(CATALOG_DIR).join("bad.json"), r#"{"nope":1}"#).unwrap();
        assert!(notes_problem(&dir.join(NOTES_FILE)).contains("not valid JSON"));
        assert!(tasks_problem(&dir.join(TASKS_FILE)).contains("not a database"));
        assert!(catalog_problem(&dir.join(CATALOG_DIR)).contains("has no model list"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn access_by_others_and_windows_security_state_machine() {
        let me = "S-1-5-21-1000";
        let other = "S-1-5-21-9999";

        assert_eq!(
            access_by_others(
                Some(me),
                Some(&[
                    Ace::new(ACCESS_ALLOWED, 0, 0x001f_01ff, me),
                    Ace::new(ACCESS_ALLOWED, 0, 0x001f_01ff, SID_SYSTEM),
                    Ace::new(ACCESS_ALLOWED, 0, 0x001f_01ff, SID_ADMINISTRATORS),
                    Ace::new(ACCESS_ALLOWED, 0, SYNCHRONIZE, other),
                ]),
                me,
            ),
            OtherAccess::None
        );
        assert_eq!(
            access_by_others(
                Some(me),
                Some(&[Ace::new(ACCESS_ALLOWED, 0, 0x0012_00a9, other)]),
                me
            ),
            OtherAccess::Read
        );
        assert_eq!(
            access_by_others(
                Some(me),
                Some(&[Ace::new(ACCESS_ALLOWED, 0, 0x0002, other)]),
                me
            ),
            OtherAccess::Write
        );
        // Null DACL and untrusted owner always count as Write.
        assert_eq!(access_by_others(Some(me), None, me), OtherAccess::Write);
        assert_eq!(
            access_by_others(Some(other), Some(&[]), me),
            OtherAccess::Write
        );
        // Unknown ACE type errs toward Write; deny entries are ignored.
        assert_eq!(
            access_by_others(Some(me), Some(&[Ace::new(9, 0, 0, other)]), me),
            OtherAccess::Write
        );
        assert_eq!(
            access_by_others(
                Some(me),
                Some(&[Ace::new(ACCESS_DENIED, 0, WRITE_RIGHTS, other)]),
                me
            ),
            OtherAccess::None
        );

        assert_eq!(
            private_sddl(me),
            "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;S-1-5-21-1000)"
        );

        struct MockSec {
            me: String,
            aces: RefCell<Vec<Ace>>,
            set_calls: RefCell<Vec<String>>,
        }
        impl WindowsSecurityOps for MockSec {
            fn current_user_sid(&self) -> io::Result<String> {
                Ok(self.me.clone())
            }
            fn read_security(
                &self,
                _path: &Path,
            ) -> io::Result<(Option<String>, Option<Vec<Ace>>)> {
                Ok((Some(self.me.clone()), Some(self.aces.borrow().clone())))
            }
            fn set_dacl(&self, _path: &Path, sddl: &str) -> io::Result<()> {
                self.set_calls.borrow_mut().push(sddl.to_string());
                self.aces.borrow_mut().clear();
                Ok(())
            }
        }

        let dir = temp_dir("priv");
        let sec = MockSec {
            me: me.to_string(),
            aces: RefCell::new(vec![Ace::new(ACCESS_ALLOWED, 0, 0x0012_00a9, other)]),
            set_calls: RefCell::new(Vec::new()),
        };
        let mut warnings = Vec::new();
        ensure_private_dir_windows_with_security(&dir, "data folder", &sec, &mut |w| {
            warnings.push(w.to_string())
        })
        .expect("read-only exposure tightened");
        assert_eq!(sec.set_calls.borrow().len(), 1);
        assert!(warnings.is_empty());

        sec.aces
            .borrow_mut()
            .push(Ace::new(ACCESS_ALLOWED, 0, WRITE_RIGHTS, other));
        let err = ensure_private_dir_windows_with_security(&dir, "data folder", &sec, &mut |w| {
            warnings.push(w.to_string())
        })
        .unwrap_err();
        assert!(matches!(err, PrivateDirError::NotPrivate { .. }));

        assert!(!check_unix_private_dir("d", 1000, 0o700, 1000).unwrap());
        assert!(check_unix_private_dir("d", 1000, 0o755, 1000).unwrap());
        assert!(check_unix_private_dir("d", 1000, 0o777, 1000).is_err());
        assert!(check_unix_private_dir("d", 0, 0o700, 1000).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn service_identity_handles_wrappers_and_routing_vendors() {
        assert_eq!(
            service_identity("openrouter:anthropic/claude-opus-4"),
            vec!["openrouter", "anthropic"]
        );
        assert_eq!(
            service_identity("typesafe:openrouter:google/gemini-2.5-flash"),
            vec!["jev", "openrouter", "google"]
        );
        assert_eq!(
            service_identity("structured:ollama:qwen3"),
            vec!["structured", "ollama"]
        );
        assert_eq!(service_identity("ollama:qwen3"), vec!["ollama"]);
    }
}
