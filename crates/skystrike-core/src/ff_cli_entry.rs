//! Clean-room pure-Rust port of Freefall's CLI entry points:
//! - `freefall/src/freefall/cli.py` (brain CLI: `run`, `doctor`, `models`,
//!   `replay`, `bench`, `serve`, `speech-model`, `mcp`, `update`, `notes`,
//!   plus exact no-abbreviation parsing, report wrapping, vendor/key checks,
//!   `serve_notes`, `interpreter_line`, replay/bench/models/notes formatting,
//!   and run preflight validation), and
//! - `freefall/app/Sources/freefall-client/main.swift` (headless native client
//!   CLI: `connect`, `act`, `ax`, `locate`, `read`, `hit`, `elements`,
//!   `overlay-demo`, `draw-shots`, `doctor`, `update`, `help`).
//!
//! Uses only `std`, `serde`, `thiserror`, and sibling `skystrike-core` types
//! (`AgentMode`, `ff_task_queue::MAX_ITEMS`). Zero external CLI, async runtime,
//! or HTTP crate dependencies.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt::{self, Write as _};
use std::net::IpAddr;
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ff_task_queue::MAX_ITEMS;
use crate::types::AgentMode;

// ------------------------------------------------------------------- constants

/// Package version reported by `--version`, `doctor`, and `run`.
pub const CLI_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Narrowest terminal width the report wrapper still formats for.
pub const REPORT_MIN_WIDTH: usize = 24;

/// Fallback column width when `COLUMNS` is unset or non-numeric.
pub const DEFAULT_REPORT_WIDTH: usize = 80;

/// Per-chunk timeout for `doctor --ping` requests (seconds).
pub const PING_TIMEOUT_SECS: f64 = 5.0;

/// Timeout for probing the default microphone format in `doctor` (seconds).
pub const MIC_QUERY_TIMEOUT_SECS: f64 = 5.0;

/// Grace period before hard-stopping a brain whose shutdown hangs (seconds).
pub const SHUTDOWN_GRACE_SECS: f64 = 5.0;

/// Default process exit code when a SIGTERM grace timeout fires.
pub const HARD_STOP_EXIT_CODE: i32 = 143;

/// Default exit code on Ctrl+C (`KeyboardInterrupt`).
pub const CTRL_C_EXIT_CODE: i32 = 130;

/// Default loopback host for `freefall serve`.
pub const DEFAULT_SERVE_HOST: &str = "127.0.0.1";

/// Default WebSocket port for `freefall serve`.
pub const DEFAULT_SERVE_PORT: u16 = 8765;

/// Default HTTP address for `freefall mcp --http`.
pub const DEFAULT_MCP_HTTP_ADDR: &str = "127.0.0.1:8766";

/// Default capture backend choice.
pub const DEFAULT_CAPTURE_BACKEND: &str = "auto";

/// Valid capture backend choices accepted by the brain CLI.
pub const CAPTURE_BACKENDS: &[&str] = &["auto", "sck", "mss"];

/// Valid catalog vendor choices accepted by `models --provider`.
pub const CATALOG_VENDORS: &[&str] = &["openrouter", "vercel"];

/// Valid `bench` targets.
pub const BENCH_TARGETS: &[&str] = &["capture", "live"];

/// Valid `speech-model` actions.
pub const SPEECH_MODEL_ACTIONS: &[&str] = &["install", "status", "remove"];

/// Valid on-device `speech-model` specs.
pub const SPEECH_MODEL_SPECS: &[&str] = &[
    "parakeet:v3",
    "canary:180m-flash",
    "whisper:small",
    "whisper:turbo",
];

/// Suffix appended when Ollama responds without the configured local model.
pub const OLLAMA_MODEL_NOT_LISTED: &str = " (configured model not listed)";

/// macOS bundle identifier for the desktop companion app.
pub const APP_ID: &str = "ai.freefall.app";

/// Env var set by the desktop app listing Keychain key env names it injected.
pub const APP_KEYS_ENV: &str = "FREEFALL_APP_KEYS";

/// Sample dry-run CLI command suggested by `all_good_line`.
pub const CLI_TRY: &str = r#"freefall run --text "open the Downloads folder""#;

/// Suggested local Whisper server launch command.
pub const LOCAL_STT_START: &str = "whisper-server --host 127.0.0.1 --port 8178 --inference-path /v1/audio/transcriptions -l auto -m <model.bin>";

/// Help text for `--stt-language`.
pub const STT_LANGUAGE_HELP: &str = "spoken language as an ISO 639-1 code (es, fr, de, pt-BR, ar, hi, zh, ja, ko, ru ...) \
     or auto (default): sent to speech-to-text and named in the planner prompt";

/// Default lightweight ping models per vendor.
pub const DEFAULT_PING_MODELS: &[(&str, &str)] = &[
    ("openai", "openai:gpt-6-luna"),
    ("anthropic", "anthropic:claude-haiku-5-5"),
    ("gemini", "gemini:gemini-3.1-flash-lite"),
    ("openrouter", "openrouter:google/gemini-3.1-flash-lite"),
    ("deepseek", "deepseek:deepseek-flash"),
];

/// Canonical API key environment variable name for each vendor.
pub const KEY_ENV_FOR: &[(&str, &str)] = &[
    ("openai", "OPENAI_API_KEY"),
    ("anthropic", "ANTHROPIC_API_KEY"),
    ("gemini", "GEMINI_API_KEY"),
    ("openrouter", "OPENROUTER_API_KEY"),
    ("deepseek", "DEEPSEEK_API_KEY"),
    ("vercel", "AI_GATEWAY_API_KEY"),
];

/// Mapping from desktop app provider display names to brain vendor IDs.
pub const APP_PROVIDERS: &[(&str, &str)] = &[
    ("openrouter", "openrouter"),
    ("openai", "openai"),
    ("anthropic", "anthropic"),
    ("gemini", "gemini"),
    ("deepseek", "deepseek"),
    ("vercel", "vercel"),
    ("vercel ai gateway", "vercel"),
    ("local", "ollama"),
    ("demo", "fake"),
];

/// Local OpenAI-compatible server names and start instructions.
pub const LOCAL_SERVERS: &[(&str, &str, &str)] = &[
    ("ollama", "Ollama", "ollama serve"),
    ("lmstudio", "LM Studio", "start the server in LM Studio"),
    ("vllm", "vLLM", "vllm serve <model>"),
];

/// Planner-owned speech-to-text specs used when the default STT has no key.
pub const PLANNER_STT: &[(&str, &str)] = &[
    ("deepseek", "deepseek:asr"),
    ("gemini", "gemini:gemini-3.5-flash-lite"),
];

/// macOS System Settings privacy panes for terminal permission fixes.
pub const PERM_PANES: &[(&str, &str, &str, &str)] = &[
    (
        "Screen Recording",
        "Privacy_ScreenCapture",
        "Screen & System Audio Recording",
        "Freefall cannot see the screen, so the model gets no frames.",
    ),
    (
        "Accessibility",
        "Privacy_Accessibility",
        "Accessibility",
        "Freefall cannot press buttons or type in live mode.",
    ),
    (
        "Input Monitoring",
        "Privacy_ListenEvent",
        "Input Monitoring",
        "Esc twice (the stop key) and stop-on-touch do not work.",
    ),
    (
        "Post events",
        "Privacy_Accessibility",
        "Accessibility",
        "live mode cannot post clicks or keys.",
    ),
];

/// Exact boolean flag names recognized by the headless native client CLI
/// (`app/Sources/freefall-client/main.swift`).
pub const CLIENT_FLAG_NAMES: &[&str] = &[
    "overlay",
    "drive-consent",
    "json",
    "no-capture",
    "help",
    "no-ax",
    "sheet",
    "in-app-frame",
    "full-display",
    "live",
    "speak",
    "rect",
];

/// Usage text for the headless native client CLI.
pub const CLIENT_USAGE: &str = "\
usage: freefall-client <command> [options]
  connect       stream to a brain and execute its commands
  act           run command lines locally, no brain
  ax            print an app's accessibility tree
  locate        print an element's center in frame pixels
  read          print an element's value
  elements      print the element table the client sends; act on it by id
  overlay-demo  show the overlay states (companion, bubble, pill, ink)
  draw-shots    render every drawing over FixtureApp offscreen (PNG files)
  doctor       check permissions and displays
  update       check, download, install or roll back an update";

/// Usage text for the brain CLI.
pub const BRAIN_CLI_USAGE: &str = "\
usage: freefall <command> [options]
  run           run the agent loop
  doctor        check permissions, keys and providers
  models        list a provider's public models (OpenRouter, Vercel AI Gateway); no key is sent
  replay        print a recorded run (JSONL) with its timing table
  bench         measure capture and provider latency, or Live mode vs the planner (bench live)
  serve         listen for v1 app sessions
  speech-model  on-device speech-to-text: download, check or remove the model
  mcp           expose local brain tools over stdio or HTTP
  update        check or download updates
  notes         per-app notes: instructions the model follows in one app only";

// ---------------------------------------------------------------------- errors

/// Errors returned by CLI argument parsing and preflight validation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CliError {
    /// Usage error or unknown subcommand.
    #[error("{0}")]
    Usage(String),

    /// A flag requiring an argument reached the end of `argv`.
    #[error("option {0} expects a value")]
    MissingValue(String),

    /// An unrecognized flag was supplied.
    #[error("unrecognized argument: {0}")]
    UnknownFlag(String),

    /// A shortened prefix of a known flag was rejected (`allow_abbrev = false`).
    #[error("ambiguous or abbreviated flag '{flag}' is not allowed; use '{expected}'")]
    AbbreviatedFlag { flag: String, expected: String },

    /// A flag or positional argument was not in the allowed choice list.
    #[error("invalid value '{value}' for {flag} (choose from: {choices})")]
    InvalidChoice {
        flag: String,
        value: String,
        choices: String,
    },

    /// A flag value failed to parse as its target type.
    #[error("invalid value '{value}' for {flag}: {reason}")]
    InvalidValue {
        flag: String,
        value: String,
        reason: String,
    },

    /// A required option or positional argument was omitted.
    #[error("{0}")]
    MissingRequired(String),

    /// Two mutually exclusive flags were passed together.
    #[error("{0}")]
    ConflictingFlags(String),

    /// `--key-env` did not have the form `VENDOR=ENV_NAME`.
    #[error("--key-env expects VENDOR=ENV_NAME, got '{0}'")]
    InvalidKeyEnv(String),

    /// Unknown `--mode` value.
    #[error("unknown mode '{0}' (dry-run|background|drive|guide)")]
    InvalidMode(String),

    /// A headless command refused `--mode drive`.
    #[error("{0}")]
    RefusedDriveMode(String),

    /// Configuration error reported while preparing a command.
    #[error("error: {0}")]
    Config(String),

    /// Local I/O or replay record error.
    #[error("{0}")]
    Io(String),
}

impl CliError {
    /// Returns the conventional CLI exit status for this error.
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::Io(_) => 1,
            _ => 2,
        }
    }
}

// ------------------------------------------------------------- report wrapping

/// Resolves the terminal width from `COLUMNS`, falling back to `80` and
/// clamping to at least [`REPORT_MIN_WIDTH`].
pub fn report_width() -> usize {
    report_width_from(env::var("COLUMNS").ok().as_deref())
}

/// Pure helper computing report width from an optional `COLUMNS` value.
pub fn report_width_from(columns_env: Option<&str>) -> usize {
    let parsed = columns_env
        .and_then(|raw| raw.trim().parse::<isize>().ok())
        .filter(|&n| n > 0)
        .map(|n| n as usize)
        .unwrap_or(DEFAULT_REPORT_WIDTH);
    parsed.max(REPORT_MIN_WIDTH)
}

/// Wraps `text` to `width` columns with `first` on the first line and `rest`
/// (or spaces matching `first`'s width) on continuation lines.
///
/// Mirrors Python's `cli.report_lines`: never breaks long words or splits on
/// hyphens, and drops the text to an indented new line if `first` alone would
/// exceed `width - 8`.
pub fn report_lines(text: &str, width: usize, first: &str, rest: Option<&str>) -> Vec<String> {
    let width = width.max(REPORT_MIN_WIDTH);
    let first_len = first.chars().count();
    if !first.trim().is_empty() && first_len > width.saturating_sub(8) {
        let indent = "    ";
        let mut out = vec![first.trim_end().to_string()];
        out.extend(wrap_words(text, width, indent, indent));
        return out;
    }
    let fallback_rest;
    let subsequent = match rest {
        Some(r) => r,
        None => {
            fallback_rest = " ".repeat(first_len);
            &fallback_rest
        }
    };
    let out = wrap_words(text, width, first, subsequent);
    if out.is_empty() {
        vec![first.to_string()]
    } else {
        out
    }
}

fn wrap_words(text: &str, width: usize, initial: &str, subsequent: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let initial_len = initial.chars().count();
    let subsequent_len = subsequent.chars().count();
    let mut current = String::new();
    let mut current_len = 0;

    for word in text.split_whitespace() {
        let word_len = word.chars().count();
        if current.is_empty() {
            current.reserve(initial.len() + word.len());
            current.push_str(initial);
            current.push_str(word);
            current_len = initial_len + word_len;
        } else if current_len + 1 + word_len <= width {
            current.push(' ');
            current.push_str(word);
            current_len += 1 + word_len;
        } else {
            lines.push(current);
            current = String::with_capacity(subsequent.len() + word.len());
            current.push_str(subsequent);
            current.push_str(word);
            current_len = subsequent_len + word_len;
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    lines
}

// ------------------------------------------------------ vendor & URL utilities

/// Splits a `vendor:rest` specification into lowercase vendor and remainder.
pub fn split_spec(spec: &str) -> (String, String) {
    let trimmed = spec.trim();
    match trimmed.split_once(':') {
        Some((vendor, rest)) => (vendor.trim().to_ascii_lowercase(), rest.trim().to_string()),
        None => (trimmed.to_ascii_lowercase(), String::new()),
    }
}

/// Parses a `VENDOR=ENV_NAME` string passed to `--key-env`.
pub fn parse_key_env(pair: &str) -> Result<(String, String), CliError> {
    let Some((vendor, env_name)) = pair.split_once('=') else {
        return Err(CliError::InvalidKeyEnv(pair.to_string()));
    };
    let vendor = vendor.trim().to_ascii_lowercase();
    let env_name = env_name.trim().to_string();
    if vendor.is_empty() || env_name.is_empty() {
        return Err(CliError::InvalidKeyEnv(pair.to_string()));
    }
    Ok((vendor, env_name))
}

/// Applies `--key-env` pairs into a vendor -> env var names map.
pub fn apply_key_envs(
    target: &mut BTreeMap<String, Vec<String>>,
    pairs: &[String],
) -> Result<(), CliError> {
    for pair in pairs {
        let (vendor, env_name) = parse_key_env(pair)?;
        let entry = target.entry(vendor).or_default();
        entry.retain(|existing| existing != &env_name);
        entry.insert(0, env_name);
    }
    Ok(())
}

/// Returns the vendor whose API key `spec` requires, or `None` when no key is needed.
pub fn key_vendor(spec: &str) -> Option<String> {
    let (vendor, rest) = split_spec(spec);
    if matches!(
        vendor.as_str(),
        "local"
            | "heuristic"
            | "none"
            | "fake"
            | "off"
            | "nemotron"
            | "ollama"
            | "lmstudio"
            | "vllm"
            | "openai-compatible"
            | "whisper-local"
            | "chatgpt"
            | "codex"
            | "parakeet"
            | "canary"
            | "whisper"
    ) {
        return None;
    }
    if vendor == "structured" {
        return key_vendor(&rest);
    }
    if matches!(vendor.as_str(), "jev" | "typesafe") && rest.starts_with("openrouter:") {
        return Some("openrouter".to_string());
    }
    let mapped = match vendor.as_str() {
        "openai-decisions" | "decisions" | "openai-responses" | "openai-realtime" | "realtime" => {
            "openai"
        }
        "jev" => "typesafe",
        "gemini-decision" | "google" | "gemini-live" | "gemini-duplex" | "gemini-computer-use" => {
            "gemini"
        }
        "claude" => "anthropic",
        "qwen" | "qwen-omni" => "dashscope",
        other => other,
    };
    Some(mapped.to_string())
}

/// Checks whether the vendor required by `spec` needs no key or has one available.
pub fn vendor_has_key<F>(spec: &str, has_key: F) -> bool
where
    F: Fn(&str) -> bool,
{
    match key_vendor(spec) {
        None => true,
        Some(vendor) => has_key(&vendor),
    }
}

/// Looks up the canonical key env var name for a vendor.
pub fn key_env_for(vendor: &str) -> Option<&'static str> {
    KEY_ENV_FOR
        .iter()
        .find(|(v, _)| *v == vendor)
        .map(|(_, env)| *env)
}

/// Maps a desktop app provider label to its brain vendor name.
pub fn app_provider_vendor(name: &str) -> Option<&'static str> {
    let trimmed = name.trim();
    APP_PROVIDERS
        .iter()
        .find(|(label, _)| label.eq_ignore_ascii_case(trimmed))
        .map(|(_, vendor)| *vendor)
}

/// Returns the Keychain service name, respecting `FREEFALL_KEYCHAIN_SERVICE`.
pub fn app_keychain_service(override_env: Option<&str>) -> String {
    override_env
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(APP_ID)
        .to_string()
}

/// Returns a friendly terminal application name from `TERM_PROGRAM`.
pub fn host_app_name(term_program: Option<&str>) -> String {
    match term_program.unwrap_or("") {
        "Apple_Terminal" => "Terminal".to_string(),
        "iTerm.app" => "iTerm".to_string(),
        "vscode" => "Visual Studio Code (or Cursor)".to_string(),
        "WezTerm" => "WezTerm".to_string(),
        "ghostty" => "Ghostty".to_string(),
        "WarpTerminal" => "Warp".to_string(),
        "" => "your terminal app".to_string(),
        other => other.to_string(),
    }
}

/// Extracts the bare hostname from a URL string, stripping scheme, userinfo,
/// port, path, query, and fragment.
fn extract_url_host(url: &str) -> Option<&str> {
    let trimmed = url.trim();
    let (_, after_scheme) = trimmed.split_once("://")?;
    let authority = after_scheme.split(['/', '?', '#']).next()?;
    let host_port = match authority.rsplit_once('@') {
        Some((_, hp)) => hp,
        None => authority,
    };
    if let Some(rest) = host_port.strip_prefix('[') {
        let end = rest.find(']')?;
        return Some(&rest[..end]);
    }
    let host = match host_port.rsplit_once(':') {
        Some((h, port)) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => h,
        _ => host_port,
    };
    if host.is_empty() { None } else { Some(host) }
}

/// Returns `true` if `url` targets a loopback address (`localhost`, `*.localhost`,
/// `127.0.0.0/8`, or `::1`).
pub fn is_loopback_url(url: &str) -> bool {
    let Some(host) = extract_url_host(url) else {
        return false;
    };
    if host.eq_ignore_ascii_case("localhost")
        || host == "::1"
        || (host.len() >= ".localhost".len()
            && host.as_bytes()[host.len() - ".localhost".len()..]
                .eq_ignore_ascii_case(b".localhost"))
    {
        return true;
    }
    host.parse::<IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

/// Strips userinfo, query parameters, and fragments from a URL so secrets
/// such as `?token=...` are never printed to the terminal.
pub fn safe_url(raw: &str) -> String {
    let trimmed = raw.trim();
    let Some((scheme, rest)) = trimmed.split_once("://") else {
        return trimmed
            .split(&['?', '#'][..])
            .next()
            .unwrap_or("")
            .to_string();
    };
    let without_frag = rest.split(&['?', '#'][..]).next().unwrap_or("");
    let (authority, path) = match without_frag.find('/') {
        Some(idx) => (&without_frag[..idx], &without_frag[idx..]),
        None => (without_frag, ""),
    };
    let clean_authority = match authority.rsplit_once('@') {
        Some((_, host_port)) => host_port,
        None => authority,
    };
    format!("{scheme}://{clean_authority}{path}")
}

/// Normalizes an Ollama model name with its default registry, namespace, and `:latest` tag.
pub fn ollama_model_name(model: &str) -> String {
    let trimmed = model.trim();
    let stripped =
        if trimmed.len() >= 8 && trimmed.as_bytes()[..8].eq_ignore_ascii_case(b"https://") {
            &trimmed[8..]
        } else if trimmed.len() >= 7 && trimmed.as_bytes()[..7].eq_ignore_ascii_case(b"http://") {
            &trimmed[7..]
        } else {
            trimmed
        };
    let mut it = stripped.rsplitn(3, '/');
    let p_last = it.next().unwrap_or("");
    let p_mid = it.next();
    let p_first = it.next();

    let (registry, namespace, name) = match (p_first, p_mid) {
        (Some(r), Some(ns)) => (r, ns, p_last),
        (None, Some(ns)) => ("registry.ollama.ai", ns, p_last),
        (None, None) => ("registry.ollama.ai", "library", p_last),
        (Some(_), None) => unreachable!(),
    };
    let needs_tag = !name.contains(':');
    let mut out = String::with_capacity(
        registry.len() + 1 + namespace.len() + 1 + name.len() + if needs_tag { 7 } else { 0 },
    );
    out.push_str(registry);
    out.push('/');
    out.push_str(namespace);
    out.push('/');
    out.push_str(name);
    if needs_tag {
        out.push_str(":latest");
    }
    out.make_ascii_lowercase();
    out
}

/// Summarizes a `/models` response from a local OpenAI-compatible server.
pub fn local_server_status(
    status_code: u16,
    url: &str,
    model_ids: Option<&[String]>,
    payload_valid: bool,
    ollama_model: &str,
) -> String {
    if status_code != 200 {
        return format!("HTTP {status_code} ({url})");
    }
    if !payload_valid {
        return format!("unexpected response ({url})");
    }
    let Some(ids) = model_ids else {
        return format!("reachable at {url} (0 models)");
    };
    let count = ids.iter().filter(|id| !id.trim().is_empty()).count();
    let mut status = format!("reachable at {url} ({count} models)");
    if !ollama_model.is_empty() && !ids.is_empty() {
        let wanted = ollama_model_name(ollama_model);
        let found = ids.iter().any(|id| ollama_model_name(id) == wanted);
        if !found {
            status.push_str(OLLAMA_MODEL_NOT_LISTED);
        }
    }
    status
}

/// Returns the set of local servers that answered with at least one model.
pub fn local_servers_up(servers: &[(String, String)]) -> BTreeSet<String> {
    servers
        .iter()
        .filter(|(_, status)| status.starts_with("reachable") && !status.ends_with("(0 models)"))
        .map(|(vendor, _)| vendor.clone())
        .collect()
}

/// Computes the list of provider specs to ping in `doctor --ping`.
pub fn ping_specs<F, A>(selected_provider: &str, adapter_for: A, has_key: F) -> Vec<String>
where
    F: Fn(&str) -> bool,
    A: Fn(&str) -> Option<&'static str>,
{
    let (selected, _) = split_spec(selected_provider);
    let selected_adapter = adapter_for(&selected);
    let mut specs = Vec::new();
    for &(vendor, default_model) in DEFAULT_PING_MODELS {
        if has_key(vendor) {
            let vendor_adapter = adapter_for(vendor);
            if selected_adapter.is_some() && selected_adapter == vendor_adapter {
                specs.push(selected_provider.to_string());
            } else {
                specs.push(default_model.to_string());
            }
        }
    }
    // Vercel AI Gateway has no default model: ping only the one the user selected.
    if selected == "vercel" && has_key("vercel") {
        specs.push(selected_provider.to_string());
    }
    specs
}

// ------------------------------------------------------------ doctor & checks

/// One permission row emitted by `doctor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionRow {
    pub name: String,
    pub status: String,
    pub detail: String,
}

impl PermissionRow {
    pub fn new(
        name: impl Into<String>,
        status: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            status: status.into(),
            detail: detail.into(),
        }
    }
}

/// Provider selection and Keychain presence reported by the desktop app.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppSelection {
    pub provider: Option<String>,
    pub key_saved: Option<bool>,
}

/// Lightweight configuration snapshot used by doctor, run preflight, and serve notes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CliConfigSnapshot {
    pub provider: String,
    pub decider: String,
    pub stt: String,
    pub stt_language: Option<String>,
    pub pointer: Option<String>,
    pub app_notes: bool,
    pub dry_run: bool,
    pub kept_local: Vec<String>,
    pub key_envs: BTreeMap<String, Vec<String>>,
    pub base_urls: BTreeMap<String, String>,
}

impl Default for CliConfigSnapshot {
    fn default() -> Self {
        let mut key_envs = BTreeMap::new();
        for &(vendor, env_name) in KEY_ENV_FOR {
            key_envs.insert(vendor.to_string(), vec![env_name.to_string()]);
        }
        Self {
            provider: "openrouter:anthropic/claude-haiku-5.5".to_string(),
            decider: "local".to_string(),
            stt: "off".to_string(),
            stt_language: None,
            pointer: None,
            app_notes: true,
            dry_run: true,
            kept_local: Vec::new(),
            key_envs,
            base_urls: BTreeMap::new(),
        }
    }
}

/// Returns `(pane_id, default_label, effect)` for a macOS permission label.
pub fn perm_pane_info(label: &str) -> Option<(&'static str, &'static str, &'static str)> {
    PERM_PANES
        .iter()
        .find(|(name, _, _, _)| *name == label)
        .map(|(_, pane, pane_label, effect)| (*pane, *pane_label, *effect))
}

/// Plain-language report of the selected model and desktop app key status.
/// Never includes secret key values.
pub fn selected_key_report<F>(
    cfg: &CliConfigSnapshot,
    selection: &AppSelection,
    key_source: F,
) -> Vec<String>
where
    F: Fn(&str) -> Option<String>,
{
    let mut lines = Vec::new();
    match key_vendor(&cfg.provider) {
        None => lines.push(format!("Selected model: {} (needs no key)", cfg.provider)),
        Some(vendor) => {
            let env_label = cfg
                .key_envs
                .get(&vendor)
                .filter(|v| !v.is_empty())
                .map(|v| v.join(" or "))
                .unwrap_or_else(|| format!("a {vendor} key"));
            match key_source(&vendor) {
                Some(src) => lines.push(format!(
                    "Selected model: {}. Its key {} is available here (from ${src}).",
                    cfg.provider, env_label
                )),
                None => lines.push(format!(
                    "Selected model: {}. FAIL: its key {} is NOT set in this terminal, \
                     so every request to a brain started here fails.",
                    cfg.provider, env_label
                )),
            }
        }
    }
    if let Some(app_provider) = &selection.provider {
        let account = app_provider_vendor(app_provider).and_then(key_env_for);
        match (account, selection.key_saved) {
            (None, _) => lines.push(format!(
                "Freefall.app uses {app_provider}, which needs no key."
            )),
            (Some(acct), Some(true)) => lines.push(format!(
                "Freefall.app uses {app_provider}. Its key {acct} is saved in the Keychain and goes \
                 only to the brain the app starts. A brain you start here reads this terminal instead."
            )),
            (Some(acct), Some(false)) => lines.push(format!(
                "FAIL: Freefall.app uses {app_provider}, but no {acct} is saved in the app yet, so every \
                 request in the app fails. Paste it in Freefall > Settings > Models."
            )),
            (Some(acct), None) => lines.push(format!(
                "Freefall.app uses {app_provider}; could not check the Keychain for {acct}."
            )),
        }
    }
    lines
}

/// Returns the "All good" line shown when `doctor` finds zero fixes.
pub fn all_good_line(has_app: bool, terminal_ready: bool) -> String {
    if !has_app {
        return format!("All good. Try a safe dry run: {CLI_TRY}");
    }
    if terminal_ready {
        format!(
            "All good. Try a request in Freefall.app: hold the talk shortcut, or click its menu bar icon and type. From this terminal: {CLI_TRY}"
        )
    } else {
        "All good. Try a request in Freefall.app: hold the talk shortcut, or click its menu bar icon and type."
            .to_string()
    }
}

/// Produces actionable fixes for missing terminal permissions.
pub fn terminal_permission_fixes(
    perms: &[PermissionRow],
    host_app: &str,
    device_control_page: Option<&str>,
) -> Vec<String> {
    let mut fixes = Vec::new();
    for row in perms {
        if row.name == "Screen capture" && row.status == "MISSING" {
            fixes.push(
                "Windows screen capture needs mss. Reinstall Freefall's dependencies in this Python environment."
                    .to_string(),
            );
            continue;
        }
        if row.name == "Microphone" {
            if row.status == "DENIED" {
                fixes.push(format!(
                    "Microphone is blocked for {host_app}. Only needed for --voice. Turn it on in \
                     System Settings > Privacy & Security > Microphone, then restart the app."
                ));
            }
            continue;
        }
        if row.status == "ok" {
            continue;
        }
        let Some((pane, default_label, effect)) = perm_pane_info(&row.name) else {
            continue;
        };
        let label = if default_label == "Accessibility" {
            device_control_page.unwrap_or(default_label)
        } else {
            default_label
        };
        fixes.push(format!(
            "{} is off, so {effect} Open System Settings > Privacy & Security > {label}, turn on \
             {host_app}, then quit and reopen it. Shortcut: \
             open 'x-apple.systempreferences:com.apple.preference.security?{pane}'",
            row.name
        ));
    }
    fixes
}

/// Produces plain-word fixes for everything `doctor` checked. Empty means healthy.
#[allow(clippy::too_many_arguments)]
pub fn doctor_fixes(
    perms: &[PermissionRow],
    key_vendors: &BTreeSet<String>,
    local_up: &BTreeSet<String>,
    cfg: &CliConfigSnapshot,
    host_app: &str,
    selection: &AppSelection,
    app_installed: bool,
    is_windows: bool,
    device_control_page: Option<&str>,
) -> Vec<String> {
    let mut fixes = if app_installed {
        Vec::new()
    } else {
        terminal_permission_fixes(perms, host_app, device_control_page)
    };
    let (vendor, _) = split_spec(&cfg.provider);
    let usable = !key_vendors.is_empty() || !local_up.is_empty();
    let configured_has_key = vendor_has_key(&cfg.provider, |v| key_vendors.contains(v));

    if !usable && is_windows {
        fixes.push(
            "No model is reachable. Set $env:OPENROUTER_API_KEY in PowerShell or start Ollama. \
             For an offline demo run freefall run --provider fake:demo --text hi"
                .to_string(),
        );
    } else if !usable {
        fixes.push(
            "No model is reachable: no API key in the environment and no local server running. Pick one: \
             export OPENROUTER_API_KEY=... (one key, many models), start Ollama (ollama serve), or \
             use your ChatGPT plan: install the Codex CLI, run codex login, then --provider chatgpt:. \
             Using the app instead? Paste the key in Freefall.app > Settings > Models; the app hands it \
             only to the brain it starts, not to this terminal. To try it with no model at all: \
             freefall run --provider fake:demo --text hi"
                .to_string(),
        );
    } else if !configured_has_key {
        let kv = key_vendor(&cfg.provider).unwrap_or_else(|| vendor.clone());
        let env_label = key_env_for(&kv)
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("the {kv} key"));
        let alt = DEFAULT_PING_MODELS
            .iter()
            .find(|(v, _)| key_vendors.contains(*v))
            .map(|(_, m)| *m);
        let hint = alt
            .map(|m| format!(", or use a model you have a key for: --provider {m}"))
            .unwrap_or_default();
        let mut fix = format!(
            "The configured model {} needs {env_label}, which is not set. Set {env_label} in your environment{hint}.",
            cfg.provider
        );
        if let Some(app_name) = &selection.provider
            && app_provider_vendor(app_name) != Some(kv.as_str())
        {
            fix.push_str(
                " This is only for a brain you start in this terminal: Freefall.app uses ",
            );
            fix.push_str(app_name);
            fix.push('.');
        }
        fixes.push(fix);
    } else if let Some(&(_, display_name, start_cmd)) =
        LOCAL_SERVERS.iter().find(|(v, _, _)| *v == vendor)
        && !local_up.contains(&vendor)
    {
        let where_str = cfg
            .base_urls
            .get(&vendor)
            .map(|u| format!(" at {u}"))
            .unwrap_or_default();
        let alt = LOCAL_SERVERS
            .iter()
            .find(|(v, _, _)| local_up.contains(*v))
            .map(|(v, _, _)| format!("--provider {v}:<model>"))
            .or_else(|| {
                DEFAULT_PING_MODELS
                    .iter()
                    .find(|(v, _)| key_vendors.contains(*v))
                    .map(|(_, m)| format!("--provider {m}"))
            });
        let hint = alt
            .map(|a| format!(", or use a model that is ready: {a}"))
            .unwrap_or_default();
        fixes.push(format!(
            "The configured model {} runs on {display_name}, which is not serving any model{where_str}. \
             Start it ({start_cmd}) and load a model{hint}.",
            cfg.provider
        ));
    }

    if let Some(app_name) = &selection.provider
        && let Some(app_account) = app_provider_vendor(app_name).and_then(key_env_for)
        && selection.key_saved == Some(false)
    {
        fixes.push(format!(
            "Freefall.app uses {app_name}, which needs {app_account}, but none is saved in the app, so \
             every request in the app fails. Paste the key in Freefall > Settings > Models, or pick \
             Local there to use Ollama on this Mac with no key."
        ));
    }
    fixes
}

/// Non-fatal informational notes emitted by `doctor`.
pub fn doctor_notes(cfg: &CliConfigSnapshot, decider_has_key: bool) -> Vec<String> {
    let mut notes = Vec::new();
    if let Some(vendor) = key_vendor(&cfg.decider)
        && !decider_has_key
    {
        let env_name = cfg
            .key_envs
            .get(&vendor)
            .and_then(|v| v.first())
            .map(String::as_str)
            .or_else(|| key_env_for(&vendor))
            .unwrap_or("OPENAI_API_KEY");
        notes.push(format!(
            "The safety checker {} has no key, so Freefall uses the offline 'local' checker. \
             That works; set {env_name} for a smarter one.",
            cfg.decider
        ));
    }
    notes
}

/// Formats `(status_line, optional_fix)` for the pointer lane check.
pub fn pointer_status_line(
    pointer_spec: Option<&str>,
    resolved_url: Option<&str>,
    probe_ok: Option<&str>,
    error_msg: Option<&str>,
) -> (String, Option<String>) {
    let spec = pointer_spec.unwrap_or("").trim();
    if spec.is_empty() || spec.eq_ignore_ascii_case("off") || spec.eq_ignore_ascii_case("none") {
        return (
            "off (optional: FREEFALL_POINTER=dexter and FREEFALL_DEXTER_URL=ws://host:port/ws)"
                .to_string(),
            None,
        );
    }
    let Some(url) = resolved_url else {
        let exc = error_msg.unwrap_or("invalid pointer URL");
        return (
            format!("MISCONFIGURED: {exc}"),
            Some(format!("The pointer lane is on but {exc}.")),
        );
    };
    let Some(status) = probe_ok else {
        let exc = error_msg.unwrap_or("unreachable");
        return (
            format!("NOT REACHABLE: {exc}"),
            Some(format!(
                "The pointer lane is on but no dexter-server answers at {url}. Start one (on a Mac: \
                 dexter-server serve --host 127.0.0.1 --port 8770 --device mlx), fix FREEFALL_DEXTER_URL, \
                 or unset FREEFALL_POINTER."
            )),
        );
    };
    let mut line = format!("{url} ok, {status}");
    if url.starts_with("ws://") && !is_loopback_url(url) {
        line.push_str(
            " (WARNING: ws:// to another host sends app frames unencrypted; use wss:// or an SSH tunnel)",
        );
    }
    line.push_str(". Frames flow only from a client with a target app.");
    (line, None)
}

/// Formats `(status_line, optional_fix)` for the speech-to-text check.
#[allow(clippy::too_many_arguments)]
pub fn voice_status_line(
    stt_spec: &str,
    language_label: Option<&str>,
    is_on_device: bool,
    on_device_problem: Option<&str>,
    base_url: Option<&str>,
    url_error: Option<&str>,
    key_missing: bool,
    local_probe_status: Option<&str>,
    this_computer: &str,
) -> (String, Option<String>) {
    let (vendor, _) = split_spec(stt_spec);
    let lang = match language_label {
        Some(name) if !name.is_empty() => format!(", language {name}"),
        _ => ", language auto".to_string(),
    };
    if vendor == "fake" {
        return (
            format!("{stt_spec} (scripted, no audio is sent anywhere){lang}"),
            None,
        );
    }
    if vendor == "off" {
        return (
            "off (your model runs on this computer; pick a speech model here with --stt parakeet:v3 \
             or Settings > Voice, or set stt to choose a hosted one)"
                .to_string(),
            None,
        );
    }
    if is_on_device {
        let status = if on_device_problem.is_none() {
            "ready"
        } else {
            "not ready"
        };
        return (
            format!("{stt_spec}, audio stays on this device: {status}{lang}"),
            on_device_problem.map(ToString::to_string),
        );
    }
    if vendor != "whisper-local" {
        if let Some(err) = url_error {
            let env = format!(
                "FREEFALL_{}_BASE_URL",
                vendor.to_ascii_uppercase().replace('-', "_")
            );
            return (
                format!("{stt_spec}, MISCONFIGURED: {err}{lang}"),
                Some(format!(
                    "The speech-to-text URL for {vendor} is not usable ({err}). Fix {env} or the \
                     base_urls entry: no user name or password in the URL; put the key in its key variable instead."
                )),
            );
        }
        let where_str = match base_url {
            Some(u) if !u.is_empty() => format!("sent to {}", safe_url(u)),
            _ => format!("sent to {vendor}"),
        };
        let suffix = if key_missing { " (key missing)" } else { "" };
        let line = format!("{stt_spec}, audio is {where_str}{lang}{suffix}");
        let fix = if key_missing {
            let key = key_vendor(stt_spec).unwrap_or(vendor);
            let env_label = key_env_for(&key)
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("a {key} key"));
            Some(format!(
                "Voice uses {stt_spec}, which needs {env_label}. Set it, or keep \
                 the voice on {this_computer} with a local Whisper server: --stt whisper-local \
                 (README: Voice that stays on your Mac)."
            ))
        } else {
            None
        };
        return (line, fix);
    }
    let status = local_probe_status.unwrap_or("no answer");
    let base = base_url.map(safe_url).unwrap_or_default();
    let line = format!("{stt_spec}, audio stays on {this_computer}: {status}{lang}");
    if status.starts_with("answers") {
        (line, None)
    } else if status.starts_with("REFUSED") {
        (
            line,
            Some(format!(
                "The local speech-to-text URL is not on {this_computer} ({base}). Set \
                 FREEFALL_WHISPER_LOCAL_BASE_URL=http://127.0.0.1:8178/v1."
            )),
        )
    } else {
        (
            line,
            Some(format!(
                "Voice is set to stay on {this_computer}, but no local Whisper server answers at {base}. \
                 Start one (README: Voice that stays on your Mac): {LOCAL_STT_START}"
            )),
        )
    }
}

/// Sign-in state categories reported by `codex login status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CodexLoginState {
    Chatgpt,
    ApiKey,
    SignedOut,
    Unknown,
}

impl CodexLoginState {
    pub fn description(self) -> &'static str {
        match self {
            Self::Chatgpt => "signed in with ChatGPT",
            Self::ApiKey => "signed in with an API key (not a ChatGPT plan)",
            Self::SignedOut => "not signed in",
            Self::Unknown => "sign-in state unknown",
        }
    }
}

/// Formats `(status_line, optional_fix)` for the ChatGPT plan / Codex CLI check.
pub fn chatgpt_plan_status_line(
    provider: &str,
    codex_path: Option<&str>,
    ownership_unavailable: bool,
    login_state: Option<CodexLoginState>,
    install_hint: &str,
    sign_in_hint: &str,
) -> (String, Option<String>) {
    let selected = matches!(split_spec(provider).0.as_str(), "chatgpt" | "codex");
    let Some(path) = codex_path else {
        if ownership_unavailable {
            return (
                "Codex CLI lookup skipped (file ownership checks unavailable on this platform)"
                    .to_string(),
                if selected {
                    Some(
                        "Freefall cannot verify Codex CLI file ownership. Choose another provider."
                            .to_string(),
                    )
                } else {
                    None
                },
            );
        }
        return (
            "Codex CLI not found (optional: lets Freefall use your ChatGPT plan, provider chatgpt:)"
                .to_string(),
            if selected {
                Some(install_hint.to_string())
            } else {
                None
            },
        );
    };
    let state = login_state.unwrap_or(CodexLoginState::Unknown);
    let words = state.description();
    let suffix = if selected {
        "; selected"
    } else {
        "; use it with --provider chatgpt:"
    };
    let line = format!("Codex CLI at {path}, {words}{suffix}");
    let fix = if selected && matches!(state, CodexLoginState::SignedOut | CodexLoginState::Unknown)
    {
        Some(format!(
            "The ChatGPT plan is selected but the Codex CLI is {words}. {sign_in_hint}"
        ))
    } else {
        None
    };
    (line, fix)
}

/// Formats a display row for `doctor`.
#[allow(clippy::too_many_arguments)]
pub fn format_display_row(
    display_id: u32,
    is_main: bool,
    x: f64,
    y: f64,
    width: f64,
    height: f64,
    scale: f64,
    is_windows: bool,
) -> String {
    let main = if is_main { " main" } else { "" };
    let unit = if is_windows { "px" } else { "pt" };
    format!(
        "  id {display_id}{main}: origin ({x:.0},{y:.0}) {width:.0}x{height:.0} {unit} @{scale}x"
    )
}

// --------------------------------------------------- run preflight & outcomes

/// Filters out blank task strings passed to `--text`.
pub fn task_texts(texts: &[String]) -> Vec<String> {
    texts
        .iter()
        .filter(|t| !t.trim().is_empty())
        .cloned()
        .collect()
}

/// Summary of a single executed task in `freefall run`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunResultSummary {
    pub status: String,
    pub turns: u32,
    pub commands: u32,
    pub summary: String,
    pub error: Option<String>,
}

/// Formats a [`RunResultSummary`] identically to `cli._print_result`.
pub fn format_run_result(result: &RunResultSummary) -> String {
    if result.status == "unverified" {
        let why = result.error.as_deref().unwrap_or("");
        format!(
            "result: unverified after {} turn(s), {} command(s); model claimed: {}\n  why: {why}",
            result.turns, result.commands, result.summary
        )
    } else {
        let mut line = format!(
            "result: {} after {} turn(s), {} command(s)",
            result.status, result.turns, result.commands
        );
        if !result.summary.is_empty() {
            line.push_str(": ");
            line.push_str(&result.summary);
        }
        if let Some(err) = &result.error
            && !err.is_empty()
        {
            line.push_str(" [");
            line.push_str(err);
            line.push(']');
        }
        line
    }
}

/// Computes the exit code for `freefall run`.
pub fn compute_run_exit_code(results: &[RunResultSummary], live: bool, all_ran: bool) -> i32 {
    let is_ok = |status: &str| {
        matches!(status, "done" | "asked" | "max_turns") || (!live && status == "unverified")
    };
    if results.len() > 1 {
        if all_ran && results.iter().all(|r| is_ok(&r.status)) {
            0
        } else {
            1
        }
    } else if let Some(last) = results.last() {
        if is_ok(&last.status) { 0 } else { 1 }
    } else {
        1
    }
}

/// Validates `freefall run` arguments before opening capture or prompting for live consent.
pub fn validate_run_preflight(
    args: &RunArgs,
    cfg: &CliConfigSnapshot,
    is_windows: bool,
    on_device_stt_problem: Option<&str>,
) -> Result<(), (i32, String)> {
    if let Some(path) = &args.voice_file
        && path.trim().is_empty()
    {
        return Err((
            2,
            "error: --voice-file requires a nonblank WAV path".to_string(),
        ));
    }
    if (args.voice || args.voice_file.is_some())
        && let Some(why) = on_device_stt_problem
    {
        return Err((2, format!("error: {why}")));
    }
    if args.live {
        if split_spec(&cfg.provider).0 == "fake" {
            return Err((
                2,
                format!(
                    "refusing --live: {} is a scripted model that does not look at the screen, \
                     so it runs in dry-run only. Pick a real model for --live.",
                    cfg.provider
                ),
            ));
        }
        if is_windows && args.no_tap {
            return Err((
                2,
                "Windows live input requires the Esc and user-input hooks. Remove --no-tap."
                    .to_string(),
            ));
        }
    }
    let texts = task_texts(&args.text);
    if !args.voice && args.voice_file.is_none() && texts.is_empty() {
        return Err((
            2,
            "nothing to do: pass --text or --voice/--voice-file".to_string(),
        ));
    }
    if texts.len() > MAX_ITEMS {
        return Err((
            2,
            format!("a task list has at most {MAX_ITEMS} tasks; nothing was run"),
        ));
    }
    Ok(())
}

/// Checks interactive live-mode confirmation input (`"live"`).
pub fn confirm_live_answer(answer: &str) -> Result<(), &'static str> {
    if answer.trim() == "live" {
        Ok(())
    } else {
        Err("aborted")
    }
}

/// Indirection cell mirroring Python's `_Current` wrapper so an input monitor
/// always targets the active task's brain during a multi-task list.
#[derive(Debug, Clone)]
pub struct CurrentBrainRef<T> {
    active: T,
}

impl<T> CurrentBrainRef<T> {
    pub fn new(active: T) -> Self {
        Self { active }
    }

    pub fn current(&self) -> &T {
        &self.active
    }

    pub fn current_mut(&mut self) -> &mut T {
        &mut self.active
    }

    pub fn replace(&mut self, next: T) -> T {
        std::mem::replace(&mut self.active, next)
    }
}

/// User-input interruption event forwarded from the input monitor.
#[derive(Debug, Clone, PartialEq)]
pub struct UserInputEvent {
    pub kind: String,
    pub keycode: Option<u32>,
    pub monotonic_secs: f64,
}

impl UserInputEvent {
    pub fn interrupt_reason(&self) -> String {
        format!("user {}", self.kind)
    }
}

// --------------------------------------------------- serve notes & interpreter

/// Runtime environment facts inspected by [`serve_notes`].
#[derive(Debug, Clone, Default)]
pub struct ServeContext {
    pub from_app_keys: Option<String>,
    pub provider_spec_problem: Option<String>,
    pub is_windows: bool,
    pub is_macos: bool,
    pub local_stt_loopback_url: Option<String>,
    pub local_stt_error: Option<String>,
    pub stt_language_name: Option<String>,
    pub this_computer: String,
}

/// Adjusts `cfg` for an unattended `freefall serve` brain and returns plain-word startup notes.
pub fn serve_notes<H, S>(
    cfg: &mut CliConfigSnapshot,
    ctx: &ServeContext,
    has_key: H,
    key_source: S,
) -> Vec<String>
where
    H: Fn(&str) -> bool,
    S: Fn(&str) -> Option<String>,
{
    let mut notes = cfg.kept_local.clone();

    if !vendor_has_key(&cfg.decider, &has_key) {
        notes.push(format!(
            "safety checker {} has no key, using the offline 'local' checker",
            cfg.decider
        ));
        cfg.decider = "local".to_string();
    }

    let own_stt = key_vendor(&cfg.provider).and_then(|kv| {
        PLANNER_STT
            .iter()
            .find(|(v, _)| *v == kv)
            .map(|(_, stt)| *stt)
    });
    if let Some(stt_spec) = own_stt
        && !vendor_has_key(&cfg.stt, &has_key)
        && vendor_has_key(&cfg.provider, &has_key)
    {
        notes.push(format!(
            "speech-to-text {} has no key, using {stt_spec}",
            cfg.stt
        ));
        cfg.stt = stt_spec.to_string();
    }

    if !vendor_has_key(&cfg.stt, &has_key) {
        notes.push(format!(
            "speech-to-text {} has no key, so push to talk is off until you pick a speech model \
             on this computer or give it its key",
            cfg.stt
        ));
        cfg.stt = "off".to_string();
    }

    let kv = key_vendor(&cfg.provider);
    if let Some(problem) = &ctx.provider_spec_problem {
        notes.push(format!(
            "{problem}: every request will fail until you name one, then restart this brain"
        ));
    } else if !vendor_has_key(&cfg.provider, &has_key) {
        let env_label = kv
            .as_deref()
            .and_then(key_env_for)
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("a {} key", kv.as_deref().unwrap_or("provider")));
        if ctx.from_app_keys.is_some() {
            notes.push(format!(
                "model {} needs {env_label}, which is not saved in Freefall.app: tasks will fail \
                 until you paste it in Settings > Models or pick another model",
                cfg.provider
            ));
        } else if ctx.is_windows {
            notes.push(format!(
                "model {} needs {env_label}, which is not set. Tasks will fail until you add \
                 {env_label} to your user environment variables and restart both the brain and Freefall, \
                 or pick another model.",
                cfg.provider
            ));
        } else {
            let mut note = format!(
                "model {} needs {env_label}, which is not set: tasks will fail until you export \
                 {env_label}=... before starting this brain, or pick another model.",
                cfg.provider
            );
            if ctx.is_macos {
                note.push_str(" Keys saved in Freefall.app reach only the brain the app starts");
            }
            notes.push(note);
        }
    } else if let Some(vendor) = kv
        && let Some(src) = key_source(&vendor)
    {
        let is_supplied = ctx
            .from_app_keys
            .as_deref()
            .unwrap_or("")
            .split(',')
            .any(|s| !s.is_empty() && s == src.as_str());
        let origin = if is_supplied {
            "from Freefall.app (Keychain)"
        } else {
            "from this environment"
        };
        notes.push(format!("model {} uses {src}, {origin}", cfg.provider));
    }

    if split_spec(&cfg.stt).0 == "whisper-local" {
        let this_computer = if ctx.this_computer.is_empty() {
            "this computer"
        } else {
            &ctx.this_computer
        };
        if let Some(err) = &ctx.local_stt_error {
            notes.push(format!("speech-to-text {} is refused: {err}", cfg.stt));
        } else if let Some(url) = &ctx.local_stt_loopback_url {
            notes.push(format!(
                "speech-to-text {} at {}: audio stays on {this_computer}",
                cfg.stt,
                safe_url(url)
            ));
        }
    }

    if let Some(code) = &cfg.stt_language
        && !code.is_empty()
    {
        let label = ctx.stt_language_name.as_deref().unwrap_or(code.as_str());
        notes.push(format!("spoken language: {label} ({code})"));
    }

    notes
}

/// Formats the startup line naming the runtime executable and bundle origin.
pub fn interpreter_line(
    executable: &str,
    prefix: &str,
    base_prefix: &str,
    has_manifest: bool,
    has_appimage_layout: bool,
    runtime_version: &str,
) -> String {
    let p = Path::new(prefix);
    let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let parent_name = p
        .parent()
        .and_then(|d| d.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("");
    let origin = if name == "python" && parent_name == "brain" {
        if has_manifest {
            "bundled in Freefall.app".to_string()
        } else {
            "bundled".to_string()
        }
    } else if prefix != base_prefix {
        format!("venv {prefix}")
    } else if name == "python" && has_appimage_layout {
        "bundled in Freefall AppImage".to_string()
    } else {
        "not bundled".to_string()
    };
    format!("brain python: {executable} (Python {runtime_version}, {origin})")
}

/// Formats the listening banner printed once `serve` binds its socket.
pub fn format_listening_line(bind_addr: &str, provider: &str, decider: &str) -> String {
    format!(
        "brain listening on ws://{bind_addr}/v1/session (provider={provider} decider={decider})"
    )
}

/// Formats the port-already-in-use diagnostic for `freefall serve`.
pub fn format_port_in_use_error(port: u16, is_windows: bool) -> String {
    let check = if is_windows {
        format!("netstat -ano | findstr :{port}")
    } else {
        format!("lsof -i :{port}")
    };
    format!(
        "error: port {port} is in use by another program (another brain, or an app such as \
         Docker Desktop; check with: {check}). Start the brain with --port {} \
         and point the client at the same port.",
        port.saturating_add(1)
    )
}

// --------------------------------------------------------------------- replay

/// Structured event formatted by `freefall replay`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ReplayEvent {
    Session {
        provider: Option<String>,
        decider: Option<String>,
        live: bool,
    },
    Turn {
        t: f64,
        turn: u32,
        frame_seq: u64,
    },
    TurnDone {
        text: Option<String>,
    },
    TimingRow {
        row: String,
    },
    RunDone {
        t: f64,
        status: String,
        summary: String,
    },
}

/// Formats a replay event list into printable stdout lines, separating timing rows.
pub fn format_replay_output(
    path_display: &str,
    events: &[ReplayEvent],
    timing_header: &str,
    incomplete_tail: bool,
) -> (Vec<String>, i32) {
    let mut lines = Vec::with_capacity(events.len() + 1);
    lines.push(format!("replay {path_display}"));
    let mut timing_rows = Vec::new();
    for event in events {
        match event {
            ReplayEvent::Session {
                provider,
                decider,
                live,
            } => lines.push(format!(
                "session: provider={} decider={} live={live}",
                provider.as_deref().unwrap_or("None"),
                decider.as_deref().unwrap_or("None")
            )),
            ReplayEvent::Turn { t, turn, frame_seq } => {
                lines.push(format!("[{t:7.3}] turn {turn} frame #{frame_seq}"))
            }
            ReplayEvent::TurnDone { text } => {
                if let Some(body) = text {
                    for line in body.lines().filter(|l| !l.trim().is_empty()) {
                        lines.push(format!("           | {line}"));
                    }
                }
            }
            ReplayEvent::TimingRow { row } => timing_rows.push(row.as_str()),
            ReplayEvent::RunDone { t, status, summary } => {
                lines.push(format!("[{t:7.3}] {status}: {summary}"))
            }
        }
    }
    if !timing_rows.is_empty() {
        lines.reserve(timing_rows.len() + 2);
        lines.push(String::new());
        lines.push(timing_header.to_string());
        for row in timing_rows {
            lines.push(row.to_string());
        }
    }
    (lines, if incomplete_tail { 1 } else { 0 })
}

// ---------------------------------------------------------------------- bench

/// Computes the upper-middle median matching Python's `sorted(xs)[len(xs) // 2]`.
pub fn median_f64(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    let mid = sorted.len() / 2;
    let (_, median, _) = sorted.select_nth_unstable_by(mid, f64::total_cmp);
    Some(*median)
}

/// Computes the upper-middle median for byte sizes.
pub fn median_usize(values: &[usize]) -> Option<usize> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    let mid = sorted.len() / 2;
    let (_, median, _) = sorted.select_nth_unstable(mid);
    Some(*median)
}

/// Summary statistics for `freefall bench capture`.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchCaptureSummary {
    pub backend: String,
    pub width: u32,
    pub height: u32,
    pub jpeg_quality: u8,
    pub grab_median_ms: f64,
    pub encode_median_ms: f64,
    pub size_median_bytes: usize,
}

/// Formats the single-line summary printed by `freefall bench capture`.
pub fn format_bench_capture_summary(s: &BenchCaptureSummary) -> String {
    format!(
        "capture {}: {}x{}, grab median {:.1} ms, jpeg q{} median {:.1} ms, {} KB",
        s.backend,
        s.width,
        s.height,
        s.grab_median_ms,
        s.jpeg_quality,
        s.encode_median_ms,
        s.size_median_bytes / 1024
    )
}

// --------------------------------------------------------------------- models

/// Single public model catalog entry for `freefall models`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogModelEntry {
    pub id: String,
    pub vision: bool,
    pub tools: bool,
    pub tested: bool,
}

/// Snapshot of a vendor's public model catalog.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogSnapshot {
    pub vendor: String,
    pub date: String,
    pub source: String,
    pub models: Vec<CatalogModelEntry>,
}

/// Filters catalog models by required capabilities.
pub fn filter_catalog_models(
    snapshot: &CatalogSnapshot,
    vision: bool,
    tools: bool,
) -> Vec<&CatalogModelEntry> {
    snapshot
        .models
        .iter()
        .filter(|m| (!vision || m.vision) && (!tools || m.tools))
        .collect()
}

/// Formats the human-readable output of `freefall models`.
pub fn format_models_text(
    snapshot: &CatalogSnapshot,
    filtered: &[&CatalogModelEntry],
    vision: bool,
    tools: bool,
) -> Vec<String> {
    let wants = match (vision, tools) {
        (true, true) => " that take images and call tools",
        (true, false) => " that take images",
        (false, true) => " that call tools",
        (false, false) => "",
    };
    let mut lines = Vec::with_capacity(filtered.len() + 2);
    lines.push(format!(
        "{} models{wants}: {} of {} (catalog from {}, {})",
        snapshot.vendor,
        filtered.len(),
        snapshot.models.len(),
        snapshot.date,
        snapshot.source
    ));
    for m in filtered {
        let caps_str = match (m.vision, m.tools) {
            (true, true) => "images,tools",
            (true, false) => "images",
            (false, true) => "tools",
            (false, false) => "-",
        };
        let mark = if m.tested {
            "  tested with Freefall"
        } else {
            ""
        };
        let label = format!("{}:{}", snapshot.vendor, m.id);
        lines.push(format!("  {label:<58} {caps_str:<13}{mark}"));
    }
    if !vision || !tools {
        lines.push(format!(
            "Freefall needs both: freefall models --provider {} --vision --tools",
            snapshot.vendor
        ));
    }
    lines
}

// ---------------------------------------------------------------------- notes

/// Subcommands of `freefall notes`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum NotesCommand {
    List,
    Add { app: String, text: String },
    Remove { app: String },
    Clear,
}

/// JSON envelope returned by `freefall notes --json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NotesJsonResponse {
    pub ok: bool,
    pub error: Option<String>,
    pub app: Option<String>,
    pub apps: BTreeMap<String, Vec<String>>,
    pub enabled: bool,
}

impl NotesJsonResponse {
    /// Serializes as strict ASCII-only JSON (escaping non-ASCII chars as `\uXXXX`),
    /// matching Python's `json.dumps(out, ensure_ascii=True)`.
    pub fn to_ascii_json(&self) -> String {
        let mut out = String::with_capacity(64 + self.apps.len() * 32);
        out.push_str("{\"ok\":");
        out.push_str(if self.ok { "true" } else { "false" });
        out.push_str(",\"error\":");
        push_json_opt_str(&mut out, self.error.as_deref());
        out.push_str(",\"app\":");
        push_json_opt_str(&mut out, self.app.as_deref());
        out.push_str(",\"apps\":{");
        for (idx, (app, lines)) in self.apps.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            push_ascii_json_str(&mut out, app);
            out.push_str(":[");
            for (j, line) in lines.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                push_ascii_json_str(&mut out, line);
            }
            out.push(']');
        }
        out.push_str("},\"enabled\":");
        out.push_str(if self.enabled { "true" } else { "false" });
        out.push('}');
        out
    }
}

fn push_json_opt_str(out: &mut String, value: Option<&str>) {
    match value {
        Some(s) => push_ascii_json_str(out, s),
        None => out.push_str("null"),
    }
}

fn push_ascii_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if c.is_ascii() => out.push(c),
            c => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
        }
    }
    out.push('"');
}

// --------------------------------------------------------------- speech-model

/// Action for `freefall speech-model`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SpeechModelAction {
    Install,
    Status,
    Remove,
}

/// Formats `freefall speech-model status` output lines.
pub fn format_speech_status_lines(
    python_supported: bool,
    runtime_available: bool,
    installed_specs: &BTreeSet<String>,
) -> Vec<String> {
    if !python_supported {
        return vec!["unavailable".to_string()];
    }
    let mut lines = Vec::with_capacity(SPEECH_MODEL_SPECS.len() + usize::from(!runtime_available));
    if !runtime_available {
        lines.push("needs-runtime".to_string());
    }
    for &spec in SPEECH_MODEL_SPECS {
        let state = if runtime_available && installed_specs.contains(spec) {
            "ready"
        } else {
            "missing"
        };
        lines.push(format!("{spec} {state}"));
    }
    lines
}

/// Monotonic integer-percent progress formatter matching `cmd_speech_model`.
#[derive(Debug, Clone)]
pub struct ProgressReporter {
    last_percent: i32,
}

impl Default for ProgressReporter {
    fn default() -> Self {
        Self::new()
    }
}

impl ProgressReporter {
    pub fn new() -> Self {
        Self { last_percent: -1 }
    }

    /// Emits `Some("progress 0.42")` whenever `floor(p * 100)` advances.
    pub fn update(&mut self, fraction: f64) -> Option<String> {
        let clamped = fraction.clamp(0.0, 1.0);
        let pct = (clamped * 100.0) as i32;
        if pct > self.last_percent {
            self.last_percent = pct;
            Some(format!("progress {clamped:.2}"))
        } else {
            None
        }
    }
}

// --------------------------------------------------------- brain CLI parser

/// Shared options accepted by `run`, `doctor`, and `bench`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommonArgs {
    pub config: Option<String>,
    pub key_env: Vec<String>,
    pub display: Option<i32>,
    pub exclude_app: Vec<String>,
    pub capture_backend: String,
}

impl Default for CommonArgs {
    fn default() -> Self {
        Self {
            config: None,
            key_env: Vec::new(),
            display: None,
            exclude_app: Vec::new(),
            capture_backend: DEFAULT_CAPTURE_BACKEND.to_string(),
        }
    }
}

/// Arguments for `freefall run`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunArgs {
    pub common: CommonArgs,
    pub provider: Option<String>,
    pub decider: Option<String>,
    pub text: Vec<String>,
    pub voice: bool,
    pub voice_file: Option<String>,
    pub stt: Option<String>,
    pub stt_language: Option<String>,
    pub dry_run: bool,
    pub live: bool,
    pub yes_live: bool,
    pub max_turns: Option<u32>,
    pub fps: Option<f64>,
    pub runs_dir: Option<String>,
    pub no_tap: bool,
    pub no_confirm: bool,
    pub quiet: bool,
}

impl Default for RunArgs {
    fn default() -> Self {
        Self {
            common: CommonArgs::default(),
            provider: None,
            decider: None,
            text: Vec::new(),
            voice: false,
            voice_file: None,
            stt: None,
            stt_language: None,
            dry_run: true,
            live: false,
            yes_live: false,
            max_turns: None,
            fps: None,
            runs_dir: None,
            no_tap: false,
            no_confirm: false,
            quiet: false,
        }
    }
}

/// Arguments for `freefall doctor`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoctorArgs {
    pub common: CommonArgs,
    pub ping: bool,
    pub ping_spec: Vec<String>,
    pub stt: Option<String>,
    pub stt_language: Option<String>,
}

/// Arguments for `freefall models`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelsArgs {
    pub config: Option<String>,
    pub catalog_vendor: String,
    pub vision: bool,
    pub tools: bool,
    pub json: bool,
    pub refresh: bool,
}

/// Arguments for `freefall replay`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayArgs {
    pub run: Option<String>,
}

/// Arguments for `freefall bench`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchArgs {
    pub common: CommonArgs,
    pub target: String,
    pub n: u32,
    pub provider: Option<String>,
    pub provider_n: u32,
    pub runs: u32,
    pub modes: String,
    pub clients: String,
    pub live_provider: String,
    pub planner: String,
    pub decider: Option<String>,
    pub stt: Option<String>,
    pub freefall: Option<String>,
    pub fixture: Option<String>,
    pub wav: Option<String>,
    pub timeout: f64,
    pub pause: f64,
    pub out_dir: Option<String>,
    pub json: Option<String>,
}

impl Default for BenchArgs {
    fn default() -> Self {
        Self {
            common: CommonArgs::default(),
            target: "capture".to_string(),
            n: 10,
            provider: None,
            provider_n: 3,
            runs: 10,
            modes: "live,planner".to_string(),
            clients: "headless".to_string(),
            live_provider: "gemini-live:gemini-live-1".to_string(),
            planner: "gemini-computer-use:gemini-3.5-flash-lite".to_string(),
            decider: None,
            stt: None,
            freefall: None,
            fixture: None,
            wav: None,
            timeout: 40.0,
            pause: 2.0,
            out_dir: None,
            json: None,
        }
    }
}

/// Arguments for `freefall serve`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServeArgs {
    pub host: String,
    pub allow_remote: bool,
    pub port: i64,
    pub provider: Option<String>,
    pub decider: Option<String>,
    pub stt: Option<String>,
    pub config: Option<String>,
    pub app_provider: Option<String>,
    pub stt_language: Option<String>,
    pub runs_dir: Option<String>,
    pub pointer: Option<String>,
    pub only_named_hosted: bool,
}

impl Default for ServeArgs {
    fn default() -> Self {
        Self {
            host: DEFAULT_SERVE_HOST.to_string(),
            allow_remote: false,
            port: i64::from(DEFAULT_SERVE_PORT),
            provider: None,
            decider: None,
            stt: None,
            config: None,
            app_provider: None,
            stt_language: None,
            runs_dir: None,
            pointer: None,
            only_named_hosted: false,
        }
    }
}

impl ServeArgs {
    /// Validates `port` is inside `0..=65535` (matching `cmd_serve`).
    pub fn validated_port(&self) -> Result<u16, String> {
        u16::try_from(self.port)
            .map_err(|_| format!("error: port must be 0-65535, got {}", self.port))
    }
}

/// Arguments for `freefall speech-model`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechModelArgs {
    pub action: SpeechModelAction,
    pub model: String,
}

/// Arguments for `freefall mcp`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpArgs {
    pub http: Option<String>,
}

/// Arguments for `freefall update` (pass-through subcommand args).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateArgs {
    pub action: Option<String>,
    pub rest: Vec<String>,
}

/// Arguments for `freefall notes`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NotesArgs {
    pub config: Option<String>,
    pub json: bool,
    pub command: NotesCommand,
}

/// Parsed brain CLI invocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BrainCliCommand {
    Version,
    Help,
    Run(RunArgs),
    Doctor(DoctorArgs),
    Models(ModelsArgs),
    Replay(ReplayArgs),
    Bench(BenchArgs),
    Serve(ServeArgs),
    SpeechModel(SpeechModelArgs),
    Mcp(McpArgs),
    Update(UpdateArgs),
    Notes(NotesArgs),
}

struct Cursor {
    iter: std::vec::IntoIter<String>,
}

impl Cursor {
    fn new<I, S>(argv: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let args: Vec<String> = argv.into_iter().map(Into::into).collect();
        Self {
            iter: args.into_iter(),
        }
    }

    fn next(&mut self) -> Option<String> {
        self.iter.next()
    }

    fn collect_rest(&mut self) -> Vec<String> {
        self.iter.by_ref().collect()
    }

    fn take_value(&mut self, flag: &str, inline: Option<&str>) -> Result<String, CliError> {
        match inline {
            Some(v) => Ok(v.to_string()),
            None => self
                .next()
                .ok_or_else(|| CliError::MissingValue(flag.to_string())),
        }
    }
}

fn split_flag(token: &str) -> (&str, Option<&str>) {
    match token.split_once('=') {
        Some((name, val)) => (name, Some(val)),
        None => (token, None),
    }
}

fn reject_abbreviation(flag: &str, known: &[&str]) -> CliError {
    if flag.starts_with("--")
        && let Some(full) = known.iter().find(|k| k.starts_with(flag) && **k != flag)
    {
        return CliError::AbbreviatedFlag {
            flag: flag.to_string(),
            expected: (*full).to_string(),
        };
    }
    CliError::UnknownFlag(flag.to_string())
}

fn parse_i32(flag: &str, raw: &str) -> Result<i32, CliError> {
    raw.parse::<i32>().map_err(|e| CliError::InvalidValue {
        flag: flag.to_string(),
        value: raw.to_string(),
        reason: e.to_string(),
    })
}

fn parse_i64(flag: &str, raw: &str) -> Result<i64, CliError> {
    raw.parse::<i64>().map_err(|e| CliError::InvalidValue {
        flag: flag.to_string(),
        value: raw.to_string(),
        reason: e.to_string(),
    })
}

fn parse_u32(flag: &str, raw: &str) -> Result<u32, CliError> {
    raw.parse::<u32>().map_err(|e| CliError::InvalidValue {
        flag: flag.to_string(),
        value: raw.to_string(),
        reason: e.to_string(),
    })
}

fn parse_f64(flag: &str, raw: &str) -> Result<f64, CliError> {
    raw.parse::<f64>().map_err(|e| CliError::InvalidValue {
        flag: flag.to_string(),
        value: raw.to_string(),
        reason: e.to_string(),
    })
}

fn parse_choice(flag: &str, value: &str, choices: &[&str]) -> Result<String, CliError> {
    if choices.contains(&value) {
        Ok(value.to_string())
    } else {
        Err(CliError::InvalidChoice {
            flag: flag.to_string(),
            value: value.to_string(),
            choices: choices.join(", "),
        })
    }
}

fn parse_common_flag(
    flag: &str,
    inline: Option<&str>,
    cur: &mut Cursor,
    common: &mut CommonArgs,
) -> Result<bool, CliError> {
    match flag {
        "--config" => {
            common.config = Some(cur.take_value(flag, inline)?);
            Ok(true)
        }
        "--key-env" => {
            common.key_env.push(cur.take_value(flag, inline)?);
            Ok(true)
        }
        "--display" => {
            let v = cur.take_value(flag, inline)?;
            common.display = Some(parse_i32(flag, &v)?);
            Ok(true)
        }
        "--exclude-app" => {
            common.exclude_app.push(cur.take_value(flag, inline)?);
            Ok(true)
        }
        "--capture-backend" => {
            let v = cur.take_value(flag, inline)?;
            common.capture_backend = parse_choice(flag, &v, CAPTURE_BACKENDS)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Parses `freefall` brain CLI arguments (excluding `argv[0]`) with strict
/// exact-flag matching (no abbreviations, matching `_ExactArgs` in `cli.py`).
pub fn parse_brain_cli<I, S>(argv: I) -> Result<BrainCliCommand, CliError>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut cur = Cursor::new(argv);
    let Some(first) = cur.next() else {
        return Err(CliError::Usage(BRAIN_CLI_USAGE.to_string()));
    };
    match first.as_str() {
        "--version" => Ok(BrainCliCommand::Version),
        "-h" | "--help" | "help" => Ok(BrainCliCommand::Help),
        "run" => parse_run_args(&mut cur).map(BrainCliCommand::Run),
        "doctor" => parse_doctor_args(&mut cur).map(BrainCliCommand::Doctor),
        "models" => parse_models_args(&mut cur).map(BrainCliCommand::Models),
        "replay" => parse_replay_args(&mut cur).map(BrainCliCommand::Replay),
        "bench" => parse_bench_args(&mut cur).map(BrainCliCommand::Bench),
        "serve" => parse_serve_args(&mut cur).map(BrainCliCommand::Serve),
        "speech-model" => parse_speech_model_args(&mut cur).map(BrainCliCommand::SpeechModel),
        "mcp" => parse_mcp_args(&mut cur).map(BrainCliCommand::Mcp),
        "update" => parse_update_args(&mut cur).map(BrainCliCommand::Update),
        "notes" => parse_notes_args(&mut cur).map(BrainCliCommand::Notes),
        other => Err(CliError::InvalidChoice {
            flag: "command".to_string(),
            value: other.to_string(),
            choices: "run, doctor, models, replay, bench, serve, speech-model, mcp, update, notes"
                .to_string(),
        }),
    }
}

fn parse_run_args(cur: &mut Cursor) -> Result<RunArgs, CliError> {
    const KNOWN: &[&str] = &[
        "--config",
        "--key-env",
        "--display",
        "--exclude-app",
        "--capture-backend",
        "--provider",
        "--decider",
        "--text",
        "--voice",
        "--voice-file",
        "--stt",
        "--stt-language",
        "--dry-run",
        "--live",
        "--yes-live",
        "--max-turns",
        "--fps",
        "--runs-dir",
        "--no-tap",
        "--no-confirm",
        "--quiet",
    ];
    let mut out = RunArgs::default();
    let mut saw_dry_run = false;
    while let Some(tok) = cur.next() {
        let (flag, inline) = split_flag(&tok);
        if parse_common_flag(flag, inline, cur, &mut out.common)? {
            continue;
        }
        match flag {
            "--provider" => out.provider = Some(cur.take_value(flag, inline)?),
            "--decider" => out.decider = Some(cur.take_value(flag, inline)?),
            "--text" => out.text.push(cur.take_value(flag, inline)?),
            "--voice" => out.voice = true,
            "--voice-file" => out.voice_file = Some(cur.take_value(flag, inline)?),
            "--stt" => out.stt = Some(cur.take_value(flag, inline)?),
            "--stt-language" => out.stt_language = Some(cur.take_value(flag, inline)?),
            "--dry-run" => {
                if out.live {
                    return Err(CliError::ConflictingFlags(
                        "--dry-run cannot be combined with --live".to_string(),
                    ));
                }
                saw_dry_run = true;
                out.dry_run = true;
            }
            "--live" => {
                if saw_dry_run {
                    return Err(CliError::ConflictingFlags(
                        "--live cannot be combined with --dry-run".to_string(),
                    ));
                }
                out.live = true;
                out.dry_run = false;
            }
            "--yes-live" => out.yes_live = true,
            "--max-turns" => {
                let v = cur.take_value(flag, inline)?;
                out.max_turns = Some(parse_u32(flag, &v)?);
            }
            "--fps" => {
                let v = cur.take_value(flag, inline)?;
                out.fps = Some(parse_f64(flag, &v)?);
            }
            "--runs-dir" => out.runs_dir = Some(cur.take_value(flag, inline)?),
            "--no-tap" => out.no_tap = true,
            "--no-confirm" => out.no_confirm = true,
            "--quiet" => out.quiet = true,
            other => return Err(reject_abbreviation(other, KNOWN)),
        }
    }
    Ok(out)
}

fn parse_doctor_args(cur: &mut Cursor) -> Result<DoctorArgs, CliError> {
    const KNOWN: &[&str] = &[
        "--config",
        "--key-env",
        "--display",
        "--exclude-app",
        "--capture-backend",
        "--ping",
        "--ping-spec",
        "--stt",
        "--stt-language",
    ];
    let mut out = DoctorArgs::default();
    while let Some(tok) = cur.next() {
        let (flag, inline) = split_flag(&tok);
        if parse_common_flag(flag, inline, cur, &mut out.common)? {
            continue;
        }
        match flag {
            "--ping" => out.ping = true,
            "--ping-spec" => out.ping_spec.push(cur.take_value(flag, inline)?),
            "--stt" => out.stt = Some(cur.take_value(flag, inline)?),
            "--stt-language" => out.stt_language = Some(cur.take_value(flag, inline)?),
            other => return Err(reject_abbreviation(other, KNOWN)),
        }
    }
    Ok(out)
}

fn parse_models_args(cur: &mut Cursor) -> Result<ModelsArgs, CliError> {
    const KNOWN: &[&str] = &[
        "--config",
        "--provider",
        "--vision",
        "--tools",
        "--json",
        "--refresh",
    ];
    let mut config = None;
    let mut vendor = None;
    let mut vision = false;
    let mut tools = false;
    let mut json = false;
    let mut refresh = false;
    while let Some(tok) = cur.next() {
        let (flag, inline) = split_flag(&tok);
        match flag {
            "--config" => config = Some(cur.take_value(flag, inline)?),
            "--provider" => {
                let v = cur.take_value(flag, inline)?;
                vendor = Some(parse_choice(flag, &v, CATALOG_VENDORS)?);
            }
            "--vision" => vision = true,
            "--tools" => tools = true,
            "--json" => json = true,
            "--refresh" => refresh = true,
            other => return Err(reject_abbreviation(other, KNOWN)),
        }
    }
    let catalog_vendor = vendor.ok_or_else(|| {
        CliError::MissingRequired(
            "the following arguments are required: --provider (openrouter, vercel)".to_string(),
        )
    })?;
    Ok(ModelsArgs {
        config,
        catalog_vendor,
        vision,
        tools,
        json,
        refresh,
    })
}

fn parse_replay_args(cur: &mut Cursor) -> Result<ReplayArgs, CliError> {
    let mut run = None;
    while let Some(tok) = cur.next() {
        if tok.starts_with('-') {
            return Err(CliError::UnknownFlag(tok));
        }
        if run.is_some() {
            return Err(CliError::Usage(format!("unexpected argument: {tok}")));
        }
        run = Some(tok);
    }
    Ok(ReplayArgs { run })
}

fn parse_bench_args(cur: &mut Cursor) -> Result<BenchArgs, CliError> {
    const KNOWN: &[&str] = &[
        "--config",
        "--key-env",
        "--display",
        "--exclude-app",
        "--capture-backend",
        "-n",
        "--provider",
        "--provider-n",
        "--runs",
        "--modes",
        "--clients",
        "--live-provider",
        "--planner",
        "--decider",
        "--stt",
        "--freefall",
        "--fixture",
        "--wav",
        "--timeout",
        "--pause",
        "--out-dir",
        "--json",
    ];
    let mut out = BenchArgs::default();
    let mut saw_target = false;
    while let Some(tok) = cur.next() {
        if !tok.starts_with('-') {
            if saw_target {
                return Err(CliError::Usage(format!("unexpected argument: {tok}")));
            }
            out.target = parse_choice("target", &tok, BENCH_TARGETS)?;
            saw_target = true;
            continue;
        }
        let (flag, inline) = split_flag(&tok);
        if parse_common_flag(flag, inline, cur, &mut out.common)? {
            continue;
        }
        match flag {
            "-n" => {
                let v = cur.take_value(flag, inline)?;
                out.n = parse_u32(flag, &v)?;
            }
            "--provider" => out.provider = Some(cur.take_value(flag, inline)?),
            "--provider-n" => {
                let v = cur.take_value(flag, inline)?;
                out.provider_n = parse_u32(flag, &v)?;
            }
            "--runs" => {
                let v = cur.take_value(flag, inline)?;
                out.runs = parse_u32(flag, &v)?;
            }
            "--modes" => out.modes = cur.take_value(flag, inline)?,
            "--clients" => out.clients = cur.take_value(flag, inline)?,
            "--live-provider" => out.live_provider = cur.take_value(flag, inline)?,
            "--planner" => out.planner = cur.take_value(flag, inline)?,
            "--decider" => out.decider = Some(cur.take_value(flag, inline)?),
            "--stt" => out.stt = Some(cur.take_value(flag, inline)?),
            "--freefall" => out.freefall = Some(cur.take_value(flag, inline)?),
            "--fixture" => out.fixture = Some(cur.take_value(flag, inline)?),
            "--wav" => out.wav = Some(cur.take_value(flag, inline)?),
            "--timeout" => {
                let v = cur.take_value(flag, inline)?;
                out.timeout = parse_f64(flag, &v)?;
            }
            "--pause" => {
                let v = cur.take_value(flag, inline)?;
                out.pause = parse_f64(flag, &v)?;
            }
            "--out-dir" => out.out_dir = Some(cur.take_value(flag, inline)?),
            "--json" => out.json = Some(cur.take_value(flag, inline)?),
            other => return Err(reject_abbreviation(other, KNOWN)),
        }
    }
    Ok(out)
}

fn parse_serve_args(cur: &mut Cursor) -> Result<ServeArgs, CliError> {
    const KNOWN: &[&str] = &[
        "--host",
        "--allow-remote",
        "--port",
        "--provider",
        "--decider",
        "--stt",
        "--config",
        "--app-provider",
        "--stt-language",
        "--runs-dir",
        "--pointer",
        "--only-named-hosted",
    ];
    let mut out = ServeArgs::default();
    while let Some(tok) = cur.next() {
        let (flag, inline) = split_flag(&tok);
        match flag {
            "--host" => out.host = cur.take_value(flag, inline)?,
            "--allow-remote" => out.allow_remote = true,
            "--port" => {
                let v = cur.take_value(flag, inline)?;
                out.port = parse_i64(flag, &v)?;
            }
            "--provider" => out.provider = Some(cur.take_value(flag, inline)?),
            "--decider" => out.decider = Some(cur.take_value(flag, inline)?),
            "--stt" => out.stt = Some(cur.take_value(flag, inline)?),
            "--config" => out.config = Some(cur.take_value(flag, inline)?),
            "--app-provider" => out.app_provider = Some(cur.take_value(flag, inline)?),
            "--stt-language" => out.stt_language = Some(cur.take_value(flag, inline)?),
            "--runs-dir" => out.runs_dir = Some(cur.take_value(flag, inline)?),
            "--pointer" => out.pointer = Some(cur.take_value(flag, inline)?),
            "--only-named-hosted" => out.only_named_hosted = true,
            other => return Err(reject_abbreviation(other, KNOWN)),
        }
    }
    Ok(out)
}

fn parse_speech_model_args(cur: &mut Cursor) -> Result<SpeechModelArgs, CliError> {
    let raw_action = cur.next().ok_or_else(|| {
        CliError::MissingRequired("speech-model requires install, status, or remove".to_string())
    })?;
    let action = match raw_action.as_str() {
        "install" => SpeechModelAction::Install,
        "status" => SpeechModelAction::Status,
        "remove" => SpeechModelAction::Remove,
        other => {
            return Err(CliError::InvalidChoice {
                flag: "action".to_string(),
                value: other.to_string(),
                choices: SPEECH_MODEL_ACTIONS.join(", "),
            });
        }
    };
    let model = match cur.next() {
        Some(m) => parse_choice("model", &m, SPEECH_MODEL_SPECS)?,
        None => "parakeet:v3".to_string(),
    };
    if let Some(extra) = cur.next() {
        return Err(CliError::Usage(format!("unexpected argument: {extra}")));
    }
    Ok(SpeechModelArgs { action, model })
}

fn parse_mcp_args(cur: &mut Cursor) -> Result<McpArgs, CliError> {
    let mut out = McpArgs::default();
    while let Some(tok) = cur.next() {
        let (flag, inline) = split_flag(&tok);
        match flag {
            "--http" => out.http = Some(cur.take_value(flag, inline)?),
            other => return Err(reject_abbreviation(other, &["--http"])),
        }
    }
    Ok(out)
}

fn parse_update_args(cur: &mut Cursor) -> Result<UpdateArgs, CliError> {
    let action = cur.next();
    let rest = cur.collect_rest();
    Ok(UpdateArgs { action, rest })
}

fn parse_notes_args(cur: &mut Cursor) -> Result<NotesArgs, CliError> {
    const KNOWN: &[&str] = &["--config", "--json"];
    let mut config = None;
    let mut json = false;
    let mut positional = Vec::new();
    while let Some(tok) = cur.next() {
        if tok.starts_with("--") {
            let (flag, inline) = split_flag(&tok);
            match flag {
                "--config" => config = Some(cur.take_value(flag, inline)?),
                "--json" => json = true,
                other => return Err(reject_abbreviation(other, KNOWN)),
            }
        } else {
            positional.push(tok);
        }
    }
    let command = match positional.first().map(String::as_str) {
        None | Some("list") => {
            if positional.len() > 1 {
                return Err(CliError::Usage(format!(
                    "unexpected argument: {}",
                    positional[1]
                )));
            }
            NotesCommand::List
        }
        Some("add") => {
            if positional.len() < 3 {
                return Err(CliError::MissingRequired(
                    "notes add requires <app> <text>".to_string(),
                ));
            }
            if positional.len() > 3 {
                return Err(CliError::Usage(format!(
                    "unexpected argument: {}",
                    positional[3]
                )));
            }
            NotesCommand::Add {
                app: std::mem::take(&mut positional[1]),
                text: std::mem::take(&mut positional[2]),
            }
        }
        Some("remove") => {
            if positional.len() < 2 {
                return Err(CliError::MissingRequired(
                    "notes remove requires <app>".to_string(),
                ));
            }
            if positional.len() > 2 {
                return Err(CliError::Usage(format!(
                    "unexpected argument: {}",
                    positional[2]
                )));
            }
            NotesCommand::Remove {
                app: std::mem::take(&mut positional[1]),
            }
        }
        Some("clear") => {
            if positional.len() > 1 {
                return Err(CliError::Usage(format!(
                    "unexpected argument: {}",
                    positional[1]
                )));
            }
            NotesCommand::Clear
        }
        Some(other) => {
            return Err(CliError::InvalidChoice {
                flag: "notes_cmd".to_string(),
                value: other.to_string(),
                choices: "list, add, remove, clear".to_string(),
            });
        }
    };
    Ok(NotesArgs {
        config,
        json,
        command,
    })
}

// -------------------------------------------------- headless client CLI parser

/// Parses a mode string matching `InputMode(rawValue:)` in `main.swift`.
pub fn parse_agent_mode(raw: &str) -> Result<AgentMode, CliError> {
    match raw {
        "dry-run" => Ok(AgentMode::DryRun),
        "background" => Ok(AgentMode::Background),
        "drive" => Ok(AgentMode::Drive),
        "guide" => Ok(AgentMode::Guide),
        other => Err(CliError::InvalidMode(other.to_string())),
    }
}

/// Parsed raw arguments matching `struct Args` in `app/Sources/freefall-client/main.swift`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientArgs {
    pub positional: Vec<String>,
    pub options: BTreeMap<String, String>,
    pub flags: BTreeSet<String>,
}

impl ClientArgs {
    /// Parses command-line arguments after the subcommand name.
    pub fn parse<I, S>(argv: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut iter = argv.into_iter().map(Into::<String>::into);
        let mut out = Self::default();
        while let Some(a) = iter.next() {
            if let Some(key) = a.strip_prefix("--") {
                if let Some((k, v)) = key.split_once('=') {
                    out.options.insert(k.to_string(), v.to_string());
                } else if CLIENT_FLAG_NAMES.contains(&key) {
                    out.flags.insert(key.to_string());
                } else if let Some(val) = iter.next() {
                    out.options.insert(key.to_string(), val);
                } else {
                    out.flags.insert(key.to_string());
                }
            } else {
                out.positional.push(a);
            }
        }
        out
    }

    /// Returns the parsed `--mode`, defaulting to `default`.
    pub fn mode(&self, default: AgentMode) -> Result<AgentMode, CliError> {
        match self.options.get("mode") {
            Some(m) => parse_agent_mode(m),
            None => Ok(default),
        }
    }

    /// Returns `--app` falling back to `--target-app`.
    pub fn app(&self) -> Option<&str> {
        self.options
            .get("app")
            .or_else(|| self.options.get("target-app"))
            .map(String::as_str)
    }

    /// Returns whether a boolean flag was set.
    pub fn has_flag(&self, name: &str) -> bool {
        self.flags.contains(name)
    }
}

/// Typed options extracted from `freefall-client connect`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClientConnectArgs {
    pub brain_url: Option<String>,
    pub mode: AgentMode,
    pub target_app: Option<String>,
    pub capture: Option<String>,
    pub confirmations: Option<String>,
    pub fps: Option<f64>,
    pub text: Option<String>,
    pub overlay: bool,
    pub drive_consent: bool,
    pub once_secs: Option<f64>,
    pub tts: Option<String>,
    pub live: bool,
    pub live_provider: Option<String>,
    pub speak: bool,
    pub raw: ClientArgs,
}

impl ClientConnectArgs {
    /// Extracts typed connect options from parsed [`ClientArgs`].
    pub fn from_args(args: ClientArgs) -> Result<Self, CliError> {
        let mode = args.mode(AgentMode::DryRun)?;
        let fps = match args.options.get("fps") {
            Some(raw) => Some(parse_f64("--fps", raw)?),
            None => None,
        };
        let once_secs = match args.options.get("once") {
            Some(raw) => Some(parse_f64("--once", raw)?),
            None => None,
        };
        Ok(Self {
            brain_url: args.options.get("brain").cloned(),
            mode,
            target_app: args.app().map(ToString::to_string),
            capture: args.options.get("capture").cloned(),
            confirmations: args.options.get("confirmations").cloned(),
            fps,
            text: args.options.get("text").cloned(),
            overlay: args.has_flag("overlay"),
            drive_consent: args.has_flag("drive-consent"),
            once_secs,
            tts: args.options.get("tts").cloned(),
            live: args.has_flag("live"),
            live_provider: args.options.get("live-provider").cloned(),
            speak: args.has_flag("speak"),
            raw: args,
        })
    }
}

/// Typed dispatch surface matching the `switch sub` in `app/Sources/freefall-client/main.swift`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[allow(clippy::large_enum_variant)]
pub enum ClientCommand {
    Ax {
        app: String,
        depth: usize,
    },
    Locate {
        app: String,
        id: String,
        in_app_frame: bool,
        rect: bool,
    },
    Read {
        app: String,
        id: String,
    },
    Act {
        lines: Vec<String>,
        mode: AgentMode,
        app: Option<String>,
        prefer_ax: bool,
    },
    Hit {
        app: String,
        x: f64,
        y: f64,
    },
    Elements {
        app: String,
        lines: Vec<String>,
        mode: AgentMode,
        json: bool,
        reads: usize,
    },
    Doctor,
    Connect(ClientConnectArgs),
    OverlayDemo(ClientArgs),
    DrawShots(ClientArgs),
    Update(ClientArgs),
    Help,
}

impl fmt::Display for ClientCommand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Ax { .. } => "ax",
            Self::Locate { .. } => "locate",
            Self::Read { .. } => "read",
            Self::Act { .. } => "act",
            Self::Hit { .. } => "hit",
            Self::Elements { .. } => "elements",
            Self::Doctor => "doctor",
            Self::Connect(_) => "connect",
            Self::OverlayDemo(_) => "overlay-demo",
            Self::DrawShots(_) => "draw-shots",
            Self::Update(_) => "update",
            Self::Help => "help",
        };
        f.write_str(name)
    }
}

/// Parses headless native client CLI arguments (excluding `argv[0]`),
/// matching every subcommand check and safety refusal in `main.swift`.
pub fn parse_client_cli<I, S>(argv: I) -> Result<ClientCommand, CliError>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut iter = argv.into_iter().map(Into::<String>::into);
    let Some(sub) = iter.next() else {
        return Err(CliError::Usage(CLIENT_USAGE.to_string()));
    };
    let args = ClientArgs::parse(iter);
    match sub.as_str() {
        "ax" => {
            let app = args
                .app()
                .ok_or_else(|| CliError::MissingRequired("ax needs --app".to_string()))?
                .to_string();
            let depth = args
                .options
                .get("depth")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(12);
            Ok(ClientCommand::Ax { app, depth })
        }
        "locate" => {
            let app = args.app().ok_or_else(|| {
                CliError::MissingRequired("locate needs --app and --id".to_string())
            })?;
            let id = args.options.get("id").ok_or_else(|| {
                CliError::MissingRequired("locate needs --app and --id".to_string())
            })?;
            Ok(ClientCommand::Locate {
                app: app.to_string(),
                id: id.clone(),
                in_app_frame: args.has_flag("in-app-frame"),
                rect: args.has_flag("rect"),
            })
        }
        "read" => {
            let app = args.app().ok_or_else(|| {
                CliError::MissingRequired("read needs --app and --id".to_string())
            })?;
            let id = args.options.get("id").ok_or_else(|| {
                CliError::MissingRequired("read needs --app and --id".to_string())
            })?;
            Ok(ClientCommand::Read {
                app: app.to_string(),
                id: id.clone(),
            })
        }
        "act" => {
            if args.positional.is_empty() {
                return Err(CliError::MissingRequired(
                    "act needs at least one command line".to_string(),
                ));
            }
            let mode = args.mode(AgentMode::DryRun)?;
            if mode == AgentMode::Drive {
                return Err(CliError::RefusedDriveMode(
                    "act refuses drive mode; use the app with explicit consent".to_string(),
                ));
            }
            let app = args.app().map(ToString::to_string);
            let prefer_ax = !args.has_flag("no-ax");
            Ok(ClientCommand::Act {
                lines: args.positional,
                mode,
                app,
                prefer_ax,
            })
        }
        "hit" => {
            let app = args
                .app()
                .ok_or_else(|| CliError::MissingRequired("hit needs --app NAME X Y".to_string()))?;
            if args.positional.len() != 2 {
                return Err(CliError::MissingRequired(
                    "hit needs --app NAME X Y".to_string(),
                ));
            }
            let x = args.positional[0]
                .parse::<f64>()
                .map_err(|_| CliError::MissingRequired("hit needs --app NAME X Y".to_string()))?;
            let y = args.positional[1]
                .parse::<f64>()
                .map_err(|_| CliError::MissingRequired("hit needs --app NAME X Y".to_string()))?;
            Ok(ClientCommand::Hit {
                app: app.to_string(),
                x,
                y,
            })
        }
        "elements" => {
            let app = args
                .app()
                .ok_or_else(|| CliError::MissingRequired("elements needs --app".to_string()))?;
            let mode = args.mode(AgentMode::DryRun)?;
            if mode == AgentMode::Drive {
                return Err(CliError::RefusedDriveMode(
                    "elements refuses drive mode".to_string(),
                ));
            }
            let reads = args
                .options
                .get("reads")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1);
            let app = app.to_string();
            let json = args.has_flag("json");
            Ok(ClientCommand::Elements {
                app,
                lines: args.positional,
                mode,
                json,
                reads,
            })
        }
        "doctor" => Ok(ClientCommand::Doctor),
        "connect" => ClientConnectArgs::from_args(args).map(ClientCommand::Connect),
        "overlay-demo" => Ok(ClientCommand::OverlayDemo(args)),
        "draw-shots" => Ok(ClientCommand::DrawShots(args)),
        "update" => Ok(ClientCommand::Update(args)),
        "-h" | "--help" | "help" => Ok(ClientCommand::Help),
        _ => Err(CliError::Usage(CLIENT_USAGE.to_string())),
    }
}

// ----------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_width_clamps_and_falls_back() {
        assert_eq!(report_width_from(None), 80);
        assert_eq!(report_width_from(Some("abc")), 80);
        assert_eq!(report_width_from(Some("0")), 80);
        assert_eq!(report_width_from(Some("10")), REPORT_MIN_WIDTH);
        assert_eq!(report_width_from(Some("120")), 120);
    }

    #[test]
    fn report_lines_wraps_with_hanging_indent() {
        let lines = report_lines("alpha beta gamma delta epsilon", 28, "  1. ", None);
        assert!(lines[0].starts_with("  1. alpha"));
        for line in &lines[1..] {
            assert!(line.starts_with("     "), "unexpected indent: {line:?}");
        }
    }

    #[test]
    fn report_lines_drops_below_wide_prefix() {
        let lines = report_lines("one two three four", 24, "  VeryLongLabelHere ", None);
        assert_eq!(lines[0], "  VeryLongLabelHere");
        assert!(lines[1].starts_with("    one"));
    }

    #[test]
    fn key_vendor_handles_aliases_structured_and_keyless() {
        assert_eq!(key_vendor("local"), None);
        assert_eq!(key_vendor("fake:demo"), None);
        assert_eq!(key_vendor("off"), None);
        assert_eq!(key_vendor("chatgpt:"), None);
        assert_eq!(key_vendor("whisper-local"), None);
        assert_eq!(key_vendor("claude:opus"), Some("anthropic".into()));
        assert_eq!(key_vendor("gemini-live:g"), Some("gemini".into()));
        assert_eq!(key_vendor("openai-responses:gpt"), Some("openai".into()));
        assert_eq!(key_vendor("qwen-omni:x"), Some("dashscope".into()));
        assert_eq!(
            key_vendor("structured:claude:haiku"),
            Some("anthropic".into())
        );
        assert_eq!(key_vendor("jev:openrouter:foo"), Some("openrouter".into()));
        assert_eq!(key_vendor("jev:default"), Some("typesafe".into()));
    }

    #[test]
    fn parse_and_apply_key_envs() {
        assert_eq!(
            parse_key_env(" Anthropic = MY_KEY ").unwrap(),
            ("anthropic".into(), "MY_KEY".into())
        );
        assert!(parse_key_env("BAD").is_err());
        assert!(parse_key_env("=VALUE").is_err());
        assert!(parse_key_env("VENDOR=").is_err());

        let mut map = BTreeMap::new();
        map.insert("anthropic".into(), vec!["ANTHROPIC_API_KEY".into()]);
        apply_key_envs(&mut map, &["anthropic=CUSTOM_KEY".into()]).unwrap();
        assert_eq!(map["anthropic"], vec!["CUSTOM_KEY", "ANTHROPIC_API_KEY"]);
    }

    #[test]
    fn loopback_and_safe_url_checks() {
        assert!(is_loopback_url("http://127.0.0.1:8178/v1"));
        assert!(is_loopback_url("http://localhost:11434/v1"));
        assert!(is_loopback_url("http://api.localhost:8080/v1"));
        assert!(is_loopback_url("ws://[::1]:8765/ws"));
        assert!(!is_loopback_url("https://api.openai.com/v1"));
        assert!(!is_loopback_url("ws://192.168.1.5:8770/ws"));
        assert_eq!(
            safe_url("https://user:secret@example.com/v1/audio?token=abc#frag"),
            "https://example.com/v1/audio"
        );
    }

    #[test]
    fn ollama_normalization_and_server_status() {
        assert_eq!(
            ollama_model_name("llama3"),
            "registry.ollama.ai/library/llama3:latest"
        );
        assert_eq!(
            ollama_model_name("myns/qwen:7b"),
            "registry.ollama.ai/myns/qwen:7b"
        );
        let ids = vec!["llama3:latest".to_string()];
        let s = local_server_status(
            200,
            "http://127.0.0.1:11434/v1",
            Some(&ids),
            true,
            "mistral",
        );
        assert!(s.contains(OLLAMA_MODEL_NOT_LISTED));
        let ok = local_server_status(200, "http://127.0.0.1:11434/v1", Some(&ids), true, "llama3");
        assert!(!ok.contains(OLLAMA_MODEL_NOT_LISTED));
        assert!(local_servers_up(&[("ollama".into(), ok)]).contains("ollama"));
        assert!(
            local_servers_up(&[("ollama".into(), "reachable at x (0 models)".into())]).is_empty()
        );
    }

    #[test]
    fn ping_specs_replaces_same_adapter_and_keeps_vercel_only_when_selected() {
        let adapter = |v: &str| match v {
            "gemini" | "gemini-live" => Some("google"),
            "openai" => Some("openai"),
            _ => None,
        };
        let specs = ping_specs("gemini-live:g2", adapter, |v| {
            matches!(v, "gemini" | "vercel")
        });
        assert_eq!(specs, vec!["gemini-live:g2"]);

        let vspecs = ping_specs("vercel:gpt-5", adapter, |v| v == "vercel");
        assert_eq!(vspecs, vec!["vercel:gpt-5"]);
    }

    #[test]
    fn doctor_fixes_and_selected_key_report() {
        let cfg = CliConfigSnapshot {
            provider: "openai:gpt-5".into(),
            decider: "openai:gpt-6-luna".into(),
            ..CliConfigSnapshot::default()
        };
        let perms = vec![PermissionRow::new("Accessibility", "MISSING", "click")];
        let keys = BTreeSet::from(["anthropic".to_string()]);
        let local_up = BTreeSet::new();
        let app = AppSelection {
            provider: Some("OpenAI".into()),
            key_saved: Some(false),
        };
        let fixes = doctor_fixes(
            &perms, &keys, &local_up, &cfg, "iTerm", &app, false, false, None,
        );
        assert_eq!(fixes.len(), 3);
        assert!(fixes[0].contains("Accessibility"));
        assert!(fixes[1].contains("OPENAI_API_KEY"));
        assert!(fixes[2].contains("Settings > Models"));

        let report = selected_key_report(&cfg, &app, |_| None);
        assert!(report[0].contains("FAIL"));
        assert!(report[1].contains("FAIL: Freefall.app uses OpenAI"));

        let notes = doctor_notes(&cfg, false);
        assert_eq!(notes.len(), 1);
        assert!(notes[0].contains("OPENAI_API_KEY"));

        assert!(all_good_line(false, true).contains(CLI_TRY));
        assert!(!all_good_line(true, false).contains(CLI_TRY));
        assert!(all_good_line(true, true).contains(CLI_TRY));
    }

    #[test]
    fn serve_notes_fallbacks_and_key_origin() {
        let mut cfg = CliConfigSnapshot {
            provider: "gemini:gemini-2.5-flash".into(),
            decider: "openai:gpt-6-luna".into(),
            stt: "openai:gpt-4o-mini-transcribe".into(),
            stt_language: Some("es".into()),
            ..CliConfigSnapshot::default()
        };
        let ctx = ServeContext {
            from_app_keys: Some("GEMINI_API_KEY".into()),
            is_macos: true,
            stt_language_name: Some("Spanish".into()),
            this_computer: "this Mac".into(),
            ..ServeContext::default()
        };
        let notes = serve_notes(
            &mut cfg,
            &ctx,
            |v| v == "gemini",
            |v| (v == "gemini").then(|| "GEMINI_API_KEY".to_string()),
        );
        assert_eq!(cfg.decider, "local");
        assert_eq!(cfg.stt, "gemini:gemini-3.5-flash-lite");
        assert!(notes.iter().any(|n| n.contains("Keychain")));
        assert!(notes.iter().any(|n| n.contains("Spanish (es)")));
    }

    #[test]
    fn interpreter_line_detects_all_origins() {
        assert!(
            interpreter_line(
                "/app/brain/python/bin/python",
                "/app/brain/python",
                "/usr",
                true,
                false,
                "3.12"
            )
            .contains("bundled in Freefall.app")
        );
        assert!(
            interpreter_line(
                "/app/brain/python/python.exe",
                "/app/brain/python",
                "C:\\Py",
                false,
                false,
                "3.12"
            )
            .contains("bundled)")
        );
        assert!(
            interpreter_line(
                "/tmp/venv/bin/python",
                "/tmp/venv",
                "/usr",
                false,
                false,
                "3.12"
            )
            .contains("venv /tmp/venv")
        );
        assert!(
            interpreter_line(
                "/opt/app/python/bin/python",
                "/opt/app/python",
                "/opt/app/python",
                false,
                true,
                "3.12"
            )
            .contains("bundled in Freefall AppImage")
        );
        assert!(
            interpreter_line("/usr/bin/python3", "/usr", "/usr", false, false, "3.12")
                .contains("not bundled")
        );
    }

    #[test]
    fn run_preflight_and_exit_codes() {
        let mut args = RunArgs {
            voice_file: Some("   ".into()),
            ..RunArgs::default()
        };
        let cfg = CliConfigSnapshot::default();
        assert_eq!(
            validate_run_preflight(&args, &cfg, false, None)
                .unwrap_err()
                .0,
            2
        );

        args.voice_file = None;
        args.live = true;
        args.text = vec!["hi".into()];
        let fake_cfg = CliConfigSnapshot {
            provider: "fake:demo".into(),
            ..CliConfigSnapshot::default()
        };
        assert!(
            validate_run_preflight(&args, &fake_cfg, false, None)
                .unwrap_err()
                .1
                .contains("refusing --live")
        );

        args.no_tap = true;
        assert!(
            validate_run_preflight(&args, &cfg, true, None)
                .unwrap_err()
                .1
                .contains("Remove --no-tap")
        );

        args.no_tap = false;
        args.live = false;
        args.text = (0..=MAX_ITEMS).map(|i| format!("task {i}")).collect();
        assert!(
            validate_run_preflight(&args, &cfg, false, None)
                .unwrap_err()
                .1
                .contains("at most 20")
        );

        let unverified = RunResultSummary {
            status: "unverified".into(),
            turns: 2,
            commands: 3,
            summary: "opened".into(),
            error: Some("dry run".into()),
        };
        assert_eq!(
            compute_run_exit_code(std::slice::from_ref(&unverified), false, true),
            0
        );
        assert_eq!(
            compute_run_exit_code(std::slice::from_ref(&unverified), true, true),
            1
        );
        assert!(format_run_result(&unverified).contains("why: dry run"));
    }

    #[test]
    fn notes_json_is_strict_ascii_escaped() {
        let mut apps = BTreeMap::new();
        apps.insert("Café".into(), vec!["Sign \"Best\"\nline2".into()]);
        let resp = NotesJsonResponse {
            ok: true,
            error: None,
            app: Some("Café".into()),
            apps,
            enabled: true,
        };
        let encoded = resp.to_ascii_json();
        assert!(encoded.is_ascii());
        assert!(encoded.contains("Caf\\u00e9"));
        assert!(encoded.contains("Sign \\\"Best\\\"\\nline2"));
    }

    #[test]
    fn replay_bench_models_and_speech_helpers() {
        let events = vec![
            ReplayEvent::Session {
                provider: Some("fake:demo".into()),
                decider: Some("local".into()),
                live: false,
            },
            ReplayEvent::Turn {
                t: 1.25,
                turn: 1,
                frame_seq: 7,
            },
            ReplayEvent::TurnDone {
                text: Some("press #1\n\nsay done".into()),
            },
            ReplayEvent::TimingRow {
                row: "row-1".into(),
            },
            ReplayEvent::RunDone {
                t: 2.5,
                status: "done".into(),
                summary: "ok".into(),
            },
        ];
        let (lines, code) = format_replay_output("run.jsonl", &events, "HDR", true);
        assert_eq!(code, 1);
        assert!(lines.iter().any(|l| l.contains("frame #7")));
        assert!(lines.iter().any(|l| l == "           | press #1"));
        assert!(lines.iter().any(|l| l == "HDR"));

        assert_eq!(median_f64(&[3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median_usize(&[4096, 1024]), Some(4096));
        let bench = BenchCaptureSummary {
            backend: "mss".into(),
            width: 1920,
            height: 1080,
            jpeg_quality: 80,
            grab_median_ms: 12.34,
            encode_median_ms: 5.67,
            size_median_bytes: 51200,
        };
        assert_eq!(
            format_bench_capture_summary(&bench),
            "capture mss: 1920x1080, grab median 12.3 ms, jpeg q80 median 5.7 ms, 50 KB"
        );

        let cat = CatalogSnapshot {
            vendor: "openrouter".into(),
            date: "2026-01-01".into(),
            source: "cache".into(),
            models: vec![
                CatalogModelEntry {
                    id: "a".into(),
                    vision: true,
                    tools: true,
                    tested: true,
                },
                CatalogModelEntry {
                    id: "b".into(),
                    vision: false,
                    tools: true,
                    tested: false,
                },
            ],
        };
        let both = filter_catalog_models(&cat, true, true);
        assert_eq!(both.len(), 1);
        let text = format_models_text(&cat, &both, true, true);
        assert!(text[1].contains("tested with Freefall"));

        let mut prog = ProgressReporter::new();
        assert_eq!(prog.update(0.0), Some("progress 0.00".into()));
        assert_eq!(prog.update(0.009), None);
        assert_eq!(prog.update(0.42), Some("progress 0.42".into()));

        let status_lines =
            format_speech_status_lines(true, true, &BTreeSet::from(["parakeet:v3".to_string()]));
        assert_eq!(status_lines[0], "parakeet:v3 ready");
        assert_eq!(status_lines[1], "canary:180m-flash missing");
    }

    #[test]
    fn brain_cli_parser_enforces_exact_flags_and_subcommands() {
        assert_eq!(
            parse_brain_cli(["--version"]).unwrap(),
            BrainCliCommand::Version
        );
        assert_eq!(parse_brain_cli(["--help"]).unwrap(), BrainCliCommand::Help);

        // No flag abbreviations allowed (public #63).
        assert!(matches!(
            parse_brain_cli(["run", "--yes", "--text", "hi"]),
            Err(CliError::AbbreviatedFlag { .. })
        ));
        assert!(matches!(
            parse_brain_cli(["run", "--no-c", "--text", "hi"]),
            Err(CliError::AbbreviatedFlag { .. })
        ));

        // Repeatable --text and mutually exclusive --dry-run / --live.
        let BrainCliCommand::Run(run) = parse_brain_cli([
            "run",
            "--text",
            "first",
            "--text=second",
            "--live",
            "--yes-live",
            "--key-env",
            "openai=MY_KEY",
        ])
        .unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(run.text, vec!["first", "second"]);
        assert!(run.live && !run.dry_run && run.yes_live);
        assert_eq!(run.common.key_env, vec!["openai=MY_KEY"]);

        assert!(matches!(
            parse_brain_cli(["run", "--dry-run", "--live"]),
            Err(CliError::ConflictingFlags(_))
        ));

        let BrainCliCommand::Serve(serve) =
            parse_brain_cli(["serve", "--port", "9000", "--allow-remote"]).unwrap()
        else {
            panic!("expected Serve");
        };
        assert_eq!(serve.validated_port().unwrap(), 9000);
        assert!(serve.allow_remote);

        let bad_serve = ServeArgs {
            port: 70000,
            ..ServeArgs::default()
        };
        assert!(bad_serve.validated_port().is_err());

        let BrainCliCommand::SpeechModel(sm) = parse_brain_cli(["speech-model", "status"]).unwrap()
        else {
            panic!("expected SpeechModel");
        };
        assert_eq!(sm.action, SpeechModelAction::Status);
        assert_eq!(sm.model, "parakeet:v3");

        let BrainCliCommand::Notes(notes) =
            parse_brain_cli(["notes", "--json", "add", "Mail", "Sign Best"]).unwrap()
        else {
            panic!("expected Notes");
        };
        assert!(notes.json);
        assert_eq!(
            notes.command,
            NotesCommand::Add {
                app: "Mail".into(),
                text: "Sign Best".into()
            }
        );
    }

    #[test]
    fn client_cli_parser_matches_main_swift() {
        let ClientCommand::Ax { app, depth } =
            parse_client_cli(["ax", "--target-app", "Notes"]).unwrap()
        else {
            panic!("expected Ax");
        };
        assert_eq!(app, "Notes");
        assert_eq!(depth, 12);

        let ClientCommand::Locate {
            app,
            id,
            in_app_frame,
            rect,
        } = parse_client_cli([
            "locate",
            "--app=Finder",
            "--id",
            "btn_ok",
            "--in-app-frame",
            "--rect",
        ])
        .unwrap()
        else {
            panic!("expected Locate");
        };
        assert_eq!(app, "Finder");
        assert_eq!(id, "btn_ok");
        assert!(in_app_frame && rect);

        let ClientCommand::Act {
            lines,
            mode,
            prefer_ax,
            ..
        } = parse_client_cli(["act", "--mode", "background", "--no-ax", "press #1"]).unwrap()
        else {
            panic!("expected Act");
        };
        assert_eq!(lines, vec!["press #1"]);
        assert_eq!(mode, AgentMode::Background);
        assert!(!prefer_ax);

        // Drive mode refused for act and elements.
        assert!(matches!(
            parse_client_cli(["act", "--mode", "drive", "press #1"]),
            Err(CliError::RefusedDriveMode(_))
        ));
        assert!(matches!(
            parse_client_cli(["elements", "--app", "Safari", "--mode", "drive"]),
            Err(CliError::RefusedDriveMode(_))
        ));

        let ClientCommand::Elements { json, reads, .. } =
            parse_client_cli(["elements", "--app", "Safari", "--json", "--reads", "5"]).unwrap()
        else {
            panic!("expected Elements");
        };
        assert!(json);
        assert_eq!(reads, 5);

        let ClientCommand::Hit { app, x, y } =
            parse_client_cli(["hit", "--app", "Safari", "120.5", "240"]).unwrap()
        else {
            panic!("expected Hit");
        };
        assert_eq!(app, "Safari");
        assert_eq!((x, y), (120.5, 240.0));

        let ClientCommand::Connect(conn) = parse_client_cli([
            "connect",
            "--brain",
            "ws://127.0.0.1:8765/v1/session",
            "--mode",
            "guide",
            "--target-app",
            "Mail",
            "--fps",
            "4",
            "--overlay",
            "--live",
            "--speak",
        ])
        .unwrap() else {
            panic!("expected Connect");
        };
        assert_eq!(conn.mode, AgentMode::Guide);
        assert_eq!(conn.target_app.as_deref(), Some("Mail"));
        assert_eq!(conn.fps, Some(4.0));
        assert!(conn.overlay && conn.live && conn.speak);

        assert!(matches!(
            parse_client_cli::<[&str; 0], &str>([]),
            Err(CliError::Usage(_))
        ));
        assert_eq!(
            parse_client_cli(["unknown-cmd"]).unwrap_err().exit_code(),
            2
        );
    }
}
