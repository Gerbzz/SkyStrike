//! OpenSky provider catalog, credential binding, config persistence rules, and environment sanitization.
//!
//! Pure-Rust clean-room port of OpenSky's `app/providers.js`, reusing
//! [`crate::os_gateway_url::normalize_base_url`] for custom gateway validation and
//! mirroring the closed language allowlist (`app/languages.js::languageCode`) and
//! local model ID validators (`app/local-services.js::{localModel, studioId}`)
//! until those sibling modules are wired into `lib.rs`.

use std::collections::{BTreeMap, HashSet};
use std::fmt;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::os_gateway_url::normalize_base_url;

/// Supported approval review modes in canonical order.
///
/// Legacy `"clicks"` is no longer offered by settings and falls back to `"matters"`.
pub const REVIEW_MODES: &[&str] = &["matters", "all", "never"];

/// Display names for providers that require an API key.
pub const PROVIDER_NAMES: &[(&str, &str)] = &[
    ("openai", "OpenAI"),
    ("google", "Google"),
    ("api", "OpenAI"),
    ("vercel", "Vercel AI Gateway"),
    ("deepseek", "DeepSeek"),
    ("custom", "OpenAI-compatible API"),
    ("openrouter", "OpenRouter"),
    ("trustedrouter", "TrustedRouter"),
    ("routerlive", "OpenRouter"),
    ("gemini", "Google"),
];

/// Encrypted config slot names for providers that store an API key.
///
/// Two ways to use the same upstream service share a slot.
pub const SLOTS: &[(&str, &str)] = &[
    ("openai", "secret"),
    ("google", "geminiSecret"),
    ("api", "secret"),
    ("vercel", "gatewaySecret"),
    ("deepseek", "deepseekSecret"),
    ("custom", "customSecret"),
    ("openrouter", "routerSecret"),
    ("trustedrouter", "trustedRouterSecret"),
    ("routerlive", "routerSecret"),
    ("gemini", "geminiSecret"),
];

/// Environment variable names providing API keys for each keyed provider.
pub const VARIABLES: &[(&str, &str)] = &[
    ("openai", "OPENAI_API_KEY"),
    ("google", "GEMINI_API_KEY"),
    ("api", "OPENAI_API_KEY"),
    ("vercel", "AI_GATEWAY_API_KEY"),
    ("deepseek", "DEEPSEEK_API_KEY"),
    ("custom", "OPENSKY_CUSTOM_API_KEY"),
    ("openrouter", "OPENROUTER_API_KEY"),
    ("trustedrouter", "TRUSTEDROUTER_API_KEY"),
    ("routerlive", "OPENROUTER_API_KEY"),
    ("gemini", "GEMINI_API_KEY"),
];

/// Supported Gemini Live models for direct Google connections.
pub const GEMINI_LIVE_MODELS: &[&str] = &["gemini-4-live", "gemini-3.8-live"];

/// Supported Gemini Live models routed through OpenRouter.
pub const ROUTER_LIVE_MODELS: &[&str] = &["google/gemini-3.8-live"];

/// Supported live-voice model lists keyed by provider ID.
pub const LIVE_MODELS: &[(&str, &[&str])] = &[
    ("gemini", GEMINI_LIVE_MODELS),
    ("routerlive", ROUTER_LIVE_MODELS),
];

/// Default model IDs for every known OpenSky provider.
pub const DEFAULTS: &[(&str, &str)] = &[
    ("openai", "gpt-6.1-terra"),
    ("google", "gemini-4-neon"),
    ("api", "gpt-realtime-2.1"),
    ("vercel", "openai/gpt-6.1-terra"),
    ("deepseek", "deepseek-flash"),
    ("custom", ""),
    ("openrouter", "openai/gpt-6.1-terra"),
    ("trustedrouter", "anthropic/claude-haiku-5.5"),
    ("gemini", GEMINI_LIVE_MODELS[0]),
    ("routerlive", ROUTER_LIVE_MODELS[0]),
    ("here", "qwen3-vl-2b"),
    ("ollama", "qwen3-vl:2b-instruct"),
    ("studio", ""),
    ("minicpm", "MiniCPM-o 4.5"),
    ("chatgpt", ""),
];

/// Fallback priority order used by [`available_key`] so adding another key does not reroute requests.
const KEY_PRIORITY: &[&str] = &[
    "gemini",
    "api",
    "openrouter",
    "vercel",
    "deepseek",
    "trustedrouter",
];

/// Supported BCP-47 language identifiers matching OpenSky's `languages.js` closed list
/// (with legacy aliases `tl`, `jw`, `no` removed).
const SUPPORTED_LANGUAGES: &[&str] = &[
    // Whisper vocabulary codes (minus tl, jw, no)
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs", "cy", "da",
    "de", "el", "en", "es", "et", "eu", "fa", "fi", "fr", "gl", "gu", "ha", "haw", "he", "hi",
    "hr", "ht", "hu", "hy", "id", "is", "it", "ja", "ka", "kk", "km", "kn", "ko", "la", "lb", "ln",
    "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "nn", "oc",
    "pa", "pl", "ps", "pt", "ro", "ru", "sa", "sd", "si", "sk", "sl", "sn", "so", "sq", "sr", "su",
    "sv", "sw", "ta", "te", "tg", "th", "tk", "tr", "tt", "uk", "ur", "uz", "vi", "yi", "yo", "zh",
    "fo", // Additional non-Whisper language codes
    "ab", "ace", "ak", "ast", "awa", "az-Arab", "bal", "ban", "bem", "bho", "bm", "brx", "ckb",
    "co", "cv", "doi", "dyo", "dv", "dz", "ee", "eo", "ff", "fil", "fon", "fy", "ga", "gd", "gom",
    "gsw", "hil", "hmn", "ig", "ilo", "jv", "kab", "kam", "kg", "ki", "kok", "kr", "ks", "ku",
    "ky", "lg", "lu", "lua", "luo", "mai", "mni", "mos", "nd", "nds", "new", "nso", "ny", "om",
    "or", "os", "pcm", "raj", "rn", "rw", "sat", "sc", "scn", "se", "sg", "ss", "st", "syr", "ti",
    "tn", "ts", "ug", "ve", "wal", "wo", "xh", "yue", "zgh", "za", "zu", "zh-Hans", "zh-Hant",
    "pt-BR", "pt-PT", "sr-Latn", "pa-Arab", "nb",
];

/// Maximum number of UTF-16 code units kept for user preferences.
const MAX_PREFERENCES_LEN: usize = 3000;

/// User-facing error returned by [`save_config`] and [`read_key`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{0}")]
pub struct ProviderConfigError(pub String);

impl ProviderConfigError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl From<ProviderConfigError> for crate::ProviderError {
    fn from(err: ProviderConfigError) -> Self {
        Self::Config(err.0)
    }
}

/// Action approval review level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReviewMode {
    #[default]
    Matters,
    All,
    Never,
}

impl ReviewMode {
    /// Returns the canonical lowercase string for this review mode.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Matters => "matters",
            Self::All => "all",
            Self::Never => "never",
        }
    }

    /// Parses a canonical review mode string (`"matters"`, `"all"`, or `"never"`).
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "matters" => Some(Self::Matters),
            "all" => Some(Self::All),
            "never" => Some(Self::Never),
            _ => None,
        }
    }
}

impl fmt::Display for ReviewMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Environment capabilities passed to [`listens_on_open`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ListenContext {
    pub voice_here: bool,
    pub direct: bool,
}

/// Credential status entry returned by [`credentials`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CredentialStatus {
    pub saved: bool,
    pub env: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub env_base_url: Option<String>,
}

/// Persisted OpenSky provider configuration.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub models: BTreeMap<String, String>,
    #[serde(default)]
    pub slow: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asks_less: Option<bool>,
    #[serde(default)]
    pub share_controls: bool,
    #[serde(default)]
    pub local_voice: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(default)]
    pub preferences: String,
    #[serde(default)]
    pub onboarded: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_listen: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entered_keys: Vec<String>,
    /// Base64-encoded encrypted API keys stored under slot names (e.g. `secret`, `geminiSecret`).
    #[serde(flatten)]
    pub secrets: BTreeMap<String, String>,
}

impl ProviderConfig {
    /// Returns the stored encrypted secret for `slot` if present and non-empty.
    pub fn slot_value(&self, slot: &str) -> Option<&str> {
        self.secrets
            .get(slot)
            .map(String::as_str)
            .filter(|s| !s.is_empty())
    }
}

/// Settings form submission passed to [`save_config`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderPrefs {
    pub provider: String,
    pub model: String,
    #[serde(default)]
    pub key: Option<String>,
    #[serde(default)]
    pub remove: bool,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub slow: bool,
    #[serde(default)]
    pub review_mode: Option<String>,
    #[serde(default)]
    pub share_controls: bool,
    #[serde(default)]
    pub local_voice: Option<bool>,
    #[serde(default)]
    pub speed: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub preferences: String,
    #[serde(default)]
    pub auto_listen: Option<bool>,
}

/// Pluggable OS secret encryption backend mirroring Electron's `safeStorage`.
pub trait SecretStorage {
    /// Returns `true` when OS-backed encryption is available.
    fn is_encryption_available(&self) -> bool;

    /// Optionally reports the active storage backend identifier (e.g. `"basic_text"`).
    fn selected_storage_backend(&self) -> Option<&str> {
        None
    }

    /// Encrypts a UTF-8 secret into raw ciphertext bytes.
    fn encrypt_string(&self, plaintext: &str) -> Result<Vec<u8>, String>;

    /// Decrypts raw ciphertext bytes back into a UTF-8 secret.
    fn decrypt_string(&self, ciphertext: &[u8]) -> Result<String, String>;
}

/// Service tier metadata for a ChatGPT/Codex model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceTierInfo {
    pub id: String,
    pub name: String,
}

/// Filtered ChatGPT/Codex model catalog entry returned by [`codex_models`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodexModelInfo {
    pub id: String,
    pub audio: bool,
    pub preferred: bool,
    pub tiers: Vec<ServiceTierInfo>,
}

/// Filtered OpenRouter model catalog entry returned by [`router_models`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouterModelInfo {
    pub id: String,
    pub audio: bool,
}

/// Looks up the display name for a keyed provider ID.
pub fn provider_name(id: &str) -> Option<&'static str> {
    lookup(PROVIDER_NAMES, id)
}

/// Looks up the encrypted config slot name for a keyed provider ID.
pub fn key_slot(id: &str) -> Option<&'static str> {
    lookup(SLOTS, id)
}

/// Looks up the environment variable name for a keyed provider ID.
pub fn env_variable(id: &str) -> Option<&'static str> {
    lookup(VARIABLES, id)
}

/// Looks up the supported Gemini Live models for a live provider ID.
pub fn live_models(id: &str) -> Option<&'static [&'static str]> {
    LIVE_MODELS
        .iter()
        .find_map(|(k, v)| (*k == id).then_some(*v))
}

/// Looks up the default model ID for any known OpenSky provider ID.
pub fn default_model(id: &str) -> Option<&'static str> {
    lookup(DEFAULTS, id)
}

fn lookup(table: &'static [(&'static str, &'static str)], id: &str) -> Option<&'static str> {
    table.iter().find_map(|(k, v)| (*k == id).then_some(*v))
}

/// Returns the effective [`ReviewMode`] for `config`, defaulting to [`ReviewMode::Matters`]
/// for unset or legacy values such as `"clicks"`.
pub fn review_level(config: &ProviderConfig) -> ReviewMode {
    config
        .review_mode
        .as_deref()
        .and_then(ReviewMode::parse)
        .unwrap_or(ReviewMode::Matters)
}

/// Applies the one-time migration from 0.8.0's default `"all"` review mode to `"matters"`.
///
/// Leaves `asks_less` as `Some(false)` until the bar acknowledges the change or the user
/// saves a choice in Settings.
pub fn ask_less(config: &ProviderConfig) -> ProviderConfig {
    if config.review_mode.as_deref() == Some("all") && config.asks_less.is_none() {
        let mut next = config.clone();
        next.review_mode = Some(ReviewMode::Matters.as_str().to_owned());
        next.asks_less = Some(false);
        next
    } else {
        config.clone()
    }
}

/// Returns whether opening the bar should immediately start listening.
///
/// Direct live conversations send audio and screen contents externally, so they wait
/// for explicit confirmation unless the user opted into `auto_listen`.
pub fn listens_on_open(config: &ProviderConfig, ctx: ListenContext) -> bool {
    config.voice != Some(false) && config.auto_listen.unwrap_or(ctx.voice_here && !ctx.direct)
}

/// Returns whether `id` shares accessible button names with the model.
///
/// Button names degrade Gemini Live click accuracy, and MiniCPM cannot click at all.
pub fn shares_names(id: &str) -> bool {
    id != "gemini" && id != "minicpm"
}

/// Extracts recognized provider environment variables into a new map and strips
/// provider keys (plus any `*_API_KEY`, case-insensitively) from `env`.
///
/// Prevents API credentials from leaking into environments inherited by helper
/// processes, browsers, and launched apps.
pub fn take_provider_environment(env: &mut BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut settings = BTreeMap::new();
    let var_names: HashSet<&'static str> = VARIABLES.iter().map(|(_, v)| *v).collect();
    for name in var_names
        .iter()
        .copied()
        .chain(["OPENSKY_CUSTOM_BASE_URL", "OPENSKY_MODEL"])
    {
        if let Some(value) = env.get(name) {
            settings.insert(name.to_owned(), value.clone());
        }
    }
    // Windows environment variable names are case-insensitive.
    env.retain(|name, _| {
        let upper = name.to_ascii_uppercase();
        !var_names.contains(upper.as_str()) && !upper.ends_with("_API_KEY")
    });
    settings
}

/// Returns the first provider ID with an available environment or saved API key,
/// preserving the historical fallback priority.
pub fn available_key(
    config: &ProviderConfig,
    env: &BTreeMap<String, String>,
) -> Option<&'static str> {
    KEY_PRIORITY.iter().copied().find(|&id| {
        let has_env = env_variable(id)
            .and_then(|var| env.get(var))
            .is_some_and(|v| !v.is_empty());
        let has_saved = key_slot(id).and_then(|s| config.slot_value(s)).is_some();
        has_env || has_saved
    })
}

/// Computes effective model IDs for every known provider, merging defaults,
/// legacy `config.model` (for Ollama), `OPENSKY_MODEL` (for OpenAI Realtime API),
/// and per-provider overrides in `config.models`.
pub fn model_settings(
    config: &ProviderConfig,
    env: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    let mut out: BTreeMap<String, String> = DEFAULTS
        .iter()
        .map(|&(k, v)| (k.to_owned(), v.to_owned()))
        .collect();
    if let Some(model) = config.model.as_deref().filter(|s| !s.is_empty()) {
        out.insert("ollama".to_owned(), model.to_owned());
    }
    if let Some(api_model) = env.get("OPENSKY_MODEL").filter(|s| !s.is_empty()) {
        out.insert("api".to_owned(), api_model.to_owned());
    }
    for (k, v) in &config.models {
        out.insert(k.clone(), v.clone());
    }
    out
}

/// Returns the normalized custom gateway root when both `OPENSKY_CUSTOM_API_KEY`
/// and a valid `OPENSKY_CUSTOM_BASE_URL` are present in `env`, otherwise `""`.
fn custom_env_root(env: &BTreeMap<String, String>) -> String {
    let has_key = env
        .get("OPENSKY_CUSTOM_API_KEY")
        .is_some_and(|v| !v.is_empty());
    let Some(base_url) = env.get("OPENSKY_CUSTOM_BASE_URL").filter(|v| !v.is_empty()) else {
        return String::new();
    };
    if !has_key {
        return String::new();
    }
    normalize_base_url(base_url).unwrap_or_default()
}

/// Returns the active environment variable name overriding a saved key for `id`,
/// or `None` if the saved key should take precedence (or no env key applies).
fn active_variable(
    id: &str,
    config: &ProviderConfig,
    env: &BTreeMap<String, String>,
) -> Option<&'static str> {
    let slot = key_slot(id)?;
    let var = env_variable(id)?;
    if id == "custom" {
        let configured = config
            .custom_base_url
            .as_deref()
            .filter(|s| !s.is_empty())?;
        if configured != custom_env_root(env) {
            return None;
        }
    }
    if config.slot_value(slot).is_some() && config.entered_keys.iter().any(|s| s == slot) {
        return None;
    }
    env.get(var).filter(|v| !v.is_empty()).map(|_| var)
}

/// Removes the saved key for `slot` and clears its entry from `entered_keys`,
/// allowing an environment variable for that service to take effect again.
pub fn forget_key(config: &ProviderConfig, slot: &str) -> ProviderConfig {
    let mut next = config.clone();
    next.secrets.remove(slot);
    next.entered_keys.retain(|name| name != slot);
    next
}

/// Returns credential availability metadata for every keyed provider.
pub fn credentials(
    config: &ProviderConfig,
    env: &BTreeMap<String, String>,
) -> BTreeMap<String, CredentialStatus> {
    let mut result = BTreeMap::new();
    for &(id, slot) in SLOTS {
        result.insert(
            id.to_owned(),
            CredentialStatus {
                saved: config.slot_value(slot).is_some(),
                env: active_variable(id, config, env).map(str::to_owned),
                env_base_url: if id == "custom" {
                    Some(custom_env_root(env))
                } else {
                    None
                },
            },
        );
    }
    result
}

/// Reads the effective API key for `id` from the environment or decrypted config vault.
///
/// - Returns `Ok(None)` if `id` is not a keyed provider.
/// - Returns `Ok(Some(""))` if no key is configured or if a custom secret does not
///   match `config.custom_base_url` (defending against hand-edited preferences files).
pub fn read_key(
    id: &str,
    config: &ProviderConfig,
    storage: &dyn SecretStorage,
    env: &BTreeMap<String, String>,
) -> Result<Option<String>, ProviderConfigError> {
    let Some(slot) = key_slot(id) else {
        return Ok(None);
    };
    if let Some(variable) = active_variable(id, config, env) {
        return Ok(env.get(variable).cloned());
    }
    let Some(value) = config.slot_value(slot) else {
        return Ok(Some(String::new()));
    };
    let bytes = BASE64
        .decode(value)
        .map_err(|e| ProviderConfigError::new(format!("Invalid saved credential encoding: {e}")))?;
    let secret = storage
        .decrypt_string(&bytes)
        .map_err(ProviderConfigError::new)?;
    if id != "custom" {
        return Ok(Some(secret));
    }
    // Check base URL binding at use time in case the preferences file was edited directly.
    let Some(base_url) = config.custom_base_url.as_deref() else {
        return Ok(Some(String::new()));
    };
    let prefix = format!("{base_url}\n");
    Ok(Some(secret.strip_prefix(&prefix).unwrap_or("").to_owned()))
}

/// Validates a language code against OpenSky's closed allowlist, falling back to `"auto"`.
fn language_code(value: Option<&str>) -> &'static str {
    let Some(raw) = value else {
        return "auto";
    };
    SUPPORTED_LANGUAGES
        .iter()
        .copied()
        .find(|&code| code == raw)
        .unwrap_or("auto")
}

/// Validates a local Ollama model identifier (mirrors `local-services.js::localModel`).
///
/// Rejects tags containing a `cloud` boundary segment (e.g. `:cloud`, `-cloud`, `/cloud`).
fn is_local_model(model: &str) -> bool {
    let bytes = model.as_bytes();
    if bytes.is_empty() || bytes.len() > 160 {
        return false;
    }
    let first_ok = bytes[0].is_ascii_alphanumeric() || bytes[0] == b'_';
    let rest_ok = bytes[1..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'/' | b'-'));
    if !first_ok || !rest_ok {
        return false;
    }
    !has_cloud_segment(model)
}

fn has_cloud_segment(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut from = 0usize;
    while let Some(rel) = lower[from..].find("cloud") {
        let start = from + rel;
        let end = start + 5;
        let left_ok = start == 0 || matches!(bytes[start - 1], b'-' | b':' | b'/' | b'.');
        let right_ok = end == bytes.len() || matches!(bytes[end], b':' | b'/' | b'.' | b'-');
        if left_ok && right_ok {
            return true;
        }
        from = start + 1;
    }
    false
}

/// Validates a MonstarX Studio model identifier (mirrors `local-services.js::studioId`).
fn is_studio_id(id: &str) -> bool {
    let mut chars = id.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_alphabetic() && !first.is_numeric() {
        return false;
    }
    let mut count = 1usize;
    for ch in chars {
        count += 1;
        if count > 160 {
            return false;
        }
        let allowed = ch.is_alphabetic()
            || ch.is_numeric()
            || matches!(ch, ' ' | '.' | '_' | '+' | ':' | '(' | ')' | '/' | '-');
        if !allowed {
            return false;
        }
    }
    true
}

/// Validates a model identifier for provider `id`.
pub fn valid_model(id: &str, model: &str) -> bool {
    if id == "studio" {
        return is_studio_id(model);
    }
    if id == "minicpm" || id == "here" {
        return default_model(id) == Some(model);
    }
    // A custom ID is sent as a JSON string. Gateways can use names like @org/model+vision.
    if id == "custom" {
        if model.trim().is_empty() {
            return false;
        }
        let mut count = 0usize;
        for ch in model.chars() {
            if ch.is_control() {
                return false;
            }
            count += 1;
            if count > 256 {
                return false;
            }
        }
        return count >= 1;
    }
    let bytes = model.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 160
        && bytes.iter().all(|&b| {
            b.is_ascii_alphanumeric() || matches!(b, b'~' | b'.' | b'_' | b':' | b'/' | b'-')
        })
}

/// Validates and applies a Settings submission onto `config`, encrypting any new API key.
///
/// Mirrors OpenSky's `saveConfig` security invariants:
/// - Rejects unknown providers, invalid model IDs, Ollama cloud tags, and unsupported Live models.
/// - Resets `review_mode` from `"never"` back to `"matters"` when switching providers or custom roots.
/// - Forgets saved custom keys and disables `share_controls` / `auto_listen` when changing custom root.
/// - Rejects mismatched API key prefixes before touching storage.
/// - Refuses to store secrets when system encryption is unavailable or `"basic_text"`.
/// - Binds custom API keys to their normalized base URL with a newline prefix.
pub fn save_config(
    config: &ProviderConfig,
    prefs: &ProviderPrefs,
    storage: &dyn SecretStorage,
    env: &BTreeMap<String, String>,
) -> Result<ProviderConfig, ProviderConfigError> {
    let id = prefs.provider.as_str();
    if default_model(id).is_none() {
        return Err(ProviderConfigError::new("Unknown connection."));
    }
    if !valid_model(id, &prefs.model) {
        return Err(ProviderConfigError::new("Choose a model first."));
    }
    if id == "ollama" && !is_local_model(&prefs.model) {
        return Err(ProviderConfigError::new("Use a locally installed model."));
    }
    if let Some(allowed) = live_models(id)
        && !allowed.contains(&prefs.model.as_str())
    {
        return Err(ProviderConfigError::new(
            "Select a supported Gemini Live model.",
        ));
    }

    // Settings resubmits the previous approval level on every save. A new
    // connection or custom API root must not inherit it silently.
    let custom_root = if id == "custom" {
        Some(
            normalize_base_url(prefs.base_url.as_deref().unwrap_or(""))
                .map_err(|e| ProviderConfigError::new(e.to_string()))?,
        )
    } else {
        None
    };

    let connection_changed = config.provider.as_deref().is_some_and(|prev| {
        !prev.is_empty()
            && (id != prev
                || (id == "custom" && custom_root.as_deref() != config.custom_base_url.as_deref()))
    });

    let mut next = config.clone();
    next.provider = Some(id.to_owned());
    next.models.insert(id.to_owned(), prefs.model.clone());
    next.slow = prefs.slow;
    next.review_mode = Some(
        prefs
            .review_mode
            .as_deref()
            .and_then(ReviewMode::parse)
            .unwrap_or_else(|| review_level(config))
            .as_str()
            .to_owned(),
    );
    next.share_controls = shares_names(id) && prefs.share_controls;
    next.local_voice = if id == "chatgpt" {
        prefs.local_voice.unwrap_or(config.local_voice)
    } else {
        config.local_voice
    };
    next.speed = if id == "chatgpt" {
        match prefs.speed.as_deref() {
            Some("priority") => Some("priority".to_owned()),
            Some("ultrafast") => Some("ultrafast".to_owned()),
            _ => Some(String::new()),
        }
    } else {
        config.speed.clone()
    };
    next.language =
        Some(language_code(prefs.language.as_deref().or(config.language.as_deref())).to_owned());
    next.preferences = truncate_utf16(&prefs.preferences, MAX_PREFERENCES_LEN);
    next.onboarded = true;
    next.auto_listen = prefs.auto_listen.or(config.auto_listen);

    if connection_changed && next.review_mode.as_deref() == Some("never") {
        next.review_mode = Some(ReviewMode::Matters.as_str().to_owned());
    }

    if id == "custom" {
        let prev_root = config.custom_base_url.as_deref();
        let next_root = custom_root.as_deref();
        if prev_root != next_root {
            next = forget_key(&next, "customSecret");
            if prev_root.is_some_and(|s| !s.is_empty()) {
                next.share_controls = false;
                next.auto_listen = Some(false);
            }
        }
        next.custom_base_url = custom_root;
    }

    if let Some(slot) = key_slot(id) {
        if prefs.remove {
            next = forget_key(&next, slot);
        }
        let key = prefs.key.as_deref().filter(|k| !k.is_empty());
        if let Some(key) = key {
            // Someone who enters a key wants that one, whatever is set already.
            let replaces = active_variable(id, &next, env).is_some();
            validate_key_prefix(id, slot, key)?;

            if !storage.is_encryption_available()
                || storage.selected_storage_backend() == Some("basic_text")
            {
                let message = if id == "custom" {
                    "Unlock the system key store or set both OPENSKY_CUSTOM_BASE_URL and OPENSKY_CUSTOM_API_KEY."
                        .to_owned()
                } else {
                    format!(
                        "Unlock the system key store or set {}.",
                        env_variable(id).unwrap_or_default()
                    )
                };
                return Err(ProviderConfigError::new(message));
            }

            let secret = if id == "custom" {
                format!(
                    "{}\n{key}",
                    next.custom_base_url.as_deref().unwrap_or_default()
                )
            } else {
                key.to_owned()
            };
            let encrypted = storage
                .encrypt_string(&secret)
                .map_err(ProviderConfigError::new)?;
            next.secrets
                .insert(slot.to_owned(), BASE64.encode(encrypted));
            if replaces {
                next.entered_keys.push(slot.to_owned());
            }
        }
        let has_env = env_variable(id)
            .and_then(|var| env.get(var))
            .is_some_and(|v| !v.is_empty());
        if id != "custom" && !has_env && next.slot_value(slot).is_none() && !prefs.remove {
            return Err(ProviderConfigError::new(format!(
                "Enter your {} API key.",
                provider_name(id).unwrap_or(id)
            )));
        }
        if prefs.remove && key.is_none() {
            next.auto_listen = Some(false);
        }
    }

    Ok(next)
}

fn validate_key_prefix(id: &str, slot: &str, key: &str) -> Result<(), ProviderConfigError> {
    if id != "trustedrouter" && id != "custom" && key.starts_with("sk-tr-v1-") {
        return Err(ProviderConfigError::new(
            "Choose TrustedRouter for this key.",
        ));
    }
    if id != "vercel" && id != "custom" && (key.starts_with("vck_") || key.starts_with("vck-")) {
        return Err(ProviderConfigError::new(
            "Choose Vercel AI Gateway for this key.",
        ));
    }
    if id == "vercel"
        && (key.starts_with("sk-")
            || key.starts_with("AIza")
            || key.starts_with("AQ.")
            || key.starts_with("vcp_"))
    {
        return Err(ProviderConfigError::new("Use a Vercel AI Gateway API key."));
    }
    if matches!(id, "openai" | "api" | "deepseek" | "trustedrouter") && key.starts_with("sk-or-") {
        return Err(ProviderConfigError::new("Choose OpenRouter for this key."));
    }
    if matches!(id, "deepseek" | "trustedrouter") && key.starts_with("sk-proj-") {
        return Err(ProviderConfigError::new("Choose OpenAI for this key."));
    }
    if slot == "routerSecret" && !key.starts_with("sk-or-") {
        return Err(ProviderConfigError::new(
            "Use an OpenRouter key beginning with sk-or-.",
        ));
    }
    if matches!(id, "gemini" | "google") && key.starts_with("sk-") {
        return Err(ProviderConfigError::new(
            "Use a Gemini API key from Google AI Studio.",
        ));
    }
    if matches!(id, "openai" | "api" | "deepseek" | "trustedrouter")
        && (key.starts_with("AIza") || key.starts_with("AQ."))
    {
        return Err(ProviderConfigError::new("Choose Google for this key."));
    }
    Ok(())
}

/// Truncates `text` to at most `max_units` UTF-16 code units without splitting a Unicode scalar.
fn truncate_utf16(text: &str, max_units: usize) -> String {
    let mut units = 0usize;
    let mut end = 0usize;
    for (idx, ch) in text.char_indices() {
        let ch_units = ch.len_utf16();
        if units + ch_units > max_units {
            break;
        }
        units += ch_units;
        end = idx + ch.len_utf8();
    }
    text[..end].to_owned()
}

/// Returns `true` only when `list` is a JSON array containing the string `name`.
///
/// Prevents malformed catalog entries (such as strings) from falsely matching capabilities.
pub fn has_capability(list: Option<&Value>, name: &str) -> bool {
    list.and_then(Value::as_array)
        .is_some_and(|items| items.iter().any(|item| item.as_str() == Some(name)))
}

/// Filters and ranks a ChatGPT/Codex model catalog response.
pub fn codex_models(data: &Value) -> Vec<CodexModelInfo> {
    let Some(items) = data.as_array() else {
        return Vec::new();
    };
    let mut out: Vec<CodexModelInfo> = items
        .iter()
        .filter_map(|m| {
            let model_id = m.get("model").and_then(Value::as_str)?;
            if !valid_model("chatgpt", model_id)
                || !has_capability(m.get("inputModalities"), "image")
                || is_js_truthy(m.get("hidden"))
            {
                return None;
            }
            let audio = has_capability(m.get("inputModalities"), "audio");
            let preferred = m.get("isDefault").and_then(Value::as_bool) == Some(true);
            let tiers = m
                .get("serviceTiers")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|t| {
                            let id = t.get("id").and_then(Value::as_str)?;
                            if !matches!(id, "priority" | "ultrafast") {
                                return None;
                            }
                            let name = t.get("name").and_then(Value::as_str).unwrap_or(id);
                            Some(ServiceTierInfo {
                                id: id.to_owned(),
                                name: name.to_owned(),
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            Some(CodexModelInfo {
                id: model_id.to_owned(),
                audio,
                preferred,
                tiers,
            })
        })
        .collect();
    out.sort_by(|a, b| {
        b.audio
            .cmp(&a.audio)
            .then_with(|| b.preferred.cmp(&a.preferred))
    });
    out
}

/// Filters and ranks an OpenRouter model catalog response.
pub fn router_models(data: &Value) -> Vec<RouterModelInfo> {
    let Some(items) = data.as_array() else {
        return Vec::new();
    };
    let mut out: Vec<RouterModelInfo> = items
        .iter()
        .filter_map(|m| {
            let id = m.get("id").and_then(Value::as_str)?;
            let input_modalities = m
                .get("architecture")
                .and_then(|a| a.get("input_modalities"));
            if !valid_model("openrouter", id)
                || !has_capability(input_modalities, "image")
                || !has_capability(m.get("supported_parameters"), "tools")
                || id.ends_with(":batch")
            {
                return None;
            }
            let audio = has_capability(input_modalities, "audio");
            Some(RouterModelInfo {
                id: id.to_owned(),
                audio,
            })
        })
        .collect();
    out.sort_by(|a, b| {
        b.audio
            .cmp(&a.audio)
            .then_with(|| a.id.to_ascii_lowercase().cmp(&b.id.to_ascii_lowercase()))
            .then_with(|| b.id.cmp(&a.id))
    });
    out
}

fn is_js_truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0 && !f.is_nan()),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(_)) | Some(Value::Object(_)) => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct MockStorage {
        available: bool,
        backend: Option<&'static str>,
    }

    impl MockStorage {
        fn ok() -> Self {
            Self {
                available: true,
                backend: Some("dpapi"),
            }
        }
    }

    impl SecretStorage for MockStorage {
        fn is_encryption_available(&self) -> bool {
            self.available
        }

        fn selected_storage_backend(&self) -> Option<&str> {
            self.backend
        }

        fn encrypt_string(&self, plaintext: &str) -> Result<Vec<u8>, String> {
            let mut out = b"enc:".to_vec();
            out.extend_from_slice(plaintext.as_bytes());
            Ok(out)
        }

        fn decrypt_string(&self, ciphertext: &[u8]) -> Result<String, String> {
            let raw = ciphertext
                .strip_prefix(b"enc:")
                .ok_or_else(|| "bad ciphertext".to_owned())?;
            String::from_utf8(raw.to_vec()).map_err(|e| e.to_string())
        }
    }

    fn base_prefs(provider: &str, model: &str) -> ProviderPrefs {
        ProviderPrefs {
            provider: provider.to_owned(),
            model: model.to_owned(),
            ..Default::default()
        }
    }

    #[test]
    fn review_level_ask_less_and_listen_rules() {
        let mut cfg = ProviderConfig::default();
        assert_eq!(review_level(&cfg), ReviewMode::Matters);

        cfg.review_mode = Some("clicks".to_owned());
        assert_eq!(review_level(&cfg), ReviewMode::Matters);

        cfg.review_mode = Some("all".to_owned());
        let migrated = ask_less(&cfg);
        assert_eq!(migrated.review_mode.as_deref(), Some("matters"));
        assert_eq!(migrated.asks_less, Some(false));

        let explicit = ask_less(&migrated);
        assert_eq!(explicit, migrated);

        let mut chosen = cfg.clone();
        chosen.asks_less = Some(true);
        assert_eq!(ask_less(&chosen).review_mode.as_deref(), Some("all"));

        let empty = ProviderConfig::default();
        assert!(listens_on_open(
            &empty,
            ListenContext {
                voice_here: true,
                direct: false
            }
        ));
        assert!(!listens_on_open(
            &empty,
            ListenContext {
                voice_here: true,
                direct: true
            }
        ));
        assert!(!listens_on_open(
            &empty,
            ListenContext {
                voice_here: false,
                direct: false
            }
        ));
        let disabled = ProviderConfig {
            voice: Some(false),
            auto_listen: Some(true),
            ..Default::default()
        };
        assert!(!listens_on_open(
            &disabled,
            ListenContext {
                voice_here: true,
                direct: false
            }
        ));

        assert!(!shares_names("gemini"));
        assert!(!shares_names("minicpm"));
        assert!(shares_names("openai"));
        assert!(shares_names("routerlive"));
    }

    #[test]
    fn take_provider_environment_strips_case_insensitively() {
        let mut env = BTreeMap::from([
            ("OPENAI_API_KEY".to_owned(), "sk-1".to_owned()),
            ("openai_api_key".to_owned(), "sk-lower".to_owned()),
            ("Some_Custom_Api_Key".to_owned(), "secret".to_owned()),
            (
                "OPENSKY_CUSTOM_BASE_URL".to_owned(),
                "https://gw.example.com/v1".to_owned(),
            ),
            ("OPENSKY_MODEL".to_owned(), "gpt-custom".to_owned()),
            ("PATH".to_owned(), "/usr/bin".to_owned()),
        ]);

        let taken = take_provider_environment(&mut env);
        assert_eq!(
            taken.get("OPENAI_API_KEY").map(String::as_str),
            Some("sk-1")
        );
        assert_eq!(
            taken.get("OPENSKY_CUSTOM_BASE_URL").map(String::as_str),
            Some("https://gw.example.com/v1")
        );
        assert_eq!(
            taken.get("OPENSKY_MODEL").map(String::as_str),
            Some("gpt-custom")
        );
        assert!(!taken.contains_key("Some_Custom_Api_Key"));
        assert!(!taken.contains_key("PATH"));

        assert_eq!(env.len(), 3);
        assert!(env.contains_key("PATH"));
        assert!(env.contains_key("OPENSKY_CUSTOM_BASE_URL"));
        assert!(env.contains_key("OPENSKY_MODEL"));
    }

    #[test]
    fn available_key_and_model_settings_respect_priority() {
        let mut cfg = ProviderConfig::default();
        let mut env = BTreeMap::from([("DEEPSEEK_API_KEY".to_owned(), "ds".to_owned())]);
        assert_eq!(available_key(&cfg, &env), Some("deepseek"));

        cfg.secrets
            .insert("routerSecret".to_owned(), "saved".to_owned());
        assert_eq!(available_key(&cfg, &env), Some("openrouter"));

        env.insert("GEMINI_API_KEY".to_owned(), "g".to_owned());
        assert_eq!(available_key(&cfg, &env), Some("gemini"));

        cfg.model = Some("llava:7b".to_owned());
        cfg.models
            .insert("openai".to_owned(), "gpt-custom".to_owned());
        env.insert("OPENSKY_MODEL".to_owned(), "rt-env".to_owned());
        let models = model_settings(&cfg, &env);
        assert_eq!(models.get("ollama").map(String::as_str), Some("llava:7b"));
        assert_eq!(models.get("api").map(String::as_str), Some("rt-env"));
        assert_eq!(models.get("openai").map(String::as_str), Some("gpt-custom"));
        assert_eq!(
            models.get("gemini").map(String::as_str),
            Some("gemini-4-live")
        );
    }

    #[test]
    fn valid_model_and_local_validators() {
        assert!(valid_model("here", "qwen3-vl-2b"));
        assert!(!valid_model("here", "other"));
        assert!(valid_model("minicpm", "MiniCPM-o 4.5"));
        assert!(!valid_model("minicpm", "MiniCPM-o 4.0"));
        assert!(valid_model("studio", "Qwen3 VL (2B) + Vision:fast"));
        assert!(!valid_model("studio", "-leading-dash"));
        assert!(valid_model("custom", "@org/model+vision"));
        assert!(!valid_model("custom", "   "));
        assert!(!valid_model("custom", "bad\x00id"));
        assert!(valid_model("openrouter", "openai/gpt-6.1-terra:free"));
        assert!(!valid_model("openrouter", "bad model"));

        assert!(is_local_model("qwen3-vl:2b-instruct"));
        assert!(!is_local_model("qwen3-vl:cloud"));
        assert!(!is_local_model("model-cloud:latest"));
        assert!(is_local_model("mycloudy:7b"));
    }

    #[test]
    fn save_and_read_key_round_trip_and_env_precedence() {
        let storage = MockStorage::ok();
        let env = BTreeMap::from([("OPENAI_API_KEY".to_owned(), "sk-env-123".to_owned())]);

        let mut prefs = base_prefs("openai", "gpt-6.1-terra");
        prefs.key = Some("sk-saved-456".to_owned());
        prefs.language = Some("zh-Hans".to_owned());
        prefs.preferences = "a".repeat(3500);
        prefs.share_controls = true;

        let saved = save_config(&ProviderConfig::default(), &prefs, &storage, &env).unwrap();
        assert_eq!(saved.language.as_deref(), Some("zh-Hans"));
        assert_eq!(saved.preferences.len(), 3000);
        assert!(saved.onboarded);
        assert!(saved.share_controls);
        assert_eq!(saved.entered_keys, vec!["secret"]);
        assert_eq!(
            read_key("openai", &saved, &storage, &env)
                .unwrap()
                .as_deref(),
            Some("sk-saved-456")
        );
        // Shared slot propagates entered-key precedence to `api`.
        assert_eq!(
            read_key("api", &saved, &storage, &env).unwrap().as_deref(),
            Some("sk-saved-456")
        );

        let creds = credentials(&saved, &env);
        assert!(creds["openai"].saved);
        assert_eq!(creds["openai"].env, None);

        let forgotten = forget_key(&saved, "secret");
        assert!(forgotten.entered_keys.is_empty());
        assert_eq!(
            read_key("openai", &forgotten, &storage, &env)
                .unwrap()
                .as_deref(),
            Some("sk-env-123")
        );
    }

    #[test]
    fn save_config_binds_custom_keys_and_resets_state_on_root_change() {
        let storage = MockStorage::ok();
        let env = BTreeMap::from([
            ("OPENSKY_CUSTOM_API_KEY".to_owned(), "env-key".to_owned()),
            (
                "OPENSKY_CUSTOM_BASE_URL".to_owned(),
                "https://gw.example.com/v1/".to_owned(),
            ),
        ]);

        let mut prefs = base_prefs("custom", "@org/vision");
        prefs.base_url = Some("https://gw.example.com/v1/chat/completions/".to_owned());
        prefs.review_mode = Some("never".to_owned());
        prefs.share_controls = true;
        prefs.auto_listen = Some(true);
        prefs.key = Some("custom-secret".to_owned());

        let saved = save_config(&ProviderConfig::default(), &prefs, &storage, &env).unwrap();
        assert_eq!(
            saved.custom_base_url.as_deref(),
            Some("https://gw.example.com/v1")
        );
        assert_eq!(
            read_key("custom", &saved, &storage, &env)
                .unwrap()
                .as_deref(),
            Some("custom-secret")
        );
        let creds = credentials(&saved, &env);
        assert_eq!(
            creds["custom"].env_base_url.as_deref(),
            Some("https://gw.example.com/v1")
        );

        // Tampered base URL refuses to decrypt the bound secret.
        let mut tampered = saved.clone();
        tampered.custom_base_url = Some("https://evil.example.com/v1".to_owned());
        assert_eq!(
            read_key("custom", &tampered, &storage, &env)
                .unwrap()
                .as_deref(),
            Some("")
        );

        // Changing custom root resets reviewMode=never, forgets key, disables shareControls & autoListen.
        let mut changed_prefs = prefs.clone();
        changed_prefs.base_url = Some("https://other.example.com/v1".to_owned());
        changed_prefs.key = None;
        let changed = save_config(&saved, &changed_prefs, &storage, &env).unwrap();
        assert_eq!(changed.review_mode.as_deref(), Some("matters"));
        assert!(changed.slot_value("customSecret").is_none());
        assert!(!changed.share_controls);
        assert_eq!(changed.auto_listen, Some(false));
    }

    #[test]
    fn save_config_validates_key_prefixes_and_encryption_backend() {
        let storage = MockStorage::ok();
        let env = BTreeMap::new();

        let cases = [
            (
                "openai",
                "gpt-6.1-terra",
                "sk-tr-v1-abc",
                "Choose TrustedRouter for this key.",
            ),
            (
                "openai",
                "gpt-6.1-terra",
                "vck_abc",
                "Choose Vercel AI Gateway for this key.",
            ),
            (
                "vercel",
                "openai/gpt-6.1-terra",
                "sk-abc",
                "Use a Vercel AI Gateway API key.",
            ),
            (
                "openai",
                "gpt-6.1-terra",
                "sk-or-v1-abc",
                "Choose OpenRouter for this key.",
            ),
            (
                "deepseek",
                "deepseek-flash",
                "sk-proj-abc",
                "Choose OpenAI for this key.",
            ),
            (
                "openrouter",
                "openai/gpt-6.1-terra",
                "sk-abc",
                "Use an OpenRouter key beginning with sk-or-.",
            ),
            (
                "gemini",
                "gemini-4-live",
                "sk-abc",
                "Use a Gemini API key from Google AI Studio.",
            ),
            (
                "openai",
                "gpt-6.1-terra",
                "AIzaSy123",
                "Choose Google for this key.",
            ),
        ];

        for (provider, model, key, expected) in cases {
            let mut prefs = base_prefs(provider, model);
            prefs.key = Some(key.to_owned());
            let err = save_config(&ProviderConfig::default(), &prefs, &storage, &env).unwrap_err();
            assert_eq!(err.0, expected, "provider={provider} key={key}");
        }

        let basic_text = MockStorage {
            available: true,
            backend: Some("basic_text"),
        };
        let mut prefs = base_prefs("openai", "gpt-6.1-terra");
        prefs.key = Some("sk-proj-valid".to_owned());
        let err = save_config(&ProviderConfig::default(), &prefs, &basic_text, &env).unwrap_err();
        assert_eq!(err.0, "Unlock the system key store or set OPENAI_API_KEY.");

        let mut custom_prefs = base_prefs("custom", "m1");
        custom_prefs.base_url = Some("https://gw.example.com/v1".to_owned());
        custom_prefs.key = Some("k1".to_owned());
        let err =
            save_config(&ProviderConfig::default(), &custom_prefs, &basic_text, &env).unwrap_err();
        assert_eq!(
            err.0,
            "Unlock the system key store or set both OPENSKY_CUSTOM_BASE_URL and OPENSKY_CUSTOM_API_KEY."
        );
    }

    #[test]
    fn save_config_rejects_bad_models_and_disables_auto_listen_on_remove() {
        let storage = MockStorage::ok();
        let env = BTreeMap::new();

        let err = save_config(
            &ProviderConfig::default(),
            &base_prefs("ollama", "qwen3-vl:cloud"),
            &storage,
            &env,
        )
        .unwrap_err();
        assert_eq!(err.0, "Use a locally installed model.");

        let err = save_config(
            &ProviderConfig::default(),
            &base_prefs("gemini", "gemini-4-neon"),
            &storage,
            &env,
        )
        .unwrap_err();
        assert_eq!(err.0, "Select a supported Gemini Live model.");

        let mut prefs = base_prefs("openai", "gpt-6.1-terra");
        prefs.remove = true;
        prefs.auto_listen = Some(true);
        let removed = save_config(&ProviderConfig::default(), &prefs, &storage, &env).unwrap();
        assert_eq!(removed.auto_listen, Some(false));
    }

    #[test]
    fn save_config_chatgpt_speed_and_local_voice_rules() {
        let storage = MockStorage::ok();
        let env = BTreeMap::new();

        let mut prefs = base_prefs("chatgpt", "gpt-5");
        prefs.local_voice = Some(true);
        prefs.speed = Some("ultrafast".to_owned());
        let saved = save_config(&ProviderConfig::default(), &prefs, &storage, &env).unwrap();
        assert!(saved.local_voice);
        assert_eq!(saved.speed.as_deref(), Some("ultrafast"));

        prefs.speed = Some("unknown".to_owned());
        prefs.local_voice = None;
        let saved2 = save_config(&saved, &prefs, &storage, &env).unwrap();
        assert!(saved2.local_voice);
        assert_eq!(saved2.speed.as_deref(), Some(""));
    }

    #[test]
    fn codex_and_router_model_filtering_and_sorting() {
        assert!(!has_capability(Some(&json!("image")), "image"));
        assert!(has_capability(Some(&json!(["text", "image"])), "image"));

        let codex = codex_models(&json!([
            { "model": "hidden-model", "inputModalities": ["image"], "hidden": true },
            { "model": "bad-mod", "inputModalities": "image" },
            { "model": "text-only", "inputModalities": ["text"] },
            { "model": "img-only", "inputModalities": ["image"], "isDefault": false },
            {
                "model": "img-pref",
                "inputModalities": ["image"],
                "isDefault": true,
                "serviceTiers": [
                    { "id": "priority", "name": "Fast" },
                    { "id": "ignored", "name": "Nope" },
                    { "id": "ultrafast" }
                ]
            },
            { "model": "av-model", "inputModalities": ["image", "audio"] }
        ]));
        assert_eq!(codex.len(), 3);
        assert_eq!(codex[0].id, "av-model");
        assert!(codex[0].audio);
        assert_eq!(codex[1].id, "img-pref");
        assert!(codex[1].preferred);
        assert_eq!(
            codex[1].tiers,
            vec![
                ServiceTierInfo {
                    id: "priority".to_owned(),
                    name: "Fast".to_owned()
                },
                ServiceTierInfo {
                    id: "ultrafast".to_owned(),
                    name: "ultrafast".to_owned()
                },
            ]
        );
        assert_eq!(codex[2].id, "img-only");

        let router = router_models(&json!([
            {
                "id": "z/model",
                "architecture": { "input_modalities": ["image"] },
                "supported_parameters": ["tools"]
            },
            {
                "id": "a/model:batch",
                "architecture": { "input_modalities": ["image", "audio"] },
                "supported_parameters": ["tools"]
            },
            {
                "id": "a/model",
                "architecture": { "input_modalities": ["image"] },
                "supported_parameters": ["tools"]
            },
            {
                "id": "b/audio",
                "architecture": { "input_modalities": ["image", "audio"] },
                "supported_parameters": ["tools"]
            },
            {
                "id": "c/no-tools",
                "architecture": { "input_modalities": ["image"] },
                "supported_parameters": "tools"
            }
        ]));
        assert_eq!(
            router,
            vec![
                RouterModelInfo {
                    id: "b/audio".to_owned(),
                    audio: true
                },
                RouterModelInfo {
                    id: "a/model".to_owned(),
                    audio: false
                },
                RouterModelInfo {
                    id: "z/model".to_owned(),
                    audio: false
                },
            ]
        );
    }

    #[test]
    fn truncate_utf16_handles_multibyte_boundaries() {
        let s = "😀a"; // 2 UTF-16 units + 1 UTF-16 unit
        assert_eq!(truncate_utf16(s, 1), "");
        assert_eq!(truncate_utf16(s, 2), "😀");
        assert_eq!(truncate_utf16(s, 3), "😀a");
    }

    #[test]
    fn language_code_excludes_removed_aliases() {
        assert_eq!(language_code(Some("en")), "en");
        assert_eq!(language_code(Some("zh-Hans")), "zh-Hans");
        assert_eq!(language_code(Some("fil")), "fil");
        assert_eq!(language_code(Some("tl")), "auto");
        assert_eq!(language_code(Some("jw")), "auto");
        assert_eq!(language_code(Some("no")), "auto");
        assert_eq!(language_code(Some("xx-invalid")), "auto");
    }
}
