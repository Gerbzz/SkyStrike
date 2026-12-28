//! Pure logic for launching the local brain, validating/scrubbing brain URLs,
//! redacting credentials, and rotating brain log files.
//!
//! Clean-room Rust 2024 port of Freefall's `FreefallCore/BrainLaunch.swift` and
//! `FreefallCore/BrainLogs.swift`. Reuses [`crate::types::AgentMode`] and the
//! owner-proof primitives in [`crate::ff_c_owner`].

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::fmt::{self, Write};
use std::fs;
use std::hash::Hasher;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::types::AgentMode;

/// Environment variable from which the brain reads its per-launch owner token.
pub const OWNER_TOKEN_ENV: &str = crate::ff_c_owner::TOKEN_ENV;

/// Role signing an owner proof (`freefall owner app\n` / `freefall owner brain\n`).
pub use crate::ff_c_owner::Role as OwnerRole;

/// Relative directory inside the macOS app bundle containing the bundled brain.
pub const BUNDLED_BRAIN_DIR: &str = "Contents/Resources/brain";

/// Isolation/runtime flags passed to the bundled Python interpreter.
pub const BUNDLED_FLAGS: &[&str] = &["-I", "-B", "-u"];

/// Message shown when auto-start is enabled but the brain Freefall started is missing.
pub const OWN_BRAIN_MISSING_NOTE: &str = "The brain Freefall started is not running, so Freefall did not connect. Retry, or to use a brain you started yourself, turn off Start the brain automatically in Settings > Brain.";

/// Message shown when no brain executable can be located.
pub const NOT_INSTALLED_MESSAGE: &str =
    "Freefall could not find its brain. In the Freefall folder, run: make app";

/// Number of rotated previous log files kept next to the current brain log.
pub const LOGS_KEPT: usize = 3;

/// Default local Whisper STT spec name.
pub const VOICE_LOCAL_STT: &str = "whisper-local";

/// Default local Whisper server URL.
pub const VOICE_LOCAL_URL: &str = "http://127.0.0.1:8178/v1";

/// Supported UI language codes and English labels for Whisper STT.
pub const VOICE_LANGUAGES: &[(&str, &str)] = &[
    ("", "Detect automatically"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("pt", "Portuguese (Brazil)"),
    ("ar", "Arabic"),
    ("hi", "Hindi"),
    ("zh", "Chinese"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("ru", "Russian"),
];

/// Known on-device speech model IDs matching `LocalSpeechModel.all`.
pub const LOCAL_SPEECH_MODEL_IDS: &[&str] = &[
    "parakeet:v3",
    "canary:180m-flash",
    "whisper:small",
    "whisper:turbo",
];

/// A provider offered in the UI, with its brain vendor prefix and key name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Provider {
    pub name: &'static str,
    pub vendor: &'static str,
    pub key_account: Option<&'static str>,
    pub default_model: &'static str,
    pub key_hint: &'static str,
}

impl Provider {
    /// True for the scripted Demo model (replays a fixed script without looking at the screen).
    pub fn scripted(&self) -> bool {
        self.vendor == "fake"
    }
}

/// Ordered list of all providers the app offers.
pub const PROVIDERS: &[Provider] = &[
    Provider {
        name: "OpenRouter",
        vendor: "openrouter",
        key_account: Some("OPENROUTER_API_KEY"),
        default_model: "anthropic/claude-haiku-5.5",
        key_hint: "One key for many models: openrouter.ai/keys",
    },
    Provider {
        name: "OpenAI",
        vendor: "openai",
        key_account: Some("OPENAI_API_KEY"),
        default_model: "gpt-6-luna",
        key_hint: "platform.openai.com/api-keys",
    },
    Provider {
        name: "Anthropic",
        vendor: "anthropic",
        key_account: Some("ANTHROPIC_API_KEY"),
        default_model: "claude-haiku-5-5",
        key_hint: "console.anthropic.com/settings/keys",
    },
    Provider {
        name: "Gemini",
        vendor: "gemini",
        key_account: Some("GEMINI_API_KEY"),
        default_model: "gemini-3.1-flash-lite",
        key_hint: "aistudio.google.com/apikey",
    },
    Provider {
        name: "DeepSeek",
        vendor: "deepseek",
        key_account: Some("DEEPSEEK_API_KEY"),
        default_model: "deepseek-flash",
        key_hint: "platform.deepseek.com/api_keys",
    },
    Provider {
        name: "Local",
        vendor: "ollama",
        key_account: None,
        default_model: "qwen3-vl:4b-instruct",
        key_hint: "Runs on this Mac with Ollama, no key needed",
    },
    Provider {
        name: "ChatGPT plan",
        vendor: "chatgpt",
        key_account: None,
        default_model: "default",
        key_hint: "Uses your own Codex CLI (codex login), no API key",
    },
    Provider {
        name: "Demo",
        vendor: "fake",
        key_account: None,
        default_model: "demo",
        key_hint: "A scripted model for a first look: no key, no network",
    },
];

/// What a change of provider, model, or key does to a running setup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SettingsChange {
    /// Nothing is connected (first run): the next connect uses the new settings.
    Nothing,
    /// A brain someone else started: reopen the session (re-applies mode; Demo = dry run).
    Reconnect,
    /// The brain the app started: stop and restart it with the new model and keys.
    Restart,
}

/// Determines what action a settings change requires.
pub fn settings_change(brain_running: bool, session_open: bool) -> SettingsChange {
    if brain_running {
        SettingsChange::Restart
    } else if session_open {
        SettingsChange::Reconnect
    } else {
        SettingsChange::Nothing
    }
}

/// Returns the mode a session really gets.
///
/// The Demo model is always dry-run or Guide (which never acts), and Drive
/// requires explicit consent (otherwise falls back to Background).
pub fn effective_mode(requested: AgentMode, provider_name: &str, drive_consent: bool) -> AgentMode {
    if provider_named(provider_name).scripted() {
        return if requested == AgentMode::Guide {
            AgentMode::Guide
        } else {
            AgentMode::DryRun
        };
    }
    if requested == AgentMode::Drive && !drive_consent {
        return AgentMode::Background;
    }
    requested
}

/// Looks up a provider by name (case-insensitive), falling back to the first provider (`OpenRouter`).
pub fn provider_named(name: &str) -> &'static Provider {
    PROVIDERS
        .iter()
        .find(|p| p.name.eq_ignore_ascii_case(name))
        .unwrap_or(&PROVIDERS[0])
}

/// Every Keychain account name the app can store.
pub fn key_accounts() -> Vec<&'static str> {
    PROVIDERS.iter().filter_map(|p| p.key_account).collect()
}

/// The Keychain accounts handed to a brain the app starts: the selected provider's
/// key, the Live model's key (if mapped), and `OPENAI_API_KEY` (used for STT and
/// the safety checker). Deduplicated in insertion order.
pub fn brain_key_accounts(provider_name: &str, live_provider: &str) -> Vec<&'static str> {
    let live_vendor = live_provider.split(':').next().unwrap_or("");
    let live_key = if live_vendor.eq_ignore_ascii_case("gemini-live")
        || live_vendor.eq_ignore_ascii_case("gemini")
        || live_vendor.eq_ignore_ascii_case("gemini-duplex")
    {
        Some("GEMINI_API_KEY")
    } else if live_vendor.eq_ignore_ascii_case("openai-realtime")
        || live_vendor.eq_ignore_ascii_case("realtime")
        || live_vendor.eq_ignore_ascii_case("openai")
    {
        Some("OPENAI_API_KEY")
    } else {
        None
    };
    let mut out = Vec::with_capacity(3);
    for account in [
        provider_named(provider_name).key_account,
        live_key,
        Some("OPENAI_API_KEY"),
    ]
    .into_iter()
    .flatten()
    {
        if !out.contains(&account) {
            out.push(account);
        }
    }
    out
}

/// True when `name` is an inherited model API key env var (`*_API_KEY` or any
/// known Keychain account name, case-insensitively).
pub fn is_inherited_api_key_env(name: &str) -> bool {
    (name.len() >= 8 && name.as_bytes()[name.len() - 8..].eq_ignore_ascii_case(b"_API_KEY"))
        || PROVIDERS
            .iter()
            .filter_map(|p| p.key_account)
            .any(|acct| acct.eq_ignore_ascii_case(name))
}

/// Builds the child environment for a brain started by the app:
/// - strips inherited model API keys and any inherited `FREEFALL_OWNER_TOKEN`
/// - injects non-empty keys from `keys`
/// - sets `FREEFALL_OWNER_TOKEN` if `owner_token` is provided
/// - sets `FREEFALL_APP_KEYS` (sorted comma-separated names, never values),
///   `FREEFALL_EXIT_WITH_APP=1`, and `PYTHONUNBUFFERED=1`.
pub fn child_environment(
    base: &HashMap<String, String>,
    keys: &HashMap<String, String>,
    owner_token: Option<&str>,
) -> HashMap<String, String> {
    let mut env = HashMap::with_capacity(base.len() + keys.len() + 4);
    for (k, v) in base {
        if !is_inherited_api_key_env(k) && k.as_str() != OWNER_TOKEN_ENV {
            env.insert(k.clone(), v.clone());
        }
    }

    let mut given_names: Vec<&str> = Vec::with_capacity(keys.len());
    for (k, v) in keys {
        if !v.is_empty() {
            env.insert(k.clone(), v.clone());
            given_names.push(k.as_str());
        }
    }
    given_names.sort_unstable();

    if let Some(token) = owner_token {
        env.insert(OWNER_TOKEN_ENV.to_string(), token.to_string());
    }
    env.insert("FREEFALL_APP_KEYS".to_string(), given_names.join(","));
    env.insert("FREEFALL_EXIT_WITH_APP".to_string(), "1".to_string());
    env.insert("PYTHONUNBUFFERED".to_string(), "1".to_string());
    env
}

/// Generates a fresh 32-byte cryptographically random owner token as 64 lowercase hex chars.
pub fn new_owner_token() -> Result<String, String> {
    crate::ff_c_owner::random_hex()
}

/// Computes lowercase hex `HMAC-SHA256(token, role + nonce)`.
pub fn owner_proof(token: &str, role: OwnerRole, nonce: &str) -> String {
    crate::ff_c_owner::proof(token, role, nonce)
}

/// Constant-time comparison of two proof strings.
pub fn proofs_match(a: &str, b: &str) -> bool {
    crate::ff_c_owner::matches(a, b)
}

/// Message shown when another program holds the port of the brain the app would start.
pub fn foreign_listener_note(url: &str) -> String {
    let place = local_endpoint(url)
        .map(|(_, port)| format!("port {port}"))
        .unwrap_or_else(|| "the brain's port".to_string());
    format!(
        "A Freefall brain this app did not start is using {place}, so Freefall did not connect to it. Quit that brain, or to use a brain you started yourself, turn off Start the brain automatically in Settings > Brain."
    )
}

/// Message shown when `port` and the next `count` ports are occupied by other programs.
pub fn ports_taken_message(port: u16, count: usize) -> String {
    format!(
        "Port {port} and the next {count} are used by other programs (not a Freefall brain), so Freefall's brain could not start. Quit one of them (to see which: lsof -nP -iTCP:{port} -sTCP:LISTEN), or set another port in Settings > Brain."
    )
}

/// In-memory fingerprint of the non-empty keys a brain was started with.
pub fn fingerprint(keys: &HashMap<String, String>) -> u64 {
    let mut entries: Vec<(&str, &str)> = Vec::with_capacity(keys.len());
    for (k, v) in keys {
        if !v.is_empty() {
            entries.push((k.as_str(), v.as_str()));
        }
    }
    entries.sort_unstable_by_key(|(k, _)| *k);

    let mut hasher = DefaultHasher::new();
    for (k, v) in entries {
        hasher.write_usize(k.len());
        hasher.write(k.as_bytes());
        hasher.write_usize(v.len());
        hasher.write(v.as_bytes());
    }
    hasher.finish()
}

/// Plain-English note when talking to a brain the app did not start.
///
/// The URL is shown only in display form (no userinfo, query, or fragment).
pub fn external_brain_note(brain_url: &str, provider_name: &str, key_saved: bool) -> String {
    let provider = provider_named(provider_name);
    let parsed = BrainUrl::parse(brain_url.trim());
    let mut note = String::new();
    if let Some(ref url) = parsed
        && let Some(remote) = remote_note(url)
    {
        note.push_str(&remote);
        note.push(' ');
    }
    let shown = parsed
        .as_ref()
        .map(display_url)
        .unwrap_or_else(|| "the address in Settings > Brain".to_string());
    note.push_str(&format!("Using the brain already running at {shown}."));
    if let Some(account) = provider.key_account
        && key_saved
    {
        note.push_str(&format!(
            " Your {} key is saved in Freefall, but this brain was started outside the app and uses its own environment ({account}).",
            provider.name
        ));
    }
    note
}

/// Every Keychain account a key may be saved under (known providers, Live keys, and `stored`).
pub fn every_key_account(stored: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for account in key_accounts()
        .into_iter()
        .chain(["GEMINI_API_KEY", "OPENAI_API_KEY"])
        .chain(stored.iter().copied())
    {
        if !account.is_empty() && !out.iter().any(|existing| existing == account) {
            out.push(account.to_string());
        }
    }
    out
}

/// Plain-English `ollama pull` instruction for the Local provider.
pub fn local_pull_hint(model: &str) -> String {
    let m = model.trim();
    let local = provider_named("Local");
    let name = if m.is_empty() { local.default_model } else { m };
    let size = if name == local.default_model {
        " (a 3.3 GB download)"
    } else {
        ""
    };
    format!(
        "Ollama on this Mac. No key, no cloud. Install Ollama, then run ollama pull {name} once in Terminal{size}. Freefall never downloads it for you."
    )
}

/// Formats `<vendor>:<model>`, falling back to the provider's default model when blank.
pub fn spec(provider_name: &str, model: &str) -> String {
    let provider = provider_named(provider_name);
    let m = model.trim();
    let chosen = if m.is_empty() {
        provider.default_model
    } else {
        m
    };
    format!("{}:{chosen}", provider.vendor)
}

// ---------------------------------------------------------------------------
// Redaction
// ---------------------------------------------------------------------------

const REDACTED: &str = "[redacted]";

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

const QUERY_SECRET_KEYS: &[&str] = &[
    "x-amz-security-token",
    "x-goog-credential",
    "x-amz-credential",
    "x-goog-signature",
    "x-amz-signature",
    "access_token",
    "access-token",
    "accesstoken",
    "signature",
    "api_key",
    "api-key",
    "apikey",
    "secret",
    "token",
    "key",
    "sig",
];

const HEADER_SECRET_KEYS: &[&str] = &[
    "x-goog-api-key",
    "authorization",
    "access_token",
    "access-token",
    "accesstoken",
    "x-api-key",
    "api_key",
    "api-key",
    "apikey",
];

const KV_SECRET_KEYS: &[&str] = &[
    "sharedaccesssignature",
    "sharedaccesskey",
    "accountkey",
    "signature",
];

/// Scrubs `user:password@` from URLs (from first `://` to last `@` per whitespace-free token).
pub fn scrub_url_credentials(text: &str) -> String {
    if !text.contains("://") {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut tok_start: Option<usize> = None;

    let flush = |start: usize, end: usize, dst: &mut String| {
        let tok = &text[start..end];
        if let Some(scheme_pos) = tok.find("://") {
            let scheme_end = scheme_pos + 3;
            if let Some(at_pos) = tok.rfind('@')
                && at_pos > scheme_end
            {
                dst.push_str(&tok[..scheme_end]);
                dst.push_str(REDACTED);
                dst.push_str(&tok[at_pos..]);
                return;
            }
        }
        dst.push_str(tok);
    };

    for (idx, ch) in text.char_indices() {
        if ch.is_whitespace() {
            if let Some(start) = tok_start.take() {
                flush(start, idx, &mut out);
            }
            out.push(ch);
        } else if tok_start.is_none() {
            tok_start = Some(idx);
        }
    }
    if let Some(start) = tok_start {
        flush(start, text.len(), &mut out);
    }
    out
}

/// Scrubs explicit `secrets` (length >= 8, longest first), URL credentials, and
/// common API key / authorization / signed-URL token shapes.
pub fn redact(text: &str, secrets: &[&str]) -> String {
    let mut t = text.to_string();

    if !secrets.is_empty() {
        let mut unique: Vec<&str> = secrets
            .iter()
            .copied()
            .filter(|s| s.chars().count() >= 8)
            .collect();
        unique.sort_unstable_by(|a, b| {
            b.chars()
                .count()
                .cmp(&a.chars().count())
                .then_with(|| a.cmp(b))
        });
        unique.dedup();
        for secret in unique {
            if t.contains(secret) {
                t = t.replace(secret, REDACTED);
            }
        }
    }

    t = scrub_url_credentials(&t);
    t = redact_bearer_or_basic(&t);
    t = redact_auth_scheme(&t);
    t = redact_authorization_unknown_scheme(&t);
    t = redact_query_params(&t);
    t = redact_header_keys(&t);
    t = redact_kv_secrets(&t);
    t = redact_prefixed_tokens(&t);
    t
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_word_boundary_before(s: &str, idx: usize) -> bool {
    idx == 0 || !is_word_byte(s.as_bytes()[idx - 1])
}

fn is_word_boundary_after(s: &str, idx: usize) -> bool {
    idx >= s.len() || !is_word_byte(s.as_bytes()[idx])
}

fn match_ascii_ci(s: &str, idx: usize, pat: &str) -> Option<usize> {
    let end = idx + pat.len();
    if end > s.len() || !s.is_char_boundary(end) {
        return None;
    }
    s.as_bytes()[idx..end]
        .eq_ignore_ascii_case(pat.as_bytes())
        .then_some(end)
}

fn match_any_ci(s: &str, idx: usize, pats: &[&str]) -> Option<usize> {
    pats.iter().find_map(|p| match_ascii_ci(s, idx, p))
}

fn match_auth_scheme_ci(s: &str, idx: usize) -> Option<usize> {
    if let Some(end) = match_any_ci(s, idx, AUTH_SCHEMES) {
        return Some(end);
    }
    let after_prefix = match_ascii_ci(s, idx, "scram-sha-")?;
    let bytes = s.as_bytes();
    let mut end = after_prefix;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    (end > after_prefix).then_some(end)
}

fn skip_whitespace(s: &str, idx: usize) -> usize {
    for (off, ch) in s[idx..].char_indices() {
        if !ch.is_whitespace() {
            return idx + off;
        }
    }
    s.len()
}

fn take_while_char(s: &str, idx: usize, mut pred: impl FnMut(char) -> bool) -> (usize, usize) {
    let mut count = 0;
    let mut end = idx;
    for (off, ch) in s[idx..].char_indices() {
        if !pred(ch) {
            break;
        }
        count += 1;
        end = idx + off + ch.len_utf8();
    }
    (end, count)
}

fn is_token_value_stop(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '"' | '\'' | ',' | ';' | '&' | '}')
}

fn is_bearer_token_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '~' | '+' | '/' | '=' | '-')
}

fn match_key_sep_prefix(s: &str, idx: usize, keys: &[&str], allow_colon: bool) -> Option<usize> {
    let mut pos = match_any_ci(s, idx, keys)?;
    if s[pos..].starts_with('"') {
        pos += 1;
    }
    pos = skip_whitespace(s, pos);
    let bytes = s.as_bytes();
    if pos >= bytes.len() {
        return None;
    }
    let sep = bytes[pos];
    if sep == b'=' || (allow_colon && sep == b':') {
        pos += 1;
    } else {
        return None;
    }
    pos = skip_whitespace(s, pos);
    if s[pos..].starts_with('"') {
        pos += 1;
    }
    Some(pos)
}

fn starts_with_known_auth_scheme(s: &str, idx: usize) -> bool {
    let end = match_any_ci(s, idx, &["bearer", "basic"]).or_else(|| match_auth_scheme_ci(s, idx));
    end.is_some_and(|e| is_word_boundary_after(s, e))
}

fn redact_bearer_or_basic(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        if is_word_boundary_before(input, i)
            && let Some(kw_end) = match_any_ci(input, i, &["bearer", "basic"])
        {
            let val_start = skip_whitespace(input, kw_end);
            if val_start > kw_end {
                let (val_end, count) = take_while_char(input, val_start, is_bearer_token_char);
                if count >= 6 {
                    out.push_str(&input[i..kw_end]);
                    out.push(' ');
                    out.push_str(REDACTED);
                    i = val_end;
                    continue;
                }
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_auth_scheme(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        if let Some(after_prefix) = match_key_sep_prefix(input, i, &["authorization"], true)
            && let Some(scheme_end) = match_auth_scheme_ci(input, after_prefix)
        {
            let val_start = skip_whitespace(input, scheme_end);
            if val_start > scheme_end {
                let (val_end, count) =
                    take_while_char(input, val_start, |c| !is_token_value_stop(c));
                if count >= 6 {
                    out.push_str(&input[i..val_start]);
                    out.push_str(REDACTED);
                    i = val_end;
                    continue;
                }
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_authorization_unknown_scheme(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        if let Some(after_prefix) = match_key_sep_prefix(input, i, &["authorization"], true) {
            let look = skip_whitespace(input, after_prefix);
            if !starts_with_known_auth_scheme(input, look) {
                let (val_end, count) = take_while_char(input, after_prefix, |c| {
                    !matches!(c, '\r' | '\n' | '"' | '\'')
                });
                if count >= 1 {
                    out.push_str(&input[i..after_prefix]);
                    out.push_str(REDACTED);
                    i = val_end;
                    continue;
                }
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_query_params(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        let b = input.as_bytes()[i];
        if matches!(b, b'?' | b'&' | b';')
            && let Some(key_end) = match_any_ci(input, i + 1, QUERY_SECRET_KEYS)
            && input[key_end..].starts_with('=')
        {
            let val_start = key_end + 1;
            let (val_end, count) = take_while_char(input, val_start, |c| {
                !c.is_whitespace() && !matches!(c, '&' | '"' | '\'' | '<' | '>')
            });
            if count >= 1 {
                out.push_str(&input[i..val_start]);
                out.push_str(REDACTED);
                i = val_end;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_header_keys(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        if let Some(after_prefix) = match_key_sep_prefix(input, i, HEADER_SECRET_KEYS, true)
            && !starts_with_known_auth_scheme(input, after_prefix)
        {
            let (val_end, count) =
                take_while_char(input, after_prefix, |c| !is_token_value_stop(c));
            if count >= 6 {
                out.push_str(&input[i..after_prefix]);
                out.push_str(REDACTED);
                i = val_end;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_kv_secrets(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        if is_word_boundary_before(input, i)
            && let Some(after_prefix) = match_key_sep_prefix(input, i, KV_SECRET_KEYS, false)
        {
            let (val_end, count) =
                take_while_char(input, after_prefix, |c| !is_token_value_stop(c));
            if count >= 6 {
                out.push_str(&input[i..after_prefix]);
                out.push_str(REDACTED);
                i = val_end;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn match_prefixed_token(s: &str, idx: usize) -> Option<usize> {
    if !is_word_boundary_before(s, idx) {
        return None;
    }
    let rest = &s[idx..];
    if let Some(after) = rest.strip_prefix("sk-") {
        let (end, count) = take_while_char(after, 0, |c| {
            c.is_ascii_alphanumeric() || c == '_' || c == '-'
        });
        if count >= 8 {
            return Some(idx + 3 + end);
        }
    }
    if let Some(after) = rest.strip_prefix("gsk_") {
        let (end, count) = take_while_char(after, 0, |c| c.is_ascii_alphanumeric());
        if count >= 16 {
            return Some(idx + 4 + end);
        }
    }
    if let Some(after) = rest.strip_prefix("xai-") {
        let (end, count) = take_while_char(after, 0, |c| c.is_ascii_alphanumeric());
        if count >= 16 {
            return Some(idx + 4 + end);
        }
    }
    if let Some(after) = rest.strip_prefix("xox") {
        let bytes = after.as_bytes();
        if bytes.len() >= 2
            && matches!(bytes[0], b'a' | b'b' | b'p' | b'o' | b's' | b'r')
            && bytes[1] == b'-'
        {
            let tail = &after[2..];
            let (end, count) = take_while_char(tail, 0, |c| c.is_ascii_alphanumeric() || c == '-');
            if count >= 8 {
                return Some(idx + 5 + end);
            }
        }
    }
    if let Some(after) = rest.strip_prefix("vck_") {
        let (end, count) = take_while_char(after, 0, |c| {
            c.is_ascii_alphanumeric() || c == '_' || c == '-'
        });
        if count >= 16 {
            return Some(idx + 4 + end);
        }
    }
    if let Some(after) = rest.strip_prefix("AIza") {
        let (end, count) = take_while_char(after, 0, |c| {
            c.is_ascii_alphanumeric() || c == '_' || c == '-'
        });
        if count >= 30 {
            return Some(idx + 4 + end);
        }
    }
    if let Some(after) = rest.strip_prefix("eyJ") {
        let is_jwt_part = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
        let (end1, c1) = take_while_char(after, 0, is_jwt_part);
        if c1 >= 8 && after[end1..].starts_with('.') {
            let after1 = &after[end1 + 1..];
            let (end2, c2) = take_while_char(after1, 0, is_jwt_part);
            if c2 >= 4 && after1[end2..].starts_with('.') {
                let after2 = &after1[end2 + 1..];
                let (end3, c3) = take_while_char(after2, 0, is_jwt_part);
                if c3 >= 4 {
                    return Some(idx + 3 + end1 + 1 + end2 + 1 + end3);
                }
            }
        }
    }
    None
}

fn redact_prefixed_tokens(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        if let Some(end) = match_prefixed_token(input, i) {
            out.push_str(REDACTED);
            i = end;
            continue;
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

// ---------------------------------------------------------------------------
// Brain URL parsing & security policy
// ---------------------------------------------------------------------------

/// Where a brain URL points. Screen frames go to that machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HostKind {
    /// This machine: `127.0.0.0/8`, `::1`, `localhost`.
    Loopback,
    /// Private IP literal (`10/8`, `172.16/12`, `192.168/16`, `169.254/16`, `fc00::/7`, `fe80::/10`)
    /// or mDNS name ending in `.local`.
    Lan,
    /// Anything else.
    Remote,
}

/// Classifies a host string (optionally bracketed IPv6, optional trailing dot).
pub fn host_kind(raw_host: &str) -> HostKind {
    let mut host = raw_host;
    if let Some(inner) = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')) {
        host = inner;
    }
    if let Some(stripped) = host.strip_suffix('.') {
        host = stripped;
    }
    if host.eq_ignore_ascii_case("localhost") || host == "::1" || host == "0:0:0:0:0:0:0:1" {
        return HostKind::Loopback;
    }
    if let Some(o) = ipv4_octets(host) {
        return match (o[0], o[1]) {
            (127, _) => HostKind::Loopback,
            (10, _) | (192, 168) | (169, 254) => HostKind::Lan,
            (172, 16..=31) => HostKind::Lan,
            _ => HostKind::Remote,
        };
    }
    if host.contains(':') {
        let head = host.split(':').next().unwrap_or("");
        let head = if head.is_empty() { "0" } else { head };
        if let Ok(first) = u16::from_str_radix(head, 16)
            && (first & 0xFE00 == 0xFC00 || first & 0xFFC0 == 0xFE80)
        {
            return HostKind::Lan;
        }
        return HostKind::Remote;
    }
    if host.len() > ".local".len()
        && host.as_bytes()[host.len() - ".local".len()..].eq_ignore_ascii_case(b".local")
        && host
            .chars()
            .all(|c| c.is_alphanumeric() || c == '-' || c == '.')
    {
        return HostKind::Lan;
    }
    HostKind::Remote
}

/// Strict dotted-quad IPv4 parser (rejects shorthand like `127.1`, hex `0x7f.0.0.1`, leading zeros).
pub fn ipv4_octets(host: &str) -> Option<[u8; 4]> {
    let mut parts = host.split('.');
    let mut out = [0u8; 4];
    for slot in &mut out {
        let part = parts.next()?;
        if part.is_empty()
            || part.len() > 3
            || !part.bytes().all(|b| b.is_ascii_digit())
            || (part.len() > 1 && part.starts_with('0'))
        {
            return None;
        }
        *slot = part.parse().ok()?;
    }
    if parts.next().is_some() {
        return None;
    }
    Some(out)
}

/// Parsed absolute URL used by brain URL policy and redaction logic.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BrainUrl {
    raw: String,
    scheme: String,
    user: Option<String>,
    password: Option<String>,
    host: String,
    host_bracketed: bool,
    port: Option<u16>,
    path: String,
    query: Option<String>,
    fragment: Option<String>,
}

impl BrainUrl {
    /// Parses an absolute `scheme://host[:port][/path][?query][#fragment]` URL.
    pub fn parse(input: &str) -> Option<Self> {
        if input.is_empty() || input.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return None;
        }
        let scheme_sep = input.find("://")?;
        let scheme_raw = &input[..scheme_sep];
        if !is_valid_scheme(scheme_raw) {
            return None;
        }
        let scheme = scheme_raw.to_ascii_lowercase();
        let after_scheme = &input[scheme_sep + 3..];

        let (before_frag, fragment) = match after_scheme.find('#') {
            Some(pos) => (
                &after_scheme[..pos],
                Some(after_scheme[pos + 1..].to_string()),
            ),
            None => (after_scheme, None),
        };
        let (before_query, query) = match before_frag.find('?') {
            Some(pos) => (
                &before_frag[..pos],
                Some(before_frag[pos + 1..].to_string()),
            ),
            None => (before_frag, None),
        };
        let (authority, path) = match before_query.find('/') {
            Some(pos) => (&before_query[..pos], before_query[pos..].to_string()),
            None => (before_query, String::new()),
        };

        let (userinfo, hostport) = match authority.rfind('@') {
            Some(pos) => (Some(&authority[..pos]), &authority[pos + 1..]),
            None => (None, authority),
        };
        let (user, password) = match userinfo {
            Some(ui) => match ui.find(':') {
                Some(pos) => (Some(ui[..pos].to_string()), Some(ui[pos + 1..].to_string())),
                None => (Some(ui.to_string()), None),
            },
            None => (None, None),
        };

        let (host, host_bracketed, port) = parse_host_port(hostport)?;
        if host.is_empty() {
            return None;
        }

        Some(Self {
            raw: input.to_string(),
            scheme,
            user,
            password,
            host,
            host_bracketed,
            port,
            path,
            query,
            fragment,
        })
    }

    pub fn as_str(&self) -> &str {
        &self.raw
    }

    pub fn scheme(&self) -> &str {
        &self.scheme
    }

    pub fn user(&self) -> Option<&str> {
        self.user.as_deref()
    }

    pub fn password(&self) -> Option<&str> {
        self.password.as_deref()
    }

    /// Host without surrounding IPv6 brackets.
    pub fn host(&self) -> &str {
        &self.host
    }

    pub fn port(&self) -> Option<u16> {
        self.port
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn query(&self) -> Option<&str> {
        self.query.as_deref()
    }

    pub fn fragment(&self) -> Option<&str> {
        self.fragment.as_deref()
    }
}

impl fmt::Display for BrainUrl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.raw)
    }
}

fn is_valid_scheme(s: &str) -> bool {
    let mut bytes = s.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    first.is_ascii_alphabetic()
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
}

fn parse_host_port(hostport: &str) -> Option<(String, bool, Option<u16>)> {
    if let Some(after_open) = hostport.strip_prefix('[') {
        let close = after_open.find(']')?;
        let host = &after_open[..close];
        let rest = &after_open[close + 1..];
        let port = if rest.is_empty() {
            None
        } else {
            let port_str = rest.strip_prefix(':')?;
            Some(parse_port(port_str)?)
        };
        return Some((host.to_string(), true, port));
    }

    if let Some(colon) = hostport.find(':') {
        // Unbracketed multi-colon host is not a valid host:port.
        if hostport[colon + 1..].contains(':') {
            return None;
        }
        let host = &hostport[..colon];
        let port = parse_port(&hostport[colon + 1..])?;
        Some((host.to_string(), false, Some(port)))
    } else {
        Some((hostport.to_string(), false, None))
    }
}

fn parse_port(port_str: &str) -> Option<u16> {
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let port: u16 = port_str.parse().ok()?;
    (port >= 1).then_some(port)
}

fn percent_decode(s: &str) -> Option<String> {
    if !s.contains('%') {
        return Some(s.to_string());
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).ok()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Outcome of validating a brain URL from Settings > Brain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UrlCheck {
    Ok(BrainUrl),
    /// Not an absolute `ws://` or `wss://` URL with a valid host/port and no fragment.
    Invalid,
    /// Plain `ws://` to a LAN address the user has not allowed yet.
    PlainLanNotAllowed {
        host: String,
    },
    /// Plain `ws://` to an address outside this machine and the local network.
    PlainRemote,
}

/// Validates a brain WebSocket URL.
///
/// Plain `ws://` is allowed only for loopback, or for the single LAN host
/// matching `allowed_lan_host` (case-insensitively). Everything else requires `wss://`.
pub fn check_session_url(value: &str, allowed_lan_host: Option<&str>) -> UrlCheck {
    let trimmed = value.trim();
    let Some(url) = BrainUrl::parse(trimmed) else {
        return UrlCheck::Invalid;
    };
    if !matches!(url.scheme(), "ws" | "wss") || url.fragment().is_some() {
        return UrlCheck::Invalid;
    }
    if url.scheme() == "wss" {
        return UrlCheck::Ok(url);
    }
    match host_kind(url.host()) {
        HostKind::Loopback => UrlCheck::Ok(url),
        HostKind::Lan => {
            let allowed = allowed_lan_host.is_some_and(|a| a.eq_ignore_ascii_case(url.host()));
            if allowed {
                UrlCheck::Ok(url)
            } else {
                UrlCheck::PlainLanNotAllowed {
                    host: url.host().to_string(),
                }
            }
        }
        HostKind::Remote => UrlCheck::PlainRemote,
    }
}

/// Returns the parsed WebSocket URL when [`check_session_url`] accepts it.
pub fn session_url(value: &str, allowed_lan_host: Option<&str>) -> Option<BrainUrl> {
    match check_session_url(value, allowed_lan_host) {
        UrlCheck::Ok(url) => Some(url),
        _ => None,
    }
}

/// Plain-English explanation for a refused URL. Never repeats the URL.
pub fn refusal(check: &UrlCheck) -> Option<String> {
    match check {
        UrlCheck::Ok(_) => None,
        UrlCheck::Invalid => {
            Some("Enter a valid ws:// or wss:// address in Settings > Brain.".to_string())
        }
        UrlCheck::PlainLanNotAllowed { host } => Some(format!(
            "Plain ws:// sends your screen unencrypted. To use the brain at {host} on your network, allow it in Settings > Brain, or use wss://."
        )),
        UrlCheck::PlainRemote => Some(
            "Plain ws:// works only for this Mac or a local network address you allow. Use wss:// for a brain on another machine."
                .to_string(),
        ),
    }
}

/// Formats `url` for display: scheme, host, optional port, and path only.
/// User name, password, query, and fragment are stripped.
pub fn display_url(url: &BrainUrl) -> String {
    let mut out =
        String::with_capacity(url.scheme().len() + url.host().len() + url.path().len() + 11);
    out.push_str(url.scheme());
    out.push_str("://");
    if url.host_bracketed {
        out.push('[');
        out.push_str(url.host());
        out.push(']');
    } else {
        out.push_str(url.host());
    }
    if let Some(port) = url.port() {
        let _ = write!(&mut out, ":{port}");
    }
    out.push_str(url.path());
    out
}

/// Visible notice when screen frames leave this machine; `None` for loopback.
pub fn remote_note(url: &BrainUrl) -> Option<String> {
    let place = match url.port() {
        Some(port) => format!("{}:{port}", url.host()),
        None => url.host().to_string(),
    };
    match host_kind(url.host()) {
        HostKind::Loopback => None,
        HostKind::Lan => Some(format!(
            "Your screen frames go to another machine on your network ({place})."
        )),
        HostKind::Remote => Some(format!(
            "Your screen frames go to another machine ({place})."
        )),
    }
}

/// Parts of `url` that may contain credentials: user, password, fragment, and
/// every query value (both percent-encoded and percent-decoded forms).
pub fn url_secrets(url: &BrainUrl) -> Vec<String> {
    let mut out = Vec::new();
    let mut push = |raw: &str| {
        if !raw.is_empty() {
            if let Some(decoded) = percent_decode(raw)
                && !decoded.is_empty()
            {
                out.push(decoded);
            }
            out.push(raw.to_string());
        }
    };
    if let Some(u) = url.user() {
        push(u);
    }
    if let Some(p) = url.password() {
        push(p);
    }
    if let Some(f) = url.fragment() {
        push(f);
    }
    if let Some(q) = url.query() {
        for item in q.split('&') {
            if let Some((_, val)) = item.split_once('=') {
                push(val);
            }
        }
    }
    out
}

/// Replaces `url` with its display form, scrubs URL credential values of length >= 4,
/// and applies [`redact`].
pub fn scrub(text: &str, url: &BrainUrl) -> String {
    let mut t = text.replace(url.as_str(), &display_url(url));
    let mut secrets: Vec<String> = url_secrets(url)
        .into_iter()
        .filter(|s| s.chars().count() >= 4)
        .collect();
    secrets.sort_unstable_by(|a, b| {
        b.chars()
            .count()
            .cmp(&a.chars().count())
            .then_with(|| a.cmp(b))
    });
    secrets.dedup();
    for secret in secrets {
        if t.contains(&secret) {
            t = t.replace(&secret, REDACTED);
        }
    }
    redact(&t, &[])
}

/// Returns `(host, port)` when `url_string` points at this machine (`127.0.0.1`,
/// `localhost`, or `::1`). Maps `localhost` to `127.0.0.1`; defaults port to `8765`.
pub fn local_endpoint(url_string: &str) -> Option<(String, u16)> {
    let url = BrainUrl::parse(url_string)?;
    let host = url.host();
    let normalized = if host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" {
        "127.0.0.1".to_string()
    } else if host == "::1" {
        "::1".to_string()
    } else {
        return None;
    };
    Some((normalized, url.port().unwrap_or(8765)))
}

// ---------------------------------------------------------------------------
// Command selection & diagnostics
// ---------------------------------------------------------------------------

/// Recorded brain install locations.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Install {
    pub python: Option<String>,
    pub root: Option<String>,
}

/// Resolved command line for spawning the brain or a CLI tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Command {
    pub executable: String,
    pub arguments: Vec<String>,
    /// True for the brain shipped inside the app bundle.
    pub bundled: bool,
}

/// Errors returned when locating a brain command.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LaunchError {
    #[error("{NOT_INSTALLED_MESSAGE}")]
    NotInstalled,
}

/// Path to the Python interpreter bundled inside `bundle_path`.
pub fn bundled_python(bundle_path: &str) -> String {
    format!("{bundle_path}/{BUNDLED_BRAIN_DIR}/python/bin/python3")
}

/// Repo root when the app runs from `<root>/app/build/Freefall.app`.
pub fn root_next_to(bundle_path: &str) -> String {
    let mut path = bundle_path.trim_end_matches(['/', '\\']);
    for _ in 0..3 {
        match path.rfind(['/', '\\']) {
            Some(0) => return "/".to_string(),
            Some(pos) => path = path[..pos].trim_end_matches(['/', '\\']),
            None => return String::new(),
        }
    }
    path.to_string()
}

/// Voice settings passed to the brain the app starts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Voice {
    pub local: bool,
    pub language: String,
    /// On-device speech model ID (`LOCAL_SPEECH_MODEL_IDS`); empty for none.
    pub model: String,
}

impl Voice {
    pub fn new(local: bool, language: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            local,
            language: language.into(),
            model: model.into(),
        }
    }

    /// Extra `serve` arguments. Only allowlisted model IDs and language codes pass.
    pub fn serve_arguments(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if let Some(&model_id) = LOCAL_SPEECH_MODEL_IDS.iter().find(|&&id| id == self.model) {
            out.push("--stt");
            out.push(model_id);
        } else if self.local {
            out.push("--stt");
            out.push(VOICE_LOCAL_STT);
        }
        if let Some(&(code, _)) = VOICE_LANGUAGES
            .iter()
            .find(|&&(c, _)| !c.is_empty() && c == self.language)
        {
            out.push("--stt-language");
            out.push(code);
        }
        out
    }

    /// True only when the connected brain explicitly reported local speech-to-text.
    pub fn stays_local(brain_reported: Option<bool>) -> bool {
        brain_reported == Some(true)
    }
}

/// Builds the `freefall.cli serve` command for launching the local brain.
#[allow(clippy::too_many_arguments)]
pub fn command(
    install: Option<&Install>,
    bundle_path: &str,
    uv_candidates: &[&str],
    host: &str,
    port: u16,
    provider_spec: &str,
    extra_arguments: &[&str],
    exists: impl Fn(&str) -> bool,
) -> Result<Command, LaunchError> {
    let port_str = port.to_string();
    let mut serve = vec![
        "-m",
        "freefall.cli",
        "serve",
        "--host",
        host,
        "--port",
        port_str.as_str(),
        "--app-provider",
        provider_spec,
    ];
    serve.extend_from_slice(extra_arguments);
    python_command(&serve, install, bundle_path, uv_candidates, exists)
}

/// Builds any `freefall.cli <arguments>` command using the same interpreter lookup.
pub fn tool(
    install: Option<&Install>,
    bundle_path: &str,
    uv_candidates: &[&str],
    arguments: &[&str],
    exists: impl Fn(&str) -> bool,
) -> Result<Command, LaunchError> {
    let mut cli = Vec::with_capacity(arguments.len() + 2);
    cli.push("-m");
    cli.push("freefall.cli");
    cli.extend_from_slice(arguments);
    python_command(&cli, install, bundle_path, uv_candidates, exists)
}

/// Picks the Python command: bundled brain first, then recorded venv Python,
/// then venv next to the app, then `uv run --project <root> python`.
pub fn python_command(
    python_arguments: &[&str],
    install: Option<&Install>,
    bundle_path: &str,
    uv_candidates: &[&str],
    exists: impl Fn(&str) -> bool,
) -> Result<Command, LaunchError> {
    let bundled = bundled_python(bundle_path);
    if exists(&bundled) {
        let mut arguments: Vec<String> = BUNDLED_FLAGS.iter().map(|s| (*s).to_string()).collect();
        arguments.extend(python_arguments.iter().map(|s| (*s).to_string()));
        return Ok(Command {
            executable: bundled,
            arguments,
            bundled: true,
        });
    }

    let near_root = root_next_to(bundle_path);
    let roots: Vec<String> = [
        install.and_then(|i| i.root.as_deref()),
        Some(near_root.as_str()),
    ]
    .into_iter()
    .flatten()
    .filter(|r| exists(&format!("{r}/pyproject.toml")))
    .map(str::to_string)
    .collect();

    let mut pythons: Vec<String> = Vec::new();
    if let Some(py) = install.and_then(|i| i.python.as_deref()) {
        pythons.push(py.to_string());
    }
    for root in &roots {
        pythons.push(format!("{root}/.venv/bin/python"));
    }
    if let Some(py) = pythons.into_iter().find(|p| exists(p)) {
        return Ok(Command {
            executable: py,
            arguments: python_arguments.iter().map(|s| (*s).to_string()).collect(),
            bundled: false,
        });
    }

    if let Some(root) = roots.first()
        && let Some(&uv) = uv_candidates.iter().find(|&&u| exists(u))
    {
        let mut arguments = vec![
            "run".to_string(),
            "--quiet".to_string(),
            "--project".to_string(),
            root.clone(),
            "python".to_string(),
        ];
        arguments.extend(python_arguments.iter().map(|s| (*s).to_string()));
        return Ok(Command {
            executable: uv.to_string(),
            arguments,
            bundled: false,
        });
    }

    Err(LaunchError::NotInstalled)
}

/// Turns the tail of the brain's log into one plain-English sentence.
pub fn explain(log_tail: &str, port: u16, bundled: bool) -> String {
    let t = log_tail;
    if bundled
        && (t.contains("No module named")
            || t.contains("ModuleNotFoundError")
            || t.contains("Library not loaded")
            || t.contains("code signature"))
    {
        return "Freefall's built-in brain is damaged. Download Freefall again and replace the app."
            .to_string();
    }
    if t.contains("No module named") || t.contains("ModuleNotFoundError") {
        return "The brain's Python setup is incomplete. In the Freefall folder, run: make app"
            .to_string();
    }
    if t.contains("already in use")
        || t.contains("Address already in use")
        || t.contains("Errno 48")
    {
        return format!(
            "Port {port} is taken by another program. Quit it, or change the brain URL in Settings."
        );
    }
    if t.contains("must be private") {
        return "The folder ~/.freefall is shared with other users. Run: chmod 700 ~/.freefall"
            .to_string();
    }
    if t.contains("requires a different Python") || t.contains("SyntaxError") {
        return "The brain needs Python 3.11 or newer. Run: make app".to_string();
    }
    if let Some(last) = t.split('\n').map(str::trim).rfind(|line| !line.is_empty()) {
        let prefix: String = last.chars().take(160).collect();
        return format!("The brain stopped: {prefix}");
    }
    "The brain did not start. See ~/Library/Logs/Freefall/brain.log".to_string()
}

// ---------------------------------------------------------------------------
// BrainLogs
// ---------------------------------------------------------------------------

/// Returns `brain.1.log` ... `brain.<keep>.log` for `log`, newest first.
pub fn previous_logs(log: &Path, keep: usize) -> Vec<PathBuf> {
    if keep == 0 {
        return Vec::new();
    }
    let dir = log.parent().unwrap_or_else(|| Path::new(""));
    let stem = log
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let ext = log
        .extension()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut out = Vec::with_capacity(keep);
    for i in 1..=keep {
        let name = if ext.is_empty() {
            format!("{stem}.{i}")
        } else {
            format!("{stem}.{i}.{ext}")
        };
        out.push(dir.join(name));
    }
    out
}

/// Rotates `log` aside when non-empty (`brain.log -> brain.1.log -> ... -> brain.<keep>.log`)
/// and creates a fresh empty `log` file (mode `0600` on Unix). Never returns an error.
pub fn rotate_log(log: &Path, keep: usize) {
    let older = previous_logs(log, keep);
    let size = fs::metadata(log).map(|m| m.len()).unwrap_or(0);
    if size > 0
        && let Some(last) = older.last()
    {
        let _ = fs::remove_file(last);
        for i in (1..older.len()).rev() {
            if older[i - 1].exists() {
                #[cfg(windows)]
                let _ = fs::remove_file(&older[i]);
                let _ = fs::rename(&older[i - 1], &older[i]);
            }
        }
        #[cfg(windows)]
        let _ = fs::remove_file(&older[0]);
        let _ = fs::rename(log, &older[0]);
    }
    create_private_empty_file(log);
}

#[cfg(unix)]
fn create_private_empty_file(path: &Path) {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    if fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .mode(0o600)
        .open(path)
        .is_ok()
    {
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
}

#[cfg(not(unix))]
fn create_private_empty_file(path: &Path) {
    let _ = fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::time::{SystemTime, UNIX_EPOCH};

    const APP: &str = "/src/freefall/app/build/Freefall.app";

    fn env_map(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    fn fake_sk() -> String {
        format!("sk-or-v1-{}", "x".repeat(16))
    }

    fn run_cmd(install: Option<&Install>, files: &[&str]) -> Result<Command, LaunchError> {
        let set: HashSet<&str> = files.iter().copied().collect();
        command(
            install,
            APP,
            &["/u/.local/bin/uv", "/opt/homebrew/bin/uv"],
            "127.0.0.1",
            8765,
            "fake:demo",
            &[],
            |p| set.contains(p),
        )
    }

    #[test]
    fn settings_change_matrix() {
        assert_eq!(settings_change(true, true), SettingsChange::Restart);
        assert_eq!(settings_change(true, false), SettingsChange::Restart);
        assert_eq!(settings_change(false, true), SettingsChange::Reconnect);
        assert_eq!(settings_change(false, false), SettingsChange::Nothing);
    }

    #[test]
    fn provider_spec_uses_model_or_default() {
        assert_eq!(
            spec("OpenRouter", "google/gemini-3.1-flash-lite"),
            "openrouter:google/gemini-3.1-flash-lite"
        );
        assert_eq!(spec("Anthropic", "  "), "anthropic:claude-haiku-5-5");
        assert_eq!(spec("Local", "llava"), "ollama:llava");
        assert_eq!(spec("Demo", ""), "fake:demo");
        assert_eq!(spec("openai", "gpt-6-luna"), "openai:gpt-6-luna");
        assert_eq!(
            key_accounts(),
            vec![
                "OPENROUTER_API_KEY",
                "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY",
                "GEMINI_API_KEY",
                "DEEPSEEK_API_KEY",
            ]
        );
        assert_eq!(spec("DeepSeek", ""), "deepseek:deepseek-flash");
        assert_eq!(provider_named("Demo").key_account, None);
    }

    #[test]
    fn brain_key_accounts_select_minimal_set() {
        assert_eq!(
            brain_key_accounts("OpenRouter", "gemini-live:gemini-4-live"),
            vec!["OPENROUTER_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"]
        );
        assert_eq!(
            brain_key_accounts("Anthropic", "openai-realtime:gpt-realtime"),
            vec!["ANTHROPIC_API_KEY", "OPENAI_API_KEY"]
        );
        assert_eq!(
            brain_key_accounts("Demo", "gemini-live:x"),
            vec!["GEMINI_API_KEY", "OPENAI_API_KEY"]
        );
        assert!(!brain_key_accounts("OpenAI", "openai:x").contains(&"OPENROUTER_API_KEY"));
    }

    #[test]
    fn child_environment_strips_inherited_keys_and_sets_controls() {
        let fake = fake_sk();
        let base = env_map(&[
            ("PATH", "/usr/bin"),
            ("OPENAI_API_KEY", "inherited"),
            ("openai_api_key", "lower"),
            ("ANTHROPIC_API_KEY", "inherited-a"),
            ("TYPESAFE_API_KEY", "inherited-t"),
            ("FREEFALL_DEXTER_KEY", "own-server"),
            ("FREEFALL_PROVIDER", "ollama:m"),
        ]);
        let keys = env_map(&[("OPENROUTER_API_KEY", &fake), ("OPENAI_API_KEY", "")]);
        let env = child_environment(&base, &keys, None);
        assert_eq!(
            env.get("OPENROUTER_API_KEY").map(String::as_str),
            Some(fake.as_str())
        );
        assert!(!env.contains_key("OPENAI_API_KEY"));
        assert!(!env.contains_key("openai_api_key"));
        assert!(!env.contains_key("ANTHROPIC_API_KEY"));
        assert!(!env.contains_key("TYPESAFE_API_KEY"));
        assert_eq!(
            env.get("FREEFALL_DEXTER_KEY").map(String::as_str),
            Some("own-server")
        );
        assert_eq!(
            env.get("FREEFALL_PROVIDER").map(String::as_str),
            Some("ollama:m")
        );
        assert_eq!(
            env.get("FREEFALL_APP_KEYS").map(String::as_str),
            Some("OPENROUTER_API_KEY")
        );
        assert_eq!(
            env.get("FREEFALL_EXIT_WITH_APP").map(String::as_str),
            Some("1")
        );
        assert_eq!(env.get("PYTHONUNBUFFERED").map(String::as_str), Some("1"));
        assert_eq!(env.get("PATH").map(String::as_str), Some("/usr/bin"));
        assert_eq!(
            child_environment(&HashMap::new(), &HashMap::new(), None)
                .get("FREEFALL_APP_KEYS")
                .map(String::as_str),
            Some("")
        );
        assert!(key_accounts().into_iter().all(is_inherited_api_key_env));
    }

    #[test]
    fn owner_token_is_fresh_and_only_in_child_env() {
        let a = new_owner_token().unwrap();
        let b = new_owner_token().unwrap();
        assert_eq!(a.len(), 64);
        assert_eq!(b.len(), 64);
        assert_ne!(a, b);
        assert!(a.bytes().all(|c| c.is_ascii_hexdigit()));

        let env = child_environment(&env_map(&[("PATH", "/usr/bin")]), &HashMap::new(), Some(&a));
        assert_eq!(
            env.get(OWNER_TOKEN_ENV).map(String::as_str),
            Some(a.as_str())
        );

        let stale = child_environment(&env_map(&[(OWNER_TOKEN_ENV, &b)]), &HashMap::new(), None);
        assert!(!stale.contains_key(OWNER_TOKEN_ENV));

        let replaced = child_environment(
            &env_map(&[(OWNER_TOKEN_ENV, &b)]),
            &HashMap::new(),
            Some(&a),
        );
        assert_eq!(
            replaced.get(OWNER_TOKEN_ENV).map(String::as_str),
            Some(a.as_str())
        );

        let app_p = owner_proof(&a, OwnerRole::App, "nonce-1");
        let brain_p = owner_proof(&a, OwnerRole::Brain, "nonce-1");
        assert!(proofs_match(
            &app_p,
            &owner_proof(&a, OwnerRole::App, "nonce-1")
        ));
        assert!(!proofs_match(&app_p, &brain_p));
        assert!(!proofs_match(&app_p, "wrong"));
    }

    #[test]
    fn fingerprint_changes_with_keys_and_ignores_empty() {
        let a = fingerprint(&env_map(&[("OPENROUTER_API_KEY", "one")]));
        assert_eq!(
            a,
            fingerprint(&env_map(&[
                ("OPENROUTER_API_KEY", "one"),
                ("OPENAI_API_KEY", ""),
            ]))
        );
        assert_ne!(a, fingerprint(&env_map(&[("OPENROUTER_API_KEY", "two")])));
        assert_ne!(a, fingerprint(&HashMap::new()));
    }

    #[test]
    fn external_brain_note_and_credentials() {
        let n = external_brain_note("ws://127.0.0.1:8765/v1/session", "OpenRouter", true);
        assert!(n.contains("already running"));
        assert!(n.contains("started outside the app"));
        assert!(n.contains("OPENROUTER_API_KEY"));
        assert!(!external_brain_note("u", "OpenRouter", false).contains("outside the app"));
        assert!(!external_brain_note("u", "Demo", true).contains("key"));

        let url = "wss://alice:canary-pw-aaaa@brain.example.com:9443/v1/session?t=canary-tok-aaaa&key=AIzaFAKEFAKE#frag-canary";
        let note = external_brain_note(url, "OpenRouter", false);
        assert!(
            note.starts_with("Your screen frames go to another machine (brain.example.com:9443).")
        );
        assert!(note.contains("wss://brain.example.com:9443/v1/session"));
        for canary in [
            "alice",
            "canary-pw-aaaa",
            "canary-tok-aaaa",
            "AIzaFAKEFAKE",
            "frag-canary",
            "t=",
            "?",
        ] {
            assert!(!note.contains(canary), "{canary} leaked in {note}");
        }
        assert!(
            !external_brain_note("ws://127.0.0.1:8765/v1/session", "Demo", false)
                .contains("another machine")
        );
    }

    #[test]
    fn redact_scrubs_keys_and_token_shapes() {
        let key = "plain-synthetic-value-42";
        let sample = format!(
            "bad {key} Bearer abcdef123456 {} ?key=AIzaXYZ&alt=sse",
            fake_sk()
        );
        let t = redact(&sample, &[key, "short"]);
        assert!(!t.contains(key));
        assert!(!t.contains("abcdef123456"));
        assert!(!t.contains("sk-or"));
        assert!(!t.contains("AIzaXYZ"));
        assert!(t.contains("Bearer [redacted]"));
        assert!(t.contains("alt=sse"));
        assert!(t.starts_with("bad "));

        let short = "prefix-value-1234";
        let long = "prefix-value-1234-and-more-5678";
        assert_eq!(
            redact(&format!("a {long} b"), &[short, long]),
            "a [redacted] b"
        );
    }

    #[test]
    fn redact_handles_auth_schemes_headers_kv_and_prefixes() {
        assert_eq!(
            redact("Authorization: Token mysecret123", &[]),
            "Authorization: Token [redacted]"
        );
        assert_eq!(
            redact("Authorization: SCRAM-SHA-256 secretdata1", &[]),
            "Authorization: SCRAM-SHA-256 [redacted]"
        );
        assert_eq!(
            redact("Authorization: CustomScheme rawsecret", &[]),
            "Authorization: [redacted]"
        );
        assert_eq!(
            redact("x-api-key: mysecretvalue", &[]),
            "x-api-key: [redacted]"
        );
        assert_eq!(
            redact("SharedAccessKey=abcdef123456;Endpoint=foo", &[]),
            "SharedAccessKey=[redacted];Endpoint=foo"
        );
        assert_eq!(
            redact(&format!("gsk_{}", "a".repeat(16)), &[]),
            "[redacted]"
        );
        assert_eq!(
            redact(&format!("xai-{}", "b".repeat(16)), &[]),
            "[redacted]"
        );
        assert_eq!(redact("xoxb-12345678", &[]), "[redacted]");
        assert_eq!(
            redact(&format!("vck_{}", "c".repeat(16)), &[]),
            "[redacted]"
        );
        assert_eq!(
            redact(&format!("AIza{}", "d".repeat(30)), &[]),
            "[redacted]"
        );
        assert_eq!(redact("eyJ12345678.abcd.efgh", &[]), "[redacted]");
        assert_eq!(redact("foo_sk-123456789", &[]), "foo_sk-123456789");
    }

    #[test]
    fn url_credentials_scrubbed_keeping_host() {
        let proxy = format!("socks5://{}:{}@10.0.0.2:1080", "bob", "p@ss/w0rd");
        assert_eq!(
            redact(&format!("via {proxy} down"), &[]),
            "via socks5://[redacted]@10.0.0.2:1080 down"
        );
        assert_eq!(
            redact("see https://example.com/path@v2 ok", &[]),
            "see https://[redacted]@v2 ok"
        );
        assert_eq!(
            redact("plain https://example.com/a", &[]),
            "plain https://example.com/a"
        );
    }

    #[test]
    fn demo_model_always_dry_run_or_guide() {
        for requested in [
            AgentMode::DryRun,
            AgentMode::Background,
            AgentMode::Drive,
            AgentMode::Guide,
        ] {
            for consent in [false, true] {
                let expected = if requested == AgentMode::Guide {
                    AgentMode::Guide
                } else {
                    AgentMode::DryRun
                };
                assert_eq!(effective_mode(requested, "Demo", consent), expected);
            }
        }
        assert!(provider_named("Demo").scripted());
        let scripted: Vec<&str> = PROVIDERS
            .iter()
            .filter(|p| p.scripted())
            .map(|p| p.name)
            .collect();
        assert_eq!(scripted, vec!["Demo"]);
        assert_eq!(
            effective_mode(AgentMode::Drive, "OpenAI", true),
            AgentMode::Drive
        );
        assert_eq!(
            effective_mode(AgentMode::Drive, "OpenAI", false),
            AgentMode::Background
        );
        assert_eq!(
            effective_mode(AgentMode::Background, "Local", false),
            AgentMode::Background
        );
        assert_eq!(
            effective_mode(AgentMode::DryRun, "Gemini", true),
            AgentMode::DryRun
        );
    }

    #[test]
    fn host_kinds_and_url_policy() {
        let cases = [
            ("localhost", HostKind::Loopback),
            ("LOCALHOST", HostKind::Loopback),
            ("127.0.0.1", HostKind::Loopback),
            ("127.9.8.7", HostKind::Loopback),
            ("::1", HostKind::Loopback),
            ("[::1]", HostKind::Loopback),
            ("10.0.0.5", HostKind::Lan),
            ("172.16.0.1", HostKind::Lan),
            ("172.31.255.254", HostKind::Lan),
            ("192.168.1.20", HostKind::Lan),
            ("169.254.3.4", HostKind::Lan),
            ("fd00::1", HostKind::Lan),
            ("[fc12::9]", HostKind::Lan),
            ("fe80::1%en0", HostKind::Lan),
            ("studio.local", HostKind::Lan),
            ("172.32.0.1", HostKind::Remote),
            ("192.169.1.1", HostKind::Remote),
            ("8.8.8.8", HostKind::Remote),
            ("2001:db8::1", HostKind::Remote),
            ("brain.example.com", HostKind::Remote),
            ("localhost.example.com", HostKind::Remote),
            ("127.0.0.1.nip.io", HostKind::Remote),
            ("127.1", HostKind::Remote),
            ("0x7f.0.0.1", HostKind::Remote),
            ("0127.0.0.1", HostKind::Remote),
            ("nas", HostKind::Remote),
            (".local", HostKind::Remote),
            ("local.example.com", HostKind::Remote),
        ];
        for (host, expected) in cases {
            assert_eq!(host_kind(host), expected, "{host}");
        }

        for bad in [
            "",
            "local-brain",
            "http://localhost:8765/v1/session",
            "ws:/v1/session",
            "ws://localhost:99999",
        ] {
            assert_eq!(session_url(bad, None), None, "{bad}");
        }

        for ok in [
            "ws://127.0.0.1:8765/v1/session",
            "ws://localhost:8765/v1/session",
            "ws://[::1]:8765/v1/session",
            "wss://brain.example/v1/session",
        ] {
            let wrapped = format!(" {ok} \n");
            assert_eq!(
                session_url(&wrapped, None).as_ref().map(BrainUrl::as_str),
                Some(ok)
            );
        }

        let lan = "ws://192.168.1.20:8765/v1/session";
        assert_eq!(
            check_session_url(lan, None),
            UrlCheck::PlainLanNotAllowed {
                host: "192.168.1.20".to_string()
            }
        );
        assert!(session_url(lan, Some("192.168.1.20")).is_some());
        assert!(session_url("ws://192.168.1.21:8765/v1/session", Some("192.168.1.20")).is_none());
        assert!(session_url("ws://Studio.local/v1/session", Some("studio.local")).is_some());

        for remote in [
            "ws://brain.example.com/v1/session",
            "ws://8.8.8.8:8765/v1/session",
            "ws://localhost.example.com/v1/session",
            "ws://127.0.0.1.nip.io/v1/session",
        ] {
            assert_eq!(check_session_url(remote, None), UrlCheck::PlainRemote);
            assert!(session_url(remote, Some("brain.example.com")).is_none());
        }
        assert!(refusal(&UrlCheck::PlainRemote).unwrap().contains("wss://"));
    }

    #[test]
    fn scrub_and_refusals_hide_credentials() {
        let raw = "wss://alice:canary-pw-aaaa@brain.example.com/v1/session?t=canary-tok-aaaa&sig=abcd%2Fefgh";
        let url = BrainUrl::parse(raw).unwrap();
        let reason = format!(
            "Could not connect to {raw} (failing URL ...?t=canary-tok-aaaa) Authorization: Bearer canary-tok-aaaa sig abcd/efgh canary-pw-aaaa"
        );
        let out = scrub(&reason, &url);
        for canary in [
            "alice",
            "canary-pw-aaaa",
            "canary-tok-aaaa",
            "abcd%2Fefgh",
            "abcd/efgh",
        ] {
            assert!(!out.contains(canary), "{canary} leaked in {out}");
        }
        assert!(out.contains("wss://brain.example.com/v1/session"));
        assert_eq!(
            scrub("The network connection was lost.", &url),
            "The network connection was lost."
        );

        let u2 =
            BrainUrl::parse("wss://u:p@brain.example.com:9443/v1/session?api_key=x#y").unwrap();
        assert_eq!(display_url(&u2), "wss://brain.example.com:9443/v1/session");

        for v in [
            "ws://brain.example.com/v1/session?t=canary-tok-aaaa",
            "ws://192.168.1.9/v1/session?t=canary-tok-aaaa",
            "http://x/?t=canary-tok-aaaa",
        ] {
            let why = refusal(&check_session_url(v, None)).unwrap();
            assert!(!why.contains("canary-tok-aaaa") && !why.contains('?'));
        }
    }

    #[test]
    fn local_endpoint_parsing() {
        assert_eq!(
            local_endpoint("ws://127.0.0.1:8765/v1/session"),
            Some(("127.0.0.1".to_string(), 8765))
        );
        assert_eq!(
            local_endpoint("ws://localhost:9000/v1/session"),
            Some(("127.0.0.1".to_string(), 9000))
        );
        assert_eq!(
            local_endpoint("ws://localhost/v1/session").map(|(_, p)| p),
            Some(8765)
        );
        assert_eq!(local_endpoint("wss://brain.example.com/v1/session"), None);
        assert_eq!(local_endpoint("not a url"), None);
    }

    #[test]
    fn command_resolution_order_and_voice_args() {
        assert_eq!(root_next_to(APP), "/src/freefall");
        let bundled = bundled_python(APP);
        assert_eq!(
            bundled,
            "/src/freefall/app/build/Freefall.app/Contents/Resources/brain/python/bin/python3"
        );

        let inst = Install {
            python: Some("/x/.venv/bin/python".to_string()),
            root: Some("/x".to_string()),
        };
        let b = run_cmd(
            Some(&inst),
            &[
                bundled.as_str(),
                "/x/.venv/bin/python",
                "/x/pyproject.toml",
                "/src/freefall/pyproject.toml",
            ],
        )
        .unwrap();
        assert_eq!(b.executable, bundled);
        assert!(b.bundled);
        assert_eq!(&b.arguments[..3], &["-I", "-B", "-u"]);

        let recorded = run_cmd(Some(&inst), &["/x/.venv/bin/python", "/x/pyproject.toml"]).unwrap();
        assert_eq!(recorded.executable, "/x/.venv/bin/python");
        assert!(!recorded.bundled);
        assert_eq!(
            recorded.arguments,
            vec![
                "-m",
                "freefall.cli",
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                "8765",
                "--app-provider",
                "fake:demo",
            ]
        );

        let near = run_cmd(
            None,
            &[
                "/src/freefall/pyproject.toml",
                "/src/freefall/.venv/bin/python",
            ],
        )
        .unwrap();
        assert_eq!(near.executable, "/src/freefall/.venv/bin/python");

        let uv = run_cmd(
            None,
            &["/src/freefall/pyproject.toml", "/opt/homebrew/bin/uv"],
        )
        .unwrap();
        assert_eq!(uv.executable, "/opt/homebrew/bin/uv");
        assert_eq!(
            &uv.arguments[..5],
            &["run", "--quiet", "--project", "/src/freefall", "python"]
        );

        assert_eq!(
            run_cmd(None, &["/opt/homebrew/bin/uv"]),
            Err(LaunchError::NotInstalled)
        );
        assert_eq!(
            run_cmd(
                Some(&Install {
                    python: Some("/gone/python".to_string()),
                    root: None,
                }),
                &[],
            ),
            Err(LaunchError::NotInstalled)
        );

        assert!(Voice::default().serve_arguments().is_empty());
        assert_eq!(
            Voice::new(true, "", "").serve_arguments(),
            vec!["--stt", "whisper-local"]
        );
        assert_eq!(
            Voice::new(true, "es", "").serve_arguments(),
            vec!["--stt", "whisper-local", "--stt-language", "es"]
        );
        assert_eq!(
            Voice::new(false, "ja", "").serve_arguments(),
            vec!["--stt-language", "ja"]
        );
        assert_eq!(
            Voice::new(true, "--provider", "parakeet:v3").serve_arguments(),
            vec!["--stt", "parakeet:v3"]
        );
        assert!(Voice::new(false, "xx", "").serve_arguments().is_empty());
        assert!(Voice::stays_local(Some(true)));
        assert!(!Voice::stays_local(Some(false)));
        assert!(!Voice::stays_local(None));
    }

    #[test]
    fn explain_common_failures() {
        let tail = "ModuleNotFoundError: No module named 'websockets'";
        assert!(explain(tail, 8765, true).contains("Download Freefall again"));
        assert!(
            explain(
                "dyld: Library not loaded: @executable_path/../lib/libpython3.13.dylib",
                8765,
                true
            )
            .contains("Download Freefall again")
        );
        assert!(explain(tail, 8765, false).contains("make app"));
        assert!(
            explain("error: port 8765 is already in use.", 8765, true).starts_with("Port 8765")
        );
        assert!(
            explain(
                "PermissionError: ~/.freefall must be private (0700)",
                1,
                false
            )
            .contains("chmod 700")
        );
        assert_eq!(
            explain("boom\nValueError: bad provider\n\n", 1, false),
            "The brain stopped: ValueError: bad provider"
        );
        assert!(explain("", 1, false).contains("brain.log"));
    }

    #[test]
    fn brain_logs_previous_and_rotate() {
        let log = Path::new("/tmp/x/brain.log");
        let names: Vec<String> = previous_logs(log, LOGS_KEPT)
            .into_iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["brain.1.log", "brain.2.log", "brain.3.log"]);
        assert!(previous_logs(log, 0).is_empty());

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("skystrike-brainlogs-{stamp}"));
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("brain.log");

        // Empty log is not rotated aside.
        rotate_log(&file, LOGS_KEPT);
        assert_eq!(fs::read_to_string(&file).unwrap(), "");
        rotate_log(&file, LOGS_KEPT);
        assert!(!previous_logs(&file, LOGS_KEPT)[0].exists());

        // Five runs keep only the last three (5, 4, 3).
        for run in 1..=5 {
            rotate_log(&file, LOGS_KEPT);
            fs::write(&file, format!("run {run}\n")).unwrap();
        }
        rotate_log(&file, LOGS_KEPT);
        let older = previous_logs(&file, LOGS_KEPT);
        let contents: Vec<String> = older
            .iter()
            .map(|p| fs::read_to_string(p).unwrap())
            .collect();
        assert_eq!(contents, vec!["run 5\n", "run 4\n", "run 3\n"]);
        assert!(!dir.join("brain.4.log").exists());
        assert_eq!(fs::read_to_string(&file).unwrap(), "");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for p in std::iter::once(&file).chain(older.iter()) {
                let mode = fs::metadata(p).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o600);
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
