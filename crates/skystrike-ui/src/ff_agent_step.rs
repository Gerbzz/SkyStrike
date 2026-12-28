//! Pure-Rust `egui` port of Freefall's Onboarding Agent Step and ChatGPT Plan
//! account/sign-in controls.
//!
//! Clean-room port of `FreefallApp/OnboardingAgentStep.swift` and
//! `FreefallApp/ChatGPTPlanOption.swift` (with the supporting pure rules from
//! `FreefallCore/KeyCheck.swift`, `FreefallClient/KeychainDraft.swift`,
//! `FreefallCore/ModelChoice.swift`, and `FreefallCore/BrainLaunch.swift`).
//!
//! # Responsibilities
//! - **Step 1 (Agent)**:
//!   - Pre-consent `"See it work first"` instant dry-run trigger (`"scroll down"`).
//!   - `"Signed in on this device"` detection section for Codex (ChatGPT),
//!     Claude, and Antigravity CLIs without ever opening their credential files.
//!   - `"Configure manually"` collapsible section with provider segment selector,
//!     paste-check-save API key form ([`OnboardingKeyForm`]), local Ollama pull
//!     instructions, model ID editor, benchmark notes, and per-provider data
//!     disclosure line.
//!   - Scripted `"Demo"` model fallback with explicit notice.
//! - **ChatGPT Plan & Codex Sign-In**:
//!   - Toggle `"Use my ChatGPT plan"` preserving and restoring the prior real
//!     provider (never falling back to Demo).
//!   - Readiness offer ([`AgentModelOffer`]) for Demo or keyless providers, plus
//!     automatic switch away from Demo when a real API key is saved.
//!   - Thread-safe 8 KiB [`LoginOutput`] ring for extracting OpenAI HTTPS
//!     sign-in links from `codex login` output without cutting URLs across reads.
//!   - [`ChatGptSignInTracker`] handling cancellation and late status-check
//!     abandonment races cleanly.
//!   - Hardened `codex login` / `codex login status` subprocess helpers running
//!     with a trimmed, key-free child environment and bounded output drain.
//!   - Reusable `egui` widgets: [`show_agent_step`], [`show_chatgpt_plan_row`],
//!     and [`show_chatgpt_sign_in_controls`].

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::future::Future;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Key, Layout, Margin, RichText, Sense, Stroke, Ui,
    Vec2,
};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use skystrike_core::ff_disclosure::{
    self, RecipientConfig, is_loopback, list as disclosure_list, recipients,
};
use skystrike_core::ff_model_picks::ModelPicks;
use skystrike_providers::ff_accounts::{
    self, AccountStatus, AgentCli, AgentRoute, DEFAULT_TIMEOUT as ACCOUNT_CHECK_TIMEOUT,
};
use skystrike_providers::ff_chatgpt_plan::{
    self, PROVIDER_EXPLAINER as CHATGPT_EXPLAINER, PROVIDER_NAME as CHATGPT_PROVIDER_NAME,
    SIGN_IN_ARGUMENTS as CODEX_SIGN_IN_ARGS, SignInProgress, SignInStatus,
};

use crate::ff_onboarding::{
    AccessibilityLog, INSTANT_DEMO_TEXT, ObColors, ObPalette, ob_field_look, ob_secondary_button,
    ob_segments, ob_status_tag, ob_text_button,
};
use crate::theme;

// ============================================================================
// Constants & Copy
// ============================================================================

/// Default provider when no prior real provider is available (`ModelChoice.defaultProvider`).
pub const DEFAULT_PROVIDER: &str = "OpenRouter";

/// Manual provider tabs rendered in the `"Configure manually"` segment bar.
pub const MANUAL_PROVIDERS: &[(&str, &str)] = &[
    ("OpenAI", "OpenAI"),
    ("Anthropic", "Anthropic"),
    ("Gemini", "Gemini"),
    ("OpenRouter", "OpenRouter"),
    ("DeepSeek", "DeepSeek"),
    ("Local", "Ollama"),
];

/// Explanation under the scripted Demo option (`OnboardingAgentStep.demoLine`).
pub const DEMO_LINE: &str = "Demo runs locally and never acts. It shows a plan and where it would act. Pick a real model to get work done.";

/// Notice displayed when Demo is active in readiness offers (`ModelChoice.demoNotice`).
pub const DEMO_NOTICE: &str = "This is the Demo model. It is a scripted demo: it shows a plan and where it would act, but it never clicks or types. Pick a real model to get work done.";

/// Accessibility hint for the pre-consent first-look dry run.
pub const FIRST_LOOK_HINT: &str = "A dry run with no model, no key and no permission: SkyStrike turns the words into a scroll and shows it. Nothing moves, nothing is captured and nothing leaves this device.";

/// Privacy footnote under the `"Signed in on this device"` section.
pub const AGENT_ACCOUNTS_PRIVACY_NOTE: &str =
    "SkyStrike only asks each tool whether it is signed in. It never opens their sign-in files.";

/// Tooltip shown on the `"Sign in with ChatGPT"` button.
pub const CHATGPT_SIGN_IN_TOOLTIP: &str = "Runs codex login for you, then switches SkyStrike to your ChatGPT plan. Codex opens its sign-in page and keeps its own sign-in; SkyStrike never sees it.";

/// Failure message shown when the user clicks Sign in with ChatGPT without Codex installed.
pub const CODEX_NOT_INSTALLED_MESSAGE: &str =
    "The Codex CLI is not installed. Install it (github.com/openai/codex), then sign in here.";

/// Default timeout for a single `codex login status` check (`ChatGPTPlanOption.loginStatus`).
pub const CODEX_STATUS_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum time allowed for interactive browser sign-in (`ChatGPTPlan.signInTimeout`, 180 s).
pub const CODEX_SIGN_IN_TIMEOUT: Duration = ff_chatgpt_plan::SIGN_IN_TIMEOUT;

/// Default timeout for a key-check HTTP probe (`KeyCheck.plan`).
pub const KEY_CHECK_TIMEOUT: Duration = Duration::from_secs(10);

/// Rolling buffer cap in bytes kept by [`LoginOutput`] (`8 * 1024`).
pub const LOGIN_OUTPUT_LIMIT: usize = 8 * 1024;

/// Maximum bytes read from `codex login status` combined stdout/stderr.
pub const STATUS_OUTPUT_LIMIT: usize = 64 * 1024;

/// Grace period before forcefully killing an unresponsive `codex` process.
pub const PROCESS_STOP_GRACE: Duration = Duration::from_secs(3);

// ============================================================================
// Provider Specifications (BrainLaunch.Provider + ModelChoice helpers)
// ============================================================================

/// Static provider metadata mirroring `BrainLaunch.Provider`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AgentProviderSpec {
    /// UI display / settings name (e.g. `"OpenRouter"`, `"Local"`, `"ChatGPT plan"`).
    pub name: &'static str,
    /// Brain spec vendor prefix (e.g. `"openrouter"`, `"ollama"`, `"chatgpt"`, `"fake"`).
    pub vendor: &'static str,
    /// Credential vault account / env var name, or `None` when no API key is required.
    pub key_account: Option<&'static str>,
    /// Static fallback model ID when benchmark picks have no measured winner.
    pub default_model: &'static str,
    /// Plain-English hint explaining where to obtain a key or how the provider runs.
    pub key_hint: &'static str,
}

impl AgentProviderSpec {
    /// True for the scripted dry-run Demo provider (`vendor == "fake"`).
    #[must_use]
    pub const fn scripted(self) -> bool {
        matches!(self.vendor.as_bytes(), b"fake")
    }
}

/// Ordered catalog of every provider offered in onboarding and Settings.
pub const PROVIDERS: &[AgentProviderSpec] = &[
    AgentProviderSpec {
        name: "OpenRouter",
        vendor: "openrouter",
        key_account: Some("OPENROUTER_API_KEY"),
        default_model: "anthropic/claude-haiku-5.5",
        key_hint: "One key for many models: openrouter.ai/keys",
    },
    AgentProviderSpec {
        name: "OpenAI",
        vendor: "openai",
        key_account: Some("OPENAI_API_KEY"),
        default_model: "gpt-6-luna",
        key_hint: "platform.openai.com/api-keys",
    },
    AgentProviderSpec {
        name: "Anthropic",
        vendor: "anthropic",
        key_account: Some("ANTHROPIC_API_KEY"),
        default_model: "claude-haiku-5-5",
        key_hint: "console.anthropic.com/settings/keys",
    },
    AgentProviderSpec {
        name: "Gemini",
        vendor: "gemini",
        key_account: Some("GEMINI_API_KEY"),
        default_model: "gemini-3.1-flash-lite",
        key_hint: "aistudio.google.com/apikey",
    },
    AgentProviderSpec {
        name: "DeepSeek",
        vendor: "deepseek",
        key_account: Some("DEEPSEEK_API_KEY"),
        default_model: "deepseek-flash",
        key_hint: "platform.deepseek.com/api_keys",
    },
    AgentProviderSpec {
        name: "Local",
        vendor: "ollama",
        key_account: None,
        default_model: "qwen3-vl:4b-instruct",
        key_hint: "Runs locally with Ollama, no key needed",
    },
    AgentProviderSpec {
        name: CHATGPT_PROVIDER_NAME,
        vendor: "chatgpt",
        key_account: None,
        default_model: "default",
        key_hint: "Uses your own Codex CLI (codex login), no API key",
    },
    AgentProviderSpec {
        name: "Demo",
        vendor: "fake",
        key_account: None,
        default_model: "demo",
        key_hint: "A scripted model for a first look: no key, no network",
    },
];

/// Looks up a provider specification case-insensitively, falling back to `OpenRouter`.
#[must_use]
pub fn provider_by_name(name: &str) -> &'static AgentProviderSpec {
    PROVIDERS
        .iter()
        .find(|p| p.name.eq_ignore_ascii_case(name))
        .unwrap_or(&PROVIDERS[0])
}

/// Returns `true` when `name` is one of the manual-configuration providers.
#[must_use]
pub fn is_manual_provider(name: &str) -> bool {
    MANUAL_PROVIDERS.iter().any(|(v, _)| *v == name)
}

/// Returns the model a provider starts on: its safe benchmark `best_overall`
/// when measured, else its static `default_model`.
#[must_use]
pub fn preselected_model(provider: &str, picks: &ModelPicks) -> String {
    let p = provider_by_name(provider);
    picks.default_model(p.vendor, p.default_model)
}

/// Returns the one-time `ollama pull` instruction for the Local provider
/// (`BrainLaunch.localPullHint`).
#[must_use]
pub fn local_pull_hint(model: &str) -> String {
    let trimmed = model.trim();
    let local = provider_by_name("Local");
    let name = if trimmed.is_empty() {
        local.default_model
    } else {
        trimmed
    };
    let size = if name == local.default_model {
        " (a 3.3 GB download)"
    } else {
        ""
    };
    format!(
        "Ollama on this device. No key, no cloud. Install Ollama, then run ollama pull {name} once in a terminal{size}. SkyStrike never downloads it for you."
    )
}

/// Benchmark pick summary lines for the selected provider (`ModelPicksNote.lines`).
///
/// Returns an empty list for scripted providers (Demo) and for `Local` when no
/// `ollama` benchmark entry exists.
#[must_use]
pub fn model_picks_note_lines(
    provider: &str,
    model: Option<&str>,
    picks: &ModelPicks,
) -> Vec<String> {
    let p = provider_by_name(provider);
    if p.scripted() || (provider == "Local" && !picks.providers.contains_key("ollama")) {
        return Vec::new();
    }
    let effective_model = model
        .filter(|m| !m.trim().is_empty())
        .or(Some(p.default_model));
    picks.format_lines(p.vendor, p.name, effective_model)
}

/// Returns `true` when the selected provider cannot perform real work yet
/// (the scripted Demo model, or a keyed provider whose key is not saved).
#[must_use]
pub fn needs_real_model<F>(provider: &str, key_saved: F) -> bool
where
    F: Fn(&str) -> bool,
{
    let p = provider_by_name(provider);
    if p.scripted() {
        return true;
    }
    if let Some(account) = p.key_account {
        return !key_saved(account);
    }
    false
}

/// Turning `"Use my ChatGPT plan"` off restores the previous real provider,
/// never falling back to Demo or ChatGPT plan (`ModelChoice.providerAfterChatGPTOff`).
#[must_use]
pub fn provider_after_chatgpt_off(previous: Option<&str>) -> &'static str {
    let Some(prev) = previous else {
        return DEFAULT_PROVIDER;
    };
    let Some(spec) = PROVIDERS.iter().find(|p| p.name == prev) else {
        return DEFAULT_PROVIDER;
    };
    if spec.scripted() || spec.name == CHATGPT_PROVIDER_NAME {
        return DEFAULT_PROVIDER;
    }
    spec.name
}

/// Saving a key while Demo is selected switches immediately to that key's
/// provider (`ModelChoice.providerAfterSavingKey`). Any other provider choice
/// is preserved.
#[must_use]
pub fn provider_after_saving_key(current: &str, account: &str) -> Option<&'static str> {
    if !provider_by_name(current).scripted() {
        return None;
    }
    PROVIDERS
        .iter()
        .find(|p| p.key_account == Some(account))
        .map(|p| p.name)
}

/// One-click offer shown when the currently selected model cannot do real work
/// (`ModelChoice.Offer`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentModelOffer {
    /// Target provider name, or `None` when none is ready (open Settings > Models).
    pub provider: Option<String>,
    /// Primary offer button title.
    pub title: String,
    /// One-sentence explanation shown above the button.
    pub note: String,
}

/// Computes the readiness offer for `provider`, returning `None` when the
/// provider can already perform real work (`ModelChoice.offer`).
#[must_use]
pub fn model_offer<F>(
    provider: &str,
    chatgpt: SignInStatus,
    key_saved: F,
) -> Option<AgentModelOffer>
where
    F: Fn(&str) -> bool,
{
    if !needs_real_model(provider, &key_saved) {
        return None;
    }
    let p = provider_by_name(provider);
    let why = if p.scripted() {
        DEMO_NOTICE.to_owned()
    } else {
        format!("{} needs a key before it can work.", p.name)
    };
    if chatgpt.is_usable() {
        return Some(AgentModelOffer {
            provider: Some(CHATGPT_PROVIDER_NAME.to_owned()),
            title: "Use my ChatGPT plan".to_owned(),
            note: format!(
                "{why} You are signed in to ChatGPT in the Codex CLI, so SkyStrike can use that plan with no API key."
            ),
        });
    }
    if let Some(ready) = PROVIDERS
        .iter()
        .find(|q| q.key_account.is_some_and(&key_saved))
    {
        return Some(AgentModelOffer {
            provider: Some(ready.name.to_owned()),
            title: format!("Use {}", ready.name),
            note: format!("{why} Your {} key is already saved.", ready.name),
        });
    }
    let suffix = if p.scripted() {
        ""
    } else {
        " Paste it in Settings > Models, or pick another model."
    };
    Some(AgentModelOffer {
        provider: None,
        title: "Pick a real model".to_owned(),
        note: format!("{why}{suffix}"),
    })
}

// ============================================================================
// API Key Pre-Save Check & Form (KeyCheck.swift + KeychainDraft.swift + OnboardingKeyForm)
// ============================================================================

/// Outcome of validating a pasted API key before saving it (`KeyCheck.Verdict`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyCheckVerdict {
    /// The provider (or gateway) accepted the key.
    Valid,
    /// The provider accepted the key but reports quota/rate limits.
    Limited,
    /// The provider refused the key.
    Refused,
    /// No trustworthy response (offline, server error): user decides.
    Unreachable,
    /// Saved without verification (custom/unchecked gateway or user override).
    NotVerified,
}

impl KeyCheckVerdict {
    /// Whether this verdict saves automatically without asking again.
    #[must_use]
    pub const fn saves(self) -> bool {
        matches!(self, Self::Valid | Self::Limited | Self::NotVerified)
    }

    /// Plain-English feedback sentence shown beneath the key field.
    #[must_use]
    pub const fn message(self) -> &'static str {
        match self {
            Self::Valid => "Key checked and saved in the Keychain.",
            Self::Limited => {
                "Key accepted and saved, but the company says it is over its limit or out of credit."
            }
            Self::Refused => "The company refused this key. Check it and paste it again.",
            Self::Unreachable => {
                "Could not check the key (no connection?). Save it anyway, or try again."
            }
            Self::NotVerified => {
                "Saved in the Keychain, not verified: your custom base URL could not confirm the key."
            }
        }
    }
}

/// HTTP probe descriptor produced by [`plan_key_check`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyCheckRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub timeout_secs: u64,
}

/// What a key check should do for a given provider and base URL (`KeyCheck.Plan`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyCheckPlan {
    /// Send a single free `GET` probe to either the company API or an allowed gateway.
    Send {
        request: KeyCheckRequest,
        custom: bool,
    },
    /// Save without sending the key anywhere (a custom base URL the brain would refuse).
    SaveUnchecked,
    /// Nothing to check (empty key or a provider with no API key).
    None,
}

struct KeyCheckRoute {
    vendor: &'static str,
    base: &'static str,
    path: &'static str,
}

fn key_check_route(provider: &str) -> Option<KeyCheckRoute> {
    match provider {
        "OpenAI" => Some(KeyCheckRoute {
            vendor: "openai",
            base: "https://api.openai.com/v1",
            path: "/models",
        }),
        "Anthropic" => Some(KeyCheckRoute {
            vendor: "anthropic",
            base: "https://api.anthropic.com/v1",
            path: "/models",
        }),
        "Gemini" => Some(KeyCheckRoute {
            vendor: "gemini",
            base: "https://generativelanguage.googleapis.com/v1beta",
            path: "/models",
        }),
        "OpenRouter" => Some(KeyCheckRoute {
            vendor: "openrouter",
            base: "https://openrouter.ai/api/v1",
            path: "/key",
        }),
        "DeepSeek" => Some(KeyCheckRoute {
            vendor: "deepseek",
            base: "https://api.deepseek.com",
            path: "/models",
        }),
        _ => None,
    }
}

fn key_check_headers(provider: &str, key: &str) -> Vec<(String, String)> {
    match provider {
        "Anthropic" => vec![
            ("x-api-key".to_owned(), key.to_owned()),
            ("anthropic-version".to_owned(), "2023-06-01".to_owned()),
        ],
        "Gemini" => vec![("x-goog-api-key".to_owned(), key.to_owned())],
        _ => vec![("Authorization".to_owned(), format!("Bearer {key}"))],
    }
}

/// Returns the brain vendor name for a provider that supports pre-save key checks.
#[must_use]
pub fn key_check_vendor(provider: &str) -> Option<&'static str> {
    key_check_route(provider).map(|r| r.vendor)
}

/// Validates whether the brain is permitted to send an API key to `base_url`
/// (`KeyCheck.brainAllows`): `http` or `https` with a non-empty host, zero
/// embedded URL credentials, and cleartext `http` allowed only on loopback (or
/// when `allow_cleartext` is set via `FREEFALL_ALLOW_CLEARTEXT_BASE_URL=1`).
#[must_use]
pub fn brain_allows_base_url(base_url: &str, allow_cleartext: bool) -> bool {
    let trimmed = base_url.trim();
    let Some((scheme, after_scheme)) = trimmed.split_once("://") else {
        return false;
    };
    let scheme_lower = scheme.to_ascii_lowercase();
    if scheme_lower != "https" && scheme_lower != "http" {
        return false;
    }
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    if authority.is_empty()
        || authority.chars().any(char::is_whitespace)
        || authority.contains('@')
        || authority.to_ascii_lowercase().contains("%40")
    {
        return false;
    }

    let host = if let Some(rest) = authority.strip_prefix('[') {
        let Some((ipv6, tail)) = rest.split_once(']') else {
            return false;
        };
        if ipv6.is_empty() {
            return false;
        }
        if !tail.is_empty() {
            let Some(port) = tail.strip_prefix(':') else {
                return false;
            };
            if port.is_empty() || !port.chars().all(|c| c.is_ascii_digit()) {
                return false;
            }
        }
        ipv6
    } else {
        match authority.split_once(':') {
            Some((h, port)) => {
                if port.is_empty() || !port.chars().all(|c| c.is_ascii_digit()) {
                    return false;
                }
                h
            }
            None => authority,
        }
    };

    if host.is_empty() {
        return false;
    }

    if scheme_lower == "https" {
        return true;
    }

    let host_no_dot = host.strip_suffix('.').unwrap_or(host);
    allow_cleartext || is_loopback(host_no_dot)
}

/// Plans the free pre-save key check request (`KeyCheck.plan`).
#[must_use]
pub fn plan_key_check(
    provider: &str,
    key: &str,
    base_url: Option<&str>,
    allow_cleartext: bool,
) -> KeyCheckPlan {
    let trimmed_key = key.trim();
    if trimmed_key.is_empty() {
        return KeyCheckPlan::None;
    }
    let Some(route) = key_check_route(provider) else {
        return KeyCheckPlan::None;
    };

    let custom = base_url
        .map(|s| s.trim().trim_end_matches('/'))
        .unwrap_or("");
    let is_custom = !custom.is_empty() && custom != route.base;

    if is_custom && !brain_allows_base_url(custom, allow_cleartext) {
        return KeyCheckPlan::SaveUnchecked;
    }

    let root = if is_custom { custom } else { route.base };
    let url = format!("{root}{}", route.path);
    if !brain_allows_base_url(&url, allow_cleartext) {
        return KeyCheckPlan::SaveUnchecked;
    }

    KeyCheckPlan::Send {
        request: KeyCheckRequest {
            url,
            headers: key_check_headers(provider, trimmed_key),
            timeout_secs: KEY_CHECK_TIMEOUT.as_secs(),
        },
        custom: is_custom,
    }
}

/// Translates an HTTP status code (or `None` on network failure) into a
/// [`KeyCheckVerdict`] (`KeyCheck.verdict`).
#[must_use]
pub const fn key_check_verdict(status: Option<u16>, custom: bool) -> KeyCheckVerdict {
    let Some(code) = status else {
        return if custom {
            KeyCheckVerdict::NotVerified
        } else {
            KeyCheckVerdict::Unreachable
        };
    };
    match code {
        200..=299 => KeyCheckVerdict::Valid,
        401 | 403 => KeyCheckVerdict::Refused,
        402 | 429 => KeyCheckVerdict::Limited,
        400 if !custom => KeyCheckVerdict::Refused, // Gemini answers 400 API_KEY_INVALID
        _ => {
            if custom {
                KeyCheckVerdict::NotVerified
            } else {
                KeyCheckVerdict::Unreachable
            }
        }
    }
}

/// Runs a planned key check asynchronously using an injected HTTP sender
/// (`KeyCheck.check`).
pub async fn check_key_with_sender<F, Fut>(
    provider: &str,
    key: &str,
    base_url: Option<&str>,
    allow_cleartext: bool,
    send: F,
) -> KeyCheckVerdict
where
    F: FnOnce(KeyCheckRequest) -> Fut,
    Fut: Future<Output = Option<u16>>,
{
    match plan_key_check(provider, key, base_url, allow_cleartext) {
        KeyCheckPlan::None => KeyCheckVerdict::Unreachable,
        KeyCheckPlan::SaveUnchecked => KeyCheckVerdict::NotVerified,
        KeyCheckPlan::Send { request, custom } => {
            let status = send(request).await;
            key_check_verdict(status, custom)
        }
    }
}

/// Executes a [`KeyCheckRequest`] over an ephemeral `reqwest::Client`
/// (no cookies, no redirects, 10 s timeout, `Cache-Control: no-store`).
pub async fn send_key_check_http(request: KeyCheckRequest) -> Option<u16> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(request.timeout_secs.max(1)))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .ok()?;
    let mut builder = client.get(&request.url).header("Cache-Control", "no-store");
    for (name, value) in &request.headers {
        builder = builder.header(name.as_str(), value.as_str());
    }
    let response = builder.send().await.ok()?;
    Some(response.status().as_u16())
}

/// Unique identity assigned to each API-key check submission so editing a key
/// and re-pasting identical text invalidates any older in-flight check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KeyCheckId(u64);

impl KeyCheckId {
    /// Generates a fresh process-unique submission identifier.
    #[must_use]
    pub fn next() -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        Self(COUNTER.fetch_add(1, Ordering::Relaxed))
    }

    /// Raw numeric identifier for logging or tests.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Lifecycle phase of a pasted API key (`OnboardingAgentStep.KeyCheckPhase`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyCheckPhase {
    #[default]
    Idle,
    Checking(KeyCheckId),
    SaveFailed,
    Done(KeyCheckVerdict),
}

/// Key input draft with trim-before-save semantics (`FreefallClient/KeychainDraft.swift`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KeyDraft {
    pub value: String,
    replacing: bool,
    save_failed: bool,
}

impl KeyDraft {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn trimmed_value(&self) -> &str {
        self.value.trim()
    }

    #[must_use]
    pub fn can_save(&self) -> bool {
        !self.trimmed_value().is_empty()
    }

    #[must_use]
    pub const fn replacing(&self) -> bool {
        self.replacing
    }

    #[must_use]
    pub const fn save_failed(&self) -> bool {
        self.save_failed
    }

    pub fn begin_replacement(&mut self) {
        self.replacing = true;
        self.save_failed = false;
    }

    /// Trims and saves the key via `persist`. Resets the draft to empty on
    /// success, or marks `save_failed` on failure.
    pub fn save<F>(&mut self, persist: F) -> bool
    where
        F: FnOnce(&str) -> bool,
    {
        let key = self.trimmed_value().to_owned();
        if key.is_empty() {
            return false;
        }
        if !persist(&key) {
            self.save_failed = true;
            return false;
        }
        *self = Self::new();
        true
    }
}

/// API key check/save form state (`OnboardingAgentStep.OnboardingKeyForm`).
///
/// Editing invalidates any prior verdict immediately, and each check receives
/// a unique [`KeyCheckId`] so stale responses from earlier submissions are
/// dropped even if the user pasted identical text again.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OnboardingKeyForm {
    draft: KeyDraft,
    phase: KeyCheckPhase,
}

impl OnboardingKeyForm {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_phase(phase: KeyCheckPhase) -> Self {
        Self {
            draft: KeyDraft::new(),
            phase,
        }
    }

    #[must_use]
    pub const fn draft(&self) -> &KeyDraft {
        &self.draft
    }

    #[must_use]
    pub const fn phase(&self) -> KeyCheckPhase {
        self.phase
    }

    #[must_use]
    pub fn value(&self) -> &str {
        &self.draft.value
    }

    /// Updates the draft key text. If the text changed, immediately clears any
    /// prior check phase back to [`KeyCheckPhase::Idle`].
    pub fn set_value(&mut self, new_value: impl Into<String>) {
        let next = new_value.into();
        if next == self.draft.value {
            return;
        }
        self.draft.value = next;
        self.phase = KeyCheckPhase::Idle;
    }

    #[must_use]
    pub const fn is_checking(&self) -> bool {
        matches!(self.phase, KeyCheckPhase::Checking(_))
    }

    pub fn begin_replacement(&mut self) {
        self.draft.begin_replacement();
        self.phase = KeyCheckPhase::Idle;
    }

    /// Starts an asynchronous check if the draft is non-empty and not already
    /// checking, returning a fresh [`KeyCheckId`].
    pub fn begin_check(&mut self) -> Option<KeyCheckId> {
        if !self.draft.can_save() || self.is_checking() {
            return None;
        }
        let id = KeyCheckId::next();
        self.phase = KeyCheckPhase::Checking(id);
        Some(id)
    }

    /// Completes an in-flight check. Returns `true` only when this draft was
    /// persisted to the credential store.
    pub fn finish<F>(&mut self, id: KeyCheckId, verdict: KeyCheckVerdict, persist: F) -> bool
    where
        F: FnOnce(&str) -> bool,
    {
        if self.phase != KeyCheckPhase::Checking(id) {
            return false;
        }
        if !verdict.saves() {
            self.phase = KeyCheckPhase::Done(verdict);
            return false;
        }
        self.save(verdict, persist)
    }

    /// Saves the current draft without verifying it against the provider.
    pub fn save_unchecked<F>(&mut self, persist: F) -> bool
    where
        F: FnOnce(&str) -> bool,
    {
        self.save(KeyCheckVerdict::NotVerified, persist)
    }

    fn save<F>(&mut self, verdict: KeyCheckVerdict, persist: F) -> bool
    where
        F: FnOnce(&str) -> bool,
    {
        let saved = self.draft.save(persist);
        self.phase = if saved {
            KeyCheckPhase::Done(verdict)
        } else {
            KeyCheckPhase::SaveFailed
        };
        saved
    }
}

/// Snapshot of an in-flight key check emitted to the host runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingKeyCheck {
    pub id: KeyCheckId,
    pub provider: String,
    pub account: String,
    pub key: String,
}

// ============================================================================
// Codex Launch, Rolling LoginOutput & Sign-In Lifecycle (ChatGPTPlanOption.swift)
// ============================================================================

/// Trusted `codex` binary path, trimmed environment, and home folder
/// (`ChatGPTPlanOption.CodexLaunch`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodexLaunch {
    pub codex: PathBuf,
    pub env: HashMap<String, String>,
    pub home: PathBuf,
}

/// Discovers a trusted `codex` binary and constructs its trimmed, key-free
/// child environment (`AppState.codexLaunch`).
#[must_use]
pub fn discover_codex_launch() -> Option<CodexLaunch> {
    let env: HashMap<String, String> = std::env::vars().collect();
    let home = default_home_dir(&env)?;
    let nvm_bins = discover_nvm_bins(&home);
    let cwd = std::env::current_dir().ok();
    discover_codex_launch_with(
        &env,
        &home,
        &nvm_bins,
        cwd.as_deref(),
        cfg!(windows),
        ff_accounts::trusted_executable_default,
        |dir| dir.is_dir() && ff_chatgpt_plan::safe_owner_path(dir),
        |_path, _timeout| true,
    )
}

/// Testable variant of [`discover_codex_launch`] with injectable trust and probe hooks.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn discover_codex_launch_with<T, D, W>(
    env: &HashMap<String, String>,
    home: &Path,
    nvm_bins: &[PathBuf],
    cwd: Option<&Path>,
    windows: bool,
    is_trusted: T,
    is_safe_dir: D,
    works: W,
) -> Option<CodexLaunch>
where
    T: FnMut(&Path) -> bool,
    D: FnMut(&Path) -> bool,
    W: FnMut(&Path, Duration) -> bool,
{
    let explicit = env.get("FREEFALL_CODEX_BIN").map(String::as_str);
    let codex = ff_chatgpt_plan::find_codex_with_hooks(
        explicit, env, home, nvm_bins, cwd, windows, is_trusted, works,
    )?;
    let trimmed =
        ff_chatgpt_plan::child_env_with_trust(&codex, env, home, nvm_bins, windows, is_safe_dir);
    Some(CodexLaunch {
        codex,
        env: trimmed,
        home: home.to_path_buf(),
    })
}

fn default_home_dir(env: &HashMap<String, String>) -> Option<PathBuf> {
    let (primary, fallback) = if cfg!(windows) {
        ("USERPROFILE", "HOME")
    } else {
        ("HOME", "USERPROFILE")
    };
    env.get(primary)
        .or_else(|| env.get(fallback))
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

fn discover_nvm_bins(home: &Path) -> Vec<PathBuf> {
    let versions_dir = home.join(".nvm").join("versions").join("node");
    let Ok(entries) = std::fs::read_dir(versions_dir) else {
        return Vec::new();
    };
    entries
        .flatten()
        .map(|entry| entry.path().join("bin"))
        .collect()
}

/// Thread-safe rolling 8 KiB output collector for `codex login`
/// (`ChatGPTPlanOption.LoginOutput`).
///
/// While `codex login` runs, only complete lines are searched so an OpenAI
/// sign-in link split across two pipe chunks is never offered half-cut.
/// Once the link is offered, subsequent chunks are ignored and the buffer is
/// cleared immediately.
pub struct LoginOutput {
    state: Mutex<LoginOutputState>,
}

struct LoginOutputState {
    seen: String,
    offered: bool,
    did_time_out: bool,
}

impl Default for LoginOutput {
    fn default() -> Self {
        Self::new()
    }
}

impl LoginOutput {
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Mutex::new(LoginOutputState {
                seen: String::new(),
                offered: false,
                did_time_out: false,
            }),
        }
    }

    /// Appends raw bytes from `codex login` and returns the OpenAI sign-in URL
    /// the first time a valid link appears.
    ///
    /// Pass `last = false` while streaming (searches only completed lines) and
    /// `last = true` on EOF to scan any remaining trailing line.
    pub fn add(&self, chunk: &[u8], last: bool) -> Option<String> {
        let mut guard = self.state.lock();
        if guard.offered {
            return None;
        }
        if !chunk.is_empty() {
            guard.seen.push_str(&String::from_utf8_lossy(chunk));
            retain_tail_bytes(&mut guard.seen, LOGIN_OUTPUT_LIMIT);
        }
        let searchable = if last {
            guard.seen.as_str()
        } else {
            match guard.seen.rfind(['\n', '\r']) {
                Some(idx) => &guard.seen[..idx],
                None => "",
            }
        };
        let url = ff_chatgpt_plan::sign_in_page(searchable)?;
        guard.offered = true;
        guard.seen.clear();
        Some(url)
    }

    /// Marks the login process as having exceeded [`CODEX_SIGN_IN_TIMEOUT`].
    pub fn mark_timed_out(&self) {
        self.state.lock().did_time_out = true;
    }

    /// Returns `true` if [`Self::mark_timed_out`] was called.
    #[must_use]
    pub fn timed_out(&self) -> bool {
        self.state.lock().did_time_out
    }
}

/// Retains at most `max_bytes` from the end of `s`, aligned cleanly to a UTF-8
/// character boundary.
fn retain_tail_bytes(s: &mut String, max_bytes: usize) {
    if s.len() <= max_bytes {
        return;
    }
    let mut start = s.len() - max_bytes;
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    s.drain(..start);
}

/// Follow-up action requested after a successful ChatGPT sign-in
/// (`AppState.useNewChatGPTSignIn`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatGptSignInPostAction {
    /// Switched the active provider to `ChatGPT plan`.
    SwitchedToChatGptPlan,
    /// Already on `ChatGPT plan` with a running brain: restart it so Codex reads the new sign-in.
    RestartBrainForNewSignIn,
    /// Already on `ChatGPT plan` and no brain is currently running.
    NoChange,
}

/// Pure state machine modeling the exact cancellation and status-check
/// abandonment semantics of `AppState.signInToChatGPT()`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChatGptSignInTracker {
    active: bool,
    cancelled: bool,
    login_ended: bool,
    abandoned: bool,
    exit_code: Option<i32>,
    timed_out: bool,
}

/// Outcome of calling [`ChatGptSignInTracker::cancel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelSignInOutcome {
    /// No sign-in was active.
    Ignored,
    /// `codex login` is still running: caller should terminate the child process.
    StopLoginProcess,
    /// `codex login` already exited and only `codex login status` was pending:
    /// abandoned immediately so a hanging status check cannot block cancellation.
    AbandonedStatusCheck,
}

impl ChatGptSignInTracker {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active
    }

    #[must_use]
    pub const fn is_abandoned(&self) -> bool {
        self.abandoned
    }

    /// Starts a new sign-in attempt. Returns `false` if one is already waiting.
    pub fn begin(&mut self, state: &mut AgentStepState, codex_available: bool) -> bool {
        if matches!(state.chatgpt_signing_in, SignInProgress::Waiting { .. }) {
            return false;
        }
        if !codex_available {
            state.chatgpt_sign_in = SignInStatus::Missing;
            state.chatgpt_signing_in =
                SignInProgress::Failed(CODEX_NOT_INSTALLED_MESSAGE.to_owned());
            self.reset();
            return false;
        }
        self.active = true;
        self.cancelled = false;
        self.login_ended = false;
        self.abandoned = false;
        self.exit_code = None;
        self.timed_out = false;
        state.chatgpt_signing_in = SignInProgress::Waiting { page: None };
        true
    }

    /// Records an OpenAI HTTPS sign-in page URL printed by `codex login`.
    pub fn on_page(&self, state: &mut AgentStepState, url: String) {
        if !self.active || self.abandoned {
            return;
        }
        if matches!(state.chatgpt_signing_in, SignInProgress::Waiting { .. }) {
            state.chatgpt_signing_in = SignInProgress::Waiting { page: Some(url) };
        }
    }

    /// Records that `codex login` exited. Returns `true` when the caller should
    /// run `codex login status` and feed the result into [`Self::on_status_checked`].
    pub fn on_login_exit(&mut self, exit_code: Option<i32>, timed_out: bool) -> bool {
        if !self.active {
            return false;
        }
        self.login_ended = true;
        self.exit_code = exit_code;
        self.timed_out = timed_out;
        !self.abandoned
    }

    /// Cancels an active sign-in attempt.
    pub fn cancel(&mut self, state: &mut AgentStepState) -> CancelSignInOutcome {
        if !self.active {
            return CancelSignInOutcome::Ignored;
        }
        self.cancelled = true;
        if !self.login_ended {
            return CancelSignInOutcome::StopLoginProcess;
        }
        self.abandoned = true;
        self.active = false;
        state.chatgpt_signing_in = SignInProgress::Failed("Sign-in cancelled.".to_owned());
        CancelSignInOutcome::AbandonedStatusCheck
    }

    /// Completes the sign-in flow once `codex login status` returns.
    ///
    /// Returns `Some(post_action)` on success, or `None` when abandoned or failed.
    pub fn on_status_checked(
        &mut self,
        state: &mut AgentStepState,
        after: SignInStatus,
        brain_running: bool,
    ) -> Option<ChatGptSignInPostAction> {
        if !self.active || self.abandoned {
            return None;
        }
        self.active = false;
        state.chatgpt_sign_in = after;
        if let Some(why) =
            ff_chatgpt_plan::sign_in_failure(self.exit_code, self.timed_out, self.cancelled, after)
        {
            state.chatgpt_signing_in = SignInProgress::Failed(why);
            return None;
        }
        state.chatgpt_signing_in = SignInProgress::Idle;
        Some(state.use_new_chatgpt_sign_in(brain_running))
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Runs `codex login status` with `launch`'s trimmed environment and hard
/// deadline, returning only the classified [`SignInStatus`].
#[must_use]
pub fn run_codex_login_status(launch: &CodexLaunch, timeout: Duration) -> SignInStatus {
    let mut cmd = Command::new(&launch.codex);
    cmd.args(["login", "status"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env_clear()
        .envs(&launch.env)
        .current_dir(&launch.home);

    let Ok(mut child) = cmd.spawn() else {
        return SignInStatus::Unknown;
    };
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let (done_tx, done_rx) = mpsc::channel();
    let mut readers = 0usize;

    if let Some(out) = stdout {
        let shared = Arc::clone(&buf);
        let tx = done_tx.clone();
        readers += 1;
        thread::spawn(move || {
            drain_capped(out, &shared, STATUS_OUTPUT_LIMIT);
            let _ = tx.send(());
        });
    }
    if let Some(err) = stderr {
        let shared = Arc::clone(&buf);
        let tx = done_tx.clone();
        readers += 1;
        thread::spawn(move || {
            drain_capped(err, &shared, STATUS_OUTPUT_LIMIT);
            let _ = tx.send(());
        });
    }
    drop(done_tx);

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    stop_child(&mut child);
                    return SignInStatus::Unknown;
                }
                thread::sleep(Duration::from_millis(50));
            }
            Err(_) => {
                stop_child(&mut child);
                return SignInStatus::Unknown;
            }
        }
    };

    let eof_deadline = Instant::now() + Duration::from_millis(300);
    let mut finished = 0usize;
    while finished < readers {
        let Some(remaining) = eof_deadline.checked_duration_since(Instant::now()) else {
            break;
        };
        if done_rx.recv_timeout(remaining).is_ok() {
            finished += 1;
        } else {
            break;
        }
    }

    let code = status.and_then(|s| s.code()).unwrap_or(-1);
    let raw = buf.lock().clone();
    let text = String::from_utf8_lossy(&raw);
    ff_chatgpt_plan::classify_login_status(code, &text)
}

/// Handle returned by [`spawn_codex_login`] allowing the caller to cancel the
/// running `codex login` process cleanly.
pub struct CodexLoginHandle {
    cancel_flag: Arc<AtomicBool>,
}

impl CodexLoginHandle {
    /// Signals the background `codex login` process to terminate.
    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
    }
}

/// Runs `codex login` with the default [`CODEX_SIGN_IN_TIMEOUT`] deadline.
pub fn spawn_codex_login_default<FPage, FDone>(
    launch: CodexLaunch,
    on_page: FPage,
    on_done: FDone,
) -> CodexLoginHandle
where
    FPage: Fn(String) + Send + Sync + 'static,
    FDone: FnOnce(Option<i32>, bool) + Send + 'static,
{
    spawn_codex_login(launch, CODEX_SIGN_IN_TIMEOUT, on_page, on_done)
}

/// Runs `codex login` in background threads with `launch`'s trimmed environment,
/// streaming output through [`LoginOutput`] to detect the OpenAI sign-in URL
/// and enforcing `timeout` (default [`CODEX_SIGN_IN_TIMEOUT`]).
pub fn spawn_codex_login<FPage, FDone>(
    launch: CodexLaunch,
    timeout: Duration,
    on_page: FPage,
    on_done: FDone,
) -> CodexLoginHandle
where
    FPage: Fn(String) + Send + Sync + 'static,
    FDone: FnOnce(Option<i32>, bool) + Send + 'static,
{
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel_flag);
    let on_page = Arc::new(on_page);

    thread::spawn(move || {
        let mut cmd = Command::new(&launch.codex);
        cmd.args(CODEX_SIGN_IN_ARGS)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env_clear()
            .envs(&launch.env)
            .current_dir(&launch.home);

        let Ok(mut child) = cmd.spawn() else {
            on_done(None, false);
            return;
        };

        let output = Arc::new(LoginOutput::new());
        let (eof_tx, eof_rx) = mpsc::channel();
        let mut readers = 0usize;

        if let Some(stdout) = child.stdout.take() {
            let out = Arc::clone(&output);
            let cb = Arc::clone(&on_page);
            let tx = eof_tx.clone();
            readers += 1;
            thread::spawn(move || {
                stream_login_pipe(stdout, &out, cb.as_ref());
                let _ = tx.send(());
            });
        }
        if let Some(stderr) = child.stderr.take() {
            let out = Arc::clone(&output);
            let cb = Arc::clone(&on_page);
            let tx = eof_tx.clone();
            readers += 1;
            thread::spawn(move || {
                stream_login_pipe(stderr, &out, cb.as_ref());
                let _ = tx.send(());
            });
        }
        drop(eof_tx);

        let deadline = Instant::now() + timeout;
        let exit_code = loop {
            if cancel_worker.load(Ordering::SeqCst) {
                stop_child(&mut child);
                break child.try_wait().ok().flatten().and_then(|s| s.code());
            }
            match child.try_wait() {
                Ok(Some(st)) => break st.code(),
                Ok(None) => {
                    if Instant::now() >= deadline {
                        output.mark_timed_out();
                        stop_child(&mut child);
                        break child.try_wait().ok().flatten().and_then(|s| s.code());
                    }
                    thread::sleep(Duration::from_millis(50));
                }
                Err(_) => {
                    stop_child(&mut child);
                    break None;
                }
            }
        };

        // Brief bounded wait for reader threads so trailing output is scanned
        // without hanging if a grandchild kept a pipe descriptor open.
        let eof_deadline = Instant::now() + Duration::from_millis(250);
        let mut finished = 0usize;
        while finished < readers {
            let Some(remaining) = eof_deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            if eof_rx.recv_timeout(remaining).is_ok() {
                finished += 1;
            } else {
                break;
            }
        }
        if let Some(url) = output.add(&[], true) {
            on_page(url);
        }
        on_done(exit_code, output.timed_out());
    });

    CodexLoginHandle { cancel_flag }
}

/// Runs all subscription agent CLI status checks concurrently
/// (`AppState.checkAgentAccounts`).
#[must_use]
pub fn detect_agent_accounts_blocking() -> BTreeMap<AgentCli, AccountStatus> {
    let env = ff_accounts::env_map_from_os();
    let Some(home) = ff_accounts::default_home(&env) else {
        return AgentCli::ALL
            .iter()
            .copied()
            .map(|cli| (cli, AccountStatus::Missing))
            .collect();
    };
    ff_accounts::detect(AgentCli::ALL, &env, &home, ACCOUNT_CHECK_TIMEOUT)
}

fn stream_login_pipe<R: Read>(
    mut reader: R,
    output: &LoginOutput,
    on_page: &(dyn Fn(String) + Send + Sync),
) {
    let mut chunk = [0u8; 4096];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if let Some(url) = output.add(&chunk[..n], false) {
                    on_page(url);
                }
            }
        }
    }
}

fn drain_capped<R: Read>(mut reader: R, out: &Mutex<Vec<u8>>, limit: usize) {
    let mut chunk = [0u8; 4096];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let mut guard = out.lock();
                if guard.len() < limit {
                    let take = (limit - guard.len()).min(n);
                    guard.extend_from_slice(&chunk[..take]);
                }
            }
        }
    }
}

fn stop_child(child: &mut Child) {
    let _ = child.kill();
    let deadline = Instant::now() + PROCESS_STOP_GRACE;
    while Instant::now() < deadline {
        if matches!(child.try_wait(), Ok(Some(_)) | Err(_)) {
            return;
        }
        thread::sleep(Duration::from_millis(25));
    }
}

// ============================================================================
// Agent Step State & Side-Effect Actions
// ============================================================================

/// Status of the pre-consent instant dry-run (`"scroll down"`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FirstLookState {
    #[default]
    Idle,
    Running,
    Done {
        elapsed_ms: Option<u64>,
    },
    Failed(String),
}

/// Typed side-effect actions emitted by [`show_agent_step`],
/// [`show_chatgpt_plan_row`], and [`show_chatgpt_sign_in_controls`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentStepAction {
    RunFirstLook,
    CheckAgentAccounts,
    CheckChatGptPlan,
    ProviderChanged {
        provider: String,
        model: String,
    },
    ApplyBrainSettings {
        provider: String,
        model: String,
    },
    CheckAndSaveKey(PendingKeyCheck),
    SaveKeyUnchecked {
        provider: String,
        account: String,
        key: String,
    },
    StartChatGptSignIn,
    CancelChatGptSignIn,
    OpenSignInUrl(String),
    ToggleChatGptPlan(bool),
}

/// Complete UI & workflow state for Onboarding Step 1 (Agent) and the ChatGPT
/// plan option controls.
#[derive(Debug, Clone)]
pub struct AgentStepState {
    pub provider: String,
    pub model: String,
    pub saved_keys: BTreeSet<String>,
    pub agent_accounts: BTreeMap<AgentCli, AccountStatus>,
    pub chatgpt_sign_in: SignInStatus,
    pub chatgpt_signing_in: SignInProgress,
    pub manual_open: Option<bool>,
    pub key_form: OnboardingKeyForm,
    pub local_base_url: Option<String>,
    pub voice_stays_local: bool,
    pub first_look_available: bool,
    pub first_look_running: bool,
    pub first_look_state: FirstLookState,
    pub brain_note: Option<String>,
    pub is_static: bool,
    pub provider_before_chatgpt: Option<String>,
    pub model_before_chatgpt: Option<String>,
    pub picks: ModelPicks,
    accounts_auto_checked: bool,
    chatgpt_auto_checked: bool,
}

impl Default for AgentStepState {
    fn default() -> Self {
        let picks = ModelPicks::builtin_defaults();
        let model = preselected_model(DEFAULT_PROVIDER, &picks);
        Self {
            provider: DEFAULT_PROVIDER.to_owned(),
            model,
            saved_keys: BTreeSet::new(),
            agent_accounts: BTreeMap::new(),
            chatgpt_sign_in: SignInStatus::Unchecked,
            chatgpt_signing_in: SignInProgress::Idle,
            manual_open: None,
            key_form: OnboardingKeyForm::new(),
            local_base_url: None,
            voice_stays_local: false,
            first_look_available: false,
            first_look_running: false,
            first_look_state: FirstLookState::Idle,
            brain_note: None,
            is_static: false,
            provider_before_chatgpt: None,
            model_before_chatgpt: None,
            picks,
            accounts_auto_checked: false,
            chatgpt_auto_checked: false,
        }
    }
}

impl AgentStepState {
    /// Selected provider specification (`OnboardingView.chosen`).
    #[must_use]
    pub fn chosen(&self) -> &'static AgentProviderSpec {
        provider_by_name(&self.provider)
    }

    /// Returns `true` if `account` has a saved API key in the credential vault.
    #[must_use]
    pub fn key_is_saved(&self, account: &str) -> bool {
        self.saved_keys.contains(account)
    }

    /// Returns `true` when the selected provider either needs no key or has its
    /// key saved (`OnboardingView.hasKey`).
    #[must_use]
    pub fn has_key(&self) -> bool {
        self.chosen()
            .key_account
            .map(|account| self.key_is_saved(account))
            .unwrap_or(true)
    }

    /// True while agent CLI sign-in detection has not started or is still running.
    #[must_use]
    pub fn checking_accounts(&self) -> bool {
        self.agent_accounts.is_empty()
            || self
                .agent_accounts
                .values()
                .any(|&status| status == AccountStatus::Checking)
    }

    /// Signed-in subscription CLIs in fixed display order (`OnboardingView.signedInCLIs`).
    #[must_use]
    pub fn signed_in_clis(&self) -> Vec<AgentCli> {
        ff_accounts::signed_in(&self.agent_accounts)
    }

    /// Whether `"Configure manually"` is expanded (`OnboardingView.showManual`).
    ///
    /// Opens automatically when no signed-in account was found, or when a
    /// manual provider is already configured (its key is saved, or Ollama).
    /// Stays folded on first run when a signed-in account is available and no
    /// manual key is saved yet.
    #[must_use]
    pub fn show_manual(&self) -> bool {
        let manual = is_manual_provider(&self.provider);
        self.manual_open.unwrap_or_else(|| {
            (self.signed_in_clis().is_empty() && !self.checking_accounts())
                || (manual && self.has_key())
        })
    }

    /// Plain-English data recipient sentence for `provider` with Live off,
    /// matching `OnboardingView.dataLine(_:)`.
    #[must_use]
    pub fn data_line(&self, provider: &str) -> String {
        let model = if provider == self.provider {
            self.model.clone()
        } else {
            preselected_model(provider, &self.picks)
        };
        let recs = recipients(&RecipientConfig {
            provider,
            model: Some(model.as_str()),
            live_provider: None,
            openai_key: self.key_is_saved("OPENAI_API_KEY"),
            local_base_url: self.local_base_url.as_deref(),
            voice_local: self.voice_stays_local,
            decider: None,
            brain_specs: &[],
        });
        if recs.is_empty() {
            "Data stays on this device".to_owned()
        } else {
            format!("Data goes to {}", disclosure_list(&recs))
        }
    }

    /// One-line summary of the pre-consent first-look dry run (`OnboardingView.firstLookLine`).
    #[must_use]
    pub fn first_look_line(&self) -> Option<String> {
        match &self.first_look_state {
            FirstLookState::Idle => None,
            FirstLookState::Running => Some(
                self.brain_note
                    .clone()
                    .unwrap_or_else(|| "Starting SkyStrike on this device".to_owned()),
            ),
            FirstLookState::Done { elapsed_ms } => {
                let time = elapsed_ms
                    .map(|ms| format!(" in {ms} ms"))
                    .unwrap_or_default();
                Some(format!(
                    "Done{time}: \u{201C}{INSTANT_DEMO_TEXT}\u{201D} became a scroll, with no model. Dry run, nothing moved."
                ))
            }
            FirstLookState::Failed(why) => Some(why.clone()),
        }
    }

    /// True when the Codex sign-in callout should appear under `"Signed in on this device"`.
    #[must_use]
    pub fn show_codex_sign_in_prompt(&self) -> bool {
        if self.checking_accounts() {
            return false;
        }
        matches!(
            self.agent_accounts.get(&AgentCli::Codex),
            Some(AccountStatus::SignedOut | AccountStatus::ApiKeyOnly)
        ) || self.chatgpt_signing_in != SignInProgress::Idle
    }

    /// Selects a provider and its preselected model (`OnboardingView.pick`).
    /// Resets the API key form whenever the provider changes.
    pub fn pick(&mut self, name: &str) -> bool {
        let spec = provider_by_name(name);
        let before = self.provider.clone();
        self.provider = spec.name.to_owned();
        self.model = preselected_model(spec.name, &self.picks);
        if self.provider != before {
            self.key_form = OnboardingKeyForm::new();
            true
        } else {
            false
        }
    }

    /// Handles clicking an account card action button (`OnboardingView.use`).
    pub fn use_cli(&mut self, cli: AgentCli) -> AgentStepAction {
        match cli.route() {
            AgentRoute::Provider(name) => {
                self.pick(name);
            }
            AgentRoute::Manual(name) => {
                self.pick(name);
                self.manual_open = Some(true);
            }
        }
        AgentStepAction::ProviderChanged {
            provider: self.provider.clone(),
            model: self.model.clone(),
        }
    }

    /// Marks all CLIs as `Checking` prior to launching parallel detection.
    pub fn begin_account_check(&mut self) {
        self.accounts_auto_checked = true;
        self.agent_accounts = AgentCli::ALL
            .iter()
            .copied()
            .map(|cli| (cli, AccountStatus::Checking))
            .collect();
    }

    /// Applies completed CLI detection results and synchronizes
    /// `chatgpt_sign_in` from Codex's status (`AppState.checkAgentAccounts`).
    pub fn apply_agent_accounts(&mut self, found: BTreeMap<AgentCli, AccountStatus>) {
        self.chatgpt_sign_in = match found.get(&AgentCli::Codex).copied() {
            Some(AccountStatus::SignedIn) => SignInStatus::ChatGpt,
            Some(AccountStatus::ApiKeyOnly) => SignInStatus::ApiKey,
            Some(AccountStatus::SignedOut) => SignInStatus::SignedOut,
            Some(AccountStatus::Missing) => SignInStatus::Missing,
            _ => SignInStatus::Unknown,
        };
        self.agent_accounts = found;
    }

    /// Returns `true` when the active provider is `"ChatGPT plan"`.
    #[must_use]
    pub fn use_chatgpt_plan(&self) -> bool {
        self.provider == CHATGPT_PROVIDER_NAME
    }

    /// Toggles `"Use my ChatGPT plan"`, remembering the prior provider/model
    /// and restoring a real provider (never Demo) when turned off
    /// (`AppState.setUseChatGPTPlan`).
    pub fn set_use_chatgpt_plan(&mut self, on: bool) -> bool {
        if on == self.use_chatgpt_plan() {
            return false;
        }
        if on {
            self.provider_before_chatgpt = Some(self.provider.clone());
            self.model_before_chatgpt = Some(self.model.clone());
            self.provider = CHATGPT_PROVIDER_NAME.to_owned();
            self.model = provider_by_name(CHATGPT_PROVIDER_NAME)
                .default_model
                .to_owned();
        } else {
            let before = self.provider_before_chatgpt.as_deref();
            let restored = provider_after_chatgpt_off(before);
            self.provider = restored.to_owned();
            let restored_model = if before == Some(restored) {
                self.model_before_chatgpt.clone()
            } else {
                None
            };
            self.model = restored_model.unwrap_or_else(|| preselected_model(restored, &self.picks));
        }
        self.key_form = OnboardingKeyForm::new();
        true
    }

    /// Applies a newly completed ChatGPT sign-in (`AppState.useNewChatGPTSignIn`).
    pub fn use_new_chatgpt_sign_in(&mut self, brain_running: bool) -> ChatGptSignInPostAction {
        if !self.agent_accounts.is_empty() {
            self.agent_accounts
                .insert(AgentCli::Codex, AccountStatus::SignedIn);
        }
        if !self.use_chatgpt_plan() {
            self.set_use_chatgpt_plan(true);
            ChatGptSignInPostAction::SwitchedToChatGptPlan
        } else if brain_running {
            ChatGptSignInPostAction::RestartBrainForNewSignIn
        } else {
            ChatGptSignInPostAction::NoChange
        }
    }

    /// Computes the readiness offer when the current provider cannot do real work
    /// (`AppState.modelOffer`).
    #[must_use]
    pub fn model_offer(&self) -> Option<AgentModelOffer> {
        model_offer(&self.provider, self.chatgpt_sign_in, |account| {
            self.key_is_saved(account)
        })
    }

    /// Accepts the active [`AgentModelOffer`] (`AppState.acceptModelOffer`).
    /// Returns `Some(provider_name)` if switched, or `None` when the caller
    /// should open Settings > Models.
    pub fn accept_model_offer(&mut self) -> Option<String> {
        let target = self.model_offer()?.provider?;
        if target == CHATGPT_PROVIDER_NAME {
            self.set_use_chatgpt_plan(true);
        } else {
            self.provider = target.clone();
            self.model = preselected_model(&target, &self.picks);
            self.key_form = OnboardingKeyForm::new();
        }
        Some(target)
    }

    /// Records a newly saved key for `account`. When the scripted Demo model is
    /// selected, immediately switches to that key's provider (`AppState.keySaved`).
    pub fn on_key_saved(&mut self, account: &str) -> Option<&'static str> {
        self.saved_keys.insert(account.to_owned());
        if let Some(next_provider) = provider_after_saving_key(&self.provider, account) {
            self.provider = next_provider.to_owned();
            self.model = preselected_model(next_provider, &self.picks);
            return Some(next_provider);
        }
        None
    }

    /// Initiates a key check for the currently selected provider
    /// (`OnboardingView.checkAndSaveKey`).
    pub fn begin_key_check(&mut self) -> Option<PendingKeyCheck> {
        let chosen = self.chosen();
        let account = chosen.key_account?;
        let id = self.key_form.begin_check()?;
        Some(PendingKeyCheck {
            id,
            provider: chosen.name.to_owned(),
            account: account.to_owned(),
            key: self.key_form.value().to_owned(),
        })
    }

    /// Finishes an asynchronous key check only if the provider and field text
    /// still match the submitted check.
    pub fn complete_key_check<F>(
        &mut self,
        pending: &PendingKeyCheck,
        verdict: KeyCheckVerdict,
        persist: F,
    ) -> bool
    where
        F: FnOnce(&str) -> bool,
    {
        if self.provider != pending.provider || self.key_form.value() != pending.key {
            return false;
        }
        if self.key_form.finish(pending.id, verdict, persist) {
            self.on_key_saved(&pending.account);
            return true;
        }
        false
    }

    /// Saves the current key draft without remote verification (`"Save without checking"`).
    pub fn save_key_unchecked<F>(&mut self, persist: F) -> bool
    where
        F: FnOnce(&str) -> bool,
    {
        let Some(account) = self.chosen().key_account else {
            return false;
        };
        if self.key_form.save_unchecked(persist) {
            self.on_key_saved(account);
            return true;
        }
        false
    }

    /// Reads the `FREEFALL_ALLOW_CLEARTEXT_BASE_URL` environment toggle and
    /// computes the custom base URL for `provider` from `env` + optional TOML
    /// config text.
    #[must_use]
    pub fn resolve_key_check_base_url(
        provider: &str,
        env: &HashMap<String, String>,
        config_text: Option<&str>,
    ) -> (Option<String>, bool) {
        let base = key_check_vendor(provider)
            .and_then(|vendor| ff_disclosure::base_url(vendor, env, config_text));
        let allow_cleartext = env
            .get("FREEFALL_ALLOW_CLEARTEXT_BASE_URL")
            .is_some_and(|v| v == "1");
        (base, allow_cleartext)
    }
}

/// Short badge glyph representing a subscription CLI (`OnboardingView.accountIcon`).
#[must_use]
pub const fn account_icon_glyph(cli: AgentCli) -> &'static str {
    match cli {
        AgentCli::Codex => "GPT",
        AgentCli::Claude => "*",
        AgentCli::Antigravity => "▲",
    }
}

// ============================================================================
// Egui Widgets: Onboarding Step 1 (Agent) & ChatGPT Plan Controls
// ============================================================================

/// Renders Onboarding Step 1 (Agent) inside `ui` (`OnboardingAgentStep.swift`).
pub fn show_agent_step(
    ui: &mut Ui,
    state: &mut AgentStepState,
    colors: &ObColors,
    a11y: &mut AccessibilityLog,
) -> Vec<AgentStepAction> {
    let mut actions = Vec::new();

    // Ask each agent CLI whether it is signed in, once, when this page appears.
    if state.agent_accounts.is_empty() && !state.is_static && !state.accounts_auto_checked {
        state.begin_account_check();
        actions.push(AgentStepAction::CheckAgentAccounts);
    }

    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 16.0;

        render_first_look_section(ui, state, colors, a11y, &mut actions);
        render_signed_in_section(ui, state, colors, a11y, &mut actions);
        render_manual_section(ui, state, colors, a11y, &mut actions);
        render_demo_section(ui, state, colors, a11y, &mut actions);
    });

    actions
}

fn render_first_look_section(
    ui: &mut Ui,
    state: &AgentStepState,
    colors: &ObColors,
    a11y: &mut AccessibilityLog,
    actions: &mut Vec<AgentStepAction>,
) {
    if !state.first_look_available && state.first_look_state == FirstLookState::Idle {
        return;
    }
    let button_label = if state.first_look_state == FirstLookState::Idle {
        format!("See it work first: try \u{201C}{INSTANT_DEMO_TEXT}\u{201D}")
    } else {
        format!("Try \u{201C}{INSTANT_DEMO_TEXT}\u{201D} again")
    };
    let enabled = !state.first_look_running && state.first_look_available;

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        if ob_text_button(
            ui,
            colors,
            &button_label,
            true,
            enabled,
            FIRST_LOOK_HINT,
            a11y,
        )
        .clicked()
        {
            actions.push(AgentStepAction::RunFirstLook);
        }
        if let Some(line) = state.first_look_line() {
            a11y.record_label(line.clone());
            ui.label(
                RichText::new(line)
                    .font(FontId::proportional(13.0))
                    .color(colors.ink2),
            );
        }
    });
}

fn render_signed_in_section(
    ui: &mut Ui,
    state: &mut AgentStepState,
    colors: &ObColors,
    a11y: &mut AccessibilityLog,
    actions: &mut Vec<AgentStepAction>,
) {
    let checking = state.checking_accounts();
    let signed_in = state.signed_in_clis();

    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 8.0;

        ui.horizontal(|ui| {
            a11y.record_label("Signed in on this device");
            ui.label(
                RichText::new("Signed in on this device")
                    .font(FontId::proportional(15.5))
                    .strong()
                    .color(colors.ink),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let check_enabled = !(checking && !state.agent_accounts.is_empty());
                if ob_text_button(
                    ui,
                    colors,
                    "Check again",
                    true,
                    check_enabled,
                    "Asks the Codex, Claude and Antigravity command line tools again whether they are signed in",
                    a11y,
                )
                .clicked()
                {
                    state.begin_account_check();
                    actions.push(AgentStepAction::CheckAgentAccounts);
                }
            });
        });

        if checking {
            a11y.record_label("Looking for agents signed in on this device");
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                if state.is_static {
                    ui.label(
                        RichText::new("⏳")
                            .font(FontId::proportional(13.0))
                            .color(colors.ink2),
                    );
                } else {
                    ui.add(egui::Spinner::new().size(14.0).color(colors.ink2));
                }
                ui.label(
                    RichText::new("Looking for agents signed in on this device")
                        .font(FontId::proportional(13.0))
                        .color(colors.ink2),
                );
            });
        } else if signed_in.is_empty() {
            let empty_msg = "No signed-in agent found on this device. Set one up below.";
            a11y.record_label(empty_msg);
            ui.label(
                RichText::new(empty_msg)
                    .font(FontId::proportional(13.0))
                    .color(colors.ink2),
            );
        } else {
            egui::Frame::new()
                .fill(colors.card)
                .stroke(Stroke::new(1.0, colors.line))
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::symmetric(0, 2))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 0.0;
                        for (idx, cli) in signed_in.iter().copied().enumerate() {
                            if idx > 0 {
                                let (sep_rect, _) = ui.allocate_exact_size(
                                    Vec2::new(ui.available_width(), 1.0),
                                    Sense::hover(),
                                );
                                let line_rect = egui::Rect::from_min_max(
                                    egui::pos2(sep_rect.left() + 58.0, sep_rect.top()),
                                    sep_rect.max,
                                );
                                ui.painter()
                                    .rect_filled(line_rect, CornerRadius::ZERO, colors.line);
                            }
                            render_account_row(ui, state, cli, colors, a11y, actions);
                        }
                    });
                });
        }

        if state.show_codex_sign_in_prompt() {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 6.0;
                ui.label(
                    RichText::new("Codex is on this device but not signed in with ChatGPT. Sign in to use your ChatGPT plan, with no API key.")
                        .font(FontId::proportional(13.0))
                        .color(colors.ink2),
                );
                actions.extend(show_chatgpt_sign_in_controls(ui, state, colors, a11y));
            });
        }

        ui.label(
            RichText::new(AGENT_ACCOUNTS_PRIVACY_NOTE)
                .font(FontId::proportional(11.5))
                .color(colors.ink2),
        );
    });
}

fn render_account_row(
    ui: &mut Ui,
    state: &mut AgentStepState,
    cli: AgentCli,
    colors: &ObColors,
    a11y: &mut AccessibilityLog,
    actions: &mut Vec<AgentStepAction>,
) {
    let selected = match cli.route() {
        AgentRoute::Provider(name) => state.provider == name,
        AgentRoute::Manual(_) => false,
    };

    egui::Frame::new()
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;

                // 34 x 34 rounded icon badge
                let (badge_rect, _) = ui.allocate_exact_size(Vec2::splat(34.0), Sense::hover());
                ui.painter().rect_filled(
                    badge_rect,
                    CornerRadius::same(9),
                    if selected {
                        colors.action
                    } else {
                        colors.surface
                    },
                );
                ui.painter().text(
                    badge_rect.center(),
                    Align2::CENTER_CENTER,
                    account_icon_glyph(cli),
                    FontId::proportional(12.0),
                    if selected {
                        colors.action_text
                    } else {
                        colors.ink
                    },
                );

                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        ui.label(
                            RichText::new(cli.account_name())
                                .font(FontId::proportional(14.0))
                                .strong()
                                .color(colors.ink),
                        );
                        ui.label(
                            RichText::new("Signed in on this device")
                                .font(FontId::proportional(12.5))
                                .color(colors.ink2),
                        );
                    });
                    ui.label(
                        RichText::new(cli.card_line())
                            .font(FontId::proportional(12.5))
                            .color(colors.ink2),
                    );
                    if let AgentRoute::Provider(name) = cli.route() {
                        ui.label(
                            RichText::new(state.data_line(name))
                                .font(FontId::proportional(12.5))
                                .strong()
                                .color(colors.ink),
                        );
                    }
                });

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if selected {
                        let label = format!("{}: selected", cli.account_name());
                        a11y.record_label(label);
                        ui.label(
                            RichText::new("✓ Selected")
                                .font(FontId::proportional(13.0))
                                .strong()
                                .color(colors.accent_text),
                        );
                    } else if ob_secondary_button(
                        ui,
                        colors,
                        cli.button_title(),
                        true,
                        cli.card_line(),
                        a11y,
                    )
                    .clicked()
                    {
                        let action = state.use_cli(cli);
                        actions.push(action);
                    }
                });
            });
        });
}

fn render_manual_section(
    ui: &mut Ui,
    state: &mut AgentStepState,
    colors: &ObColors,
    a11y: &mut AccessibilityLog,
    actions: &mut Vec<AgentStepAction>,
) {
    let open = state.show_manual();
    let toggle_label = if open {
        "▾ Configure manually"
    } else {
        "▸ Configure manually"
    };

    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 10.0;

        a11y.record_control(
            "Configure manually",
            "An API key, kept in the Keychain, or a model running on this device",
            Some(if open { "Open" } else { "Closed" }.to_owned()),
        );
        if ui
            .add(
                egui::Button::new(
                    RichText::new(toggle_label)
                        .font(FontId::proportional(14.0))
                        .color(colors.ink2),
                )
                .frame(false),
            )
            .on_hover_text("An API key, kept in the Keychain, or a model running on this device")
            .clicked()
        {
            state.manual_open = Some(!open);
        }

        if open {
            egui::Frame::new()
                .fill(colors.card)
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::same(14))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 10.0;

                        let picked_provider = {
                            let mut selected: &str = state.provider.as_str();
                            let picked = ob_segments(
                                ui,
                                colors,
                                "Provider",
                                MANUAL_PROVIDERS,
                                &mut selected,
                                true,
                                a11y,
                            );
                            picked.then(|| selected.to_owned())
                        };
                        if let Some(target) = picked_provider {
                            state.pick(&target);
                            actions.push(AgentStepAction::ProviderChanged {
                                provider: state.provider.clone(),
                                model: state.model.clone(),
                            });
                        }

                        if is_manual_provider(&state.provider) {
                            if state.provider == "Local" {
                                ui.label(
                                    RichText::new(local_pull_hint(&state.model))
                                        .font(FontId::proportional(13.0))
                                        .color(colors.ink2),
                                );
                            } else {
                                render_key_row(ui, state, colors, a11y, actions);
                            }

                            render_model_row(ui, state, colors, a11y, actions);

                            let note_lines = model_picks_note_lines(
                                &state.provider,
                                Some(state.model.as_str()),
                                &state.picks,
                            );
                            if !note_lines.is_empty() {
                                ui.vertical(|ui| {
                                    ui.spacing_mut().item_spacing.y = 2.0;
                                    for line in note_lines {
                                        ui.label(
                                            RichText::new(line)
                                                .font(FontId::proportional(11.5))
                                                .color(colors.ink2),
                                        );
                                    }
                                });
                            }

                            ui.label(
                                RichText::new(state.data_line(&state.provider))
                                    .font(FontId::proportional(13.0))
                                    .strong()
                                    .color(colors.ink),
                            );
                        }

                        if !state.chatgpt_sign_in.is_usable()
                            && state.chatgpt_sign_in != SignInStatus::Unchecked
                            && state.chatgpt_sign_in != SignInStatus::Missing
                        {
                            ui.label(
                                RichText::new(format!(
                                    "ℹ ChatGPT plan: {}",
                                    state.chatgpt_sign_in.summary()
                                ))
                                .font(FontId::proportional(13.0))
                                .color(colors.ink2),
                            );
                        }
                    });
                });
        }
    });
}

fn render_key_row(
    ui: &mut Ui,
    state: &mut AgentStepState,
    colors: &ObColors,
    a11y: &mut AccessibilityLog,
    actions: &mut Vec<AgentStepAction>,
) {
    let chosen = state.chosen();
    let Some(account) = chosen.key_account else {
        return;
    };

    let mut trigger_check = false;

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        if state.has_key() && !state.key_form.draft().replacing() {
            let tag_text = if state.key_form.phase() == KeyCheckPhase::Done(KeyCheckVerdict::NotVerified)
            {
                "Key saved, not verified"
            } else {
                "Key saved in Keychain"
            };
            ob_status_tag(ui, colors, true, tag_text, "Not saved");
            if ob_text_button(
                ui,
                colors,
                "Replace",
                true,
                true,
                &format!("Paste a new {} key", chosen.name),
                a11y,
            )
            .clicked()
            {
                state.key_form.begin_replacement();
            }
        } else {
            let placeholder = format!("Paste your {} key", chosen.name);
            let field_label = format!("{} API key", chosen.name);
            let field_hint = format!(
                "Checked with {}, then saved to the Keychain, never to a file. Return does this.",
                chosen.name
            );
            a11y.record_control(field_label, field_hint.clone(), None);

            if state.is_static {
                ob_field_look(ui, colors, &placeholder, true, false, false, 240.0);
            } else {
                let mut draft_text = state.key_form.value().to_owned();
                let resp = ui
                    .add_sized(
                        Vec2::new(240.0, 28.0),
                        egui::TextEdit::singleline(&mut draft_text)
                            .password(true)
                            .hint_text(&placeholder),
                    )
                    .on_hover_text(field_hint);
                if draft_text != state.key_form.value() {
                    state.key_form.set_value(draft_text);
                }
                if resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                    trigger_check = true;
                }
            }

            let btn_label = if state.key_form.is_checking() {
                "Checking"
            } else {
                "Check and save"
            };
            let btn_enabled = state.key_form.draft().can_save() && !state.key_form.is_checking();
            if ob_secondary_button(
                ui,
                colors,
                btn_label,
                btn_enabled,
                &format!(
                    "Asks {} whether the key works (a free request, no screenshot), then saves it to the Keychain",
                    chosen.name
                ),
                a11y,
            )
            .clicked()
            {
                trigger_check = true;
            }
        }
    });

    if trigger_check && let Some(pending) = state.begin_key_check() {
        actions.push(AgentStepAction::CheckAndSaveKey(pending));
    }

    if let KeyCheckPhase::Done(verdict) = state.key_form.phase() {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            let prefix = if verdict.saves() { "✓ " } else { "⚠ " };
            let fg = if verdict.saves() {
                colors.ok
            } else {
                colors.ink
            };
            a11y.record_label(verdict.message());
            ui.label(
                RichText::new(format!("{prefix}{}", verdict.message()))
                    .font(FontId::proportional(13.0))
                    .color(fg),
            );
            if matches!(
                verdict,
                KeyCheckVerdict::Unreachable | KeyCheckVerdict::Refused
            ) && state.key_form.draft().can_save()
                && ob_text_button(
                    ui,
                    colors,
                    "Save without checking",
                    true,
                    true,
                    &format!(
                        "Saves the key to the Keychain without asking {}",
                        chosen.name
                    ),
                    a11y,
                )
                .clicked()
            {
                actions.push(AgentStepAction::SaveKeyUnchecked {
                    provider: chosen.name.to_owned(),
                    account: account.to_owned(),
                    key: state.key_form.draft().trimmed_value().to_owned(),
                });
            }
        });
    }

    if state.key_form.phase() == KeyCheckPhase::SaveFailed {
        ui.label(
            RichText::new("⚠ Could not save to Keychain. Try again.")
                .font(FontId::proportional(13.0))
                .color(colors.ink),
        );
    }

    ui.label(
        RichText::new(format!(
            "Get one at {}. Kept as {account} in your login Keychain.",
            chosen.key_hint
        ))
        .font(FontId::proportional(12.5))
        .color(colors.ink2),
    );
}

fn render_model_row(
    ui: &mut Ui,
    state: &mut AgentStepState,
    colors: &ObColors,
    a11y: &mut AccessibilityLog,
    actions: &mut Vec<AgentStepAction>,
) {
    let chosen = state.chosen();
    let hint = format!("The model id for {}. The default is fine.", chosen.name);
    a11y.record_control("Model name", hint.clone(), Some(state.model.clone()));

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        ui.label(
            RichText::new("Model")
                .font(FontId::proportional(13.0))
                .strong()
                .color(colors.ink2),
        );
        if state.is_static {
            ob_field_look(ui, colors, &state.model, false, true, false, 220.0);
        } else {
            let resp = ui
                .add_sized(
                    Vec2::new(220.0, 28.0),
                    egui::TextEdit::singleline(&mut state.model)
                        .font(FontId::monospace(13.0))
                        .hint_text("Model"),
                )
                .on_hover_text(hint);
            if resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                actions.push(AgentStepAction::ApplyBrainSettings {
                    provider: state.provider.clone(),
                    model: state.model.clone(),
                });
            }
        }
    });
}

fn render_demo_section(
    ui: &mut Ui,
    state: &mut AgentStepState,
    colors: &ObColors,
    a11y: &mut AccessibilityLog,
    actions: &mut Vec<AgentStepAction>,
) {
    if state.provider == "Demo" {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            ob_status_tag(ui, colors, true, "Demo model", "Demo model");
            ui.label(
                RichText::new(DEMO_LINE)
                    .font(FontId::proportional(13.0))
                    .color(colors.ink2),
            );
        });
    } else if ob_text_button(
        ui,
        colors,
        "Just looking? Use the Demo model",
        true,
        true,
        "A scripted model with no key and no network, for a first look",
        a11y,
    )
    .clicked()
    {
        state.pick("Demo");
        actions.push(AgentStepAction::ProviderChanged {
            provider: state.provider.clone(),
            model: state.model.clone(),
        });
    }
}

/// Renders the Settings `"Use my ChatGPT plan"` option row
/// (`ChatGPTPlanOption.ChatGPTPlanRow`).
pub fn show_chatgpt_plan_row(
    ui: &mut Ui,
    state: &mut AgentStepState,
    dark: bool,
    a11y: &mut AccessibilityLog,
) -> Vec<AgentStepAction> {
    let mut actions = Vec::new();
    let colors = ObPalette::resolve(dark);
    let pal = theme::palette::for_dark(dark);

    if state.chatgpt_sign_in == SignInStatus::Unchecked
        && !state.is_static
        && !state.chatgpt_auto_checked
    {
        state.chatgpt_auto_checked = true;
        actions.push(AgentStepAction::CheckChatGptPlan);
    }

    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 4.0;

        let mut on = state.use_chatgpt_plan();
        let toggle_enabled = on || state.chatgpt_sign_in.is_usable();
        a11y.record_control(
            "Use my ChatGPT plan",
            CHATGPT_EXPLAINER,
            Some(if on { "On" } else { "Off" }.to_owned()),
        );
        let resp = ui
            .add_enabled(
                toggle_enabled,
                egui::Checkbox::new(&mut on, "Use my ChatGPT plan"),
            )
            .on_hover_text(CHATGPT_EXPLAINER);
        if resp.changed() && state.set_use_chatgpt_plan(on) {
            actions.push(AgentStepAction::ToggleChatGptPlan(on));
        }

        ui.label(
            RichText::new(CHATGPT_EXPLAINER)
                .font(FontId::proportional(12.5))
                .color(pal.text_secondary),
        );

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let (icon, icon_color) = if state.chatgpt_sign_in.is_usable() {
                ("✓", pal.ok_dot)
            } else {
                ("ℹ", pal.weak_text)
            };
            ui.label(
                RichText::new(icon)
                    .font(FontId::proportional(11.0))
                    .color(icon_color),
            );
            ui.label(
                RichText::new(state.chatgpt_sign_in.summary())
                    .font(FontId::proportional(11.5))
                    .color(pal.weak_text),
            );
            if ob_text_button(
                ui,
                &colors,
                "Check again",
                false,
                true,
                "Checks Codex CLI ChatGPT sign-in status again",
                a11y,
            )
            .clicked()
            {
                actions.push(AgentStepAction::CheckChatGptPlan);
            }
        });

        actions.extend(show_chatgpt_sign_in_controls(ui, state, &colors, a11y));
    });

    actions
}

/// Renders `"Sign in with ChatGPT"` and live sign-in progress / error controls
/// (`ChatGPTPlanOption.ChatGPTSignInControls`).
pub fn show_chatgpt_sign_in_controls(
    ui: &mut Ui,
    state: &AgentStepState,
    colors: &ObColors,
    a11y: &mut AccessibilityLog,
) -> Vec<AgentStepAction> {
    let mut actions = Vec::new();
    let error_color: Color32 = theme::palette::for_dark(colors.dark).error_text;

    match &state.chatgpt_signing_in {
        SignInProgress::Waiting { page } => {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 4.0;
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if state.is_static {
                        ui.label(
                            RichText::new("⏳")
                                .font(FontId::proportional(13.0))
                                .color(colors.ink2),
                        );
                    } else {
                        ui.add(egui::Spinner::new().size(13.0).color(colors.ink2));
                    }
                    ui.label(
                        RichText::new(
                            "Finish signing in on the page Codex opened in your browser.",
                        )
                        .font(FontId::proportional(12.5))
                        .color(colors.ink2),
                    );
                    if ob_text_button(
                        ui,
                        colors,
                        "Cancel",
                        false,
                        true,
                        "Cancel the in-progress ChatGPT sign-in",
                        a11y,
                    )
                    .clicked()
                    {
                        actions.push(AgentStepAction::CancelChatGptSignIn);
                    }
                });
                if let Some(url) = page
                    && ob_text_button(
                        ui,
                        colors,
                        "No page opened? Open the sign-in page",
                        true,
                        true,
                        url,
                        a11y,
                    )
                    .clicked()
                {
                    actions.push(AgentStepAction::OpenSignInUrl(url.clone()));
                }
            });
        }
        SignInProgress::Failed(why) => {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.label(
                    RichText::new(why)
                        .font(FontId::proportional(12.5))
                        .color(error_color),
                );
                if state.chatgpt_sign_in != SignInStatus::Missing
                    && ob_text_button(
                        ui,
                        colors,
                        "Try again",
                        true,
                        true,
                        "Run codex login again to sign in with ChatGPT",
                        a11y,
                    )
                    .clicked()
                {
                    actions.push(AgentStepAction::StartChatGptSignIn);
                }
            });
        }
        SignInProgress::Idle => {
            if state.chatgpt_sign_in.can_sign_in()
                && ob_secondary_button(
                    ui,
                    colors,
                    "Sign in with ChatGPT",
                    true,
                    CHATGPT_SIGN_IN_TOOLTIP,
                    a11y,
                )
                .clicked()
            {
                actions.push(AgentStepAction::StartChatGptSignIn);
            }
        }
    }

    actions
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Pos2, Rect};

    #[test]
    fn key_form_editing_invalidates_verdict_and_distinct_ids() {
        let mut form = OnboardingKeyForm::new();
        assert!(!form.draft().can_save());
        assert!(form.begin_check().is_none());

        form.set_value("  sk-test-1234  ");
        assert!(form.draft().can_save());
        let id1 = form.begin_check().expect("first check id");
        assert!(form.is_checking());
        // Cannot begin a second check while already checking.
        assert!(form.begin_check().is_none());

        // Editing immediately clears the in-flight check phase.
        form.set_value("sk-test-9999");
        assert_eq!(form.phase(), KeyCheckPhase::Idle);
        assert!(!form.is_checking());

        // Re-pasting the original text gets a brand new check id; finishing id1 is ignored.
        form.set_value("  sk-test-1234  ");
        let id2 = form.begin_check().expect("second check id");
        assert_ne!(id1, id2);
        assert!(!form.finish(id1, KeyCheckVerdict::Valid, |_| true));
        assert_eq!(form.phase(), KeyCheckPhase::Checking(id2));

        // Refused verdict does not persist.
        let mut persisted = false;
        assert!(!form.finish(id2, KeyCheckVerdict::Refused, |_| {
            persisted = true;
            true
        }));
        assert!(!persisted);
        assert_eq!(form.phase(), KeyCheckPhase::Done(KeyCheckVerdict::Refused));

        // Save unchecked trims and clears the draft.
        let mut saved_val = String::new();
        assert!(form.save_unchecked(|k| {
            saved_val = k.to_owned();
            true
        }));
        assert_eq!(saved_val, "sk-test-1234");
        assert_eq!(form.value(), "");
        assert_eq!(
            form.phase(),
            KeyCheckPhase::Done(KeyCheckVerdict::NotVerified)
        );
    }

    #[test]
    fn key_form_save_failure_sets_save_failed_and_keeps_draft() {
        let mut form = OnboardingKeyForm::new();
        form.set_value("sk-fail");
        let id = form.begin_check().unwrap();
        assert!(!form.finish(id, KeyCheckVerdict::Valid, |_| false));
        assert_eq!(form.phase(), KeyCheckPhase::SaveFailed);
        assert!(form.draft().save_failed());
        assert_eq!(form.value(), "sk-fail");

        form.begin_replacement();
        assert!(form.draft().replacing());
        assert!(!form.draft().save_failed());
        assert_eq!(form.phase(), KeyCheckPhase::Idle);
    }

    #[test]
    fn key_check_plan_headers_custom_urls_and_verdicts() {
        // Default provider routes and headers.
        match plan_key_check("Anthropic", " sk-ant ", None, false) {
            KeyCheckPlan::Send { request, custom } => {
                assert!(!custom);
                assert_eq!(request.url, "https://api.anthropic.com/v1/models");
                assert!(
                    request
                        .headers
                        .contains(&("x-api-key".to_owned(), "sk-ant".to_owned()))
                );
                assert!(
                    request
                        .headers
                        .contains(&("anthropic-version".to_owned(), "2023-06-01".to_owned()))
                );
            }
            other => panic!("unexpected plan: {other:?}"),
        }

        match plan_key_check("OpenRouter", "sk-or", None, false) {
            KeyCheckPlan::Send { request, custom } => {
                assert!(!custom);
                assert_eq!(request.url, "https://openrouter.ai/api/v1/key");
                assert_eq!(
                    request.headers,
                    vec![("Authorization".to_owned(), "Bearer sk-or".to_owned())]
                );
            }
            other => panic!("unexpected plan: {other:?}"),
        }

        // Custom cleartext remote URL is rejected -> SaveUnchecked (never sends key).
        assert_eq!(
            plan_key_check("OpenAI", "sk-1", Some("http://gateway.example/v1"), false),
            KeyCheckPlan::SaveUnchecked
        );
        // Same URL allowed with explicit cleartext override.
        assert!(matches!(
            plan_key_check("OpenAI", "sk-1", Some("http://gateway.example/v1/"), true),
            KeyCheckPlan::Send { custom: true, .. }
        ));
        // Loopback cleartext is always allowed.
        assert!(matches!(
            plan_key_check("OpenAI", "sk-1", Some("http://127.0.0.1:4000/v1"), false),
            KeyCheckPlan::Send { custom: true, .. }
        ));
        // Embedded credentials in URL are rejected.
        assert!(!brain_allows_base_url(
            "https://user:pass@api.example/v1",
            true
        ));
        // Unknown or empty key -> None.
        assert_eq!(
            plan_key_check("Local", "ignored", None, false),
            KeyCheckPlan::None
        );
        assert_eq!(
            plan_key_check("OpenAI", "   ", None, false),
            KeyCheckPlan::None
        );

        // Verdict mapping.
        assert_eq!(key_check_verdict(Some(200), false), KeyCheckVerdict::Valid);
        assert_eq!(
            key_check_verdict(Some(401), false),
            KeyCheckVerdict::Refused
        );
        assert_eq!(key_check_verdict(Some(403), true), KeyCheckVerdict::Refused);
        assert_eq!(
            key_check_verdict(Some(429), false),
            KeyCheckVerdict::Limited
        );
        assert_eq!(
            key_check_verdict(Some(400), false),
            KeyCheckVerdict::Refused
        );
        assert_eq!(
            key_check_verdict(Some(400), true),
            KeyCheckVerdict::NotVerified
        );
        assert_eq!(key_check_verdict(None, false), KeyCheckVerdict::Unreachable);
        assert_eq!(key_check_verdict(None, true), KeyCheckVerdict::NotVerified);
    }

    #[test]
    fn login_output_waits_for_complete_line_and_offers_once() {
        let out = LoginOutput::new();
        // Split a valid OpenAI auth URL across two chunks without a newline first.
        assert_eq!(out.add(b"Open https://auth.openai.com/autho", false), None);
        assert_eq!(out.add(b"rize?client_id=abc", false), None);
        // Completing the line yields the full URL once.
        assert_eq!(
            out.add(b"\n", false),
            Some("https://auth.openai.com/authorize?client_id=abc".to_owned())
        );
        // Subsequent URLs are ignored after first offer.
        assert_eq!(out.add(b"https://auth.openai.com/second\n", true), None);

        // Trailing line without newline is matched when last = true.
        let out2 = LoginOutput::new();
        assert_eq!(
            out2.add(b"Visit https://auth.openai.com/login", false),
            None
        );
        assert_eq!(
            out2.add(&[], true),
            Some("https://auth.openai.com/login".to_owned())
        );

        // Untrusted host is never offered.
        let out3 = LoginOutput::new();
        assert_eq!(out3.add(b"https://evil.example/login\n", true), None);

        assert!(!out3.timed_out());
        out3.mark_timed_out();
        assert!(out3.timed_out());
    }

    #[test]
    fn login_output_truncates_utf8_safely_at_8kb() {
        let out = LoginOutput::new();
        let big = "é".repeat(LOGIN_OUTPUT_LIMIT); // 2 bytes each -> 16 KiB
        assert_eq!(out.add(big.as_bytes(), false), None);
        assert_eq!(
            out.add(b"\nhttps://auth.openai.com/after-big\n", false),
            Some("https://auth.openai.com/after-big".to_owned())
        );
    }

    #[test]
    fn chatgpt_plan_toggle_remembers_prior_provider_and_never_restores_demo() {
        let mut state = AgentStepState::default();
        state.pick("OpenAI");
        state.model = "gpt-custom".to_owned();

        assert!(state.set_use_chatgpt_plan(true));
        assert!(state.use_chatgpt_plan());
        assert_eq!(state.provider, CHATGPT_PROVIDER_NAME);
        assert_eq!(state.model, "default");
        // Idempotent when already on.
        assert!(!state.set_use_chatgpt_plan(true));

        // Turning off restores OpenAI + custom model.
        assert!(state.set_use_chatgpt_plan(false));
        assert_eq!(state.provider, "OpenAI");
        assert_eq!(state.model, "gpt-custom");

        // Starting from Demo -> ChatGPT plan -> off must fall back to OpenRouter, never Demo.
        state.pick("Demo");
        assert!(state.set_use_chatgpt_plan(true));
        assert!(state.set_use_chatgpt_plan(false));
        assert_eq!(state.provider, DEFAULT_PROVIDER);
        assert_ne!(state.provider, "Demo");
    }

    #[test]
    fn model_offer_prioritizes_chatgpt_then_saved_key_then_settings() {
        let mut state = AgentStepState::default();
        state.pick("Demo");

        // Nothing ready -> Settings fallback.
        let offer = state.model_offer().expect("demo needs real model");
        assert_eq!(offer.provider, None);
        assert_eq!(offer.title, "Pick a real model");
        assert_eq!(state.accept_model_offer(), None);

        // Saved OpenAI key -> offers OpenAI.
        state.saved_keys.insert("OPENAI_API_KEY".to_owned());
        let offer = state.model_offer().unwrap();
        assert_eq!(offer.provider.as_deref(), Some("OpenAI"));
        assert_eq!(offer.title, "Use OpenAI");

        // Signed-in ChatGPT plan takes precedence over saved API keys.
        state.chatgpt_sign_in = SignInStatus::ChatGpt;
        let offer = state.model_offer().unwrap();
        assert_eq!(offer.provider.as_deref(), Some(CHATGPT_PROVIDER_NAME));
        assert_eq!(offer.title, "Use my ChatGPT plan");
        assert_eq!(
            state.accept_model_offer().as_deref(),
            Some(CHATGPT_PROVIDER_NAME)
        );
        assert!(state.use_chatgpt_plan());
        // Now able to do real work -> no offer.
        assert!(state.model_offer().is_none());
    }

    #[test]
    fn saving_key_on_demo_switches_away_from_demo() {
        let mut state = AgentStepState::default();
        state.pick("Demo");
        let switched = state.on_key_saved("ANTHROPIC_API_KEY");
        assert_eq!(switched, Some("Anthropic"));
        assert_eq!(state.provider, "Anthropic");

        // Saving another key while already on a real provider keeps current choice.
        let kept = state.on_key_saved("OPENAI_API_KEY");
        assert_eq!(kept, None);
        assert_eq!(state.provider, "Anthropic");
    }

    #[test]
    fn show_manual_and_account_sync_rules() {
        let mut state = AgentStepState::default();
        // While checking, manual stays folded.
        state.begin_account_check();
        assert!(state.checking_accounts());
        assert!(!state.show_manual());

        // Signed-in Codex found, no manual key saved -> stays folded.
        let mut found = BTreeMap::new();
        found.insert(AgentCli::Codex, AccountStatus::SignedIn);
        found.insert(AgentCli::Claude, AccountStatus::Missing);
        found.insert(AgentCli::Antigravity, AccountStatus::Missing);
        state.apply_agent_accounts(found);
        assert_eq!(state.chatgpt_sign_in, SignInStatus::ChatGpt);
        assert_eq!(state.signed_in_clis(), vec![AgentCli::Codex]);
        assert!(!state.show_manual());

        // Saving OpenRouter key (current manual provider) expands manual section.
        state.saved_keys.insert("OPENROUTER_API_KEY".to_owned());
        assert!(state.show_manual());

        // When no signed-in accounts exist, manual opens even without a saved key.
        state.saved_keys.clear();
        let mut none_found = BTreeMap::new();
        none_found.insert(AgentCli::Codex, AccountStatus::SignedOut);
        none_found.insert(AgentCli::Claude, AccountStatus::Missing);
        none_found.insert(AgentCli::Antigravity, AccountStatus::Missing);
        state.apply_agent_accounts(none_found);
        assert_eq!(state.chatgpt_sign_in, SignInStatus::SignedOut);
        assert!(state.show_manual());
        assert!(state.show_codex_sign_in_prompt());
    }

    #[test]
    fn sign_in_tracker_handles_abandonment_and_success() {
        let mut state = AgentStepState::default();
        let mut tracker = ChatGptSignInTracker::new();

        // Missing Codex fails immediately.
        assert!(!tracker.begin(&mut state, false));
        assert_eq!(state.chatgpt_sign_in, SignInStatus::Missing);
        assert_eq!(
            state.chatgpt_signing_in,
            SignInProgress::Failed(CODEX_NOT_INSTALLED_MESSAGE.to_owned())
        );

        // Start sign-in, receive page URL, finish login, then cancel during status check.
        assert!(tracker.begin(&mut state, true));
        tracker.on_page(&mut state, "https://auth.openai.com/x".to_owned());
        assert_eq!(
            state.chatgpt_signing_in,
            SignInProgress::Waiting {
                page: Some("https://auth.openai.com/x".to_owned())
            }
        );
        assert!(tracker.on_login_exit(Some(0), false));
        assert_eq!(
            tracker.cancel(&mut state),
            CancelSignInOutcome::AbandonedStatusCheck
        );
        assert_eq!(
            state.chatgpt_signing_in,
            SignInProgress::Failed("Sign-in cancelled.".to_owned())
        );
        // Late status check answer after abandonment is ignored.
        assert_eq!(
            tracker.on_status_checked(&mut state, SignInStatus::ChatGpt, false),
            None
        );

        // Fresh successful sign-in switches provider to ChatGPT plan.
        state
            .agent_accounts
            .insert(AgentCli::Codex, AccountStatus::SignedOut);
        assert!(tracker.begin(&mut state, true));
        assert!(tracker.on_login_exit(Some(0), false));
        let post = tracker.on_status_checked(&mut state, SignInStatus::ChatGpt, true);
        assert_eq!(post, Some(ChatGptSignInPostAction::SwitchedToChatGptPlan));
        assert!(state.use_chatgpt_plan());
        assert_eq!(state.chatgpt_signing_in, SignInProgress::Idle);
        assert_eq!(
            state.agent_accounts.get(&AgentCli::Codex),
            Some(&AccountStatus::SignedIn)
        );

        // Re-signing while already on ChatGPT plan with running brain requests restart.
        assert!(tracker.begin(&mut state, true));
        assert!(tracker.on_login_exit(Some(0), false));
        let post2 = tracker.on_status_checked(&mut state, SignInStatus::ChatGpt, true);
        assert_eq!(
            post2,
            Some(ChatGptSignInPostAction::RestartBrainForNewSignIn)
        );
    }

    #[test]
    fn agent_step_and_chatgpt_row_render_headlessly_with_a11y() {
        let ctx = egui::Context::default();
        let colors = ObPalette::resolve(true);

        let mut state = AgentStepState {
            first_look_available: true,
            first_look_state: FirstLookState::Done {
                elapsed_ms: Some(42),
            },
            is_static: true,
            ..AgentStepState::default()
        };
        state
            .agent_accounts
            .insert(AgentCli::Codex, AccountStatus::SignedIn);
        state
            .agent_accounts
            .insert(AgentCli::Claude, AccountStatus::SignedIn);
        state
            .agent_accounts
            .insert(AgentCli::Antigravity, AccountStatus::Missing);
        state.chatgpt_sign_in = SignInStatus::ChatGpt;
        state.manual_open = Some(true);

        let mut a11y = AccessibilityLog::recording();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(720.0, 700.0))),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                let _ = show_agent_step(ui, &mut state, &colors, &mut a11y);
                ui.separator();
                let _ = show_chatgpt_plan_row(ui, &mut state, true, &mut a11y);
            });
        });
        out.textures_delta.clear();

        let controls: Vec<_> = a11y.entries.iter().filter(|e| e.is_control).collect();
        assert!(
            controls.len() >= 10,
            "expected interactive controls logged, got {}",
            controls.len()
        );
        for ctrl in controls {
            assert!(!ctrl.label.is_empty());
            assert!(
                ctrl.hint.as_deref().is_some_and(|h| !h.is_empty()),
                "control `{}` missing hint",
                ctrl.label
            );
        }
    }

    #[test]
    fn data_line_reflects_local_and_cloud_recipients() {
        let mut state = AgentStepState::default();
        assert_eq!(state.data_line("Local"), "Data stays on this device");
        assert_eq!(state.data_line("Demo"), "Data stays on this device");
        assert!(state.data_line("OpenAI").contains("OpenAI"));
        assert!(state.data_line("OpenRouter").contains("OpenRouter"));

        // Saving an OpenAI key adds OpenAI even under Local (STT + safety checker).
        state.saved_keys.insert("OPENAI_API_KEY".to_owned());
        assert_eq!(state.data_line("Local"), "Data goes to OpenAI");
    }

    #[test]
    fn local_pull_hint_includes_size_only_for_default_model() {
        let default_hint = local_pull_hint("");
        assert!(default_hint.contains("ollama pull qwen3-vl:4b-instruct"));
        assert!(default_hint.contains("3.3 GB"));

        let custom_hint = local_pull_hint("llava:13b");
        assert!(custom_hint.contains("ollama pull llava:13b"));
        assert!(!custom_hint.contains("3.3 GB"));
    }

    #[test]
    fn async_key_check_and_state_completion_guard() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("tokio current-thread runtime");

        let verdict = rt.block_on(check_key_with_sender(
            "OpenAI",
            "sk-live-123",
            None,
            false,
            |req| async move {
                assert_eq!(req.url, "https://api.openai.com/v1/models");
                Some(200)
            },
        ));
        assert_eq!(verdict, KeyCheckVerdict::Valid);

        // Cleartext remote custom URL skips sender entirely and yields NotVerified.
        let gateway_verdict = rt.block_on(check_key_with_sender(
            "OpenAI",
            "sk-live-123",
            Some("http://remote-gateway.example/v1"),
            false,
            |_req| async move { panic!("must not send key to disallowed cleartext URL") },
        ));
        assert_eq!(gateway_verdict, KeyCheckVerdict::NotVerified);

        // Switching provider before completion causes stale check to be ignored.
        let mut state = AgentStepState::default();
        state.pick("OpenAI");
        state.key_form.set_value("sk-openai-1");
        let pending = state.begin_key_check().expect("pending check");
        state.pick("Anthropic");
        assert!(!state.complete_key_check(&pending, KeyCheckVerdict::Valid, |_| true));
        assert!(!state.key_is_saved("OPENAI_API_KEY"));

        // Matching provider + key completes and records saved key.
        state.pick("OpenAI");
        state.key_form.set_value("sk-openai-2");
        let pending2 = state.begin_key_check().expect("pending check 2");
        assert!(state.complete_key_check(&pending2, KeyCheckVerdict::Valid, |_| true));
        assert!(state.key_is_saved("OPENAI_API_KEY"));
    }

    #[test]
    fn model_picks_note_omits_demo_and_unmeasured_local() {
        let picks = ModelPicks::builtin_defaults();
        assert!(model_picks_note_lines("Demo", None, &picks).is_empty());
        assert!(!model_picks_note_lines("OpenAI", Some("gpt-6-luna"), &picks).is_empty());

        let empty_picks = ModelPicks::empty();
        assert!(model_picks_note_lines("Local", None, &empty_picks).is_empty());
    }
}
