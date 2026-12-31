use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

/// Canonical 9+ route BYOK provider catalogue plus ChatGPT subscription & local engines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderRoute {
    OpenRouter,
    Google,
    VercelGateway,
    TrustedRouter,
    OpenAi,
    Anthropic,
    DeepSeek,
    Ollama,
    LmStudio,
    Vllm,
    AzureOpenAi,
    ChatGptCodex,
    ClaudeCode,
    GeminiCli,
    AntigravityCli,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Low,
    #[default]
    Medium,
    High,
}

impl ReasoningEffort {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

impl ProviderRoute {
    pub const ALL: &'static [Self] = &[
        Self::OpenRouter,
        Self::Google,
        Self::VercelGateway,
        Self::TrustedRouter,
        Self::OpenAi,
        Self::Anthropic,
        Self::DeepSeek,
        Self::Ollama,
        Self::LmStudio,
        Self::Vllm,
        Self::AzureOpenAi,
        Self::ChatGptCodex,
        Self::ClaudeCode,
        Self::GeminiCli,
        Self::AntigravityCli,
    ];

    pub const fn id(self) -> &'static str {
        match self {
            Self::OpenRouter => "openrouter",
            Self::Google => "google",
            Self::VercelGateway => "vercel",
            Self::TrustedRouter => "trustedrouter",
            Self::OpenAi => "openai",
            Self::Anthropic => "anthropic",
            Self::DeepSeek => "deepseek",
            Self::Ollama => "ollama",
            Self::LmStudio => "lmstudio",
            Self::Vllm => "vllm",
            Self::AzureOpenAi => "azure",
            Self::ChatGptCodex => "chatgpt",
            Self::ClaudeCode => "claude_code",
            Self::GeminiCli => "gemini_cli",
            Self::AntigravityCli => "antigravity_cli",
        }
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::OpenRouter => "OpenRouter",
            Self::Google => "Google Gemini",
            Self::VercelGateway => "Vercel AI Gateway",
            Self::TrustedRouter => "TrustedRouter",
            Self::OpenAi => "OpenAI",
            Self::Anthropic => "Anthropic",
            Self::DeepSeek => "DeepSeek",
            Self::Ollama => "Ollama",
            Self::LmStudio => "LM Studio",
            Self::Vllm => "vLLM",
            Self::AzureOpenAi => "Azure OpenAI",
            Self::ChatGptCodex => "ChatGPT Subscription (Codex)",
            Self::ClaudeCode => "Claude Subscription (Claude Code)",
            Self::GeminiCli => "Gemini Subscription (Gemini CLI)",
            Self::AntigravityCli => "Antigravity",
        }
    }

    pub const fn default_base_url(self) -> &'static str {
        match self {
            Self::OpenRouter => "https://openrouter.ai/api/v1",
            Self::Google => "https://generativelanguage.googleapis.com/v1beta/openai",
            Self::VercelGateway => "https://ai-gateway.vercel.sh/v1",
            Self::TrustedRouter => "https://api.trustedrouter.ai/v1",
            Self::OpenAi => "https://api.openai.com/v1",
            Self::Anthropic => "https://api.anthropic.com/v1",
            Self::DeepSeek => "https://api.deepseek.com",
            Self::Ollama => "http://127.0.0.1:11434/v1",
            Self::LmStudio => "http://127.0.0.1:1234/v1",
            Self::Vllm => "http://127.0.0.1:8000/v1",
            Self::AzureOpenAi => "https://example.openai.azure.com/openai/v1",
            Self::ChatGptCodex => "stdio://codex-exec",
            Self::ClaudeCode => "stdio://claude-code",
            Self::GeminiCli => "stdio://gemini-cli",
            Self::AntigravityCli => "stdio://antigravity-acp",
        }
    }

    pub const fn default_model(self) -> &'static str {
        match self {
            Self::ClaudeCode => "claude-sonnet-5-6",
            Self::GeminiCli => "gemini-3.8-flash",
            _ => self.curated_models()[0],
        }
    }

    /// Suggestions only. Discovery is authoritative for installed models and
    /// Azure model ids must match the user's actual deployment names.
    pub const fn curated_models(self) -> &'static [&'static str] {
        match self {
            Self::OpenRouter | Self::TrustedRouter => &[
                "google/gemini-4-neon",
                "anthropic/claude-sonnet-5-6",
                "anthropic/claude-opus-5-6",
                "openai/gpt-6.3-astra",
                "openai/gpt-6.2-sol",
            ],
            Self::Google | Self::GeminiCli => &[
                "gemini-helium",
                "gemini-4-neon",
                "gemini-4-carbon",
                "gemini-4-hydrogen",
                "gemini-3.8-flash",
                "gemini-3.5-flash",
                "gemini-3.1-pro-preview",
                "gemini-3-pro-preview",
                "gemini-3-flash-preview",
                "gemini-3.1-flash-lite",
            ],
            Self::VercelGateway => &[
                "google/gemini-4-neon",
                "anthropic/claude-sonnet-5-6",
                "openai/gpt-6.3-astra",
            ],
            Self::OpenAi | Self::AzureOpenAi => &[
                "gpt-6.3-astra",
                "gpt-6.2-sol",
                "gpt-6-luna",
                "gpt-5.6-sol",
                "gpt-5.4-mini",
                "gpt-5.4",
            ],
            Self::Anthropic => &[
                "claude-sonnet-5-6",
                "claude-opus-5-6",
                "claude-haiku-5-5",
                "claude-sonnet-5-5",
            ],
            Self::DeepSeek => &["deepseek-v4-pro", "deepseek-flash", "deepseek-chat"],
            Self::Ollama => &["qwen3-vl:2b-instruct", "llama3.2:3b", "gemma3:4b"],
            Self::LmStudio => &["qwen/qwen3-vl-2b", "google/gemma-3-4b"],
            Self::Vllm => &["Qwen/Qwen3-VL-2B-Instruct", "Qwen/Qwen3-8B"],
            Self::ChatGptCodex => &[
                "gpt-6.3-astra",
                "gpt-6.2-astra",
                "gpt-6.2-sol",
                "gpt-6-luna",
                "gpt-6.1-terra",
                "gpt-6.1-sol",
            ],
            Self::ClaudeCode => &[
                "claude-opus-5-6",
                "claude-sonnet-5-6",
                "claude-sonnet-5-5",
                "claude-haiku-5-5",
                "claude-fable-5-2",
                "opus",
                "sonnet",
                "fable",
            ],
            Self::AntigravityCli => &[
                "gemini-helium-low",
                "gemini-4-hydrogen-low",
                "gemini-helium-medium",
                "gemini-4-neon-low",
                "gemini-4-neon-medium",
                "gemini-4-neon-high",
                "gemini-4-carbon-medium",
                "gemini-pro-orchestrator-neon",
            ],
        }
    }

    pub const fn requires_custom_base_url(self) -> bool {
        matches!(self, Self::AzureOpenAi)
    }

    pub const fn env_var_name(self) -> Option<&'static str> {
        match self {
            Self::OpenRouter => Some("OPENROUTER_API_KEY"),
            Self::Google => Some("GEMINI_API_KEY"),
            Self::VercelGateway => Some("AI_GATEWAY_API_KEY"),
            Self::TrustedRouter => Some("TRUSTEDROUTER_API_KEY"),
            Self::OpenAi => Some("OPENAI_API_KEY"),
            Self::Anthropic => Some("ANTHROPIC_API_KEY"),
            Self::DeepSeek => Some("DEEPSEEK_API_KEY"),
            Self::AzureOpenAi => Some("AZURE_OPENAI_API_KEY"),
            Self::Ollama
            | Self::LmStudio
            | Self::Vllm
            | Self::ChatGptCodex
            | Self::ClaudeCode
            | Self::GeminiCli
            | Self::AntigravityCli => None,
        }
    }

    pub const fn is_subscription(self) -> bool {
        matches!(
            self,
            Self::ChatGptCodex | Self::ClaudeCode | Self::GeminiCli | Self::AntigravityCli
        )
    }

    pub fn supports_effort(self, model: &str) -> bool {
        match self {
            Self::ChatGptCodex | Self::ClaudeCode => true,
            Self::Google
            | Self::OpenAi
            | Self::AzureOpenAi
            | Self::OpenRouter
            | Self::VercelGateway
            | Self::TrustedRouter
            | Self::LmStudio
            | Self::Vllm => ["gpt-5", "gpt-6", "o1", "o3", "o4", "gemini-"]
                .iter()
                .any(|prefix| {
                    model
                        .rsplit('/')
                        .next()
                        .unwrap_or(model)
                        .starts_with(prefix)
                }),
            _ => false,
        }
    }

    pub const fn is_local(self) -> bool {
        matches!(self, Self::Ollama | Self::LmStudio | Self::Vllm)
    }
}

fn is_placeholder_url(url: &str, parsed: Option<&reqwest::Url>) -> bool {
    let host = parsed
        .and_then(reqwest::Url::host_str)
        .unwrap_or_else(|| url.split(['/', ':', '?', '#']).next().unwrap_or_default());
    host.trim_end_matches('.')
        .eq_ignore_ascii_case("example.openai.azure.com")
}

pub fn is_placeholder_base_url(url: &str) -> bool {
    let url = url.trim();
    if url.is_empty() {
        return true;
    }
    let parsed = reqwest::Url::parse(url).ok();
    is_placeholder_url(url, parsed.as_ref())
}

pub(crate) fn http_base(
    route: ProviderRoute,
    custom: Option<&str>,
) -> Result<&str, crate::ProviderError> {
    if route.is_subscription() {
        return Err(crate::ProviderError::Config(
            "Use the native subscription runner".into(),
        ));
    }
    let base = custom
        .unwrap_or(route.default_base_url())
        .trim()
        .trim_end_matches('/');
    if base.is_empty() || (route.requires_custom_base_url() && custom.is_none()) {
        return Err(crate::ProviderError::Config(format!(
            "Set a real {} endpoint before connecting (placeholder URL)",
            route.display_name()
        )));
    }
    let parsed = reqwest::Url::parse(base).ok();
    if is_placeholder_url(base, parsed.as_ref()) {
        return Err(crate::ProviderError::Config(format!(
            "Set a real {} endpoint before connecting (placeholder URL)",
            route.display_name()
        )));
    }
    let url = parsed.ok_or_else(|| crate::ProviderError::Config("Invalid provider URL".into()))?;
    let local = matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"));
    if !url.has_host()
        || base.contains(['\\', ' '])
        || base.chars().any(char::is_control)
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || !(url.scheme() == "https" || (url.scheme() == "http" && local))
    {
        return Err(crate::ProviderError::Config(
            "Use an HTTPS or loopback provider URL without credentials, query or fragment".into(),
        ));
    }
    Ok(base)
}

pub fn resolve_route_for_key(
    explicit: Option<ProviderRoute>,
    raw_key: &str,
) -> Option<ProviderRoute> {
    explicit.or_else(|| detect_route_from_key_prefix(raw_key))
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum ModelVerificationState {
    #[default]
    Unconfigured,
    ConfiguredUntested,
    Testing,
    ConnectedUnverifiedModel {
        latency_ms: u32,
        verified_at_epoch_s: u64,
        note: String,
    },
    Verified {
        latency_ms: u32,
        verified_at_epoch_s: u64,
    },
    AuthFailed(String),
    ModelUnavailable(String),
    Offline(String),
}

impl ModelVerificationState {
    #[cfg(test)]
    pub(crate) fn verified(start: std::time::Instant) -> Self {
        identified::ModelVerificationState::verified(start, Some("test".into())).into()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PinnedModel {
    pub route: ProviderRoute,
    pub model_id: String,
    pub base_url: Option<String>,
}

/// Only an affirmatively local destination can skip cloud disclosure.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum ModelLocality {
    Local,
    #[default]
    Unknown,
    Cloud,
}

pub(crate) fn cloud_tag(id: &str) -> bool {
    id.trim()
        .to_ascii_lowercase()
        .split([':', '-', '/'])
        .any(|part| part == "cloud")
}

/// Rich results for callers that retain model identity. The parent module's
/// original types remain constructible by older UI and CLI struct literals.
pub mod identified {
    pub use super::{ActiveModelConfig, ModelLocality, ProviderRoute, ReasoningEffort};
    use serde::{Deserialize, Serialize};

    #[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
    pub struct DiscoveredModel {
        pub route: ProviderRoute,
        pub model_id: String,
        pub owned_by: Option<String>,
        #[serde(default)]
        pub locality: ModelLocality,
        /// Normalized origin reported by a loopback inference bridge, if any.
        #[serde(default)]
        pub remote_origin: Option<String>,
    }

    impl From<DiscoveredModel> for super::DiscoveredModel {
        fn from(m: DiscoveredModel) -> Self {
            Self {
                route: m.route,
                model_id: m.model_id,
                owned_by: m.owned_by,
                is_local: m.locality == ModelLocality::Local,
            }
        }
    }

    #[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
    pub enum ModelVerificationState {
        #[default]
        Unconfigured,
        ConfiguredUntested,
        Testing,
        ConnectedUnverifiedModel {
            latency_ms: u32,
            verified_at_epoch_s: u64,
            note: String,
        },
        Verified {
            latency_ms: u32,
            verified_at_epoch_s: u64,
            #[serde(default)]
            served_model: Option<String>,
        },
        AuthFailed(String),
        ModelUnavailable(String),
        Offline(String),
    }

    impl ModelVerificationState {
        pub(crate) fn verified(start: std::time::Instant, served_model: Option<String>) -> Self {
            Self::completed(
                start.elapsed().as_millis().min(u32::MAX as u128) as u32,
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
                served_model,
            )
        }

        pub fn completed(
            latency_ms: u32,
            verified_at_epoch_s: u64,
            served_model: Option<String>,
        ) -> Self {
            if served_model
                .as_deref()
                .is_none_or(|id| id.trim().is_empty())
            {
                return Self::ConnectedUnverifiedModel {
                    latency_ms,
                    verified_at_epoch_s,
                    note: "The provider did not identify the serving model.".into(),
                };
            }
            Self::Verified {
                latency_ms,
                verified_at_epoch_s,
                served_model,
            }
        }
    }
    impl From<ModelVerificationState> for super::ModelVerificationState {
        fn from(v: ModelVerificationState) -> Self {
            use ModelVerificationState::*;
            match v {
                Unconfigured => Self::Unconfigured,
                ConfiguredUntested => Self::ConfiguredUntested,
                Testing => Self::Testing,
                ConnectedUnverifiedModel {
                    latency_ms,
                    verified_at_epoch_s,
                    note,
                } => Self::ConnectedUnverifiedModel {
                    latency_ms,
                    verified_at_epoch_s,
                    note,
                },
                Verified {
                    latency_ms,
                    verified_at_epoch_s,
                    served_model: None,
                } => Self::ConnectedUnverifiedModel {
                    latency_ms,
                    verified_at_epoch_s,
                    note: "Missing serving model identity".into(),
                },
                Verified {
                    latency_ms,
                    verified_at_epoch_s,
                    ..
                } => Self::Verified {
                    latency_ms,
                    verified_at_epoch_s,
                },
                AuthFailed(e) => Self::AuthFailed(e),
                ModelUnavailable(e) => Self::ModelUnavailable(e),
                Offline(e) => Self::Offline(e),
            }
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
    #[must_use = "Never execute a plan unless completed_cleanly is true"]
    pub struct StreamCompletionResult {
        pub text: String,
        pub completed_cleanly: bool,
        pub latency_ms: u32,
        #[serde(default)]
        pub served_model: Option<String>,
    }
}

/// No credentials are persisted here. Reset verification on selection/key
/// changes and re-test a restored selection before reporting it as connected.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct ActiveModelConfig {
    pub route: Option<ProviderRoute>,
    pub model_id: Option<String>,
    pub base_url: Option<String>,
    pub reasoning_effort: ReasoningEffort,
    pub pinned_models: Vec<PinnedModel>,
    pub verification: ModelVerificationState,
    #[serde(default)]
    pub locality: ModelLocality,
    #[serde(skip)]
    pub remote_origin: Option<String>,
    #[serde(default)]
    pub served_model: Option<String>,
}

impl ActiveModelConfig {
    /// Use when loading saved preferences, rotating credentials, or selecting
    /// another endpoint. An old successful probe cannot verify a new session.
    pub fn reset_verification(&mut self) {
        self.served_model = None;
        self.remote_origin = None;
        self.locality = ModelLocality::Unknown;
        self.verification = if self.configured() {
            ModelVerificationState::ConfiguredUntested
        } else {
            ModelVerificationState::Unconfigured
        };
    }

    pub fn display_summary(&self) -> String {
        let Some(route) = self.route else {
            return "Instant commands only".into();
        };
        let model = self
            .model_id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .unwrap_or("Choose a model");
        let name = route.display_name();
        if route.is_local() {
            let label = match self.effective_locality() {
                ModelLocality::Cloud => "Cloud",
                ModelLocality::Unknown => "Unknown",
                ModelLocality::Local => "Local",
            };
            return format!("{} ({label}) · {model}", name.trim_end_matches(" (Local)"));
        }
        format!("{name} · {model}")
    }

    pub fn effective_locality(&self) -> ModelLocality {
        let Some(route) = self.route else {
            return ModelLocality::Unknown;
        };
        if !route.is_local() {
            return ModelLocality::Cloud;
        }
        let Ok(base) = http_base(route, self.base_url.as_deref()) else {
            return ModelLocality::Unknown;
        };
        if !skyproto::transport::is_loopback_url(base)
            || self.locality == ModelLocality::Cloud
            || route == ProviderRoute::Ollama
                && [self.model_id.as_deref(), self.served_model.as_deref()]
                    .into_iter()
                    .flatten()
                    .any(cloud_tag)
        {
            return ModelLocality::Cloud;
        }
        if self
            .model_id
            .as_deref()
            .is_none_or(|id| id.trim().is_empty())
        {
            return ModelLocality::Unknown;
        }
        if route == ProviderRoute::Ollama {
            self.locality
        } else {
            ModelLocality::Unknown
        }
    }

    pub fn is_local(&self) -> bool {
        self.effective_locality() == ModelLocality::Local
    }

    pub fn apply_verification(&mut self, state: identified::ModelVerificationState) {
        let state = match state {
            identified::ModelVerificationState::Verified {
                latency_ms,
                verified_at_epoch_s,
                served_model,
            } => identified::ModelVerificationState::completed(
                latency_ms,
                verified_at_epoch_s,
                served_model,
            ),
            other => other,
        };
        if let identified::ModelVerificationState::Verified { served_model, .. } = &state
            && (!self.configured() || !self.serving_identity_matches(served_model.as_deref()))
        {
            self.served_model = None;
            self.verification = ModelVerificationState::ModelUnavailable(
                "Verification did not match the selected model".into(),
            );
            return;
        }
        self.served_model = match &state {
            identified::ModelVerificationState::Verified { served_model, .. } => {
                served_model.clone()
            }
            _ => None,
        };
        self.verification = state.into();
    }

    pub fn is_verified(&self) -> bool {
        matches!(self.verification, ModelVerificationState::Verified { .. })
            && self.configured()
            && self.serving_identity_matches(self.served_model.as_deref())
    }

    fn serving_identity_matches(&self, served: Option<&str>) -> bool {
        match (self.route, self.model_id.as_deref(), served) {
            (Some(route), Some(requested), Some(id)) => {
                crate::streaming::probe_model_matches(route, requested, id)
            }
            _ => false,
        }
    }

    fn configured(&self) -> bool {
        self.model_id
            .as_deref()
            .is_some_and(|id| !id.trim().is_empty())
            && self.route.is_some_and(|route| {
                if route.is_subscription() {
                    self.base_url
                        .as_deref()
                        .is_none_or(|base| base == route.default_base_url())
                } else {
                    http_base(route, self.base_url.as_deref()).is_ok()
                }
            })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DiscoveredModel {
    pub route: ProviderRoute,
    pub model_id: String,
    pub owned_by: Option<String>,
    pub is_local: bool,
}

/// Auto-routes an API key string by prefix (`sk-or-`, `AIza`, `vck_`, `sk-tr-v1-`, `sk-ant-`, `sk-`).
pub fn detect_route_from_key_prefix(raw_key: &str) -> Option<ProviderRoute> {
    let key = raw_key.trim();
    if key.is_empty() {
        return None;
    }
    if key.starts_with("sk-or-") {
        Some(ProviderRoute::OpenRouter)
    } else if key.starts_with("AIza") {
        Some(ProviderRoute::Google)
    } else if key.starts_with("vck_") {
        Some(ProviderRoute::VercelGateway)
    } else if key.starts_with("sk-tr-v1-") {
        Some(ProviderRoute::TrustedRouter)
    } else if key.starts_with("sk-ant-") {
        Some(ProviderRoute::Anthropic)
    } else if key.starts_with("sk-") {
        Some(ProviderRoute::OpenAi)
    } else {
        None
    }
}

/// Extracts and removes provider API key environment variables (case-insensitively on Windows)
/// so child processes, MCP tools, and spawned apps never inherit sensitive credentials.
pub fn take_provider_environment(env: &mut BTreeMap<String, String>) -> BTreeMap<String, String> {
    let known: HashSet<&'static str> = ProviderRoute::ALL
        .iter()
        .filter_map(|r| r.env_var_name())
        .chain(["SKYSTRIKE_CUSTOM_API_KEY", "SKYSTRIKE_CUSTOM_BASE_URL"])
        .collect();

    let mut extracted = BTreeMap::new();
    let keys: Vec<String> = env.keys().cloned().collect();
    for key in keys {
        let upper = key.to_ascii_uppercase();
        if (known.contains(upper.as_str()) || upper.ends_with("_API_KEY"))
            && let Some(val) = env.remove(&key)
            && known.contains(upper.as_str())
        {
            extracted.insert(upper, val);
        }
    }
    extracted
}

/// Redacts recognized API key prefixes from diagnostic error messages before displaying or logging.
pub fn redact_provider_text(input: &str) -> String {
    let mut out = input.to_string();
    for prefix in [
        "sk-or-",
        "sk-tr-v1-",
        "sk-ant-",
        "sk-proj-",
        "sk-",
        "AIza",
        "vck_",
    ] {
        while let Some(idx) = out.find(prefix) {
            let tail = &out[idx..];
            let end_rel = tail
                .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | ')' | '}'))
                .unwrap_or(tail.len());
            out.replace_range(idx..idx + end_rel, "[REDACTED_KEY]");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalogs_have_valid_defaults_and_explicit_route_wins() {
        use ProviderRoute::*;
        for &route in ProviderRoute::ALL {
            assert!(!route.default_model().is_empty());
            assert!(route.curated_models().contains(&route.default_model()));
            assert_eq!(route.requires_custom_base_url(), route == AzureOpenAi);
            assert_eq!(resolve_route_for_key(Some(route), "sk-shared"), Some(route));
        }
        assert_eq!(
            resolve_route_for_key(Some(DeepSeek), "sk-project"),
            Some(DeepSeek)
        );
        assert_eq!(resolve_route_for_key(None, "sk-project"), Some(OpenAi));
        assert_eq!(resolve_route_for_key(None, ""), None);
        assert_eq!(
            Google.default_base_url(),
            "https://generativelanguage.googleapis.com/v1beta/openai"
        );
        assert_eq!(Anthropic.default_model(), "claude-sonnet-5-6");
        assert_eq!(ClaudeCode.default_model(), "claude-sonnet-5-6");
        assert_eq!(ClaudeCode.curated_models()[0], "claude-opus-5-6");
        assert_eq!(ChatGptCodex.default_model(), "gpt-6.3-astra");
        assert_eq!(Google.curated_models(), GeminiCli.curated_models());
        assert_eq!(
            &Google.curated_models()[..2],
            &["gemini-helium", "gemini-4-neon"]
        );
        assert_eq!(Google.default_model(), "gemini-helium");
        assert!(Google.supports_effort("gemini-helium"));
        assert!(Google.supports_effort("gemini-4-neon"));
        assert!(!Google.supports_effort("custom-model"));
        assert_eq!(GeminiCli.default_model(), "gemini-3.8-flash");
        assert_eq!(AntigravityCli.id(), "antigravity_cli");
        assert_eq!(AntigravityCli.display_name(), "Antigravity");
        assert!(AntigravityCli.is_subscription());
        assert_eq!(AntigravityCli.default_model(), "gemini-helium-low");
        assert_eq!(TrustedRouter.default_model(), "google/gemini-4-neon");
        assert_eq!(OpenRouter.default_model(), "google/gemini-4-neon");
        assert_eq!(DeepSeek.default_base_url(), "https://api.deepseek.com");
        assert!(is_placeholder_base_url(
            "https://%65xample.openai.azure.com/openai/v1"
        ));
        assert!(is_placeholder_base_url("example.openai.azure.com"));
        assert!(!is_placeholder_base_url(
            "https://myexample.openai.azure.com/openai/v1"
        ));
    }

    #[test]
    fn active_state_round_trips_but_a_placeholder_is_never_ready() {
        use ProviderRoute::*;
        let mut config: ActiveModelConfig = serde_json::from_str("{}").unwrap();
        assert!(!config.is_verified());
        assert_eq!(config.display_summary(), "Instant commands only");
        config.model_id = Some("my-deployment".into());
        config.route = Some(AzureOpenAi);
        config.verification = ModelVerificationState::verified(std::time::Instant::now());
        assert!(!config.is_verified());
        config.base_url = Some("https://EXAMPLE.openai.azure.com/openai/v1/".into());
        assert!(!config.is_verified());
        config.base_url = Some("https://my-resource.openai.azure.com/openai/v1".into());
        assert!(
            !config.is_verified(),
            "HTTP verification needs the actual serving ID"
        );
        config.served_model = config.model_id.clone();
        assert!(config.is_verified());
        assert!(config.display_summary().contains("my-deployment"));
        config.pinned_models.push(PinnedModel {
            route: Ollama,
            model_id: "gemma3:4b".into(),
            base_url: None,
        });
        let stored = serde_json::to_string(&config).unwrap();
        assert_eq!(
            serde_json::from_str::<ActiveModelConfig>(&stored).unwrap(),
            config
        );
        config.reset_verification();
        assert_eq!(
            config.verification,
            ModelVerificationState::ConfiguredUntested
        );
        assert!(!config.is_verified());
        config.route = Some(Ollama);
        assert!(!config.is_local());
        assert!(!config.display_summary().contains("(Local)"));
        config.base_url = None;
        assert_eq!(config.effective_locality(), ModelLocality::Unknown);
        config.locality = ModelLocality::Local;
        assert!(config.is_local());
        config.model_id = Some("llama:latest-cloud".into());
        assert_eq!(config.effective_locality(), ModelLocality::Cloud);
        assert!(!config.is_local());
        assert!(!config.is_verified());
    }

    #[test]
    fn auto_routes_all_byok_prefixes_and_scrubs_env() {
        assert_eq!(
            detect_route_from_key_prefix("sk-or-v1-abc123"),
            Some(ProviderRoute::OpenRouter)
        );
        assert_eq!(
            detect_route_from_key_prefix("AIzaSyD-testkey"),
            Some(ProviderRoute::Google)
        );
        assert_eq!(
            detect_route_from_key_prefix("vck_123456"),
            Some(ProviderRoute::VercelGateway)
        );
        assert_eq!(
            detect_route_from_key_prefix("sk-tr-v1-xyz"),
            Some(ProviderRoute::TrustedRouter)
        );
        assert_eq!(
            detect_route_from_key_prefix("sk-ant-api03-xyz"),
            Some(ProviderRoute::Anthropic)
        );
        assert_eq!(
            detect_route_from_key_prefix("sk-proj-xyz"),
            Some(ProviderRoute::OpenAi)
        );

        let mut env = BTreeMap::new();
        env.insert("openai_api_key".into(), "sk-secret-1".into());
        env.insert("GEMINI_API_KEY".into(), "AIza-secret-2".into());
        env.insert("PATH".into(), r"C:\Windows\System32".into());

        let taken = take_provider_environment(&mut env);
        assert_eq!(
            taken.get("OPENAI_API_KEY").map(String::as_str),
            Some("sk-secret-1")
        );
        assert!(!env.contains_key("openai_api_key"));
        assert!(!env.contains_key("GEMINI_API_KEY"));
        assert!(env.contains_key("PATH"));

        assert_eq!(
            redact_provider_text("Invalid key sk-or-v1-99887766 in header"),
            "Invalid key [REDACTED_KEY] in header"
        );
    }

    #[test]
    fn old_verification_has_no_fabricated_serving_identity() {
        let state: identified::ModelVerificationState =
            serde_json::from_str(r#"{"Verified":{"latency_ms":17,"verified_at_epoch_s":42}}"#)
                .unwrap();
        assert!(matches!(
            state,
            identified::ModelVerificationState::Verified {
                served_model: None,
                ..
            }
        ));
        let mut active = ActiveModelConfig {
            route: Some(ProviderRoute::OpenAi),
            model_id: Some("abc".into()),
            ..Default::default()
        };
        active.apply_verification(state);
        assert!(!active.is_verified());
        active.apply_verification(identified::ModelVerificationState::verified(
            std::time::Instant::now(),
            Some("abc".into()),
        ));
        assert_eq!(active.served_model.as_deref(), Some("abc"));
        assert!(active.is_verified());
        active.model_id = Some("other".into());
        assert!(!active.is_verified());
        active.apply_verification(identified::ModelVerificationState::verified(
            std::time::Instant::now(),
            Some("abc".into()),
        ));
        assert!(!active.is_verified());
        active.apply_verification(identified::ModelVerificationState::AuthFailed(
            "Denied".into(),
        ));
        assert!(active.served_model.is_none());
    }

    #[test]
    fn connection_success_alone_never_verifies_a_serving_model() {
        use ProviderRoute::*;
        for route in [ChatGptCodex, GeminiCli, ClaudeCode, OpenAi, LmStudio, Vllm] {
            let mut active = ActiveModelConfig {
                route: Some(route),
                model_id: Some(route.default_model().into()),
                ..Default::default()
            };
            active.apply_verification(identified::ModelVerificationState::verified(
                std::time::Instant::now(),
                None,
            ));
            assert!(!active.is_verified());
            assert!(matches!(
                active.verification,
                ModelVerificationState::ConnectedUnverifiedModel { .. }
            ));
            if route.is_local() {
                assert_eq!(active.effective_locality(), ModelLocality::Unknown);
            }
        }
    }
}
