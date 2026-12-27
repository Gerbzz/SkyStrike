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
            Self::Ollama => "Ollama (Local)",
            Self::LmStudio => "LM Studio (Local)",
            Self::Vllm => "vLLM (Local)",
            Self::AzureOpenAi => "Azure OpenAI",
            Self::ChatGptCodex => "ChatGPT Subscription (Codex)",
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
            Self::ChatGptCodex => "stdio://codex-app-server",
        }
    }

    pub const fn default_model(self) -> &'static str {
        self.curated_models()[0]
    }

    /// Suggestions only. Discovery is authoritative for installed models and
    /// Azure model ids must match the user's actual deployment names.
    pub const fn curated_models(self) -> &'static [&'static str] {
        match self {
            Self::OpenRouter | Self::TrustedRouter => &[
                "anthropic/claude-haiku-4.5",
                "anthropic/claude-sonnet-4.6",
                "openai/gpt-5.4-mini",
            ],
            Self::Google => &["gemini-3.1-flash-lite", "gemini-3.6-flash"],
            Self::VercelGateway => &["openai/gpt-5.4-mini", "anthropic/claude-haiku-4.5"],
            Self::OpenAi | Self::AzureOpenAi => &["gpt-5.4-mini", "gpt-5.4", "gpt-5.4-nano"],
            Self::Anthropic => &[
                "claude-haiku-4-5-20251001",
                "claude-sonnet-4-6",
                "claude-haiku-5-5",
            ],
            Self::DeepSeek => &["deepseek-flash", "deepseek-v4-pro"],
            Self::Ollama => &["qwen3-vl:2b-instruct", "llama3.2:3b", "gemma3:4b"],
            Self::LmStudio => &["qwen/qwen3-vl-2b", "google/gemma-3-4b"],
            Self::Vllm => &["Qwen/Qwen3-VL-2B-Instruct", "Qwen/Qwen3-8B"],
            Self::ChatGptCodex => &["gpt-6.2-sol", "gpt-6.3-astra", "gpt-6.2-astra"],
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
            Self::Ollama | Self::LmStudio | Self::Vllm | Self::ChatGptCodex => None,
        }
    }

    pub const fn is_local(self) -> bool {
        matches!(self, Self::Ollama | Self::LmStudio | Self::Vllm)
    }
}

pub fn is_placeholder_base_url(url: &str) -> bool {
    let url = url.trim();
    if url.is_empty() {
        return true;
    }
    let parsed = reqwest::Url::parse(url).ok();
    let host = parsed
        .as_ref()
        .and_then(reqwest::Url::host_str)
        .unwrap_or_else(|| url.split(['/', ':', '?', '#']).next().unwrap_or_default());
    host.trim_end_matches('.')
        .eq_ignore_ascii_case("example.openai.azure.com")
}

pub(crate) fn http_base(
    route: ProviderRoute,
    custom: Option<&str>,
) -> Result<&str, crate::ProviderError> {
    if route == ProviderRoute::ChatGptCodex {
        return Err(crate::ProviderError::Config(
            "Use the native Codex runner for ChatGPT".into(),
        ));
    }
    let base = custom
        .unwrap_or(route.default_base_url())
        .trim()
        .trim_end_matches('/');
    if is_placeholder_base_url(base) || (route.requires_custom_base_url() && custom.is_none()) {
        return Err(crate::ProviderError::Config(format!(
            "Set a real {} endpoint before connecting (placeholder URL)",
            route.display_name()
        )));
    }
    let url = reqwest::Url::parse(base)
        .map_err(|_| crate::ProviderError::Config("Invalid provider URL".into()))?;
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
    Verified {
        latency_ms: u32,
        verified_at_epoch_s: u64,
    },
    AuthFailed(String),
    ModelUnavailable(String),
    Offline(String),
}

impl ModelVerificationState {
    pub(crate) fn verified(start: std::time::Instant) -> Self {
        Self::Verified {
            latency_ms: start.elapsed().as_millis().min(u32::MAX as u128) as u32,
            verified_at_epoch_s: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PinnedModel {
    pub route: ProviderRoute,
    pub model_id: String,
    pub base_url: Option<String>,
}

/// No credentials are persisted here. Reset verification on selection/key
/// changes and re-test a restored selection before reporting it as connected.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct ActiveModelConfig {
    pub route: Option<ProviderRoute>,
    pub model_id: Option<String>,
    pub base_url: Option<String>,
    pub pinned_models: Vec<PinnedModel>,
    pub verification: ModelVerificationState,
}

impl ActiveModelConfig {
    /// Use when loading saved preferences, rotating credentials, or selecting
    /// another endpoint. An old successful probe cannot verify a new session.
    pub fn reset_verification(&mut self) {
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
        if route.is_local() && !self.is_local() {
            return format!("{} (Remote) · {model}", name.trim_end_matches(" (Local)"));
        }
        format!("{name} · {model}")
    }

    pub fn is_local(&self) -> bool {
        self.route.is_some_and(|route| {
            route.is_local()
                && http_base(route, self.base_url.as_deref())
                    .is_ok_and(skyproto::transport::is_loopback_url)
        })
    }

    pub fn is_verified(&self) -> bool {
        matches!(self.verification, ModelVerificationState::Verified { .. }) && self.configured()
    }

    fn configured(&self) -> bool {
        self.model_id
            .as_deref()
            .is_some_and(|id| !id.trim().is_empty())
            && self.route.is_some_and(|route| {
                if route == ProviderRoute::ChatGptCodex {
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
        assert_eq!(Anthropic.default_model(), "claude-haiku-4-5-20251001");
        assert_eq!(TrustedRouter.default_model(), "anthropic/claude-haiku-4.5");
        assert_eq!(OpenRouter.default_model(), "anthropic/claude-haiku-4.5");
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
        assert!(config.is_local());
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
}
