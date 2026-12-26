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
            Self::Google => "https://generativelanguage.googleapis.com",
            Self::VercelGateway => "https://ai-gateway.vercel.sh/v1",
            Self::TrustedRouter => "https://api.trustedrouter.ai/v1",
            Self::OpenAi => "https://api.openai.com/v1",
            Self::Anthropic => "https://api.anthropic.com/v1",
            Self::DeepSeek => "https://api.deepseek.com/v1",
            Self::Ollama => "http://127.0.0.1:11434/v1",
            Self::LmStudio => "http://127.0.0.1:1234/v1",
            Self::Vllm => "http://127.0.0.1:8000/v1",
            Self::AzureOpenAi => "https://example.openai.azure.com/openai",
            Self::ChatGptCodex => "stdio://codex-app-server",
        }
    }

    pub const fn default_model(self) -> &'static str {
        match self {
            Self::OpenRouter => "anthropic/claude-haiku-5.5",
            Self::Google => "gemini-3.1-flash-lite",
            Self::VercelGateway => "openai/gpt-5.4-mini",
            Self::TrustedRouter => "anthropic/claude-haiku-5.5",
            Self::OpenAi => "gpt-5.4-mini",
            Self::Anthropic => "claude-haiku-5.5",
            Self::DeepSeek => "deepseek-chat",
            Self::Ollama => "qwen3-vl:2b-instruct",
            Self::LmStudio => "qwen3-vl-2b",
            Self::Vllm => "qwen3-vl-2b",
            Self::AzureOpenAi => "gpt-4o",
            Self::ChatGptCodex => "default",
        }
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
        if known.contains(upper.as_str()) || upper.ends_with("_API_KEY") {
            if let Some(val) = env.remove(&key) {
                if known.contains(upper.as_str()) {
                    extracted.insert(upper, val);
                }
            }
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
