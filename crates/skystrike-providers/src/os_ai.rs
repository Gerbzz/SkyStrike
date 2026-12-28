//! OpenSky AI service catalog, local API-key prefix recognition, and live-model metadata.
//!
//! Clean-room pure-Rust port of OpenSky's `app/ai.js`:
//! - Static catalog of supported BYOK AI services ([`SERVICES`]) with their
//!   connection IDs, key-signup pages, key-prefix recognizers, and curated models
//! - ChatGPT-plan curated models ([`CHAT_MODELS`]), browsable catalogue
//!   connections ([`BROWSABLE`]), and own/local service display names ([`OWN_SERVICES`])
//! - Offline, zero-network API-key prefix recognition ([`recognize`]) with
//!   disambiguation for shared `sk-` keys (`OpenAI` vs `DeepSeek`)
//! - Lookup helpers for service resolution ([`service_for`], [`service_by_name`],
//!   [`service_by_key_page`], [`service_name`]), human-readable model titles
//!   ([`model_name`]), live voice capability ([`is_live`]), and live/quiet
//!   model pairing on the same key ([`live_pair`])

use serde::Serialize;

/// Shared short description for fast screen-reading default models.
pub const TERRA_DETAIL: &str = "Sees your screen well, and answers quickly.";

/// Services whose API keys share the generic `sk-` prefix and therefore require
/// user disambiguation when the trimmed key exceeds [`MIN_KEY_LENGTH_FOR_GUESS`]
/// UTF-16 code units.
pub const AMBIGUOUS_SK_SERVICES: &[&str] = &["OpenAI", "DeepSeek"];

/// Minimum trimmed key length (strictly greater than this threshold, i.e. `> 8`)
/// required before an unrecognized or generic `sk-` input triggers disambiguation
/// or an unknown-key warning.
pub const MIN_KEY_LENGTH_FOR_GUESS: usize = 8;

/// Fallback service display name when a connection ID is unrecognized.
pub const DEFAULT_SERVICE_NAME: &str = "ChatGPT";

/// Connections whose full model catalogues can be browsed one level down in Settings.
pub const BROWSABLE: &[&str] = &["openrouter", "vercel", "deepseek", "trustedrouter"];

/// Connections backed by a live voice-and-screen model that hears the user directly.
pub const LIVE_CONNECTIONS: &[&str] = &["api", "gemini", "routerlive", "minicpm"];

/// Built-in / local / non-catalog connection IDs mapped to their user-facing service names.
pub const OWN_SERVICES: &[(&str, &str)] = &[
    ("chatgpt", "ChatGPT"),
    ("custom", "Your server"),
    ("ollama", "Ollama"),
    ("studio", "MonstarX Studio"),
    ("minicpm", "MiniCPM"),
    ("here", "On-device AI"),
];

/// Additional known model ID-to-display-name entries outside [`SERVICES`] and [`CHAT_MODELS`].
pub const EXTRA_KNOWN_MODELS: &[(&str, &str)] = &[("qwen3-vl-2b", "Qwen3-VL 2B")];

/// A model entry belonging to a BYOK [`Service`] in OpenSky's curated catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ServiceModel {
    /// Connection identifier stored in preferences (e.g. `"openai"`, `"api"`, `"gemini"`).
    pub connection: &'static str,
    /// Provider-scoped model identifier.
    pub id: &'static str,
    /// User-facing model title.
    pub name: &'static str,
    /// Short user-facing description shown in setup and settings.
    pub detail: &'static str,
    /// Whether this model hears the user's voice directly over a live session.
    pub live: bool,
}

/// A curated model available under a ChatGPT plan (`connection: "chatgpt"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ChatModel {
    /// Model identifier.
    pub id: &'static str,
    /// User-facing model title.
    pub name: &'static str,
    /// Short user-facing description shown in setup and settings.
    pub detail: &'static str,
}

impl ChatModel {
    /// Converts this ChatGPT-plan model into a [`ServiceModel`] bound to the
    /// `"chatgpt"` connection (non-live).
    pub const fn as_service_model(&self) -> ServiceModel {
        ServiceModel {
            connection: "chatgpt",
            id: self.id,
            name: self.name,
            detail: self.detail,
            live: false,
        }
    }
}

/// A BYOK AI service entry in OpenSky's catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Service {
    /// Display name of the service (e.g. `"OpenAI"`, `"Google"`).
    pub name: &'static str,
    /// Unambiguous API-key prefixes recognized locally for this service.
    /// Empty when the service has no unique prefix (e.g. `DeepSeek`).
    pub key_prefixes: &'static [&'static str],
    /// Identifier passed to the key-signup page launcher (`getKey`).
    pub key_page: &'static str,
    /// Curated models offered for this service.
    pub models: &'static [ServiceModel],
}

impl Service {
    /// Returns `true` if `trimmed_key` starts with any of this service's
    /// unambiguous key prefixes.
    pub fn matches_key(&self, trimmed_key: &str) -> bool {
        self.key_prefixes
            .iter()
            .any(|&prefix| trimmed_key.starts_with(prefix))
    }

    /// Returns `true` if any curated model on this service uses `connection`.
    pub fn has_connection(&self, connection: &str) -> bool {
        self.models.iter().any(|m| m.connection == connection)
    }
}

/// A live-voice model paired with a non-live (local-speech) model that can use
/// the same service API key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct LivePair {
    /// First live model on the service (`live == true`).
    pub live: &'static ServiceModel,
    /// First non-live model on the service (`live == false`).
    pub quiet: &'static ServiceModel,
}

/// Result of offline API-key recognition via [`recognize`].
///
/// Serializes to the exact JSON object shape used by OpenSky's `ai.js`:
/// - `{"service": "<name>"}`
/// - `{"ask": ["OpenAI", "DeepSeek"]}`
/// - `{"unknown": true|false}`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum KeyRecognition {
    /// Unambiguously matched a single service by prefix.
    Service { service: &'static str },
    /// Prefix is shared across multiple services; prompt the user to choose.
    Ask { ask: &'static [&'static str] },
    /// No known prefix matched. `unknown` is `true` when the trimmed key is
    /// longer than 8 UTF-16 code units, or `false` when it is empty/too short.
    Unknown { unknown: bool },
}

impl KeyRecognition {
    /// Returns the recognized service name if matched unambiguously.
    pub const fn service(&self) -> Option<&'static str> {
        match self {
            Self::Service { service } => Some(service),
            _ => None,
        }
    }

    /// Returns the candidate service names if disambiguation is needed.
    pub const fn ask(&self) -> Option<&'static [&'static str]> {
        match self {
            Self::Ask { ask } => Some(ask),
            _ => None,
        }
    }

    /// Returns `true` if the key is long enough to classify yet unrecognized.
    pub const fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown { unknown: true })
    }

    /// Returns `true` if the input is too short (or empty) to classify.
    pub const fn is_incomplete(&self) -> bool {
        matches!(self, Self::Unknown { unknown: false })
    }
}

/// OpenAI curated models.
const OPENAI_MODELS: &[ServiceModel] = &[
    ServiceModel {
        connection: "openai",
        id: "gpt-6.1-terra",
        name: "GPT-6.1 Terra",
        detail: "Sees your screen well. Billed separately from ChatGPT.",
        live: false,
    },
    ServiceModel {
        connection: "openai",
        id: "gpt-6.2-sol",
        name: "GPT-6.2 Sol",
        detail: "Better at long tasks. Costs more.",
        live: false,
    },
    ServiceModel {
        connection: "api",
        id: "gpt-realtime-2.1",
        name: "GPT Realtime 2.1",
        detail: "Hears you directly, so your voice goes to OpenAI.",
        live: true,
    },
];

/// Google curated models.
const GOOGLE_MODELS: &[ServiceModel] = &[
    ServiceModel {
        connection: "gemini",
        id: "gemini-4-live",
        name: "Gemini 4 Live",
        detail: "Follows along live. Your voice and screen go to Google.",
        live: true,
    },
    ServiceModel {
        connection: "gemini",
        id: "gemini-3.8-live",
        name: "Gemini 3.8 Live",
        detail: "The earlier version. Also hears you directly.",
        live: true,
    },
    ServiceModel {
        connection: "google",
        id: "gemini-4-neon",
        name: "Gemini 4 Neon",
        detail: "Your voice stays on this computer.",
        live: false,
    },
];

/// OpenRouter curated models.
const OPENROUTER_MODELS: &[ServiceModel] = &[
    ServiceModel {
        connection: "openrouter",
        id: "openai/gpt-6.1-terra",
        name: "GPT-6.1 Terra",
        detail: TERRA_DETAIL,
        live: false,
    },
    ServiceModel {
        connection: "openrouter",
        id: "anthropic/claude-haiku-5.5",
        name: "Claude Haiku 5.5",
        detail: "Anthropic\u{2019}s small, quick model.",
        live: false,
    },
    ServiceModel {
        connection: "openrouter",
        id: "google/gemini-4-neon",
        name: "Gemini 4 Neon",
        detail: "Google\u{2019}s quick model.",
        live: false,
    },
    ServiceModel {
        connection: "routerlive",
        id: "google/gemini-3.8-live",
        name: "Gemini 3.8 Live",
        detail: "Your voice and screen go to OpenRouter and Google.",
        live: true,
    },
];

/// Vercel AI Gateway curated models.
const VERCEL_MODELS: &[ServiceModel] = &[
    ServiceModel {
        connection: "vercel",
        id: "openai/gpt-6.1-terra",
        name: "GPT-6.1 Terra",
        detail: TERRA_DETAIL,
        live: false,
    },
    ServiceModel {
        connection: "vercel",
        id: "anthropic/claude-haiku-5.5",
        name: "Claude Haiku 5.5",
        detail: "Anthropic\u{2019}s small, quick model.",
        live: false,
    },
    ServiceModel {
        connection: "vercel",
        id: "google/gemini-4-neon",
        name: "Gemini 4 Neon",
        detail: "Google\u{2019}s quick model.",
        live: false,
    },
];

/// DeepSeek curated models.
const DEEPSEEK_MODELS: &[ServiceModel] = &[ServiceModel {
    connection: "deepseek",
    id: "deepseek-flash",
    name: "DeepSeek Flash",
    detail: TERRA_DETAIL,
    live: false,
}];

/// TrustedRouter curated models.
const TRUSTEDROUTER_MODELS: &[ServiceModel] = &[ServiceModel {
    connection: "trustedrouter",
    id: "anthropic/claude-haiku-5.5",
    name: "Claude Haiku 5.5",
    detail: TERRA_DETAIL,
    live: false,
}];

/// Ordered list of all BYOK AI services supported by OpenSky.
pub const SERVICES: &[Service] = &[
    Service {
        name: "OpenAI",
        key_prefixes: &["sk-proj-", "sk-svcacct-", "sk-admin-"],
        key_page: "api",
        models: OPENAI_MODELS,
    },
    Service {
        name: "Google",
        key_prefixes: &["AIza", "AQ."],
        key_page: "gemini",
        models: GOOGLE_MODELS,
    },
    Service {
        name: "OpenRouter",
        key_prefixes: &["sk-or-"],
        key_page: "openrouter",
        models: OPENROUTER_MODELS,
    },
    Service {
        name: "Vercel",
        key_prefixes: &["vck_", "vck-"],
        key_page: "vercel",
        models: VERCEL_MODELS,
    },
    Service {
        name: "DeepSeek",
        key_prefixes: &[],
        key_page: "deepseek",
        models: DEEPSEEK_MODELS,
    },
    Service {
        name: "TrustedRouter",
        key_prefixes: &["sk-tr-v1-"],
        key_page: "trustedrouter",
        models: TRUSTEDROUTER_MODELS,
    },
];

/// Curated models offered when using a ChatGPT plan (`connection: "chatgpt"`).
pub const CHAT_MODELS: &[ChatModel] = &[
    ChatModel {
        id: "gpt-6.1-terra",
        name: "GPT-6.1 Terra",
        detail: "Quick, and sees your screen well.",
    },
    ChatModel {
        id: "gpt-6.2-sol",
        name: "GPT-6.2 Sol",
        detail: "Better at long tasks. Uses more of your plan.",
    },
    ChatModel {
        id: "gpt-6.3-astra",
        name: "GPT-6.3 Astra",
        detail: "The most capable. Uses the most of your plan.",
    },
];

/// Recognizes an API key locally without sending anything over the network.
///
/// Matches unambiguous service prefixes first, then asks between `OpenAI` and
/// `DeepSeek` for generic `sk-` keys longer than [`MIN_KEY_LENGTH_FOR_GUESS`]
/// UTF-16 code units, and otherwise reports whether the trimmed input is long
/// enough to be considered an unknown key.
pub fn recognize(value: &str) -> KeyRecognition {
    let key = value.trim();
    if let Some(found) = SERVICES.iter().find(|s| s.matches_key(key)) {
        return KeyRecognition::Service {
            service: found.name,
        };
    }
    let long_enough = key.encode_utf16().count() > MIN_KEY_LENGTH_FOR_GUESS;
    if key.starts_with("sk-") && long_enough {
        return KeyRecognition::Ask {
            ask: AMBIGUOUS_SK_SERVICES,
        };
    }
    KeyRecognition::Unknown {
        unknown: long_enough,
    }
}

/// Returns the catalog [`Service`] that owns `connection`, if any.
pub fn service_for(connection: &str) -> Option<&'static Service> {
    SERVICES.iter().find(|s| s.has_connection(connection))
}

/// Looks up a catalog [`Service`] by its display name (e.g. `"OpenAI"`).
pub fn service_by_name(name: &str) -> Option<&'static Service> {
    SERVICES.iter().find(|s| s.name == name)
}

/// Looks up a catalog [`Service`] by its `key_page` identifier (e.g. `"gemini"`).
pub fn service_by_key_page(key_page: &str) -> Option<&'static Service> {
    SERVICES.iter().find(|s| s.key_page == key_page)
}

/// Returns the display name for a built-in/local connection from [`OWN_SERVICES`].
pub fn own_service_name(connection: &str) -> Option<&'static str> {
    OWN_SERVICES
        .iter()
        .find_map(|&(id, name)| (id == connection).then_some(name))
}

/// Returns the user-facing service name for any connection ID, falling back to
/// `"ChatGPT"` when `connection` is unrecognized.
pub fn service_name(connection: &str) -> &'static str {
    own_service_name(connection)
        .or_else(|| service_for(connection).map(|s| s.name))
        .unwrap_or(DEFAULT_SERVICE_NAME)
}

/// Returns the user-facing display name for a model ID, falling back to `id`
/// itself when unknown (or `""` if `id` is empty).
pub fn model_name(id: &str) -> &str {
    for service in SERVICES {
        if let Some(model) = service.models.iter().find(|m| m.id == id) {
            return model.name;
        }
    }
    if let Some(model) = CHAT_MODELS.iter().find(|m| m.id == id) {
        return model.name;
    }
    if let Some(&(_, name)) = EXTRA_KNOWN_MODELS
        .iter()
        .find(|&&(known_id, _)| known_id == id)
    {
        return name;
    }
    id
}

/// Returns `true` if `connection` is a live voice-and-screen connection
/// (`api`, `gemini`, `routerlive`, or `minicpm`).
pub fn is_live(connection: &str) -> bool {
    LIVE_CONNECTIONS.contains(&connection)
}

/// Returns `true` if `connection` belongs to a service whose full model
/// catalogue can be browsed in Settings ([`BROWSABLE`]).
pub fn is_browsable(connection: &str) -> bool {
    BROWSABLE.contains(&connection)
}

/// Returns a `(live, quiet)` model pair sharing the same service API key as
/// `connection`, or `None` if the service does not offer both a live model and
/// a non-live (local-speech) model.
pub fn live_pair(connection: &str) -> Option<LivePair> {
    let models = service_for(connection)?.models;
    let live = models.iter().find(|m| m.live)?;
    let quiet = models.iter().find(|m| !m.live)?;
    Some(LivePair { live, quiet })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_structure_and_order_match_opensky() {
        let names: Vec<&str> = SERVICES.iter().map(|s| s.name).collect();
        assert_eq!(
            names,
            vec![
                "OpenAI",
                "Google",
                "OpenRouter",
                "Vercel",
                "DeepSeek",
                "TrustedRouter",
            ]
        );

        let key_pages: Vec<&str> = SERVICES.iter().map(|s| s.key_page).collect();
        assert_eq!(
            key_pages,
            vec![
                "api",
                "gemini",
                "openrouter",
                "vercel",
                "deepseek",
                "trustedrouter",
            ]
        );

        assert_eq!(
            BROWSABLE,
            &["openrouter", "vercel", "deepseek", "trustedrouter"][..]
        );
        assert_eq!(
            LIVE_CONNECTIONS,
            &["api", "gemini", "routerlive", "minicpm"][..]
        );

        let chat_ids: Vec<&str> = CHAT_MODELS.iter().map(|m| m.id).collect();
        assert_eq!(
            chat_ids,
            vec!["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"]
        );

        let as_service = CHAT_MODELS[0].as_service_model();
        assert_eq!(as_service.connection, "chatgpt");
        assert_eq!(as_service.id, "gpt-6.1-terra");
        assert_eq!(as_service.name, "GPT-6.1 Terra");
        assert!(!as_service.live);
    }

    #[test]
    fn recognize_unambiguous_prefixes() {
        // OpenAI variants
        assert_eq!(
            recognize("sk-proj-abc123"),
            KeyRecognition::Service { service: "OpenAI" }
        );
        assert_eq!(
            recognize("  sk-svcacct-xyz  "),
            KeyRecognition::Service { service: "OpenAI" }
        );
        assert_eq!(
            recognize("\tsk-admin-000\n"),
            KeyRecognition::Service { service: "OpenAI" }
        );
        // Short exact prefix still matches immediately just like RegExp.test
        assert_eq!(
            recognize("sk-proj-"),
            KeyRecognition::Service { service: "OpenAI" }
        );

        // Google variants
        assert_eq!(
            recognize("AIzaSyDummyKey12345"),
            KeyRecognition::Service { service: "Google" }
        );
        assert_eq!(
            recognize("AQ.Ab8RN6-token"),
            KeyRecognition::Service { service: "Google" }
        );
        assert_eq!(
            recognize("AQ."),
            KeyRecognition::Service { service: "Google" }
        );
        // Literal dot required after AQ (AQx must not match Google)
        assert_eq!(
            recognize("AQx123456789"),
            KeyRecognition::Unknown { unknown: true }
        );

        // OpenRouter
        assert_eq!(
            recognize("sk-or-v1-abcdef"),
            KeyRecognition::Service {
                service: "OpenRouter"
            }
        );
        assert_eq!(
            recognize("sk-or-"),
            KeyRecognition::Service {
                service: "OpenRouter"
            }
        );

        // Vercel (`vck_` and `vck-`)
        assert_eq!(
            recognize("vck_1234567890"),
            KeyRecognition::Service { service: "Vercel" }
        );
        assert_eq!(
            recognize("vck-1234567890"),
            KeyRecognition::Service { service: "Vercel" }
        );
        assert_eq!(
            recognize("vckx1234567890"),
            KeyRecognition::Unknown { unknown: true }
        );

        // TrustedRouter
        assert_eq!(
            recognize("sk-tr-v1-999999"),
            KeyRecognition::Service {
                service: "TrustedRouter"
            }
        );
        // Non-v1 sk-tr- falls back to sk- disambiguation
        assert_eq!(
            recognize("sk-tr-v2-999999"),
            KeyRecognition::Ask {
                ask: AMBIGUOUS_SK_SERVICES
            }
        );
    }

    #[test]
    fn recognize_ambiguous_unknown_and_short_keys() {
        // Exactly 8 chars: not > 8, so incomplete (unknown: false)
        assert_eq!(
            recognize("sk-12345"),
            KeyRecognition::Unknown { unknown: false }
        );
        assert!(recognize("sk-12345").is_incomplete());
        assert!(!recognize("sk-12345").is_unknown());

        // 9 chars starting with sk-: ask OpenAI vs DeepSeek
        let asked = recognize("sk-123456");
        assert_eq!(
            asked,
            KeyRecognition::Ask {
                ask: &["OpenAI", "DeepSeek"]
            }
        );
        assert_eq!(asked.ask(), Some(&["OpenAI", "DeepSeek"][..]));
        assert_eq!(asked.service(), None);

        // Trimming whitespace before length check
        assert_eq!(
            recognize("   sk-12345   "),
            KeyRecognition::Unknown { unknown: false }
        );
        assert_eq!(
            recognize("   sk-123456   "),
            KeyRecognition::Ask {
                ask: &["OpenAI", "DeepSeek"]
            }
        );

        // Empty / short non-matching input
        assert_eq!(recognize(""), KeyRecognition::Unknown { unknown: false });
        assert_eq!(recognize("   "), KeyRecognition::Unknown { unknown: false });
        assert_eq!(
            recognize("12345678"),
            KeyRecognition::Unknown { unknown: false }
        );

        // Long non-matching input
        let unknown = recognize("123456789");
        assert_eq!(unknown, KeyRecognition::Unknown { unknown: true });
        assert!(unknown.is_unknown());
        assert!(!unknown.is_incomplete());

        // Prefixes must be anchored at start (after trim)
        assert_eq!(
            recognize("foo-sk-proj-123456"),
            KeyRecognition::Unknown { unknown: true }
        );
        assert_eq!(
            recognize("xAIzaSy123456"),
            KeyRecognition::Unknown { unknown: true }
        );
    }

    #[test]
    fn recognize_serializes_to_opensky_json_shapes() {
        assert_eq!(
            serde_json::to_value(recognize("sk-or-test")).unwrap(),
            serde_json::json!({ "service": "OpenRouter" })
        );
        assert_eq!(
            serde_json::to_value(recognize("sk-legacy-12345")).unwrap(),
            serde_json::json!({ "ask": ["OpenAI", "DeepSeek"] })
        );
        assert_eq!(
            serde_json::to_value(recognize("not-a-known-key")).unwrap(),
            serde_json::json!({ "unknown": true })
        );
        assert_eq!(
            serde_json::to_value(recognize("short")).unwrap(),
            serde_json::json!({ "unknown": false })
        );
    }

    #[test]
    fn service_for_and_service_name_cover_all_connections() {
        // Catalog services
        assert_eq!(service_for("openai").map(|s| s.name), Some("OpenAI"));
        assert_eq!(service_for("api").map(|s| s.name), Some("OpenAI"));
        assert_eq!(service_for("gemini").map(|s| s.name), Some("Google"));
        assert_eq!(service_for("google").map(|s| s.name), Some("Google"));
        assert_eq!(
            service_for("openrouter").map(|s| s.name),
            Some("OpenRouter")
        );
        assert_eq!(
            service_for("routerlive").map(|s| s.name),
            Some("OpenRouter")
        );
        assert_eq!(service_for("vercel").map(|s| s.name), Some("Vercel"));
        assert_eq!(service_for("deepseek").map(|s| s.name), Some("DeepSeek"));
        assert_eq!(
            service_for("trustedrouter").map(|s| s.name),
            Some("TrustedRouter")
        );

        // Non-catalog / own / unknown connections
        assert!(service_for("chatgpt").is_none());
        assert!(service_for("ollama").is_none());
        assert!(service_for("minicpm").is_none());
        assert!(service_for("unknown").is_none());

        // Own service display names
        assert_eq!(service_name("chatgpt"), "ChatGPT");
        assert_eq!(service_name("custom"), "Your server");
        assert_eq!(service_name("ollama"), "Ollama");
        assert_eq!(service_name("studio"), "MonstarX Studio");
        assert_eq!(service_name("minicpm"), "MiniCPM");
        assert_eq!(service_name("here"), "On-device AI");

        // Catalog service display names
        assert_eq!(service_name("openai"), "OpenAI");
        assert_eq!(service_name("api"), "OpenAI");
        assert_eq!(service_name("gemini"), "Google");
        assert_eq!(service_name("google"), "Google");
        assert_eq!(service_name("openrouter"), "OpenRouter");
        assert_eq!(service_name("routerlive"), "OpenRouter");
        assert_eq!(service_name("vercel"), "Vercel");
        assert_eq!(service_name("deepseek"), "DeepSeek");
        assert_eq!(service_name("trustedrouter"), "TrustedRouter");

        // Fallback
        assert_eq!(service_name(""), "ChatGPT");
        assert_eq!(service_name("nonexistent"), "ChatGPT");

        // Lookup by name and key_page
        assert_eq!(
            service_by_name("Google").map(|s| s.key_page),
            Some("gemini")
        );
        assert_eq!(service_by_key_page("api").map(|s| s.name), Some("OpenAI"));
        assert!(service_by_name("ChatGPT").is_none());
        assert!(service_by_key_page("unknown").is_none());
    }

    #[test]
    fn model_name_resolves_catalog_chat_extra_and_fallback() {
        // Catalog models
        assert_eq!(model_name("gpt-6.1-terra"), "GPT-6.1 Terra");
        assert_eq!(model_name("gpt-6.2-sol"), "GPT-6.2 Sol");
        assert_eq!(model_name("gpt-realtime-2.1"), "GPT Realtime 2.1");
        assert_eq!(model_name("gemini-4-live"), "Gemini 4 Live");
        assert_eq!(model_name("gemini-3.8-live"), "Gemini 3.8 Live");
        assert_eq!(model_name("gemini-4-neon"), "Gemini 4 Neon");
        assert_eq!(model_name("openai/gpt-6.1-terra"), "GPT-6.1 Terra");
        assert_eq!(model_name("anthropic/claude-haiku-5.5"), "Claude Haiku 5.5");
        assert_eq!(model_name("google/gemini-4-neon"), "Gemini 4 Neon");
        assert_eq!(model_name("google/gemini-3.8-live"), "Gemini 3.8 Live");
        assert_eq!(model_name("deepseek-flash"), "DeepSeek Flash");

        // ChatGPT-only model
        assert_eq!(model_name("gpt-6.3-astra"), "GPT-6.3 Astra");

        // Extra known local model
        assert_eq!(model_name("qwen3-vl-2b"), "Qwen3-VL 2B");

        // Unknown falls back to raw ID; empty stays empty
        assert_eq!(model_name("custom/my-model"), "custom/my-model");
        assert_eq!(model_name(""), "");
    }

    #[test]
    fn is_live_and_is_browsable_flags() {
        for conn in ["api", "gemini", "routerlive", "minicpm"] {
            assert!(is_live(conn), "expected {conn} to be live");
        }
        for conn in [
            "openai",
            "google",
            "openrouter",
            "vercel",
            "deepseek",
            "trustedrouter",
            "chatgpt",
            "custom",
            "ollama",
            "studio",
            "here",
            "",
        ] {
            assert!(!is_live(conn), "expected {conn} not to be live");
        }

        for conn in ["openrouter", "vercel", "deepseek", "trustedrouter"] {
            assert!(is_browsable(conn), "expected {conn} to be browsable");
        }
        for conn in ["openai", "api", "gemini", "google", "routerlive", "chatgpt"] {
            assert!(!is_browsable(conn), "expected {conn} not to be browsable");
        }
    }

    #[test]
    fn live_pair_matches_services_with_both_live_and_quiet_models() {
        // OpenAI (via either openai or api)
        let openai_pair = live_pair("openai").expect("OpenAI has a live/quiet pair");
        assert_eq!(openai_pair, live_pair("api").unwrap());
        assert_eq!(openai_pair.live.connection, "api");
        assert_eq!(openai_pair.live.id, "gpt-realtime-2.1");
        assert_eq!(openai_pair.quiet.connection, "openai");
        assert_eq!(openai_pair.quiet.id, "gpt-6.1-terra");

        // Google (via either gemini or google)
        let google_pair = live_pair("gemini").expect("Google has a live/quiet pair");
        assert_eq!(google_pair, live_pair("google").unwrap());
        assert_eq!(google_pair.live.connection, "gemini");
        assert_eq!(google_pair.live.id, "gemini-4-live");
        assert_eq!(google_pair.quiet.connection, "google");
        assert_eq!(google_pair.quiet.id, "gemini-4-neon");

        // OpenRouter (via either openrouter or routerlive)
        let or_pair = live_pair("openrouter").expect("OpenRouter has a live/quiet pair");
        assert_eq!(or_pair, live_pair("routerlive").unwrap());
        assert_eq!(or_pair.live.connection, "routerlive");
        assert_eq!(or_pair.live.id, "google/gemini-3.8-live");
        assert_eq!(or_pair.quiet.connection, "openrouter");
        assert_eq!(or_pair.quiet.id, "openai/gpt-6.1-terra");

        // Services without a live model or outside SERVICES
        for conn in [
            "vercel",
            "deepseek",
            "trustedrouter",
            "chatgpt",
            "minicpm",
            "ollama",
            "custom",
            "unknown",
        ] {
            assert!(
                live_pair(conn).is_none(),
                "expected no live pair for {conn}"
            );
        }
    }

    #[test]
    fn detail_copy_matches_opensky_wording() {
        let or = service_by_name("OpenRouter").unwrap();
        assert_eq!(or.models[0].detail, TERRA_DETAIL);
        assert_eq!(
            or.models[1].detail,
            "Anthropic\u{2019}s small, quick model."
        );
        assert_eq!(or.models[2].detail, "Google\u{2019}s quick model.");
        assert_eq!(
            or.models[3].detail,
            "Your voice and screen go to OpenRouter and Google."
        );

        let vercel = service_by_name("Vercel").unwrap();
        assert_eq!(vercel.models[0].detail, TERRA_DETAIL);
        assert_eq!(
            vercel.models[1].detail,
            "Anthropic\u{2019}s small, quick model."
        );
        assert_eq!(vercel.models[2].detail, "Google\u{2019}s quick model.");

        let deepseek = service_by_name("DeepSeek").unwrap();
        assert!(deepseek.key_prefixes.is_empty());
        assert_eq!(deepseek.models[0].detail, TERRA_DETAIL);

        let tr = service_by_name("TrustedRouter").unwrap();
        assert_eq!(tr.models[0].detail, TERRA_DETAIL);
    }
}
