//! Inline 1-click T3-style Model Pill & Popover for SkyStrike Freefall UI.
//!
//! Clean-room Rust `egui` rewrite inspired by Freefall's `ModelChoice.swift` readiness/offer
//! semantics and T3 Code's frictionless inline model switcher:
//! - Obsidian translucent glass surfaces (`#0d1017` / `#131722`) with Strike Orange (`#f97316`)
//!   accents and high-contrast WCAG AA typography.
//! - Six first-class provider groups with full human-readable names (zero cryptic abbreviations):
//!   - **Antigravity**: Gemini 4 Neon, Gemini 4 Carbon, Gemini 4 Hydrogen
//!   - **ChatGPT**: GPT-6.3-Astra, GPT-6.3-Sol, GPT-6.3-Terra
//!   - **Claude Code**: Claude Opus 5.6, Claude Sonnet 5.6
//!   - **OpenAI Realtime**: Live voice and screen duplex
//!   - **Gemini Live**: Multimodal live voice and vision
//!   - **Local AI**: Private on-device vision models (Ollama / LM Studio)
//! - Glowing green signed-in status dots, 1-click model selection, Demo / unconfigured readiness
//!   offers (`ModelOffer`), and inline + popover Reasoning Effort pills (`Low`, `Medium`, `High`).

use std::borrow::Cow;
use std::collections::BTreeMap;

use egui::{
    Align, Color32, CornerRadius, CursorIcon, FontId, Id, Key, Layout, Margin, Order, Pos2, Rect,
    RichText, ScrollArea, Sense, Shadow, Stroke, StrokeKind, TextEdit, Ui, Vec2, WidgetInfo,
    WidgetType,
};
use serde::{Deserialize, Serialize};
use skystrike_providers::router::{ProviderRoute, ReasoningEffort};

use crate::theme::{font_body, font_semibold, palette};

/// Plain-English explanation shown whenever the scripted Demo model is active.
pub const DEMO_NOTICE: &str = "This is the Demo model. It is a scripted demo: it shows a plan and where it would act, but it never clicks or types. Pick a real model to get work done.";

/// Default local Ollama vision model identifier.
pub const DEFAULT_LOCAL_VISION_MODEL: &str = "qwen3-vl:4b-instruct";

/// Default flagship model selected when a real provider is chosen for the first time.
pub const DEFAULT_FLAGSHIP_GROUP: ModelProviderGroup = ModelProviderGroup::Antigravity;

/// Substrings that identify pulled Ollama models capable of viewing desktop screenshots.
/// Kept in parity with Freefall `ModelChoice.visionHints`.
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

/// Provider sections displayed in the inline T3-style model popover.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelProviderGroup {
    Antigravity,
    ChatGpt,
    ClaudeCode,
    OpenAiRealtime,
    GeminiLive,
    LocalAi,
    Demo,
}

impl ModelProviderGroup {
    /// Canonical display order for the 6 real provider groups inside the popover.
    pub const PICKER_GROUPS: &'static [Self] = &[
        Self::Antigravity,
        Self::ChatGpt,
        Self::ClaudeCode,
        Self::OpenAiRealtime,
        Self::GeminiLive,
        Self::LocalAi,
    ];

    /// Full readable provider name shown in section headers and badges (never abbreviated).
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Antigravity => "Antigravity",
            Self::ChatGpt => "ChatGPT",
            Self::ClaudeCode => "Claude Code",
            Self::OpenAiRealtime => "OpenAI Realtime",
            Self::GeminiLive => "Gemini Live",
            Self::LocalAi => "Local AI",
            Self::Demo => "Demo Mode",
        }
    }

    /// Plain-English description of how this provider connects.
    pub const fn subtitle(self) -> &'static str {
        match self {
            Self::Antigravity => "Google Antigravity account",
            Self::ChatGpt => "ChatGPT plan via Codex",
            Self::ClaudeCode => "Anthropic Claude Code account",
            Self::OpenAiRealtime => "Live voice and screen duplex",
            Self::GeminiLive => "Multimodal live voice and vision",
            Self::LocalAi => "Private on-device vision models",
            Self::Demo => "Scripted dry run without clicking or typing",
        }
    }

    /// Underlying `skystrike-providers` route backing this provider group.
    pub const fn provider_route(self) -> Option<ProviderRoute> {
        match self {
            Self::Antigravity => Some(ProviderRoute::AntigravityCli),
            Self::ChatGpt => Some(ProviderRoute::ChatGptCodex),
            Self::ClaudeCode => Some(ProviderRoute::ClaudeCode),
            Self::OpenAiRealtime => Some(ProviderRoute::OpenAi),
            Self::GeminiLive => Some(ProviderRoute::Google),
            Self::LocalAi => Some(ProviderRoute::Ollama),
            Self::Demo => None,
        }
    }

    /// Wire vendor prefix matching `BrainLaunch.spec` (`<vendor>:<model>`).
    pub const fn vendor_prefix(self) -> &'static str {
        match self {
            Self::Antigravity => "antigravity",
            Self::ChatGpt => "chatgpt",
            Self::ClaudeCode => "claude_code",
            Self::OpenAiRealtime => "openai-realtime",
            Self::GeminiLive => "gemini-live",
            Self::LocalAi => "ollama",
            Self::Demo => "fake",
        }
    }

    /// Default canonical model identifier for this provider group.
    pub const fn default_model_id(self) -> &'static str {
        match self {
            Self::Antigravity => "gemini-4-neon",
            Self::ChatGpt => "gpt-6.3-astra",
            Self::ClaudeCode => "claude-opus-5-6",
            Self::OpenAiRealtime => "openai-realtime",
            Self::GeminiLive => "gemini-live",
            Self::LocalAi => DEFAULT_LOCAL_VISION_MODEL,
            Self::Demo => "demo",
        }
    }

    /// True only for the scripted Demo dry-run mode.
    pub const fn is_scripted(self) -> bool {
        matches!(self, Self::Demo)
    }

    /// True for full-duplex live voice/vision providers.
    pub const fn is_live_voice(self) -> bool {
        matches!(self, Self::OpenAiRealtime | Self::GeminiLive)
    }

    /// True when inference stays completely on the local computer.
    pub const fn is_local(self) -> bool {
        matches!(self, Self::LocalAi)
    }

    /// True when models in this group accept reasoning effort controls.
    pub const fn supports_reasoning_effort(self) -> bool {
        matches!(self, Self::Antigravity | Self::ChatGpt | Self::ClaudeCode)
    }

    /// Maps a vendor prefix or human provider label back to a `ModelProviderGroup`.
    pub fn from_vendor_or_name(raw: &str) -> Option<Self> {
        const ALIASES: &[(&str, ModelProviderGroup)] = &[
            ("antigravity", ModelProviderGroup::Antigravity),
            ("gemini_cli", ModelProviderGroup::Antigravity),
            ("gemini-cli", ModelProviderGroup::Antigravity),
            ("chatgpt", ModelProviderGroup::ChatGpt),
            ("chatgpt plan", ModelProviderGroup::ChatGpt),
            ("codex", ModelProviderGroup::ChatGpt),
            ("claude", ModelProviderGroup::ClaudeCode),
            ("claude_code", ModelProviderGroup::ClaudeCode),
            ("claude-code", ModelProviderGroup::ClaudeCode),
            ("claude code", ModelProviderGroup::ClaudeCode),
            ("openai-realtime", ModelProviderGroup::OpenAiRealtime),
            ("openai realtime", ModelProviderGroup::OpenAiRealtime),
            ("realtime", ModelProviderGroup::OpenAiRealtime),
            ("gemini-live", ModelProviderGroup::GeminiLive),
            ("gemini live", ModelProviderGroup::GeminiLive),
            ("gemini-duplex", ModelProviderGroup::GeminiLive),
            ("local", ModelProviderGroup::LocalAi),
            ("local ai", ModelProviderGroup::LocalAi),
            ("ollama", ModelProviderGroup::LocalAi),
            ("lmstudio", ModelProviderGroup::LocalAi),
            ("lm studio", ModelProviderGroup::LocalAi),
            ("demo", ModelProviderGroup::Demo),
            ("demo mode", ModelProviderGroup::Demo),
            ("fake", ModelProviderGroup::Demo),
        ];
        let trimmed = raw.trim();
        ALIASES
            .iter()
            .find_map(|&(alias, group)| trimmed.eq_ignore_ascii_case(alias).then_some(group))
    }
}

/// Sign-in / credential readiness state for each provider group.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderSignInStatus {
    /// Active signed-in subscription or local runtime ready for immediate use.
    SignedIn,
    /// Saved API key verified/available for immediate use.
    ApiKeyReady,
    /// Background CLI / credential probe is in progress.
    Checking,
    /// Provider is available but requires signing in or saving an API key.
    #[default]
    NotSignedIn,
    /// Backing CLI or local model runtime is not installed on this machine.
    Unavailable,
}

impl ProviderSignInStatus {
    /// True when the provider can execute real desktop plans right now.
    pub const fn is_ready(self) -> bool {
        matches!(self, Self::SignedIn | Self::ApiKeyReady)
    }

    /// True when the UI should display the glowing green signed-in dot.
    pub const fn shows_green_dot(self) -> bool {
        self.is_ready()
    }

    /// Full readable status label (zero cryptic abbreviations).
    pub const fn status_label(self, group: ModelProviderGroup) -> &'static str {
        match self {
            Self::SignedIn => {
                if group.is_local() {
                    "Local ready"
                } else {
                    "Signed in"
                }
            }
            Self::ApiKeyReady => "API key ready",
            Self::Checking => "Checking status",
            Self::NotSignedIn => {
                if group.is_local() {
                    "Model not pulled"
                } else {
                    "Not signed in"
                }
            }
            Self::Unavailable => {
                if group.is_local() {
                    "Ollama not found"
                } else {
                    "Not installed"
                }
            }
        }
    }
}

/// A single selectable model entry in the picker catalog.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelEntry {
    /// Canonical wire/API identifier (for example `"gemini-4-neon"`).
    pub id: String,
    /// Full readable human name (zero cryptic abbreviations).
    pub display_name: String,
    /// Owning provider group.
    pub group: ModelProviderGroup,
    /// Concise plain-English capability summary.
    pub description: String,
    /// Optional full-word capability tag (`"Live Voice"`, `"On-Device"`, etc.).
    pub badge: Option<String>,
    /// Whether reasoning effort pills apply to this model.
    pub supports_reasoning_effort: bool,
    /// True when dynamically discovered from local Ollama / LM Studio storage.
    pub is_dynamic_local: bool,
}

impl ModelEntry {
    /// Formats `<vendor>:<model_id>` matching Freefall's `BrainLaunch.spec`.
    pub fn spec(&self) -> String {
        format!("{}:{}", self.group.vendor_prefix(), self.id)
    }

    /// Case-insensitive substring match against display name, provider name, id, and description.
    pub fn matches_query(&self, query: &str) -> bool {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return true;
        }
        contains_ascii_ignore_case(&self.display_name, trimmed)
            || contains_ascii_ignore_case(self.group.display_name(), trimmed)
            || contains_ascii_ignore_case(&self.description, trimmed)
            || contains_ascii_ignore_case(&self.id, trimmed)
            || self
                .badge
                .as_deref()
                .is_some_and(|b| contains_ascii_ignore_case(b, trimmed))
    }
}

/// One-click upgrade / readiness callout shown when the current selection cannot do real work
/// (Demo mode or an unauthenticated provider). Clean-room port of `ModelChoice.Offer`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelOffer {
    /// Ready provider group to switch to immediately, or `None` when none are ready yet.
    pub target_group: Option<ModelProviderGroup>,
    /// Target model identifier paired with `target_group`.
    pub target_model_id: Option<String>,
    /// Primary 1-click button label.
    pub title: String,
    /// One plain-English explanation shown above the button.
    pub note: String,
}

/// Vertical popover placement relative to the inline model pill.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PopoverAnchor {
    /// Opens upward above a bottom composer pill (T3 Code default); auto-flips if near top edge.
    #[default]
    Above,
    /// Opens downward below a top toolbar pill; auto-flips if near bottom edge.
    Below,
}

/// Visual and layout configuration for [`show_model_picker`].
#[derive(Debug, Clone, PartialEq)]
pub struct ModelPickerConfig {
    pub anchor: PopoverAnchor,
    /// When `true`, renders an inline Reasoning Effort pill beside the model pill whenever the
    /// active model supports reasoning effort.
    pub show_inline_effort_pill: bool,
    /// Maximum width of the inline model pill in logical points.
    pub max_pill_width: f32,
    /// Width of the floating glass popover in logical points.
    pub popover_width: f32,
    /// Maximum height of the floating glass popover in logical points.
    pub popover_max_height: f32,
    /// Show the quick-filter search bar at the top of the popover.
    pub show_search: bool,
}

impl Default for ModelPickerConfig {
    fn default() -> Self {
        Self {
            anchor: PopoverAnchor::Above,
            show_inline_effort_pill: true,
            max_pill_width: 296.0,
            popover_width: 376.0,
            popover_max_height: 492.0,
            show_search: true,
        }
    }
}

/// Actionable events emitted by [`show_model_picker`] on user interaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelPickerEvent {
    /// User clicked a model row in the popover (or accepted a readiness offer).
    ModelSelected {
        group: ModelProviderGroup,
        model_id: String,
        display_name: String,
        route: Option<ProviderRoute>,
        reasoning_effort: ReasoningEffort,
    },
    /// User clicked a Reasoning Effort pill (`Low`, `Medium`, or `High`).
    ReasoningEffortChanged(ReasoningEffort),
    /// User clicked the 1-click readiness offer button to switch to a working provider.
    OfferAccepted {
        group: ModelProviderGroup,
        model_id: String,
    },
    /// User clicked `"Pick a real model"` or `"Configure"` when no provider is signed in yet.
    ConfigureModelsRequested(Option<ModelProviderGroup>),
    /// User clicked the inline `"Sign in"` action on an unauthenticated provider group header.
    SignInRequested(ModelProviderGroup),
}

/// Return value from [`show_model_picker`].
pub struct ModelPickerResponse {
    pub pill_response: egui::Response,
    pub events: Vec<ModelPickerEvent>,
    pub is_open: bool,
}

/// Full readable label for a [`ReasoningEffort`] level (never `"Med"` or `"Lo"`).
pub const fn effort_full_label(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::Low => "Low",
        ReasoningEffort::Medium => "Medium",
        ReasoningEffort::High => "High",
    }
}

/// Cycles reasoning effort cleanly (`Low` -> `Medium` -> `High` -> `Low`) for 1-click inline pill use.
pub const fn next_reasoning_effort(effort: ReasoningEffort) -> ReasoningEffort {
    match effort {
        ReasoningEffort::Low => ReasoningEffort::Medium,
        ReasoningEffort::Medium => ReasoningEffort::High,
        ReasoningEffort::High => ReasoningEffort::Low,
    }
}

#[derive(Clone, Copy)]
struct BuiltinModelSpec {
    id: &'static str,
    display_name: &'static str,
    group: ModelProviderGroup,
    description: &'static str,
    badge: Option<&'static str>,
    supports_reasoning_effort: bool,
}

impl BuiltinModelSpec {
    fn to_entry(self) -> ModelEntry {
        ModelEntry {
            id: self.id.to_owned(),
            display_name: self.display_name.to_owned(),
            group: self.group,
            description: self.description.to_owned(),
            badge: self.badge.map(ToOwned::to_owned),
            supports_reasoning_effort: self.supports_reasoning_effort,
            is_dynamic_local: false,
        }
    }
}

const BUILTIN_MODELS: &[BuiltinModelSpec] = &[
    // Antigravity
    BuiltinModelSpec {
        id: "gemini-4-neon",
        display_name: "Gemini 4 Neon",
        group: ModelProviderGroup::Antigravity,
        description: "Fast flagship intelligence for desktop control",
        badge: None,
        supports_reasoning_effort: true,
    },
    BuiltinModelSpec {
        id: "gemini-4-carbon",
        display_name: "Gemini 4 Carbon",
        group: ModelProviderGroup::Antigravity,
        description: "Deep multi-step reasoning and precision planning",
        badge: None,
        supports_reasoning_effort: true,
    },
    BuiltinModelSpec {
        id: "gemini-4-hydrogen",
        display_name: "Gemini 4 Hydrogen",
        group: ModelProviderGroup::Antigravity,
        description: "Lightweight low-latency everyday speed",
        badge: None,
        supports_reasoning_effort: true,
    },
    // ChatGPT
    BuiltinModelSpec {
        id: "gpt-6.3-astra",
        display_name: "GPT-6.3-Astra",
        group: ModelProviderGroup::ChatGpt,
        description: "Flagship agentic vision and reasoning model",
        badge: None,
        supports_reasoning_effort: true,
    },
    BuiltinModelSpec {
        id: "gpt-6.3-sol",
        display_name: "GPT-6.3-Sol",
        group: ModelProviderGroup::ChatGpt,
        description: "Balanced speed and accuracy for daily workflows",
        badge: None,
        supports_reasoning_effort: true,
    },
    BuiltinModelSpec {
        id: "gpt-6.3-terra",
        display_name: "GPT-6.3-Terra",
        group: ModelProviderGroup::ChatGpt,
        description: "Compact responsive planner for quick actions",
        badge: None,
        supports_reasoning_effort: true,
    },
    // Claude Code
    BuiltinModelSpec {
        id: "claude-opus-5-6",
        display_name: "Claude Opus 5.6",
        group: ModelProviderGroup::ClaudeCode,
        description: "Maximum-depth reasoning for complex tasks",
        badge: None,
        supports_reasoning_effort: true,
    },
    BuiltinModelSpec {
        id: "claude-sonnet-5-6",
        display_name: "Claude Sonnet 5.6",
        group: ModelProviderGroup::ClaudeCode,
        description: "Fast high-precision coding and interface control",
        badge: None,
        supports_reasoning_effort: true,
    },
    // OpenAI Realtime
    BuiltinModelSpec {
        id: "openai-realtime",
        display_name: "OpenAI Realtime",
        group: ModelProviderGroup::OpenAiRealtime,
        description: "Full-duplex live voice and screen conversation",
        badge: Some("Live Voice"),
        supports_reasoning_effort: false,
    },
    // Gemini Live
    BuiltinModelSpec {
        id: "gemini-live",
        display_name: "Gemini Live",
        group: ModelProviderGroup::GeminiLive,
        description: "Real-time multimodal live voice and screen vision",
        badge: Some("Live Voice"),
        supports_reasoning_effort: false,
    },
    // Local AI
    BuiltinModelSpec {
        id: DEFAULT_LOCAL_VISION_MODEL,
        display_name: "Qwen3 Vision Local",
        group: ModelProviderGroup::LocalAi,
        description: "Private on-device vision via local Ollama",
        badge: Some("On-Device"),
        supports_reasoning_effort: false,
    },
];

fn contains_ascii_ignore_case(haystack: &str, needle: &str) -> bool {
    let needle = needle.as_bytes();
    if needle.is_empty() {
        return true;
    }
    let haystack = haystack.as_bytes();
    if needle.len() > haystack.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|window| window.eq_ignore_ascii_case(needle))
}

fn is_vision_model_name(name: &str) -> bool {
    VISION_HINTS
        .iter()
        .any(|hint| contains_ascii_ignore_case(name, hint))
}

fn has_local_vision_model(pulled: &[String]) -> bool {
    pulled.iter().any(|raw| {
        let name = raw.trim();
        !name.is_empty() && (name == DEFAULT_LOCAL_VISION_MODEL || is_vision_model_name(name))
    })
}

/// Canonical built-in model catalog with full readable names across all 6 provider groups.
pub fn builtin_model_catalog() -> Vec<ModelEntry> {
    let mut entries = Vec::with_capacity(BUILTIN_MODELS.len());
    for &spec in BUILTIN_MODELS {
        entries.push(spec.to_entry());
    }
    entries
}

/// Picks a pulled local Ollama vision model: prefers [`DEFAULT_LOCAL_VISION_MODEL`] when pulled,
/// otherwise the first pulled model matching [`VISION_HINTS`].
/// Clean-room port of `ModelChoice.visionModel`.
pub fn select_local_vision_model(pulled: &[String]) -> Option<String> {
    let mut first_hint: Option<&str> = None;
    for raw in pulled {
        let name = raw.trim();
        if name.is_empty() {
            continue;
        }
        if name == DEFAULT_LOCAL_VISION_MODEL {
            return Some(DEFAULT_LOCAL_VISION_MODEL.to_owned());
        }
        if first_hint.is_none() && is_vision_model_name(name) {
            first_hint = Some(name);
        }
    }
    first_hint.map(ToOwned::to_owned)
}

/// Formats a pulled local Ollama tag into a crisp, full readable display name.
pub fn humanize_local_model_name(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case(DEFAULT_LOCAL_VISION_MODEL) {
        return "Qwen3 Vision Local".to_owned();
    }
    let (base_raw, tag_raw) = trimmed
        .split_once(':')
        .map_or((trimmed, None), |(base, tag)| (base, Some(tag)));
    let leaf = base_raw.rsplit('/').next().unwrap_or(base_raw);
    let mut result = String::with_capacity(trimmed.len() + 16);
    for token in leaf.split(['-', '_']).filter(|part| !part.is_empty()) {
        if !result.is_empty() {
            result.push(' ');
        }
        if token.eq_ignore_ascii_case("vl") || token.eq_ignore_ascii_case("v") {
            result.push_str("Vision");
        } else if token.eq_ignore_ascii_case("ai") {
            result.push_str("AI");
        } else if token.eq_ignore_ascii_case("minicpm") {
            result.push_str("MiniCPM");
        } else {
            let mut chars = token.chars();
            if let Some(first) = chars.next() {
                for upper in first.to_uppercase() {
                    result.push(upper);
                }
                result.push_str(chars.as_str());
            }
        }
    }
    if result.is_empty() {
        result.push_str(trimmed);
    }
    if !contains_ascii_ignore_case(&result, "local") {
        result.push_str(" Local");
    }
    if let Some(tag) = tag_raw.map(str::trim).filter(|t| !t.is_empty()) {
        let clean_tag = tag.split('-').next().unwrap_or(tag);
        if !clean_tag.is_empty() && !clean_tag.eq_ignore_ascii_case("latest") {
            result.push_str(" (");
            for ch in clean_tag.chars() {
                result.push(ch.to_ascii_uppercase());
            }
            result.push(')');
        }
    }
    result
}

/// Chooses the best working model for a new session based on live sign-in status and pulled
/// local Ollama vision models. Clean-room port of `ModelChoice.firstWorking`.
///
/// Priority order:
/// 1. Signed-in subscription providers (`Antigravity` -> `ChatGPT` -> `Claude Code`)
/// 2. Ready live/keyed cloud providers (`OpenAI Realtime` -> `Gemini Live`)
/// 3. Local AI with a pulled vision model (or explicit ready status)
/// 4. Demo Mode (scripted dry run)
pub fn first_working_model(
    statuses: &BTreeMap<ModelProviderGroup, ProviderSignInStatus>,
    pulled_local_models: &[String],
) -> (ModelProviderGroup, String) {
    let cloud_priority = [
        ModelProviderGroup::Antigravity,
        ModelProviderGroup::ChatGpt,
        ModelProviderGroup::ClaudeCode,
        ModelProviderGroup::OpenAiRealtime,
        ModelProviderGroup::GeminiLive,
    ];
    for group in cloud_priority {
        if statuses.get(&group).copied().unwrap_or_default().is_ready() {
            return (group, group.default_model_id().to_owned());
        }
    }
    if let Some(vision_model) = select_local_vision_model(pulled_local_models) {
        return (ModelProviderGroup::LocalAi, vision_model);
    }
    if statuses
        .get(&ModelProviderGroup::LocalAi)
        .copied()
        .unwrap_or_default()
        .is_ready()
    {
        return (
            ModelProviderGroup::LocalAi,
            DEFAULT_LOCAL_VISION_MODEL.to_owned(),
        );
    }
    (
        ModelProviderGroup::Demo,
        ModelProviderGroup::Demo.default_model_id().to_owned(),
    )
}

/// Returns `true` when the active provider cannot execute real work yet (Demo mode or not ready).
/// Clean-room port of `ModelChoice.needsRealModel`.
pub fn needs_real_model(
    selected_group: ModelProviderGroup,
    statuses: &BTreeMap<ModelProviderGroup, ProviderSignInStatus>,
    pulled_local_models: &[String],
) -> bool {
    if selected_group.is_scripted() {
        return true;
    }
    if selected_group.is_local() {
        let status_ready = statuses
            .get(&ModelProviderGroup::LocalAi)
            .copied()
            .unwrap_or_default()
            .is_ready();
        return !status_ready && !has_local_vision_model(pulled_local_models);
    }
    !statuses
        .get(&selected_group)
        .copied()
        .unwrap_or_default()
        .is_ready()
}

/// Computes the 1-click upgrade offer when the current selection cannot do real work, or `None`
/// when the active model is ready. Clean-room port of `ModelChoice.offer`.
pub fn compute_readiness_offer(
    selected_group: ModelProviderGroup,
    statuses: &BTreeMap<ModelProviderGroup, ProviderSignInStatus>,
    pulled_local_models: &[String],
) -> Option<ModelOffer> {
    if !needs_real_model(selected_group, statuses, pulled_local_models) {
        return None;
    }

    let why = if selected_group.is_scripted() {
        DEMO_NOTICE.to_owned()
    } else if selected_group.is_local() {
        "Local AI needs a pulled Ollama vision model before it can work.".to_owned()
    } else {
        format!(
            "{} is not signed in yet, so it cannot run actions.",
            selected_group.display_name()
        )
    };

    let (best_group, best_model) = first_working_model(statuses, pulled_local_models);
    if !best_group.is_scripted() {
        let detail = match best_group {
            ModelProviderGroup::Antigravity => {
                "You are signed in to Antigravity, so SkyStrike can switch immediately with no API key."
            }
            ModelProviderGroup::ChatGpt => {
                "You are signed in to ChatGPT in the Codex CLI, so SkyStrike can use your plan with no API key."
            }
            ModelProviderGroup::ClaudeCode => {
                "You are signed in to Claude Code, so SkyStrike can switch immediately."
            }
            ModelProviderGroup::LocalAi => {
                "A local vision model is already pulled in Ollama and ready on this machine."
            }
            _ => "This provider is already ready to use.",
        };
        return Some(ModelOffer {
            target_group: Some(best_group),
            target_model_id: Some(best_model),
            title: format!("Use {}", best_group.display_name()),
            note: format!("{why} {detail}"),
        });
    }

    let suffix = if selected_group.is_scripted() {
        ""
    } else {
        " Sign in to an account or pick another ready model."
    };
    Some(ModelOffer {
        target_group: None,
        target_model_id: None,
        title: "Pick a real model".to_owned(),
        note: format!("{why}{suffix}"),
    })
}

/// Saving a key or signing in while on Demo mode immediately leaves Demo for that provider.
/// Any non-Demo user selection is preserved. Clean-room port of `ModelChoice.providerAfterSavingKey`.
pub const fn provider_after_saving_key(
    current: ModelProviderGroup,
    newly_ready: ModelProviderGroup,
) -> Option<ModelProviderGroup> {
    if current.is_scripted() && !newly_ready.is_scripted() {
        Some(newly_ready)
    } else {
        None
    }
}

/// Turning off the ChatGPT plan restores the prior real provider, never falling back to Demo.
/// Clean-room port of `ModelChoice.providerAfterChatGPTOff`.
pub const fn provider_after_chatgpt_off(
    previous: Option<ModelProviderGroup>,
) -> ModelProviderGroup {
    match previous {
        Some(prev) if !prev.is_scripted() && !matches!(prev, ModelProviderGroup::ChatGpt) => prev,
        _ => DEFAULT_FLAGSHIP_GROUP,
    }
}

/// Stateful controller for the inline T3-style Model Pill & Popover.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelPickerState {
    pub selected_group: ModelProviderGroup,
    pub selected_model_id: String,
    pub reasoning_effort: ReasoningEffort,
    pub provider_statuses: BTreeMap<ModelProviderGroup, ProviderSignInStatus>,
    pub pulled_local_models: Vec<String>,
    pub previous_real_selection: Option<(ModelProviderGroup, String)>,
    #[serde(skip)]
    pub open: bool,
    #[serde(skip)]
    pub search_query: String,
    #[serde(skip)]
    anchor_rect: Option<Rect>,
    #[serde(skip)]
    popover_rect: Option<Rect>,
}

impl Default for ModelPickerState {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelPickerState {
    /// Creates a new picker state defaulting to Antigravity `Gemini 4 Neon` at `Medium` effort.
    pub fn new() -> Self {
        let mut provider_statuses = BTreeMap::new();
        for &group in ModelProviderGroup::PICKER_GROUPS {
            provider_statuses.insert(group, ProviderSignInStatus::NotSignedIn);
        }
        Self {
            selected_group: DEFAULT_FLAGSHIP_GROUP,
            selected_model_id: DEFAULT_FLAGSHIP_GROUP.default_model_id().to_owned(),
            reasoning_effort: ReasoningEffort::Medium,
            provider_statuses,
            pulled_local_models: Vec::new(),
            previous_real_selection: None,
            open: false,
            search_query: String::new(),
            anchor_rect: None,
            popover_rect: None,
        }
    }

    /// Updates sign-in readiness for a provider group.
    pub fn set_provider_status(&mut self, group: ModelProviderGroup, status: ProviderSignInStatus) {
        self.provider_statuses.insert(group, status);
    }

    /// Returns the sign-in readiness status for `group`.
    pub fn provider_status(&self, group: ModelProviderGroup) -> ProviderSignInStatus {
        if group.is_local() && has_local_vision_model(&self.pulled_local_models) {
            return ProviderSignInStatus::SignedIn;
        }
        self.provider_statuses
            .get(&group)
            .copied()
            .unwrap_or(ProviderSignInStatus::NotSignedIn)
    }

    /// Returns `true` if `group` shows a green signed-in dot and can execute immediately.
    pub fn is_group_ready(&self, group: ModelProviderGroup) -> bool {
        self.provider_status(group).is_ready()
    }

    /// Updates the list of pulled local Ollama vision models shown under **Local AI**.
    pub fn set_pulled_local_models(&mut self, models: Vec<String>) {
        self.pulled_local_models = models;
        if has_local_vision_model(&self.pulled_local_models) {
            self.provider_statuses
                .insert(ModelProviderGroup::LocalAi, ProviderSignInStatus::SignedIn);
        }
    }

    /// Returns the full catalog combining built-in models with any extra pulled local vision models.
    pub fn catalog(&self) -> Vec<ModelEntry> {
        let mut entries = builtin_model_catalog();
        for raw in &self.pulled_local_models {
            let trimmed = raw.trim();
            if trimmed.is_empty() || !is_vision_model_name(trimmed) {
                continue;
            }
            let already_listed = entries.iter().any(|entry| {
                entry.group == ModelProviderGroup::LocalAi && entry.id.eq_ignore_ascii_case(trimmed)
            });
            if !already_listed {
                entries.push(ModelEntry {
                    id: trimmed.to_owned(),
                    display_name: humanize_local_model_name(trimmed),
                    group: ModelProviderGroup::LocalAi,
                    description: "Discovered local Ollama vision model".into(),
                    badge: Some("On-Device".into()),
                    supports_reasoning_effort: false,
                    is_dynamic_local: true,
                });
            }
        }
        entries
    }

    /// Resolves the currently active [`ModelEntry`], falling back cleanly to a readable synthetic
    /// entry for custom local models or Demo mode.
    pub fn selected_entry(&self) -> ModelEntry {
        if self.selected_group == ModelProviderGroup::Demo {
            return ModelEntry {
                id: "demo".into(),
                display_name: "Demo Mode".into(),
                group: ModelProviderGroup::Demo,
                description: "Scripted dry run (never clicks or types)".into(),
                badge: Some("Dry Run".into()),
                supports_reasoning_effort: false,
                is_dynamic_local: false,
            };
        }
        if let Some(&spec) = BUILTIN_MODELS.iter().find(|spec| {
            spec.group == self.selected_group
                && spec.id.eq_ignore_ascii_case(&self.selected_model_id)
        }) {
            return spec.to_entry();
        }
        if self.selected_group == ModelProviderGroup::LocalAi {
            for raw in &self.pulled_local_models {
                let trimmed = raw.trim();
                if trimmed.is_empty() || !is_vision_model_name(trimmed) {
                    continue;
                }
                if trimmed.eq_ignore_ascii_case(&self.selected_model_id) {
                    return ModelEntry {
                        id: trimmed.to_owned(),
                        display_name: humanize_local_model_name(trimmed),
                        group: ModelProviderGroup::LocalAi,
                        description: "Discovered local Ollama vision model".into(),
                        badge: Some("On-Device".into()),
                        supports_reasoning_effort: false,
                        is_dynamic_local: true,
                    };
                }
            }
        }
        ModelEntry {
            id: self.selected_model_id.clone(),
            display_name: if self.selected_group.is_local() {
                humanize_local_model_name(&self.selected_model_id)
            } else {
                self.selected_group.display_name().to_owned()
            },
            group: self.selected_group,
            description: self.selected_group.subtitle().to_owned(),
            badge: None,
            supports_reasoning_effort: self.selected_group.supports_reasoning_effort(),
            is_dynamic_local: self.selected_group.is_local(),
        }
    }

    /// True when the active model supports reasoning effort controls.
    pub fn selected_supports_effort(&self) -> bool {
        if self.selected_group == ModelProviderGroup::Demo {
            return false;
        }
        if let Some(&spec) = BUILTIN_MODELS.iter().find(|spec| {
            spec.group == self.selected_group
                && spec.id.eq_ignore_ascii_case(&self.selected_model_id)
        }) {
            return spec.supports_reasoning_effort;
        }
        self.selected_group.supports_reasoning_effort()
    }

    /// Selects a provider group and model ID, preserving the previous real selection when switching
    /// to ChatGPT so disabling ChatGPT later can restore it.
    pub fn select_model(&mut self, group: ModelProviderGroup, model_id: impl Into<String>) {
        let next_id = model_id.into();
        if !self.selected_group.is_scripted()
            && self.selected_group != ModelProviderGroup::ChatGpt
            && group == ModelProviderGroup::ChatGpt
        {
            self.previous_real_selection =
                Some((self.selected_group, self.selected_model_id.clone()));
        }
        self.selected_group = group;
        self.selected_model_id = next_id;
    }

    /// Updates reasoning effort level.
    pub fn select_effort(&mut self, effort: ReasoningEffort) {
        self.reasoning_effort = effort;
    }

    /// True when the current selection is Demo or unauthenticated.
    pub fn needs_real_model(&self) -> bool {
        needs_real_model(
            self.selected_group,
            &self.provider_statuses,
            &self.pulled_local_models,
        )
    }

    /// Returns a 1-click upgrade offer when the active model cannot do real work yet.
    pub fn readiness_offer(&self) -> Option<ModelOffer> {
        compute_readiness_offer(
            self.selected_group,
            &self.provider_statuses,
            &self.pulled_local_models,
        )
    }

    /// Accepts the active [`ModelOffer`] when a ready target provider exists and returns the
    /// corresponding selection event.
    pub fn accept_offer(&mut self) -> Option<ModelPickerEvent> {
        let offer = self.readiness_offer()?;
        let group = offer.target_group?;
        let model_id = offer
            .target_model_id
            .unwrap_or_else(|| group.default_model_id().to_owned());
        self.select_model(group, model_id.clone());
        self.close();
        Some(ModelPickerEvent::OfferAccepted { group, model_id })
    }

    /// Applies [`first_working_model`] and returns the chosen `(group, model_id)`.
    pub fn apply_first_working_model(&mut self) -> (ModelProviderGroup, String) {
        let (group, model_id) =
            first_working_model(&self.provider_statuses, &self.pulled_local_models);
        self.select_model(group, model_id.clone());
        (group, model_id)
    }

    /// Called when a provider becomes signed in or gets an API key; automatically leaves Demo mode.
    pub fn on_provider_became_ready(&mut self, group: ModelProviderGroup) -> bool {
        self.set_provider_status(group, ProviderSignInStatus::SignedIn);
        if let Some(next_group) = provider_after_saving_key(self.selected_group, group) {
            let model_id = if next_group.is_local() {
                select_local_vision_model(&self.pulled_local_models)
                    .unwrap_or_else(|| DEFAULT_LOCAL_VISION_MODEL.to_owned())
            } else {
                next_group.default_model_id().to_owned()
            };
            self.select_model(next_group, model_id);
            return true;
        }
        false
    }

    /// Restores the prior real provider when ChatGPT plan mode is turned off (never returning to Demo).
    pub fn on_chatgpt_disabled(&mut self) {
        let prev_group = self.previous_real_selection.as_ref().map(|(g, _)| *g);
        let restored = provider_after_chatgpt_off(prev_group);
        let restored_model = match &self.previous_real_selection {
            Some((g, id)) if *g == restored => id.clone(),
            _ => restored.default_model_id().to_owned(),
        };
        self.select_model(restored, restored_model);
    }

    /// Toggles the popover open/closed and clears stale search text when closing.
    pub fn toggle(&mut self) {
        self.open = !self.open;
        if !self.open {
            self.search_query.clear();
        }
    }

    /// Closes the popover and clears search text.
    pub fn close(&mut self) {
        self.open = false;
        self.search_query.clear();
    }

    /// Returns groups and models filtered by `self.search_query` in canonical display order.
    pub fn filtered_groups(&self) -> Vec<(ModelProviderGroup, Vec<ModelEntry>)> {
        let mut buckets: [Vec<ModelEntry>; ModelProviderGroup::PICKER_GROUPS.len()] =
            std::array::from_fn(|_| Vec::new());
        for entry in self.catalog() {
            if let Some(idx) = ModelProviderGroup::PICKER_GROUPS
                .iter()
                .position(|&g| g == entry.group)
                && entry.matches_query(&self.search_query)
            {
                buckets[idx].push(entry);
            }
        }
        let mut out = Vec::with_capacity(ModelProviderGroup::PICKER_GROUPS.len());
        for (&group, matches) in ModelProviderGroup::PICKER_GROUPS.iter().zip(buckets) {
            if !matches.is_empty() {
                out.push((group, matches));
            }
        }
        out
    }

    fn pill_label_cow(&self) -> Cow<'static, str> {
        if self.selected_group == ModelProviderGroup::Demo {
            return Cow::Borrowed("Demo Mode");
        }
        if let Some(&spec) = BUILTIN_MODELS.iter().find(|spec| {
            spec.group == self.selected_group
                && spec.id.eq_ignore_ascii_case(&self.selected_model_id)
        }) {
            return Cow::Borrowed(spec.display_name);
        }
        if self.selected_group == ModelProviderGroup::LocalAi {
            for raw in &self.pulled_local_models {
                let trimmed = raw.trim();
                if !trimmed.is_empty()
                    && is_vision_model_name(trimmed)
                    && trimmed.eq_ignore_ascii_case(&self.selected_model_id)
                {
                    return Cow::Owned(humanize_local_model_name(trimmed));
                }
            }
            return Cow::Owned(humanize_local_model_name(&self.selected_model_id));
        }
        Cow::Borrowed(self.selected_group.display_name())
    }

    /// Builds the full readable label shown inside the inline trigger pill.
    pub fn pill_label(&self) -> String {
        self.pill_label_cow().into_owned()
    }
}

/// PWDS 2026 Dark-Studio translucent obsidian glass tokens (plus Light theme parity).
#[derive(Debug, Clone, Copy)]
struct GlassTokens {
    popover_bg: Color32,
    surface_bg: Color32,
    surface_hover: Color32,
    selected_bg: Color32,
    border: Color32,
    hairline: Color32,
    accent: Color32,
    accent_ink: Color32,
    accent_text: Color32,
    text: Color32,
    text_secondary: Color32,
    weak_text: Color32,
    green_dot: Color32,
    green_halo: Color32,
    sky_accent: Color32,
    sky_soft: Color32,
    amber_bg: Color32,
    amber_border: Color32,
    amber_text: Color32,
    shadow: Shadow,
}

impl GlassTokens {
    fn resolve(dark: bool) -> Self {
        let p: &crate::theme::Palette = palette::for_dark(dark);
        if dark {
            Self {
                popover_bg: Color32::from_rgba_unmultiplied(0x0D, 0x10, 0x17, 246),
                surface_bg: Color32::from_rgba_unmultiplied(0x13, 0x17, 0x22, 238),
                surface_hover: Color32::from_rgba_unmultiplied(0x1C, 0x22, 0x33, 246),
                selected_bg: Color32::from_rgba_unmultiplied(0xF9, 0x73, 0x16, 36),
                border: Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 28),
                hairline: Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 18),
                accent: p.accent,
                accent_ink: p.accent_ink,
                accent_text: p.accent_text,
                text: p.text,
                text_secondary: p.text_secondary,
                weak_text: p.weak_text,
                green_dot: p.ok_dot,
                green_halo: Color32::from_rgba_unmultiplied(0x22, 0xC5, 0x5E, 68),
                sky_accent: p.sky_accent,
                sky_soft: p.sky_soft,
                amber_bg: Color32::from_rgba_unmultiplied(0xFB, 0xBF, 0x24, 24),
                amber_border: Color32::from_rgba_unmultiplied(0xFB, 0xBF, 0x24, 128),
                amber_text: p.warn_text,
                shadow: Shadow {
                    offset: [0, 10],
                    blur: 28,
                    spread: 0,
                    color: Color32::from_black_alpha(130),
                },
            }
        } else {
            Self {
                popover_bg: Color32::from_rgba_unmultiplied(0xFA, 0xFB, 0xFC, 250),
                surface_bg: Color32::from_rgba_unmultiplied(0xF1, 0xF3, 0xF7, 245),
                surface_hover: Color32::from_rgba_unmultiplied(0xE5, 0xE9, 0xF0, 250),
                selected_bg: Color32::from_rgba_unmultiplied(0xEA, 0x58, 0x0C, 26),
                border: p.border,
                hairline: Color32::from_rgba_unmultiplied(0x11, 0x18, 0x27, 22),
                accent: p.accent,
                accent_ink: p.accent_ink,
                accent_text: p.accent_text,
                text: p.text,
                text_secondary: p.text_secondary,
                weak_text: p.weak_text,
                green_dot: p.ok_dot,
                green_halo: Color32::from_rgba_unmultiplied(0x14, 0x7A, 0x38, 48),
                sky_accent: p.sky_accent,
                sky_soft: p.sky_soft,
                amber_bg: Color32::from_rgba_unmultiplied(0xD9, 0x77, 0x06, 22),
                amber_border: Color32::from_rgba_unmultiplied(0xD9, 0x77, 0x06, 120),
                amber_text: p.warn_text,
                shadow: Shadow {
                    offset: [0, 8],
                    blur: 22,
                    spread: 0,
                    color: Color32::from_black_alpha(48),
                },
            }
        }
    }
}

/// Renders the inline 1-click T3-style Model Pill, optional inline Reasoning Effort pill, and
/// floating translucent glass popover using default layout configuration.
pub fn show_model_picker_default(ui: &mut Ui, state: &mut ModelPickerState) -> ModelPickerResponse {
    show_model_picker(ui, state, &ModelPickerConfig::default())
}

/// Renders the inline 1-click T3-style Model Pill, optional adjacent Reasoning Effort quick-pill,
/// and floating PWDS 2026 Dark-Studio glass popover when open.
pub fn show_model_picker(
    ui: &mut Ui,
    state: &mut ModelPickerState,
    config: &ModelPickerConfig,
) -> ModelPickerResponse {
    let tokens = GlassTokens::resolve(ui.visuals().dark_mode);
    let mut events = Vec::new();
    let mut toggled_this_frame = false;

    let pill_response = ui
        .horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;

            let pill = render_model_pill(ui, state, &tokens, config.max_pill_width);
            state.anchor_rect = Some(pill.rect);

            if pill.clicked() {
                state.toggle();
                toggled_this_frame = true;
            }

            if config.show_inline_effort_pill
                && state.selected_supports_effort()
                && let Some(next_effort) =
                    render_inline_effort_quick_pill(ui, state.reasoning_effort, &tokens)
            {
                state.select_effort(next_effort);
                events.push(ModelPickerEvent::ReasoningEffortChanged(next_effort));
            }

            pill
        })
        .inner;

    if state.open {
        let ctx = ui.ctx().clone();
        if ctx.input(|i| i.key_pressed(Key::Escape)) {
            state.close();
        } else {
            let anchor = state.anchor_rect.unwrap_or(pill_response.rect);
            let popup_rect =
                render_model_popover(&ctx, anchor, state, config, &tokens, &mut events);
            state.popover_rect = Some(popup_rect);

            if !toggled_this_frame && state.open {
                let clicked_outside = ctx.input(|i| {
                    i.pointer.any_pressed()
                        && i.pointer
                            .interact_pos()
                            .is_some_and(|pos| !popup_rect.contains(pos) && !anchor.contains(pos))
                });
                if clicked_outside {
                    state.close();
                }
            }
        }
    } else {
        state.popover_rect = None;
    }

    ModelPickerResponse {
        pill_response,
        events,
        is_open: state.open,
    }
}

/// Renders standalone horizontal Reasoning Effort pills (`Low`, `Medium`, `High`) with Strike
/// Orange active styling. Returns `Some(new_effort)` on click.
pub fn show_effort_pills(
    ui: &mut Ui,
    effort: &mut ReasoningEffort,
    enabled: bool,
) -> Option<ReasoningEffort> {
    let tokens = GlassTokens::resolve(ui.visuals().dark_mode);
    ui.horizontal(|ui| render_effort_pill_strip(ui, effort, enabled, &tokens))
        .inner
}

fn render_model_pill(
    ui: &mut Ui,
    state: &ModelPickerState,
    tokens: &GlassTokens,
    max_width: f32,
) -> egui::Response {
    let label = state.pill_label_cow();
    let status = state.provider_status(state.selected_group);
    let font = font_semibold(13.0);
    let measured = measure_text_width(ui, &label, font.clone());
    // Leading dot (22) + label + trailing chevron (24) + horizontal breathing room.
    let width = (measured + 52.0).ceil().clamp(112.0, max_width.max(132.0));
    let height = 32.0;

    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click());
    response.widget_info(|| {
        WidgetInfo::labeled(
            WidgetType::Button,
            ui.is_enabled(),
            format!(
                "Model: {} ({})",
                label,
                status.status_label(state.selected_group)
            ),
        )
    });
    let response = response.on_hover_cursor(CursorIcon::PointingHand);

    let fill = if state.open {
        tokens.selected_bg
    } else if response.hovered() {
        tokens.surface_hover
    } else {
        tokens.surface_bg
    };
    let border = if state.open || response.has_focus() {
        Stroke::new(1.25, tokens.accent)
    } else if response.hovered() {
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(0xF9, 0x73, 0x16, 150))
    } else {
        Stroke::new(1.0, tokens.border)
    };

    let painter = ui.painter();
    painter.rect(rect, 16.0, fill, border, StrokeKind::Inside);

    // Status dot on left.
    let dot_center = Pos2::new(rect.left() + 14.0, rect.center().y);
    paint_status_dot(
        painter,
        dot_center,
        if state.selected_group.is_scripted() {
            ProviderSignInStatus::NotSignedIn
        } else {
            status
        },
        state.selected_group.is_scripted(),
        tokens,
    );

    // Full readable model name.
    let text_x = rect.left() + 26.0;
    let text_max_w = (width - 48.0).max(40.0);
    paint_singleline_label(
        ui,
        Pos2::new(text_x, rect.center().y),
        text_max_w,
        &label,
        font,
        tokens.text,
    );

    // Crisp vector chevron on right (points up when open, down when closed).
    let chevron_center = Pos2::new(rect.right() - 13.0, rect.center().y);
    paint_chevron(
        painter,
        chevron_center,
        state.open,
        if state.open {
            tokens.accent_text
        } else {
            tokens.text_secondary
        },
    );

    response
}

fn render_inline_effort_quick_pill(
    ui: &mut Ui,
    current: ReasoningEffort,
    tokens: &GlassTokens,
) -> Option<ReasoningEffort> {
    let label = match current {
        ReasoningEffort::Low => "Low Effort",
        ReasoningEffort::Medium => "Medium Effort",
        ReasoningEffort::High => "High Effort",
    };
    let font = font_semibold(12.0);
    let width = (measure_text_width(ui, label, font.clone()) + 24.0)
        .ceil()
        .max(82.0);
    let height = 32.0;

    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click());
    response.widget_info(|| {
        WidgetInfo::labeled(
            WidgetType::Button,
            ui.is_enabled(),
            format!("Reasoning effort: {}", effort_full_label(current)),
        )
    });
    let response = response
        .on_hover_cursor(CursorIcon::PointingHand)
        .on_hover_text("Click to cycle reasoning effort (Low, Medium, High)");

    let fill = if response.hovered() {
        tokens.surface_hover
    } else {
        tokens.surface_bg
    };
    let border_color = if response.hovered() || response.has_focus() {
        tokens.accent
    } else {
        tokens.border
    };
    ui.painter().rect(
        rect,
        16.0,
        fill,
        Stroke::new(1.0, border_color),
        StrokeKind::Inside,
    );
    paint_centered_label(ui, rect.center(), label, font, tokens.accent_text);

    if response.clicked() {
        Some(next_reasoning_effort(current))
    } else {
        None
    }
}

fn render_model_popover(
    ctx: &egui::Context,
    anchor: Rect,
    state: &mut ModelPickerState,
    config: &ModelPickerConfig,
    tokens: &GlassTokens,
    events: &mut Vec<ModelPickerEvent>,
) -> Rect {
    let screen = ctx.content_rect().shrink(8.0);
    let width = config.popover_width.min((screen.width() - 4.0).max(260.0));
    let max_height = config
        .popover_max_height
        .min((screen.height() - 12.0).max(220.0));

    let space_above = (anchor.top() - screen.top() - 8.0).max(0.0);
    let space_below = (screen.bottom() - anchor.bottom() - 8.0).max(0.0);

    let open_above = match config.anchor {
        PopoverAnchor::Above => space_above >= 220.0 || space_above >= space_below,
        PopoverAnchor::Below => space_below < 220.0 && space_above > space_below,
    };

    let available_vertical = if open_above { space_above } else { space_below };
    let effective_max_height = max_height.min(available_vertical.max(180.0));

    let x = anchor
        .left()
        .clamp(screen.left(), (screen.right() - width).max(screen.left()));
    let y = if open_above {
        (anchor.top() - 8.0 - effective_max_height).max(screen.top())
    } else {
        (anchor.bottom() + 8.0).min((screen.bottom() - effective_max_height).max(screen.top()))
    };

    let area = egui::Area::new(Id::new("ff-model-picker-popover"))
        .fixed_pos(Pos2::new(x, y))
        .movable(false)
        .fade_in(false)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(tokens.popover_bg)
                .stroke(Stroke::new(1.0, tokens.border))
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::same(12))
                .shadow(tokens.shadow)
                .show(ui, |ui| {
                    let inner_width = (width - 24.0).max(220.0);
                    ui.set_width(inner_width);
                    ui.set_max_height(effective_max_height);
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);

                    // Top header bar
                    render_popover_header(ui, state, tokens);

                    // Optional quick search filter
                    if config.show_search {
                        render_search_bar(ui, &mut state.search_query, tokens);
                    }

                    // Demo / unauthenticated 1-click readiness offer (from ModelChoice.swift)
                    if let Some(offer) = state.readiness_offer() {
                        render_readiness_offer_card(ui, &offer, state, tokens, events);
                    }

                    // Scrollable grouped model list
                    let list_max_height = (effective_max_height - 172.0).max(120.0);
                    let groups = state.filtered_groups();
                    ScrollArea::vertical()
                        .id_salt("ff-model-picker-scroll")
                        .max_height(list_max_height)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            if groups.is_empty() {
                                ui.add_space(12.0);
                                ui.vertical_centered(|ui| {
                                    ui.label(
                                        RichText::new("No matching models found")
                                            .font(font_semibold(13.0))
                                            .color(tokens.text_secondary),
                                    );
                                    ui.label(
                                        RichText::new(
                                            "Try searching by provider name such as Antigravity, ChatGPT, Claude Code, or Local AI.",
                                        )
                                        .font(font_body(12.0))
                                        .color(tokens.weak_text),
                                    );
                                });
                                ui.add_space(12.0);
                            } else {
                                for (idx, (group, entries)) in groups.into_iter().enumerate() {
                                    if idx > 0 {
                                        ui.add_space(6.0);
                                    }
                                    render_provider_section(
                                        ui, group, &entries, state, tokens, events,
                                    );
                                }
                            }
                        });

                    // Hairline divider before pinned Reasoning Effort footer
                    let (div_rect, _) = ui.allocate_exact_size(
                        Vec2::new(ui.available_width(), 6.0),
                        Sense::hover(),
                    );
                    ui.painter().hline(
                        div_rect.x_range(),
                        div_rect.center().y,
                        Stroke::new(1.0, tokens.hairline),
                    );

                    // Reasoning Effort pills footer
                    render_popover_effort_footer(ui, state, tokens, events);
                });
        });

    area.response.rect
}

fn render_popover_header(ui: &mut Ui, state: &mut ModelPickerState, tokens: &GlassTokens) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Select Model")
                .font(font_semibold(14.5))
                .color(tokens.text),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let close_btn = ui
                .add(
                    egui::Button::new(
                        RichText::new("Close")
                            .font(font_body(12.0))
                            .color(tokens.text_secondary),
                    )
                    .fill(Color32::TRANSPARENT)
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(8)),
                )
                .on_hover_cursor(CursorIcon::PointingHand);
            if close_btn.clicked() {
                state.close();
            }
        });
    });
}

fn render_search_bar(ui: &mut Ui, query: &mut String, tokens: &GlassTokens) {
    egui::Frame::new()
        .fill(tokens.surface_bg)
        .stroke(Stroke::new(1.0, tokens.border))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let (icon_rect, _) = ui.allocate_exact_size(Vec2::splat(14.0), Sense::hover());
                paint_search_loupe(ui.painter(), icon_rect.center(), tokens.weak_text);

                let clear_reserve = if query.is_empty() { 4.0 } else { 48.0 };
                let edit_width = (ui.available_width() - clear_reserve).max(80.0);
                ui.add(
                    TextEdit::singleline(query)
                        .frame(egui::Frame::NONE)
                        .desired_width(edit_width)
                        .hint_text(
                            RichText::new("Search models or providers...")
                                .font(font_body(12.5))
                                .color(tokens.weak_text),
                        )
                        .font(font_body(13.0)),
                );

                if !query.is_empty() {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let clear_btn = ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Clear")
                                        .font(font_body(11.5))
                                        .color(tokens.text_secondary),
                                )
                                .fill(Color32::TRANSPARENT)
                                .stroke(Stroke::NONE),
                            )
                            .on_hover_cursor(CursorIcon::PointingHand);
                        if clear_btn.clicked() {
                            query.clear();
                        }
                    });
                }
            });
        });
}

fn render_readiness_offer_card(
    ui: &mut Ui,
    offer: &ModelOffer,
    state: &mut ModelPickerState,
    tokens: &GlassTokens,
    events: &mut Vec<ModelPickerEvent>,
) {
    egui::Frame::new()
        .fill(tokens.amber_bg)
        .stroke(Stroke::new(1.0, tokens.amber_border))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.horizontal_top(|ui| {
                let (icon_rect, _) = ui.allocate_exact_size(Vec2::new(14.0, 16.0), Sense::hover());
                paint_warning_triangle(ui.painter(), icon_rect.center(), tokens.amber_text);
                ui.label(
                    RichText::new(&offer.note)
                        .font(font_body(12.0))
                        .color(tokens.text),
                );
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let cta = ui
                    .add(
                        egui::Button::new(
                            RichText::new(&offer.title)
                                .font(font_semibold(12.5))
                                .color(tokens.accent_ink),
                        )
                        .fill(tokens.accent)
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(8))
                        .min_size(Vec2::new(0.0, 28.0)),
                    )
                    .on_hover_cursor(CursorIcon::PointingHand);
                if cta.clicked() {
                    if let Some(accepted) = state.accept_offer() {
                        if let ModelPickerEvent::OfferAccepted {
                            group,
                            ref model_id,
                        } = accepted
                        {
                            let entry = state.selected_entry();
                            events.push(accepted.clone());
                            events.push(ModelPickerEvent::ModelSelected {
                                group,
                                model_id: model_id.clone(),
                                display_name: entry.display_name,
                                route: group.provider_route(),
                                reasoning_effort: state.reasoning_effort,
                            });
                        }
                    } else {
                        events.push(ModelPickerEvent::ConfigureModelsRequested(None));
                        state.close();
                    }
                }
                if offer.target_group.is_some() {
                    let other_btn = ui
                        .add(
                            egui::Button::new(
                                RichText::new("Other models")
                                    .font(font_body(12.0))
                                    .color(tokens.text_secondary),
                            )
                            .fill(Color32::TRANSPARENT)
                            .stroke(Stroke::NONE),
                        )
                        .on_hover_cursor(CursorIcon::PointingHand);
                    if other_btn.clicked() {
                        events.push(ModelPickerEvent::ConfigureModelsRequested(None));
                    }
                }
            });
        });
}

fn render_provider_section(
    ui: &mut Ui,
    group: ModelProviderGroup,
    entries: &[ModelEntry],
    state: &mut ModelPickerState,
    tokens: &GlassTokens,
    events: &mut Vec<ModelPickerEvent>,
) {
    let status = state.provider_status(group);

    // Section header row: [dot] Provider Name ......... [Status label / Sign in]
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(12.0), Sense::hover());
        paint_status_dot(ui.painter(), dot_rect.center(), status, false, tokens);

        ui.label(
            RichText::new(group.display_name())
                .font(font_semibold(12.5))
                .color(tokens.text_secondary),
        );

        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if !status.is_ready() && status != ProviderSignInStatus::Checking {
                let action_label = if group.is_local() { "Setup" } else { "Sign in" };
                let sign_in_btn = ui
                    .add(
                        egui::Button::new(
                            RichText::new(action_label)
                                .font(font_semibold(11.5))
                                .color(tokens.accent_text),
                        )
                        .fill(Color32::TRANSPARENT)
                        .stroke(Stroke::NONE)
                        .min_size(Vec2::new(0.0, 20.0)),
                    )
                    .on_hover_cursor(CursorIcon::PointingHand);
                if sign_in_btn.clicked() {
                    events.push(ModelPickerEvent::SignInRequested(group));
                }
            }

            let status_color = if status.shows_green_dot() {
                tokens.green_dot
            } else if status == ProviderSignInStatus::Checking {
                tokens.sky_accent
            } else {
                tokens.weak_text
            };
            ui.label(
                RichText::new(status.status_label(group))
                    .font(font_body(11.5))
                    .color(status_color),
            );
        });
    });

    ui.add_space(2.0);

    for entry in entries {
        let is_selected = state.selected_group == entry.group
            && state.selected_model_id.eq_ignore_ascii_case(&entry.id);
        if render_model_row(ui, entry, status, is_selected, tokens) {
            state.select_model(entry.group, entry.id.clone());
            events.push(ModelPickerEvent::ModelSelected {
                group: entry.group,
                model_id: entry.id.clone(),
                display_name: entry.display_name.clone(),
                route: entry.group.provider_route(),
                reasoning_effort: state.reasoning_effort,
            });
            state.close();
        }
    }
}

fn render_model_row(
    ui: &mut Ui,
    entry: &ModelEntry,
    status: ProviderSignInStatus,
    is_selected: bool,
    tokens: &GlassTokens,
) -> bool {
    let row_height = 46.0;
    let width = ui.available_width().max(180.0);
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, row_height), Sense::click());
    response.widget_info(|| {
        WidgetInfo::labeled(
            WidgetType::Button,
            ui.is_enabled(),
            format!("{} — {}", entry.display_name, entry.group.display_name()),
        )
    });
    let response = response.on_hover_cursor(CursorIcon::PointingHand);

    let fill = if is_selected {
        tokens.selected_bg
    } else if response.hovered() {
        tokens.surface_hover
    } else {
        tokens.surface_bg
    };
    let border = if is_selected {
        Stroke::new(1.15, tokens.accent)
    } else if response.hovered() || response.has_focus() {
        Stroke::new(1.0, tokens.border)
    } else {
        Stroke::new(1.0, Color32::TRANSPARENT)
    };

    let painter = ui.painter();
    painter.rect(rect, 10.0, fill, border, StrokeKind::Inside);

    // Subtle Strike Orange left accent strip for active selection.
    if is_selected {
        let bar = Rect::from_min_size(
            Pos2::new(rect.left() + 4.0, rect.top() + 9.0),
            Vec2::new(3.0, rect.height() - 18.0),
        );
        painter.rect_filled(bar, 1.5, tokens.accent);
    }

    // Leading status dot inside row for instant visual scannability.
    let dot_pos = Pos2::new(rect.left() + 18.0, rect.center().y);
    paint_status_dot(painter, dot_pos, status, false, tokens);

    // Reserve space on the right for checkmark and optional badge.
    let mut right_edge = rect.right() - 12.0;
    if is_selected {
        let check_center = Pos2::new(right_edge - 8.0, rect.center().y);
        paint_checkmark(painter, check_center, tokens.accent_text);
        right_edge -= 24.0;
    }

    if let Some(badge) = &entry.badge {
        let badge_font = font_semibold(10.5);
        let badge_w = (measure_text_width(ui, badge, badge_font.clone()) + 14.0).ceil();
        let badge_rect = Rect::from_min_size(
            Pos2::new(right_edge - badge_w, rect.center().y - 10.0),
            Vec2::new(badge_w, 20.0),
        );
        let (badge_fill, badge_text) = if entry.group.is_live_voice() {
            (tokens.sky_soft, tokens.sky_accent)
        } else {
            (tokens.green_halo, tokens.green_dot)
        };
        painter.rect_filled(badge_rect, 10.0, badge_fill);
        paint_centered_label(ui, badge_rect.center(), badge, badge_font, badge_text);
        right_edge -= badge_w + 8.0;
    }

    // Two-line crisp typography: full readable model name + concise subtitle.
    let text_left = rect.left() + 30.0;
    let text_width = (right_edge - text_left).max(60.0);
    paint_singleline_label(
        ui,
        Pos2::new(text_left, rect.top() + 15.0),
        text_width,
        &entry.display_name,
        font_semibold(13.5),
        tokens.text,
    );
    paint_singleline_label(
        ui,
        Pos2::new(text_left, rect.top() + 32.0),
        text_width,
        &entry.description,
        font_body(11.5),
        tokens.text_secondary,
    );

    response.clicked()
}

fn render_popover_effort_footer(
    ui: &mut Ui,
    state: &mut ModelPickerState,
    tokens: &GlassTokens,
    events: &mut Vec<ModelPickerEvent>,
) {
    let supports_effort = state.selected_supports_effort();
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Reasoning Effort")
                .font(font_semibold(12.5))
                .color(if supports_effort {
                    tokens.text
                } else {
                    tokens.weak_text
                }),
        );

        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if supports_effort {
                if let Some(changed) =
                    render_effort_pill_strip(ui, &mut state.reasoning_effort, true, tokens)
                {
                    events.push(ModelPickerEvent::ReasoningEffortChanged(changed));
                }
            } else {
                ui.label(
                    RichText::new("Automatic for live and local models")
                        .font(font_body(11.5))
                        .color(tokens.weak_text),
                );
            }
        });
    });
}

fn render_effort_pill_strip(
    ui: &mut Ui,
    effort: &mut ReasoningEffort,
    enabled: bool,
    tokens: &GlassTokens,
) -> Option<ReasoningEffort> {
    let mut changed = None;
    let is_rtl = ui.layout().main_dir() == egui::Direction::RightToLeft;
    let levels = if is_rtl {
        [
            ReasoningEffort::High,
            ReasoningEffort::Medium,
            ReasoningEffort::Low,
        ]
    } else {
        [
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
        ]
    };

    ui.spacing_mut().item_spacing.x = 5.0;
    for level in levels {
        let active = *effort == level;
        let label = effort_full_label(level);
        let fill = if active {
            tokens.accent
        } else {
            tokens.surface_bg
        };
        let text_color = if active {
            tokens.accent_ink
        } else if enabled {
            tokens.text_secondary
        } else {
            tokens.weak_text
        };
        let stroke = if active {
            Stroke::new(1.0, tokens.accent)
        } else {
            Stroke::new(1.0, tokens.border)
        };
        let btn = ui
            .add_enabled(
                enabled,
                egui::Button::new(
                    RichText::new(label)
                        .font(font_semibold(12.0))
                        .color(text_color),
                )
                .fill(fill)
                .stroke(stroke)
                .corner_radius(CornerRadius::same(14))
                .min_size(Vec2::new(56.0, 26.0)),
            )
            .on_hover_cursor(CursorIcon::PointingHand);
        if btn.clicked() && *effort != level {
            *effort = level;
            changed = Some(level);
        }
    }
    changed
}

fn paint_status_dot(
    painter: &egui::Painter,
    center: Pos2,
    status: ProviderSignInStatus,
    is_demo: bool,
    tokens: &GlassTokens,
) {
    if is_demo {
        painter.circle_filled(center, 4.0, tokens.amber_text);
        return;
    }
    match status {
        ProviderSignInStatus::SignedIn | ProviderSignInStatus::ApiKeyReady => {
            painter.circle_filled(center, 6.0, tokens.green_halo);
            painter.circle_filled(center, 3.6, tokens.green_dot);
        }
        ProviderSignInStatus::Checking => {
            painter.circle_filled(center, 5.5, tokens.sky_soft);
            painter.circle_filled(center, 3.3, tokens.sky_accent);
        }
        ProviderSignInStatus::NotSignedIn | ProviderSignInStatus::Unavailable => {
            painter.circle_stroke(center, 3.4, Stroke::new(1.3, tokens.weak_text));
        }
    }
}

fn paint_chevron(painter: &egui::Painter, center: Pos2, pointing_up: bool, color: Color32) {
    let dir = if pointing_up { -1.0 } else { 1.0 };
    let left = Pos2::new(center.x - 4.0, center.y - 1.5 * dir);
    let apex = Pos2::new(center.x, center.y + 2.2 * dir);
    let right = Pos2::new(center.x + 4.0, center.y - 1.5 * dir);
    let stroke = Stroke::new(1.6, color);
    painter.line_segment([left, apex], stroke);
    painter.line_segment([apex, right], stroke);
}

fn paint_checkmark(painter: &egui::Painter, center: Pos2, color: Color32) {
    let p1 = Pos2::new(center.x - 4.5, center.y + 0.2);
    let p2 = Pos2::new(center.x - 1.2, center.y + 3.5);
    let p3 = Pos2::new(center.x + 5.0, center.y - 3.4);
    let stroke = Stroke::new(1.9, color);
    painter.line_segment([p1, p2], stroke);
    painter.line_segment([p2, p3], stroke);
}

fn paint_search_loupe(painter: &egui::Painter, center: Pos2, color: Color32) {
    let circle_center = Pos2::new(center.x - 1.5, center.y - 1.5);
    let stroke = Stroke::new(1.4, color);
    painter.circle_stroke(circle_center, 4.2, stroke);
    painter.line_segment(
        [
            Pos2::new(circle_center.x + 3.0, circle_center.y + 3.0),
            Pos2::new(center.x + 5.2, center.y + 5.2),
        ],
        stroke,
    );
}

fn paint_warning_triangle(painter: &egui::Painter, center: Pos2, color: Color32) {
    let top = Pos2::new(center.x, center.y - 5.2);
    let bl = Pos2::new(center.x - 5.6, center.y + 4.6);
    let br = Pos2::new(center.x + 5.6, center.y + 4.6);
    let stroke = Stroke::new(1.4, color);
    painter.line_segment([top, bl], stroke);
    painter.line_segment([bl, br], stroke);
    painter.line_segment([br, top], stroke);
    painter.line_segment(
        [
            Pos2::new(center.x, center.y - 2.0),
            Pos2::new(center.x, center.y + 1.2),
        ],
        stroke,
    );
    painter.circle_filled(Pos2::new(center.x, center.y + 3.0), 0.9, color);
}

fn measure_text_width(ui: &Ui, text: &str, font: FontId) -> f32 {
    ui.painter()
        .layout_no_wrap(text.to_owned(), font, Color32::WHITE)
        .size()
        .x
}

fn paint_singleline_label(
    ui: &Ui,
    left_center: Pos2,
    max_width: f32,
    text: &str,
    font: FontId,
    color: Color32,
) {
    let mut job = egui::text::LayoutJob::simple_singleline(text.to_owned(), font, color);
    job.wrap.max_width = max_width.max(12.0);
    job.wrap.max_rows = 1;
    job.wrap.break_anywhere = true;
    let galley = ui.painter().layout_job(job);
    ui.painter().galley(
        Pos2::new(left_center.x, left_center.y - galley.size().y * 0.5),
        galley,
        color,
    );
}

fn paint_centered_label(ui: &Ui, center: Pos2, text: &str, font: FontId, color: Color32) {
    let galley = ui.painter().layout_no_wrap(text.to_owned(), font, color);
    let pos = center - galley.size() * 0.5;
    ui.painter().galley(pos, galley, color);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::apply_studio_visuals;

    fn relative_luminance(c: Color32) -> f64 {
        let to_lin = |v: u8| {
            let s = f64::from(v) / 255.0;
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * to_lin(c.r()) + 0.7152 * to_lin(c.g()) + 0.0722 * to_lin(c.b())
    }

    fn contrast_ratio(fg: Color32, bg: Color32) -> f64 {
        let (l1, l2) = (relative_luminance(fg), relative_luminance(bg));
        (l1.max(l2) + 0.05) / (l1.min(l2) + 0.05)
    }

    #[test]
    fn catalog_contains_all_required_providers_and_models() {
        let catalog = builtin_model_catalog();
        let expected = [
            (ModelProviderGroup::Antigravity, "Gemini 4 Neon"),
            (ModelProviderGroup::Antigravity, "Gemini 4 Carbon"),
            (ModelProviderGroup::Antigravity, "Gemini 4 Hydrogen"),
            (ModelProviderGroup::ChatGpt, "GPT-6.3-Astra"),
            (ModelProviderGroup::ChatGpt, "GPT-6.3-Sol"),
            (ModelProviderGroup::ChatGpt, "GPT-6.3-Terra"),
            (ModelProviderGroup::ClaudeCode, "Claude Opus 5.6"),
            (ModelProviderGroup::ClaudeCode, "Claude Sonnet 5.6"),
            (ModelProviderGroup::OpenAiRealtime, "OpenAI Realtime"),
            (ModelProviderGroup::GeminiLive, "Gemini Live"),
            (ModelProviderGroup::LocalAi, "Qwen3 Vision Local"),
        ];
        for (group, name) in expected {
            assert!(
                catalog
                    .iter()
                    .any(|e| e.group == group && e.display_name == name),
                "Missing expected model {name} in {group:?}"
            );
        }
    }

    #[test]
    fn zero_cryptic_abbreviations_in_visible_labels() {
        let forbidden_words = ["Med", "AGY", "RT", "Loc", "Unk", "Cfg"];
        let catalog = builtin_model_catalog();

        for entry in &catalog {
            for bad in forbidden_words {
                assert!(
                    !entry.display_name.split_whitespace().any(|w| w == bad),
                    "Cryptic abbreviation '{bad}' found in model name '{}'",
                    entry.display_name
                );
            }
        }
        for &group in ModelProviderGroup::PICKER_GROUPS {
            for bad in forbidden_words {
                assert!(
                    !group.display_name().split_whitespace().any(|w| w == bad),
                    "Cryptic abbreviation '{bad}' found in provider name '{}'",
                    group.display_name()
                );
            }
            for status in [
                ProviderSignInStatus::SignedIn,
                ProviderSignInStatus::ApiKeyReady,
                ProviderSignInStatus::Checking,
                ProviderSignInStatus::NotSignedIn,
                ProviderSignInStatus::Unavailable,
            ] {
                let label = status.status_label(group);
                for bad in forbidden_words {
                    assert!(
                        !label.split_whitespace().any(|w| w == bad),
                        "Cryptic abbreviation '{bad}' found in status label '{label}'"
                    );
                }
            }
        }
        for effort in [
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
        ] {
            let label = effort_full_label(effort);
            assert!(
                !forbidden_words.contains(&label),
                "Cryptic abbreviation in effort label: {label}"
            );
        }
        assert_eq!(effort_full_label(ReasoningEffort::Low), "Low");
        assert_eq!(effort_full_label(ReasoningEffort::Medium), "Medium");
        assert_eq!(effort_full_label(ReasoningEffort::High), "High");
    }

    #[test]
    fn local_vision_model_selection_matches_freefall_rules() {
        assert_eq!(
            select_local_vision_model(&[
                "llama3.2:3b".into(),
                "  qwen3-vl:4b-instruct  ".into(),
                "llava:7b".into(),
            ]),
            Some("qwen3-vl:4b-instruct".into())
        );
        assert_eq!(
            select_local_vision_model(&["mistral:7b".into(), "Llama3.2-Vision:11b".into()]),
            Some("Llama3.2-Vision:11b".into())
        );
        assert_eq!(
            select_local_vision_model(&["mistral:7b".into(), "codellama:7b".into()]),
            None
        );
    }

    #[test]
    fn humanize_local_model_produces_clean_names() {
        assert_eq!(
            humanize_local_model_name("qwen3-vl:4b-instruct"),
            "Qwen3 Vision Local"
        );
        assert_eq!(
            humanize_local_model_name("llama3.2-vision:11b"),
            "Llama3.2 Vision Local (11B)"
        );
    }

    #[test]
    fn first_working_and_offer_follow_readiness_priority() {
        let mut statuses = BTreeMap::new();
        // Nothing signed in, no local vision -> Demo fallback and generic offer.
        assert_eq!(
            first_working_model(&statuses, &[]),
            (ModelProviderGroup::Demo, "demo".into())
        );
        let offer_none = compute_readiness_offer(ModelProviderGroup::Demo, &statuses, &[])
            .expect("Demo should produce a readiness offer");
        assert_eq!(offer_none.target_group, None);
        assert_eq!(offer_none.title, "Pick a real model");
        assert!(offer_none.note.contains("scripted demo"));

        // Local vision model pulled -> Local AI becomes first working and offered from Demo.
        let pulled = vec!["llava:13b".to_owned()];
        assert_eq!(
            first_working_model(&statuses, &pulled),
            (ModelProviderGroup::LocalAi, "llava:13b".into())
        );

        // ChatGPT signed in -> ChatGPT takes precedence over Local AI.
        statuses.insert(ModelProviderGroup::ChatGpt, ProviderSignInStatus::SignedIn);
        assert_eq!(
            first_working_model(&statuses, &pulled),
            (ModelProviderGroup::ChatGpt, "gpt-6.3-astra".into())
        );
        let offer_chatgpt = compute_readiness_offer(ModelProviderGroup::Demo, &statuses, &pulled)
            .expect("Demo should offer signed-in ChatGPT");
        assert_eq!(
            offer_chatgpt.target_group,
            Some(ModelProviderGroup::ChatGpt)
        );
        assert_eq!(offer_chatgpt.title, "Use ChatGPT");

        // Antigravity signed in -> Antigravity leads priority.
        statuses.insert(
            ModelProviderGroup::Antigravity,
            ProviderSignInStatus::SignedIn,
        );
        assert_eq!(
            first_working_model(&statuses, &pulled),
            (ModelProviderGroup::Antigravity, "gemini-4-neon".into())
        );
        // Active ready provider needs no offer.
        assert_eq!(
            compute_readiness_offer(ModelProviderGroup::Antigravity, &statuses, &pulled),
            None
        );
    }

    #[test]
    fn demo_and_chatgpt_transition_helpers_behave_faithfully() {
        let mut state = ModelPickerState::new();
        state.select_model(ModelProviderGroup::Demo, "demo");
        assert!(state.needs_real_model());

        // Signing into Claude Code while on Demo switches immediately away from Demo.
        assert!(state.on_provider_became_ready(ModelProviderGroup::ClaudeCode));
        assert_eq!(state.selected_group, ModelProviderGroup::ClaudeCode);
        assert_eq!(state.selected_model_id, "claude-opus-5-6");
        assert!(!state.needs_real_model());

        // Switching to ChatGPT remembers Claude Code; disabling ChatGPT restores Claude Code.
        state.select_model(ModelProviderGroup::ChatGpt, "gpt-6.3-sol");
        state.on_chatgpt_disabled();
        assert_eq!(state.selected_group, ModelProviderGroup::ClaudeCode);
        assert_eq!(state.selected_model_id, "claude-opus-5-6");

        // Disabling ChatGPT with Demo as prior selection never goes back to Demo.
        assert_eq!(
            provider_after_chatgpt_off(Some(ModelProviderGroup::Demo)),
            DEFAULT_FLAGSHIP_GROUP
        );
    }

    #[test]
    fn search_filtering_matches_providers_and_models() {
        let mut state = ModelPickerState::new();
        state.search_query = "hydrogen".into();
        let groups = state.filtered_groups();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].0, ModelProviderGroup::Antigravity);
        assert_eq!(groups[0].1.len(), 1);
        assert_eq!(groups[0].1[0].display_name, "Gemini 4 Hydrogen");

        state.search_query = "live voice".into();
        let live_groups = state.filtered_groups();
        assert_eq!(live_groups.len(), 2);
        assert_eq!(live_groups[0].0, ModelProviderGroup::OpenAiRealtime);
        assert_eq!(live_groups[1].0, ModelProviderGroup::GeminiLive);

        state.search_query = "nonexistent-xyz".into();
        assert!(state.filtered_groups().is_empty());
    }

    #[test]
    fn glass_tokens_meet_wcag_aa_contrast() {
        for dark in [true, false] {
            let t = GlassTokens::resolve(dark);
            let opaque_bg = Color32::from_rgb(t.popover_bg.r(), t.popover_bg.g(), t.popover_bg.b());
            let opaque_surface =
                Color32::from_rgb(t.surface_bg.r(), t.surface_bg.g(), t.surface_bg.b());

            assert!(
                contrast_ratio(t.text, opaque_bg) >= 4.5,
                "dark={dark}: primary text on popover bg failed WCAG AA"
            );
            assert!(
                contrast_ratio(t.text_secondary, opaque_surface) >= 4.5,
                "dark={dark}: secondary text on surface failed WCAG AA"
            );
            assert!(
                contrast_ratio(t.accent_ink, t.accent) >= 4.5,
                "dark={dark}: accent ink on Strike Orange pill failed WCAG AA"
            );
            assert!(
                contrast_ratio(t.accent, opaque_bg) >= 3.0,
                "dark={dark}: Strike Orange accent on popover bg failed WCAG UI contrast"
            );
        }
    }

    #[test]
    fn headless_egui_renders_pill_popover_and_escape_dismissal() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let mut state = ModelPickerState::new();
        state.set_provider_status(
            ModelProviderGroup::Antigravity,
            ProviderSignInStatus::SignedIn,
        );
        state.set_provider_status(ModelProviderGroup::ChatGpt, ProviderSignInStatus::SignedIn);
        state.set_provider_status(
            ModelProviderGroup::ClaudeCode,
            ProviderSignInStatus::SignedIn,
        );
        state.set_pulled_local_models(vec!["qwen3-vl:4b-instruct".into(), "llava:13b".into()]);

        // Pass 1: closed pill renders cleanly.
        let mut closed_rect = Rect::NOTHING;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let resp = show_model_picker_default(ui, &mut state);
            assert!(!resp.is_open);
            closed_rect = resp.pill_response.rect;
        });
        out.textures_delta.clear();
        assert!(closed_rect.width() >= 112.0);
        assert_eq!(closed_rect.height(), 32.0);

        // Pass 2: open popover renders all 6 groups, dynamic local models, and effort footer.
        state.open = true;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let resp = show_model_picker_default(ui, &mut state);
            assert!(resp.is_open);
        });
        out.textures_delta.clear();
        assert!(state.popover_rect.is_some());

        // Pass 3: pressing Escape closes the popover cleanly.
        let mut esc_input = egui::RawInput::default();
        esc_input.events.push(egui::Event::Key {
            key: Key::Escape,
            physical_key: Some(Key::Escape),
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        let mut out = ctx.run_ui(esc_input, |ui| {
            let resp = show_model_picker_default(ui, &mut state);
            assert!(!resp.is_open);
        });
        out.textures_delta.clear();
        assert!(!state.open);
    }

    #[test]
    fn headless_egui_renders_demo_offer_and_effort_strip() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let mut state = ModelPickerState::new();
        state.select_model(ModelProviderGroup::Demo, "demo");
        state.set_provider_status(ModelProviderGroup::ChatGpt, ProviderSignInStatus::SignedIn);
        state.open = true;

        let mut effort = ReasoningEffort::Medium;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let resp = show_model_picker(
                ui,
                &mut state,
                &ModelPickerConfig {
                    anchor: PopoverAnchor::Below,
                    ..ModelPickerConfig::default()
                },
            );
            assert!(resp.is_open);
            assert!(show_effort_pills(ui, &mut effort, true).is_none());
        });
        out.textures_delta.clear();

        let accepted = state.accept_offer().expect("Offer should accept ChatGPT");
        assert_eq!(
            accepted,
            ModelPickerEvent::OfferAccepted {
                group: ModelProviderGroup::ChatGpt,
                model_id: "gpt-6.3-astra".into(),
            }
        );
        assert_eq!(state.selected_group, ModelProviderGroup::ChatGpt);
        assert!(!state.open);
    }
}
