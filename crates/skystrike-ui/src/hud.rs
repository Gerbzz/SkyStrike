//! PWDS Studio HUD 2.0 `eframe`/`egui` Command Pill & Voice Companion HUD (`v0.5.0`):
//! - Spotify Matte Neutral Dark (`#000000` / `#121212` / `#181818` / `#242424` / `#282828`)
//!   with PWDS Strike Orange (`#F97316`) accents, animated Drop/Mic button, `"Ask SkyStrike..."`
//!   command input, `Ctrl+K` Command Palette, 1-click Model Picker with live signed-in dots and
//!   inline Reasoning Effort pills, Mode pill (`Guide` / `Drive` / `Dry-Run`), and History/Settings.
//! - Live diagonal Strike Orange shimmer strip while thinking/working, idle 1-click first-try
//!   chips, matte neutral Answer Card with Copy & dismiss, and live Drop overlay sync.
//! - Settings for Voice & Models, AI & Providers, Safety, Workflows and Diagnostics stay tucked
//!   away until clicked.

use std::{path::PathBuf, sync::Arc};

#[cfg(any(not(windows), feature = "portable-backend"))]
use crate::portable_backend as skystrike_win;
use egui::{
    Align, Align2, Color32, ColorImage, CornerRadius, Id, Key, KeyboardShortcut, Layout, Margin,
    Mesh, Modifiers, Pos2, Rect, RichText, Sense, Shadow, Shape, Stroke, StrokeKind, TextureHandle,
    TextureOptions, Vec2, ViewportCommand,
};
use skystrike_core::{
    ActionCommand, AgentMode, CoordinateSpace,
    instant::{InstantContext, match_instant},
    numbers::{BadgeTarget, NumberBadge},
    parser::LineParser,
    patch::MAX_CHANGED_FRACTION,
    safety::{PermissionMode, SafetyDecision, SafetyGate},
    tray::{
        OwnWindows, ShowPlace, TrayAction, TrayActionReceiver, TrayAvailability,
        TrayAvailabilityWatcher, TrayHost, TrayIndicator, TraySnapshot, TrayVisibilityController,
    },
    workflows::{BoundWorkflowStep, bind_workflow, compile_workflow},
};
use skystrike_providers::{
    mcp::{McpApprovalPolicy, check_mcp_tool_policy},
    router::{
        ModelVerificationState as Verification, PinnedModel, ProviderRoute,
        identified::{DiscoveredModel, ModelLocality, ReasoningEffort},
    },
};
use skystrike_voice::{
    echo::TranscriptEcho,
    local_bridge::{LocalGpuAdapter, detect_local_gpu_adapters},
    models::{
        AcceleratorMode, ModelInstallStatus, SpeechEngineKind, VoiceModelId, default_models_root,
    },
    packetizer::{AudioPacketizer, AudioWireCodec},
    vad::{AdaptiveEnergyVad, EARLY_STT_TRIGGER_MS, PARTIAL_INTENT_INTERVAL_MS, SHORTCUT_PAUSE_MS},
    wasapi::{AudioEndpointInfo, enumerate_wasapi_endpoints},
};
use skystrike_win::{
    hooks::{DOUBLE_ESC_WINDOW_MS, SafetyHookState, TAKEOVER_GRACE_MS},
    input::{RICHEDIT_CHAR_DELAY_MS, TYPE_BATCH_UNITS, UipiCheckResult, check_uipi_for_hwnd},
    uia_worker::{UIA_WATCHDOG_TIMEOUT_MS, WINEVENT_DEBOUNCE_MS},
};

use crate::{
    buddy::{BuddyMode, CursorStyle},
    overlay::{OverlayAnnotation, OverlayCaptionBanner, OverlaySession, OverlayShape},
    palette::{CommandPalette, PaletteActivation, PaletteCommand, UserAliasTable},
    session::{
        LiveSessionCommand, LiveSessionHandle, LiveSessionSnapshot, McpServerConfig, SavedWorkflow,
        SessionTurnRecord, TurnLatencyMetrics, VoiceSetupState, attribution,
        desired_caption_banner, engine_name, provider_name,
    },
    snapshot::{RuntimeSnapshot, SnapshotSubscriber},
    theme::{
        Palette, ThemeChoice, apply_studio_visuals, font_body, font_display, font_mono,
        font_semibold, palette, theme_preference,
    },
};

const ICON_RGBA_BYTES: &[u8] = include_bytes!("../../../assets/branding/SkyStrike-128.rgba");
const PWDS_LOGO_PNG: &[u8] = include_bytes!("../../../assets/branding/PWDS-logo.png");
const STAGE_MAX_WIDTH: f32 = 820.0;
const SHIMMER_PERIOD_SECS: f64 = 1.1;
const SHIMMER_TILT_DEG: f32 = 25.0;
const COMPACT_VIEWPORT_HEIGHT: f32 = 300.0;
const PICKER_EXPANDED_HEIGHT: f32 = 488.0;
const LISTENING_EXPANDED_HEIGHT: f32 = 420.0;
const DRAWER_EXPANDED_HEIGHT: f32 = 580.0;
const MIN_VIEWPORT_HEIGHT: f32 = 268.0;

#[path = "quick_setup.rs"]
mod quick_setup;
use quick_setup::SetupStep;

/// Checks the Windows "Show animations in Windows" accessibility preference
/// (`SPI_GETCLIENTAREAANIMATION`), returning `true` when reduced motion is preferred.
fn prefers_reduced_motion() -> bool {
    #[cfg(windows)]
    {
        use std::sync::OnceLock;
        static REDUCED: OnceLock<bool> = OnceLock::new();
        *REDUCED.get_or_init(|| {
            use windows::Win32::UI::WindowsAndMessaging::{
                SPI_GETCLIENTAREAANIMATION, SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS,
                SystemParametersInfoW,
            };
            let mut animations_enabled: i32 = 1;
            let ok = unsafe {
                SystemParametersInfoW(
                    SPI_GETCLIENTAREAANIMATION,
                    0,
                    Some((&mut animations_enabled as *mut i32).cast()),
                    SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
                )
            };
            ok.is_ok() && animations_enabled == 0
        })
    }
    #[cfg(not(windows))]
    {
        false
    }
}

const FIRST_TRY_CHIPS: &[(&str, &str)] = &[
    (
        "Do you see the plus button?",
        "Points to a control on your screen and speaks back",
    ),
    ("Scroll down", "Scroll the active window in Drive mode"),
    (
        "What's on my screen?",
        "Explains your active window in plain English",
    ),
];

const LIVE_WEBSOCKET_UNAVAILABLE_CAPTION: &str = "120 ms early-STT + 260 ms instant fast-path active · Add a Google AI Studio or OpenAI key to unlock ~1 s Live WebSocket mode.";

/// Unified surface tokens derived directly from `theme::Palette` so Workspace and Settings
/// share one consistent visual language in both Dark Studio and Light Studio.
#[derive(Debug, Clone, Copy)]
struct GlassTokens {
    canvas: Color32,
    pill_bg: Color32,
    card_bg: Color32,
    popover_bg: Color32,
    row_hover: Color32,
    row_selected: Color32,
    border: Color32,
    border_strong: Color32,
    shadow: Shadow,
}

impl GlassTokens {
    fn resolve(p: &Palette, dark: bool) -> Self {
        Self {
            canvas: p.canvas,
            pill_bg: p.surface,
            card_bg: p.panel,
            popover_bg: p.surface,
            row_hover: p.control_hover,
            row_selected: p.accent_soft,
            border: p.border,
            border_strong: p.border_strong,
            shadow: Shadow {
                offset: [0, if dark { 6 } else { 4 }],
                blur: if dark { 18 } else { 14 },
                spread: 0,
                color: p.shadow_color,
            },
        }
    }
}

/// Decodes the embedded 128x128 RGBA `SkyStrike-128.rgba` asset into an `egui::IconData`.
pub fn window_icon() -> Option<egui::IconData> {
    if ICON_RGBA_BYTES.len() != 128 * 128 * 4 {
        return None;
    }
    Some(egui::IconData {
        rgba: ICON_RGBA_BYTES.to_vec(),
        width: 128,
        height: 128,
    })
}

/// Active surface view in the SkyStrike HUD.
///
/// `Workspace` is the calm single-screen Voice Companion; the remaining variants map cleanly into
/// the Settings & Diagnostics drawer so advanced controls never crowd the main window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StudioView {
    Workspace,
    SkyProto,
    UiaPrefetch,
    VoiceEcho,
    ModelsSpeech,
    Providers,
    Safety,
    Workflows,
    McpTools,
}

impl StudioView {
    pub const ALL: &'static [Self] = &[
        Self::Workspace,
        Self::ModelsSpeech,
        Self::Providers,
        Self::Safety,
        Self::Workflows,
        Self::McpTools,
        Self::VoiceEcho,
        Self::SkyProto,
        Self::UiaPrefetch,
    ];

    pub const SETTINGS_TABS: &'static [(Self, &'static str)] = &[
        (Self::ModelsSpeech, "Voice & Models"),
        (Self::Providers, "AI & Providers"),
        (Self::Safety, "Safety"),
        (Self::Workflows, "Workflows"),
        (Self::SkyProto, "Diagnostics"),
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Workspace => "Voice companion",
            Self::SkyProto => "Diagnostics",
            Self::UiaPrefetch => "UI inspector",
            Self::VoiceEcho => "Audio and echo",
            Self::ModelsSpeech => "Voice & Models",
            Self::Providers => "AI & Providers",
            Self::Safety => "Safety",
            Self::Workflows => "Workflows",
            Self::McpTools => "Tools and MCP",
        }
    }

    pub fn is_settings(self) -> bool {
        self != Self::Workspace
    }
}

/// Launch options consumed when initializing `SkyStrikeApp`.
#[derive(Debug, Clone, Default)]
pub struct HudLaunchConfig {
    pub demo_state: Option<DemoState>,
    pub capture_out: Option<PathBuf>,
    pub private_target: Option<String>,
    pub initial_mode: Option<AgentMode>,
    pub initial_theme: Option<ThemeChoice>,
    pub initial_view: Option<StudioView>,
    pub enable_native_overlay: bool,
    pub enable_hooks: bool,
    pub auto_setup_voice: bool,
    pub initial_prompt: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DemoState {
    #[default]
    Ready,
    Switcher,
    Onboarding,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Switcher {
    Brain,
    Mode,
    Listening,
}

const PROVIDER_ORDER: &[ProviderRoute] = &[
    ProviderRoute::AntigravityCli,
    ProviderRoute::ChatGptCodex,
    ProviderRoute::ClaudeCode,
    ProviderRoute::GeminiCli,
    ProviderRoute::Google,
    ProviderRoute::OpenAi,
    ProviderRoute::Anthropic,
    ProviderRoute::Ollama,
    ProviderRoute::LmStudio,
    ProviderRoute::Vllm,
    ProviderRoute::OpenRouter,
    ProviderRoute::DeepSeek,
    ProviderRoute::AzureOpenAi,
    ProviderRoute::TrustedRouter,
    ProviderRoute::VercelGateway,
];

const PICKER_PRIMARY_ROUTES: &[ProviderRoute] = &[
    ProviderRoute::AntigravityCli,
    ProviderRoute::ChatGptCodex,
    ProviderRoute::ClaudeCode,
    ProviderRoute::Google,
    ProviderRoute::OpenAi,
    ProviderRoute::Anthropic,
    ProviderRoute::Ollama,
    ProviderRoute::LmStudio,
];

fn provider_group_title(route: ProviderRoute) -> &'static str {
    match route {
        ProviderRoute::AntigravityCli => "Antigravity (Google Sign-In)",
        ProviderRoute::ChatGptCodex => "ChatGPT Codex",
        ProviderRoute::ClaudeCode => "Claude Code",
        ProviderRoute::GeminiCli => "Gemini CLI",
        ProviderRoute::Google => "Google Gemini API",
        ProviderRoute::OpenAi => "OpenAI",
        ProviderRoute::Anthropic => "Anthropic",
        ProviderRoute::Ollama => "Local AI (Ollama)",
        ProviderRoute::LmStudio => "Local AI (LM Studio)",
        ProviderRoute::Vllm => "Local AI (vLLM)",
        ProviderRoute::OpenRouter => "OpenRouter",
        ProviderRoute::DeepSeek => "DeepSeek",
        ProviderRoute::AzureOpenAi => "Azure OpenAI",
        ProviderRoute::TrustedRouter => "TrustedRouter",
        ProviderRoute::VercelGateway => "Vercel AI Gateway",
    }
}

fn provider_pill_name(route: ProviderRoute) -> &'static str {
    match route {
        ProviderRoute::AntigravityCli => "Antigravity",
        ProviderRoute::ChatGptCodex => "ChatGPT Codex",
        ProviderRoute::ClaudeCode => "Claude Code",
        ProviderRoute::GeminiCli => "Gemini",
        ProviderRoute::Google => "Google Gemini",
        ProviderRoute::OpenAi => "OpenAI",
        ProviderRoute::Anthropic => "Anthropic",
        ProviderRoute::Ollama => "Ollama",
        ProviderRoute::LmStudio => "LM Studio",
        ProviderRoute::Vllm => "Local AI",
        ProviderRoute::OpenRouter => "OpenRouter",
        ProviderRoute::DeepSeek => "DeepSeek",
        ProviderRoute::AzureOpenAi => "Azure OpenAI",
        ProviderRoute::TrustedRouter => "TrustedRouter",
        ProviderRoute::VercelGateway => "Vercel Gateway",
    }
}

fn route_badge(route: ProviderRoute) -> &'static str {
    match route {
        ProviderRoute::AntigravityCli => "Google Sign-In",
        ProviderRoute::ChatGptCodex => "ChatGPT Plan",
        ProviderRoute::ClaudeCode => "Claude Plan",
        ProviderRoute::GeminiCli => "Gemini Sign-In",
        ProviderRoute::Google
        | ProviderRoute::OpenAi
        | ProviderRoute::Anthropic
        | ProviderRoute::OpenRouter
        | ProviderRoute::DeepSeek
        | ProviderRoute::AzureOpenAi
        | ProviderRoute::TrustedRouter
        | ProviderRoute::VercelGateway => "API Key",
        ProviderRoute::Ollama | ProviderRoute::LmStudio | ProviderRoute::Vllm => "Local",
    }
}

fn mode_short_label(mode: AgentMode) -> &'static str {
    match mode {
        AgentMode::Guide => "Guide",
        AgentMode::Drive => "Drive",
        AgentMode::DryRun => "Dry-Run",
        AgentMode::Background => "Background",
    }
}

fn mode_plain_description(mode: AgentMode) -> &'static str {
    match mode {
        AgentMode::Guide => "View only. Select Drive to open apps, scroll or click.",
        AgentMode::Drive => "Acts directly on your desktop",
        AgentMode::DryRun => "Previews steps without clicking",
        AgentMode::Background => "Acts only inside your selected app",
    }
}

fn friendly_name(id: &str) -> String {
    let name = id.rsplit('/').next().unwrap_or(id);
    if let Some(base) = name.strip_suffix("-medium")
        && base.starts_with("gemini-")
    {
        return friendly_name(base);
    }
    if let Some(base) = name.strip_suffix("-high")
        && base.starts_with("gemini-")
    {
        return format!("{} (High)", friendly_name(base));
    }
    if let Some(base) = name.strip_suffix("-low")
        && base.starts_with("gemini-")
    {
        return format!("{} (Low)", friendly_name(base));
    }
    let mut parts: Vec<_> = name
        .split(['-', '_'])
        .map(|part| match part {
            "gpt" | "ai" => part.to_uppercase(),
            "vl" => "Vision".to_string(),
            _ if part.starts_with("vl:") => format!("Vision {}", part[3..].to_uppercase()),
            _ => {
                let mut letters = part.chars();
                letters.next().map_or_else(String::new, |first| {
                    format!("{}{}", first.to_uppercase(), letters.as_str())
                })
            }
        })
        .collect();
    if name.starts_with("gpt-") {
        return parts.join("-");
    }
    if name.starts_with("claude-")
        && parts.len() >= 4
        && parts[3].len() <= 2
        && parts[3].parse::<u8>().is_ok()
    {
        let minor = parts.remove(3);
        parts[2].push('.');
        parts[2].push_str(&minor);
    }
    if matches!(name, "opus" | "sonnet" | "fable" | "haiku") {
        return format!("Claude {} · alias", parts[0]);
    }
    parts.join(" ")
}

#[cfg(test)]
fn suggested(s: &LiveSessionSnapshot, pin: &PinnedModel) -> bool {
    pin.route == ProviderRoute::GeminiCli
        && pin.route.curated_models().contains(&pin.model_id.as_str())
        && !s
            .discovered_models
            .iter()
            .any(|m| m.route == pin.route && m.model_id == pin.model_id)
}

fn normalized_search(query: &str) -> String {
    query
        .trim()
        .to_lowercase()
        .replace("fable-5.2", "fable-5-2")
        .replace("fable 5.2", "fable-5-2")
}

fn pin_matches_query(pin: &PinnedModel, query: &str) -> bool {
    if query.is_empty() {
        return true;
    }
    let terms = format!(
        "{} {} {} {} {} {}",
        pin.route.id(),
        provider_name(pin.route),
        provider_group_title(pin.route),
        route_badge(pin.route),
        pin.model_id,
        friendly_name(&pin.model_id)
    )
    .to_lowercase();
    query.split_whitespace().all(|term| terms.contains(term))
}

fn picker_groups(
    s: &LiveSessionSnapshot,
    query: &str,
) -> Vec<(ProviderRoute, bool, Vec<PinnedModel>)> {
    let query = normalized_search(query);
    let mut routes: Vec<ProviderRoute> = Vec::new();
    // Signed-in / configured providers come first in canonical order.
    for &route in PROVIDER_ORDER {
        if s.configured_routes.contains(&route) && !routes.contains(&route) {
            routes.push(route);
        }
    }
    // Always keep primary providers visible for 1-click access without an OAuth dead-end.
    for &route in PICKER_PRIMARY_ROUTES {
        if !routes.contains(&route) {
            routes.push(route);
        }
    }
    // If active model belongs to another route, keep it visible too.
    if let Some(active_route) = s.active_model.route
        && !routes.contains(&active_route)
    {
        routes.push(active_route);
    }

    let mut groups = Vec::new();
    for route in routes {
        let signed_in = s.configured_routes.contains(&route);
        let mut pins: Vec<PinnedModel> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut push_pin = |pin: PinnedModel| {
            if !s.in_catalog(&pin) {
                return;
            }
            if query.is_empty()
                && pin.route == ProviderRoute::ChatGptCodex
                && skystrike_providers::cli_agents::codex_utility(&pin.model_id)
            {
                return;
            }
            if !seen.insert(pin.model_id.clone()) {
                return;
            }
            if pin_matches_query(&pin, &query) {
                pins.push(pin);
            }
        };

        // Prefer live discovered models first so freshly fetched Antigravity/Codex/Ollama IDs lead.
        for m in s.discovered_models.iter().filter(|m| m.route == route) {
            push_pin(model_pin(route, &m.model_id, s));
        }

        // Include flagship curated models so the picker is always rich and 1-click ready.
        let curated_limit = match route {
            ProviderRoute::AntigravityCli => 5,
            ProviderRoute::ChatGptCodex | ProviderRoute::ClaudeCode => 4,
            ProviderRoute::Google | ProviderRoute::GeminiCli => 4,
            _ => 3,
        };
        let curated = route.curated_models();
        let cap = if query.is_empty() {
            curated.len().min(curated_limit)
        } else {
            curated.len()
        };
        for &id in &curated[..cap] {
            push_pin(model_pin(route, id, s));
        }

        if s.active_model.route == Some(route)
            && let Some(id) = &s.active_model.model_id
        {
            push_pin(PinnedModel {
                route,
                model_id: id.clone(),
                base_url: s.active_model.base_url.clone(),
            });
        }

        if signed_in {
            for pin in s
                .custom_models
                .iter()
                .chain(&s.pinned_models)
                .filter(|p| p.route == route)
            {
                push_pin(pin.clone());
            }
        }

        if !pins.is_empty() {
            groups.push((route, signed_in, pins));
        }
    }
    groups
}

fn picker_favorites(s: &LiveSessionSnapshot, query: &str) -> Vec<PinnedModel> {
    let query = normalized_search(query);
    s.pinned_models
        .iter()
        .filter(|pin| {
            s.configured_routes.contains(&pin.route)
                && s.in_catalog(pin)
                && pin_matches_query(pin, &query)
        })
        .cloned()
        .collect()
}

const DISCLOSURE: &str = "Cloud models receive your prompt and visible window context.";

fn capture_state(s: &mut LiveSessionSnapshot, demo: DemoState) {
    use skystrike_voice::tts::TtsVoiceInfo;
    s.available_voices = ["Microsoft David", "Microsoft Zira"]
        .into_iter()
        .map(|name| TtsVoiceInfo {
            id: name.into(),
            display_name: name.into(),
            language: "en-US".into(),
        })
        .collect();
    s.selected_voice_id = Some("Microsoft David".into());
    use ProviderRoute::{AntigravityCli, ChatGptCodex, ClaudeCode, GeminiCli};
    s.configured_routes = vec![AntigravityCli, ChatGptCodex, ClaudeCode, GeminiCli];
    for route in [AntigravityCli, ChatGptCodex, ClaudeCode, GeminiCli] {
        s.discovered_models.extend(
            route
                .curated_models()
                .iter()
                .filter(|id| route != GeminiCli || id.starts_with("gemini-3"))
                .map(|id| DiscoveredModel {
                    route,
                    model_id: id.to_string(),
                    owned_by: None,
                    locality: ModelLocality::Cloud,
                    remote_origin: None,
                }),
        );
    }
    if demo == DemoState::Onboarding {
        return;
    }
    s.settings.onboarding_completed = true;
    s.settings.speech_engine = Some(SpeechEngineKind::ParakeetV3);
    s.actual_engine_label = "Parakeet V3 INT8".into();
    s.actual_accelerator_label = "DirectML GPU".into();
    s.ort_present = true;
    // The ready capture has the runtime, VAD and Parakeet already installed.
    s.remaining_bytes = [0, VoiceModelId::MoonshineBase.download_bytes()];
    s.voice_setup = VoiceSetupState::Ready {
        engine_name: s.actual_engine_label.clone(),
        ort_present: true,
    };
    let id = AntigravityCli.default_model();
    s.settings.active_model.route = Some(AntigravityCli);
    s.settings.active_model.model_id = Some(id.into());
    s.settings.active_model.locality = ModelLocality::Cloud;
    s.settings
        .cloud_consent_destinations
        .push(crate::session::destination(&s.settings.active_model));
    for (route, id) in [
        (AntigravityCli, id),
        (ChatGptCodex, ChatGptCodex.default_model()),
        (ClaudeCode, "claude-opus-5-6"),
        (ClaudeCode, "claude-sonnet-5-6"),
        (GeminiCli, "gemini-4-neon"),
    ] {
        s.settings.pinned_models.push(model_pin(route, id, s));
    }
    s.settings.active_model.served_model = s.settings.active_model.model_id.clone();
    s.settings.active_model.verification = Verification::Verified {
        latency_ms: 82,
        verified_at_epoch_s: now_epoch_secs(),
    };
    s.target_window_summary = Some("Notepad".into());
    s.last_transcribe_ms = Some(64);
    s.turn_log.push_back(SessionTurnRecord {
        started_ms: crate::session::current_epoch_ms(),
        id: 1,
        transcript: "Do you see the plus button?".into(),
        action_summary: "You mean this?".into(),
        attribution_line: attribution(
            "Parakeet V3",
            &format!("Antigravity / {id}"),
            640.,
            "Microsoft David",
        ),
        commands_executed: 0,
        latency: TurnLatencyMetrics {
            engine_used: "Parakeet V3".into(),
            wire_ms: 640.,
            ..Default::default()
        },
        spoken_reply: Some("You mean this?".into()),
        speech: crate::session::SpeechState::Spoken,
        served_model: Some(id.into()),
        path_summary: format!("Antigravity / {id}"),
    });
}

#[derive(Debug, Clone, Copy)]
enum PaletteAction {
    SwitchView(StudioView),
    SetTheme(ThemeChoice),
    ToggleListening,
    ToggleNumbers,
    StopSession,
    RunPrompt,
    OpenAbout,
    CloseApp,
}

fn build_hud_command_palette() -> CommandPalette {
    let commands = vec![
        PaletteCommand::new("voice.toggle", "Start listening", "Voice")
            .with_subtitle("Toggle live hands-free microphone capture")
            .with_shortcut("Right Ctrl")
            .with_keywords(["pause", "resume", "mic", "talk", "listen"]),
        PaletteCommand::new("view.workspace", "Voice companion", "View")
            .with_subtitle("Switch to the primary Studio HUD 2.0 command pill")
            .with_keywords(["home", "main", "companion"]),
        PaletteCommand::new("settings.voice", "Voice & Models", "Settings")
            .with_subtitle("Configure Parakeet V3, Moonshine, Silero VAD, and KittenTTS-2")
            .with_keywords(["stt", "tts", "microphone", "smartturn"]),
        PaletteCommand::new("settings.providers", "AI & Providers", "Settings")
            .with_subtitle("Manage Codex, Claude, Gemini, Ollama, and BYOK routes")
            .with_keywords(["keys", "models", "llm", "providers"]),
        PaletteCommand::new("settings.safety", "Safety", "Settings")
            .with_subtitle("Configure Guide/Drive/Background modes, guardrails, and boundaries")
            .with_keywords(["privacy", "guardrail", "boundaries"]),
        PaletteCommand::new("settings.workflows", "Workflows & MCP", "Settings")
            .with_subtitle("Manage saved workflows and MCP tool servers")
            .with_keywords(["tools", "mcp", "automation"]),
        PaletteCommand::new("settings.start", "Quick start", "Diagnostics").with_keywords([
            "walkthrough",
            "help",
            "voice",
            "guide",
        ]),
        PaletteCommand::new("settings.runs", "Run inspector", "Diagnostics"),
        PaletteCommand::new("settings.fleet", "Target grid", "Diagnostics")
            .with_keywords(["fleet", "servers"]),
        PaletteCommand::new("settings.config", "Configuration sources", "Diagnostics"),
        PaletteCommand::new("settings.diagnostics", "Diagnostics", "Settings")
            .with_subtitle("Inspect SkyProto health, WebRTC loopback, and live telemetry")
            .with_keywords(["skyproto", "doctor", "telemetry"]),
        PaletteCommand::new("screen.numbers", "Toggle numbers", "Screen")
            .with_subtitle("Show or hide clickable UIA number badges on screen")
            .with_keywords(["badges", "overlay", "uia"]),
        PaletteCommand::new("theme.dark", "Dark theme", "Appearance")
            .with_subtitle("Spotify Matte Neutral Dark + PWDS Strike Orange")
            .with_keywords(["spotify", "matte", "dark"]),
        PaletteCommand::new("theme.light", "Light theme", "Appearance")
            .with_subtitle("Warm Stone Light Studio palette")
            .with_keywords(["light", "day"]),
        PaletteCommand::new("theme.system", "System theme", "Appearance")
            .with_subtitle("Follow the operating system appearance preference")
            .with_keywords(["auto", "system"]),
        PaletteCommand::new("app.about", "About SkyStrike", "Help")
            .with_subtitle("Version, privacy guarantees, and license info")
            .with_keywords(["version", "help"]),
        PaletteCommand::new("app.quit", "Quit SkyStrike", "App")
            .with_subtitle("Stop active session and exit cleanly")
            .with_keywords(["exit", "close"]),
        PaletteCommand::new("session.stop", "Stop active session", "Session")
            .with_subtitle("Immediately abort voice, speech, and desktop actuation")
            .with_shortcut("Esc×2")
            .with_keywords(["abort", "cancel", "halt"]),
        PaletteCommand::new("prompt.run", "Run prompt", "Action")
            .with_subtitle("Type 'Run prompt <instruction>' to dispatch immediately")
            .with_keywords(["ask", "execute", "command"])
            .with_run_with_initial(true),
    ];
    CommandPalette::new(commands)
}

fn palette_action_for_id(id: &str) -> Option<PaletteAction> {
    match id {
        "voice.toggle" => Some(PaletteAction::ToggleListening),
        "view.workspace" => Some(PaletteAction::SwitchView(StudioView::Workspace)),
        "settings.voice" => Some(PaletteAction::SwitchView(StudioView::ModelsSpeech)),
        "settings.providers" => Some(PaletteAction::SwitchView(StudioView::Providers)),
        "settings.safety" => Some(PaletteAction::SwitchView(StudioView::Safety)),
        "settings.workflows" => Some(PaletteAction::SwitchView(StudioView::Workflows)),
        "settings.start"
        | "settings.config"
        | "settings.runs"
        | "settings.fleet"
        | "settings.diagnostics" => Some(PaletteAction::SwitchView(StudioView::SkyProto)),
        "screen.numbers" => Some(PaletteAction::ToggleNumbers),
        "theme.dark" => Some(PaletteAction::SetTheme(ThemeChoice::Dark)),
        "theme.light" => Some(PaletteAction::SetTheme(ThemeChoice::Light)),
        "theme.system" => Some(PaletteAction::SetTheme(ThemeChoice::System)),
        "session.stop" => Some(PaletteAction::StopSession),
        "prompt.run" => Some(PaletteAction::RunPrompt),
        "app.about" => Some(PaletteAction::OpenAbout),
        "app.quit" => Some(PaletteAction::CloseApp),
        _ => None,
    }
}

fn start_platform_tray_host(own_windows: Arc<OwnWindows>) -> Arc<dyn TrayHost> {
    #[cfg(all(windows, not(feature = "portable-backend")))]
    {
        skystrike_win::tray::platform_tray(Some(own_windows))
    }
    #[cfg(any(not(windows), feature = "portable-backend"))]
    {
        let _ = own_windows;
        Arc::new(skystrike_core::tray::NoopTrayHost::new())
    }
}

#[derive(Default, PartialEq, Eq)]
enum ConfirmationBanner {
    #[default]
    Hidden,
    Undisplayable,
    Painted(u64, u64),
}

#[derive(Debug, Clone, Default)]
struct ViewportAutoResize {
    restore_height: Option<f32>,
    animated_height: Option<f32>,
    active_target: Option<f32>,
}

/// Root `eframe::App` state implementing PWDS 2026 Dark-Studio UX and SkyStrike Voice Companion.
pub struct SkyStrikeApp {
    view: StudioView,
    theme: ThemeChoice,
    mode: AgentMode,
    permission: PermissionMode,
    private_target: Option<String>,

    // Voice Companion composer & command evaluation
    setup_step: Option<SetupStep>,
    composer_input: String,
    provider_key_input: String,
    switcher: Option<Switcher>,
    search: String,
    picker_favorites_only: bool,
    picker_highlight: usize,
    picker_last_query: String,
    azure_input: String,
    local_endpoint_inputs: [(ProviderRoute, String); 3],
    whisper_url_input: String,
    custom_id: String,
    key_route: Option<ProviderRoute>,
    anchors: [Rect; 3],
    voice_anchor: Rect,
    queue_clear_rect: Rect,
    last_turn: u64,
    overlay_enabled: bool,
    composer_rect: Rect,
    switcher_rect: Rect,
    dsl_script: String,
    instant_preview: String,
    parsed_commands: Vec<ActionCommand>,
    safety_decisions: Vec<(String, SafetyDecision)>,
    show_numbers: bool,
    safety_hooks: Arc<SafetyHookState>,
    #[cfg(windows)]
    _hook_monitor: Option<skystrike_win::hooks::HookMonitor>,
    shutdown_started: bool,
    focus_search: bool,
    focus_composer: bool,

    // Freefall workspace UI state
    history_open: bool,
    history_query: String,
    dismissed_answer_turn_id: Option<u64>,
    copied_until: Option<f64>,
    last_buddy_sync: Option<(BuddyMode, Option<String>)>,
    last_cursor_style_sync: Option<CursorStyle>,
    last_caption_banner_sync: Option<OverlayCaptionBanner>,
    last_timed_annotations: Vec<OverlayAnnotation>,
    last_prompt_annotations: Vec<OverlayAnnotation>,
    last_prompt_badges: Vec<NumberBadge>,
    last_prompt_badge_targets: Vec<BadgeTarget>,
    last_prompt_scene_flags: Option<(bool, Option<u64>, Option<String>)>,

    // Overlay session
    overlay: Arc<OverlaySession>,
    overlay_visible: bool,
    banner: ConfirmationBanner,
    reported_prompt: Option<u64>,

    // Live Voice & Desktop Agent Session
    session: LiveSessionHandle,
    runtime_sub: SnapshotSubscriber,
    latest_runtime_snapshot: Arc<RuntimeSnapshot>,
    private_app_input: String,
    live_tts_phrase: String,

    // Native System Tray Host (Win32 Shell_NotifyIconW on Windows, NoopTrayHost elsewhere)
    own_windows: Arc<OwnWindows>,
    tray_host: Option<Arc<dyn TrayHost>>,
    tray_actions: Option<TrayActionReceiver>,
    tray_availability: Option<TrayAvailabilityWatcher>,
    tray_visibility: TrayVisibilityController,
    tray_recording_active: bool,
    last_tray_snapshot: Option<TraySnapshot>,

    // Audio & GPU diagnostics
    audio_endpoints: Vec<AudioEndpointInfo>,
    gpu_adapters: Vec<LocalGpuAdapter>,
    vad_silence_threshold_db: f32,
    echo_test_tts: String,
    echo_test_heard: String,
    echo_suppressed_result: Option<bool>,

    // Workflows
    memory_note: String,
    workflow_name: String,
    workflow_source: String,
    workflow_fields: String,
    workflow_output: String,
    workflow_error: Option<String>,
    workflow_bound_steps: Vec<BoundWorkflowStep>,

    // Real MCP server configuration form
    mcp_name_input: String,
    mcp_cmd_input: String,
    mcp_args_input: String,

    // Branding / Modals / Screenshot proof
    brand_tex: Option<TextureHandle>,
    pwds_tex: Option<TextureHandle>,
    about_open: bool,
    inspector: crate::inspector::Inspector,
    announce_status: bool,
    command_palette: CommandPalette,
    user_aliases: UserAliasTable,
    alias_review: Option<crate::palette::ConfirmModal>,
    palette_open: bool,
    palette_query: String,
    palette_last_query: String,
    palette_highlight: usize,
    focus_palette: bool,
    reduced_motion_override: Option<bool>,
    is_capture_session: bool,
    auto_resize: ViewportAutoResize,
    capture_out: Option<PathBuf>,
    capture_frames: u32,
    screenshot_requested: bool,
    pending_initial_prompt: Option<(String, std::time::Instant)>,
    last_record_status_sig: String,
}

impl SkyStrikeApp {
    pub fn new(config: HudLaunchConfig) -> Self {
        let safety_hooks = SafetyHookState::new();

        let capture = config.capture_out.is_some();
        let live = !capture && (config.enable_hooks || config.auto_setup_voice);
        let mut state = LiveSessionSnapshot::new(
            default_models_root(),
            config.initial_mode,
            config.private_target.clone(),
            live,
        );
        let demo = config.demo_state.unwrap_or_default();
        if capture {
            capture_state(&mut state, demo);
        }
        let setup_step = ((capture && demo == DemoState::Onboarding)
            || (live
                && !state.settings.onboarding_completed
                && !state.onboarding_dismissed
                && !state.text_only))
            .then_some(SetupStep::Model);
        let mode = state.mode;
        let permission = state.permission;
        let theme = config.initial_theme.unwrap_or(state.theme);
        let show_numbers = state.show_numbers;
        let private_target = state.private_target.clone();
        let view = config.initial_view.unwrap_or(StudioView::Workspace);
        let audio_endpoints = if live {
            enumerate_wasapi_endpoints().unwrap_or_default()
        } else {
            vec![]
        };
        let gpu_adapters = if live {
            detect_local_gpu_adapters()
        } else {
            vec![]
        };
        let overlay_enabled = config.enable_native_overlay && live;
        state.overlay_enabled =
            overlay_enabled && cfg!(all(windows, not(feature = "portable-backend")));
        let mut user_aliases = UserAliasTable::new();
        for (key, value) in &state.settings.palette_aliases {
            if value.len() <= 4096 {
                let _ = user_aliases.register(crate::palette::UserAlias {
                    trigger: key.clone(),
                    expansion: value.clone(),
                    description: String::new(),
                    origin: crate::palette::AliasOrigin::LocalUserConfig,
                    requires_confirmation: true,
                });
            }
        }
        let overlay = Arc::new(OverlaySession::start_virtual(overlay_enabled));
        let initial_cursor_style = state.cursor_style;
        if overlay_enabled {
            overlay.set_cursor_style(initial_cursor_style);
            overlay.set_top_bar_pos(state.top_bar_pos.map(|[x, y]| (x, y)));
            overlay.set_buddy_mode(BuddyMode::Idle, Some("SkyStrike".into()));
        }
        let local_endpoint_inputs = [
            ProviderRoute::Ollama,
            ProviderRoute::LmStudio,
            ProviderRoute::Vllm,
        ]
        .map(|route| {
            let url = state
                .local_endpoints
                .get(&route)
                .cloned()
                .unwrap_or_else(|| route.default_base_url().to_string());
            (route, url)
        });
        let whisper_url_input = state.whisper_endpoint.clone().unwrap_or_default();
        let private_app_input = private_target.clone().unwrap_or_default();

        #[cfg(windows)]
        let hook_monitor = if live && config.enable_hooks {
            skystrike_win::hooks::HookMonitor::start(Arc::clone(&safety_hooks))
                .map_err(|error| state.hook_error = Some(error))
                .ok()
        } else {
            None
        };
        let session =
            LiveSessionHandle::start(safety_hooks.clone(), state, live, config.auto_setup_voice);
        if overlay_enabled {
            session.attach_overlay(Arc::clone(&overlay));
        }
        let runtime_sub = session.subscribe_runtime_snapshots();
        let latest_runtime_snapshot = runtime_sub.latest();

        let own_windows = OwnWindows::new();
        let (tray_host, tray_actions, tray_availability, tray_visibility) = if live && !cfg!(test) {
            let host = start_platform_tray_host(Arc::clone(&own_windows));
            let actions = host.subscribe_actions();
            let avail_watch = host.subscribe_availability();
            let visibility = TrayVisibilityController::new(ShowPlace::Both, host.availability());
            (Some(host), Some(actions), Some(avail_watch), visibility)
        } else {
            (
                None,
                None,
                None,
                TrayVisibilityController::new(ShowPlace::Both, TrayAvailability::Unavailable),
            )
        };

        let mut app = Self {
            view,
            setup_step,
            theme,
            mode,
            permission,
            private_target,
            composer_input: String::new(),
            provider_key_input: String::new(),
            switcher: (capture && demo == DemoState::Switcher).then_some(Switcher::Brain),
            search: String::new(),
            picker_favorites_only: false,
            picker_highlight: 0,
            picker_last_query: String::new(),
            azure_input: String::new(),
            local_endpoint_inputs,
            whisper_url_input,
            custom_id: String::new(),
            key_route: None,
            anchors: [Rect::NOTHING; 3],
            voice_anchor: Rect::NOTHING,
            queue_clear_rect: Rect::NOTHING,
            composer_rect: Rect::NOTHING,
            switcher_rect: Rect::NOTHING,
            last_turn: 0,
            overlay_enabled,
            dsl_script: "click norm1000 500 480\nwait 150\ntype Hello SkyStrike\npress Enter"
                .into(),
            instant_preview: String::new(),
            parsed_commands: Vec::new(),
            safety_decisions: Vec::new(),
            show_numbers,
            safety_hooks,
            #[cfg(windows)]
            _hook_monitor: hook_monitor,
            shutdown_started: false,
            focus_search: false,
            focus_composer: !capture,
            history_open: false,
            history_query: String::new(),
            dismissed_answer_turn_id: None,
            copied_until: None,
            last_buddy_sync: overlay_enabled.then(|| (BuddyMode::Idle, Some("SkyStrike".into()))),
            last_cursor_style_sync: overlay_enabled.then_some(initial_cursor_style),
            last_caption_banner_sync: None,
            last_timed_annotations: Vec::new(),
            last_prompt_annotations: Vec::new(),
            last_prompt_badges: Vec::new(),
            last_prompt_badge_targets: Vec::new(),
            last_prompt_scene_flags: None,
            overlay,
            overlay_visible: false,
            banner: ConfirmationBanner::Hidden,
            reported_prompt: None,
            session,
            runtime_sub,
            latest_runtime_snapshot,
            private_app_input,
            live_tts_phrase: "SkyStrike voice is ready.".into(),
            own_windows,
            tray_host,
            tray_actions,
            tray_availability,
            tray_visibility,
            tray_recording_active: false,
            last_tray_snapshot: None,
            audio_endpoints,
            gpu_adapters,
            vad_silence_threshold_db: AdaptiveEnergyVad::new(16_000).noise_floor_db(),
            echo_test_tts: "Click Submit to deploy release".into(),
            echo_test_heard: "click submit to deploy".into(),
            echo_suppressed_result: None,
            memory_note: String::new(),
            workflow_name: "find-and-jump".into(),
            workflow_source: "press Ctrl+F\nwait\ntype {{query}}\npress Enter".into(),
            workflow_fields: "query=Release checklist".into(),
            workflow_output: String::new(),
            workflow_error: None,
            workflow_bound_steps: Vec::new(),
            mcp_name_input: String::new(),
            mcp_cmd_input: String::new(),
            mcp_args_input: String::new(),
            brand_tex: None,
            pwds_tex: None,
            about_open: false,
            inspector: Default::default(),
            announce_status: std::env::var("SKYSTRIKE_LIVE_REGION").as_deref() == Ok("1"),
            command_palette: build_hud_command_palette(),
            user_aliases,
            alias_review: None,
            palette_open: false,
            palette_query: String::new(),
            palette_last_query: String::new(),
            palette_highlight: 0,
            focus_palette: false,
            reduced_motion_override: None,
            is_capture_session: capture,
            auto_resize: ViewportAutoResize::default(),
            capture_out: config.capture_out,
            capture_frames: 0,
            screenshot_requested: false,
            pending_initial_prompt: config
                .initial_prompt
                .map(|p| p.trim().to_string())
                .filter(|p| !p.is_empty())
                .map(|p| {
                    (
                        p,
                        std::time::Instant::now() + std::time::Duration::from_millis(1500),
                    )
                }),
            last_record_status_sig: String::new(),
        };
        app.evaluate_prompt("scroll down");
        app.evaluate_dsl();
        app.evaluate_workflow();
        app
    }

    fn push_policy_to_session(&self) {
        self.session.send(LiveSessionCommand::UpdatePolicy {
            mode: self.mode,
            permission: self.permission,
            private_target: self.private_target.clone(),
            show_numbers: self.show_numbers,
        });
    }

    pub fn active_view(&self) -> StudioView {
        self.view
    }

    /// Returns the latest lock-free immutable [`Arc<RuntimeSnapshot>`] published by the session.
    pub fn runtime_snapshot(&self) -> Arc<RuntimeSnapshot> {
        Arc::clone(&self.latest_runtime_snapshot)
    }

    /// Attaches an explicit [`TrayHost`] (such as a mock/in-memory tray host in tests or a
    /// platform-specific tray host) and subscribes to its availability and action streams.
    pub fn attach_tray_host(&mut self, host: Arc<dyn TrayHost>) {
        self.tray_actions = Some(host.subscribe_actions());
        self.tray_availability = Some(host.subscribe_availability());
        self.tray_visibility.set_availability(host.availability());
        self.tray_host = Some(host);
        self.last_tray_snapshot = None;
    }

    /// Returns the shared [`OwnWindows`] registry populated by the HUD and native tray host.
    pub fn own_windows(&self) -> &Arc<OwnWindows> {
        &self.own_windows
    }

    /// Returns the active [`TrayVisibilityController`] state (auto-fallback when tray is absent).
    pub fn tray_visibility(&self) -> TrayVisibilityController {
        self.tray_visibility
    }

    fn poll_tray(&mut self, ctx: &egui::Context, snap: &LiveSessionSnapshot) {
        if let Some(watcher) = &self.tray_availability {
            let current = watcher.current();
            if current != self.tray_visibility.availability() {
                self.tray_visibility.set_availability(current);
            }
        }
        let mut drained = Vec::new();
        if let Some(rx) = &self.tray_actions {
            while let Ok(action) = rx.try_recv() {
                drained.push(action);
            }
        }
        for action in drained {
            match action {
                TrayAction::ToggleHud => {
                    ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
                    ctx.send_viewport_cmd(ViewportCommand::Focus);
                }
                TrayAction::OpenConsole => {
                    self.view = StudioView::SkyProto;
                    ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
                    ctx.send_viewport_cmd(ViewportCommand::Focus);
                }
                TrayAction::PauseSession => {
                    if snap.listening {
                        self.toggle_listening(true);
                    }
                }
                TrayAction::ResumeSession => {
                    if !snap.listening {
                        self.toggle_listening(false);
                    }
                }
                TrayAction::StopSession => {
                    self.session.send(LiveSessionCommand::StopAll);
                }
                TrayAction::SetShowPlace(place) => {
                    self.tray_visibility.set_desired_place(place);
                }
                TrayAction::Quit => {
                    self.session.send(LiveSessionCommand::StopAll);
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                }
                TrayAction::StartRecording => {
                    self.tray_recording_active = true;
                    self.last_record_status_sig = "recording:active".into();
                }
                TrayAction::StopRecording => {
                    self.tray_recording_active = false;
                    self.last_record_status_sig = "recording:stopped".into();
                }
                TrayAction::ReplayHistory {
                    session_id,
                    timestamp_ms: _,
                } => {
                    self.history_open = true;
                    if let Some(turn) = snap
                        .turn_log
                        .iter()
                        .find(|t| t.id.to_string() == session_id)
                        .or_else(|| snap.turn_log.front())
                    {
                        self.composer_input = turn.transcript.clone();
                    }
                    ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
                    ctx.send_viewport_cmd(ViewportCommand::Focus);
                }
            }
        }

        if let Some(host) = &self.tray_host {
            let private_pause = snap.pending_confirmation.is_some();
            let indicator = if private_pause {
                TrayIndicator::NeedsAttention
            } else if self.tray_recording_active {
                TrayIndicator::Recording
            } else {
                TrayIndicator::Active
            };
            let status_label = if snap.pending_confirmation.is_some() {
                "Needs Confirmation".to_owned()
            } else if self.tray_recording_active {
                "Recording".to_owned()
            } else if snap.busy {
                "Working".to_owned()
            } else if snap.speaking {
                "Speaking".to_owned()
            } else if snap.listening {
                "Listening".to_owned()
            } else {
                "Ready".to_owned()
            };
            let tray_snap = TraySnapshot {
                tooltip: format!("SkyStrike · {status_label}"),
                status_label,
                indicator,
                show_place: self.tray_visibility.effective_place(),
                hud_visible: self.tray_visibility.is_hud_visible(),
                private_pause,
                session_active: snap.busy || snap.listening || snap.speaking,
                session_paused: !snap.listening && !snap.busy,
                ..TraySnapshot::default()
            };
            if self.last_tray_snapshot.as_ref() != Some(&tray_snap) {
                let _ = host.update(tray_snap.clone());
                self.last_tray_snapshot = Some(tray_snap);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn headless_session(&mut self) -> &mut LiveSessionHandle {
        &mut self.session
    }

    pub fn set_view(&mut self, view: StudioView) {
        self.view = view;
    }

    pub fn set_theme(&mut self, theme: ThemeChoice) {
        self.theme = theme;
        self.session.send(LiveSessionCommand::SetTheme(theme));
    }

    pub fn evaluate_prompt(&mut self, text: &str) {
        let ctx = InstantContext::default();
        match match_instant(text, &ctx) {
            Some(cmd) => {
                self.instant_preview = format!(
                    "Instant action (<10 µs): {}",
                    crate::session::humanize_command(&cmd)
                );
            }
            None => {
                self.instant_preview =
                    "Natural language request · choose a model to continue".to_string();
            }
        }
    }

    pub fn evaluate_dsl(&mut self) {
        let mut parser = LineParser::new(CoordinateSpace::Pixels, 1920, 1080);
        let mut results = parser.feed_chunk(&self.dsl_script);
        results.extend(parser.finish());
        let gate = SafetyGate;

        self.parsed_commands.clear();
        self.safety_decisions.clear();
        for res in results {
            match res {
                Ok(cmd) => {
                    let summary = crate::session::humanize_command(&cmd);
                    let decision = gate.evaluate_with_permission(self.mode, self.permission, &cmd);
                    self.parsed_commands.push(cmd);
                    self.safety_decisions.push((summary, decision));
                }
                Err(e) => {
                    self.safety_decisions.push((
                        format!("Command syntax error: {e}"),
                        SafetyDecision::Block {
                            reason: e.to_string(),
                        },
                    ));
                }
            }
        }
    }

    pub fn evaluate_workflow(&mut self) {
        let lines: Vec<&str> = self
            .workflow_source
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        self.workflow_bound_steps.clear();
        self.workflow_error = None;
        match compile_workflow(&self.workflow_name, &lines) {
            Ok(tpl) => {
                let mut inputs = std::collections::HashMap::new();
                for line in self.workflow_fields.lines() {
                    if let Some((k, v)) = line.split_once('=') {
                        inputs.insert(k.trim().to_string(), v.trim().to_string());
                    }
                }
                match bind_workflow(&tpl, &inputs) {
                    Ok(bound) => {
                        self.workflow_output = bound
                            .iter()
                            .enumerate()
                            .map(|(i, s)| {
                                let label = match s {
                                    BoundWorkflowStep::Action(cmd) => preview_workflow_command(cmd),
                                    BoundWorkflowStep::WaitFor { target, .. } => {
                                        format!("Wait for \"{target}\"")
                                    }
                                    BoundWorkflowStep::Expect { target, .. } => {
                                        format!("Expect \"{target}\"")
                                    }
                                };
                                format!("{}. {label}", i + 1)
                            })
                            .collect::<Vec<_>>()
                            .join("\n");
                        self.workflow_bound_steps = bound;
                    }
                    Err(e) => {
                        let msg = format!("Missing field: {e}");
                        self.workflow_error = Some(msg.clone());
                        self.workflow_output = msg;
                    }
                }
            }
            Err(e) => {
                let msg = format!("Workflow syntax issue: {e}");
                self.workflow_error = Some(msg.clone());
                self.workflow_output = msg;
            }
        }
    }

    fn is_reduced_motion(&self) -> bool {
        self.reduced_motion_override
            .unwrap_or_else(prefers_reduced_motion)
    }

    fn submit_prompt(&mut self, text: &str) {
        let clean = text.trim().to_string();
        if clean.is_empty() {
            return;
        }
        self.dismissed_answer_turn_id = None;
        self.evaluate_prompt(&clean);
        self.session.send(LiveSessionCommand::SubmitTextTurn(clean));
    }

    fn edit_history_prompt(&mut self, transcript: &str) {
        // Editing is never a submission. Keep an existing draft intact.
        if !self.composer_input.is_empty() || transcript.trim().is_empty() {
            return;
        }
        self.composer_input = transcript.to_owned();
        self.history_open = false;
        self.focus_composer = true;
    }

    fn submit_composer(&mut self) {
        let clean = std::mem::take(&mut self.composer_input);
        self.submit_prompt(&clean);
    }

    fn toggle_listening(&mut self, currently_listening: bool) {
        if currently_listening {
            self.session.send(LiveSessionCommand::SetListening(false));
        } else {
            self.session.send(LiveSessionCommand::SetListening(true));
        }
    }

    pub fn attach_egui_ctx(&self, ctx: egui::Context) {
        self.session.attach_egui_ctx(ctx);
    }
    fn toggle_overlay(&mut self) {
        self.show_numbers = !self.show_numbers;
        self.push_policy_to_session();
    }
    fn ensure_textures(&mut self, ctx: &egui::Context) {
        if self.brand_tex.is_none() && ICON_RGBA_BYTES.len() == 128 * 128 * 4 {
            let img = ColorImage::from_rgba_unmultiplied([128, 128], ICON_RGBA_BYTES);
            self.brand_tex = Some(ctx.load_texture("skystrike-brand", img, TextureOptions::LINEAR));
        }
        if self.pwds_tex.is_none()
            && let Ok(dyn_img) = image::load_from_memory(PWDS_LOGO_PNG)
        {
            let rgba = dyn_img.to_rgba8();
            let size = [rgba.width() as usize, rgba.height() as usize];
            let img = ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
            self.pwds_tex = Some(ctx.load_texture("pwds-logo", img, TextureOptions::LINEAR));
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        let ctrl_k_chord = KeyboardShortcut::new(Modifiers::COMMAND, Key::K);
        let palette_chord = KeyboardShortcut::new(Modifiers::CTRL | Modifiers::SHIFT, Key::P);
        let f1_chord = KeyboardShortcut::new(Modifiers::NONE, Key::F1);
        let pressed_palette = ctx.input_mut(|i| {
            let ctrl_k_event = i.events.iter().any(|ev| {
                matches!(
                    ev,
                    egui::Event::Key {
                        key,
                        pressed: true,
                        modifiers,
                        ..
                    } if CommandPalette::is_toggle_shortcut(*modifiers, *key)
                )
            });
            i.consume_shortcut(&ctrl_k_chord)
                || ctrl_k_event
                || i.consume_shortcut(&palette_chord)
                || i.consume_shortcut(&f1_chord)
        });
        if pressed_palette {
            self.command_palette.toggle();
            self.palette_open = self.command_palette.is_open();
            if self.palette_open {
                self.palette_query.clear();
                self.palette_last_query.clear();
                self.palette_highlight = self.command_palette.selected_index();
                self.focus_palette = true;
            } else {
                self.palette_query.clear();
                self.palette_last_query.clear();
                self.palette_highlight = 0;
                self.focus_composer = true;
            }
        }
    }

    fn desired_expanded_viewport_height(&self) -> Option<f32> {
        if self.view.is_settings() || self.history_open {
            Some(DRAWER_EXPANDED_HEIGHT)
        } else if self.switcher == Some(Switcher::Brain) || self.palette_open || self.about_open {
            Some(PICKER_EXPANDED_HEIGHT)
        } else if self.switcher == Some(Switcher::Listening) || self.setup_step.is_some() {
            Some(LISTENING_EXPANDED_HEIGHT)
        } else {
            None
        }
    }

    fn update_viewport_auto_resize(&mut self, ctx: &egui::Context) {
        if self.is_capture_session {
            return;
        }
        let current = ctx
            .input(|i| i.viewport().inner_rect.map(|r| r.size()))
            .unwrap_or_else(|| ctx.content_rect().size());
        if !current.x.is_finite() || !current.y.is_finite() || current.x <= 0.0 || current.y <= 0.0
        {
            return;
        }

        let desired = self.desired_expanded_viewport_height();
        let target_h = match (desired, self.auto_resize.restore_height) {
            (Some(min_h), None) => {
                if current.y + 1.0 >= min_h {
                    return;
                }
                let baseline = if (current.y - COMPACT_VIEWPORT_HEIGHT).abs() <= 4.0 {
                    COMPACT_VIEWPORT_HEIGHT
                } else {
                    current.y.max(MIN_VIEWPORT_HEIGHT)
                };
                self.auto_resize.restore_height = Some(baseline);
                self.auto_resize.animated_height = Some(current.y);
                min_h.max(baseline)
            }
            (Some(min_h), Some(baseline)) => min_h.max(baseline),
            (None, Some(baseline)) => baseline,
            (None, None) => return,
        };

        if self.auto_resize.active_target == Some(target_h)
            && self
                .auto_resize
                .animated_height
                .is_some_and(|h| (h - target_h).abs() <= 0.5)
        {
            return;
        }
        self.auto_resize.active_target = Some(target_h);

        let prev_h = self.auto_resize.animated_height.unwrap_or(current.y);
        let diff = target_h - prev_h;
        let dt = ctx.input(|i| i.unstable_dt).clamp(1.0 / 240.0, 0.05);
        let next_h = if self.is_reduced_motion() || diff.abs() <= 1.5 {
            target_h
        } else {
            let alpha = 1.0 - (-dt * 18.0).exp();
            let step = diff * alpha;
            let min_step = if diff > 0.0 { 1.0 } else { -1.0 };
            let stepped = if step.abs() < 1.0 {
                prev_h + min_step
            } else {
                prev_h + step
            };
            if (target_h - stepped).abs() <= 1.5 {
                target_h
            } else {
                stepped.round()
            }
        };

        self.auto_resize.animated_height = Some(next_h);
        ctx.send_viewport_cmd(ViewportCommand::InnerSize(Vec2::new(
            current.x.round(),
            next_h,
        )));

        if (next_h - target_h).abs() > 0.5 {
            ctx.request_repaint();
        } else if desired.is_none() {
            self.auto_resize.restore_height = None;
            self.auto_resize.animated_height = None;
            self.auto_resize.active_target = None;
        }
    }

    fn maybe_capture_proof(&mut self, ctx: &egui::Context) {
        let Some(out_path) = self.capture_out.clone() else {
            return;
        };
        let captured = ctx.input(|input| {
            input.events.iter().find_map(|ev| match ev {
                egui::Event::Screenshot { image, .. } => Some(Arc::clone(image)),
                _ => None,
            })
        });
        if let Some(color_img) = captured {
            if let Some(parent) = out_path.parent()
                && !parent.as_os_str().is_empty()
            {
                let _ = std::fs::create_dir_all(parent);
            }
            let raw: Vec<u8> = color_img
                .pixels
                .iter()
                .flat_map(|c| [c.r(), c.g(), c.b(), c.a()])
                .collect();
            if let Err(error) = image::save_buffer(
                &out_path,
                &raw,
                color_img.width() as u32,
                color_img.height() as u32,
                image::ColorType::Rgba8,
            ) {
                eprintln!("Failed to write {}: {error}", out_path.display());
                std::process::exit(1);
            }
            self.capture_out = None;
            ctx.send_viewport_cmd(ViewportCommand::Close);
            return;
        }
        self.capture_frames += 1;
        if self.capture_frames >= 4 && !self.screenshot_requested {
            self.screenshot_requested = true;
            ctx.send_viewport_cmd(ViewportCommand::Screenshot(egui::UserData::default()));
        }
        ctx.request_repaint();
    }
}

impl SkyStrikeApp {
    fn shutdown(&mut self) {
        if std::mem::replace(&mut self.shutdown_started, true) {
            return;
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(250);
        self.session.signal_shutdown(deadline);
        self.overlay.signal_shutdown();
        #[cfg(windows)]
        if let Some(hooks) = &self._hook_monitor {
            hooks.signal_shutdown();
        }
        self.session.wait_until(deadline);
        self.session.detach_overlay();
        if let Some(overlay) = Arc::get_mut(&mut self.overlay) {
            overlay.wait_until(deadline);
        }
        if let Some(tray) = self.tray_host.take() {
            let _ = tray.shutdown();
        }
        #[cfg(windows)]
        if let Some(hooks) = &mut self._hook_monitor {
            hooks.wait_until(deadline);
        }
    }
}
impl Drop for SkyStrikeApp {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl eframe::App for SkyStrikeApp {
    fn raw_input_hook(&mut self, _: &egui::Context, input: &mut egui::RawInput) {
        if self.capture_out.is_some() {
            // Cursor position, typing and focus must not affect capture fixtures.
            input
                .events
                .retain(|event| matches!(event, egui::Event::Screenshot { .. }));
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.shutdown();
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let previous_banner = std::mem::take(&mut self.banner);
        self.ensure_textures(&ctx);
        ctx.set_theme(theme_preference(self.theme));
        apply_studio_visuals(&ctx);
        if !crate::theme::active_fonts_ready(ui) {
            let p = palette::for_dark(ctx.global_style().visuals.dark_mode);
            egui::CentralPanel::default()
                .frame(egui::Frame::new().fill(p.canvas))
                .show(ui, |_| {});
            ctx.request_repaint();
            return;
        }
        self.handle_shortcuts(&ctx);

        self.latest_runtime_snapshot = self.runtime_sub.latest_and_mark_seen();
        let snap = self.session.snapshot_arc();
        self.poll_tray(&ctx, &snap);
        if let Some(mut modal) = self.alias_review.take()
            && !snap.busy
            && snap.operator_draft.is_none()
            && snap.pending_confirmation.is_none()
            && self.composer_input.is_empty()
        {
            use crate::palette::{ConfirmDecision, ConfirmFocus};
            let mut choice = ConfirmDecision::Pending;
            egui::Modal::new(egui::Id::new("alias-review")).show(&ctx,|ui|{
                ui.set_max_width(380.);
                ui.heading(&modal.title);
                ui.label(&modal.detail);
                ui.weak("Review and send from the workspace. Use arrow keys and Enter, or Escape to cancel.");
                for key in [Key::Escape, Key::ArrowLeft,Key::ArrowRight,Key::Enter] {
                    if ui.input_mut(|i|i.consume_key(Modifiers::NONE,key)){choice=modal.handle_key(key);break;}
                }
                ui.horizontal(|ui|{
                    if ui.selectable_label(modal.focus==ConfirmFocus::Cancel,"Cancel").clicked(){choice=ConfirmDecision::Cancelled;}
                    if ui.selectable_label(modal.focus==ConfirmFocus::Confirm,"Load draft").clicked(){choice=ConfirmDecision::Confirmed;}
                });
            });
            match choice {
                ConfirmDecision::Pending => self.alias_review = Some(modal),
                ConfirmDecision::Confirmed => self.composer_input = modal.detail,
                ConfirmDecision::Cancelled => (),
            }
        }
        if let Some((id, text)) = &snap.operator_draft
            && !snap.busy
            && !snap.listening
            && snap.private_target.is_none()
        {
            egui::Window::new("Review local task")
                .collapsible(false)
                .resizable(true)
                .show(&ctx, |ui| {
                    ui.label(format!("Draft {id}"));
                    let can_send = if crate::session::reviewable_draft(text) {
                        let response = ui.add(egui::Label::new(egui::RichText::new(text).monospace()).wrap());
                        ui.clip_rect().contains_rect(response.rect)
                    } else {
                        ui.weak("Load the complete draft into the composer to review and edit it.");
                        false
                    };
                    ui.label(format!("Review before sending · {:?} · {:?}",snap.mode,snap.permission));
                    ui.weak("Send once uses the current session, model and normal approval rules. Loading a copy leaves this task pending.");
                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(
                                self.composer_input.is_empty(),
                                egui::Button::new("Load draft"),
                            )
                            .clicked()
                        {
                            self.composer_input = text.clone();
                            self.session.send(LiveSessionCommand::ReviewDraft(None));
                        }
                        if ui.add_enabled(can_send,egui::Button::new("Send once")).clicked(){
                            self.session.send(LiveSessionCommand::RunReviewed(id.clone(),text.clone(),snap.mode,snap.permission));
                        }
                        if ui.button("Dismiss").clicked() {
                            self.session.send(LiveSessionCommand::ReviewDraft(None));
                        }
                    });
                });
        }
        if let Some((prompt, ready_at)) = self.pending_initial_prompt.clone() {
            if std::time::Instant::now() >= ready_at {
                self.pending_initial_prompt = None;
                self.session
                    .send(LiveSessionCommand::SubmitTextTurn(prompt));
            } else {
                ctx.request_repaint_after(std::time::Duration::from_millis(120));
            }
        }
        if let Ok(status_path) = std::env::var("SKYSTRIKE_RECORD_STATUS_PATH")
            && !status_path.trim().is_empty()
        {
            let sig = format!(
                "{}:{}:{}:{}",
                snap.busy,
                snap.turn_log.len(),
                snap.pending_annotations.len(),
                snap.show_numbers
            );
            if sig != self.last_record_status_sig {
                self.last_record_status_sig = sig;
                let last_reply = snap
                    .turn_log
                    .front()
                    .map(|t| {
                        t.spoken_reply
                            .as_deref()
                            .unwrap_or(t.action_summary.as_str())
                    })
                    .unwrap_or_default();
                let payload = serde_json::json!({
                    "busy": snap.busy,
                    "turns": snap.turn_log.len(),
                    "annotations": snap.pending_annotations.len(),
                    "show_numbers": snap.show_numbers,
                    "error": snap.status_message,
                    "last_reply": last_reply,
                });
                let _ = std::fs::write(&status_path, payload.to_string());
            }
        }
        let prompt_id = snap.pending_confirmation.as_ref().map(|c| c.prompt_id);

        self.show_numbers = snap.show_numbers;
        self.mode = snap.mode;
        self.permission = snap.permission;
        self.private_target = snap.private_target.clone();
        self.overlay_visible = self.show_numbers
            || !snap.pending_annotations.is_empty()
            || snap.pending_confirmation.is_some();
        if self.overlay_enabled {
            self.session.apply_overlay_effects(&self.overlay);
            if self.last_cursor_style_sync != Some(snap.cursor_style) {
                self.overlay.set_cursor_style(snap.cursor_style);
                self.last_cursor_style_sync = Some(snap.cursor_style);
            }
            let aborted = self.safety_hooks.is_aborted();
            let mut caption_banner = desired_caption_banner(&snap, aborted);
            // Keep the user's transcript steady. Show progress next to the phase.
            if !aborted
                && snap.busy
                && !snap.active_plan_steps.is_empty()
                && snap.pending_confirmation.is_none()
                && !snap.last_transcript.trim().is_empty()
                && let Some(banner) = &mut caption_banner
                && matches!(banner.header.as_str(), "Working" | "Thinking" | "Verifying")
            {
                let total = snap.active_plan_steps.len();
                let done = snap
                    .active_plan_steps
                    .iter()
                    .filter(|st| st.completed)
                    .count();
                banner.header = format!("{} · {}/{}", banner.header, (done + 1).min(total), total);
            }
            if caption_banner != self.last_caption_banner_sync {
                self.overlay.set_caption_banner(caption_banner.clone());
                self.last_caption_banner_sync = caption_banner;
            }
            let top_bar_active = snap.busy || snap.speaking || self.overlay_visible;
            self.overlay
                .set_top_bar_controls(true, snap.listening, top_bar_active);
            {
                let wake_ctx = ctx.clone();
                self.overlay
                    .set_action_waker_if_unset(move || wake_ctx.request_repaint());
            }
            let confirmation_context = overlay_confirmation_context(&snap);
            let visible_annotations = visible_overlay_annotations(&snap);
            let visible_badges = visible_overlay_badges(&snap);
            let static_annotations: &[OverlayAnnotation] = if snap.pending_confirmation.is_some() {
                visible_annotations
            } else {
                &[]
            };
            if snap.pending_confirmation.is_none() {
                if !visible_annotations.is_empty()
                    && visible_annotations != self.last_timed_annotations.as_slice()
                {
                    self.overlay.show_timed_annotations(
                        visible_annotations.to_vec(),
                        crate::draw_layer::DEFAULT_ANNOTATION_DURATION_S,
                    );
                    if let Some((tx, ty)) = annotation_focus_point(&visible_annotations[0]) {
                        let cap = visible_annotations[0]
                            .label
                            .clone()
                            .or_else(|| Some("You mean this?".into()));
                        self.overlay.fly_buddy_to(tx, ty, cap);
                    }
                    self.last_timed_annotations = visible_annotations.to_vec();
                } else if visible_annotations.is_empty() && !self.last_timed_annotations.is_empty()
                {
                    self.last_timed_annotations.clear();
                    if aborted {
                        self.overlay.clear_annotations();
                    }
                }
            }
            let (buddy_mode, buddy_caption) = desired_buddy_state(&snap, aborted);
            let should_sync_buddy = match &self.last_buddy_sync {
                Some((prev_mode, prev_cap)) => {
                    prev_cap != &buddy_caption || !buddy_modes_close(*prev_mode, buddy_mode)
                }
                None => true,
            };
            if should_sync_buddy {
                self.overlay
                    .set_buddy_mode(buddy_mode, buddy_caption.clone());
                self.last_buddy_sync = Some((buddy_mode, buddy_caption));
            }
            let prompt_active =
                snap.busy || snap.listening || snap.speaking || self.overlay_visible;
            let badges_changed = visible_badges != self.last_prompt_badges.as_slice();
            let annotations_changed = static_annotations != self.last_prompt_annotations.as_slice();
            let flags_changed = self.last_prompt_scene_flags.as_ref().is_none_or(
                |(prev_active, prev_prompt, prev_ctx)| {
                    *prev_active != prompt_active
                        || *prev_prompt != prompt_id
                        || prev_ctx.as_deref() != confirmation_context.as_deref()
                },
            );
            if badges_changed || annotations_changed || flags_changed {
                if badges_changed {
                    self.last_prompt_badges.clear();
                    self.last_prompt_badges.extend_from_slice(visible_badges);
                    self.last_prompt_badge_targets.clear();
                    self.last_prompt_badge_targets.extend(
                        visible_badges
                            .iter()
                            .filter_map(|b| snap.numbers.badge_target(b.index)),
                    );
                }
                if annotations_changed {
                    self.last_prompt_annotations.clear();
                    self.last_prompt_annotations
                        .extend_from_slice(static_annotations);
                }
                self.overlay.sync_prompt_scene(
                    static_annotations,
                    visible_badges,
                    &self.last_prompt_badge_targets,
                    prompt_active,
                    prompt_id,
                    confirmation_context.as_deref(),
                );
                self.last_prompt_scene_flags =
                    Some((prompt_active, prompt_id, confirmation_context));
            }
            let displayed = self
                .overlay
                .displayed_badge_generation()
                .filter(|&generation| {
                    !visible_badges.is_empty() && generation == snap.numbers.snapshot_generation
                });
            if displayed != snap.displayed_badge_generation {
                self.session
                    .send(LiveSessionCommand::BadgesDisplayed(displayed));
            }
            if snap.busy || snap.listening || snap.speaking || self.overlay_visible {
                ctx.request_repaint_after(std::time::Duration::from_millis(40));
            }
        }
        if ctx.input(|i| i.key_pressed(Key::Escape)) {
            if snap.pending_confirmation.is_some() {
                self.session
                    .send(LiveSessionCommand::CancelPendingConfirmation);
            } else if self.switcher.is_some() || self.palette_open || self.about_open {
                self.command_palette.close();
                self.palette_open = false;
                self.about_open = false;
                self.close_switcher();
            } else if snap.busy || snap.listening || snap.speaking {
                self.session.send(LiveSessionCommand::StopAll);
            } else if !self.composer_input.is_empty() {
                self.composer_input.clear();
            } else if self.history_open {
                self.history_open = false;
            } else if self.view.is_settings() {
                self.view = StudioView::Workspace;
            }
        }
        if prompt_id.is_some() {
            self.view = StudioView::Workspace;
            self.command_palette.close();
            self.palette_open = false;
            self.about_open = false;
            self.close_switcher();
            self.focus_composer = false;
        }
        for action in self.overlay.drain_actions() {
            use crate::overlay::OverlayAction::*;
            match action {
                ToggleTalkClicked => {
                    if snap.voice_setup.is_ready() {
                        self.toggle_listening(snap.listening);
                    } else {
                        self.toggle_switcher(Switcher::Listening);
                    }
                }
                StopClicked => self.session.send(LiveSessionCommand::StopAll),
                TopBarMoved(x, y) => self
                    .session
                    .send(LiveSessionCommand::SetTopBarPos(Some([x, y]))),
                TopBarReset => self
                    .session
                    .send(LiveSessionCommand::SetTopBarPos(Option::None)),
                // Physical F8 keyboard edge is required for confirmation; clicks never approve.
                ConfirmClicked | None | BadgeHit(_) | DragBar | DialogueNextPage => {}
                BadgeClicked(target) => self.session.send(LiveSessionCommand::ClickBadge(target)),
            }
        }

        let dark = ctx.global_style().visuals.dark_mode;
        let p = palette::for_dark(dark);
        let glass = GlassTokens::resolve(p, dark);

        if self.view.is_settings() {
            self.render_top_header(ui, p, &snap);
            self.composer_rect = Rect::NOTHING;
            self.close_switcher();
        } else if prompt_id.is_some() {
            self.close_switcher();
            self.focus_composer = false;
        }

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(if self.view == StudioView::Workspace {
                        glass.canvas
                    } else {
                        p.canvas
                    })
                    .inner_margin(if self.view == StudioView::Workspace {
                        Margin::symmetric(14, 12)
                    } else {
                        Margin::symmetric(16, 8)
                    }),
            )
            .show(ui, |ui| {
                if self.view == StudioView::Workspace {
                    self.render_companion_stage(ui, p, &snap);
                } else {
                    self.render_settings_shell(ui, p, &snap);
                }
            });

        if let Some(id) = prompt_id {
            self.switcher_rect = Rect::NOTHING;
            // A layout pass can be discarded. Wait for a subsequent frame
            // with the same fully visible banner, or the native presentation.
            if self.reported_prompt != Some(id) && !ctx.will_discard() {
                let frame = ctx.cumulative_frame_nr();
                let visible = self.banner == ConfirmationBanner::Painted(id, frame);
                let painted = visible
                    && matches!(previous_banner, ConfirmationBanner::Painted(prev, n) if prev == id && n < frame);
                if self.banner == ConfirmationBanner::Undisplayable {
                    self.session
                        .send(LiveSessionCommand::ConfirmationUndisplayable(id));
                    self.reported_prompt = Some(id);
                } else if painted
                    || (self.overlay_enabled && self.overlay.displayed_confirmation() == Some(id))
                {
                    self.session
                        .send(LiveSessionCommand::ConfirmationPresented(id));
                    self.reported_prompt = Some(id);
                } else if visible {
                    ctx.request_repaint();
                } else {
                    ctx.request_repaint_after(std::time::Duration::from_millis(100));
                }
            }
        } else if self.view == StudioView::Workspace {
            if self.composer_rect.is_positive() {
                self.render_switcher(&ctx, p, &snap);
            } else {
                ctx.request_repaint();
            }
        } else {
            self.switcher_rect = Rect::NOTHING;
        }
        if self.palette_open {
            self.render_command_palette(&ctx, p, &snap);
        }
        if self.about_open {
            self.render_about_modal(&ctx, p);
        }

        self.update_viewport_auto_resize(&ctx);
        self.maybe_capture_proof(&ctx);
    }
}

impl SkyStrikeApp {
    fn render_top_header(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        egui::Panel::top("skystrike-top-bar")
            .frame(
                egui::Frame::new()
                    .fill(p.canvas)
                    .inner_margin(Margin::symmetric(20, 8)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if let Some(tex) = &self.brand_tex {
                        ui.add(egui::Image::new(tex).fit_to_exact_size(Vec2::splat(26.)));
                    }
                    ui.label(
                        RichText::new("SkyStrike")
                            .font(font_semibold(16.))
                            .color(p.text),
                    );
                    use skystrike_core::i18n::{UiMsgKey as K, translate};
                    let locale = crate::text_measure::locale();
                    let (label, color) = if self.latest_runtime_snapshot.protected_paused {
                        (translate(locale, K::PillProtectedPaused), p.warn_text)
                    } else if s.pending_confirmation.is_some() {
                        (translate(locale, K::PillConfirmF8), p.warn_text)
                    } else if self.safety_hooks.is_aborted() {
                        ("Stopped", p.error_text)
                    } else if s.busy {
                        (
                            self.latest_runtime_snapshot
                                .action_phase
                                .map_or(translate(locale, K::PhaseThinking), |phase| {
                                    phase.label(locale)
                                }),
                            p.sky_accent,
                        )
                    } else if s.speaking {
                        ("Speaking", p.sky_accent)
                    } else if s.mic_error.is_some() {
                        ("Mic unavailable", p.error_text)
                    } else if s.listening && s.voice_setup.is_ready() {
                        (translate(locale, K::PillListening), p.accent)
                    } else {
                        (translate(locale, K::PillReady), p.ok_dot)
                    };
                    ui.add_space(4.);
                    let (dot, _) = ui.allocate_exact_size(Vec2::splat(8.), Sense::hover());
                    ui.painter().circle_filled(dot.center(), 3.5, color);
                    let status = ui
                        .label(
                            RichText::new(label)
                                .font(font_body(13.))
                                .color(p.text_secondary),
                        )
                        .on_hover_text(&s.status_message);
                    if self.announce_status {
                        ui.ctx().accesskit_node_builder(status.id, |node| {
                            node.set_live(egui::accesskit::Live::Polite);
                            node.set_label(label);
                        });
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        let settings = self.view.is_settings();
                        if ui
                            .add_enabled(
                                s.pending_confirmation.is_none(),
                                egui::Button::new(
                                    RichText::new(if settings { "Back" } else { "Settings" })
                                        .font(font_semibold(13.0))
                                        .color(p.text),
                                )
                                .fill(p.control)
                                .stroke(Stroke::new(1.0, p.border))
                                .corner_radius(CornerRadius::same(8))
                                .min_size(Vec2::new(62.0, 30.0)),
                            )
                            .clicked()
                        {
                            self.view = if settings {
                                StudioView::Workspace
                            } else {
                                StudioView::ModelsSpeech
                            };
                        }
                        // Explicit 12px gap + 1px vertical hairline separating Back from the mode segmented track.
                        ui.add_space(12.0);
                        let (div_rect, _) =
                            ui.allocate_exact_size(Vec2::new(1.0, 18.0), Sense::hover());
                        ui.painter().line_segment(
                            [div_rect.center_top(), div_rect.center_bottom()],
                            Stroke::new(1.0, p.border_strong),
                        );
                        ui.add_space(12.0);
                        // Stable, non-shapeshifting segmented track: every valid mode keeps its
                        // fixed position and label so clicking Dry-Run never mutates Guide into Drive.
                        egui::Frame::new()
                            .fill(p.panel)
                            .stroke(Stroke::new(1.0, p.border))
                            .corner_radius(CornerRadius::same(16))
                            .inner_margin(Margin::same(2))
                            .show(ui, |ui| {
                                // Inherits right-to-left shrink-wrap from header so the track fits
                                // tightly; adding Drive/Background -> Guide -> Dry-Run displays
                                // left-to-right as: Dry-Run | Guide | Drive (or Background).
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 2.0;
                                    let modes: [(AgentMode, &str); 3] =
                                        if self.private_target.is_some() {
                                            [
                                                (AgentMode::Background, "Background"),
                                                (AgentMode::Guide, "Guide"),
                                                (AgentMode::DryRun, "Dry-Run"),
                                            ]
                                        } else {
                                            [
                                                (AgentMode::Drive, "Drive"),
                                                (AgentMode::Guide, "Guide"),
                                                (AgentMode::DryRun, "Dry-Run"),
                                            ]
                                        };
                                    for (mode, label) in modes {
                                        let active = self.mode == mode;
                                        let fill = if active {
                                            p.accent_soft
                                        } else {
                                            Color32::TRANSPARENT
                                        };
                                        let stroke = if active {
                                            Stroke::new(1.0, p.accent)
                                        } else {
                                            Stroke::NONE
                                        };
                                        let fg = if active {
                                            p.accent_text
                                        } else {
                                            p.text_secondary
                                        };
                                        let btn = egui::Button::new(
                                            RichText::new(label)
                                                .font(font_semibold(12.5))
                                                .color(fg),
                                        )
                                        .fill(fill)
                                        .stroke(stroke)
                                        .corner_radius(CornerRadius::same(14))
                                        .min_size(Vec2::new(0.0, 26.0));
                                        if ui
                                            .add(btn)
                                            .on_hover_text(mode_plain_description(mode))
                                            .clicked()
                                            && !active
                                        {
                                            self.mode = mode;
                                            self.evaluate_dsl();
                                            self.push_policy_to_session();
                                        }
                                    }
                                });
                            });
                        if let Some(target) = &self.private_target {
                            ui.add_space(12.0);
                            ui.add(
                                egui::Label::new(
                                    RichText::new(format!("Private: {target}"))
                                        .font(font_body(12.5))
                                        .color(p.text_secondary),
                                )
                                .truncate(),
                            )
                            .on_hover_text(target);
                        }
                    });
                });
            });
    }

    fn render_companion_stage(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        let dark = ui.visuals().dark_mode;
        let glass = GlassTokens::resolve(p, dark);
        let available = ui.available_rect_before_wrap();
        let stage_w = available.width().min(STAGE_MAX_WIDTH);
        let rect = Rect::from_min_size(
            Pos2::new(
                available.left() + ((available.width() - stage_w) * 0.5).max(0.0),
                available.top(),
            ),
            Vec2::new(stage_w, available.height()),
        );

        let latest = s.turn_log.front().map_or(0, |t| t.id);
        let changed = latest != self.last_turn;
        if changed {
            self.last_turn = latest;
            self.dismissed_answer_turn_id = None;
        }

        let compact_height = available.height() < 252.0;
        let show_setup = self.setup_step.is_some()
            && !self.history_open
            && s.pending_confirmation.is_none()
            && !s.busy
            && !s.speaking;
        let spacious_height = available.height() >= 480.0
            && !self.history_open
            && s.pending_confirmation.is_none()
            && self.switcher.is_none();

        ui.scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| {
            ui.set_width(rect.width());
            ui.spacing_mut().item_spacing = Vec2::new(8., if compact_height { 5. } else { 8. });

            if spacious_height {
                let top_cushion = ((available.height() - 420.0) * 0.20).clamp(10.0, 72.0);
                ui.add_space(top_cushion);
            }

            if let Some(confirmation) = &s.pending_confirmation {
                self.render_confirmation_banner(ui, p, &glass, s, confirmation);
                if available.height() < 260.0 {
                    return;
                }
            }

            self.render_command_pill(ui, p, &glass, s, compact_height);

            if !show_setup
                && !compact_height
                && !self.history_open
                && s.pending_confirmation.is_none()
            {
                self.render_workspace_utility_strip(ui, p, &glass, s);
            }

            if s.busy || s.listening || s.speaking || s.voice_status().is_some() {
                self.render_live_feedback_strip(ui, p, &glass, s, dark);
            }

            if !s.queued_tasks.is_empty() {
                let (cleared, clear_rect) = render_task_queue_pill(ui, p, &glass, &s.queued_tasks);
                self.queue_clear_rect = clear_rect;
                if cleared {
                    self.session.send(LiveSessionCommand::StopAll);
                }
            } else {
                self.queue_clear_rect = Rect::NOTHING;
            }

            let has_answer_card = s.turn_log.front().is_some_and(|turn| {
                !turn.action_summary.is_empty() && self.dismissed_answer_turn_id != Some(turn.id)
            });

            let setup = (!show_setup && s.setup_visible() && !(compact_height && has_answer_card))
                || s.voice_setup.is_downloading();
            if setup {
                self.render_voice_setup_strip(ui, p, &glass, s);
            }

            egui::ScrollArea::vertical()
                .id_salt("conversation")
                .auto_shrink([false, false])
                .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded)
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    if changed {
                        ui.scroll_to_cursor(Some(Align::TOP));
                    }

                    self.render_workspace_notices(ui, p, s);

                    if self.history_open {
                        self.render_history_drawer(ui, p, &glass, s);
                        return;
                    }

                    if show_setup {
                        self.render_quick_setup(ui, p, &glass, s);
                    }

                    if has_answer_card && let Some(turn) = s.turn_log.front() {
                        self.render_answer_card(ui, p, &glass, turn, compact_height);
                    } else if !s.busy && !s.listening && s.pending_confirmation.is_none() {
                        self.render_first_try_chips(ui, p, &glass);
                    }

                    let recent_start = usize::from(has_answer_card);
                    if s.turn_log.len() > recent_start {
                        self.render_recent_turns_list(ui, p, &glass, s, recent_start);
                    } else if spacious_height && has_answer_card {
                        ui.add_space(10.0);
                        self.render_first_try_chips(ui, p, &glass);
                    }

                    if !show_setup && spacious_height && s.turn_log.len() <= 2 {
                        ui.add_space(12.0);
                        self.render_spacious_session_overview(ui, p, &glass, s);
                    }
                });
        });
    }

    fn render_confirmation_banner(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        glass: &GlassTokens,
        s: &LiveSessionSnapshot,
        confirmation: &crate::session::Confirmation,
    ) {
        egui::Frame::new()
            .fill(glass.card_bg)
            .stroke(Stroke::new(1.2, p.warn_text))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let prompt = hud_confirmation_prompt(s);
                    let font = if confirmation.is_typing {
                        font_mono(13.)
                    } else {
                        font_semibold(13.)
                    };
                    let galley = ui.painter().layout(
                        prompt.clone(),
                        font.clone(),
                        p.warn_text,
                        ui.available_width(),
                    );
                    let label = ui
                        .add(egui::Label::new(galley.clone()))
                        .on_hover_text(format!("{prompt}\n{}", confirmation.reason));
                    if self.reported_prompt != Some(confirmation.prompt_id) {
                        let ink = galley.mesh_bounds.translate(label.rect.min.to_vec2());
                        let bounds = label.rect.union(ink);
                        let complete =
                            review_glyphs_complete(ui, &font, &galley, confirmation.is_typing)
                                && ui
                                    .clip_rect()
                                    .intersect(ui.ctx().content_rect())
                                    .contains_rect(bounds);
                        if confirmation.is_typing && !complete {
                            self.banner = ConfirmationBanner::Undisplayable;
                        } else if complete && banner_visible(ui, bounds, &self.overlay) {
                            self.banner = ConfirmationBanner::Painted(
                                confirmation.prompt_id,
                                ui.ctx().cumulative_frame_nr(),
                            );
                        }
                    }
                    if ui.button("Cancel").clicked() {
                        self.session
                            .send(LiveSessionCommand::CancelPendingConfirmation);
                    }
                });
            });
    }

    fn render_command_pill(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        glass: &GlassTokens,
        s: &LiveSessionSnapshot,
        compact_height: bool,
    ) {
        let total_w = ui.available_width();
        let single_row = total_w >= 660.0;
        let reduced_motion = self.is_reduced_motion();
        let pill_border = if s.listening || s.busy {
            p.accent
        } else {
            glass.border_strong
        };
        let v_margin: i8 = if compact_height { 5 } else { 8 };
        let frame = egui::Frame::new()
            .fill(glass.pill_bg)
            .stroke(Stroke::new(1.0, pill_border))
            .corner_radius(CornerRadius::same(if single_row { 24 } else { 16 }))
            .shadow(glass.shadow)
            .inner_margin(Margin::symmetric(10, v_margin));

        let resp = frame.show(ui, |ui| {
            ui.set_width((total_w - 22.0).max(200.0));
            ui.spacing_mut().item_spacing = Vec2::new(6.0, if compact_height { 4.0 } else { 6.0 });

            if single_row {
                ui.horizontal(|ui| {
                    let drop_resp = paint_drop_mic_button(
                        ui,
                        p,
                        s,
                        self.safety_hooks.is_aborted(),
                        reduced_motion,
                    );
                    self.anchors[2] = drop_resp.rect;
                    if drop_resp.secondary_clicked() {
                        self.voice_anchor = drop_resp.rect;
                        self.toggle_switcher(Switcher::Listening);
                    } else if drop_resp.clicked() {
                        if s.voice_setup.is_ready() {
                            self.toggle_listening(s.listening);
                        } else {
                            self.voice_anchor = drop_resp.rect;
                            self.toggle_switcher(Switcher::Listening);
                        }
                    }

                    let model_label = composer_model(s);
                    let model_max_w = (total_w * 0.35).clamp(180.0, 256.0);
                    let model_w = (measure_text_width(ui, &model_label, font_semibold(12.5))
                        + 38.0)
                        .ceil()
                        .min(model_max_w);
                    let mode_label = mode_short_label(self.mode);
                    let mode_w = (measure_text_width(ui, mode_label, font_semibold(12.5)) + 30.0)
                        .ceil()
                        .max(64.0);
                    let ask_w = if s.busy || s.listening || s.speaking {
                        62.0
                    } else {
                        52.0
                    };
                    let right_cluster_w = ask_w + model_w + mode_w + 32.0 + 32.0 + 30.0;
                    let input_w = (ui.available_width() - right_cluster_w).max(116.0);

                    self.render_ask_input(ui, p, input_w);

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        self.render_pill_right_controls(ui, p, glass, s, model_max_w);
                    });
                });
            } else {
                ui.horizontal(|ui| {
                    let drop_resp = paint_drop_mic_button(
                        ui,
                        p,
                        s,
                        self.safety_hooks.is_aborted(),
                        reduced_motion,
                    );
                    self.anchors[2] = drop_resp.rect;
                    if drop_resp.secondary_clicked() {
                        self.voice_anchor = drop_resp.rect;
                        self.toggle_switcher(Switcher::Listening);
                    } else if drop_resp.clicked() {
                        if s.voice_setup.is_ready() {
                            self.toggle_listening(s.listening);
                        } else {
                            self.voice_anchor = drop_resp.rect;
                            self.toggle_switcher(Switcher::Listening);
                        }
                    }
                    let input_w = (ui.available_width() - 72.0).max(120.0);
                    self.render_ask_input(ui, p, input_w);
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if s.busy || s.listening || s.speaking {
                            if stop_pill_button(ui, p, "Stop").clicked() {
                                self.session.send(LiveSessionCommand::StopAll);
                            }
                        } else if primary_button_compact(ui, p, "Ask").clicked() {
                            self.close_switcher();
                            self.submit_composer();
                            self.focus_composer = true;
                        }
                    });
                });
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let model_max_w = (ui.available_width() - 164.0).max(140.0);
                    let model_resp = model_picker_pill(
                        ui,
                        p,
                        glass,
                        s,
                        model_max_w,
                        self.switcher == Some(Switcher::Brain),
                    );
                    self.anchor(model_resp, Switcher::Brain, 0);

                    let mode_resp = mode_pill_button(
                        ui,
                        p,
                        glass,
                        self.mode,
                        self.switcher == Some(Switcher::Mode),
                    );
                    self.anchor(mode_resp, Switcher::Mode, 1);

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        if ui
                            .add_enabled_ui(s.pending_confirmation.is_none(), |ui| {
                                icon_square_button(ui, p, glass, Icon::Settings, false, "Settings")
                            })
                            .inner
                            .clicked()
                        {
                            self.close_switcher();
                            self.view = StudioView::ModelsSpeech;
                        }
                        if icon_square_button(
                            ui,
                            p,
                            glass,
                            Icon::History,
                            self.history_open,
                            "History",
                        )
                        .clicked()
                        {
                            self.history_open = !self.history_open;
                        }
                    });
                });
            }
        });
        self.composer_rect = resp.response.rect;
    }

    fn render_workspace_utility_strip(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        glass: &GlassTokens,
        s: &LiveSessionSnapshot,
    ) {
        let total_w = ui.available_width();
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            ui.spacing_mut().interact_size.y = 28.0;

            // Always-reachable Voice & Audio popover button (works even when voice is ready).
            let voice_label = if s.voice_setup.is_ready() {
                if s.tts_muted {
                    "Voice · Muted".to_string()
                } else if s.ptt_mode {
                    "Voice · Push-to-Talk".to_string()
                } else {
                    format!("Voice · {}", s.actual_engine_label)
                }
            } else if s.text_only {
                "Voice · Text only".to_string()
            } else {
                "Voice setup".to_string()
            };
            let voice_open = self.switcher == Some(Switcher::Listening);
            let voice_btn = ui
                .add(
                    egui::Button::new(RichText::new(voice_label).font(font_body(12.0)).color(
                        if voice_open {
                            p.accent_text
                        } else {
                            p.text_secondary
                        },
                    ))
                    .fill(if voice_open {
                        glass.row_selected
                    } else {
                        glass.card_bg
                    })
                    .stroke(Stroke::new(
                        1.0,
                        if voice_open { p.accent } else { glass.border },
                    ))
                    .corner_radius(CornerRadius::same(12))
                    .min_size(Vec2::new(0.0, 28.0)),
                )
                .on_hover_text("Open microphone, trigger mode, and spoken reply controls");
            self.voice_anchor = voice_btn.rect;
            if voice_btn.clicked() {
                self.toggle_switcher(Switcher::Listening);
            }

            // Quick Numbers overlay toggle directly on the workspace.
            let numbers_label = if self.show_numbers {
                "Numbers: On"
            } else {
                "Numbers"
            };
            if ui
                .add(
                    egui::Button::new(RichText::new(numbers_label).font(font_body(12.0)).color(
                        if self.show_numbers {
                            p.accent_text
                        } else {
                            p.text_secondary
                        },
                    ))
                    .fill(if self.show_numbers {
                        glass.row_selected
                    } else {
                        glass.card_bg
                    })
                    .stroke(Stroke::new(
                        1.0,
                        if self.show_numbers {
                            p.accent
                        } else {
                            glass.border
                        },
                    ))
                    .corner_radius(CornerRadius::same(12))
                    .min_size(Vec2::new(0.0, 28.0)),
                )
                .on_hover_text("Show or hide numbered target badges on the active window")
                .clicked()
            {
                self.toggle_overlay();
            }

            if let Some(target) = &s.target_window_summary {
                ui.add(
                    egui::Label::new(
                        RichText::new(format!("Target: {target}"))
                            .font(font_body(12.0))
                            .color(p.text_secondary),
                    )
                    .truncate(),
                )
                .on_hover_text(format!("Tracked desktop window: {target}"));
            }

            if total_w >= 640.0 {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new("Right Ctrl talk · Esc×2 stop · Ctrl+K commands")
                            .font(font_body(12.0))
                            .color(p.weak_text),
                    );
                });
            }
        });
    }

    fn render_spacious_session_overview(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        glass: &GlassTokens,
        s: &LiveSessionSnapshot,
    ) {
        let (verify_label, verify_color) = verification_label(s, p);
        let target_text = s
            .target_window_summary
            .as_deref()
            .unwrap_or("Click any desktop window to target");
        let voice_text = if s.voice_setup.is_ready() {
            format!(
                "{} · {}",
                s.actual_engine_label,
                if s.ptt_mode {
                    "Push-to-Talk (Right Ctrl)"
                } else {
                    "Mic or Right Ctrl"
                }
            )
        } else {
            s.voice_setup.summary()
        };

        egui::Frame::new()
            .fill(glass.card_bg)
            .stroke(Stroke::new(1.0, glass.border))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::symmetric(14, 10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.spacing_mut().item_spacing = Vec2::new(12.0, 6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Session readiness")
                            .font(font_semibold(13.0))
                            .color(p.text),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Open Settings")
                                        .font(font_semibold(12.0))
                                        .color(p.accent_text),
                                )
                                .frame(false),
                            )
                            .clicked()
                        {
                            self.view = StudioView::ModelsSpeech;
                        }
                    });
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Model")
                            .font(font_body(12.0))
                            .color(p.weak_text),
                    );
                    ui.label(
                        RichText::new(composer_model(s))
                            .font(font_semibold(12.5))
                            .color(p.text),
                    );
                    ui.label(
                        RichText::new(format!("({verify_label})"))
                            .font(font_body(12.0))
                            .color(verify_color),
                    );
                    ui.label(RichText::new("·").font(font_body(12.0)).color(p.weak_text));
                    ui.label(
                        RichText::new("Voice")
                            .font(font_body(12.0))
                            .color(p.weak_text),
                    );
                    ui.label(
                        RichText::new(voice_text)
                            .font(font_body(12.5))
                            .color(p.text_secondary),
                    );
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Target")
                            .font(font_body(12.0))
                            .color(p.weak_text),
                    );
                    ui.label(
                        RichText::new(target_text)
                            .font(font_body(12.5))
                            .color(p.text_secondary),
                    );
                    ui.label(RichText::new("·").font(font_body(12.0)).color(p.weak_text));
                    ui.label(
                        RichText::new("Mode")
                            .font(font_body(12.0))
                            .color(p.weak_text),
                    );
                    ui.label(
                        RichText::new(format!(
                            "{} — {}",
                            mode_short_label(self.mode),
                            mode_plain_description(self.mode)
                        ))
                        .font(font_body(12.5))
                        .color(p.text_secondary),
                    );
                });
            });
    }

    fn render_ask_input(&mut self, ui: &mut egui::Ui, p: &Palette, desired_width: f32) {
        let hint = RichText::new("Ask SkyStrike...").color(p.weak_text);
        let edit = ui.add(
            egui::TextEdit::singleline(&mut self.composer_input)
                .frame(egui::Frame::NONE)
                .font(font_body(15.0))
                .text_color(p.text)
                .hint_text(hint)
                .desired_width(desired_width),
        );
        if std::mem::take(&mut self.focus_composer) && self.switcher.is_none() {
            edit.request_focus();
        }
        let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
        if enter {
            self.close_switcher();
            self.submit_composer();
            edit.request_focus();
        }
    }

    fn render_pill_right_controls(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        glass: &GlassTokens,
        s: &LiveSessionSnapshot,
        model_max_w: f32,
    ) {
        if ui
            .add_enabled_ui(s.pending_confirmation.is_none(), |ui| {
                icon_square_button(ui, p, glass, Icon::Settings, false, "Settings")
            })
            .inner
            .clicked()
        {
            self.close_switcher();
            self.view = StudioView::ModelsSpeech;
        }
        if icon_square_button(ui, p, glass, Icon::History, self.history_open, "History").clicked() {
            self.history_open = !self.history_open;
        }
        let mode_resp = mode_pill_button(
            ui,
            p,
            glass,
            self.mode,
            self.switcher == Some(Switcher::Mode),
        );
        self.anchor(mode_resp, Switcher::Mode, 1);

        let model_resp = model_picker_pill(
            ui,
            p,
            glass,
            s,
            model_max_w,
            self.switcher == Some(Switcher::Brain),
        );
        self.anchor(model_resp, Switcher::Brain, 0);

        if s.busy || s.listening || s.speaking {
            if stop_pill_button(ui, p, "Stop").clicked() {
                self.session.send(LiveSessionCommand::StopAll);
            }
        } else if primary_button_compact(ui, p, "Ask")
            .on_hover_text("Send request (Enter)")
            .clicked()
        {
            self.close_switcher();
            self.submit_composer();
            self.focus_composer = true;
        }
    }

    fn render_live_feedback_strip(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        glass: &GlassTokens,
        s: &LiveSessionSnapshot,
        dark: bool,
    ) {
        let now = ui.ctx().input(|i| i.time);
        egui::Frame::new()
            .fill(glass.card_bg)
            .stroke(Stroke::new(
                1.0,
                Color32::from_rgba_unmultiplied(p.accent.r(), p.accent.g(), p.accent.b(), 110),
            ))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                let bar_w = ui.available_width();
                let (bar_rect, _) = ui.allocate_exact_size(Vec2::new(bar_w, 5.0), Sense::hover());
                let reduced = self.is_reduced_motion();
                paint_thinking_shimmer_bar(ui.painter(), bar_rect, now, p, dark, reduced);
                if !reduced {
                    ui.ctx()
                        .request_repaint_after(std::time::Duration::from_millis(16));
                }

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    let (dot_col, status_text) = if let Some(verifying) = &s.verifying_summary {
                        (p.sky_accent, verifying.clone())
                    } else if let Some(thinking) = &s.thinking_summary {
                        let label = if !s.active_plan_steps.is_empty() {
                            let done = s.active_plan_steps.iter().filter(|st| st.completed).count();
                            let total = s.active_plan_steps.len();
                            format!("Step {}/{total} · {thinking}", (done + 1).min(total))
                        } else {
                            thinking.clone()
                        };
                        (p.accent, label)
                    } else if let Some(status) = s.scroll_status {
                        (p.accent, status.to_owned())
                    } else if s.busy {
                        (p.accent, "Working...".to_string())
                    } else if s.speaking {
                        (p.sky_accent, "Speaking...".to_string())
                    } else if let Some((_, message)) = s.voice_status() {
                        (p.accent, message.to_owned())
                    } else if s.listening {
                        (
                            p.accent,
                            if s.vad_speech_active {
                                "Hearing speech...".to_string()
                            } else {
                                "Listening...".to_string()
                            },
                        )
                    } else {
                        (p.accent, "Working...".to_string())
                    };

                    if s.listening && !s.busy && !s.speaking {
                        paint_mini_mic_waveform(
                            ui,
                            p,
                            s.vu_level_rms,
                            now,
                            self.is_reduced_motion(),
                        );
                    } else {
                        let (dot_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                        ui.painter().circle_filled(dot_rect.center(), 3.5, dot_col);
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        // Reserve the safety action before laying out arbitrary status text.
                        if stop_pill_button(ui, p, "Stop")
                            .on_hover_text("Stop now or press Esc twice")
                            .clicked()
                        {
                            self.session.send(LiveSessionCommand::StopAll);
                        }
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&status_text)
                                        .font(font_semibold(13.0))
                                        .color(p.text),
                                )
                                .truncate(),
                            )
                            .on_hover_text(status_text);
                        });
                    });
                });

                if !s.draft_paths.is_empty() && s.busy && s.thinking_summary.is_some() {
                    // Preview only. Render into the HUD, never over the real target.
                    let (w, h) = s.draft_size;
                    let scale =
                        (ui.available_width() / w.max(1) as f32).min(96.0 / h.max(1) as f32);
                    let (rect, _) = ui.allocate_exact_size(
                        egui::vec2(w as f32 * scale, h as f32 * scale),
                        egui::Sense::hover(),
                    );
                    let painter = ui.painter_at(rect);
                    painter.rect_filled(rect, 4.0, p.accent_soft);
                    for path in s.draft_paths.iter() {
                        let points = path
                            .iter()
                            .map(|&(x, y)| {
                                rect.min + egui::vec2(x as f32 * scale, y as f32 * scale)
                            })
                            .collect::<Vec<_>>();
                        if points.len() > 1 {
                            painter.add(egui::Shape::line(
                                points,
                                egui::Stroke::new(1.25, p.text_secondary),
                            ));
                        }
                    }
                }
                if !s.stream_preview.is_empty() {
                    let preview = s.stream_preview.trim_start();
                    if !preview.starts_with('<') {
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(preview)
                                .font(font_body(12.5))
                                .color(p.text_secondary),
                        );
                    }
                }
            });
    }

    fn render_voice_setup_strip(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        glass: &GlassTokens,
        s: &LiveSessionSnapshot,
    ) {
        if let Some(progress) = s.voice_setup.progress_fraction() {
            ui.add(
                egui::ProgressBar::new(progress)
                    .desired_width(ui.available_width())
                    .fill(p.accent_soft)
                    .text(s.voice_setup.summary()),
            );
        } else if s.download_error.is_none() {
            let kind = s
                .speech_engine
                .filter(|k| *k != SpeechEngineKind::Whisper)
                .unwrap_or_default();
            let bytes = s.remaining_bytes[usize::from(kind == SpeechEngineKind::Moonshine)];
            let label = if bytes == 0 {
                "Enable voice".to_string()
            } else {
                format!("Enable voice · {:.0} MB", bytes as f64 / 1e6)
            };
            egui::Frame::new()
                .fill(glass.card_bg)
                .stroke(Stroke::new(1.0, glass.border))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(12, 6))
                .show(ui, |ui| {
                    let strip_w = ui.available_width();
                    ui.horizontal(|ui| {
                        ui.spacing_mut().interact_size.y = 30.0;
                        let prompt_text = if strip_w < 540.0 {
                            "Hands-free voice"
                        } else {
                            "Speak hands-free with on-device voice"
                        };
                        let right_reserve = (measure_text_width(ui, &label, font_semibold(12.0))
                            + 86.0)
                            .min((strip_w - 96.0).max(0.0));
                        let label_max_w = (strip_w - right_reserve).max(80.0);
                        ui.allocate_ui_with_layout(
                            Vec2::new(label_max_w, 30.0),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                ui.set_max_width(label_max_w);
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(prompt_text)
                                            .font(font_body(12.5))
                                            .color(p.text_secondary),
                                    )
                                    .truncate(),
                                );
                            },
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Later")
                                            .font(font_body(12.0))
                                            .color(p.weak_text),
                                    )
                                    .frame(false)
                                    .min_size(Vec2::new(44.0, 28.0)),
                                )
                                .clicked()
                            {
                                self.session
                                    .send(LiveSessionCommand::SetOnboardingDismissed(true));
                            }
                            if quiet_pill_button(ui, p, &label, true)
                                .on_hover_text(format!(
                                    "Sets up {} locally on this computer.",
                                    engine_name(kind)
                                ))
                                .clicked()
                            {
                                self.session.send(if bytes == 0 {
                                    LiveSessionCommand::SetSpeechEngine(kind)
                                } else {
                                    LiveSessionCommand::ApproveAndStartVoiceSetup(kind)
                                });
                            }
                        });
                    });
                });
        }
    }

    fn render_first_try_chips(&mut self, ui: &mut egui::Ui, p: &Palette, glass: &GlassTokens) {
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
            ui.allocate_ui_with_layout(
                Vec2::new(24.0, 28.0),
                Layout::left_to_right(Align::Center),
                |ui| {
                    ui.label(
                        RichText::new("Try")
                            .font(font_body(12.0))
                            .color(p.weak_text),
                    );
                },
            );
            for &(prompt, tip) in FIRST_TRY_CHIPS {
                let chip = egui::Button::new(
                    RichText::new(prompt)
                        .font(font_body(12.5))
                        .color(p.text_secondary),
                )
                .fill(glass.card_bg)
                .stroke(Stroke::new(1.0, glass.border))
                .corner_radius(CornerRadius::same(14))
                .min_size(Vec2::new(0.0, 28.0));
                let draft = self.setup_step.is_some();
                if ui
                    .add_enabled(!draft || self.composer_input.is_empty(), chip)
                    .on_hover_text(if draft {
                        "Place in the input box for review"
                    } else {
                        tip
                    })
                    .clicked()
                {
                    self.close_switcher();
                    if draft {
                        self.composer_input = prompt.to_owned();
                        self.focus_composer = true;
                    } else {
                        self.submit_prompt(prompt);
                    }
                }
            }
        });
    }

    fn render_answer_card(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        glass: &GlassTokens,
        turn: &SessionTurnRecord,
        compact_height: bool,
    ) {
        let now = ui.ctx().input(|i| i.time);
        let copied_active = self.copied_until.is_some_and(|until| now < until);
        let v_pad: i8 = if compact_height { 6 } else { 11 };
        egui::Frame::new()
            .fill(glass.card_bg)
            .stroke(Stroke::new(1.0, glass.border_strong))
            .corner_radius(CornerRadius::same(14))
            .shadow(glass.shadow)
            .inner_margin(Margin::symmetric(14, v_pad))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.spacing_mut().item_spacing =
                    Vec2::new(8.0, if compact_height { 4.0 } else { 6.0 });

                let display_summary = format_answer_display(&turn.action_summary);
                let display_reply = turn
                    .spoken_reply
                    .as_deref()
                    .map(format_answer_display)
                    .filter(|r| !r.is_empty());

                let header_w = ui.available_width();
                let header_spacing = ui.spacing().item_spacing.x;
                const ANSWER_ACTIONS_W: f32 = 128.0;
                let left_w = (header_w - ANSWER_ACTIONS_W - header_spacing)
                    .max(120.0)
                    .min((header_w - ANSWER_ACTIONS_W).max(0.0));
                let row_h = if compact_height { 26.0 } else { 28.0 };
                ui.horizontal(|ui| {
                    ui.allocate_ui_with_layout(
                        Vec2::new(left_w, row_h),
                        Layout::left_to_right(Align::Center),
                        |ui| {
                            ui.set_max_width(left_w);
                            let (dot_rect, _) =
                                ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                            ui.painter().circle_filled(dot_rect.center(), 3.5, p.accent);
                            ui.label(
                                RichText::new("SkyStrike")
                                    .font(font_semibold(13.0))
                                    .color(p.text),
                            );
                            if !turn.transcript.trim().is_empty() && ui.available_width() > 24.0 {
                                ui.label(RichText::new("·").color(p.weak_text));
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&turn.transcript)
                                            .font(font_body(12.0))
                                            .color(p.weak_text),
                                    )
                                    .truncate(),
                                );
                            }
                        },
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        if icon_square_button(ui, p, glass, Icon::Close, false, "Dismiss answer")
                            .clicked()
                        {
                            self.dismissed_answer_turn_id = Some(turn.id);
                        }
                        let copy_label = if copied_active { "Copied" } else { "Copy" };
                        let copy_btn = egui::Button::new(
                            RichText::new(copy_label).font(font_semibold(12.0)).color(
                                if copied_active {
                                    p.ok_dot
                                } else {
                                    p.text_secondary
                                },
                            ),
                        )
                        .fill(if copied_active {
                            live_ok_pill_bg(p, ui.visuals().dark_mode)
                        } else {
                            glass.pill_bg
                        })
                        .stroke(Stroke::new(
                            1.0,
                            if copied_active {
                                p.ok_dot
                            } else {
                                glass.border
                            },
                        ))
                        .corner_radius(CornerRadius::same(12))
                        .min_size(Vec2::new(56.0, row_h));
                        if ui
                            .add(copy_btn)
                            .on_hover_text("Copy reply to clipboard")
                            .clicked()
                        {
                            let copy_text = display_reply
                                .clone()
                                .unwrap_or_else(|| display_summary.clone());
                            ui.ctx().copy_text(copy_text);
                            self.copied_until = Some(now + 2.0);
                        }
                    });
                });

                ui.label(
                    RichText::new(&display_summary)
                        .font(font_body(14.5))
                        .color(p.text),
                );

                if let Some(reply) = &display_reply
                    && reply != &display_summary
                {
                    ui.label(
                        RichText::new(format!("Voice: “{reply}”"))
                            .font(font_body(12.5))
                            .color(p.sky_accent),
                    );
                }

                let caption = format_turn_caption(turn);
                let speed_badge = turn_speed_badge(turn);
                if speed_badge.is_some() || !caption.is_empty() {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                        if let Some(badge) = &speed_badge {
                            render_turn_speed_badge(ui, p, badge);
                        }
                        if !caption.is_empty() {
                            ui.label(
                                RichText::new(caption)
                                    .font(font_body(12.0))
                                    .color(p.weak_text),
                            )
                            .on_hover_text(&turn.attribution_line);
                        }
                    });
                }
            });
    }

    fn render_recent_turns_list(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        glass: &GlassTokens,
        s: &LiveSessionSnapshot,
        start_idx: usize,
    ) {
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Recent")
                    .font(font_semibold(12.0))
                    .color(p.weak_text),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("View all")
                                .font(font_body(12.0))
                                .color(p.text_secondary),
                        )
                        .frame(false),
                    )
                    .clicked()
                {
                    self.history_open = true;
                }
            });
        });

        const RUN_AGAIN_W: f32 = 74.0;
        let mut replay_prompt: Option<String> = None;
        for turn in s.turn_log.iter().skip(start_idx).take(4) {
            let summary_preview = format_bounded_history_summary(&turn.action_summary, 160);
            let speed_badge = turn_speed_badge(turn);
            let row_resp = egui::Frame::new()
                .fill(glass.pill_bg)
                .stroke(Stroke::new(1.0, glass.border))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let row_w = ui.available_width();
                    let spacing = ui.spacing().item_spacing.x;
                    let run_again_w = RUN_AGAIN_W
                        .max(measure_text_width(ui, "Run again", font_body(12.0)).ceil() + 12.0);
                    let badge_w = speed_badge.as_ref().map_or(0.0, |badge| {
                        measure_text_width(ui, &badge.label, font_semibold(12.0)).ceil() + 20.0
                    });
                    let show_inline_badge = speed_badge.is_some()
                        && row_w - run_again_w - badge_w - spacing * 2.0 >= 140.0;
                    let right_w = if show_inline_badge {
                        run_again_w + badge_w + spacing
                    } else {
                        run_again_w
                    };
                    let left_w = (row_w - right_w - spacing)
                        .max(120.0)
                        .min((row_w - right_w).max(0.0));
                    ui.horizontal(|ui| {
                        ui.allocate_ui_with_layout(
                            Vec2::new(left_w, 22.0),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                ui.set_max_width(left_w);
                                let mut job = egui::text::LayoutJob::default();
                                job.append(
                                    &turn.transcript,
                                    0.0,
                                    egui::TextFormat::simple(font_semibold(12.5), p.text),
                                );
                                if !summary_preview.is_empty() {
                                    job.append(
                                        " — ",
                                        0.0,
                                        egui::TextFormat::simple(font_body(12.0), p.weak_text),
                                    );
                                    job.append(
                                        &summary_preview,
                                        0.0,
                                        egui::TextFormat::simple(font_body(12.0), p.text_secondary),
                                    );
                                }
                                ui.add(egui::Label::new(job).truncate());
                            },
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Run again")
                                            .font(font_body(12.0))
                                            .color(p.accent_text),
                                    )
                                    .frame(false),
                                )
                                .clicked()
                            {
                                replay_prompt = Some(turn.transcript.clone());
                            }
                            if show_inline_badge && let Some(badge) = &speed_badge {
                                render_turn_speed_badge(ui, p, badge);
                            }
                        });
                    });
                });
            let _ = row_resp;
        }
        if let Some(prompt) = replay_prompt {
            self.submit_prompt(&prompt);
        }
    }

    fn render_history_drawer(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        glass: &GlassTokens,
        s: &LiveSessionSnapshot,
    ) {
        let mut replay_prompt: Option<String> = None;
        let mut edit_prompt: Option<String> = None;
        egui::Frame::new()
            .fill(glass.card_bg)
            .stroke(Stroke::new(1.0, glass.border_strong))
            .corner_radius(CornerRadius::same(14))
            .inner_margin(Margin::symmetric(12, 10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.spacing_mut().item_spacing.y = 5.0;
                ui.horizontal(|ui| {
                    ui.spacing_mut().interact_size.y = 30.0;
                    centered_label_h(ui, 30.0, "History", font_semibold(14.0), p.text);
                    let filter_w = (ui.available_width() - 42.0).max(120.0);
                    singleline_input_30(
                        ui,
                        &mut self.history_query,
                        "Filter recent turns...",
                        filter_w,
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if icon_square_button(ui, p, glass, Icon::Close, false, "Close history")
                            .clicked()
                        {
                            self.history_open = false;
                        }
                    });
                });
                let needle = self.history_query.trim().to_ascii_lowercase();
                let mut shown = 0usize;
                for turn in &s.turn_log {
                    let display_summary = format_answer_display(&turn.action_summary);
                    if !needle.is_empty()
                        && !turn.transcript.to_ascii_lowercase().contains(&needle)
                        && !display_summary.to_ascii_lowercase().contains(&needle)
                        && !turn.action_summary.to_ascii_lowercase().contains(&needle)
                    {
                        continue;
                    }
                    if shown > 0 {
                        let sep_w = ui.available_width();
                        let (sep_rect, _) =
                            ui.allocate_exact_size(Vec2::new(sep_w, 1.0), Sense::hover());
                        ui.painter().hline(
                            sep_rect.x_range(),
                            sep_rect.center().y,
                            Stroke::new(1.0, glass.border),
                        );
                    }
                    shown += 1;
                    // Flat borderless tonal row (no nested bordered card inside History drawer).
                    egui::Frame::new()
                        .fill(Color32::TRANSPARENT)
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(4, 5))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.spacing_mut().item_spacing.y = 3.0;
                            let row_w = ui.available_width();
                            let spacing = ui.spacing().item_spacing.x;
                            const HISTORY_RUN_AGAIN_W: f32 = 88.0;
                            let right_w = HISTORY_RUN_AGAIN_W.max(
                                measure_text_width(ui, "Run again", font_semibold(12.0)).ceil()
                                    + 26.0,
                            ) + measure_text_width(ui, "Edit", font_semibold(12.0))
                                .ceil()
                                + 26.0
                                + spacing;
                            let left_w = (row_w - right_w - spacing)
                                .max(120.0)
                                .min((row_w - right_w).max(0.0));
                            ui.horizontal(|ui| {
                                ui.allocate_ui_with_layout(
                                    Vec2::new(left_w, 26.0),
                                    Layout::left_to_right(Align::Center),
                                    |ui| {
                                        ui.set_max_width(left_w);
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(&turn.transcript)
                                                    .font(font_semibold(13.0))
                                                    .color(p.text),
                                            )
                                            .truncate(),
                                        );
                                    },
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if compact_pill_button(ui, p, "Run again", false).clicked() {
                                        replay_prompt = Some(turn.transcript.clone());
                                    }
                                    let enabled = self.composer_input.is_empty()
                                        && !turn.transcript.trim().is_empty();
                                    if compact_pill_button_enabled(ui, p, "Edit", false, enabled)
                                        .on_hover_text("Correct this request before sending")
                                        .on_disabled_hover_text("Finish your current draft first")
                                        .clicked()
                                    {
                                        edit_prompt = Some(turn.transcript.clone());
                                    }
                                });
                            });
                            let bounded_summary =
                                format_bounded_history_summary(&turn.action_summary, 240);
                            if !bounded_summary.is_empty() {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&bounded_summary)
                                            .font(font_body(12.5))
                                            .color(p.text_secondary),
                                    )
                                    .wrap(),
                                );
                            }
                            let caption = format_turn_caption(turn);
                            let speed_badge = turn_speed_badge(turn);
                            if speed_badge.is_some() || !caption.is_empty() {
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                                    if let Some(badge) = &speed_badge {
                                        render_turn_speed_badge(ui, p, badge);
                                    }
                                    if !caption.is_empty() {
                                        ui.label(
                                            RichText::new(caption)
                                                .font(font_body(12.0))
                                                .color(p.weak_text),
                                        )
                                        .on_hover_text(&turn.attribution_line);
                                    }
                                });
                            }
                        });
                }
                if shown == 0 {
                    ui.label(
                        RichText::new(if s.turn_log.is_empty() {
                            "No turns yet. Ask SkyStrike anything above."
                        } else {
                            "No matching turns."
                        })
                        .font(font_body(12.5))
                        .color(p.weak_text),
                    );
                }
            });
        if let Some(prompt) = edit_prompt {
            self.edit_history_prompt(&prompt);
        } else if let Some(prompt) = replay_prompt {
            self.history_open = false;
            self.submit_prompt(&prompt);
        }
    }

    fn render_workspace_notices(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        s: &LiveSessionSnapshot,
    ) {
        if let Some(error) = &s.hook_error {
            ui.colored_label(
                p.error_text,
                "Safety shortcuts unavailable. Use Dry-Run or restart SkyStrike.",
            )
            .on_hover_text(error);
        }
        if let Some(error) = &s.mic_error {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(
                    p.error_text,
                    "Microphone unavailable. Check your input and access.",
                )
                .on_hover_text(error);
                if ui.button("Microphone settings").clicked() {
                    #[cfg(windows)]
                    let _ = std::process::Command::new("explorer.exe")
                        .arg("ms-settings:privacy-microphone")
                        .spawn();
                }
                if ui.button("Retry").clicked() {
                    self.session.send(LiveSessionCommand::RunSafeVoiceCheck);
                }
            });
        }
        // Keep recovery controls available even when the notice is already in the answer.
        self.connection_notice(ui, p, s);
        if let Some(e) = &s.download_error {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(p.warn_text, e);
                if ui.button("Retry setup").clicked() {
                    self.session.send(LiveSessionCommand::RetryVoiceSetup);
                }
            });
        }
        if s.safe_check {
            ui.add(
                egui::ProgressBar::new(s.vu_level_rms.clamp(0., 1.))
                    .text("Say “Scroll down” · Microphone test only"),
            );
        } else if let Some(result) = &s.check_result {
            ui.label(RichText::new(result).color(p.text_secondary));
        }
        if [
            "Could not",
            "Reconnecting microphone",
            "I didn't hear",
            "Didn't catch",
            "Recording limit",
            "Session failed",
            "Choose a listening engine",
            "Private window unavailable",
            "Clear the private target",
            "Private target cleared",
        ]
        .iter()
        .any(|prefix| s.status_message.starts_with(prefix))
            || s.show_numbers
                && s.numbers.badges.is_empty()
                && s.status_message.starts_with("I can't see")
        {
            ui.colored_label(p.warn_text, &s.status_message);
        }
    }

    fn toggle_switcher(&mut self, switcher: Switcher) {
        let was_open = self.switcher == Some(switcher);
        self.close_switcher();
        if !was_open {
            if switcher == Switcher::Brain {
                self.search.clear();
                self.picker_last_query.clear();
                self.picker_highlight = 0;
                self.focus_search = true;
            }
            self.switcher = Some(switcher);
        }
    }

    fn anchor(&mut self, r: egui::Response, switcher: Switcher, index: usize) {
        self.anchors[index] = r.rect;
        if r.clicked() {
            self.toggle_switcher(switcher);
        }
    }

    fn close_switcher(&mut self) {
        if let Some(kind) = self.switcher.take() {
            if kind == Switcher::Brain {
                self.search.clear();
                self.custom_id.clear();
                self.provider_key_input.clear();
                self.focus_search = false;
            }
            self.focus_composer = true;
        }
    }

    fn pick(&mut self, pin: PinnedModel, disclosed_destination: Option<String>) {
        self.session.send(LiveSessionCommand::PickModel {
            pin,
            disclosed_destination,
        });
        self.close_switcher();
    }

    fn instant_only(&mut self) {
        self.session.send(LiveSessionCommand::SelectActiveModel {
            route: None,
            model_id: None,
            base_url: None,
        });
        self.close_switcher();
    }

    fn connection_notice(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        if self.switcher == Some(Switcher::Brain) {
            return;
        }
        let model = s.selection();
        if !s.allows(model) {
            let note = if model.effective_locality() == ModelLocality::Unknown {
                "This model may send your prompt and window context to a remote server."
            } else {
                DISCLOSURE
            };
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(note)
                        .font(font_body(12.))
                        .color(p.text_secondary),
                );
                self.consent_button(ui, s);
            });
        }
        if let Some(notice) = &s.provider_notice {
            ui.horizontal_wrapped(|ui| {
                let failed = matches!(
                    s.active_model.verification,
                    Verification::ConnectedUnverifiedModel { .. }
                        | Verification::AuthFailed(_)
                        | Verification::ModelUnavailable(_)
                        | Verification::Offline(_)
                );
                if self.view.is_settings()
                    || !s
                        .turn_log
                        .front()
                        .is_some_and(|turn| &turn.action_summary == notice)
                {
                    ui.colored_label(
                        if failed {
                            p.warn_text
                        } else {
                            p.text_secondary
                        },
                        notice,
                    );
                }
                if failed
                    && let Some(previous) = &s.previous_model
                    && ui
                        .button("Switch back")
                        .on_hover_text(previous.display_summary())
                        .clicked()
                {
                    self.session.send(LiveSessionCommand::SwitchBack);
                }
                if self.view == StudioView::Workspace && ui.button("Choose model").clicked() {
                    self.search.clear();
                    self.focus_search = true;
                    self.switcher = Some(Switcher::Brain);
                }
            });
        }
    }

    fn consent_button(&self, ui: &mut egui::Ui, s: &LiveSessionSnapshot) {
        if let Some(r) = s.selection().route
            && ui
                .button(format!("Allow {}", provider_name(r)))
                .on_hover_text(format!(
                    "{DISCLOSURE}\n{}",
                    crate::session::destination(s.selection())
                ))
                .clicked()
        {
            self.session
                .send(LiveSessionCommand::AcknowledgeCloudDisclosure(
                    crate::session::destination(s.selection()),
                ));
        }
    }

    fn render_mic_engine_status_strip(
        &self,
        ui: &mut egui::Ui,
        p: &Palette,
        s: &LiveSessionSnapshot,
    ) {
        let mic = active_microphone_info(s.microphone.as_deref(), &self.audio_endpoints);
        let vu_fraction = mic_signal_meter_fraction(s.vu_level_rms, s.vu_dbfs);
        let dbfs_text = format_mic_dbfs(s.vu_dbfs);
        let (signal_label, signal_color) = if s.mic_error.is_some() {
            ("Mic unavailable", p.error_text)
        } else if s.vad_speech_active {
            ("Speech detected", p.ok_dot)
        } else if s.listening {
            ("Mic live", p.sky_accent)
        } else {
            ("Mic standby", p.weak_text)
        };
        let strip_bg = if s.vad_speech_active || s.mic_error.is_some() {
            p.surface
        } else {
            p.canvas
        };

        // Flat inset telemetry strip (no nested bordered card inside Settings).
        egui::Frame::new()
            .fill(strip_bg)
            .stroke(Stroke::NONE)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
                let inner_w = ui.available_width().max(160.0);
                ui.set_width(inner_w);
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 5.0);

                // Row 1: Live Mic Signal, VU level bar, and dBFS readout.
                let sig_font = font_semibold(12.0);
                let dbfs_font = font_mono(12.0);
                let dbfs_w = measure_text_width(ui, "-96.0 dBFS", dbfs_font.clone())
                    .max(measure_text_width(ui, &dbfs_text, dbfs_font.clone()))
                    .ceil()
                    + 4.0;
                let item_gap = ui.spacing().item_spacing.x;
                let fixed_w = 8.0
                    + item_gap
                    + measure_text_width(ui, signal_label, sig_font.clone()).ceil()
                    + item_gap
                    + item_gap
                    + dbfs_w
                    + 8.0;
                let inline_bar_w = inner_w - fixed_w;
                let dbfs_color = if s.vad_speech_active {
                    p.ok_dot
                } else if s.listening {
                    p.text
                } else {
                    p.text_secondary
                };

                if inline_bar_w >= 80.0 {
                    ui.horizontal(|ui| {
                        let (dot_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                        ui.painter()
                            .circle_filled(dot_rect.center(), 3.5, signal_color);
                        ui.label(
                            RichText::new(signal_label)
                                .font(sig_font)
                                .color(signal_color),
                        );
                        paint_vu_level_bar(
                            ui,
                            p,
                            inline_bar_w,
                            vu_fraction,
                            s.vu_dbfs,
                            s.vad_speech_active,
                            s.listening,
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(RichText::new(&dbfs_text).font(dbfs_font).color(dbfs_color));
                        });
                    });
                } else {
                    ui.horizontal_wrapped(|ui| {
                        let (dot_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                        ui.painter()
                            .circle_filled(dot_rect.center(), 3.5, signal_color);
                        ui.label(
                            RichText::new(signal_label)
                                .font(sig_font)
                                .color(signal_color),
                        );
                        ui.label(RichText::new("·").font(font_body(12.0)).color(p.weak_text));
                        ui.label(RichText::new(&dbfs_text).font(dbfs_font).color(dbfs_color));
                    });
                    paint_vu_level_bar(
                        ui,
                        p,
                        inner_w,
                        vu_fraction,
                        s.vu_dbfs,
                        s.vad_speech_active,
                        s.listening,
                    );
                }

                // Row 2: Active microphone name with Windows Default vs Explicit Device highlight.
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                    ui.label(
                        RichText::new("Active mic")
                            .font(font_body(12.0))
                            .color(p.weak_text),
                    );
                    ui.add(
                        egui::Label::new(
                            RichText::new(mic.device_name)
                                .font(font_semibold(12.5))
                                .color(if mic.available { p.text } else { p.error_text }),
                        )
                        .wrap(),
                    );
                    let dark = ui.visuals().dark_mode;
                    let (badge_bg, badge_fg, badge_border) = if mic.is_windows_default {
                        (
                            if dark { p.sky_soft } else { p.surface },
                            p.sky_accent,
                            p.sky_accent,
                        )
                    } else if mic.available {
                        (
                            if dark { p.accent_soft } else { p.surface },
                            p.accent_text,
                            p.accent,
                        )
                    } else {
                        (p.surface, p.error_text, p.error_text)
                    };
                    inline_tag_pill(ui, mic.source_badge, badge_bg, badge_fg, badge_border);
                });

                // Subtle hairline divider between mic health and active engine telemetry.
                let (sep_rect, _) = ui.allocate_exact_size(Vec2::new(inner_w, 1.0), Sense::hover());
                ui.painter().rect_filled(sep_rect, 0.0, p.border);

                // Row 3: Active recognizer, accelerator, and last transcription speed.
                let engine_label = if s.actual_engine_label.trim().is_empty() {
                    "Text only"
                } else {
                    s.actual_engine_label.as_str()
                };
                let (accel_label, accel_color) = if !s.actual_accelerator_label.trim().is_empty() {
                    (s.actual_accelerator_label.as_str(), p.sky_accent)
                } else if s.text_only || engine_label == "Text only" {
                    ("Off", p.weak_text)
                } else {
                    (s.accelerator.unwrap_or_default().label(), p.text_secondary)
                };
                let (speed_label, speed_color) = match s.last_transcribe_ms {
                    Some(ms) => {
                        let col = if ms <= 350 {
                            p.ok_dot
                        } else if ms <= 1200 {
                            p.text
                        } else {
                            p.warn_text
                        };
                        (format!("{ms} ms"), col)
                    }
                    None => ("No runs yet".to_string(), p.weak_text),
                };

                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                    ui.label(
                        RichText::new("Engine")
                            .font(font_body(12.0))
                            .color(p.weak_text),
                    );
                    ui.label(
                        RichText::new(engine_label)
                            .font(font_semibold(12.0))
                            .color(p.text),
                    );
                    ui.label(RichText::new("·").font(font_body(12.0)).color(p.weak_text));
                    ui.label(
                        RichText::new("Accelerator")
                            .font(font_body(12.0))
                            .color(p.weak_text),
                    );
                    ui.label(
                        RichText::new(accel_label)
                            .font(font_semibold(12.0))
                            .color(accel_color),
                    );
                    ui.label(RichText::new("·").font(font_body(12.0)).color(p.weak_text));
                    ui.label(
                        RichText::new("Last transcription")
                            .font(font_body(12.0))
                            .color(p.weak_text),
                    );
                    ui.label(
                        RichText::new(speed_label)
                            .font(font_mono(12.0))
                            .color(speed_color),
                    );
                });
            });
    }

    fn render_live_websocket_row(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        s: &LiveSessionSnapshot,
    ) {
        let dark = ui.visuals().dark_mode;
        let inner_w = ui.available_width().max(160.0);
        let (top_sep, _) = ui.allocate_exact_size(Vec2::new(inner_w, 1.0), Sense::empty());
        ui.painter().rect_filled(top_sep, 0.0, p.border);
        ui.scope(|ui| {
            ui.set_width(inner_w);
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 3.0);

            if s.live_stream_available {
                let transport = s.live_stream_transport_label.trim();
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Live Voice+Vision (Turbo)")
                            .font(font_semibold(12.5))
                            .color(p.text),
                    );

                    let toggle_label = if s.live_stream_enabled {
                        "Live WebSocket: On"
                    } else {
                        "Enable Live WebSocket"
                    };
                    if compact_pill_button(ui, p, toggle_label, s.live_stream_enabled)
                        .on_hover_text(
                            "Stream microphone audio and screen frames directly over WebSocket for ~1 s voice+vision turns",
                        )
                        .clicked()
                    {
                        self.session.send(LiveSessionCommand::SetLiveStreamEnabled(
                            !s.live_stream_enabled,
                        ));
                    }

                    if s.live_stream_connected {
                        let pill_text = if transport.is_empty() {
                            "Connected".to_string()
                        } else if transport.starts_with("Connected") {
                            transport.to_string()
                        } else {
                            format!("Connected · {transport}")
                        };
                        let pill_bg = live_ok_pill_bg(p, dark);
                        compact_dot_pill(ui, &pill_text, p.ok_dot, pill_bg, p.ok_dot, p.ok_dot);
                    } else if s.live_stream_enabled {
                        let status = if transport.is_empty() {
                            "Armed · connects on listen".to_string()
                        } else {
                            format!("Armed · {transport}")
                        };
                        let pill_bg = if dark { p.sky_soft } else { p.surface };
                        inline_tag_pill(ui, &status, pill_bg, p.sky_accent, p.sky_accent);
                    } else if !transport.is_empty() {
                        ui.label(
                            RichText::new(format!("{transport} · ~1 s mode ready"))
                                .font(font_body(12.0))
                                .color(p.weak_text),
                        );
                    }
                });
            } else {
                let mut job = egui::text::LayoutJob::default();
                job.append(
                    "Live Voice+Vision (Turbo)",
                    0.0,
                    egui::TextFormat::simple(font_semibold(12.0), p.text),
                );
                job.append(
                    " · ",
                    0.0,
                    egui::TextFormat::simple(font_body(12.0), p.weak_text),
                );
                job.append(
                    LIVE_WEBSOCKET_UNAVAILABLE_CAPTION,
                    0.0,
                    egui::TextFormat::simple(font_body(12.0), p.text_secondary),
                );
                ui.add(egui::Label::new(job).wrap());
            }
        });
        let (bot_sep, _) = ui.allocate_exact_size(Vec2::new(inner_w, 1.0), Sense::empty());
        ui.painter().rect_filled(bot_sep, 0.0, p.border);
    }

    fn render_speech_engine_cards(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        s: &LiveSessionSnapshot,
    ) {
        let avail_w = ui.available_width().max(180.0);
        let gap = 10.0;
        if avail_w >= 520.0 {
            let col_w = ((avail_w - gap) * 0.5).floor();
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                ui.allocate_ui_with_layout(
                    Vec2::new(col_w, 0.0),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.set_width(col_w);
                        self.render_speech_engine_card(
                            ui,
                            p,
                            s,
                            SpeechEngineKind::ParakeetV3,
                            s.remaining_bytes[0],
                            true,
                        );
                    },
                );
                ui.allocate_ui_with_layout(
                    Vec2::new(col_w, 0.0),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.set_width(col_w);
                        self.render_speech_engine_card(
                            ui,
                            p,
                            s,
                            SpeechEngineKind::Moonshine,
                            s.remaining_bytes[1],
                            true,
                        );
                    },
                );
            });
        } else {
            self.render_speech_engine_card(
                ui,
                p,
                s,
                SpeechEngineKind::ParakeetV3,
                s.remaining_bytes[0],
                false,
            );
            ui.add_space(6.0);
            self.render_speech_engine_card(
                ui,
                p,
                s,
                SpeechEngineKind::Moonshine,
                s.remaining_bytes[1],
                false,
            );
        }
    }

    fn render_speech_engine_card(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        s: &LiveSessionSnapshot,
        kind: SpeechEngineKind,
        remaining_bytes: u64,
        side_by_side: bool,
    ) {
        let active = !s.text_only && s.actual_engine_label == engine_name(kind);
        let (badge_text, badge_bg, badge_fg, badge_border, description, use_label) = match kind {
            SpeechEngineKind::ParakeetV3 => (
                "Recommended",
                p.accent,
                p.accent_ink,
                p.accent,
                "Local speech recognition with automatic punctuation. Use the microphone test to check your setup.",
                "Use Parakeet V3",
            ),
            SpeechEngineKind::Moonshine => (
                "CPU Lightweight Fallback",
                p.control,
                p.text_secondary,
                p.border,
                "CPU lightweight fallback (~58 MB) for low-RAM or constrained machines.",
                "Use Moonshine Base",
            ),
            SpeechEngineKind::Whisper => (
                "Local Server",
                p.control,
                p.text_secondary,
                p.border,
                "Multilingual Whisper via local server.",
                "Use Whisper",
            ),
        };

        let fill = if active { p.accent_soft } else { p.surface };
        let border = if active {
            p.accent
        } else {
            Color32::TRANSPARENT
        };
        let stroke_w = if active { 1.25 } else { 0.0 };

        egui::Frame::new()
            .fill(fill)
            .stroke(Stroke::new(stroke_w, border))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::symmetric(12, 9))
            .show(ui, |ui| {
                let inner_w = ui.available_width().max(140.0);
                ui.set_width(inner_w);
                if side_by_side {
                    ui.set_min_height(92.0);
                }
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);

                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(engine_name(kind))
                            .font(font_semibold(13.5))
                            .color(p.text),
                    );
                    inline_tag_pill(ui, badge_text, badge_bg, badge_fg, badge_border);
                });

                ui.add(
                    egui::Label::new(
                        RichText::new(description)
                            .font(font_body(12.0))
                            .color(p.text_secondary),
                    )
                    .wrap(),
                );

                ui.horizontal_wrapped(|ui| {
                    if active {
                        let (dot_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                        ui.painter().circle_filled(dot_rect.center(), 3.5, p.ok_dot);
                        ui.label(
                            RichText::new("Active")
                                .font(font_semibold(12.0))
                                .color(p.ok_dot),
                        );
                        ui.label(
                            RichText::new("· Installed locally")
                                .font(font_body(12.0))
                                .color(p.weak_text),
                        );
                    } else {
                        let button_label = if remaining_bytes > 0 {
                            format!("Download · {:.0} MB", remaining_bytes as f64 / 1e6)
                        } else {
                            use_label.to_string()
                        };
                        if ui
                            .add_enabled_ui(!s.voice_setup.is_downloading(), |ui| {
                                quiet_pill_button(ui, p, &button_label, false)
                            })
                            .inner
                            .on_hover_text(
                                "Includes missing ONNX Runtime, Silero VAD and speech model files",
                            )
                            .clicked()
                        {
                            self.session.send(if remaining_bytes > 0 {
                                LiveSessionCommand::ApproveAndStartVoiceSetup(kind)
                            } else {
                                LiveSessionCommand::SetSpeechEngine(kind)
                            });
                            self.close_switcher();
                        }
                        let size_note = if remaining_bytes > 0 {
                            "On-device install"
                        } else {
                            "Installed locally"
                        };
                        ui.label(
                            RichText::new(size_note)
                                .font(font_body(12.0))
                                .color(p.weak_text),
                        );
                    }
                });
            });
    }

    fn render_switcher(&mut self, ctx: &egui::Context, p: &Palette, s: &LiveSessionSnapshot) {
        let Some(kind) = self.switcher else {
            self.switcher_rect = Rect::NOTHING;
            return;
        };
        let dark = ctx.global_style().visuals.dark_mode;
        let glass = GlassTokens::resolve(p, dark);
        let screen = ctx.content_rect().shrink(8.0);

        let popup_rect = match kind {
            Switcher::Brain => self.render_t3_model_picker_popover(ctx, p, &glass, s, screen),
            Switcher::Mode => self.render_mode_popover(ctx, p, &glass, screen),
            Switcher::Listening => self.render_voice_popover(ctx, p, &glass, s, screen),
        };

        self.switcher_rect = popup_rect;
        if !egui::Popup::is_any_open(ctx)
            && ctx.input(|i| {
                i.pointer.any_pressed()
                    && i.pointer.interact_pos().is_some_and(|pos| {
                        !popup_rect.contains(pos)
                            && !self.anchors.iter().any(|rect| rect.contains(pos))
                            && !self.voice_anchor.contains(pos)
                    })
            })
        {
            self.close_switcher();
        }
    }

    fn render_t3_model_picker_popover(
        &mut self,
        ctx: &egui::Context,
        p: &Palette,
        glass: &GlassTokens,
        s: &LiveSessionSnapshot,
        screen: Rect,
    ) -> Rect {
        let anchor = if self.anchors[0].is_positive() {
            self.anchors[0]
        } else {
            self.composer_rect
        };
        let width = 446.0f32.min((screen.width() - 4.0).max(268.0));
        let space_below = (screen.bottom() - anchor.bottom() - 8.0).max(0.0);
        let space_above = (anchor.top() - screen.top() - 8.0).max(0.0);
        let open_below = space_below >= 180.0 || space_below >= space_above;
        let avail_h = if open_below { space_below } else { space_above };
        let max_height = avail_h.clamp(170.0, 446.0).min(screen.height());

        let x = anchor
            .left()
            .clamp(screen.left(), (screen.right() - width).max(screen.left()));
        let y = if open_below {
            (anchor.bottom() + 8.0).min((screen.bottom() - max_height).max(screen.top()))
        } else {
            (anchor.top() - 8.0 - max_height).max(screen.top())
        };

        if self.search != self.picker_last_query {
            self.picker_last_query = self.search.clone();
            self.picker_highlight = 0;
        }

        let q = normalized_search(&self.search);
        let favorites = picker_favorites(s, &self.search);
        let groups = picker_groups(s, &self.search);
        let show_instant = !self.picker_favorites_only
            && (q.is_empty() || "instant commands only local".contains(q.as_str()));

        // Build flat keyboard-navigable index so ArrowUp/ArrowDown + Enter work smoothly.
        #[derive(Clone)]
        enum PickerNavItem {
            Model(PinnedModel),
            Instant,
        }
        let mut nav_items: Vec<PickerNavItem> = Vec::new();
        if self.picker_favorites_only {
            for pin in &favorites {
                nav_items.push(PickerNavItem::Model(pin.clone()));
            }
        } else {
            for (_, _, pins) in &groups {
                for pin in pins {
                    nav_items.push(PickerNavItem::Model(pin.clone()));
                }
            }
            if show_instant {
                nav_items.push(PickerNavItem::Instant);
            }
        }
        if nav_items.is_empty() {
            self.picker_highlight = 0;
        } else {
            self.picker_highlight = self.picker_highlight.min(nav_items.len() - 1);
        }

        let mut kb_moved = false;
        let mut kb_confirm = false;
        ctx.input_mut(|i| {
            if !nav_items.is_empty() {
                if i.consume_key(Modifiers::NONE, Key::ArrowDown) {
                    self.picker_highlight = (self.picker_highlight + 1) % nav_items.len();
                    kb_moved = true;
                } else if i.consume_key(Modifiers::NONE, Key::ArrowUp) {
                    self.picker_highlight = self
                        .picker_highlight
                        .checked_sub(1)
                        .unwrap_or(nav_items.len() - 1);
                    kb_moved = true;
                } else if i.consume_key(Modifiers::NONE, Key::Enter) {
                    kb_confirm = true;
                }
            }
        });

        let mut picked: Option<(PinnedModel, Option<String>)> = None;
        let mut pick_instant = false;
        let mut toggle_pin: Option<PinnedModel> = None;
        let mut sign_in_route: Option<ProviderRoute> = None;
        let mut open_settings = false;
        let mut close_now = false;
        let mut test_model_now = false;

        if kb_confirm && let Some(item) = nav_items.get(self.picker_highlight) {
            match item {
                PickerNavItem::Model(pin) => {
                    let model = s.model_config(pin);
                    let locality = model.effective_locality();
                    let disclosed = (locality == ModelLocality::Cloud && !s.allows(&model))
                        .then(|| crate::session::destination(&model));
                    picked = Some((pin.clone(), disclosed));
                }
                PickerNavItem::Instant => pick_instant = true,
            }
        }

        let area = egui::Area::new(Id::new("freefall-model-picker-popover"))
            .fixed_pos(Pos2::new(x, y))
            .fade_in(false)
            .movable(false)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(glass.popover_bg)
                    .stroke(Stroke::new(1.0, glass.border_strong))
                    .corner_radius(CornerRadius::same(14))
                    .shadow(glass.shadow)
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        ui.set_width((width - 22.0).max(220.0));
                        ui.set_max_height((max_height - 22.0).max(120.0));
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);

                        // Top row: live search + Refresh + Close
                        ui.horizontal(|ui| {
                            let search_w = (ui.available_width() - 76.0).max(120.0);
                            let edit = ui.add_sized(
                                [search_w, 30.0],
                                egui::TextEdit::singleline(&mut self.search)
                                    .hint_text("Search models… (↑↓ Enter)")
                                    .vertical_align(Align::Center)
                                    .margin(Margin::symmetric(10, 5)),
                            );
                            if std::mem::take(&mut self.focus_search) {
                                edit.request_focus();
                            }
                            if icon_square_button(
                                ui,
                                p,
                                glass,
                                Icon::Refresh,
                                s.auto_detecting_provider,
                                "Refresh available models",
                            )
                            .clicked()
                                && !s.auto_detecting_provider
                            {
                                self.session
                                    .send(LiveSessionCommand::RefreshDiscoveredModels);
                            }
                            if icon_square_button(ui, p, glass, Icon::Close, false, "Close")
                                .clicked()
                            {
                                close_now = true;
                            }
                        });

                        // Filter tabs (All | Favorites) + Inline Reasoning Effort pills
                        ui.horizontal(|ui| {
                            let fav_label = if favorites.is_empty() {
                                "Favorites".to_string()
                            } else {
                                format!("Favorites ({})", favorites.len())
                            };
                            if compact_pill_button(ui, p, "All", !self.picker_favorites_only)
                                .clicked()
                            {
                                self.picker_favorites_only = false;
                                self.picker_highlight = 0;
                            }
                            if compact_pill_button(ui, p, &fav_label, self.picker_favorites_only)
                                .clicked()
                            {
                                self.picker_favorites_only = true;
                                self.picker_highlight = 0;
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                for effort in [
                                    ReasoningEffort::High,
                                    ReasoningEffort::Medium,
                                    ReasoningEffort::Low,
                                ] {
                                    let active = s.reasoning_effort == effort;
                                    if compact_pill_button(ui, p, effort_label(effort), active)
                                        .clicked()
                                    {
                                        self.session.send(LiveSessionCommand::SetEffort(effort));
                                    }
                                }
                                centered_label_h(
                                    ui,
                                    28.0,
                                    "Reasoning effort",
                                    font_body(12.0),
                                    p.text_secondary,
                                );
                            });
                        });

                        ui.separator();

                        // Scrollable list with visible scroll indicator when overflowing.
                        let compact_popover = max_height < 280.0;
                        let chrome_h = if compact_popover { 126.0 } else { 164.0 };
                        let list_h = (max_height - chrome_h).max(96.0);
                        let scroll_out = egui::ScrollArea::vertical()
                            .id_salt(("t3-model-groups", &self.search, self.picker_favorites_only))
                            .max_height(list_h)
                            .auto_shrink([false, false])
                            .scroll_bar_visibility(
                                egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded,
                            )
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.spacing_mut().item_spacing.y = 2.0;

                                let mut nav_idx = 0usize;

                                // Quick Favorites chip bar in All mode when vertical height permits.
                                if !self.picker_favorites_only
                                    && !favorites.is_empty()
                                    && list_h >= 210.0
                                {
                                    ui.horizontal(|ui| {
                                        let (star_rect, _) = ui
                                            .allocate_exact_size(Vec2::splat(14.0), Sense::hover());
                                        icon(
                                            ui.painter(),
                                            Icon::Star(true),
                                            star_rect.center(),
                                            0.75,
                                            p.accent_text,
                                        );
                                        ui.label(
                                            RichText::new("Favorites")
                                                .font(font_semibold(12.0))
                                                .color(p.text),
                                        );
                                    });
                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                                        for pin in &favorites {
                                            let chosen = s.active_model.route == Some(pin.route)
                                                && s.active_model.model_id.as_ref()
                                                    == Some(&pin.model_id)
                                                && s.active_model.base_url == pin.base_url;
                                            let chip_label = friendly_name(&pin.model_id);
                                            if quiet_pill_button(ui, p, &chip_label, chosen)
                                                .on_hover_text(format!(
                                                    "{} · {}",
                                                    provider_name(pin.route),
                                                    pin.model_id
                                                ))
                                                .clicked()
                                            {
                                                let model = s.model_config(pin);
                                                let locality = model.effective_locality();
                                                let disclosed = (locality == ModelLocality::Cloud
                                                    && !s.allows(&model))
                                                .then(|| crate::session::destination(&model));
                                                picked = Some((pin.clone(), disclosed));
                                            }
                                        }
                                    });
                                    ui.add_space(4.0);
                                }

                                if self.picker_favorites_only {
                                    if favorites.is_empty() {
                                        ui.label(
                                            RichText::new(
                                                "No starred favorites yet. Click the star next to any model to pin it here.",
                                            )
                                            .font(font_body(12.5))
                                            .color(p.text_secondary),
                                        );
                                    } else {
                                        for pin in &favorites {
                                            let idx = nav_idx;
                                            nav_idx += 1;
                                            let kb_focused = self.picker_highlight == idx;
                                            render_picker_model_row(
                                                ui,
                                                p,
                                                glass,
                                                s,
                                                pin,
                                                true,
                                                kb_focused,
                                                kb_moved && kb_focused,
                                                &mut picked,
                                                &mut toggle_pin,
                                            );
                                        }
                                    }
                                } else {
                                    if groups.is_empty() {
                                        ui.label(
                                            RichText::new("No matching models.")
                                                .font(font_body(12.5))
                                                .color(p.text_secondary),
                                        );
                                    }

                                    for (route, signed_in, pins) in &groups {
                                        ui.add_space(2.0);
                                        ui.horizontal(|ui| {
                                            let (dot_rect, _) = ui.allocate_exact_size(
                                                Vec2::splat(10.0),
                                                Sense::hover(),
                                            );
                                            ui.painter().circle_filled(
                                                dot_rect.center(),
                                                3.4,
                                                if *signed_in { p.ok_dot } else { p.weak_text },
                                            );

                                            ui.label(
                                                RichText::new(provider_group_title(*route))
                                                    .font(font_semibold(12.0))
                                                    .color(if *signed_in {
                                                        p.text
                                                    } else {
                                                        p.text_secondary
                                                    }),
                                            );

                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    if *signed_in {
                                                        let status = if route.is_local() {
                                                            "Local ready"
                                                        } else {
                                                            "Signed in"
                                                        };
                                                        ui.label(
                                                            RichText::new(status)
                                                                .font(font_body(12.0))
                                                                .color(p.ok_dot),
                                                        );
                                                    } else if route.is_subscription() {
                                                        if ui
                                                            .add(
                                                                egui::Button::new(
                                                                    RichText::new("Sign in")
                                                                        .font(font_semibold(12.0))
                                                                        .color(p.accent_text),
                                                                )
                                                                .frame(false),
                                                            )
                                                            .clicked()
                                                        {
                                                            sign_in_route = Some(*route);
                                                        }
                                                    } else {
                                                        ui.label(
                                                            RichText::new(route_badge(*route))
                                                                .font(font_body(12.0))
                                                                .color(p.weak_text),
                                                        );
                                                    }
                                                },
                                            );
                                        });

                                        for pin in pins {
                                            let idx = nav_idx;
                                            nav_idx += 1;
                                            let kb_focused = self.picker_highlight == idx;
                                            render_picker_model_row(
                                                ui,
                                                p,
                                                glass,
                                                s,
                                                pin,
                                                false,
                                                kb_focused,
                                                kb_moved && kb_focused,
                                                &mut picked,
                                                &mut toggle_pin,
                                            );
                                        }
                                    }

                                    if show_instant {
                                        let idx = nav_idx;
                                        let kb_focused = self.picker_highlight == idx;
                                        ui.add_space(6.0);
                                        let active = s.active_model.route.is_none();
                                        let row_w = ui.available_width();
                                        let resp = click_area(
                                            ui,
                                            Vec2::new(row_w, 32.0),
                                            "Instant Commands Only · On this PC",
                                        );
                                        if kb_moved && kb_focused {
                                            resp.scroll_to_me(Some(Align::Center));
                                        }
                                        if active || kb_focused || resp.hovered() || resp.has_focus()
                                        {
                                            ui.painter().rect(
                                                resp.rect,
                                                CornerRadius::same(8),
                                                if active {
                                                    glass.row_selected
                                                } else {
                                                    glass.row_hover
                                                },
                                                Stroke::new(
                                                    1.0,
                                                    if active || kb_focused || resp.has_focus() {
                                                        p.accent
                                                    } else {
                                                        glass.border
                                                    },
                                                ),
                                                StrokeKind::Inside,
                                            );
                                        }
                                        if active {
                                            icon(
                                                ui.painter(),
                                                Icon::Check,
                                                resp.rect.left_center() + Vec2::new(14.0, 0.0),
                                                0.95,
                                                p.accent,
                                            );
                                        }
                                        ui.painter().text(
                                            resp.rect.left_center() + Vec2::new(28.0, 0.0),
                                            Align2::LEFT_CENTER,
                                            "Instant Commands Only · On this PC",
                                            font_body(12.5),
                                            p.text_secondary,
                                        );
                                        if resp.clicked() {
                                            pick_instant = true;
                                        }
                                    }
                                }
                            });

                        let remaining_scroll = scroll_out.content_size.y
                            - (scroll_out.state.offset.y + scroll_out.inner_rect.height());
                        if remaining_scroll > 2.0 && scroll_out.inner_rect.height() > 24.0 {
                            let fade_h = 18.0_f32.min(scroll_out.inner_rect.height() * 0.25);
                            let fade_right = (scroll_out.inner_rect.right() - 10.0)
                                .max(scroll_out.inner_rect.left());
                            let fade_rect = Rect::from_min_max(
                                Pos2::new(
                                    scroll_out.inner_rect.left(),
                                    scroll_out.inner_rect.bottom() - fade_h,
                                ),
                                Pos2::new(fade_right, scroll_out.inner_rect.bottom()),
                            );
                            let bg = glass.popover_bg;
                            let top_col =
                                Color32::from_rgba_unmultiplied(bg.r(), bg.g(), bg.b(), 0);
                            let bot_col =
                                Color32::from_rgba_unmultiplied(bg.r(), bg.g(), bg.b(), 238);
                            let mut mesh = egui::Mesh::default();
                            mesh.colored_vertex(fade_rect.left_top(), top_col);
                            mesh.colored_vertex(fade_rect.right_top(), top_col);
                            mesh.colored_vertex(fade_rect.right_bottom(), bot_col);
                            mesh.colored_vertex(fade_rect.left_bottom(), bot_col);
                            mesh.add_triangle(0, 1, 2);
                            mesh.add_triangle(0, 2, 3);
                            ui.painter().add(Shape::mesh(mesh));
                        }

                        ui.separator();
                        let (verify_text, verify_col) = verification_label(s, p);
                        let can_test = s.active_model.route.is_some()
                            && !matches!(s.selection().verification, Verification::Testing);
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&verify_text)
                                        .font(font_body(12.0))
                                        .color(verify_col),
                                )
                                .truncate(),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("Providers")
                                                .font(font_semibold(12.0))
                                                .color(p.accent_text),
                                        )
                                        .frame(false)
                                        .min_size(Vec2::new(0.0, 28.0)),
                                    )
                                    .on_hover_text(
                                        "Manage API keys, local servers, and accounts in Settings",
                                    )
                                    .clicked()
                                {
                                    open_settings = true;
                                }
                                if compact_pill_button_enabled(ui, p, "Test", false, can_test)
                                    .on_hover_text(
                                        "Verify the selected model with a quick inference check",
                                    )
                                    .clicked()
                                {
                                    test_model_now = true;
                                }
                            });
                        });
                        if !compact_popover {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(DISCLOSURE)
                                        .font(font_body(12.0))
                                        .color(p.weak_text),
                                )
                                .wrap(),
                            );
                        }
                    });
            });

        if let Some((pin, disclosed)) = picked {
            self.pick(pin, disclosed);
        } else if pick_instant {
            self.instant_only();
        } else if let Some(pin) = toggle_pin {
            self.session.send(LiveSessionCommand::TogglePinModel(pin));
        } else if test_model_now {
            self.session
                .send(LiveSessionCommand::TestActiveModelConnection);
        } else if let Some(route) = sign_in_route {
            self.session.send(if route == ProviderRoute::ChatGptCodex {
                LiveSessionCommand::LaunchCodexSignIn
            } else {
                LiveSessionCommand::LaunchSubscriptionSignIn(route)
            });
        } else if open_settings {
            self.close_switcher();
            self.view = StudioView::Providers;
        } else if close_now {
            self.close_switcher();
        }

        area.response.rect
    }

    fn render_mode_popover(
        &mut self,
        ctx: &egui::Context,
        p: &Palette,
        glass: &GlassTokens,
        screen: Rect,
    ) -> Rect {
        let anchor = if self.anchors[1].is_positive() {
            self.anchors[1]
        } else {
            self.composer_rect
        };
        let width = 252.0f32.min((screen.width() - 4.0).max(200.0));
        let x = (anchor.right() - width)
            .clamp(screen.left(), (screen.right() - width).max(screen.left()));
        let est_h = 166.0;
        let space_below = (screen.bottom() - anchor.bottom() - 8.0).max(0.0);
        let y = if space_below >= est_h {
            anchor.bottom() + 8.0
        } else {
            (anchor.top() - 8.0 - est_h).max(screen.top())
        };

        let has_private = self
            .private_target
            .as_deref()
            .is_some_and(|t| !t.trim().is_empty());
        let mut chosen_mode: Option<AgentMode> = None;

        let area = egui::Area::new(Id::new("freefall-mode-popover"))
            .fixed_pos(Pos2::new(x, y))
            .fade_in(false)
            .movable(false)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(glass.popover_bg)
                    .stroke(Stroke::new(1.0, glass.border_strong))
                    .corner_radius(CornerRadius::same(12))
                    .shadow(glass.shadow)
                    .inner_margin(Margin::same(8))
                    .show(ui, |ui| {
                        ui.set_width((width - 18.0).max(180.0));
                        ui.spacing_mut().item_spacing.y = 4.0;
                        let modes: &[AgentMode] = if has_private {
                            &[AgentMode::Guide, AgentMode::Background, AgentMode::DryRun]
                        } else {
                            &[AgentMode::Guide, AgentMode::Drive, AgentMode::DryRun]
                        };
                        for &mode in modes {
                            let active = self.mode == mode;
                            let row = click_area(
                                ui,
                                Vec2::new(ui.available_width(), 42.0),
                                mode_short_label(mode),
                            );
                            if active || row.hovered() || row.has_focus() {
                                ui.painter().rect(
                                    row.rect,
                                    CornerRadius::same(8),
                                    if active {
                                        glass.row_selected
                                    } else {
                                        glass.row_hover
                                    },
                                    Stroke::new(1.0, if active { p.accent } else { glass.border }),
                                    StrokeKind::Inside,
                                );
                            }
                            if active {
                                icon(
                                    ui.painter(),
                                    Icon::Check,
                                    row.rect.left_center() + Vec2::new(14.0, 0.0),
                                    0.95,
                                    p.accent,
                                );
                            }
                            let text_x = row.rect.left() + 28.0;
                            ui.painter().text(
                                Pos2::new(text_x, row.rect.top() + 13.0),
                                Align2::LEFT_CENTER,
                                mode_short_label(mode),
                                font_semibold(13.0),
                                p.text,
                            );
                            ui.painter().text(
                                Pos2::new(text_x, row.rect.top() + 29.0),
                                Align2::LEFT_CENTER,
                                mode_plain_description(mode),
                                font_body(12.0),
                                p.text_secondary,
                            );
                            if row.clicked() {
                                chosen_mode = Some(mode);
                            }
                        }
                    });
            });

        if let Some(mode) = chosen_mode {
            self.mode = mode;
            self.evaluate_dsl();
            self.push_policy_to_session();
            self.close_switcher();
        }
        area.response.rect
    }

    fn render_voice_popover(
        &mut self,
        ctx: &egui::Context,
        p: &Palette,
        glass: &GlassTokens,
        s: &LiveSessionSnapshot,
        screen: Rect,
    ) -> Rect {
        let anchor = if self.voice_anchor.is_positive() {
            self.voice_anchor
        } else if self.anchors[2].is_positive() {
            self.anchors[2]
        } else {
            self.composer_rect
        };
        let width = 410.0f32.min((screen.width() - 4.0).max(240.0));
        let max_height = 330.0f32.min((screen.height() - 24.0).max(150.0));
        let x = anchor
            .left()
            .clamp(screen.left(), (screen.right() - width).max(screen.left()));
        let y = (anchor.bottom() + 8.0).min((screen.bottom() - max_height).max(screen.top()));

        let mut open_voice_settings = false;
        let area = egui::Area::new(Id::new((
            "freefall-voice-popover",
            Switcher::Listening as u8,
        )))
        .fixed_pos(Pos2::new(x, y))
        .fade_in(false)
        .movable(false)
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(glass.popover_bg)
                .stroke(Stroke::new(1.0, glass.border_strong))
                .corner_radius(CornerRadius::same(12))
                .shadow(glass.shadow)
                .inner_margin(Margin::same(12))
                .show(ui, |ui| {
                    ui.set_width((width - 26.0).max(200.0));
                    ui.set_max_height((max_height - 26.0).max(110.0));
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Voice & Audio")
                                .font(font_semibold(15.0))
                                .color(p.text),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if icon_square_button(ui, p, glass, Icon::Close, false, "Close")
                                .clicked()
                            {
                                self.close_switcher();
                            }
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("All voice settings")
                                            .font(font_semibold(12.0))
                                            .color(p.accent_text),
                                    )
                                    .frame(false),
                                )
                                .clicked()
                            {
                                open_voice_settings = true;
                            }
                        });
                    });
                    // Quick Spoken Replies & Trigger Mode toggles right above the scroll area.
                    ui.horizontal_wrapped(|ui| {
                        centered_label_h(
                            ui,
                            28.0,
                            "Spoken replies",
                            font_semibold(12.0),
                            p.text_secondary,
                        );
                        let mute_label = if s.tts_muted { "Muted" } else { "On" };
                        if compact_pill_button(ui, p, mute_label, !s.tts_muted).clicked() {
                            self.session
                                .send(LiveSessionCommand::SetTtsMuted(!s.tts_muted));
                        }
                        centered_label_h(ui, 28.0, s.voice_label(), font_body(12.0), p.weak_text);
                    });
                    ui.horizontal_wrapped(|ui| {
                        centered_label_h(
                            ui,
                            28.0,
                            "Trigger",
                            font_semibold(12.0),
                            p.text_secondary,
                        );
                        if compact_pill_button(ui, p, "Continuous", !s.ptt_mode).clicked()
                            && s.ptt_mode
                        {
                            self.session.send(LiveSessionCommand::SetPttMode(false));
                        }
                        if compact_pill_button(ui, p, "Push-to-Talk (Right Ctrl)", s.ptt_mode)
                            .clicked()
                            && !s.ptt_mode
                        {
                            self.session.send(LiveSessionCommand::SetPttMode(true));
                        }
                    });
                    ui.separator();
                    egui::ScrollArea::vertical()
                        .max_height((max_height - 142.0).max(56.0))
                        .auto_shrink([false, false])
                        .scroll_bar_visibility(
                            egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded,
                        )
                        .show(ui, |ui| self.listening_menu(ui, p, s));
                });
        });
        if open_voice_settings {
            self.close_switcher();
            self.view = StudioView::ModelsSpeech;
        }
        area.response.rect
    }

    fn azure_target(&self, s: &LiveSessionSnapshot) -> Option<PinnedModel> {
        let route = ProviderRoute::AzureOpenAi;
        let deployment = if self.custom_id.trim().is_empty() {
            if s.selection().route != Some(route) {
                return None;
            }
            s.selection().model_id.as_deref()?
        } else {
            self.custom_id.trim()
        };
        let pin = model_pin(route, deployment, s);
        crate::session::valid_azure(pin.base_url.as_deref()).then_some(pin)
    }

    fn azure_key_notice(&self, ui: &mut egui::Ui, s: &LiveSessionSnapshot) {
        if let Some(pin) = self.azure_target(s) {
            ui.add(
                egui::Label::new(format!(
                    "Key for {} · {}",
                    pin.base_url.as_deref().unwrap_or_default(),
                    pin.model_id
                ))
                .wrap(),
            );
        } else {
            ui.label("Save your Azure endpoint and enter a deployment ID first.");
        }
    }

    fn inline_setup(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        r: ProviderRoute,
        s: &LiveSessionSnapshot,
    ) {
        if r.is_subscription() {
            let connected = s.configured_routes.contains(&r);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.allocate_ui_with_layout(
                    Vec2::new(136.0, 30.0),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        ui.set_min_size(Vec2::new(136.0, 30.0));
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let (dot_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                        ui.painter().circle_filled(
                            dot_rect.center(),
                            3.5,
                            if connected { p.ok_dot } else { p.weak_text },
                        );
                        ui.label(
                            RichText::new(provider_name(r))
                                .font(font_semibold(13.0))
                                .color(p.text),
                        );
                    },
                );
                ui.allocate_ui_with_layout(
                    Vec2::new(88.0, 30.0),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        ui.set_min_size(Vec2::new(88.0, 30.0));
                        if connected {
                            inline_tag_pill(
                                ui,
                                "Connected",
                                live_ok_pill_bg(p, ui.visuals().dark_mode),
                                p.ok_dot,
                                p.ok_dot,
                            );
                        } else {
                            ui.label(
                                RichText::new("Not signed in")
                                    .font(font_body(12.0))
                                    .color(p.weak_text),
                            );
                        }
                    },
                );
                let btn_label = if connected {
                    "Re-authenticate"
                } else {
                    "Sign in"
                };
                if quiet_pill_button(ui, p, btn_label, false)
                    .on_hover_text(if connected {
                        format!("Refresh or switch your {} account", provider_name(r))
                    } else {
                        format!("Sign in to {} in your browser or CLI", provider_name(r))
                    })
                    .clicked()
                {
                    self.session.send(if r == ProviderRoute::ChatGptCodex {
                        LiveSessionCommand::LaunchCodexSignIn
                    } else {
                        LiveSessionCommand::LaunchSubscriptionSignIn(r)
                    });
                }
            });
        } else if r.env_var_name().is_some() {
            if r == ProviderRoute::AzureOpenAi {
                singleline_input_30(ui, &mut self.custom_id, "Azure deployment ID", 248.0);
                self.azure_key_notice(ui, s);
            }
            ui.horizontal_wrapped(|ui| {
                password_input_30(
                    ui,
                    &mut self.provider_key_input,
                    &format!("Paste {} API key", provider_name(r)),
                    248.0,
                );
                if quiet_pill_button(ui, p, "Use key", false).clicked() {
                    self.session.send(LiveSessionCommand::SaveProviderKey {
                        preferred_route: Some(r),
                        azure_target: self.azure_target(s),
                        key: std::mem::take(&mut self.provider_key_input),
                    });
                }
            });
        } else {
            ui.label(RichText::new("Start the local server, then refresh.").color(p.weak_text));
        }
    }

    fn key_form(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        ui.label(
            RichText::new(DISCLOSURE)
                .color(p.text_secondary)
                .font(font_body(12.)),
        );
        if self.key_route == Some(ProviderRoute::AzureOpenAi) {
            self.azure_key_notice(ui, s);
        }
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().interact_size.y = 30.0;
            let old_route = self.key_route;
            egui::ComboBox::from_id_salt("key-provider")
                .selected_text(self.key_route.map_or("Detect provider", provider_name))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.key_route, None, "Detect provider");
                    for &r in ProviderRoute::ALL {
                        if r.env_var_name().is_some()
                            && (!r.requires_custom_base_url()
                                || crate::session::valid_azure(s.azure_base_url.as_deref()))
                        {
                            ui.selectable_value(&mut self.key_route, Some(r), provider_name(r));
                        }
                    }
                });
            if old_route != self.key_route {
                self.provider_key_input.clear();
            }
            password_input_30(ui, &mut self.provider_key_input, "Paste API key", 210.0);
            if quiet_pill_button(ui, p, "Use key", false).clicked() {
                self.session.send(LiveSessionCommand::SaveProviderKey {
                    key: std::mem::take(&mut self.provider_key_input),
                    preferred_route: self.key_route,
                    azure_target: self.azure_target(s),
                });
            }
        });
        ui.label(
            RichText::new(
                "Choose DeepSeek explicitly for a shared sk- prefix. Keys are stored in Windows Credential Manager.",
            )
            .font(font_body(12.))
            .color(p.weak_text),
        );
        if let Some(route) = self.key_route {
            ui.horizontal_wrapped(|ui| {
                singleline_input_30(
                    ui,
                    &mut self.custom_id,
                    "Exact model or deployment ID",
                    240.0,
                );
                if quiet_pill_button(ui, p, "Use model", false).clicked()
                    && !self.custom_id.trim().is_empty()
                {
                    let pin = model_pin(route, self.custom_id.trim(), s);
                    self.session
                        .send(LiveSessionCommand::AddCustomModel(pin.clone()));
                    self.custom_id.clear();
                    self.pick(pin, None);
                }
                if quiet_pill_button(ui, p, "Remove saved key", false).clicked() {
                    self.session.send(LiveSessionCommand::ClearProviderKey {
                        route,
                        azure_target: self.azure_target(s),
                    });
                }
            });
        }
        ui.collapsing("Custom deployment endpoint (Azure HTTPS)", |ui| {
            ui.horizontal_wrapped(|ui| {
                singleline_input_30(ui, &mut self.azure_input, "HTTPS base URL", 260.0);
                if quiet_pill_button(ui, p, "Use endpoint", false).clicked() {
                    self.provider_key_input.clear();
                    self.session.send(LiveSessionCommand::SetAzureEndpoint(
                        self.azure_input.clone(),
                    ));
                }
            });
        });
    }

    fn listening_menu(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        if let Some(e) = &s.download_error {
            ui.add(
                egui::Label::new(RichText::new(e).font(font_body(12.0)).color(p.warn_text)).wrap(),
            );
            ui.add_space(4.0);
        }
        self.render_mic_engine_status_strip(ui, p, s);
        ui.add_space(4.0);
        self.render_live_websocket_row(ui, p, s);
        ui.add_space(4.0);
        self.render_speech_engine_cards(ui, p, s);
        ui.add_space(5.0);
        // Trigger mode (Continuous vs Push-to-Talk only) wired to LiveSessionCommand::SetPttMode.
        let avail_w = ui.available_width().max(180.0);
        let label_col = if avail_w >= 540.0 { 92.0 } else { 84.0 };
        ui.horizontal_wrapped(|ui| {
            form_label(ui, "Trigger mode", label_col, p.text_secondary);
            if quiet_pill_button(ui, p, "Continuous + Right Ctrl", !s.ptt_mode)
                .on_hover_text("Click the mic button to stay open, or hold Right Ctrl anytime")
                .clicked()
                && s.ptt_mode
            {
                self.session.send(LiveSessionCommand::SetPttMode(false));
            }
            if quiet_pill_button(ui, p, "Push-to-Talk (Right Ctrl)", s.ptt_mode)
                .on_hover_text("Listen only while holding Right Ctrl")
                .clicked()
                && !s.ptt_mode
            {
                self.session.send(LiveSessionCommand::SetPttMode(true));
            }
        });
        ui.add_space(3.0);
        // Local Whisper server configuration + Text only toggle on a unified responsive row.
        ui.horizontal_wrapped(|ui| {
            form_label(ui, "Fallback", label_col, p.text_secondary);
            if quiet_pill_button(ui, p, "Text only", s.text_only).clicked() {
                self.session.send(LiveSessionCommand::TextOnly);
                self.close_switcher();
            }
            let whisper_active =
                !s.text_only && s.actual_engine_label == engine_name(SpeechEngineKind::Whisper);
            if quiet_pill_button_enabled(ui, p, "Use Whisper", whisper_active, s.whisper_configured)
                .on_hover_text("Use your configured local Whisper server for speech recognition")
                .on_disabled_hover_text("Save a local Whisper server URL to enable Whisper")
                .clicked()
            {
                self.session.send(LiveSessionCommand::SetSpeechEngine(
                    SpeechEngineKind::Whisper,
                ));
                self.close_switcher();
            }
            let url_w = (avail_w - 520.0).clamp(160.0, 280.0);
            singleline_input_30(
                ui,
                &mut self.whisper_url_input,
                "Local Whisper URL (http://127.0.0.1:8788/...)",
                url_w,
            );
            if quiet_pill_button(ui, p, "Save URL", false)
                .on_hover_text("Save a local loopback Whisper endpoint")
                .clicked()
            {
                self.session.send(LiveSessionCommand::SetWhisperEndpoint(
                    self.whisper_url_input.clone(),
                ));
            }
            if s.voice_downloads_approved
                && quiet_pill_button(
                    ui,
                    p,
                    if s.voice_setup.is_downloading() {
                        "Cancel download"
                    } else {
                        "Revoke download approval"
                    },
                    false,
                )
                .clicked()
            {
                self.session.send(LiveSessionCommand::RevokeVoiceDownloads);
            }
        });
        ui.add_space(3.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().interact_size.y = 30.0;
            form_label(ui, "Microphone", label_col, p.text_secondary);
            let selected = s.microphone.as_ref().map_or("System default", |id| {
                self.audio_endpoints
                    .iter()
                    .find(|ep| ep.id == *id)
                    .map_or("Device unavailable", |ep| ep.name.as_str())
            });
            egui::ComboBox::from_id_salt("microphone")
                .width((avail_w * 0.25).clamp(150.0, 210.0))
                .selected_text(selected)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(
                            s.microphone.is_none(),
                            "System default (Windows Default)",
                        )
                        .clicked()
                    {
                        self.session
                            .send(LiveSessionCommand::SelectMicrophone(None));
                    }
                    for ep in self.audio_endpoints.iter().filter(|ep| ep.is_capture) {
                        let item_label = if ep.is_default {
                            format!("{} (Windows Default)", ep.name)
                        } else {
                            ep.name.clone()
                        };
                        if ui
                            .selectable_label(Some(&ep.id) == s.microphone.as_ref(), item_label)
                            .on_hover_text(&ep.id)
                            .clicked()
                        {
                            self.session
                                .send(LiveSessionCommand::SelectMicrophone(Some(ep.id.clone())));
                        }
                    }
                });
            if quiet_pill_button_enabled(ui, p, "Test microphone", false, s.voice_setup.is_ready())
                .on_disabled_hover_text("Enable local voice first to run a microphone check")
                .clicked()
            {
                self.session.send(LiveSessionCommand::RunSafeVoiceCheck);
                self.close_switcher();
                self.view = StudioView::Workspace;
            }
            ui.add_space(6.0);
            centered_label_h(
                ui,
                30.0,
                "Acceleration",
                font_semibold(12.5),
                p.text_secondary,
            );
            for (a, label, tip) in [
                (
                    AcceleratorMode::Auto,
                    "Auto",
                    "Automatically uses the fastest stable local backend for the active engine.",
                ),
                (
                    AcceleratorMode::CpuOnly,
                    "CPU only",
                    "Forces CPU-only inference with zero GPU contention.",
                ),
            ] {
                if quiet_pill_button(ui, p, label, s.accelerator.unwrap_or_default() == a)
                    .on_hover_text(tip)
                    .clicked()
                {
                    self.session.send(LiveSessionCommand::SetAccelerator(a));
                }
            }
        });
        #[cfg(windows)]
        if s.listening {
            let line = if s.playback_reference {
                "Playback filter on · Local speaker reference"
            } else {
                "Playback filter unavailable · Use headphones or push-to-talk"
            };
            ui.label(
                RichText::new(line)
                    .font(font_body(12.0))
                    .color(p.text_secondary),
            );
        }
        if !s.voice_setup.is_ready() {
            ui.add(
                egui::Label::new(
                    RichText::new(s.voice_setup.summary())
                        .font(font_body(12.0))
                        .color(p.text_secondary),
                )
                .wrap(),
            );
        }
    }

    fn speaking_menu(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        let mut muted = s.tts_muted;
        ui.horizontal_wrapped(|ui| {
            if ui
                .scope(|ui| {
                    if ui.visuals().dark_mode && !muted {
                        ui.visuals_mut().widgets.inactive.bg_stroke = Stroke::new(1., p.weak_text);
                    }
                    ui.checkbox(&mut muted, "Muted").changed()
                })
                .inner
            {
                self.session.send(LiveSessionCommand::SetTtsMuted(muted));
            }
            if s.kitten_tts_busy {
                ui.spinner();
                ui.label(
                    RichText::new("Installing KittenTTS-2 Nano (~25 MB)…")
                        .font(font_body(12.))
                        .color(p.text_secondary),
                );
            } else if s.kitten_tts_installed {
                ui.label(
                    RichText::new("KittenTTS-2 Nano · 24 kHz Neural CPU")
                        .font(font_semibold(12.))
                        .color(p.accent),
                );
                if ui.button("Remove neural pack").clicked() {
                    self.session.send(LiveSessionCommand::RemoveKittenTts);
                }
            } else if ui.button("Install KittenTTS Neural (~25 MB)").clicked() {
                self.session.send(LiveSessionCommand::InstallKittenTts);
            }
        });
        if let Some(status) = &s.kitten_tts_status {
            ui.label(
                RichText::new(status)
                    .font(font_body(12.0))
                    .color(p.text_secondary),
            );
        }
        if s.available_voices.is_empty() {
            ui.label("No voices found.");
            return;
        }
        let kitten_voices: Vec<_> = s
            .available_voices
            .iter()
            .filter(|v| skystrike_voice::kitten_tts::is_kitten_voice_id(&v.id))
            .collect();
        let native_voices: Vec<_> = s
            .available_voices
            .iter()
            .filter(|v| !skystrike_voice::kitten_tts::is_kitten_voice_id(&v.id))
            .collect();

        if !kitten_voices.is_empty() {
            ui.add_space(4.);
            ui.label(
                RichText::new("KittenTTS Neural Voices (24 kHz · Zero GPU)")
                    .font(font_semibold(12.5))
                    .color(p.text),
            );
            for v in kitten_voices {
                ui.horizontal_wrapped(|ui| {
                    if quiet_pill_button(
                        ui,
                        p,
                        &format!("{} · {}", v.display_name, v.language),
                        s.selected_voice_id.as_ref() == Some(&v.id),
                    )
                    .clicked()
                    {
                        self.session
                            .send(LiveSessionCommand::SetTtsVoice(Some(v.id.clone())));
                        self.close_switcher();
                    }
                    if ui
                        .add_enabled(!muted, egui::Button::new("Preview"))
                        .clicked()
                    {
                        self.session
                            .send(LiveSessionCommand::PreviewVoice(v.id.clone()));
                    }
                });
            }
        }
        if !native_voices.is_empty() {
            ui.add_space(6.);
            ui.label(
                RichText::new("Windows Built-In Voices")
                    .font(font_semibold(12.))
                    .color(p.text_secondary),
            );
            for v in native_voices {
                ui.horizontal_wrapped(|ui| {
                    if quiet_pill_button(
                        ui,
                        p,
                        &format!("{} · {}", v.display_name, v.language),
                        s.selected_voice_id.as_ref() == Some(&v.id),
                    )
                    .clicked()
                    {
                        self.session
                            .send(LiveSessionCommand::SetTtsVoice(Some(v.id.clone())));
                        self.close_switcher();
                    }
                    if ui
                        .add_enabled(!muted, egui::Button::new("Preview"))
                        .clicked()
                    {
                        self.session
                            .send(LiveSessionCommand::PreviewVoice(v.id.clone()));
                    }
                });
            }
        }
    }

    fn render_models_speech_view(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        s: &LiveSessionSnapshot,
    ) {
        studio_card(ui, p, "Listening", |ui| {
            self.listening_menu(ui, p, s);
            if quiet_pill_button(ui, p, "Review quick setup", false).clicked() {
                self.history_open = false;
                self.setup_step = Some(SetupStep::Model);
                self.view = StudioView::Workspace;
            }
            let hidden = (s.text_only || s.onboarding_dismissed) && !s.voice_setup.is_ready();
            if hidden {
                ui.add_space(4.0);
                if quiet_pill_button(ui, p, "Show voice setup", false)
                    .on_hover_text(
                        "Show the voice offer and keep the model, voice and download permissions.",
                    )
                    .clicked()
                {
                    self.session.send(LiveSessionCommand::RestartOnboarding);
                    self.view = StudioView::Workspace;
                }
            }
            if !s.catalog.is_empty() {
                ui.collapsing("Cached voice files", |ui| {
                    if ui.button("Refresh").clicked() {
                        self.session.send(LiveSessionCommand::RefreshCatalog);
                    }
                    for entry in &s.catalog {
                        if !matches!(
                            entry.spec.id,
                            VoiceModelId::ParakeetV3Int8
                                | VoiceModelId::MoonshineBase
                                | VoiceModelId::SileroVadV4
                        ) {
                            continue;
                        }
                        ui.horizontal_wrapped(|ui| {
                            ui.label(entry.spec.title);
                            if entry.status.is_ready() {
                                if ui.button("Remove cached files").clicked() {
                                    self.session
                                        .send(LiveSessionCommand::DeleteModel(entry.spec.id));
                                }
                            } else if let ModelInstallStatus::Corrupt { reason } = &entry.status {
                                ui.colored_label(p.error_text, reason);
                                if ui.button("Repair download").clicked() {
                                    let engine = match entry.spec.id {
                                        VoiceModelId::MoonshineBase => SpeechEngineKind::Moonshine,
                                        VoiceModelId::SileroVadV4 => s
                                            .speech_engine
                                            .filter(|e| *e != SpeechEngineKind::Whisper)
                                            .unwrap_or_default(),
                                        _ => SpeechEngineKind::ParakeetV3,
                                    };
                                    self.session.send(
                                        LiveSessionCommand::ApproveAndStartVoiceSetup(engine),
                                    );
                                }
                            } else {
                                ui.label("Not installed");
                            }
                        });
                    }
                });
            }
        });

        ui.add_space(10.0);
        studio_card(ui, p, "Appearance", |ui| {
            ui.horizontal_wrapped(|ui| {
                form_label(ui, "Theme", 64.0, p.text_secondary);
                for (theme, text) in [
                    (ThemeChoice::Dark, "Dark"),
                    (ThemeChoice::Light, "Light"),
                    (ThemeChoice::System, "System"),
                ] {
                    if quiet_pill_button(ui, p, text, self.theme == theme).clicked() {
                        self.set_theme(theme);
                    }
                }
            });
            ui.add_space(6.0);
            ui.label(
                RichText::new("Companion cursor style")
                    .font(font_semibold(12.5))
                    .color(p.text_secondary),
            );
            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);
                for style in CursorStyle::ALL {
                    if cursor_style_preview_chip(ui, p, style, s.cursor_style == style).clicked() {
                        self.session.send(LiveSessionCommand::SetCursorStyle(style));
                        if self.overlay_enabled {
                            self.overlay.set_cursor_style(style);
                            self.last_cursor_style_sync = Some(style);
                        }
                    }
                }
            });
        });

        ui.add_space(12.0);
        studio_card(ui, p, "Speaking", |ui| {
            self.speaking_menu(ui, p, s);
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                singleline_input_30(ui, &mut self.live_tts_phrase, "Sample spoken phrase", 280.0);
                if quiet_pill_button_enabled(ui, p, "Play sample", false, !s.tts_muted).clicked() {
                    self.session
                        .send(LiveSessionCommand::SpeakTest(self.live_tts_phrase.clone()));
                }
            });
        });
    }

    fn render_providers_view(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        ui.label(
            RichText::new(
                "Connect signed-in accounts, local model servers, or API keys, and control cloud sharing.",
            )
            .font(font_body(13.0))
            .color(p.text_secondary),
        );
        ui.add_space(6.0);

        studio_card(ui, p, "Active model & connection", |ui| {
            let (verify_text, verify_col) = verification_label(s, p);
            ui.horizontal_wrapped(|ui| {
                centered_label_h(
                    ui,
                    24.0,
                    &s.active_model.display_summary(),
                    font_semibold(14.0),
                    p.text,
                );
                inline_tag_pill(ui, &verify_text, p.surface, verify_col, verify_col);
            });
            ui.add_space(4.0);
            let can_test = s.active_model.route.is_some()
                && !matches!(s.selection().verification, Verification::Testing);
            ui.horizontal_wrapped(|ui| {
                if primary_button_enabled(ui, p, "Test connection", can_test)
                    .on_hover_text("Send a quick verification check to the selected model")
                    .on_disabled_hover_text("Select an AI model first to test its connection")
                    .clicked()
                {
                    self.session
                        .send(LiveSessionCommand::TestActiveModelConnection);
                }
                if quiet_pill_button(ui, p, "Choose model", false).clicked() {
                    self.search.clear();
                    self.focus_search = true;
                    self.view = StudioView::Workspace;
                    self.switcher = Some(Switcher::Brain);
                }
                if quiet_pill_button(ui, p, "Refresh models", false).clicked() {
                    self.session
                        .send(LiveSessionCommand::RefreshDiscoveredModels);
                }
            });
            self.connection_notice(ui, p, s);
        });

        ui.add_space(8.0);
        studio_card(ui, p, "API keys & custom model ID", |ui| {
            self.key_form(ui, p, s);
        });

        ui.add_space(8.0);
        studio_card(ui, p, "Connected accounts", |ui| {
            let routes = [
                ProviderRoute::AntigravityCli,
                ProviderRoute::ChatGptCodex,
                ProviderRoute::ClaudeCode,
                ProviderRoute::GeminiCli,
            ];
            if ui.available_width() >= 680.0 {
                egui::Grid::new("connected_accounts_grid")
                    .num_columns(2)
                    .spacing([20.0, 6.0])
                    .show(ui, |ui| {
                        for pair in routes.chunks(2) {
                            for &route in pair {
                                self.inline_setup(ui, p, route, s);
                            }
                            ui.end_row();
                        }
                    });
            } else {
                ui.spacing_mut().item_spacing.y = 6.0;
                for route in routes {
                    self.inline_setup(ui, p, route, s);
                }
            }
        });

        ui.add_space(8.0);
        studio_card(ui, p, "Local model servers", |ui| {
            ui.label(
                RichText::new(
                    "Connect a local OpenAI-compatible server on this PC (loopback URLs only).",
                )
                .font(font_body(12.0))
                .color(p.text_secondary),
            );
            ui.add_space(4.0);
            let mut save_endpoint: Option<(ProviderRoute, String)> = None;
            let avail_w = ui.available_width();
            for (route, input) in &mut self.local_endpoint_inputs {
                let running = s.configured_routes.contains(route);
                ui.horizontal_wrapped(|ui| {
                    ui.allocate_ui_with_layout(
                        Vec2::new(104.0, 30.0),
                        Layout::left_to_right(Align::Center),
                        |ui| {
                            ui.set_min_size(Vec2::new(104.0, 30.0));
                            ui.spacing_mut().item_spacing.x = 6.0;
                            let (dot_rect, _) =
                                ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                            ui.painter().circle_filled(
                                dot_rect.center(),
                                3.5,
                                if running { p.ok_dot } else { p.weak_text },
                            );
                            ui.label(
                                RichText::new(provider_pill_name(*route))
                                    .font(font_semibold(13.0))
                                    .color(p.text),
                            );
                        },
                    );
                    let url_w = (avail_w - 280.0).clamp(180.0, 320.0);
                    singleline_input_30(ui, input, route.default_base_url(), url_w);
                    if quiet_pill_button(ui, p, "Save", false)
                        .on_hover_text(format!(
                            "Save local {} server URL and refresh models",
                            provider_pill_name(*route)
                        ))
                        .clicked()
                    {
                        save_endpoint = Some((*route, input.clone()));
                    }
                    centered_label_h(
                        ui,
                        30.0,
                        if running { "Running" } else { "Not detected" },
                        font_body(12.0),
                        if running { p.ok_dot } else { p.weak_text },
                    );
                });
            }
            if let Some((route, url)) = save_endpoint {
                self.session
                    .send(LiveSessionCommand::SetLocalEndpoint(route, url));
            }
        });

        if !s.cloud_consent_destinations.is_empty() {
            ui.add_space(12.0);
            studio_card(ui, p, "Approved cloud sharing", |ui| {
                for dest in &s.cloud_consent_destinations {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(friendly_destination_label(dest))
                                .font(font_body(13.0))
                                .color(p.text),
                        )
                        .on_hover_text(dest);
                        if quiet_pill_button(ui, p, "Revoke cloud sharing", false).clicked() {
                            self.session
                                .send(LiveSessionCommand::RevokeCloudConsent(dest.clone()));
                        }
                    });
                }
            });
        }
    }

    fn render_settings_shell(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        snap: &LiveSessionSnapshot,
    ) {
        egui::ScrollArea::vertical()
            .id_salt("skystrike-settings-scroll")
            .auto_shrink([false, false])
            .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded)
            .show(ui, |ui| {
                let avail_w = ui.available_width();
                let content_w = avail_w.min(STAGE_MAX_WIDTH);
                let pad = ((avail_w - content_w) * 0.5).max(0.0);
                ui.horizontal(|ui| {
                    if pad > 0.0 {
                        ui.add_space(pad);
                    }
                    ui.vertical(|ui| {
                        ui.set_width(content_w);

                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Settings").font(font_display(20.)));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = 14.0;
                                if quiet_pill_button(ui, p, "About", false).clicked() {
                                    self.about_open = true;
                                }
                                if quiet_pill_button(ui, p, "Commands (F1)", false).clicked() {
                                    self.palette_open = true;
                                    self.palette_highlight = 0;
                                    self.palette_last_query.clear();
                                    self.focus_palette = true;
                                }
                            });
                        });
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                            for &(tab_view, tab_label) in StudioView::SETTINGS_TABS {
                                let active = self.settings_group_for(self.view) == tab_view;
                                if quiet_pill_button(ui, p, tab_label, active).clicked() {
                                    self.view = tab_view;
                                }
                            }
                        });
                        ui.separator();
                        ui.add_space(6.0);
                        match self.view {
                            StudioView::ModelsSpeech | StudioView::VoiceEcho => {
                                self.render_models_speech_view(ui, p, snap);
                                ui.add_space(12.0);
                                ui.collapsing("Audio diagnostics", |ui| {
                                    self.render_voice_diagnostics_section(ui, p, snap)
                                });
                            }
                            StudioView::Providers => self.render_providers_view(ui, p, snap),
                            StudioView::Safety => self.render_safety_view(ui, p, snap),
                            StudioView::Workflows | StudioView::McpTools => {
                                self.render_workflows_view(ui, p, snap);
                                ui.add_space(12.0);
                                self.render_mcp_view(ui, p, snap);
                                ui.add_space(12.0);
                                self.render_profile_memory(ui, p, snap);
                                let mut grounded=snap.settings.grounded_targets;
                                if ui.add_enabled(!snap.busy,egui::Checkbox::new(&mut grounded,"Require visible control names for model clicks")).on_hover_text("Resolve targets through accessibility, text recognition or the configured local motor. Raw model coordinates are refused.").changed(){
                                    self.session.send(LiveSessionCommand::GroundedTargets(grounded));
                                }
                                let mut checks=snap.settings.parallel_checks;
                                if ui.checkbox(&mut checks,"Allow independent terminal and browser read checks in parallel").changed(){
                                    self.session.send(LiveSessionCommand::ParallelChecks(checks));
                                }
                            }
                            StudioView::SkyProto | StudioView::UiaPrefetch => {
                                if !self
                                    .inspector
                                    .render(ui, snap, &self.latest_runtime_snapshot)
                                {
                                    self.render_skyproto_view(ui, p, snap);
                                    ui.add_space(12.0);
                                    self.render_uia_view(ui, p, snap);
                                }
                            }
                            StudioView::Workspace => {}
                        }
                        ui.add_space(16.0);
                    });
                });
            });
    }

    fn settings_group_for(&self, v: StudioView) -> StudioView {
        match v {
            StudioView::ModelsSpeech | StudioView::VoiceEcho => StudioView::ModelsSpeech,
            StudioView::Providers => StudioView::Providers,
            StudioView::Safety => StudioView::Safety,
            StudioView::Workflows | StudioView::McpTools => StudioView::Workflows,
            StudioView::SkyProto | StudioView::UiaPrefetch => StudioView::SkyProto,
            StudioView::Workspace => StudioView::Workspace,
        }
    }

    fn render_voice_diagnostics_section(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        snap: &LiveSessionSnapshot,
    ) {
        studio_card(ui, p, "Audio, echo cancellation and GPU", |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    egui::ProgressBar::new(snap.vu_level_rms.clamp(0.0, 1.0))
                        .desired_width(220.0)
                        .text(format!("Mic {:.1} dBFS", snap.vu_dbfs)),
                );
                ui.label(
                    RichText::new(format!(
                        "Early-STT {EARLY_STT_TRIGGER_MS} ms  ·  Shortcut {SHORTCUT_PAUSE_MS} ms  ·  Partial {PARTIAL_INTENT_INTERVAL_MS} ms"
                    ))
                    .font(font_body(12.0))
                    .color(p.text_secondary),
                );
            });
            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Spoken:").color(p.text_secondary));
                ui.text_edit_singleline(&mut self.echo_test_tts);
                ui.label(RichText::new("Mic:").color(p.text_secondary));
                ui.text_edit_singleline(&mut self.echo_test_heard);
                if quiet_pill_button(ui, p, "Check self-echo", false).clicked() {
                    let mut te = TranscriptEcho::new();
                    te.record_tts(&self.echo_test_tts, 10.0);
                    self.echo_suppressed_result =
                        Some(te.is_self_echo(&self.echo_test_heard, 11.0));
                }
            });
            if let Some(is_echo) = self.echo_suppressed_result {
                ui.label(
                    RichText::new(if is_echo {
                        "Suppressed: matched active spoken reply"
                    } else {
                        "Passed: treated as user speech"
                    })
                    .color(if is_echo { p.warn_text } else { p.ok_dot }),
                );
            }
            let pkt = AudioPacketizer::new(16_000, AudioWireCodec::Pcm16);
            ui.label(
                RichText::new(format!(
                    "Noise floor {:.1} dBFS  ·  20 ms frame ({} samples)  ·  Endpoints {}  ·  GPUs {}",
                    self.vad_silence_threshold_db,
                    pkt.frame_samples(),
                    self.audio_endpoints.len(),
                    self.gpu_adapters.len()
                ))
                .font(font_mono(12.0))
                .color(p.weak_text),
            );
            for gpu in &self.gpu_adapters {
                ui.label(
                    RichText::new(format!(
                        "{} ({} MB VRAM, {})",
                        gpu.name, gpu.dedicated_vram_mb, gpu.backend
                    ))
                    .font(font_body(12.5))
                    .color(p.text_secondary),
                );
            }
        });
    }

    fn render_safety_view(&mut self, ui: &mut egui::Ui, p: &Palette, snap: &LiveSessionSnapshot) {
        ui.label(
            RichText::new(
                "Press Esc twice at any time to stop. Moving your mouse takes back control immediately.",
            )
            .font(font_body(13.0))
            .color(p.text_secondary),
        );
        ui.add_space(10.0);

        let has_private_target = self
            .private_target
            .as_deref()
            .is_some_and(|t| !t.trim().is_empty());

        studio_card(ui, p, "Execution mode and safety", |ui| {
            let safety_label_w = 142.0;
            ui.horizontal_wrapped(|ui| {
                form_label(ui, "Mode", safety_label_w, p.text);
                for (mode, label) in [
                    (AgentMode::DryRun, "Dry-Run (preview)"),
                    (AgentMode::Guide, "Guide (point & explain)"),
                    (AgentMode::Drive, "Drive (active desktop)"),
                    (AgentMode::Background, "Background (bound app)"),
                ] {
                    let enabled = (mode != AgentMode::Background || has_private_target)
                        && (mode != AgentMode::Drive || !has_private_target);
                    let btn = quiet_pill_button_enabled(ui, p, label, self.mode == mode, enabled)
                        .on_disabled_hover_text(if mode == AgentMode::Drive {
                            "Clear the private target before enabling Drive"
                        } else {
                            "Bind a target app (e.g. notepad.exe) below to enable Background mode"
                        });
                    if enabled && btn.clicked() {
                        self.mode = mode;
                        self.evaluate_dsl();
                        self.push_policy_to_session();
                    }
                }
            });
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                form_label(ui, "Confirmation", safety_label_w, p.text);
                for (perm, label) in [
                    (PermissionMode::RequestReview, "Ask before sensitive"),
                    (PermissionMode::Auto, "Auto (ask for critical actions)"),
                    (PermissionMode::Turbo, "Turbo"),
                ] {
                    if quiet_pill_button(ui, p, label, self.permission == perm).clicked() {
                        self.permission = perm;
                        self.evaluate_dsl();
                        self.push_policy_to_session();
                    }
                }
            });
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                form_label(ui, "Private target app", safety_label_w, p.text);
                singleline_input_30(
                    ui,
                    &mut self.private_app_input,
                    "notepad.exe, code.exe...",
                    200.0,
                );
                let can_bind = !self.private_app_input.trim().is_empty();
                if primary_button_enabled(ui, p, "Bind app", can_bind)
                    .on_disabled_hover_text("Enter an executable name such as notepad.exe first")
                    .clicked()
                {
                    let trimmed = self.private_app_input.trim().to_string();
                    if !trimmed.is_empty() {
                        self.private_target = Some(trimmed);
                        self.mode = AgentMode::Background;
                        self.evaluate_dsl();
                        self.push_policy_to_session();
                    }
                }
                if has_private_target && quiet_pill_button(ui, p, "Clear", false).clicked() {
                    self.private_target = None;
                    self.private_app_input.clear();
                    self.mode = AgentMode::DryRun;
                    self.permission = PermissionMode::Auto;
                    self.evaluate_dsl();
                    self.session.send(LiveSessionCommand::ClearPrivateTarget);
                }
            });
            if !has_private_target {
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    ui.add_space(safety_label_w + 8.0);
                    ui.label(
                        RichText::new(
                            "Bind a specific app to restrict all actions to that window in Background mode.",
                        )
                        .font(font_body(12.0))
                        .color(p.weak_text),
                    );
                });
            }
            ui.add_space(8.0);
            ui.separator();
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                form_label(ui, "Screen target badges", safety_label_w, p.text);
                if quiet_pill_button(
                    ui,
                    p,
                    if self.show_numbers {
                        "Hide numbers"
                    } else {
                        "Show numbers"
                    },
                    self.show_numbers,
                )
                .clicked()
                {
                    self.toggle_overlay();
                }
                centered_label_h(
                    ui,
                    30.0,
                    "Label interactive buttons on the tracked window for spoken selection.",
                    font_body(12.0),
                    p.weak_text,
                );
            });
        });

        ui.add_space(12.0);
        studio_card(ui, p, "Emergency stop & window protection", |ui| {
            let uipi = check_uipi_for_hwnd(snap.target_hwnd).unwrap_or(UipiCheckResult {
                caller_rid: 0,
                target_rid: 0,
                allowed: false,
            });
            let target_perm_summary = match &snap.target_window_summary {
                Some(name) if uipi.allowed => format!("Target window \"{name}\" · Input allowed"),
                Some(name) if uipi.target_rid != 0 => {
                    format!("Target window \"{name}\" · Elevated window (input blocked)")
                }
                Some(name) => format!("Target window \"{name}\" · Ready"),
                None => "No target window selected yet".to_string(),
            };
            ui.label(
                RichText::new(target_perm_summary)
                    .font(font_body(13.0))
                    .color(p.text),
            );
            ui.add_space(4.0);
            ui.label(
                RichText::new(format!(
                    "Emergency stop: {}  ·  F8 confirmations approved: {}",
                    if self.safety_hooks.is_aborted() {
                        "Triggered"
                    } else {
                        "Armed"
                    },
                    self.safety_hooks.approval_sequence()
                ))
                .font(font_body(12.5))
                .color(p.text_secondary),
            );
            ui.add_space(6.0);
            ui.collapsing("Advanced safety timings & Windows integrity", |ui| {
                let uipi_line = format_uipi_diagnostic_line(&uipi, snap.target_window_summary.is_some());
                ui.label(RichText::new(uipi_line).font(font_mono(12.0)).color(p.text_secondary));
                ui.label(
                    RichText::new(format!(
                        "Esc×2 hardware kill <= {DOUBLE_ESC_WINDOW_MS} ms  ·  Takeover grace {TAKEOVER_GRACE_MS} ms  ·  SendInput {TYPE_BATCH_UNITS}-UTF16 ({RICHEDIT_CHAR_DELAY_MS} ms RichEdit fallback)"
                    ))
                    .font(font_mono(12.0))
                    .color(p.weak_text),
                );
            });
        });

        ui.add_space(12.0);
        ui.collapsing("Test action safety rules (Advanced)", |ui| {
            studio_card(ui, p, "Command safety preview", |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut self.dsl_script)
                        .font(egui::TextStyle::Monospace)
                        .desired_rows(4)
                        .desired_width(f32::INFINITY),
                );
                ui.add_space(6.0);
                if primary_button(ui, p, "Evaluate safety").clicked() {
                    self.evaluate_dsl();
                }
                ui.add_space(6.0);
                for (cmd_text, decision) in &self.safety_decisions {
                    let (badge, col) = match decision {
                        SafetyDecision::Allow => ("Allowed", p.ok_dot),
                        SafetyDecision::RequireConfirm { .. } => ("Confirm", p.warn_text),
                        SafetyDecision::Block { .. } => ("Blocked", p.error_text),
                    };
                    ui.horizontal(|ui| {
                        status_pill(ui, badge, col, p.surface, col, p.border);
                        ui.label(RichText::new(cmd_text).font(font_body(13.0)).color(p.text));
                    });
                }
            });
        });
    }

    fn render_workflows_view(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        ui.label(
            RichText::new(
                "Create parameterized desktop macros and connect local MCP tool servers with safety approvals.",
            )
            .font(font_body(13.0))
            .color(p.text_secondary),
        );
        ui.add_space(10.0);

        studio_card(ui, p, "Reusable workflow", |ui| {
            ui.horizontal_wrapped(|ui| {
                centered_label_h(ui, 30.0, "Name", font_semibold(12.5), p.text_secondary);
                singleline_input_30(ui, &mut self.workflow_name, "find-and-jump", 190.0);
                if quiet_pill_button(ui, p, "Compile & preview", false).clicked() {
                    self.evaluate_workflow();
                }
                let can_save =
                    !self.workflow_name.trim().is_empty() && self.workflow_error.is_none();
                if quiet_pill_button_enabled(ui, p, "Save workflow", false, can_save)
                    .on_hover_text("Save this workflow to settings.json for 1-click replay")
                    .on_disabled_hover_text("Fix syntax issues and enter a workflow name first")
                    .clicked()
                {
                    self.evaluate_workflow();
                    if self.workflow_error.is_none() {
                        self.session
                            .send(LiveSessionCommand::SaveWorkflow(SavedWorkflow {
                                name: self.workflow_name.clone(),
                                source: self.workflow_source.clone(),
                                fields: self.workflow_fields.clone(),
                            }));
                    }
                }
                let can_run = !self.workflow_bound_steps.is_empty() && !s.busy;
                let run_label = if matches!(self.mode, AgentMode::DryRun | AgentMode::Guide) {
                    "Preview run"
                } else {
                    "Run workflow"
                };
                if primary_button_enabled(ui, p, run_label, can_run)
                    .on_hover_text("Execute the compiled steps under the active safety mode")
                    .on_disabled_hover_text("Compile a valid workflow first")
                    .clicked()
                {
                    self.evaluate_workflow();
                    if !self.workflow_bound_steps.is_empty() {
                        self.session.send(LiveSessionCommand::RunWorkflow {
                            name: self.workflow_name.clone(),
                            steps: self.workflow_bound_steps.clone(),
                        });
                    }
                }
            });
            ui.add_space(6.0);
            ui.label(
                RichText::new(
                    "Steps (click <label> · type {{field}} · press <combo> · wait · wait for <label> · expect <label>)",
                )
                .font(font_body(12.0))
                .color(p.weak_text),
            );
            let source_changed = ui
                .add(
                    egui::TextEdit::multiline(&mut self.workflow_source)
                        .font(egui::TextStyle::Monospace)
                        .desired_rows(4)
                        .desired_width(f32::INFINITY),
                )
                .changed();
            ui.add_space(6.0);
            ui.label(
                RichText::new("Fields (one key=value per line)")
                    .font(font_body(12.0))
                    .color(p.text_secondary),
            );
            let fields_changed = ui
                .add(
                    egui::TextEdit::multiline(&mut self.workflow_fields)
                        .font(egui::TextStyle::Monospace)
                        .desired_rows(2)
                        .desired_width(f32::INFINITY),
                )
                .changed();
            if source_changed || fields_changed {
                self.evaluate_workflow();
            }
            ui.add_space(6.0);
            let preview_col = if self.workflow_error.is_some() {
                p.error_text
            } else {
                p.ok_dot
            };
            ui.label(
                RichText::new(&self.workflow_output)
                    .font(font_mono(12.0))
                    .color(preview_col),
            );
            if let Some(status) = &s.last_workflow_status {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(status)
                        .font(font_body(12.5))
                        .color(p.text_secondary),
                );
            }

            if !s.saved_workflows.is_empty() {
                ui.add_space(8.0);
                ui.separator();
                ui.add_space(4.0);
                ui.label(
                    RichText::new("Saved workflows")
                        .font(font_semibold(13.0))
                        .color(p.text),
                );
                let mut load_wf: Option<SavedWorkflow> = None;
                let mut delete_name: Option<String> = None;
                for wf in &s.saved_workflows {
                    ui.horizontal_wrapped(|ui| {
                        centered_label_h(ui, 30.0, &wf.name, font_semibold(12.5), p.text);
                        if quiet_pill_button(ui, p, "Load", false).clicked() {
                            load_wf = Some(wf.clone());
                        }
                        if quiet_pill_button(ui, p, "Delete", false).clicked() {
                            delete_name = Some(wf.name.clone());
                        }
                    });
                }
                if let Some(wf) = load_wf {
                    self.workflow_name = wf.name;
                    self.workflow_source = wf.source;
                    self.workflow_fields = wf.fields;
                    self.evaluate_workflow();
                }
                if let Some(name) = delete_name {
                    self.session.send(LiveSessionCommand::DeleteWorkflow(name));
                }
            }
        });
    }

    fn render_profile_memory(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        studio_card(ui, p, "Profile memory", |ui| {
            ui.label(RichText::new("Save a preference for future tasks. Notes can be included in model requests. Keep secrets out.").font(font_body(12.)).color(p.text_secondary));
            ui.horizontal_wrapped(|ui| {
                singleline_input_30(ui, &mut self.memory_note, "Preference to remember", 240.);
                let enabled = !s.busy
                    && s.private_target.is_none()
                    && !self.memory_note.trim().is_empty()
                    && self.memory_note.chars().count() <= 1500;
                if quiet_pill_button_enabled(ui, p, "Save note", false, enabled).clicked() {
                    self.session
                        .send(LiveSessionCommand::SaveMemoryNote(std::mem::take(
                            &mut self.memory_note,
                        )));
                }
            });
            if s.status_message.starts_with("Saved profile memory")
                || s.status_message.starts_with("Memory note rejected")
            {
                ui.label(&s.status_message);
            }
        });
        ui.add_space(8.);
    }

    fn render_mcp_view(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        let policy = McpApprovalPolicy::from_permission(self.permission);
        studio_card(ui, p, "MCP tool servers", |ui| {
            ui.horizontal_wrapped(|ui| {
                centered_label_h(
                    ui,
                    24.0,
                    "Active approval policy:",
                    font_semibold(12.5),
                    p.text_secondary,
                );
                inline_tag_pill(
                    ui,
                    policy.plain_label(),
                    p.accent_soft,
                    p.accent_text,
                    p.accent,
                );
            });
            ui.label(
                RichText::new(policy.plain_description())
                    .font(font_body(12.0))
                    .color(p.weak_text),
            );
            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                singleline_input_30(ui, &mut self.mcp_name_input, "Server name", 136.0);
                singleline_input_30(
                    ui,
                    &mut self.mcp_cmd_input,
                    "Command (npx, uvx, node)",
                    196.0,
                );
                singleline_input_30(ui, &mut self.mcp_args_input, "Arguments (optional)", 196.0);
                let can_add =
                    !self.mcp_name_input.trim().is_empty() && !self.mcp_cmd_input.trim().is_empty();
                if primary_button_enabled(ui, p, "Add server", can_add)
                    .on_disabled_hover_text("Enter a server name and executable command")
                    .clicked()
                {
                    let args = self
                        .mcp_args_input
                        .split_whitespace()
                        .map(str::to_string)
                        .collect();
                    self.session
                        .send(LiveSessionCommand::AddMcpServer(McpServerConfig {
                            name: std::mem::take(&mut self.mcp_name_input),
                            command: std::mem::take(&mut self.mcp_cmd_input),
                            args,
                        }));
                    self.mcp_args_input.clear();
                }
            });
            ui.add_space(8.0);
            if s.mcp_servers.is_empty() {
                ui.label(
                    RichText::new(
                        "No MCP tool servers configured. Add a local stdio server above to discover live tools with API secrets stripped from child environments.",
                    )
                    .font(font_body(12.5))
                    .color(p.text_secondary),
                );
            } else {
                for server in &s.mcp_servers {
                    let inspecting = s.mcp_inspecting.as_deref() == Some(server.name.as_str());
                    let status = s
                        .mcp_server_status
                        .get(&server.name)
                        .map(String::as_str)
                        .unwrap_or("Not connected yet");
                    ui.separator();
                    ui.horizontal_wrapped(|ui| {
                        centered_label_h(ui, 30.0, &server.name, font_semibold(13.0), p.text);
                        let cmd_text = if server.args.is_empty() {
                            server.command.clone()
                        } else {
                            format!("{} {}", server.command, server.args.join(" "))
                        };
                        centered_label_h(ui, 30.0, &cmd_text, font_mono(12.0), p.weak_text);
                        if quiet_pill_button_enabled(
                            ui,
                            p,
                            if inspecting {
                                "Discovering…"
                            } else {
                                "Discover tools"
                            },
                            false,
                            !inspecting,
                        )
                        .clicked()
                        {
                            self.session
                                .send(LiveSessionCommand::InspectMcpServer(server.name.clone()));
                        }
                        if quiet_pill_button(ui, p, "Share with CLI", false).clicked() {
                            self.session.send(LiveSessionCommand::SyncMcpRegistry {
                                export: Some(server.name.clone()),
                                import: None,
                            });
                        }
                        if quiet_pill_button(ui, p, "Remove", false).clicked() {
                            self.session
                                .send(LiveSessionCommand::RemoveMcpServer(server.name.clone()));
                        }
                    });
                    ui.label(
                        RichText::new(status)
                            .font(font_body(12.0))
                            .color(p.text_secondary),
                    );
                    if let Some(tools) = s.mcp_discovered_tools.get(&server.name) {
                        for tool in tools {
                            let res = check_mcp_tool_policy(tool, policy, false);
                            let (tag, col) = match res {
                                Ok(()) => ("Permitted", p.ok_dot),
                                Err(skystrike_providers::ProviderError::ConfirmationRequired(
                                    _,
                                )) => ("Approval required", p.warn_text),
                                Err(_) => ("Blocked", p.error_text),
                            };
                            ui.horizontal_wrapped(|ui| {
                                status_pill(ui, tag, col, p.surface, col, p.border);
                                ui.label(
                                    RichText::new(if tool.description.is_empty() {
                                        tool.name.clone()
                                    } else {
                                        format!("{} — {}", tool.name, tool.description)
                                    })
                                    .font(font_body(12.5))
                                    .color(p.text),
                                );
                            });
                        }
                    }
                }
            }
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.strong("Shared CLI registry");
                if ui.button("Refresh registry").clicked() {
                    self.session.send(LiveSessionCommand::SyncMcpRegistry {
                        export: None,
                        import: None,
                    });
                }
            });
            ui.weak(
                "Import copies a local stdio configuration. Discovery only runs when requested.",
            );
            if let Some(message) = &s.shared_notice {
                ui.label(message);
            }
            for (name, kind) in &s.shared_mcp {
                ui.horizontal_wrapped(|ui| {
                    ui.label(name);
                    ui.weak(kind);
                    if kind == "Stdio" && ui.button("Import copy").clicked() {
                        self.session.send(LiveSessionCommand::SyncMcpRegistry {
                            export: None,
                            import: Some(name.clone()),
                        });
                    }
                });
            }
        });
    }

    fn render_skyproto_view(&mut self, ui: &mut egui::Ui, p: &Palette, snap: &LiveSessionSnapshot) {
        ui.label(
            RichText::new(
                "Verify live session health, real-time media loopback, and detected screen controls.",
            )
            .font(font_body(13.0))
            .color(p.text_secondary),
        );
        ui.add_space(10.0);

        studio_card(ui, p, "Live session health", |ui| {
            let diag_label_w = 100.0;
            let (verify_text, verify_col) = verification_label(snap, p);
            ui.horizontal_wrapped(|ui| {
                ui.allocate_ui_with_layout(
                    Vec2::new(diag_label_w, 24.0),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        ui.set_min_size(Vec2::new(diag_label_w, 24.0));
                        ui.label(
                            RichText::new("Active model")
                                .font(font_body(12.0))
                                .color(p.weak_text),
                        );
                    },
                );
                centered_label_h(
                    ui,
                    24.0,
                    &snap.active_model.display_summary(),
                    font_semibold(12.5),
                    p.text,
                );
                inline_tag_pill(ui, &verify_text, p.surface, verify_col, verify_col);
            });
            ui.horizontal_wrapped(|ui| {
                ui.allocate_ui_with_layout(
                    Vec2::new(diag_label_w, 24.0),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        ui.set_min_size(Vec2::new(diag_label_w, 24.0));
                        ui.label(
                            RichText::new("Speech")
                                .font(font_body(12.0))
                                .color(p.weak_text),
                        );
                    },
                );
                let speech_summary = format!(
                    "{} · {}",
                    snap.actual_engine_label,
                    if snap.actual_accelerator_label.is_empty() {
                        "Idle"
                    } else {
                        snap.actual_accelerator_label.as_str()
                    }
                );
                centered_label_h(ui, 24.0, &speech_summary, font_semibold(12.5), p.text);
                if let Some(ms) = snap.last_transcribe_ms {
                    centered_label_h(
                        ui,
                        24.0,
                        &format!("({ms} ms last transcription)"),
                        font_mono(12.0),
                        p.ok_dot,
                    );
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.allocate_ui_with_layout(
                    Vec2::new(diag_label_w, 24.0),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        ui.set_min_size(Vec2::new(diag_label_w, 24.0));
                        ui.label(
                            RichText::new("Safety mode")
                                .font(font_body(12.0))
                                .color(p.weak_text),
                        );
                    },
                );
                centered_label_h(
                    ui,
                    24.0,
                    mode_short_label(self.mode),
                    font_semibold(12.5),
                    p.text,
                );
                centered_label_h(ui, 24.0, "·", font_body(12.0), p.weak_text);
                centered_label_h(ui, 24.0, "Target window", font_body(12.0), p.weak_text);
                centered_label_h(
                    ui,
                    24.0,
                    snap.target_window_summary
                        .as_deref()
                        .unwrap_or("None detected"),
                    font_body(12.5),
                    p.text_secondary,
                );
                let mut meta = vec![format!("Turns {}", snap.turn_log.len())];
                if !self.audio_endpoints.is_empty() {
                    meta.push(format!("Audio devices {}", self.audio_endpoints.len()));
                }
                if !self.gpu_adapters.is_empty() {
                    meta.push(format!("GPUs {}", self.gpu_adapters.len()));
                }
                centered_label_h(ui, 24.0, "·", font_body(12.0), p.weak_text);
                centered_label_h(ui, 24.0, &meta.join(" · "), font_body(12.0), p.weak_text);
            });
        });

        ui.add_space(12.0);
        ui.checkbox(
            &mut self.announce_status,
            "Announce action phases to screen readers for this session",
        );
        studio_card(ui, p, "Model activity · last 64 seconds", |ui| {
            let runtime = self.runtime_snapshot();
            let chart = crate::snapshot::CompositeTelemetryChart::from_snapshot(
                &runtime.telemetry,
                runtime.published_at_ms / 1000,
            );
            ui.label(format!("Session cost {}   ·   Median and 95th percentile latency   ·   Requests per second",runtime.session_cost_display));
            chart.render(ui, egui::vec2(ui.available_width(), 68.0));
        });
        ui.add_space(12.0);
        studio_card(ui, p, "Real-time media loopback", |ui| {
            ui.horizontal_wrapped(|ui| {
                if primary_button(ui, p, "Test WebRTC loopback").clicked() {
                    self.session.send(LiveSessionCommand::RunWebRtcSelfTest);
                }
                if let Some(summary) = &snap.webrtc_selftest_summary {
                    centered_label_h(ui, 30.0, summary, font_mono(12.0), p.ok_dot);
                } else {
                    centered_label_h(
                        ui,
                        30.0,
                        "Run a local audio/video loopback check to verify the media pipeline.",
                        font_body(12.5),
                        p.text_secondary,
                    );
                }
            });
            ui.add_space(6.0);
            ui.collapsing("Technical protocol details", |ui| {
                ui.label(
                    RichText::new(format!(
                        "SkyProto packed binary frames · WebRTC Opus 48 kHz + H.264 90 kHz loopback · UIA watchdog {UIA_WATCHDOG_TIMEOUT_MS} ms · WinEvent debounce {WINEVENT_DEBOUNCE_MS} ms"
                    ))
                    .font(font_mono(12.0))
                    .color(p.weak_text),
                );
            });
        });
    }

    fn render_uia_view(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        studio_card(ui, p, "Detected screen controls", |ui| {
            if s.latest_ui_elements.is_empty() {
                ui.label(
                    RichText::new(
                        "No live controls captured yet. Focus another desktop window to inspect its accessible controls.",
                    )
                    .font(font_body(12.5))
                    .color(p.text_secondary),
                );
            }
            for (i, e) in s
                .latest_ui_elements
                .iter()
                .enumerate()
                .filter(|(_, e)| !e.is_password)
            {
                ui.label(
                    RichText::new(format!("#{} · {} · {}", i + 1, e.name, e.control_type))
                        .font(font_body(12.5))
                        .color(p.text),
                );
            }
        });
    }
    fn render_command_palette(
        &mut self,
        ctx: &egui::Context,
        p: &Palette,
        snap: &LiveSessionSnapshot,
    ) {
        if self.palette_open && !self.command_palette.is_open() {
            self.command_palette.open();
        }
        if self.palette_query != self.palette_last_query {
            self.palette_last_query = self.palette_query.clone();
            self.command_palette.set_query(&self.palette_query);
        }
        self.palette_highlight = self.command_palette.selected_index();

        let mut activation: Option<PaletteActivation> = None;
        let mut kb_moved = false;
        ctx.input_mut(|i| {
            if !self.command_palette.hits().is_empty() {
                if i.consume_key(Modifiers::NONE, Key::ArrowDown) {
                    self.command_palette.move_selection(1);
                    self.palette_highlight = self.command_palette.selected_index();
                    kb_moved = true;
                } else if i.consume_key(Modifiers::NONE, Key::ArrowUp) {
                    self.command_palette.move_selection(-1);
                    self.palette_highlight = self.command_palette.selected_index();
                    kb_moved = true;
                } else if i.consume_key(Modifiers::NONE, Key::Enter) {
                    activation = self
                        .command_palette
                        .activate_selected(Some(&self.user_aliases));
                }
            }
        });

        let hits = self.command_palette.hits().to_vec();
        let commands = self.command_palette.commands().to_vec();
        let mut clicked_index: Option<usize> = None;

        egui::Modal::new(Id::new("skystrike-command-palette")).show(ctx, |ui| {
            ui.set_min_width(460.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Command Palette")
                        .font(font_semibold(17.0))
                        .color(p.text),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new("Ctrl+K")
                            .font(font_mono(11.5))
                            .color(p.accent_text),
                    );
                });
            });
            ui.add_space(6.0);
            let search_edit = ui.add_sized(
                [ui.available_width(), 32.0],
                egui::TextEdit::singleline(&mut self.palette_query)
                    .hint_text("Search views, voice controls, aliases, or theme… (↑↓ Enter)")
                    .vertical_align(Align::Center)
                    .margin(Margin::symmetric(8, 5)),
            );
            if search_edit.changed() {
                self.palette_last_query = self.palette_query.clone();
                self.command_palette.set_query(&self.palette_query);
                self.palette_highlight = self.command_palette.selected_index();
            }
            if std::mem::take(&mut self.focus_palette) {
                search_edit.request_focus();
            }
            ui.add_space(8.0);
            egui::ScrollArea::vertical()
                .max_height(320.0)
                .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded)
                .show(ui, |ui| {
                    if hits.is_empty() {
                        ui.label(
                            RichText::new("No matching commands.")
                                .font(font_body(12.5))
                                .color(p.text_secondary),
                        );
                    }
                    for (idx, hit) in hits.iter().enumerate() {
                        let cmd = &commands[hit.command_index];
                        let title = if cmd.id == "voice.toggle" {
                            if snap.listening {
                                "Pause listening"
                            } else {
                                "Start listening"
                            }
                        } else {
                            cmd.title.as_str()
                        };
                        let focused = idx == self.palette_highlight;
                        let shortcut_suffix = cmd
                            .shortcut
                            .as_deref()
                            .map(|s| format!("   [{s}]"))
                            .unwrap_or_default();
                        let row = egui::Button::new(
                            RichText::new(format!(
                                "{}  ·  {}{}",
                                cmd.category, title, shortcut_suffix
                            ))
                            .font(if focused {
                                font_semibold(13.5)
                            } else {
                                font_body(13.5)
                            })
                            .color(if focused {
                                p.accent_text
                            } else {
                                p.text
                            }),
                        )
                        .fill(if focused { p.accent_soft } else { p.panel })
                        .stroke(Stroke::new(1.0, if focused { p.accent } else { p.border }))
                        .corner_radius(CornerRadius::same(8))
                        .min_size(Vec2::new(440.0, 34.0));
                        let resp = ui.add(row);
                        if kb_moved && focused {
                            resp.scroll_to_me(Some(Align::Center));
                        }
                        if resp.clicked() {
                            clicked_index = Some(idx);
                        }
                    }
                });
            ui.add_space(6.0);
            if quiet_pill_button(ui, p, "Close (Esc)", false).clicked() {
                self.command_palette.close();
                self.palette_open = false;
                self.focus_composer = true;
            }
        });

        if let Some(idx) = clicked_index {
            let delta = idx as isize - self.command_palette.selected_index() as isize;
            self.command_palette.move_selection(delta);
            activation = self
                .command_palette
                .activate_selected(Some(&self.user_aliases));
        }

        if let Some(activated) = activation {
            self.palette_open = false;
            self.palette_query.clear();
            self.palette_last_query.clear();
            self.palette_highlight = 0;
            match activated {
                PaletteActivation::Execute { command_id } => {
                    if let Some(action) = palette_action_for_id(&command_id) {
                        match action {
                            PaletteAction::SwitchView(v) => {
                                use crate::inspector::Section;
                                self.inspector.section = match command_id.as_str() {
                                    "settings.start" => Section::Start,
                                    "settings.runs" => Section::Runs,
                                    "settings.fleet" => Section::Fleet,
                                    "settings.config" => Section::Settings,
                                    _ => Section::Health,
                                };
                                self.view = v;
                            }
                            PaletteAction::SetTheme(t) => self.set_theme(t),
                            PaletteAction::ToggleListening => self.toggle_listening(snap.listening),
                            PaletteAction::ToggleNumbers => self.toggle_overlay(),
                            PaletteAction::StopSession => {
                                self.session.send(LiveSessionCommand::StopAll)
                            }
                            PaletteAction::RunPrompt => {
                                self.view = StudioView::Workspace;
                                self.focus_composer = true;
                            }
                            PaletteAction::OpenAbout => self.about_open = true,
                            PaletteAction::CloseApp => {
                                ctx.send_viewport_cmd(ViewportCommand::Close)
                            }
                        }
                    }
                }
                PaletteActivation::RunWithInitial {
                    command_id,
                    initial_input,
                } => {
                    if command_id == "prompt.run" && !initial_input.trim().is_empty() {
                        self.view = StudioView::Workspace;
                        self.session
                            .send(LiveSessionCommand::SubmitTextTurn(initial_input));
                    }
                }
                PaletteActivation::AliasMatched {
                    expansion,
                    trailing_args,
                    ..
                } => {
                    let prompt = if trailing_args.is_empty() {
                        expansion
                    } else {
                        format!("{expansion} {trailing_args}")
                    };
                    self.view = StudioView::Workspace;
                    // A local shortcut fills an editable draft, never authorizes input.
                    if self.composer_input.is_empty() {
                        self.alias_review = Some(crate::palette::ConfirmModal::open(
                            "Load shortcut draft",
                            prompt,
                        ));
                    }
                }
            }
        }
    }

    fn render_about_modal(&mut self, ctx: &egui::Context, p: &Palette) {
        egui::Modal::new(Id::new("skystrike-about-modal")).show(ctx, |ui| {
            ui.set_max_width(420.0);
            ui.horizontal(|ui| {
                if let Some(tex) = &self.brand_tex {
                    ui.add(egui::Image::new(tex).fit_to_exact_size(Vec2::splat(48.0)));
                }
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new("SkyStrike")
                            .font(font_display(20.0))
                            .color(p.text),
                    );
                    ui.label(
                        RichText::new(format!(
                            "Version {}  ·  PWDS Strike Suite",
                            env!("CARGO_PKG_VERSION")
                        ))
                        .color(p.text_secondary),
                    );
                });
            });
            ui.add_space(8.0);
            ui.label(
                RichText::new(
                    "Speak or type to control Windows. Preview actions in Dry-Run and press Esc twice to stop.",
                )
                .color(p.text_secondary),
            );
            ui.add_space(8.0);
            if let Some(tex) = &self.pwds_tex {
                ui.horizontal(|ui| {
                    ui.add(egui::Image::new(tex).fit_to_exact_size(Vec2::new(88.0, 24.0)));
                    ui.label(RichText::new("PWDS (MIT License)").small().color(p.weak_text));
                });
            }
            ui.add_space(10.0);
            if primary_button(ui, p, "Close").clicked() {
                self.about_open = false;
            }
        });
    }
}

/// Custom vector UI glyphs painted with `egui::Painter` so every icon stays sharp at any DPI.
#[derive(Clone, Copy)]
enum Icon {
    Star(bool),
    Mic,
    Chevron,
    Check,
    History,
    Settings,
    Close,
    Refresh,
}

fn icon(painter: &egui::Painter, glyph: Icon, center: Pos2, scale: f32, color: Color32) {
    let stroke = Stroke::new(1.5, color);
    let pos = |x, y| center + Vec2::new(x, y) * scale;
    let line = |points: &[(f32, f32)]| {
        painter.add(Shape::line(
            points.iter().map(|&(x, y)| pos(x, y)).collect(),
            stroke,
        ));
    };
    match glyph {
        Icon::Chevron => line(&[(-3.8, -1.8), (0.0, 2.0), (3.8, -1.8)]),
        Icon::Check => line(&[(-4.8, 0.0), (-1.4, 3.4), (4.8, -3.8)]),
        Icon::Close => {
            line(&[(-4.2, -4.2), (4.2, 4.2)]);
            line(&[(4.2, -4.2), (-4.2, 4.2)]);
        }
        Icon::History => {
            painter.circle_stroke(center, 5.8 * scale, stroke);
            line(&[(0.0, -3.2), (0.0, 0.4), (2.8, 2.0)]);
        }
        Icon::Settings => {
            for (y, knob_x) in [(-3.8f32, -2.0f32), (0.0, 2.2), (3.8, -1.2)] {
                line(&[(-5.5, y), (5.5, y)]);
                painter.circle_filled(pos(knob_x, y), 1.8 * scale, color);
            }
        }
        Icon::Refresh => {
            let arc: Vec<Pos2> = (0..=18)
                .map(|i| {
                    let a = -0.35 + (i as f32 / 18.0) * std::f32::consts::TAU * 0.78;
                    pos(5.2 * a.cos(), 5.2 * a.sin())
                })
                .collect();
            painter.add(Shape::line(arc, stroke));
            line(&[(2.8, -5.2), (5.8, -4.6), (4.8, -1.6)]);
        }
        Icon::Star(filled) => {
            let points: Vec<_> = (0..10)
                .map(|i| {
                    let angle =
                        i as f32 * std::f32::consts::TAU / 10. - std::f32::consts::FRAC_PI_2;
                    center + Vec2::angled(angle) * (if i % 2 == 0 { 7. } else { 3.6 }) * scale
                })
                .collect();
            if filled {
                let mut mesh = Mesh::default();
                mesh.colored_vertex(center, color);
                for point in &points {
                    mesh.colored_vertex(*point, color);
                }
                for i in 0..10 {
                    mesh.add_triangle(0, i + 1, (i + 1) % 10 + 1);
                }
                painter.add(mesh);
            }
            painter.add(Shape::closed_line(points, stroke));
        }
        Icon::Mic => {
            painter.rect_stroke(
                Rect::from_center_size(pos(0., -2.), Vec2::new(5., 8.5) * scale),
                8.,
                stroke,
                StrokeKind::Middle,
            );
            let arc = (0..=18)
                .map(|i| {
                    let a = i as f32 * std::f32::consts::PI / 18.;
                    pos(4.8 * a.cos(), 4.8 * a.sin() - 0.5)
                })
                .collect();
            painter.add(Shape::line(arc, stroke));
            line(&[(0., 4.3), (0., 6.6)]);
            line(&[(-2.4, 6.6), (2.4, 6.6)]);
        }
    }
}

fn click_area(ui: &mut egui::Ui, size: Vec2, label: &str) -> egui::Response {
    let (_, response) = ui.allocate_exact_size(size, Sense::click());
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), label)
    });
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Accessible Model Picker row with full AccessKit labeling, keyboard highlight, and favorite star.
#[allow(clippy::too_many_arguments)]
fn render_picker_model_row(
    ui: &mut egui::Ui,
    p: &Palette,
    glass: &GlassTokens,
    s: &LiveSessionSnapshot,
    pin: &PinnedModel,
    show_provider_prefix: bool,
    kb_focused: bool,
    scroll_into_view: bool,
    picked: &mut Option<(PinnedModel, Option<String>)>,
    toggle_pin: &mut Option<PinnedModel>,
) {
    let model = s.model_config(pin);
    let locality = model.effective_locality();
    let chosen = s.active_model.route == Some(pin.route)
        && s.active_model.model_id.as_ref() == Some(&pin.model_id)
        && s.active_model.base_url == pin.base_url;
    let pinned = s.pinned_models.contains(pin);
    let row_w = ui.available_width();
    let (row, _) = ui.allocate_exact_size(Vec2::new(row_w, 30.0), Sense::empty());
    if scroll_into_view {
        ui.scroll_to_rect(row, Some(Align::Center));
    }
    if !ui.is_rect_visible(row) {
        return;
    }
    let id = ui.make_persistent_id((
        "t3-model-row",
        show_provider_prefix,
        pin.route,
        &pin.model_id,
        &pin.base_url,
    ));
    let mut select = row;
    select.max.x -= 32.0;
    let base_name = friendly_name(&pin.model_id);
    let display_name = if show_provider_prefix {
        format!("{} · {base_name}", provider_pill_name(pin.route))
    } else {
        base_name.clone()
    };
    let loc_text = locality_label(locality);
    let item = ui
        .interact(select, id, Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    item.widget_info(|| {
        egui::WidgetInfo::labeled(
            egui::WidgetType::Button,
            ui.is_enabled(),
            format!(
                "Select {} ({}, {})",
                base_name,
                provider_name(pin.route),
                loc_text
            ),
        )
    });
    let star = ui
        .interact(
            Rect::from_min_max(select.right_top(), row.max),
            id.with("star"),
            Sense::click(),
        )
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    star.widget_info(|| {
        egui::WidgetInfo::labeled(
            egui::WidgetType::Button,
            ui.is_enabled(),
            if pinned {
                format!("Remove {base_name} from favorites")
            } else {
                format!("Pin {base_name} as favorite")
            },
        )
    });

    let painter = ui.painter();
    if chosen || kb_focused || item.hovered() || item.has_focus() {
        painter.rect(
            row,
            CornerRadius::same(8),
            if chosen {
                glass.row_selected
            } else {
                glass.row_hover
            },
            Stroke::new(
                if kb_focused || item.has_focus() {
                    1.5
                } else {
                    1.0
                },
                if chosen || kb_focused || item.has_focus() {
                    p.accent
                } else {
                    glass.border
                },
            ),
            StrokeKind::Inside,
        );
    }
    if chosen {
        icon(
            painter,
            Icon::Check,
            row.left_center() + Vec2::new(14.0, 0.0),
            0.95,
            p.accent,
        );
    }
    let loc_w = 50.0;
    let loc_rect = Rect::from_center_size(
        select.right_center() - Vec2::new(loc_w * 0.5 + 4.0, 0.0),
        Vec2::new(loc_w, 22.0),
    );
    painter.rect_filled(loc_rect, CornerRadius::same(10), glass.card_bg);
    painter.text(
        loc_rect.center(),
        Align2::CENTER_CENTER,
        loc_text,
        font_body(12.0),
        p.weak_text,
    );
    let name_x = row.left() + 28.0;
    let name_w = (loc_rect.left() - name_x - 8.0).max(40.0);
    fit_label(
        ui,
        Pos2::new(name_x, row.center().y),
        name_w,
        &display_name,
        if chosen {
            font_semibold(13.0)
        } else {
            font_body(13.0)
        },
        p.text,
    );

    if star.hovered() || star.has_focus() {
        painter.rect_stroke(
            star.rect.shrink(2.0),
            CornerRadius::same(6),
            Stroke::new(
                1.0,
                if star.has_focus() {
                    p.accent
                } else {
                    glass.border
                },
            ),
            StrokeKind::Inside,
        );
    }
    icon(
        painter,
        Icon::Star(pinned),
        star.rect.center(),
        0.9,
        if pinned { p.accent_text } else { p.weak_text },
    );

    let hover = format!(
        "{}\n{}",
        pin_chip_label(pin, locality),
        crate::session::destination(&model)
    );
    if star
        .on_hover_text(if pinned {
            "Remove favorite"
        } else {
            "Pin as favorite"
        })
        .clicked()
    {
        *toggle_pin = Some(pin.clone());
    } else if item.on_hover_text(hover).clicked() {
        let disclosed = (locality == ModelLocality::Cloud && !s.allows(&model))
            .then(|| crate::session::destination(&model));
        *picked = Some((pin.clone(), disclosed));
    }
}

/// Primary Strike Orange Mic button on the left of the Command Pill.
/// Uses `p.accent_ink` (`#0b0d11` obsidian on `#f97316` in Dark -> 6.41:1, white on `#c2410c` in
/// Light -> 5.22:1) to guarantee WCAG AA contrast for functional graphics across both themes.
fn paint_drop_mic_button(
    ui: &mut egui::Ui,
    p: &Palette,
    s: &LiveSessionSnapshot,
    aborted: bool,
    reduced_motion: bool,
) -> egui::Response {
    let label = if s.listening {
        "Stop listening (right-click for voice menu)"
    } else if s.voice_setup.is_ready() {
        "Start listening (right-click for voice menu)"
    } else {
        "Set up voice input"
    };
    let size = 36.0;
    let response = click_area(ui, Vec2::splat(size), label);
    let center = response.rect.center();
    let painter = ui.painter();
    let now = ui.ctx().input(|i| i.time);
    let vu = s.vu_level_rms.clamp(0.0, 1.0);

    let (body_fill, icon_ink, ring_col) = if aborted {
        (p.danger_fill, Color32::WHITE, p.error_text)
    } else {
        (p.accent, p.accent_ink, p.accent)
    };

    let body_r = 15.0;

    // Subtle offset shadow underneath the orb (Craft Floor: offset shadow, never zero-offset halo).
    painter.circle_filled(center + Vec2::new(0.0, 2.0), body_r, p.shadow_color);

    // Listening / busy ring indicator (respects Windows Reduce Motion).
    if s.listening {
        let outer_r = if reduced_motion {
            body_r + 3.0
        } else {
            let pulse = (0.5 + 0.5 * (now * 5.0).sin()) as f32;
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(24));
            body_r + 2.0 + vu * 3.5 + pulse * 1.2
        };
        painter.circle_stroke(center, outer_r, Stroke::new(1.5, ring_col));
    } else if s.busy && !reduced_motion {
        let pulse = (0.5 + 0.5 * (now * 3.8).cos()) as f32;
        painter.circle_stroke(
            center,
            body_r + 1.5 + pulse * 1.8,
            Stroke::new(1.2, ring_col),
        );
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(32));
    }

    // Crisp solid orb body + clean border.
    painter.circle_filled(center, body_r, body_fill);
    painter.circle_stroke(
        center,
        body_r,
        Stroke::new(
            1.0,
            if response.hovered() {
                p.text
            } else {
                p.border_strong
            },
        ),
    );

    // High-contrast keyboard focus ring (>= 4.5:1 against pill background).
    if response.has_focus() {
        painter.circle_stroke(center, body_r + 2.5, Stroke::new(2.0, p.text));
    }

    icon(painter, Icon::Mic, center, 0.95, icon_ink);
    response.on_hover_text(label)
}

/// 1-click T3-style Model Picker pill with glowing green signed-in dot and full readable name.
fn model_picker_pill(
    ui: &mut egui::Ui,
    p: &Palette,
    glass: &GlassTokens,
    s: &LiveSessionSnapshot,
    max_width: f32,
    open: bool,
) -> egui::Response {
    let text = composer_model(s);
    let (status_text, status_dot) = verification_label(s, p);
    let signed_in = s
        .active_model
        .route
        .is_some_and(|r| s.configured_routes.contains(&r) || s.active_model.is_verified());
    let dot_color = if signed_in && status_dot != p.error_text {
        p.ok_dot
    } else {
        status_dot
    };
    let font = font_semibold(12.5);
    let width = (measure_text_width(ui, &text, font.clone()) + 42.0)
        .ceil()
        .clamp(112.0, max_width.max(112.0));
    let r = click_area(ui, Vec2::new(width, 30.0), &text);
    let rect = r.rect;
    let fill = if open {
        glass.row_selected
    } else if r.hovered() {
        glass.row_hover
    } else {
        glass.card_bg
    };
    let border = if open || r.has_focus() {
        p.accent
    } else if r.hovered() {
        glass.border_strong
    } else {
        glass.border
    };
    ui.painter().rect(
        rect,
        CornerRadius::same(15),
        fill,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );

    let dot_center = rect.left_center() + Vec2::new(13.0, 0.0);
    ui.painter().circle_filled(dot_center, 3.6, dot_color);

    fit_label(
        ui,
        rect.left_center() + Vec2::new(23.0, 0.0),
        (width - 42.0).max(40.0),
        &text,
        font,
        p.text,
    );
    icon(
        ui.painter(),
        Icon::Chevron,
        rect.right_center() - Vec2::new(11.0, 0.0),
        0.9,
        p.text_secondary,
    );

    let hint = format!("{text}\n{status_text} · Click to switch model");
    r.on_hover_text(hint)
}

/// Clickable Mode Pill (`Guide` / `Drive` / `Dry-Run` / `Background`) on the Command Pill.
fn mode_pill_button(
    ui: &mut egui::Ui,
    p: &Palette,
    glass: &GlassTokens,
    mode: AgentMode,
    open: bool,
) -> egui::Response {
    let label = mode_short_label(mode);
    let font = font_semibold(12.5);
    let width = (measure_text_width(ui, label, font.clone()) + 30.0)
        .ceil()
        .max(62.0);
    let r = click_area(ui, Vec2::new(width, 30.0), label);
    let rect = r.rect;
    let accent_color = match mode {
        AgentMode::Drive => p.accent_text,
        AgentMode::Guide => p.sky_accent,
        AgentMode::Background => p.ok_dot,
        AgentMode::DryRun => p.text_secondary,
    };
    let fill = if open {
        glass.row_selected
    } else if r.hovered() {
        glass.row_hover
    } else {
        glass.card_bg
    };
    let border = if open || r.has_focus() {
        p.accent
    } else if mode == AgentMode::Drive {
        Color32::from_rgba_unmultiplied(p.accent.r(), p.accent.g(), p.accent.b(), 120)
    } else {
        glass.border
    };
    ui.painter().rect(
        rect,
        CornerRadius::same(15),
        fill,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    ui.painter().text(
        rect.left_center() + Vec2::new(11.0, 0.0),
        Align2::LEFT_CENTER,
        label,
        font,
        accent_color,
    );
    icon(
        ui.painter(),
        Icon::Chevron,
        rect.right_center() - Vec2::new(10.0, 0.0),
        0.85,
        p.text_secondary,
    );
    r.on_hover_text(format!("{label}: {}", mode_plain_description(mode)))
}

/// Accessible 32×32 icon button for History, Settings, Refresh, and Close actions.
fn icon_square_button(
    ui: &mut egui::Ui,
    p: &Palette,
    glass: &GlassTokens,
    glyph: Icon,
    active: bool,
    label: &str,
) -> egui::Response {
    let r = click_area(ui, Vec2::splat(32.0), label);
    let fill = if active {
        glass.row_selected
    } else if r.hovered() {
        glass.row_hover
    } else {
        Color32::TRANSPARENT
    };
    let border = if active || r.has_focus() {
        p.accent
    } else if r.hovered() {
        glass.border
    } else {
        Color32::TRANSPARENT
    };
    if fill != Color32::TRANSPARENT || border != Color32::TRANSPARENT {
        ui.painter().rect(
            r.rect,
            CornerRadius::same(8),
            fill,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
    }
    icon(
        ui.painter(),
        glyph,
        r.rect.center(),
        0.95,
        if active {
            p.accent_text
        } else if r.hovered() {
            p.text
        } else {
            p.text_secondary
        },
    );
    r.on_hover_text(label)
}

fn stop_pill_button(ui: &mut egui::Ui, p: &Palette, label: &str) -> egui::Response {
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .font(font_semibold(12.0))
                .color(Color32::WHITE),
        )
        .fill(p.danger_fill)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(13))
        .min_size(Vec2::new(62.0, 26.0)),
    )
}

/// Paints the diagonal Strike Orange shimmer bar via GPU mesh, falling back to a calm static
/// indicator bar when Windows Reduce Motion is active.
fn paint_thinking_shimmer_bar(
    painter: &egui::Painter,
    rect: Rect,
    time_sec: f64,
    p: &Palette,
    dark: bool,
    reduced_motion: bool,
) {
    if rect.width() <= 1.0 || rect.height() <= 1.0 {
        return;
    }
    let radius = (rect.height() * 0.5).min(6.0);
    let track = if dark { p.viewport } else { p.control };
    painter.rect_filled(rect, radius, track);

    let inner = rect.shrink(0.5);
    if inner.width() <= 1.0 || inner.height() <= 1.0 {
        return;
    }
    if reduced_motion {
        let bar_w = (inner.width() * 0.45).clamp(48.0, inner.width());
        let bar = Rect::from_min_size(inner.min, Vec2::new(bar_w, inner.height()));
        painter.rect_filled(bar, radius, p.accent);
        return;
    }
    let phase = if time_sec.is_finite() {
        (time_sec.rem_euclid(SHIMMER_PERIOD_SECS) / SHIMMER_PERIOD_SECS) as f32
    } else {
        0.0
    };
    let bw = (inner.width() * 0.40).clamp(36.0, 148.0);
    let shear = inner.height() * SHIMMER_TILT_DEG.to_radians().tan();
    let travel = inner.width() + bw + shear * 2.0;
    let cx = inner.min.x - bw * 0.5 - shear + travel * phase;
    let half_w = bw * 0.5;
    let half_s = shear * 0.5;
    let tl = Pos2::new(cx - half_w + half_s, inner.min.y);
    let tr = Pos2::new(cx + half_w + half_s, inner.min.y);
    let br = Pos2::new(cx + half_w - half_s, inner.max.y);
    let bl = Pos2::new(cx - half_w - half_s, inner.max.y);

    let stops: &[(f32, Color32)] = &[
        (0.00, Color32::TRANSPARENT),
        (
            0.25,
            Color32::from_rgba_unmultiplied(p.accent.r(), p.accent.g(), p.accent.b(), 190),
        ),
        (0.50, Color32::from_rgba_unmultiplied(0xFF, 0xF7, 0xED, 240)),
        (
            0.75,
            Color32::from_rgba_unmultiplied(p.accent.r(), p.accent.g(), p.accent.b(), 180),
        ),
        (1.00, Color32::TRANSPARENT),
    ];

    let clipped = painter.with_clip_rect(inner.intersect(painter.clip_rect()));
    let mut mesh = Mesh::default();
    for &(t, col) in stops {
        let top = Pos2::new(tl.x + (tr.x - tl.x) * t, tl.y);
        let bot = Pos2::new(bl.x + (br.x - bl.x) * t, bl.y);
        mesh.colored_vertex(top, col);
        mesh.colored_vertex(bot, col);
    }
    for col in 0..(stops.len() - 1) {
        let base = (col * 2) as u32;
        mesh.add_triangle(base, base + 1, base + 2);
        mesh.add_triangle(base + 1, base + 3, base + 2);
    }
    clipped.add(mesh);
}

/// Formats a compiled workflow action in imperative/future tense for pre-run previews
/// so compiled steps never read as already executed.
fn preview_workflow_command(cmd: &skystrike_core::ActionCommand) -> String {
    use skystrike_core::ActionCommand;
    match cmd {
        ActionCommand::Scroll { dy, .. } if *dy < 0 => "Scroll down".into(),
        ActionCommand::Scroll { dy, .. } if *dy > 0 => "Scroll up".into(),
        ActionCommand::Scroll { .. } => "Scroll".into(),
        ActionCommand::Click { x, y, .. } => format!("Click ({x}, {y})"),
        ActionCommand::DoubleClick { x, y } => format!("Double-click ({x}, {y})"),
        ActionCommand::RightClick { x, y } => format!("Right-click ({x}, {y})"),
        ActionCommand::Drag { x1, y1, x2, y2 } => format!("Drag ({x1}, {y1}) -> ({x2}, {y2})"),
        ActionCommand::ClickElement { id } => format!("Click item #{id}"),
        ActionCommand::TypeElement { id, text } => format!("Type \"{text}\" into #{id}"),
        ActionCommand::Move { x, y } => format!("Move cursor to ({x}, {y})"),
        ActionCommand::Type { text } => format!("Type \"{text}\""),
        ActionCommand::Press { combo } => format!("Press {combo}"),
        ActionCommand::InvokeElement { name } => format!("Click \"{name}\""),
        ActionCommand::FocusWindow { title } => format!("Focus \"{title}\""),
        ActionCommand::CloseWindow { title } => format!("Close \"{title}\""),
        ActionCommand::OpenUrl { url } => format!("Open {url}"),
        ActionCommand::LaunchApp { target } => format!("Open {target}"),
        ActionCommand::Wait { ms } => format!("Wait {ms} ms"),
        other => crate::session::humanize_command(other),
    }
}

/// Renders a fixed-width form label vertically centered to a 30px control row.
fn form_label(ui: &mut egui::Ui, text: &str, width: f32, color: Color32) {
    ui.allocate_ui_with_layout(
        Vec2::new(width, 30.0),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.set_min_size(Vec2::new(width, 30.0));
            ui.label(RichText::new(text).font(font_semibold(12.5)).color(color));
        },
    );
}

/// Renders an inline text label vertically centered inside an explicit row height.
fn centered_label_h(
    ui: &mut egui::Ui,
    height: f32,
    text: &str,
    font: egui::FontId,
    color: Color32,
) {
    let w = measure_text_width(ui, text, font.clone()).ceil() + 2.0;
    ui.allocate_ui_with_layout(
        Vec2::new(w, height),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.label(RichText::new(text).font(font).color(color));
        },
    );
}

/// Single-line input styled at exact 30px height with vertically centered text to match buttons.
fn singleline_input_30(
    ui: &mut egui::Ui,
    text: &mut String,
    hint: &str,
    width: f32,
) -> egui::Response {
    ui.add_sized(
        [width, 30.0],
        egui::TextEdit::singleline(text)
            .hint_text(hint)
            .vertical_align(Align::Center)
            .margin(Margin::symmetric(8, 5)),
    )
}

/// Password single-line input styled at exact 30px height with vertically centered text.
fn password_input_30(
    ui: &mut egui::Ui,
    text: &mut String,
    hint: &str,
    width: f32,
) -> egui::Response {
    ui.add_sized(
        [width, 30.0],
        egui::TextEdit::singleline(text)
            .password(true)
            .hint_text(hint)
            .vertical_align(Align::Center)
            .margin(Margin::symmetric(8, 5)),
    )
}

fn paint_mini_mic_waveform(
    ui: &mut egui::Ui,
    p: &Palette,
    vu_rms: f32,
    time_sec: f64,
    reduced_motion: bool,
) {
    let bars = 7usize;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(30.0, 14.0), Sense::hover());
    let level = vu_rms.clamp(0.0, 1.0);
    let step = rect.width() / bars as f32;
    for i in 0..bars {
        let dist = ((i as f32) - 3.0).abs() / 3.0;
        let env = 0.4 + 0.6 * (1.0 - dist * dist);
        let wave = if reduced_motion {
            0.0
        } else {
            (0.5 + 0.5 * (time_sec * 8.0 + i as f64 * 0.9).sin()) as f32
        };
        let h = (3.0 + (rect.height() - 3.0) * env * (level * 0.85 + 0.15 * wave))
            .clamp(3.0, rect.height());
        let cx = rect.left() + step * (i as f32 + 0.5);
        let bar = Rect::from_center_size(Pos2::new(cx, rect.center().y), Vec2::new(2.2, h));
        ui.painter()
            .rect_filled(bar, CornerRadius::same(1), p.accent);
    }
}

fn format_answer_display(raw: &str) -> String {
    let mut text = raw.trim();
    if let Some(rest) = text.strip_prefix("Model note (no action run):") {
        text = rest.trim_start();
    }
    let dry_run_note = if let Some(rest) = text.strip_prefix("Dry-Run preview (model note):") {
        text = rest.trim_start();
        true
    } else {
        false
    };
    let cleaned = text
        .replace("***", "")
        .replace("**", "")
        .replace("___", "")
        .replace("__", "")
        .replace('`', "");
    let cleaned = cleaned.trim();
    if dry_run_note {
        if cleaned.is_empty() {
            "Dry-Run preview".to_string()
        } else {
            format!("Dry-Run preview: {cleaned}")
        }
    } else {
        cleaned.to_string()
    }
}

fn format_bounded_history_summary(raw: &str, max_chars: usize) -> String {
    let collapsed = format_answer_display(raw)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let mut chars = collapsed.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{}…", head.trim_end())
    } else {
        head
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnSpeedKind {
    Instant,
    Live,
    Model,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TurnSpeedBadge {
    kind: TurnSpeedKind,
    label: String,
}

fn format_turn_latency_short(ms: f64) -> String {
    if !ms.is_finite() || ms < 1.0 {
        "<1 ms".into()
    } else if ms < 1000.0 {
        format!("{} ms", ms.round() as u64)
    } else {
        format!("{:.1} s", ms / 1000.0)
    }
}

fn turn_speed_badge(turn: &SessionTurnRecord) -> Option<TurnSpeedBadge> {
    let lat = &turn.latency;
    let is_instant = lat.fast_path
        || turn.path_summary == "Instant local command"
        || turn.path_summary == "Direct local command";
    if is_instant {
        let ms = if lat.e2e_ms > 0.0 {
            lat.e2e_ms
        } else {
            lat.wire_ms
        };
        return Some(TurnSpeedBadge {
            kind: TurnSpeedKind::Instant,
            label: format!("Instant · {}", format_turn_latency_short(ms)),
        });
    }
    let is_live = turn.path_summary.starts_with("Live · ");
    let ms = if lat.wire_ms > 0.0 {
        lat.wire_ms
    } else if lat.e2e_ms > 0.0 {
        lat.e2e_ms
    } else {
        0.0
    };
    if is_live {
        let label = if ms > 0.0 {
            format!("Live · {}", format_turn_latency_short(ms))
        } else {
            "Live".into()
        };
        return Some(TurnSpeedBadge {
            kind: TurnSpeedKind::Live,
            label,
        });
    }
    if ms > 0.0 {
        Some(TurnSpeedBadge {
            kind: TurnSpeedKind::Model,
            label: format!("Model · {}", format_turn_latency_short(ms)),
        })
    } else if turn.served_model.is_some() || turn.path_summary.contains(" / ") {
        Some(TurnSpeedBadge {
            kind: TurnSpeedKind::Model,
            label: "Model".into(),
        })
    } else {
        None
    }
}

fn render_turn_speed_badge(ui: &mut egui::Ui, p: &Palette, badge: &TurnSpeedBadge) {
    let dark = ui.visuals().dark_mode;
    let (bg, fg, border) = match badge.kind {
        TurnSpeedKind::Instant => (live_ok_pill_bg(p, dark), p.ok_dot, p.ok_dot),
        TurnSpeedKind::Live => (
            if dark { p.sky_soft } else { p.surface },
            p.sky_accent,
            p.sky_accent,
        ),
        TurnSpeedKind::Model => (p.control, p.text_secondary, p.border),
    };
    inline_tag_pill(ui, &badge.label, bg, fg, border);
}

fn format_turn_caption(turn: &SessionTurnRecord) -> String {
    if let Some((provider, id)) = turn.path_summary.split_once(" / ") {
        format!("{provider} · {}", friendly_name(id))
    } else if let Some(transport) = turn.path_summary.strip_prefix("Live · ") {
        transport.to_string()
    } else if !turn.path_summary.trim().is_empty() {
        turn.path_summary.clone()
    } else {
        turn.attribution_line.clone()
    }
}

fn format_task_queue_tooltip(queued_tasks: &[String]) -> String {
    let mut lines = Vec::with_capacity(queued_tasks.len() + 1);
    lines.push(format!("Queued tasks ({}, FIFO):", queued_tasks.len()));
    for (idx, item) in queued_tasks.iter().enumerate() {
        let cleaned = item.split_whitespace().collect::<Vec<_>>().join(" ");
        lines.push(format!("{}. {}", idx + 1, cleaned));
    }
    lines.join("\n")
}

fn render_task_queue_pill(
    ui: &mut egui::Ui,
    p: &Palette,
    glass: &GlassTokens,
    queued_tasks: &[String],
) -> (bool, Rect) {
    if queued_tasks.is_empty() {
        return (false, Rect::NOTHING);
    }
    let dark = ui.visuals().dark_mode;
    let count_label = format!("Queue · {}", queued_tasks.len());
    let preview = format_bounded_history_summary(&queued_tasks[0], 42);
    let tooltip = format_task_queue_tooltip(queued_tasks);
    let bg = if dark { glass.card_bg } else { p.surface };
    let border_color = p.accent;
    let mut cleared = false;
    let mut clear_rect = Rect::NOTHING;

    let pill_resp = ui
        .horizontal(|ui| {
            let max_w = ui.available_width();
            ui.set_max_width(max_w);
            egui::Frame::new()
                .fill(bg)
                .stroke(Stroke::new(1.0, border_color))
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::symmetric(10, 4))
                .show(ui, |ui| {
                    ui.set_max_width((max_w - 22.0).max(80.0));
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let (dot_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                        ui.painter().circle_filled(dot_rect.center(), 3.2, p.accent);
                        ui.label(
                            RichText::new(&count_label)
                                .font(font_semibold(12.0))
                                .color(p.accent_text),
                        );
                        let clear_reserve = 34.0;
                        if !preview.is_empty() && ui.available_width() > clear_reserve + 28.0 {
                            ui.label(RichText::new("·").font(font_body(12.0)).color(p.weak_text));
                            let preview_max_w = (ui.available_width() - clear_reserve).max(16.0);
                            ui.scope(|ui| {
                                ui.set_max_width(preview_max_w);
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&preview)
                                            .font(font_body(12.0))
                                            .color(p.text_secondary),
                                    )
                                    .truncate(),
                                );
                            });
                        }
                        let clear_btn = click_area(ui, Vec2::splat(28.0), "Clear queued tasks");
                        clear_rect = clear_btn.rect;
                        let clear_fill = if clear_btn.hovered() {
                            glass.row_hover
                        } else {
                            p.control
                        };
                        let clear_stroke = if clear_btn.has_focus() {
                            p.accent
                        } else {
                            p.border
                        };
                        ui.painter().rect(
                            clear_btn.rect,
                            CornerRadius::same(8),
                            clear_fill,
                            Stroke::new(1.0, clear_stroke),
                            StrokeKind::Inside,
                        );
                        icon(
                            ui.painter(),
                            Icon::Close,
                            clear_btn.rect.center(),
                            0.85,
                            if clear_btn.hovered() {
                                p.text
                            } else {
                                p.text_secondary
                            },
                        );
                        if clear_btn
                            .on_hover_text("Clear queued tasks & stop")
                            .clicked()
                        {
                            cleared = true;
                        }
                    });
                })
                .response
        })
        .inner;
    ui.interact(
        pill_resp.rect,
        ui.id().with("task-queue-pill"),
        Sense::hover(),
    )
    .on_hover_text(tooltip);
    (cleared, clear_rect)
}

fn desired_buddy_state(snap: &LiveSessionSnapshot, aborted: bool) -> (BuddyMode, Option<String>) {
    if aborted {
        (BuddyMode::Paused, Some("Stopped".into()))
    } else if snap.pending_confirmation.is_some() {
        (BuddyMode::Paused, Some("Press F8 to confirm".into()))
    } else if snap.listening {
        (
            BuddyMode::Listening {
                mic_level: snap.vu_level_rms.clamp(0.0, 1.0),
            },
            Some("Listening...".into()),
        )
    } else if snap.busy {
        (
            BuddyMode::Thinking,
            snap.thinking_summary
                .clone()
                .or_else(|| Some("Thinking...".into())),
        )
    } else if snap.speaking {
        (BuddyMode::Done, Some("Speaking...".into()))
    } else {
        (BuddyMode::Idle, Some("SkyStrike".into()))
    }
}

fn buddy_modes_close(a: BuddyMode, b: BuddyMode) -> bool {
    match (a, b) {
        (BuddyMode::Listening { mic_level: l1 }, BuddyMode::Listening { mic_level: l2 }) => {
            (l1 - l2).abs() < 0.04
        }
        _ => a == b,
    }
}

fn annotation_focus_point(ann: &OverlayAnnotation) -> Option<(f32, f32)> {
    match &ann.shape {
        OverlayShape::Arrow { to_x, to_y, .. } => Some((*to_x, *to_y)),
        OverlayShape::Circle { cx, cy, .. } | OverlayShape::Ellipse { cx, cy, .. } => {
            Some((*cx, *cy))
        }
        OverlayShape::Box {
            x,
            y,
            width,
            height,
        } => Some((x + width * 0.5, y + height * 0.5)),
        OverlayShape::Step { x, y, .. } => Some((*x, *y)),
    }
}

fn effort_label(level: ReasoningEffort) -> &'static str {
    match level {
        ReasoningEffort::Low => "Low",
        ReasoningEffort::Medium => "Medium",
        ReasoningEffort::High => "High",
    }
}

fn composer_model(s: &LiveSessionSnapshot) -> String {
    let model = &s.active_model;
    let (Some(route), Some(id)) = (model.route, model.model_id.as_deref()) else {
        return "Instant Commands".into();
    };
    format!("{} · {}", provider_pill_name(route), friendly_name(id))
}

fn model_pin(route: ProviderRoute, id: &str, s: &LiveSessionSnapshot) -> PinnedModel {
    let base_url = s.catalog_base(route);
    PinnedModel {
        route,
        model_id: id.into(),
        base_url,
    }
}

fn now_epoch_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn format_verification_age(verified_at_epoch_s: u64, now_epoch_s: u64) -> Option<String> {
    if verified_at_epoch_s == 0 {
        return None;
    }
    let elapsed = now_epoch_s.saturating_sub(verified_at_epoch_s);
    if elapsed < 45 {
        Some("just now".into())
    } else if elapsed < 3600 {
        Some(format!("{}m ago", (elapsed / 60).max(1)))
    } else if elapsed < 86_400 {
        Some(format!("{}h ago", elapsed / 3600))
    } else {
        Some(format!("{}d ago", elapsed / 86_400))
    }
}

/// Progressive status strings ordered from richest to most compact so long exact model IDs stay
/// readable by dropping verification age first, then latency, then status text.
#[derive(Debug, Clone, PartialEq, Eq)]
struct VerificationTiers {
    full: String,
    without_age: Option<String>,
    compact: Option<String>,
}

impl VerificationTiers {
    fn single(label: impl Into<String>) -> Self {
        Self {
            full: label.into(),
            without_age: None,
            compact: None,
        }
    }

    #[cfg(test)]
    fn candidates(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.full.as_str())
            .chain(self.without_age.as_deref())
            .chain(self.compact.as_deref())
    }
}

fn verification_tiers(s: &LiveSessionSnapshot, p: &Palette) -> (VerificationTiers, Color32) {
    if s.active_model.route.is_none() {
        return (VerificationTiers::single("On this PC"), p.weak_text);
    }
    match &s.selection().verification {
        Verification::Verified {
            latency_ms,
            verified_at_epoch_s,
        } if s.active_model.is_verified() => {
            let without_age = format!("Verified · {latency_ms} ms");
            let full = match format_verification_age(*verified_at_epoch_s, now_epoch_secs()) {
                Some(age) => format!("{without_age} · {age}"),
                None => without_age.clone(),
            };
            (
                VerificationTiers {
                    full,
                    without_age: Some(without_age),
                    compact: Some("Verified".into()),
                },
                p.ok_dot,
            )
        }
        Verification::ConnectedUnverifiedModel { .. } => (
            VerificationTiers::single("Connected · model unverified"),
            p.warn_text,
        ),
        Verification::ConfiguredUntested => (
            VerificationTiers {
                full: "Configured · Not tested".into(),
                without_age: Some("Not tested".into()),
                compact: None,
            },
            p.warn_text,
        ),
        Verification::Testing => (VerificationTiers::single("Testing…"), p.sky_accent),
        Verification::AuthFailed(message) if message == "Enter an API key" => {
            (VerificationTiers::single("Add a key"), p.warn_text)
        }
        Verification::AuthFailed(_)
            if s.active_model
                .route
                .is_some_and(ProviderRoute::is_subscription) =>
        {
            (VerificationTiers::single("Sign in"), p.warn_text)
        }
        Verification::AuthFailed(_) => (VerificationTiers::single("Key rejected"), p.error_text),
        Verification::ModelUnavailable(_) => {
            (VerificationTiers::single("Model unavailable"), p.error_text)
        }
        Verification::Offline(_) => (VerificationTiers::single("Offline"), p.error_text),
        _ => (VerificationTiers::single("Needs setup"), p.warn_text),
    }
}

fn verification_label(s: &LiveSessionSnapshot, p: &Palette) -> (String, Color32) {
    let (tiers, col) = verification_tiers(s, p);
    (tiers.full, col)
}

fn locality_label(locality: ModelLocality) -> &'static str {
    match locality {
        ModelLocality::Local => "Local",
        ModelLocality::Unknown => "Unknown",
        ModelLocality::Cloud => "Cloud",
    }
}

fn pin_chip_label(pin: &PinnedModel, locality: ModelLocality) -> String {
    let locality = locality_label(locality);
    format!(
        "{} · {} ({locality})",
        provider_name(pin.route),
        pin.model_id
    )
}

fn visible_overlay_annotations(snap: &LiveSessionSnapshot) -> &[crate::overlay::OverlayAnnotation] {
    if !snap.busy || snap.pending_confirmation.is_some() {
        &snap.pending_annotations
    } else {
        &[]
    }
}

fn visible_overlay_badges(snap: &LiveSessionSnapshot) -> &[skystrike_core::numbers::NumberBadge] {
    if snap.show_numbers && !snap.busy {
        &snap.numbers.badges
    } else {
        &[]
    }
}

fn review_glyphs_complete(
    ui: &egui::Ui,
    font: &egui::FontId,
    galley: &egui::Galley,
    typing: bool,
) -> bool {
    // egui's has_glyphs can reject ordinary letters when the primary face
    // also supplies the replacement glyph. Check each character's own advance.
    let text = galley.text();
    if galley.elided || !ui.fonts_mut(|fonts| text.chars().all(|c| fonts.glyph_width(font, c) > 0.))
    {
        return false;
    }
    if !typing {
        return true;
    }
    // Shaping may combine, hide or reorder characters. Require visible ink
    // for each non-space and a real advance for every space, across all rows.
    let mut expected = text.chars();
    galley.rows.iter().flat_map(|row| &row.glyphs).all(|glyph| {
        expected.next() == Some(glyph.chr)
            && glyph.advance_width > 0.
            && (glyph.chr == ' ' || !glyph.uv_rect.is_nothing())
    }) && expected.next().is_none()
}

fn banner_visible(ui: &egui::Ui, rect: Rect, overlay: &OverlaySession) -> bool {
    if !ui.is_visible() || ui.input(|i| i.viewport().visible() == Some(false)) {
        return false;
    }
    #[cfg(not(windows))]
    let _ = (rect, overlay);
    // A background HWND can still paint while covered by the foreground
    // target. Check the banner itself when the native viewport has a position.
    #[cfg(windows)]
    if let Some(inner) = ui.input(|i| i.viewport().inner_rect) {
        use windows::Win32::{
            Foundation::POINT,
            UI::WindowsAndMessaging::{GetWindowThreadProcessId, WindowFromPoint},
        };
        let screen = rect.translate(inner.min.to_vec2()) * ui.ctx().pixels_per_point();
        let r = screen.shrink(1.);
        let window_at = |point: Pos2| unsafe {
            WindowFromPoint(POINT {
                x: point.x.round() as i32,
                y: point.y.round() as i32,
            })
        };
        let hwnd = window_at(r.center());
        let mut pid = 0;
        if unsafe { GetWindowThreadProcessId(hwnd, Some(&mut pid)) } == 0
            || pid != std::process::id()
            || [
                r.left_top(),
                r.right_top(),
                r.left_bottom(),
                r.right_bottom(),
            ]
            .into_iter()
            .any(|p| window_at(p) != hwnd)
        {
            return false;
        }
        return overlay.banner_unobscured(
            hwnd,
            crate::overlay::HitRect {
                left: screen.left().floor() as i32,
                top: screen.top().floor() as i32,
                right: screen.right().ceil() as i32,
                bottom: screen.bottom().ceil() as i32,
            },
        );
    }
    true
}

fn hud_confirmation_prompt(snap: &LiveSessionSnapshot) -> String {
    let target = overlay_confirmation_context(snap).unwrap_or_default();
    format!("Confirm {target} · Press physical F8 to run once, or Esc to cancel")
}

fn overlay_confirmation_context(snap: &LiveSessionSnapshot) -> Option<String> {
    let confirmation = snap.pending_confirmation.as_ref()?;
    if confirmation.is_typing {
        // Payload, target and application are already quoted for review.
        let target = &confirmation.target_summary;
        return Some(match &confirmation.application {
            Some(app) => format!("{app} · {target}"),
            None => target.clone(),
        });
    }
    let target = confirmation
        .target_summary
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    match confirmation
        .application
        .as_deref()
        .map(str::trim)
        .filter(|w| !w.is_empty())
    {
        Some(app)
            if !target
                .to_ascii_lowercase()
                .contains(&app.to_ascii_lowercase()) =>
        {
            Some(format!("{app} · {target}"))
        }
        _ => Some(target),
    }
}

fn format_uipi_diagnostic_line(status: &UipiCheckResult, has_tracked_target: bool) -> String {
    if status.target_rid == 0 || !has_tracked_target {
        if status.caller_rid != 0 {
            format!(
                "Caller RID 0x{:04X}  ·  Target: No target tested  ·  Drift Guard <= {:.1}%",
                status.caller_rid,
                MAX_CHANGED_FRACTION * 100.0
            )
        } else {
            format!(
                "Target: No target tested  ·  Drift Guard <= {:.1}%",
                MAX_CHANGED_FRACTION * 100.0
            )
        }
    } else {
        format!(
            "Caller RID 0x{:04X}  ·  Target RID 0x{:04X}  ·  UIPI Allowed: {}  ·  Drift Guard <= {:.1}%",
            status.caller_rid,
            status.target_rid,
            status.allowed,
            MAX_CHANGED_FRACTION * 100.0
        )
    }
}

fn measure_text_width(ui: &egui::Ui, text: &str, font: egui::FontId) -> f32 {
    ui.painter()
        .layout_no_wrap(text.to_owned(), font, Color32::WHITE)
        .size()
        .x
}

#[cfg(test)]
fn select_fitting_status<'a>(
    ui: &egui::Ui,
    available_width: f32,
    tiers: &'a VerificationTiers,
    font: egui::FontId,
) -> Option<&'a str> {
    if available_width <= 0.0 {
        return None;
    }
    tiers
        .candidates()
        .find(|candidate| measure_text_width(ui, candidate, font.clone()) <= available_width)
}

fn fit_label(ui: &egui::Ui, pos: Pos2, width: f32, text: &str, font: egui::FontId, col: Color32) {
    let mut job = egui::text::LayoutJob::simple_singleline(text.into(), font, col);
    job.wrap.max_width = width.max(12.);
    job.wrap.max_rows = 1;
    job.wrap.break_anywhere = true;
    let galley = ui.painter().layout_job(job);
    ui.painter()
        .galley(pos - Vec2::new(0., galley.size().y * 0.5), galley, col);
}

fn friendly_destination_label(dest: &str) -> String {
    let trimmed = dest.trim();
    if let Some((route_id, rest)) = trimmed.split_once(" · ") {
        let name = ProviderRoute::ALL
            .iter()
            .find(|r| r.id() == route_id)
            .map(|r| provider_name(*r))
            .unwrap_or(route_id);
        if rest.starts_with("stdio://") {
            return format!("{name} (local CLI account)");
        }
        return format!("{name} · {rest}");
    }
    trimmed.to_string()
}

fn studio_card<R>(
    ui: &mut egui::Ui,
    p: &Palette,
    title: &str,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) {
    let full_w = ui.available_width();
    egui::Frame::new()
        .fill(p.panel)
        .stroke(Stroke::new(1.0, p.border))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(14, 9))
        .show(ui, |ui| {
            ui.set_width((full_w - 30.0).max(160.0));
            ui.label(RichText::new(title).font(font_semibold(15.0)).color(p.text));
            ui.add_space(4.0);
            add_contents(ui);
        });
}

fn primary_button_widget<'a>(p: &Palette, label: &str) -> egui::Button<'a> {
    egui::Button::new(
        RichText::new(label)
            .font(font_semibold(13.0))
            .color(p.accent_ink),
    )
    .fill(p.accent)
    .stroke(Stroke::NONE)
    .corner_radius(CornerRadius::same(8))
    .min_size(Vec2::new(68.0, 30.0))
}

fn primary_button(ui: &mut egui::Ui, p: &Palette, label: &str) -> egui::Response {
    ui.add(primary_button_widget(p, label))
}

fn primary_button_compact(ui: &mut egui::Ui, p: &Palette, label: &str) -> egui::Response {
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .font(font_semibold(12.5))
                .color(p.accent_ink),
        )
        .fill(p.accent)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(14))
        .min_size(Vec2::new(50.0, 30.0)),
    )
}

/// Primary action button with WCAG AA-compliant disabled colors (never alpha-muddied orange).
fn primary_button_enabled(
    ui: &mut egui::Ui,
    p: &Palette,
    label: &str,
    enabled: bool,
) -> egui::Response {
    if enabled {
        primary_button(ui, p, label)
    } else {
        ui.scope(|ui| {
            ui.visuals_mut().disabled_alpha = 1.0;
            ui.add_enabled(
                false,
                egui::Button::new(
                    RichText::new(label)
                        .font(font_semibold(13.0))
                        .color(p.disabled_fg),
                )
                .fill(p.disabled_bg)
                .stroke(Stroke::new(1.0, p.disabled_border))
                .corner_radius(CornerRadius::same(8))
                .min_size(Vec2::new(68.0, 30.0)),
            )
        })
        .inner
    }
}

/// Unified Strike Orange active pill button across Workspace and Settings.
fn quiet_pill_button(ui: &mut egui::Ui, p: &Palette, label: &str, active: bool) -> egui::Response {
    let fill = if active { p.accent_soft } else { p.surface };
    let border = if active { p.accent } else { p.border };
    let text_col = if active {
        p.accent_text
    } else {
        p.text_secondary
    };
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .font(font_semibold(12.5))
                .color(text_col),
        )
        .fill(fill)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(15))
        .min_size(Vec2::new(0.0, 30.0)),
    )
}

/// Quiet pill button with WCAG AA-compliant disabled styling.
fn quiet_pill_button_enabled(
    ui: &mut egui::Ui,
    p: &Palette,
    label: &str,
    active: bool,
    enabled: bool,
) -> egui::Response {
    if enabled {
        quiet_pill_button(ui, p, label, active)
    } else {
        ui.scope(|ui| {
            ui.visuals_mut().disabled_alpha = 1.0;
            ui.add_enabled(
                false,
                egui::Button::new(
                    RichText::new(label)
                        .font(font_semibold(12.5))
                        .color(p.disabled_fg),
                )
                .fill(p.disabled_bg)
                .stroke(Stroke::new(1.0, p.disabled_border))
                .corner_radius(CornerRadius::same(15))
                .min_size(Vec2::new(0.0, 30.0)),
            )
        })
        .inner
    }
}

/// Paints a crisp 20×20 vector thumbnail preview of each selectable companion cursor silhouette.
fn paint_cursor_style_thumbnail(
    painter: &egui::Painter,
    center: Pos2,
    style: CursorStyle,
    fill: Color32,
    rim: Color32,
) {
    let s = 0.56_f32;
    let pt = |x: f32, y: f32| center + Vec2::new((x - 18.0) * s, (y - 18.0) * s);
    let outline = Stroke::new(1.2, rim);
    let poly = |pts: &[(f32, f32)]| {
        let vertices: Vec<Pos2> = pts.iter().map(|&(x, y)| pt(x, y)).collect();
        painter.add(Shape::convex_polygon(vertices, fill, outline));
    };
    match style {
        CursorStyle::OgDrop => {
            painter.circle_filled(pt(18.5, 18.5), 6.2, fill);
            poly(&[(4.0, 4.0), (19.0, 12.0), (12.0, 19.0)]);
            painter.circle_stroke(pt(18.5, 18.5), 6.2, outline);
        }
        CursorStyle::BadgePin => {
            poly(&[(4.0, 4.0), (16.0, 11.0), (11.0, 16.0)]);
            painter.circle_filled(pt(19.0, 19.0), 6.2, fill);
            painter.circle_stroke(pt(19.0, 19.0), 6.2, outline);
        }
        CursorStyle::ShieldCrest => {
            poly(&[
                (4.0, 4.0),
                (23.0, 7.0),
                (29.0, 16.0),
                (26.5, 26.5),
                (16.0, 29.0),
                (7.0, 23.0),
            ]);
        }
        CursorStyle::AeroGem => {
            poly(&[
                (4.0, 4.0),
                (21.0, 6.0),
                (30.0, 15.5),
                (27.0, 27.0),
                (15.5, 30.0),
                (6.0, 21.0),
            ]);
            painter.line_segment([pt(4.0, 4.0), pt(14.0, 14.0)], Stroke::new(1.0, rim));
        }
        CursorStyle::OrbitalBadge => {
            poly(&[(4.0, 4.0), (19.0, 8.0), (8.0, 19.0)]);
            let sq = Rect::from_center_size(pt(19.0, 19.0), Vec2::splat(11.5));
            painter.rect(sq, CornerRadius::same(4), fill, outline, StrokeKind::Middle);
            let arc: Vec<Pos2> = (0..=10)
                .map(|i| {
                    let a = (-24.0 + 138.0 * (i as f32 / 10.0)).to_radians();
                    pt(18.5 + 14.5 * a.cos(), 18.5 + 14.5 * a.sin())
                })
                .collect();
            painter.add(Shape::line(arc, Stroke::new(1.2, fill)));
        }
        CursorStyle::CometCore => {
            poly(&[(4.0, 4.0), (24.0, 9.5), (31.0, 31.0), (9.5, 24.0)]);
            painter.circle_stroke(pt(18.0, 18.0), 3.6, Stroke::new(1.0, rim));
        }
    }
}

/// Selectable Cursor Style card chip showing a live vector silhouette thumbnail beside the name.
fn cursor_style_preview_chip(
    ui: &mut egui::Ui,
    p: &Palette,
    style: CursorStyle,
    active: bool,
) -> egui::Response {
    let label = style.label();
    let font = font_semibold(12.5);
    let text_w = measure_text_width(ui, label, font.clone()).ceil();
    let total_w = (text_w + 42.0).max(116.0);
    let r = click_area(ui, Vec2::new(total_w, 34.0), label);
    let fill = if active {
        p.accent_soft
    } else if r.hovered() {
        p.control_hover
    } else {
        p.surface
    };
    let border = if active || r.has_focus() {
        p.accent
    } else {
        p.border
    };
    ui.painter().rect(
        r.rect,
        CornerRadius::same(10),
        fill,
        Stroke::new(if active { 1.4 } else { 1.0 }, border),
        StrokeKind::Inside,
    );
    let icon_center = r.rect.left_center() + Vec2::new(17.0, 0.0);
    paint_cursor_style_thumbnail(
        ui.painter(),
        icon_center,
        style,
        p.accent,
        if ui.visuals().dark_mode {
            p.text
        } else {
            p.surface
        },
    );
    ui.painter().text(
        r.rect.left_center() + Vec2::new(32.0, 0.0),
        Align2::LEFT_CENTER,
        label,
        font,
        if active { p.accent_text } else { p.text },
    );
    r
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveMicInfo<'a> {
    device_name: &'a str,
    source_badge: &'static str,
    is_windows_default: bool,
    available: bool,
}

fn active_microphone_info<'a>(
    selected_id: Option<&str>,
    endpoints: &'a [AudioEndpointInfo],
) -> ActiveMicInfo<'a> {
    match selected_id {
        None => {
            if let Some(ep) = endpoints.iter().find(|ep| ep.is_capture && ep.is_default) {
                ActiveMicInfo {
                    device_name: ep.name.as_str(),
                    source_badge: "Windows Default",
                    is_windows_default: true,
                    available: true,
                }
            } else {
                ActiveMicInfo {
                    device_name: "System default microphone",
                    source_badge: "Windows Default",
                    is_windows_default: true,
                    available: true,
                }
            }
        }
        Some(id) => {
            if let Some(ep) = endpoints.iter().find(|ep| ep.id == id) {
                ActiveMicInfo {
                    device_name: ep.name.as_str(),
                    source_badge: "Explicit device",
                    is_windows_default: false,
                    available: true,
                }
            } else {
                ActiveMicInfo {
                    device_name: "Device unavailable",
                    source_badge: "Unavailable",
                    is_windows_default: false,
                    available: false,
                }
            }
        }
    }
}

fn mic_signal_meter_fraction(vu_level_rms: f32, vu_dbfs: f32) -> f32 {
    let linear = if vu_level_rms.is_finite() {
        vu_level_rms.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let log_level = if vu_dbfs.is_finite() && vu_dbfs > -90.0 {
        ((vu_dbfs + 60.0) / 60.0).clamp(0.0, 1.0)
    } else {
        0.0
    };
    linear.max(log_level)
}

fn format_mic_dbfs(vu_dbfs: f32) -> String {
    let clamped = if vu_dbfs.is_finite() {
        vu_dbfs.clamp(-96.0, 0.0)
    } else {
        -96.0
    };
    format!("{clamped:.1} dBFS")
}

fn live_ok_pill_bg(p: &Palette, dark: bool) -> Color32 {
    if dark {
        Color32::from_rgba_unmultiplied(0xF9, 0x73, 0x16, 20)
    } else {
        p.surface
    }
}

fn compact_pill_button(
    ui: &mut egui::Ui,
    p: &Palette,
    label: &str,
    active: bool,
) -> egui::Response {
    let fill = if active { p.accent_soft } else { p.surface };
    let border = if active { p.accent } else { p.border };
    let text_col = if active {
        p.accent_text
    } else {
        p.text_secondary
    };
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .font(font_semibold(12.0))
                .color(text_col),
        )
        .fill(fill)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(13))
        .min_size(Vec2::new(0.0, 28.0)),
    )
}

fn compact_pill_button_enabled(
    ui: &mut egui::Ui,
    p: &Palette,
    label: &str,
    active: bool,
    enabled: bool,
) -> egui::Response {
    if enabled {
        compact_pill_button(ui, p, label, active)
    } else {
        ui.scope(|ui| {
            ui.visuals_mut().disabled_alpha = 1.0;
            ui.add_enabled(
                false,
                egui::Button::new(
                    RichText::new(label)
                        .font(font_semibold(12.0))
                        .color(p.disabled_fg),
                )
                .fill(p.disabled_bg)
                .stroke(Stroke::new(1.0, p.disabled_border))
                .corner_radius(CornerRadius::same(13))
                .min_size(Vec2::new(0.0, 28.0)),
            )
        })
        .inner
    }
}

fn compact_dot_pill(
    ui: &mut egui::Ui,
    text: &str,
    dot_color: Color32,
    bg: Color32,
    fg: Color32,
    border: Color32,
) {
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(7.0), Sense::hover());
                ui.painter()
                    .circle_filled(dot_rect.center(), 3.2, dot_color);
                ui.label(RichText::new(text).font(font_semibold(12.0)).color(fg));
            });
        });
}

fn inline_tag_pill(ui: &mut egui::Ui, text: &str, bg: Color32, fg: Color32, border: Color32) {
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.label(RichText::new(text).font(font_semibold(12.0)).color(fg));
        });
}

fn paint_vu_level_bar(
    ui: &mut egui::Ui,
    p: &Palette,
    width: f32,
    level: f32,
    dbfs: f32,
    speech_active: bool,
    listening: bool,
) {
    let w = width.max(48.0);
    let (rect, response) = ui.allocate_exact_size(Vec2::new(w, 10.0), Sense::hover());
    let painter = ui.painter();
    painter.rect(
        rect,
        CornerRadius::same(5),
        p.control,
        Stroke::new(1.0, p.border),
        StrokeKind::Inside,
    );

    let inner = rect.shrink(1.5);
    if inner.width() > 2.0 && inner.height() > 1.0 {
        for frac in [0.5_f32, 0.85_f32] {
            let x = inner.left() + inner.width() * frac;
            painter.line_segment(
                [Pos2::new(x, inner.top()), Pos2::new(x, inner.bottom())],
                Stroke::new(
                    1.0,
                    Color32::from_rgba_unmultiplied(p.border.r(), p.border.g(), p.border.b(), 150),
                ),
            );
        }

        let clamped = level.clamp(0.0, 1.0);
        if clamped > 0.005 {
            let fill_color = if dbfs.is_finite() && dbfs > -3.0 {
                p.error_text
            } else if speech_active {
                p.ok_dot
            } else if listening {
                p.sky_accent
            } else {
                p.weak_text
            };
            let fill_w = (inner.width() * clamped).clamp(4.0, inner.width());
            let fill_rect = Rect::from_min_size(inner.min, Vec2::new(fill_w, inner.height()));
            painter.rect_filled(fill_rect, CornerRadius::same(4), fill_color);
        }
    }

    if listening {
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(33));
    }
    response.on_hover_text("Live microphone level (turns green when speech is detected)");
}

fn status_pill(
    ui: &mut egui::Ui,
    text: &str,
    dot_color: Color32,
    bg: Color32,
    fg: Color32,
    border: Color32,
) {
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(16))
        .inner_margin(Margin::symmetric(10, 4))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                ui.painter()
                    .circle_filled(dot_rect.center(), 3.5, dot_color);
                ui.label(RichText::new(text).font(font_semibold(12.0)).color(fg));
            });
        });
}

#[cfg(test)]
#[path = "e2e_smoke.rs"]
mod e2e_smoke;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_icon_matches_exact_128x128_rgba_bytes() {
        let icon = window_icon().expect("embedded SkyStrike-128.rgba");
        assert_eq!(icon.width, 128);
        assert_eq!(icon.height, 128);
        assert_eq!(icon.rgba.len(), 65_536);
    }

    #[test]
    fn headless_studio_views_render_cleanly_in_dark_and_light() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let mut frame = eframe::Frame::_new_kittest();
        let mut app = SkyStrikeApp::new(HudLaunchConfig::default());

        for theme in [ThemeChoice::Dark, ThemeChoice::Light] {
            app.set_theme(theme);
            for &view in StudioView::ALL {
                app.set_view(view);
                let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
                    assert!(crate::theme::active_fonts_ready(ui));
                    eframe::App::ui(&mut app, ui, &mut frame);
                });
                out.textures_delta.clear();
            }
        }
        assert!(!app.safety_decisions.is_empty());
        assert!(!app.workflow_output.is_empty());
    }

    #[test]
    fn workspace_is_single_screen_voice_companion_without_engineering_sidebar() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let mut frame = eframe::Frame::_new_kittest();
        let mut app = SkyStrikeApp::new(HudLaunchConfig::default());
        assert_eq!(app.active_view(), StudioView::Workspace);
        assert!(!app.active_view().is_settings());

        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            eframe::App::ui(&mut app, ui, &mut frame);
        });
        out.textures_delta.clear();
        assert!(app.instant_preview.contains("Scrolled down"));
    }

    #[test]
    fn settings_use_model_button_emits_trimmed_commands_and_clears_field() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let mut frame = eframe::Frame::_new_kittest();
        let mut app = SkyStrikeApp::new(HudLaunchConfig {
            initial_view: Some(StudioView::Providers),
            ..Default::default()
        });
        let mut commands = app.session.capture_headless_commands();
        app.key_route = Some(ProviderRoute::OpenAi);
        app.custom_id = "  custom-model-123  ".into();
        let expected = model_pin(
            ProviderRoute::OpenAi,
            "custom-model-123",
            &app.session.snapshot(),
        );
        let mut render = |events| {
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1100., 840.))),
                    events,
                    ..Default::default()
                },
                |ui| eframe::App::ui(&mut app, ui, &mut frame),
            );
            output.textures_delta.clear();
            output
        };
        for _ in 0..2 {
            let _ = render(vec![]);
        }
        let pos = render(vec![])
            .shapes
            .iter()
            .find_map(|shape| {
                let egui::Shape::Text(text) = &shape.shape else {
                    return None;
                };
                (text.galley.text() == "Use model").then(|| text.pos + text.galley.size() * 0.5)
            })
            .expect("Settings Use model button");
        for pressed in [true, false] {
            let _ = render(vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                },
            ]);
        }
        assert!(
            matches!(commands.try_recv(), Ok(LiveSessionCommand::AddCustomModel(pin)) if pin == expected)
        );
        assert!(
            matches!(commands.try_recv(), Ok(LiveSessionCommand::PickModel { pin, disclosed_destination: None }) if pin == expected)
        );
        assert!(app.custom_id.is_empty());
    }

    #[test]
    fn compact_picker_switches_model_in_one_click_and_returns_focus() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let mut frame = eframe::Frame::_new_kittest();
        let mut app = SkyStrikeApp::new(HudLaunchConfig {
            capture_out: Some("layout-test.png".into()),
            ..Default::default()
        });
        app.capture_out = None;
        let mut commands = app.session.capture_headless_commands();
        let mut render = |app: &mut SkyStrikeApp, events| {
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(760., 300.))),
                    events,
                    ..Default::default()
                },
                |ui| eframe::App::ui(app, ui, &mut frame),
            );
            output.textures_delta.clear();
            assert!(!output.shapes.is_empty());
            output
        };
        for _ in 0..3 {
            let _ = render(&mut app, vec![]);
        }
        let mut click = |app: &mut SkyStrikeApp, pos| {
            for pressed in [true, false] {
                let _ = render(
                    app,
                    vec![
                        egui::Event::PointerMoved(pos),
                        egui::Event::PointerButton {
                            pos,
                            button: egui::PointerButton::Primary,
                            pressed,
                            modifiers: Modifiers::NONE,
                        },
                    ],
                );
            }
            let _ = render(app, vec![]);
            render(app, vec![])
        };
        let model_pill = app.anchors[0].center();
        let out = click(&mut app, model_pill);
        assert_eq!(app.switcher, Some(Switcher::Brain));
        assert!(app.switcher_rect.is_positive());

        let target_pos = out
            .shapes
            .iter()
            .find_map(|shape| {
                let egui::Shape::Text(text) = &shape.shape else {
                    return None;
                };
                (text.galley.text() == "Gemini Helium").then(|| text.pos + text.galley.size() * 0.5)
            })
            .expect("Antigravity Gemini Helium row visible in 1-click picker");
        let _ = click(&mut app, target_pos);
        assert_eq!(app.switcher, None);
        assert!(matches!(
            commands.try_recv(),
            Ok(LiveSessionCommand::PickModel { pin, .. })
                if pin.route == ProviderRoute::AntigravityCli
                    && pin.model_id == "gemini-helium-medium"
        ));
        let _ = render(&mut app, vec![egui::Event::Text("Type immediately".into())]);
        assert_eq!(app.composer_input, "Type immediately");
    }

    #[test]
    fn composer_and_picker_fit_both_themes_at_all_supported_sizes() {
        for theme in [ThemeChoice::Dark, ThemeChoice::Light] {
            for size in [
                Vec2::new(760., 300.),
                Vec2::new(1280., 800.),
                Vec2::new(960., 640.),
                Vec2::new(640., 480.),
            ] {
                for demo in [DemoState::Ready, DemoState::Onboarding, DemoState::Switcher] {
                    let ctx = egui::Context::default();
                    apply_studio_visuals(&ctx);
                    let mut frame = eframe::Frame::_new_kittest();
                    let mut app = SkyStrikeApp::new(HudLaunchConfig {
                        capture_out: Some(PathBuf::from("layout-test.png")),
                        demo_state: Some(demo),
                        initial_theme: Some(theme),
                        ..Default::default()
                    });
                    // Exercise the capture fixtures without requesting a viewport screenshot.
                    app.capture_out = None;
                    let screen = Rect::from_min_size(Pos2::ZERO, size);
                    for pass in 0..3 {
                        let mut output = ctx.run_ui(
                            egui::RawInput {
                                screen_rect: Some(screen),
                                ..Default::default()
                            },
                            |ui| {
                                eframe::App::ui(&mut app, ui, &mut frame);
                            },
                        );
                        output.textures_delta.clear();
                        assert!(!output.shapes.is_empty());
                        if pass == 2 {
                            let visible = |label: &str| {
                                output.shapes.iter().any(|shape| {
                                    let egui::Shape::Text(text) = &shape.shape else {
                                        return false;
                                    };
                                    text.galley.text() == label
                                        && !text.galley.elided
                                        && shape
                                            .clip_rect
                                            .intersect(screen)
                                            .expand(1.)
                                            .contains_rect(text.visual_bounding_rect())
                                })
                            };
                            // Main workspace must never expose cryptic 3-letter codes.
                            for forbidden in ["STT", "TTS", "UIA", "DSL", "WGC"] {
                                assert!(
                                    !output.shapes.iter().any(|shape| {
                                        let egui::Shape::Text(text) = &shape.shape else {
                                            return false;
                                        };
                                        text.galley
                                            .text()
                                            .split_whitespace()
                                            .any(|w| w == forbidden)
                                    }),
                                    "{demo:?} {theme:?} {size:?}: cryptic code {forbidden} leaked onto main screen"
                                );
                            }
                            let mut expected = vec![mode_short_label(app.mode)];
                            if demo == DemoState::Onboarding {
                                expected.push("Instant Commands");
                                expected.push("Do you see the plus button?");
                            } else {
                                expected.push("Antigravity · Gemini Helium (Low)");
                                expected.push("You mean this?");
                            }
                            if demo == DemoState::Switcher {
                                expected.extend([
                                    "Reasoning effort",
                                    "Low",
                                    "Medium",
                                    "High",
                                    "Antigravity (Google Sign-In)",
                                    "Gemini Helium (Low)",
                                ]);
                            }
                            for label in expected {
                                assert!(
                                    visible(label),
                                    "{demo:?} {theme:?} {size:?}: missing or clipped {label}"
                                );
                            }
                        }
                    }
                    let [model_pill, mode_pill, drop_btn] = app.anchors;
                    for rect in [model_pill, mode_pill, drop_btn, app.composer_rect] {
                        assert!(
                            rect.is_positive() && rect.is_finite() && screen.contains_rect(rect),
                            "{demo:?} {theme:?} {screen:?} {rect:?}"
                        );
                    }
                    for trigger in [model_pill, mode_pill, drop_btn] {
                        assert!(app.composer_rect.contains_rect(trigger));
                    }
                    assert_eq!(
                        app.switcher == Some(Switcher::Brain),
                        demo == DemoState::Switcher
                    );
                    if demo == DemoState::Switcher {
                        assert!(
                            app.switcher_rect.is_positive(),
                            "switcher rect missing for {size:?}"
                        );
                        assert!(
                            screen.contains_rect(app.switcher_rect),
                            "switcher {:?} out of screen {:?} at {size:?}",
                            app.switcher_rect,
                            screen
                        );
                    }
                    assert!(app.session.snapshot().latest_ui_elements.is_empty());
                }
            }
        }
    }

    #[test]
    fn verification_age_and_narrow_tier_degradation_preserve_model_ids() {
        assert_eq!(format_verification_age(0, 1_700_000_000), None);
        assert_eq!(
            format_verification_age(1_700_000_000, 1_700_000_020).as_deref(),
            Some("just now")
        );
        assert_eq!(
            format_verification_age(1_700_000_000, 1_700_000_125).as_deref(),
            Some("2m ago")
        );
        assert_eq!(
            format_verification_age(1_700_000_000, 1_700_007_200).as_deref(),
            Some("2h ago")
        );

        let tiers = VerificationTiers {
            full: "Verified · 82 ms · just now".into(),
            without_age: Some("Verified · 82 ms".into()),
            compact: Some("Verified".into()),
        };
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let font = font_body(12.5);
            let full_w = measure_text_width(ui, &tiers.full, font.clone());
            let no_age_w =
                measure_text_width(ui, tiers.without_age.as_deref().unwrap(), font.clone());
            let compact_w = measure_text_width(ui, tiers.compact.as_deref().unwrap(), font.clone());

            assert_eq!(
                select_fitting_status(ui, full_w + 4.0, &tiers, font.clone()),
                Some("Verified · 82 ms · just now")
            );
            assert_eq!(
                select_fitting_status(ui, (full_w + no_age_w) * 0.5, &tiers, font.clone()),
                Some("Verified · 82 ms")
            );
            assert_eq!(
                select_fitting_status(ui, (no_age_w + compact_w) * 0.5, &tiers, font.clone()),
                Some("Verified")
            );
            assert_eq!(
                select_fitting_status(ui, compact_w * 0.5, &tiers, font),
                None
            );
        });
        out.textures_delta.clear();
    }

    #[test]
    fn capture_engine_labels_agree_with_the_installed_models() {
        for demo in [DemoState::Ready, DemoState::Switcher, DemoState::Onboarding] {
            let mut s = LiveSessionSnapshot::new(default_models_root(), None, None, false);
            capture_state(&mut s, demo);
            assert_eq!(s.voice_setup.is_ready(), s.remaining_bytes[0] == 0);
            assert_eq!(s.voice_setup.is_ready(), demo != DemoState::Onboarding);
            assert!(s.remaining_bytes[1] > 0);
        }
    }

    #[test]
    fn model_picker_search_crosses_rails_and_keeps_custom_ids_unique() {
        let mut s = LiveSessionSnapshot::new(default_models_root(), None, None, false);
        capture_state(&mut s, DemoState::Switcher);
        let custom = model_pin(ProviderRoute::GeminiCli, "gemini-4-custom", &s);
        s.settings.custom_models.push(custom.clone());
        let favorites = picker_favorites(&s, "");
        assert_eq!(favorites, s.pinned_models);
        let orphan = model_pin(ProviderRoute::GeminiCli, "retired-snapshot", &s);
        s.settings.pinned_models.push(orphan.clone());
        let flat_groups = |snap: &LiveSessionSnapshot, q: &str| -> Vec<PinnedModel> {
            picker_groups(snap, q)
                .into_iter()
                .flat_map(|(_, _, pins)| pins)
                .collect()
        };
        assert_eq!(flat_groups(&s, "snapshot gemini"), [orphan]);
        assert_eq!(flat_groups(&s, "gemini-4-custom"), [custom]);
        let claude = picker_groups(&s, "")
            .into_iter()
            .find(|(r, _, _)| *r == ProviderRoute::ClaudeCode)
            .map(|(_, _, pins)| pins)
            .unwrap();
        assert!(!claude.is_empty());
        assert_eq!(claude[0].model_id, "claude-opus-5-6");
        let all_gemini = flat_groups(&s, "gemini");
        assert!(
            all_gemini
                .iter()
                .any(|p| p.model_id == "gemini-4-neon-medium")
        );
        assert!(all_gemini.iter().any(|p| p.model_id == "gemini-4-neon"));
        assert!(all_gemini.iter().any(|p| p.model_id == "gemini-helium"));
        let signed_in_routes: Vec<ProviderRoute> = picker_groups(&s, "")
            .into_iter()
            .filter(|(_, signed_in, _)| *signed_in)
            .map(|(r, _, _)| r)
            .collect();
        assert_eq!(
            signed_in_routes,
            [
                ProviderRoute::AntigravityCli,
                ProviderRoute::ChatGptCodex,
                ProviderRoute::ClaudeCode,
                ProviderRoute::GeminiCli,
            ]
        );
        for id in ["codex-auto-review", "gpt-reserve"] {
            s.discovered_models.push(DiscoveredModel {
                route: ProviderRoute::ChatGptCodex,
                model_id: id.into(),
                locality: ModelLocality::Cloud,
                owned_by: None,
                remote_origin: None,
            });
            let codex_default = picker_groups(&s, "")
                .into_iter()
                .find(|(r, _, _)| *r == ProviderRoute::ChatGptCodex)
                .map(|(_, _, pins)| pins)
                .unwrap();
            assert!(!codex_default.iter().any(|p| p.model_id == id));
            assert_eq!(flat_groups(&s, id)[0].model_id, id);
        }
        assert_eq!(
            s.model_config(&claude[0]).effective_locality(),
            s.active_model.effective_locality()
        );
    }

    #[test]
    fn a_saved_pin_cannot_expose_an_unconfigured_provider_or_an_old_server() {
        let mut s = LiveSessionSnapshot::new(default_models_root(), None, None, false);
        let route = ProviderRoute::Ollama;
        let pin = model_pin(route, "my-model", &s);
        s.settings.pinned_models.push(pin.clone());
        s.settings.custom_models.push(pin.clone());
        let ollama_pins = |snap: &LiveSessionSnapshot, q: &str| -> Vec<PinnedModel> {
            picker_groups(snap, q)
                .into_iter()
                .find(|(r, _, _)| *r == route)
                .map(|(_, _, pins)| pins)
                .unwrap_or_default()
        };
        assert!(picker_favorites(&s, "").is_empty());
        assert!(ollama_pins(&s, "my-model").is_empty());
        s.configured_routes.push(route);
        assert_eq!(picker_favorites(&s, ""), std::slice::from_ref(&pin));
        assert_eq!(ollama_pins(&s, "my-model"), [pin]);
        s.settings
            .local_endpoints
            .insert(route, "http://localhost:9876/v1".into());
        assert!(picker_favorites(&s, "").is_empty());
        assert!(ollama_pins(&s, "my-model").is_empty());
    }

    #[test]
    fn pinned_chip_labels_always_distinguish_local_and_cloud() {
        let local_pin = PinnedModel {
            route: ProviderRoute::Ollama,
            model_id: "llama3.2:3b".into(),
            base_url: None,
        };
        let cloud_pin = PinnedModel {
            route: ProviderRoute::OpenAi,
            model_id: "gpt-5.4-mini".into(),
            base_url: None,
        };
        let remote_ollama_pin = PinnedModel {
            route: ProviderRoute::Ollama,
            model_id: "qwen3-coder:480b-cloud".into(),
            base_url: Some("https://ollama.example.com".into()),
        };
        let s = LiveSessionSnapshot::new(default_models_root(), None, None, false);
        assert_eq!(
            s.model_config(&local_pin).effective_locality(),
            ModelLocality::Unknown
        );
        assert_eq!(
            s.model_config(&cloud_pin).effective_locality(),
            ModelLocality::Cloud
        );
        assert_eq!(
            s.model_config(&remote_ollama_pin).effective_locality(),
            ModelLocality::Cloud
        );
        assert_eq!(
            pin_chip_label(&local_pin, ModelLocality::Local),
            "Ollama · llama3.2:3b (Local)"
        );
        assert_eq!(
            pin_chip_label(&cloud_pin, ModelLocality::Cloud),
            "OpenAI · gpt-5.4-mini (Cloud)"
        );
        assert_eq!(
            pin_chip_label(&remote_ollama_pin, ModelLocality::Cloud),
            "Ollama · qwen3-coder:480b-cloud (Cloud)"
        );
    }

    #[test]
    fn drag_confirmation_keeps_delete_visible_on_overlay_and_wrapped_hud() {
        use crate::overlay::{PillLayout, format_confirm_indicator_label, supports_label};
        use skystrike_core::{ActionCommand, UiElement, safety::SafetyGate};
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let mut app = SkyStrikeApp::new(HudLaunchConfig::default());
        let mut snap = LiveSessionSnapshot::new(default_models_root(), None, None, false);
        let drag = ActionCommand::Drag {
            x1: 1240,
            y1: 745,
            x2: 1050,
            y2: 443,
        };
        let source = UiElement {
            runtime_id: vec![42, 1],
            name: "Quarterly report revised.docx".into(),
            control_type: "ListItem".into(),
            bounds: [1200, 700, 1300, 800],
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        };
        let destination = UiElement {
            runtime_id: vec![42, 2],
            name: "Delete".into(),
            control_type: "Button".into(),
            bounds: [1000, 400, 1100, 500],
            ..source.clone()
        };
        for width in [1280, 640] {
            for name in [source.name.clone(), "Quarterly report ".repeat(20)] {
                let elements = [
                    UiElement {
                        name,
                        ..source.clone()
                    },
                    destination.clone(),
                ];
                let mut gate = SafetyGate::default();
                let pending = gate
                    .arm_pending_with_elements(drag.clone(), &elements, "Delete".into(), 0)
                    .unwrap();
                assert!(
                    pending
                        .target_summary
                        .ends_with(r#" -> "Delete" (1240,745 -> 1050,443)"#)
                );
                snap.pending_confirmation = crate::session::Confirmation::from_pending(
                    pending,
                    Some("explorer".into()),
                    width,
                )
                .ok();
                let confirmation = snap.pending_confirmation.as_ref().unwrap();
                assert!(confirmation.fits_overlay(width));
                if width == 1280 && elements[0].name.len() > 86 {
                    assert!(!confirmation.fits_overlay(640));
                }
                let context = overlay_confirmation_context(&snap).unwrap();
                let pill = PillLayout::compute_with_context(width, true, Some(&context))
                    .unwrap()
                    .confirm_button
                    .unwrap();
                let limit = ((pill.right - pill.left - 20) / 7) as usize;
                let banner = format_confirm_indicator_label(Some(&context), limit);
                assert!(banner.starts_with("PRESS F8") && banner.chars().count() <= 86);
                assert!(supports_label(&banner) && !banner.contains('?'), "{banner}");
                let hud = hud_confirmation_prompt(&snap);
                assert!(hud.contains("physical F8"));
                let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(width as f32 - 32., 220.));
                let mut output = ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(screen),
                        ..Default::default()
                    },
                    |ui| app.render_companion_stage(ui, palette::for_dark(true), &snap),
                );
                output.textures_delta.clear();
                assert!(
                    output.shapes.iter().any(|shape| {
                        let egui::Shape::Text(text) = &shape.shape else {
                            return false;
                        };
                        text.galley.text() == hud
                            && !text.galley.elided
                            && shape
                                .clip_rect
                                .intersect(screen)
                                .expand(1.)
                                .contains_rect(text.visual_bounding_rect())
                    }),
                    "Clipped HUD at {width}: {hud}"
                );
                for text in [banner, hud] {
                    assert!(
                        text.contains(r#"drag "Quarterly"#) && text.contains(r#" -> "Delete""#),
                        "{text}"
                    );
                }
            }
        }
        for name in [format!("Delete {}", "x".repeat(86)), "Delete résumé".into()] {
            let unreadable = UiElement {
                name,
                ..destination.clone()
            };
            let mut gate = SafetyGate::default();
            let pending = gate
                .arm_pending_with_elements(
                    drag.clone(),
                    &[source.clone(), unreadable],
                    "Review".into(),
                    0,
                )
                .unwrap();
            assert!(crate::session::Confirmation::from_pending(pending, None, 1280).is_err());
        }
    }

    #[test]
    fn a_clipped_confirmation_cannot_acknowledge_presentation() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let mut frame = eframe::Frame::_new_kittest();
        let mut app = SkyStrikeApp::new(HudLaunchConfig::default());
        let mut snap = app.session.snapshot();
        snap.pending_confirmation = Some(crate::session::Confirmation {
            prompt_id: 7,
            is_typing: false,
            application: Some("Explorer".into()),
            target_summary: format!("{} -> Delete", "Long source ".repeat(400)),
            reason: "Check destination".into(),
        });
        app.session = LiveSessionHandle::start(app.safety_hooks.clone(), snap, false, false);
        let mut commands = app.session.capture_headless_commands();
        for _ in 0..3 {
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(640., 480.))),
                    ..Default::default()
                },
                |ui| eframe::App::ui(&mut app, ui, &mut frame),
            );
            output.textures_delta.clear();
            assert!(app.banner == ConfirmationBanner::Hidden);
            assert!(commands.try_recv().is_err());
        }
    }

    #[test]
    fn pending_confirmation_preserves_overlay_annotations_and_formats_uipi_honestly() {
        let mut snap = LiveSessionSnapshot::new(default_models_root(), None, None, false);
        snap.pending_annotations
            .push(crate::overlay::OverlayAnnotation::strike_box(
                "target", 10.0, 20.0, 100.0, 40.0,
            ));
        snap.show_numbers = true;
        snap.busy = true;
        assert!(visible_overlay_annotations(&snap).is_empty());
        assert!(visible_overlay_badges(&snap).is_empty());

        snap.target_window_summary = Some("Notepad".into());
        snap.pending_confirmation = Some(crate::session::Confirmation {
            prompt_id: 1,
            is_typing: false,
            application: Some("Notepad".into()),
            target_summary: "Click Delete".into(),
            reason: "Sensitive control".into(),
        });
        assert_eq!(visible_overlay_annotations(&snap).len(), 1);
        assert!(visible_overlay_badges(&snap).is_empty());
        assert_eq!(
            overlay_confirmation_context(&snap).as_deref(),
            Some("Notepad · Click Delete")
        );

        let untested = UipiCheckResult {
            caller_rid: 0x2000,
            target_rid: 0,
            allowed: false,
        };
        assert!(format_uipi_diagnostic_line(&untested, false).contains("No target tested"));
        assert!(format_uipi_diagnostic_line(&untested, true).contains("No target tested"));
        let tested = UipiCheckResult {
            caller_rid: 0x2000,
            target_rid: 0x2000,
            allowed: true,
        };
        assert!(format_uipi_diagnostic_line(&tested, false).contains("No target tested"));
        assert!(format_uipi_diagnostic_line(&tested, true).contains("Target RID 0x2000"));
    }

    #[test]
    fn compact_viewport_and_voice_offer_render_cleanly_in_dark_and_light() {
        let ctx = egui::Context::default();
        let mut frame = eframe::Frame::_new_kittest();
        let mut app = SkyStrikeApp::new(HudLaunchConfig::default());

        let compact_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(960.0, 640.0))),
            ..egui::RawInput::default()
        };
        // Frame 1 on cold uninitialized Context warms up fonts safely; Frame 2+ renders full UI.
        for theme in [ThemeChoice::Dark, ThemeChoice::Light] {
            app.set_theme(theme);
            let mut out = ctx.run_ui(compact_input.clone(), |ui| {
                eframe::App::ui(&mut app, ui, &mut frame);
            });
            out.textures_delta.clear();
        }
        let mut active = false;
        let mut out = ctx.run_ui(compact_input, |ui| {
            active = crate::theme::active_fonts_ready(ui);
            eframe::App::ui(&mut app, ui, &mut frame);
        });
        out.textures_delta.clear();
        assert!(active);
    }

    #[test]
    fn fable_search_and_unbundled_gemini_labels_match_catalog_evidence() {
        let mut s = LiveSessionSnapshot::new(default_models_root(), None, None, false);
        capture_state(&mut s, DemoState::Switcher);
        for q in ["fable 5.2", "fable-5.2", "claude-fable-5-2"] {
            assert!(
                picker_groups(&s, q)
                    .into_iter()
                    .flat_map(|(_, _, pins)| pins)
                    .any(|p| p.model_id == "claude-fable-5-2")
            );
        }
        let gemini_pins = picker_groups(&s, "")
            .into_iter()
            .find(|(r, _, _)| *r == ProviderRoute::GeminiCli)
            .map(|(_, _, pins)| pins)
            .unwrap();
        for id in [
            "gemini-4-neon",
            "gemini-4-carbon",
            "gemini-4-hydrogen",
            "gemini-helium",
        ] {
            let pin = model_pin(ProviderRoute::GeminiCli, id, &s);
            assert!(gemini_pins.contains(&pin));
            assert!(suggested(&s, &pin));
        }
        assert!(!suggested(
            &s,
            &model_pin(ProviderRoute::GeminiCli, "gemini-3.8-flash", &s)
        ));
    }

    #[test]
    fn compact_command_bar_auto_resizes_for_picker_and_drawers_and_restores() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let mut frame = eframe::Frame::_new_kittest();
        let mut app = SkyStrikeApp::new(HudLaunchConfig::default());
        app.reduced_motion_override = Some(false);
        let mut current_size = Vec2::new(760.0, COMPACT_VIEWPORT_HEIGHT);

        let mut step_frame = |app: &mut SkyStrikeApp, size: &mut Vec2, time: f64| {
            let screen = Rect::from_min_size(Pos2::ZERO, *size);
            let mut input = egui::RawInput {
                screen_rect: Some(screen),
                time: Some(time),
                predicted_dt: 1.0 / 60.0,
                ..Default::default()
            };
            input
                .viewports
                .entry(egui::ViewportId::ROOT)
                .or_default()
                .inner_rect = Some(screen);
            let mut out = ctx.run_ui(input, |ui| {
                eframe::App::ui(app, ui, &mut frame);
            });
            out.textures_delta.clear();
            let cmds = out
                .viewport_output
                .get(&egui::ViewportId::ROOT)
                .map(|vo| vo.commands.clone())
                .unwrap_or_default();
            for cmd in &cmds {
                if let ViewportCommand::InnerSize(next) = cmd {
                    *size = *next;
                }
            }
            (out, cmds)
        };

        // Idle compact command bar stays at 760x300 and emits no InnerSize commands.
        let mut t = 0.0;
        for _ in 0..3 {
            t += 0.016;
            let (_, cmds) = step_frame(&mut app, &mut current_size, t);
            assert!(
                !cmds
                    .iter()
                    .any(|c| matches!(c, ViewportCommand::InnerSize(_))),
                "idle compact bar must not emit InnerSize"
            );
        }
        assert_eq!(current_size, Vec2::new(760.0, COMPACT_VIEWPORT_HEIGHT));

        // Opening the T3 Model Picker smoothly expands height to PICKER_EXPANDED_HEIGHT
        // and keeps the bottom "Providers" footer completely visible with zero clipping.
        app.toggle_switcher(Switcher::Brain);
        let mut saw_intermediate = false;
        let mut last_out = None;
        for _ in 0..40 {
            t += 0.016;
            let (out, _) = step_frame(&mut app, &mut current_size, t);
            if current_size.y > COMPACT_VIEWPORT_HEIGHT + 1.0
                && current_size.y < PICKER_EXPANDED_HEIGHT - 1.0
            {
                saw_intermediate = true;
            }
            last_out = Some(out);
            if (current_size.y - PICKER_EXPANDED_HEIGHT).abs() <= 0.5 {
                break;
            }
        }
        assert!(saw_intermediate, "picker expansion should animate smoothly");
        assert_eq!(current_size.y, PICKER_EXPANDED_HEIGHT);
        let expanded_screen = Rect::from_min_size(Pos2::ZERO, current_size);
        let out = last_out.expect("rendered frame");
        assert!(
            out.shapes.iter().any(|shape| {
                let egui::Shape::Text(text) = &shape.shape else {
                    return false;
                };
                text.galley.text() == "Providers"
                    && !text.galley.elided
                    && shape
                        .clip_rect
                        .intersect(expanded_screen)
                        .expand(1.0)
                        .contains_rect(text.visual_bounding_rect())
            }),
            "Providers footer must be 100% visible with zero clipping at expanded height"
        );

        // Opening Settings expands further to DRAWER_EXPANDED_HEIGHT (~560px).
        app.close_switcher();
        app.view = StudioView::Providers;
        for _ in 0..40 {
            t += 0.016;
            let _ = step_frame(&mut app, &mut current_size, t);
            if (current_size.y - DRAWER_EXPANDED_HEIGHT).abs() <= 0.5 {
                break;
            }
        }
        assert_eq!(current_size.y, DRAWER_EXPANDED_HEIGHT);

        // Returning to compact workspace smoothly restores back to 300px and stops resizing.
        app.view = StudioView::Workspace;
        for _ in 0..40 {
            t += 0.016;
            let _ = step_frame(&mut app, &mut current_size, t);
            if (current_size.y - COMPACT_VIEWPORT_HEIGHT).abs() <= 0.5 {
                break;
            }
        }
        assert_eq!(current_size.y, COMPACT_VIEWPORT_HEIGHT);
        t += 0.016;
        let (_, settled_cmds) = step_frame(&mut app, &mut current_size, t);
        assert!(
            !settled_cmds
                .iter()
                .any(|c| matches!(c, ViewportCommand::InnerSize(_))),
            "settled compact bar must stop emitting InnerSize"
        );

        // Opening History drawer expands to DRAWER_EXPANDED_HEIGHT, and closing restores 300px.
        app.history_open = true;
        for _ in 0..40 {
            t += 0.016;
            let _ = step_frame(&mut app, &mut current_size, t);
            if (current_size.y - DRAWER_EXPANDED_HEIGHT).abs() <= 0.5 {
                break;
            }
        }
        assert_eq!(current_size.y, DRAWER_EXPANDED_HEIGHT);
        app.history_open = false;
        for _ in 0..40 {
            t += 0.016;
            let _ = step_frame(&mut app, &mut current_size, t);
            if (current_size.y - COMPACT_VIEWPORT_HEIGHT).abs() <= 0.5 {
                break;
            }
        }
        assert_eq!(current_size.y, COMPACT_VIEWPORT_HEIGHT);

        // Capture sessions must never auto-resize.
        let mut capture_app = SkyStrikeApp::new(HudLaunchConfig {
            capture_out: Some(PathBuf::from("capture-no-resize.png")),
            demo_state: Some(DemoState::Switcher),
            ..Default::default()
        });
        capture_app.capture_out = None;
        let mut capture_size = Vec2::new(760.0, COMPACT_VIEWPORT_HEIGHT);
        t += 0.016;
        let (_, capture_cmds) = step_frame(&mut capture_app, &mut capture_size, t);
        assert!(
            !capture_cmds
                .iter()
                .any(|c| matches!(c, ViewportCommand::InnerSize(_))),
            "--capture mode must never emit InnerSize"
        );
    }

    #[test]
    fn format_answer_display_strips_model_note_prefix_and_inline_markdown() {
        assert_eq!(
            format_answer_display(
                "Model note (no action run): Use **Giant's Blood** for **Two-Hander + Shield** or **dual-wield**."
            ),
            "Use Giant's Blood for Two-Hander + Shield or dual-wield."
        );
        assert_eq!(
            format_answer_display(
                "Dry-Run preview (model note): Run `cargo test` with __strict__ checks."
            ),
            "Dry-Run preview: Run cargo test with strict checks."
        );
        assert_eq!(
            format_answer_display("Dry-Run preview (model note):   "),
            "Dry-Run preview"
        );
        assert_eq!(
            format_answer_display("  ***Triple*** and `inline` and __double__  "),
            "Triple and inline and double"
        );
        assert_eq!(
            format_answer_display("2 * 3 = 6 and snake_case_var stays intact"),
            "2 * 3 = 6 and snake_case_var stays intact"
        );
        assert_eq!(format_answer_display("You mean this?"), "You mean this?");
    }

    #[test]
    fn editing_a_misheard_turn_requires_explicit_submission_and_protects_drafts() {
        let mut app = SkyStrikeApp::new(HudLaunchConfig::default());
        app.history_open = true;
        app.edit_history_prompt("Open a note pad and type hello");
        assert!(!app.history_open && app.focus_composer);
        assert_eq!(app.composer_input, "Open a note pad and type hello");
        app.composer_input = "Unsaved draft".into();
        app.history_open = true;
        app.edit_history_prompt("Run a different task");
        assert!(app.history_open);
        assert_eq!(app.composer_input, "Unsaved draft");
        assert!(app.session.snapshot().turn_log.is_empty());
    }

    #[test]
    fn recent_turns_and_history_never_collide_with_run_again_or_show_raw_markdown() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let mut frame = eframe::Frame::_new_kittest();

        let make_turn =
            |id: u64, transcript: &str, summary: &str, spoken: Option<&str>| SessionTurnRecord {
                started_ms: crate::session::current_epoch_ms(),
                id,
                transcript: transcript.into(),
                action_summary: summary.into(),
                attribution_line: "Parakeet V3 · Antigravity".into(),
                commands_executed: 0,
                latency: TurnLatencyMetrics::default(),
                spoken_reply: spoken.map(Into::into),
                speech: crate::session::SpeechState::Spoken,
                served_model: Some("gemini-4-neon-medium".into()),
                path_summary: "Antigravity / gemini-4-neon-medium".into(),
            };

        let mut snap = LiveSessionSnapshot::new(default_models_root(), None, None, false);
        snap.settings.onboarding_completed = true;
        snap.turn_log.push_back(make_turn(
            2,
            "Explain the best warrior keystone passives for two-handed weapons and shields in detail",
            "Model note (no action run): Take **Giant's Blood** to equip a **Two-Hander + Shield** or **dual-wield** two-handed weapons using `Strength`.",
            Some("Take **Giant's Blood** to equip a **Two-Hander + Shield** or **dual-wield** two-handed weapons using `Strength`."),
        ));
        snap.turn_log.push_back(make_turn(
            1,
            "How does Giant's Blood interact with attribute requirements and dual wielding?",
            "Model note (no action run): **Giant's Blood** triples attribute requirements for **Two-Hander + Shield** and **dual-wield** builds so stack `Strength` on gear.",
            None,
        ));

        let mut app = SkyStrikeApp::new(HudLaunchConfig::default());
        app.session = LiveSessionHandle::start(app.safety_hooks.clone(), snap, false, false);

        for width in [480.0, 640.0, 760.0] {
            let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 600.0));
            for history_open in [false, true] {
                app.history_open = history_open;
                let mut last_out = None;
                for _ in 0..3 {
                    let mut out = ctx.run_ui(
                        egui::RawInput {
                            screen_rect: Some(screen),
                            ..Default::default()
                        },
                        |ui| eframe::App::ui(&mut app, ui, &mut frame),
                    );
                    out.textures_delta.clear();
                    last_out = Some(out);
                }
                let out = last_out.expect("rendered frame");
                let text_shapes: Vec<(String, Rect)> = out
                    .shapes
                    .iter()
                    .filter_map(|s| {
                        let egui::Shape::Text(t) = &s.shape else {
                            return None;
                        };
                        Some((t.galley.text().to_string(), t.visual_bounding_rect()))
                    })
                    .collect();

                assert!(
                    text_shapes
                        .iter()
                        .any(|(txt, _)| txt.contains("Giant's Blood")),
                    "expected cleaned answer text at width {width} (history={history_open})"
                );

                for (txt, _) in &text_shapes {
                    assert!(
                        !txt.contains("Model note (no action run):"),
                        "raw debug prefix leaked at width {width} (history={history_open}): {txt}"
                    );
                    assert!(
                        !txt.contains("**") && !txt.contains('`'),
                        "raw markdown leaked at width {width} (history={history_open}): {txt}"
                    );
                }

                if history_open {
                    assert!(text_shapes.iter().any(|(text, _)| text == "Edit"));
                }
                // Verify every "Run again" button has zero horizontal overlap with any text on the same row.
                let run_again_rects: Vec<Rect> = text_shapes
                    .iter()
                    .filter(|(txt, _)| txt == "Run again")
                    .map(|(_, rect)| *rect)
                    .collect();
                assert!(
                    !run_again_rects.is_empty(),
                    "expected Run again button at width {width} (history={history_open})"
                );
                for btn_rect in &run_again_rects {
                    for (txt, rect) in &text_shapes {
                        if txt == "Run again" {
                            continue;
                        }
                        let y_overlap =
                            rect.bottom() > btn_rect.top() && rect.top() < btn_rect.bottom();
                        if y_overlap {
                            assert!(
                                rect.right() <= btn_rect.left() - 2.0,
                                "text {:?} ({rect:?}) collided with Run again ({btn_rect:?}) at width {width} (history={history_open})",
                                txt
                            );
                        }
                    }
                }

                // When Answer Card is visible, verify Copy button has zero overlap with header transcript
                // and that identical spoken_reply is not duplicated as "Voice: ...".
                if !history_open {
                    assert!(
                        !text_shapes.iter().any(|(txt, _)| txt.starts_with("Voice:")),
                        "duplicate Voice line should be suppressed when cleaned summary matches spoken_reply"
                    );
                    let copy_rect = text_shapes
                        .iter()
                        .find(|(txt, _)| txt == "Copy")
                        .map(|(_, r)| *r)
                        .expect("Copy button on Answer Card");
                    for (txt, rect) in &text_shapes {
                        if txt == "Copy" {
                            continue;
                        }
                        let y_overlap =
                            rect.bottom() > copy_rect.top() && rect.top() < copy_rect.bottom();
                        if y_overlap {
                            assert!(
                                rect.right() <= copy_rect.left() - 2.0,
                                "header text {:?} ({rect:?}) collided with Copy ({copy_rect:?}) at width {width}",
                                txt
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn active_microphone_and_vu_helpers_distinguish_windows_default_and_explicit_device() {
        let endpoints = vec![
            AudioEndpointInfo {
                id: "{0.0.1.00000000}.{default-mic}".into(),
                name: "Microphone (HyperX QuadCast)".into(),
                is_capture: true,
                is_default: true,
            },
            AudioEndpointInfo {
                id: "{0.0.1.00000000}.{usb-mic}".into(),
                name: "Headset Mic (Yeti Nano)".into(),
                is_capture: true,
                is_default: false,
            },
            AudioEndpointInfo {
                id: "{0.0.0.00000000}.{speakers}".into(),
                name: "Speakers (Realtek)".into(),
                is_capture: false,
                is_default: true,
            },
        ];

        assert_eq!(
            active_microphone_info(None, &endpoints),
            ActiveMicInfo {
                device_name: "Microphone (HyperX QuadCast)",
                source_badge: "Windows Default",
                is_windows_default: true,
                available: true,
            }
        );
        assert_eq!(
            active_microphone_info(None, &[]),
            ActiveMicInfo {
                device_name: "System default microphone",
                source_badge: "Windows Default",
                is_windows_default: true,
                available: true,
            }
        );
        assert_eq!(
            active_microphone_info(Some("{0.0.1.00000000}.{usb-mic}"), &endpoints),
            ActiveMicInfo {
                device_name: "Headset Mic (Yeti Nano)",
                source_badge: "Explicit device",
                is_windows_default: false,
                available: true,
            }
        );
        assert_eq!(
            active_microphone_info(Some("{missing-id}"), &endpoints),
            ActiveMicInfo {
                device_name: "Device unavailable",
                source_badge: "Unavailable",
                is_windows_default: false,
                available: false,
            }
        );

        assert_eq!(mic_signal_meter_fraction(0.0, -96.0), 0.0);
        assert!(mic_signal_meter_fraction(0.08, -22.0) > 0.6);
        assert_eq!(mic_signal_meter_fraction(0.45, -96.0), 0.45);
        assert_eq!(mic_signal_meter_fraction(f32::NAN, f32::NEG_INFINITY), 0.0);
        assert_eq!(format_mic_dbfs(-18.42), "-18.4 dBFS");
        assert_eq!(format_mic_dbfs(-120.0), "-96.0 dBFS");
        assert_eq!(format_mic_dbfs(f32::NAN), "-96.0 dBFS");
    }

    #[test]
    fn settings_listening_status_strip_and_engine_cards_fit_both_themes_with_zero_clipping() {
        fn blend_premul_over(fg: Color32, bg: Color32) -> Color32 {
            let inv_a = 1.0 - f32::from(fg.a()) / 255.0;
            let mix = |c_fg: u8, c_bg: u8| -> u8 {
                (f32::from(c_fg) + f32::from(c_bg) * inv_a)
                    .clamp(0.0, 255.0)
                    .round() as u8
            };
            Color32::from_rgb(
                mix(fg.r(), bg.r()),
                mix(fg.g(), bg.g()),
                mix(fg.b(), bg.b()),
            )
        }
        fn luminance(c: Color32) -> f64 {
            let lin = |v: u8| {
                let s = f64::from(v) / 255.0;
                if s <= 0.04045 {
                    s / 12.92
                } else {
                    ((s + 0.055) / 1.055).powf(2.4)
                }
            };
            0.2126 * lin(c.r()) + 0.7152 * lin(c.g()) + 0.0722 * lin(c.b())
        }
        fn contrast(a: Color32, b: Color32) -> f64 {
            let (x, y) = (luminance(a), luminance(b));
            (x.max(y) + 0.05) / (x.min(y) + 0.05)
        }

        // Verify WCAG AA (>= 4.5:1) for every badge and telemetry color pair in both themes.
        for dark in [true, false] {
            let p = palette::for_dark(dark);
            let default_bg = if dark {
                blend_premul_over(p.sky_soft, p.surface)
            } else {
                p.surface
            };
            let explicit_bg = if dark {
                blend_premul_over(p.accent_soft, p.surface)
            } else {
                p.surface
            };
            let pairs = [
                ("Windows Default badge", p.sky_accent, default_bg),
                ("Explicit device badge", p.accent_text, explicit_bg),
                ("Recommended badge", p.accent_ink, p.accent),
                ("CPU fallback badge", p.text_secondary, p.control),
                ("Speech active status", p.ok_dot, p.surface),
                ("Slow latency warn", p.warn_text, p.surface),
            ];
            for (name, fg, bg) in pairs {
                let ratio = contrast(fg, bg);
                assert!(ratio >= 4.5, "dark={dark} {name} contrast {ratio:.2} < 4.5");
            }
        }

        let endpoints = vec![
            AudioEndpointInfo {
                id: "mic-default".into(),
                name: "Microphone (HyperX QuadCast S USB Condenser)".into(),
                is_capture: true,
                is_default: true,
            },
            AudioEndpointInfo {
                id: "mic-explicit".into(),
                name: "Headset Mic (Yeti Nano)".into(),
                is_capture: true,
                is_default: false,
            },
        ];

        for theme in [ThemeChoice::Dark, ThemeChoice::Light] {
            for explicit_mic in [false, true] {
                for size in [
                    Vec2::new(1280.0, 800.0),
                    Vec2::new(960.0, 640.0),
                    Vec2::new(760.0, 560.0),
                    Vec2::new(640.0, 480.0),
                ] {
                    let ctx = egui::Context::default();
                    apply_studio_visuals(&ctx);
                    let mut frame = eframe::Frame::_new_kittest();
                    let mut app = SkyStrikeApp::new(HudLaunchConfig {
                        initial_view: Some(StudioView::ModelsSpeech),
                        initial_theme: Some(theme),
                        ..Default::default()
                    });
                    app.audio_endpoints = endpoints.clone();

                    let mut snap = app.session.snapshot();
                    snap.listening = true;
                    snap.vad_speech_active = !explicit_mic;
                    snap.vu_level_rms = 0.24;
                    snap.vu_dbfs = -16.4;
                    snap.actual_engine_label = "Parakeet V3 INT8".into();
                    snap.actual_accelerator_label = "CPU".into();
                    snap.last_transcribe_ms = Some(118);
                    snap.remaining_bytes = [0, VoiceModelId::MoonshineBase.download_bytes()];
                    snap.settings.microphone = explicit_mic.then(|| "mic-explicit".into());
                    snap.voice_setup = VoiceSetupState::Ready {
                        engine_name: snap.actual_engine_label.clone(),
                        ort_present: true,
                    };
                    app.session =
                        LiveSessionHandle::start(app.safety_hooks.clone(), snap, false, false);

                    let screen = Rect::from_min_size(Pos2::ZERO, size);
                    let mut last_out = None;
                    for _ in 0..3 {
                        let mut out = ctx.run_ui(
                            egui::RawInput {
                                screen_rect: Some(screen),
                                ..Default::default()
                            },
                            |ui| eframe::App::ui(&mut app, ui, &mut frame),
                        );
                        out.textures_delta.clear();
                        last_out = Some(out);
                    }
                    let out = last_out.expect("rendered Settings -> Listening frame");

                    let find_visible = |needle: &str| {
                        out.shapes.iter().any(|shape| {
                            let egui::Shape::Text(text) = &shape.shape else {
                                return false;
                            };
                            let rect = text.visual_bounding_rect();
                            text.galley.text().contains(needle)
                                && !text.galley.elided
                                && shape
                                    .clip_rect
                                    .intersect(screen)
                                    .expand(1.5)
                                    .contains_rect(rect)
                        })
                    };

                    let expected_mic = if explicit_mic {
                        "Headset Mic (Yeti Nano)"
                    } else {
                        "Microphone (HyperX QuadCast S USB Condenser)"
                    };
                    let expected_mic_badge = if explicit_mic {
                        "Explicit device"
                    } else {
                        "Windows Default"
                    };
                    let expected_signal = if explicit_mic {
                        "Mic live"
                    } else {
                        "Speech detected"
                    };

                    for needle in [
                        expected_signal,
                        "-16.4 dBFS",
                        expected_mic,
                        expected_mic_badge,
                        "Parakeet V3 INT8",
                        "CPU",
                        "118 ms",
                        "Recommended",
                        "Local speech recognition",
                        "automatic punctuation",
                        "Moonshine Base",
                        "CPU Lightweight Fallback",
                        "CPU lightweight fallback",
                    ] {
                        assert!(
                            find_visible(needle),
                            "theme={theme:?} explicit_mic={explicit_mic} size={size:?}: missing or clipped {needle:?}"
                        );
                    }

                    // Ensure no horizontal right-edge clipping occurs on any rendered text in Listening.
                    for shape in &out.shapes {
                        let egui::Shape::Text(text) = &shape.shape else {
                            continue;
                        };
                        let rect = text.visual_bounding_rect();
                        if rect.top() < screen.bottom() && rect.bottom() > screen.top() {
                            assert!(
                                rect.left() >= shape.clip_rect.left() - 1.5
                                    && rect.right() <= shape.clip_rect.right() + 1.5,
                                "theme={theme:?} size={size:?}: horizontal clipping on {:?}: rect={rect:?}, clip={:?}",
                                text.galley.text(),
                                shape.clip_rect
                            );
                        }
                    }
                }
            }

            // Also verify the compact Voice popover (`Switcher::Listening`) renders with zero horizontal clipping.
            let ctx = egui::Context::default();
            apply_studio_visuals(&ctx);
            let mut frame = eframe::Frame::_new_kittest();
            let mut app = SkyStrikeApp::new(HudLaunchConfig {
                initial_theme: Some(theme),
                ..Default::default()
            });
            app.audio_endpoints = endpoints.clone();
            let mut snap = app.session.snapshot();
            snap.listening = true;
            snap.vad_speech_active = true;
            snap.vu_level_rms = 0.30;
            snap.vu_dbfs = -14.2;
            snap.actual_engine_label = "Parakeet V3 INT8".into();
            snap.actual_accelerator_label = "CPU".into();
            snap.last_transcribe_ms = Some(92);
            snap.remaining_bytes = [0, VoiceModelId::MoonshineBase.download_bytes()];
            snap.voice_setup = VoiceSetupState::Ready {
                engine_name: snap.actual_engine_label.clone(),
                ort_present: true,
            };
            app.session = LiveSessionHandle::start(app.safety_hooks.clone(), snap, false, false);
            app.switcher = Some(Switcher::Listening);
            let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(760.0, 400.0));
            let mut last_out = None;
            for _ in 0..3 {
                let mut out = ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(screen),
                        ..Default::default()
                    },
                    |ui| eframe::App::ui(&mut app, ui, &mut frame),
                );
                out.textures_delta.clear();
                last_out = Some(out);
            }
            let out = last_out.expect("rendered Voice popover frame");
            assert!(
                app.switcher_rect.is_positive() && screen.contains_rect(app.switcher_rect),
                "theme={theme:?}: listening popover {:?} out of screen {screen:?}",
                app.switcher_rect
            );
            for shape in &out.shapes {
                let egui::Shape::Text(text) = &shape.shape else {
                    continue;
                };
                let rect = text.visual_bounding_rect();
                if app.switcher_rect.contains(rect.center()) {
                    assert!(
                        rect.left() >= shape.clip_rect.left() - 1.5
                            && rect.right() <= shape.clip_rect.right() + 1.5,
                        "theme={theme:?} voice popover horizontal clipping on {:?}: rect={rect:?}, clip={:?}",
                        text.galley.text(),
                        shape.clip_rect
                    );
                }
            }
        }
    }

    #[test]
    fn settings_listening_engine_card_buttons_emit_expected_session_commands() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let mut frame = eframe::Frame::_new_kittest();
        let mut app = SkyStrikeApp::new(HudLaunchConfig {
            initial_view: Some(StudioView::ModelsSpeech),
            ..Default::default()
        });
        let mut snap = app.session.snapshot();
        snap.actual_engine_label = "Parakeet V3 INT8".into();
        snap.remaining_bytes = [0, 0];
        snap.voice_setup = VoiceSetupState::Ready {
            engine_name: snap.actual_engine_label.clone(),
            ort_present: true,
        };
        app.session = LiveSessionHandle::start(app.safety_hooks.clone(), snap, false, false);
        let mut commands = app.session.capture_headless_commands();

        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(960.0, 720.0));
        let mut render = |events| {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                },
                |ui| eframe::App::ui(&mut app, ui, &mut frame),
            );
            out.textures_delta.clear();
            out
        };
        for _ in 0..2 {
            let _ = render(vec![]);
        }
        let pos = render(vec![])
            .shapes
            .iter()
            .find_map(|shape| {
                let egui::Shape::Text(text) = &shape.shape else {
                    return None;
                };
                (text.galley.text() == "Use Moonshine Base")
                    .then(|| text.pos + text.galley.size() * 0.5)
            })
            .expect("Use Moonshine Base button");
        for pressed in [true, false] {
            let _ = render(vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                },
            ]);
        }
        assert!(matches!(
            commands.try_recv(),
            Ok(LiveSessionCommand::SetSpeechEngine(
                SpeechEngineKind::Moonshine
            ))
        ));
    }

    #[test]
    fn settings_listening_live_websocket_row_fits_all_sizes_and_emits_toggle_command() {
        fn blend_premul_over(fg: Color32, bg: Color32) -> Color32 {
            let inv_a = 1.0 - f32::from(fg.a()) / 255.0;
            let mix = |c_fg: u8, c_bg: u8| -> u8 {
                (f32::from(c_fg) + f32::from(c_bg) * inv_a)
                    .clamp(0.0, 255.0)
                    .round() as u8
            };
            Color32::from_rgb(
                mix(fg.r(), bg.r()),
                mix(fg.g(), bg.g()),
                mix(fg.b(), bg.b()),
            )
        }
        fn luminance(c: Color32) -> f64 {
            let lin = |v: u8| {
                let s = f64::from(v) / 255.0;
                if s <= 0.04045 {
                    s / 12.92
                } else {
                    ((s + 0.055) / 1.055).powf(2.4)
                }
            };
            0.2126 * lin(c.r()) + 0.7152 * lin(c.g()) + 0.0722 * lin(c.b())
        }
        fn contrast(a: Color32, b: Color32) -> f64 {
            let (x, y) = (luminance(a), luminance(b));
            (x.max(y) + 0.05) / (x.min(y) + 0.05)
        }

        // Verify WCAG AA (>= 4.5:1) for the Live WebSocket connected & Instant fast-path green pill in both themes.
        for dark in [true, false] {
            let p = palette::for_dark(dark);
            let ok_bg = blend_premul_over(live_ok_pill_bg(p, dark), p.surface);
            let ratio = contrast(p.ok_dot, ok_bg);
            assert!(
                ratio >= 4.5,
                "dark={dark} live/instant green pill contrast {ratio:.2} < 4.5"
            );
        }

        for theme in [ThemeChoice::Dark, ThemeChoice::Light] {
            for (available, enabled, connected, transport, expected_needle) in [
                (
                    false,
                    false,
                    false,
                    "",
                    "120 ms early-STT + 260 ms instant fast-path active",
                ),
                (true, true, true, "Gemini Live", "Connected · Gemini Live"),
                (
                    true,
                    true,
                    true,
                    "OpenAI Realtime",
                    "Connected · OpenAI Realtime",
                ),
            ] {
                for size in [
                    Vec2::new(1280.0, 800.0),
                    Vec2::new(960.0, 640.0),
                    Vec2::new(760.0, 560.0),
                    Vec2::new(640.0, 480.0),
                ] {
                    let ctx = egui::Context::default();
                    apply_studio_visuals(&ctx);
                    let mut frame = eframe::Frame::_new_kittest();
                    let mut app = SkyStrikeApp::new(HudLaunchConfig {
                        initial_view: Some(StudioView::ModelsSpeech),
                        initial_theme: Some(theme),
                        ..Default::default()
                    });
                    let mut snap = app.session.snapshot();
                    snap.listening = true;
                    snap.actual_engine_label = "Parakeet V3 INT8".into();
                    snap.actual_accelerator_label = "CPU".into();
                    snap.live_stream_available = available;
                    snap.live_stream_enabled = enabled;
                    snap.live_stream_connected = connected;
                    snap.live_stream_transport_label = transport.into();
                    snap.voice_setup = VoiceSetupState::Ready {
                        engine_name: snap.actual_engine_label.clone(),
                        ort_present: true,
                    };
                    app.session =
                        LiveSessionHandle::start(app.safety_hooks.clone(), snap, false, false);

                    let screen = Rect::from_min_size(Pos2::ZERO, size);
                    let mut last_out = None;
                    for _ in 0..3 {
                        let mut out = ctx.run_ui(
                            egui::RawInput {
                                screen_rect: Some(screen),
                                ..Default::default()
                            },
                            |ui| eframe::App::ui(&mut app, ui, &mut frame),
                        );
                        out.textures_delta.clear();
                        last_out = Some(out);
                    }
                    let out = last_out.expect("rendered Listening frame");
                    let find_visible = |needle: &str| {
                        out.shapes.iter().any(|shape| {
                            let egui::Shape::Text(text) = &shape.shape else {
                                return false;
                            };
                            let rect = text.visual_bounding_rect();
                            text.galley.text().contains(needle)
                                && !text.galley.elided
                                && shape
                                    .clip_rect
                                    .intersect(screen)
                                    .expand(1.5)
                                    .contains_rect(rect)
                        })
                    };
                    assert!(
                        find_visible("Live Voice+Vision (Turbo)"),
                        "theme={theme:?} size={size:?}: missing Live WebSocket title"
                    );
                    assert!(
                        find_visible(expected_needle),
                        "theme={theme:?} size={size:?} avail={available}: missing or clipped {expected_needle:?}"
                    );
                    for shape in &out.shapes {
                        let egui::Shape::Text(text) = &shape.shape else {
                            continue;
                        };
                        let rect = text.visual_bounding_rect();
                        if rect.top() < screen.bottom() && rect.bottom() > screen.top() {
                            assert!(
                                rect.left() >= shape.clip_rect.left() - 1.5
                                    && rect.right() <= shape.clip_rect.right() + 1.5,
                                "theme={theme:?} size={size:?}: horizontal clipping on {:?}",
                                text.galley.text()
                            );
                        }
                    }
                }
            }
        }

        // Verify clicking the toggle button emits SetLiveStreamEnabled(!current) for both false->true and true->false.
        for initial_enabled in [false, true] {
            let ctx = egui::Context::default();
            apply_studio_visuals(&ctx);
            let mut frame = eframe::Frame::_new_kittest();
            let mut app = SkyStrikeApp::new(HudLaunchConfig {
                initial_view: Some(StudioView::ModelsSpeech),
                ..Default::default()
            });
            let mut snap = app.session.snapshot();
            snap.live_stream_available = true;
            snap.live_stream_enabled = initial_enabled;
            snap.live_stream_connected = initial_enabled;
            snap.live_stream_transport_label = "Gemini Live".into();
            app.session = LiveSessionHandle::start(app.safety_hooks.clone(), snap, false, false);
            let mut commands = app.session.capture_headless_commands();

            let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(960.0, 640.0));
            let mut render = |events| {
                let mut out = ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(screen),
                        events,
                        ..Default::default()
                    },
                    |ui| eframe::App::ui(&mut app, ui, &mut frame),
                );
                out.textures_delta.clear();
                out
            };
            for _ in 0..2 {
                let _ = render(vec![]);
            }
            let button_text = if initial_enabled {
                "Live WebSocket: On"
            } else {
                "Enable Live WebSocket"
            };
            let pos = render(vec![])
                .shapes
                .iter()
                .find_map(|shape| {
                    let egui::Shape::Text(text) = &shape.shape else {
                        return None;
                    };
                    (text.galley.text() == button_text).then(|| text.pos + text.galley.size() * 0.5)
                })
                .expect("Live WebSocket toggle button");
            for pressed in [true, false] {
                let _ = render(vec![
                    egui::Event::PointerMoved(pos),
                    egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ]);
            }
            assert!(matches!(
                commands.try_recv(),
                Ok(LiveSessionCommand::SetLiveStreamEnabled(next)) if next == !initial_enabled
            ));
        }
    }

    #[test]
    fn turn_speed_badges_format_and_render_cleanly_in_recent_turns_and_history() {
        let make_turn = |id: u64,
                         transcript: &str,
                         summary: &str,
                         path_summary: &str,
                         fast_path: bool,
                         wire_ms: f64,
                         e2e_ms: f64| SessionTurnRecord {
            started_ms: crate::session::current_epoch_ms(),
            id,
            transcript: transcript.into(),
            action_summary: summary.into(),
            attribution_line: format!("{path_summary} · {wire_ms:.0} ms"),
            commands_executed: 1,
            latency: TurnLatencyMetrics {
                fast_path,
                wire_ms,
                e2e_ms,
                engine_used: "Parakeet V3".into(),
                ..Default::default()
            },
            spoken_reply: None,
            speech: crate::session::SpeechState::Muted,
            served_model: (!fast_path).then(|| "gemini-4-hydrogen-low".into()),
            path_summary: path_summary.into(),
        };

        let instant_turn = make_turn(
            3,
            "Scroll down",
            "Scrolled down",
            "Instant local command",
            true,
            0.0,
            0.4,
        );
        let model_turn = make_turn(
            2,
            "Explain the chart on screen",
            "Revenue grew 18% quarter over quarter.",
            "Antigravity / gemini-4-hydrogen-low",
            false,
            2410.0,
            2580.0,
        );
        let live_turn = make_turn(
            1,
            "Point to settings",
            "Pointed to the settings gear icon.",
            "Live · Gemini Live",
            false,
            950.0,
            950.0,
        );

        assert_eq!(
            turn_speed_badge(&instant_turn),
            Some(TurnSpeedBadge {
                kind: TurnSpeedKind::Instant,
                label: "Instant · <1 ms".into(),
            })
        );
        assert_eq!(
            turn_speed_badge(&model_turn),
            Some(TurnSpeedBadge {
                kind: TurnSpeedKind::Model,
                label: "Model · 2.4 s".into(),
            })
        );
        assert_eq!(
            turn_speed_badge(&live_turn),
            Some(TurnSpeedBadge {
                kind: TurnSpeedKind::Live,
                label: "Live · 950 ms".into(),
            })
        );
        assert_eq!(format_turn_caption(&live_turn), "Gemini Live");
        let long_summary = "word ".repeat(80);
        let bounded = format_bounded_history_summary(&long_summary, 40);
        assert!(bounded.chars().count() <= 41 && bounded.ends_with('…'));

        for theme in [ThemeChoice::Dark, ThemeChoice::Light] {
            let ctx = egui::Context::default();
            apply_studio_visuals(&ctx);
            let mut frame = eframe::Frame::_new_kittest();
            let mut snap = LiveSessionSnapshot::new(default_models_root(), None, None, false);
            snap.settings.onboarding_completed = true;
            snap.turn_log.push_back(model_turn.clone());
            snap.turn_log.push_back(instant_turn.clone());
            snap.turn_log.push_back(live_turn.clone());

            let mut app = SkyStrikeApp::new(HudLaunchConfig {
                initial_theme: Some(theme),
                ..Default::default()
            });
            app.session = LiveSessionHandle::start(app.safety_hooks.clone(), snap, false, false);

            for history_open in [false, true] {
                app.history_open = history_open;
                let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(640.0, 520.0));
                let mut last_out = None;
                for _ in 0..3 {
                    let mut out = ctx.run_ui(
                        egui::RawInput {
                            screen_rect: Some(screen),
                            ..Default::default()
                        },
                        |ui| eframe::App::ui(&mut app, ui, &mut frame),
                    );
                    out.textures_delta.clear();
                    last_out = Some(out);
                }
                let out = last_out.expect("rendered turns frame");
                let text_shapes: Vec<(String, Rect)> = out
                    .shapes
                    .iter()
                    .filter_map(|s| {
                        let egui::Shape::Text(t) = &s.shape else {
                            return None;
                        };
                        Some((t.galley.text().to_string(), t.visual_bounding_rect()))
                    })
                    .collect();

                for expected in ["Model · 2.4 s", "Instant · <1 ms", "Live · 950 ms"] {
                    assert!(
                        text_shapes.iter().any(|(txt, _)| txt == expected),
                        "theme={theme:?} history={history_open}: missing speed badge {expected:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn task_queue_pill_hidden_when_empty_and_cleanly_renders_fifo_queue() {
        let two_items = vec!["search in taskbar".to_string(), "open notepad".to_string()];
        assert_eq!(
            format_task_queue_tooltip(&two_items),
            "Queued tasks (2, FIFO):\n1. search in taskbar\n2. open notepad"
        );

        let long_items = vec![
            "search for the quarterly revenue spreadsheet in taskbar and open it right away"
                .to_string(),
            "open notepad".to_string(),
        ];

        for theme in [ThemeChoice::Dark, ThemeChoice::Light] {
            for (queued, busy, size, expect_visible, expect_preview) in [
                (vec![], false, Vec2::new(820.0, 300.0), false, None),
                (vec![], true, Vec2::new(820.0, 300.0), false, None),
                (
                    two_items.clone(),
                    true,
                    Vec2::new(820.0, 300.0),
                    true,
                    Some("search in taskbar"),
                ),
                (
                    two_items.clone(),
                    false,
                    Vec2::new(640.0, 300.0),
                    true,
                    Some("search in taskbar"),
                ),
                (
                    long_items.clone(),
                    true,
                    Vec2::new(420.0, 300.0),
                    true,
                    None,
                ),
            ] {
                let ctx = egui::Context::default();
                apply_studio_visuals(&ctx);
                let mut frame = eframe::Frame::_new_kittest();
                let mut snap = LiveSessionSnapshot::new(default_models_root(), None, None, false);
                snap.settings.onboarding_completed = true;
                snap.busy = busy;
                snap.queued_tasks = queued;

                let mut app = SkyStrikeApp::new(HudLaunchConfig {
                    initial_theme: Some(theme),
                    ..Default::default()
                });
                app.session =
                    LiveSessionHandle::start(app.safety_hooks.clone(), snap, false, false);

                let screen = Rect::from_min_size(Pos2::ZERO, size);
                let mut last_out = None;
                for _ in 0..3 {
                    let mut out = ctx.run_ui(
                        egui::RawInput {
                            screen_rect: Some(screen),
                            ..Default::default()
                        },
                        |ui| eframe::App::ui(&mut app, ui, &mut frame),
                    );
                    out.textures_delta.clear();
                    last_out = Some(out);
                }
                let out = last_out.expect("rendered HUD frame");
                let has_queue_label = out.shapes.iter().any(|shape| {
                    let egui::Shape::Text(text) = &shape.shape else {
                        return false;
                    };
                    text.galley.text().starts_with("Queue ·")
                });
                assert_eq!(
                    has_queue_label, expect_visible,
                    "theme={theme:?} busy={busy} size={size:?}: unexpected queue pill visibility"
                );
                if expect_visible {
                    let count_ok = out.shapes.iter().any(|shape| {
                        let egui::Shape::Text(text) = &shape.shape else {
                            return false;
                        };
                        let rect = text.visual_bounding_rect();
                        text.galley.text() == "Queue · 2"
                            && !text.galley.elided
                            && shape
                                .clip_rect
                                .intersect(screen)
                                .expand(1.5)
                                .contains_rect(rect)
                    });
                    assert!(
                        count_ok,
                        "theme={theme:?} busy={busy} size={size:?}: Queue · 2 missing or clipped"
                    );
                    if let Some(preview) = expect_preview {
                        let preview_ok = out.shapes.iter().any(|shape| {
                            let egui::Shape::Text(text) = &shape.shape else {
                                return false;
                            };
                            let rect = text.visual_bounding_rect();
                            text.galley.text().contains(preview)
                                && !text.galley.elided
                                && shape
                                    .clip_rect
                                    .intersect(screen)
                                    .expand(1.5)
                                    .contains_rect(rect)
                        });
                        assert!(
                            preview_ok,
                            "theme={theme:?} busy={busy} size={size:?}: preview {preview:?} missing or clipped"
                        );
                    }
                    // Verify no horizontal overflow/clipping on any visible text.
                    for shape in &out.shapes {
                        let egui::Shape::Text(text) = &shape.shape else {
                            continue;
                        };
                        let rect = text.visual_bounding_rect();
                        if rect.top() < screen.bottom() && rect.bottom() > screen.top() {
                            assert!(
                                rect.left() >= shape.clip_rect.left() - 1.5
                                    && rect.right() <= shape.clip_rect.right() + 1.5,
                                "theme={theme:?} busy={busy} size={size:?}: horizontal clipping on {:?}: rect={rect:?}, clip={:?}",
                                text.galley.text(),
                                shape.clip_rect
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn task_queue_pill_clear_button_dispatches_stop_all() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let mut frame = eframe::Frame::_new_kittest();
        let mut snap = LiveSessionSnapshot::new(default_models_root(), None, None, false);
        snap.settings.onboarding_completed = true;
        snap.busy = true;
        snap.queued_tasks = vec!["open Blender".into(), "draw a cube".into()];

        let mut app = SkyStrikeApp::new(HudLaunchConfig {
            initial_theme: Some(ThemeChoice::Dark),
            ..Default::default()
        });
        app.session = LiveSessionHandle::start(app.safety_hooks.clone(), snap, false, false);
        let mut rx = app.session.capture_headless_commands();

        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(820.0, 300.0));
        for _ in 0..3 {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    ..Default::default()
                },
                |ui| eframe::App::ui(&mut app, ui, &mut frame),
            );
            out.textures_delta.clear();
            // Craft Floor: must NOT use raw Unicode `×` glyph for the clear button.
            assert!(
                !out.shapes.iter().any(|shape| {
                    matches!(&shape.shape, egui::Shape::Text(text) if text.galley.text() == "×")
                }),
                "task queue clear button must use vector Icon::Close, never raw Unicode ×"
            );
        }
        assert!(
            app.queue_clear_rect.is_positive()
                && app.queue_clear_rect.width() >= 28.0
                && app.queue_clear_rect.height() >= 28.0,
            "vector close clear button should be >= 28x28, got {:?}",
            app.queue_clear_rect
        );
        let pos = app.queue_clear_rect.center();

        for pressed in [true, false] {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events: vec![
                        egui::Event::PointerMoved(pos),
                        egui::Event::PointerButton {
                            pos,
                            button: egui::PointerButton::Primary,
                            pressed,
                            modifiers: egui::Modifiers::NONE,
                        },
                    ],
                    ..Default::default()
                },
                |ui| eframe::App::ui(&mut app, ui, &mut frame),
            );
            out.textures_delta.clear();
        }
        let mut saw_stop_all = false;
        while let Ok(cmd) = rx.try_recv() {
            if matches!(cmd, LiveSessionCommand::StopAll) {
                saw_stop_all = true;
            }
        }
        assert!(
            saw_stop_all,
            "clicking inline × on task queue pill must dispatch LiveSessionCommand::StopAll"
        );
    }

    #[test]
    fn settings_appearance_renders_six_cursor_style_chips_and_dispatches_command() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let mut frame = eframe::Frame::_new_kittest();
        let mut snap = LiveSessionSnapshot::new(default_models_root(), None, None, false);
        snap.settings.onboarding_completed = true;

        let mut app = SkyStrikeApp::new(HudLaunchConfig {
            initial_theme: Some(ThemeChoice::Dark),
            initial_view: Some(StudioView::ModelsSpeech),
            ..Default::default()
        });
        app.session = LiveSessionHandle::start(app.safety_hooks.clone(), snap, false, false);
        let mut rx = app.session.capture_headless_commands();

        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(820.0, 960.0));
        let mut comet_pos = None;
        let mut last_out = None;
        for _ in 0..3 {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    ..Default::default()
                },
                |ui| eframe::App::ui(&mut app, ui, &mut frame),
            );
            out.textures_delta.clear();
            comet_pos = out.shapes.iter().find_map(|shape| {
                let egui::Shape::Text(text) = &shape.shape else {
                    return None;
                };
                let rect = text.visual_bounding_rect();
                (text.galley.text() == "Comet Core"
                    && shape.clip_rect.intersect(screen).contains_rect(rect))
                .then(|| rect.center())
            });
            last_out = Some(out);
        }
        let out = last_out.expect("rendered settings view");
        for style in CursorStyle::ALL {
            assert!(
                out.shapes.iter().any(|shape| {
                    let egui::Shape::Text(text) = &shape.shape else {
                        return false;
                    };
                    text.galley.text() == style.label() && !text.galley.elided
                }),
                "missing cursor style chip {:?}",
                style.label()
            );
        }
        let pos = comet_pos.expect("Comet Core chip position");
        for pressed in [true, false] {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events: vec![
                        egui::Event::PointerMoved(pos),
                        egui::Event::PointerButton {
                            pos,
                            button: egui::PointerButton::Primary,
                            pressed,
                            modifiers: egui::Modifiers::NONE,
                        },
                    ],
                    ..Default::default()
                },
                |ui| eframe::App::ui(&mut app, ui, &mut frame),
            );
            out.textures_delta.clear();
        }
        let mut saw_comet = false;
        while let Ok(cmd) = rx.try_recv() {
            if matches!(
                cmd,
                LiveSessionCommand::SetCursorStyle(CursorStyle::CometCore)
            ) {
                saw_comet = true;
            }
        }
        assert!(
            saw_comet,
            "clicking Comet Core chip must dispatch LiveSessionCommand::SetCursorStyle(CometCore)"
        );
    }

    #[test]
    fn studio_hud_2_wires_ctrl_k_palette_runtime_snapshot_and_spotify_dark_palette() {
        // 1. Live DARK theme palette has zero navy/blue/purple tint and zero Spotify Green.
        let p = palette::for_dark(true);
        for (label, c) in [
            ("canvas", p.canvas),
            ("panel", p.panel),
            ("surface", p.surface),
            ("viewport", p.viewport),
            ("control", p.control),
            ("control_hover", p.control_hover),
            ("control_active", p.control_active),
            ("border", p.border),
            ("border_strong", p.border_strong),
            ("text", p.text),
            ("text_secondary", p.text_secondary),
            ("weak_text", p.weak_text),
        ] {
            assert!(
                crate::spotify_theme::is_strictly_neutral(c),
                "DARK.{label} ({c:?}) must be strictly achromatic neutral"
            );
        }
        assert!(!crate::spotify_theme::is_spotify_green(p.accent));
        assert!(!crate::spotify_theme::is_spotify_green(p.ok_dot));
        assert_eq!(p.accent, crate::spotify_theme::STRIKE_ORANGE);

        // 2. Ctrl+K opens CommandPalette and Arc<RuntimeSnapshot> is lock-free readable.
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let mut frame = eframe::Frame::_new_kittest();
        let mut app = SkyStrikeApp::new(HudLaunchConfig::default());
        assert_eq!(app.runtime_snapshot().revision, 1);

        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(960.0, 640.0));
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![egui::Event::Key {
                    key: Key::K,
                    physical_key: Some(Key::K),
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::COMMAND,
                }],
                ..Default::default()
            },
            |ui| eframe::App::ui(&mut app, ui, &mut frame),
        );
        out.textures_delta.clear();
        assert!(app.palette_open, "Ctrl+K must open CommandPalette");
        assert!(app.command_palette.is_open());

        // 3. TrayHost visibility auto-fallback keeps HUD visible when tray is unavailable.
        app.attach_tray_host(Arc::new(skystrike_core::tray::NoopTrayHost::new()));
        app.tray_visibility.set_desired_place(ShowPlace::Bar);
        assert!(app.tray_visibility().is_fallback_active());
        assert!(app.tray_visibility().is_hud_visible());
    }
}
