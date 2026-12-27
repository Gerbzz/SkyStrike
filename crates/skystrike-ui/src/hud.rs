//! PWDS 2026 Dark-Studio `eframe`/`egui` Voice Companion HUD for SkyStrike (`v0.3.1`):
//! - Calm single-screen Voice Companion with a custom-painted animated Voice Orb, consent-first
//!   one-click ONNX Runtime + Parakeet V3 provisioning, an optional local voice download,
//!   plain-English conversation & action feed, and a clean bottom command composer.
//! - Settings for Voice & Models, AI & Providers, Safety, Workflows and Diagnostics.
//! - Embedded `SkyStrike-128.rgba` window icon + `PWDS-logo.png` About dialog + `--capture OUT.png`
//!   deterministic proof screenshot exporter.

use std::{path::PathBuf, sync::Arc};

use egui::{
    Align, Color32, ColorImage, CornerRadius, Id, Key, KeyboardShortcut, Layout, Margin, Modifiers,
    Pos2, Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, Vec2,
    ViewportCommand,
};
use skyproto::frame::{FrameFlags, Lane, SKYPROTO_HEADER_LEN, SkyProtoFrameHeader};
use skystrike_core::{
    ActionCommand, AgentMode, CoordinateSpace,
    instant::{InstantContext, match_instant},
    parser::LineParser,
    patch::MAX_CHANGED_FRACTION,
    safety::{PermissionMode, SafetyDecision, SafetyGate},
    workflows::{BoundWorkflowStep, bind_workflow, compile_workflow},
};
use skystrike_providers::{
    mcp::{McpApprovalPolicy, McpToolInfo, check_mcp_tool_policy},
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
    overlay::OverlaySession,
    session::{
        LiveSessionCommand, LiveSessionHandle, LiveSessionSnapshot, SessionTurnRecord,
        TurnLatencyMetrics, VoiceSetupState, attribution, engine_name, provider_name,
    },
    theme::{
        Palette, ThemeChoice, apply_studio_visuals, font_body, font_display, font_mono,
        font_semibold, palette, theme_preference,
    },
};

const ICON_RGBA_BYTES: &[u8] = include_bytes!("../../../assets/branding/SkyStrike-128.rgba");
const PWDS_LOGO_PNG: &[u8] = include_bytes!("../../../assets/branding/PWDS-logo.png");
const STAGE_MAX_WIDTH: f32 = 864.0;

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
    Listening,
    Speaking,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
enum BrainTab {
    Favorites,
    Add,
    Instant,
    Provider(ProviderRoute),
}

impl BrainTab {
    fn name(self) -> &'static str {
        match self {
            Self::Favorites => "Favorites",
            Self::Instant => "Instant only",
            Self::Add => "Add provider",
            Self::Provider(r) => provider_name(r),
        }
    }
}

fn rail_items(s: &LiveSessionSnapshot) -> Vec<BrainTab> {
    use ProviderRoute::*;
    let mut tabs = vec![BrainTab::Favorites];
    for route in [
        ChatGptCodex,
        ClaudeCode,
        GeminiCli,
        Ollama,
        LmStudio,
        Vllm,
        OpenAi,
        Anthropic,
        Google,
        OpenRouter,
        DeepSeek,
        AzureOpenAi,
        TrustedRouter,
        VercelGateway,
    ] {
        if s.configured_routes.contains(&route) {
            tabs.push(BrainTab::Provider(route));
        }
    }
    tabs.push(BrainTab::Instant);
    tabs
}

fn initial_tab(s: &LiveSessionSnapshot) -> BrainTab {
    if !model_rows(s, BrainTab::Favorites, "").is_empty() {
        return BrainTab::Favorites;
    }
    if let Some(route) = s
        .selection()
        .route
        .filter(|r| s.configured_routes.contains(r))
    {
        return BrainTab::Provider(route);
    }
    rail_items(s)
        .into_iter()
        .find(|t| matches!(t, BrainTab::Provider(_)))
        .unwrap_or(BrainTab::Instant)
}

fn friendly_name(id: &str) -> String {
    let name = id.rsplit('/').next().unwrap_or(id);
    let mut parts: Vec<_> = name
        .split(['-', '_'])
        .map(|part| match part {
            "gpt" | "vl" | "ai" => part.to_uppercase(),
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

fn suggested(s: &LiveSessionSnapshot, pin: &PinnedModel) -> bool {
    pin.route == ProviderRoute::GeminiCli
        && pin.route.curated_models().contains(&pin.model_id.as_str())
        && !s
            .discovered_models
            .iter()
            .any(|m| m.route == pin.route && m.model_id == pin.model_id)
}

fn model_rows(s: &LiveSessionSnapshot, tab: BrainTab, query: &str) -> Vec<PinnedModel> {
    let query = query
        .trim()
        .to_lowercase()
        .replace("fable-5.2", "fable-5-2")
        .replace("fable 5.2", "fable-5-2");
    let visible = |p: &PinnedModel| {
        s.configured_routes.contains(&p.route)
            && s.in_catalog(p)
            && (!query.is_empty()
                || p.route != ProviderRoute::ChatGptCodex
                || !skystrike_providers::cli_agents::codex_utility(&p.model_id))
    };
    if query.is_empty() && tab == BrainTab::Favorites {
        return s
            .pinned_models
            .iter()
            .filter(|p| visible(p))
            .cloned()
            .collect();
    }
    let mut rows = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for route in rail_items(s) {
        let BrainTab::Provider(r) = route else {
            continue;
        };
        if query.is_empty() && tab != route {
            continue;
        }
        let mut add = |pin: PinnedModel| {
            if !visible(&pin) || !seen.insert((pin.route, pin.model_id.clone())) {
                return;
            }
            if !query.is_empty() {
                let terms = format!(
                    "{} {} {} {}",
                    r.id(),
                    provider_name(r),
                    pin.model_id,
                    friendly_name(&pin.model_id)
                )
                .to_lowercase();
                if !query.split_whitespace().all(|term| terms.contains(term)) {
                    return;
                }
            }
            rows.push(pin);
        };
        if r.env_var_name().is_some() && !r.requires_custom_base_url() {
            for id in r.curated_models() {
                add(model_pin(r, id, s));
            }
        }
        let mut found = false;
        for m in s.discovered_models.iter().filter(|m| m.route == r) {
            found = true;
            add(model_pin(r, &m.model_id, s));
        }
        if (!found && r.is_subscription()) || r == ProviderRoute::GeminiCli {
            for id in r.curated_models() {
                add(model_pin(r, id, s));
            }
        }
        if s.active_model.route == Some(r)
            && let Some(id) = &s.active_model.model_id
        {
            add(PinnedModel {
                route: r,
                model_id: id.clone(),
                base_url: s.active_model.base_url.clone(),
            });
        }
        for pin in s
            .custom_models
            .iter()
            .chain(&s.pinned_models)
            .filter(|p| p.route == r)
        {
            add(pin.clone());
        }
    }
    rows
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
    use ProviderRoute::{ChatGptCodex, ClaudeCode, GeminiCli};
    s.configured_routes = vec![ChatGptCodex, ClaudeCode, GeminiCli];
    for route in [ChatGptCodex, ClaudeCode, GeminiCli] {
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
    let id = ChatGptCodex.default_model();
    s.settings.active_model.route = Some(ChatGptCodex);
    s.settings.active_model.model_id = Some(id.into());
    s.settings.active_model.locality = ModelLocality::Cloud;
    s.settings
        .cloud_consent_destinations
        .push(crate::session::destination(&s.settings.active_model));
    for (route, id) in [
        (ChatGptCodex, id),
        (ClaudeCode, "claude-opus-5-6"),
        (ClaudeCode, "claude-sonnet-5-6"),
        (GeminiCli, "gemini-4-neon"),
        (GeminiCli, "gemini-helium"),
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
        id: 1,
        transcript: "How do I find a word in Notepad?".into(),
        action_summary: "Press Ctrl+F, type the word, then press Enter to jump to the first match."
            .into(),
        attribution_line: attribution(
            "Parakeet V3",
            &format!("ChatGPT Codex / {id}"),
            640.,
            "Microsoft David",
        ),
        commands_executed: 0,
        latency: TurnLatencyMetrics {
            engine_used: "Parakeet V3".into(),
            wire_ms: 640.,
            ..Default::default()
        },
        spoken_reply: Some(
            "Press Ctrl+F, type the word, then press Enter to jump to the first match.".into(),
        ),
        speech: crate::session::SpeechState::Spoken,
        served_model: Some(id.into()),
        path_summary: format!("ChatGPT Codex / {id}"),
    });
}

#[derive(Debug, Clone)]
struct PaletteEntry {
    label: &'static str,
    category: &'static str,
    action: PaletteAction,
}

#[derive(Debug, Clone, Copy)]
enum PaletteAction {
    SwitchView(StudioView),
    SetTheme(ThemeChoice),
    ToggleListening,
    ToggleNumbers,
    OpenAbout,
    CloseApp,
}

#[derive(Default, PartialEq, Eq)]
enum ConfirmationBanner {
    #[default]
    Hidden,
    Undisplayable,
    Painted(u64, u64),
}

/// Root `eframe::App` state implementing PWDS 2026 Dark-Studio UX and SkyStrike Voice Companion.
pub struct SkyStrikeApp {
    view: StudioView,
    theme: ThemeChoice,
    mode: AgentMode,
    permission: PermissionMode,
    private_target: Option<String>,

    // Voice Companion composer & command evaluation
    composer_input: String,
    provider_key_input: String,
    switcher: Option<Switcher>,
    search: String,
    azure_input: String,
    server_input: String,
    custom_id: String,
    key_route: Option<ProviderRoute>,
    add_route: Option<ProviderRoute>,
    anchors: [Rect; 3],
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
    rail: BrainTab,
    focus_search: bool,
    focus_composer: bool,

    // Overlay session
    overlay: OverlaySession,
    overlay_visible: bool,
    banner: ConfirmationBanner,
    reported_prompt: Option<u64>,

    // Live Voice & Desktop Agent Session
    session: LiveSessionHandle,
    private_app_input: String,
    live_tts_phrase: String,

    // Audio & GPU diagnostics
    audio_endpoints: Vec<AudioEndpointInfo>,
    gpu_adapters: Vec<LocalGpuAdapter>,
    vad_silence_threshold_db: f32,
    echo_test_tts: String,
    echo_test_heard: String,
    echo_suppressed_result: Option<bool>,

    // Workflows
    workflow_name: String,
    workflow_source: String,
    workflow_fields: String,
    workflow_output: String,

    // MCP Tools
    sample_mcp_tools: Vec<McpToolInfo>,

    // Branding / Modals / Screenshot proof
    brand_tex: Option<TextureHandle>,
    pwds_tex: Option<TextureHandle>,
    about_open: bool,
    palette_open: bool,
    palette_query: String,
    capture_out: Option<PathBuf>,
    capture_frames: u32,
    screenshot_requested: bool,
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
        let mode = state.mode;
        let permission = state.permission;
        let theme = config.initial_theme.unwrap_or(state.theme);
        let rail = state
            .active_model
            .route
            .map_or(BrainTab::Instant, BrainTab::Provider);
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
        let overlay = OverlaySession::start_virtual(overlay_enabled);
        let sample_mcp_tools = vec![
            McpToolInfo {
                name: "filesystem.read_file".into(),
                description: "Read workspace file contents".into(),
                read_only_hint: true,
            },
            McpToolInfo {
                name: "shell.run_powershell".into(),
                description: "Execute privileged system shell command".into(),
                read_only_hint: false,
            },
            McpToolInfo {
                name: "web.fetch_url".into(),
                description: "Fetch remote HTTPS documentation".into(),
                read_only_hint: true,
            },
        ];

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

        let mut app = Self {
            view,
            theme,
            mode,
            permission,
            private_target,
            composer_input: String::new(),
            provider_key_input: String::new(),
            switcher: (capture && demo == DemoState::Switcher).then_some(Switcher::Brain),
            search: String::new(),
            azure_input: String::new(),
            server_input: String::new(),
            custom_id: String::new(),
            key_route: None,
            add_route: None,
            anchors: [Rect::NOTHING; 3],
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
            rail: if capture && demo == DemoState::Switcher {
                BrainTab::Favorites
            } else {
                rail
            },
            focus_search: false,
            focus_composer: !capture,
            overlay,
            overlay_visible: false,
            banner: ConfirmationBanner::Hidden,
            reported_prompt: None,
            session,
            private_app_input,
            live_tts_phrase: "SkyStrike voice is ready.".into(),
            audio_endpoints,
            gpu_adapters,
            vad_silence_threshold_db: AdaptiveEnergyVad::new(16_000).noise_floor_db(),
            echo_test_tts: "Click Submit to deploy release".into(),
            echo_test_heard: "click submit to deploy".into(),
            echo_suppressed_result: None,
            workflow_name: "deploy-check".into(),
            workflow_source: "[enabled] click 1\ntype {{summary}}\npress Ctrl+Enter".into(),
            workflow_fields: "summary=Release v0.3.1 ready".into(),
            workflow_output: String::new(),
            sample_mcp_tools,
            brand_tex: None,
            pwds_tex: None,
            about_open: false,
            palette_open: false,
            palette_query: String::new(),
            capture_out: config.capture_out,
            capture_frames: 0,
            screenshot_requested: false,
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
                                    BoundWorkflowStep::Action(cmd) => {
                                        crate::session::humanize_command(cmd)
                                    }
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
                    }
                    Err(e) => {
                        self.workflow_output = format!("Missing field: {e}");
                    }
                }
            }
            Err(e) => {
                self.workflow_output = format!("Workflow syntax issue: {e}");
            }
        }
    }

    fn submit_composer(&mut self) {
        let clean = self.composer_input.trim().to_string();
        if clean.is_empty() {
            return;
        }
        self.evaluate_prompt(&clean);
        self.session.send(LiveSessionCommand::SubmitTextTurn(clean));
        self.composer_input.clear();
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
        let palette_chord = KeyboardShortcut::new(Modifiers::CTRL | Modifiers::SHIFT, Key::P);
        let f1_chord = KeyboardShortcut::new(Modifiers::NONE, Key::F1);
        let pressed_palette =
            ctx.input_mut(|i| i.consume_shortcut(&palette_chord) || i.consume_shortcut(&f1_chord));
        if pressed_palette {
            self.palette_open = !self.palette_open;
            if !self.palette_open {
                self.palette_query.clear();
            }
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
        self.overlay.wait_until(deadline);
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

        let snap = self.session.snapshot();
        let prompt_id = snap.pending_confirmation.as_ref().map(|c| c.prompt_id);

        self.show_numbers = snap.show_numbers;
        self.mode = snap.mode;
        self.permission = snap.permission;
        self.private_target = snap.private_target.clone();
        self.overlay_visible = self.show_numbers
            || !snap.pending_annotations.is_empty()
            || snap.pending_confirmation.is_some();
        if self.overlay_enabled {
            let confirmation_context = overlay_confirmation_context(&snap);
            let visible_annotations = visible_overlay_annotations(&snap);
            let visible_badges = visible_overlay_badges(&snap);
            self.overlay.sync_prompt_scene(
                visible_annotations,
                visible_badges,
                &visible_badges
                    .iter()
                    .filter_map(|b| snap.numbers.badge_target(b.index))
                    .collect::<Vec<_>>(),
                snap.busy || snap.listening || snap.speaking || self.overlay_visible,
                prompt_id,
                confirmation_context.as_deref(),
            );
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
            }
            self.palette_open = false;
            self.about_open = false;
            self.close_switcher();
        }
        if prompt_id.is_some() {
            self.view = StudioView::Workspace;
            self.palette_open = false;
            self.about_open = false;
            self.close_switcher();
            self.focus_composer = false;
        }
        for action in self.overlay.drain_actions() {
            use crate::overlay::OverlayAction::*;
            match action {
                StopClicked => self.session.send(LiveSessionCommand::StopAll),
                // Physical F8 keyboard edge is required for confirmation; clicks never approve.
                ConfirmClicked | None | BadgeHit(_) => {}
                BadgeClicked(target) => self.session.send(LiveSessionCommand::ClickBadge(target)),
            }
        }

        let p = palette::for_dark(ctx.global_style().visuals.dark_mode);

        self.render_top_header(ui, p, &snap);

        if self.view == StudioView::Workspace {
            self.render_bottom_composer(ui, p, &snap);
            if prompt_id.is_some() {
                self.close_switcher();
                self.focus_composer = false;
            }
        } else {
            self.composer_rect = Rect::NOTHING;
            self.close_switcher();
        }

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(p.canvas)
                    .inner_margin(Margin::symmetric(16, 8)),
            )
            .show(ui, |ui| {
                if self.view == StudioView::Workspace {
                    if self.switcher != Some(Switcher::Brain) {
                        self.render_companion_stage(ui, p, &snap);
                    }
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
            // "Choose model" can switch from Settings after the composer
            // layout pass. Wait for its real anchor before placing the popup.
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

        self.maybe_capture_proof(&ctx);
    }
}

impl SkyStrikeApp {
    fn render_top_header(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        egui::Panel::top("skystrike-top-bar")
            .frame(
                egui::Frame::new()
                    .fill(p.canvas)
                    .inner_margin(Margin::symmetric(20, 12)),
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
                    let (label, color) = if s.pending_confirmation.is_some() {
                        ("Confirm", p.warn_text)
                    } else if self.safety_hooks.is_aborted() {
                        ("Stopped", p.error_text)
                    } else if s.busy {
                        ("Thinking", p.sky_accent)
                    } else if s.speaking {
                        ("Speaking", p.sky_accent)
                    } else if s.mic_error.is_some() {
                        ("Mic unavailable", p.error_text)
                    } else if s.listening && s.voice_setup.is_ready() {
                        ("Listening", p.accent)
                    } else {
                        ("Ready", p.ok_dot)
                    };
                    ui.add_space(4.);
                    let (dot, _) = ui.allocate_exact_size(Vec2::splat(8.), Sense::hover());
                    ui.painter().circle_filled(dot.center(), 3.5, color);
                    ui.label(
                        RichText::new(label)
                            .font(font_body(13.))
                            .color(p.text_secondary),
                    )
                    .on_hover_text(&s.status_message);
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 16.;
                        let settings = self.view.is_settings();
                        if ui
                            .add_enabled(
                                s.pending_confirmation.is_none(),
                                egui::Button::new(if settings { "Back" } else { "Settings" })
                                    .frame(false),
                            )
                            .clicked()
                        {
                            self.view = if settings {
                                StudioView::Workspace
                            } else {
                                StudioView::ModelsSpeech
                            };
                        }
                        // Drive is an explicit, named choice. Clicking the
                        // selected preview mode never enables desktop input.
                        ui.spacing_mut().item_spacing.x = 4.;
                        let mode = match self.mode {
                            AgentMode::Background => (AgentMode::Background, "Background"),
                            AgentMode::Guide => (AgentMode::Guide, "Guide"),
                            _ if self.private_target.is_some() => {
                                (AgentMode::Background, "Background")
                            }
                            _ => (AgentMode::Drive, "Drive"),
                        };
                        for (mode, label) in [mode, (AgentMode::DryRun, "Dry-Run")] {
                            let active = self.mode == mode;
                            let hint = match mode {
                                AgentMode::DryRun => {
                                    "Preview actions without sending desktop input"
                                }
                                AgentMode::Drive => "Allow real desktop input",
                                _ => "Change advanced modes in Safety",
                            };
                            if quiet_pill_button(ui, p, label, active)
                                .on_hover_text(hint)
                                .clicked()
                                && !active
                            {
                                self.mode = mode;
                                self.evaluate_dsl();
                                self.push_policy_to_session();
                            }
                        }
                        if let Some(target) = &self.private_target {
                            ui.add(egui::Label::new(format!("Private: {target}")).truncate())
                                .on_hover_text(target);
                        }
                    });
                });
            });
    }

    fn render_companion_stage(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        let available = ui.available_rect_before_wrap();
        let rect = Rect::from_center_size(
            available.center(),
            Vec2::new(available.width().min(720.), available.height()),
        );
        let compact = rect.height() < 400.;
        let has_turns = !s.turn_log.is_empty();
        let recede = ui.ctx().animate_bool_with_time_and_easing(
            Id::new("orb-compact"),
            has_turns,
            0.22,
            |t| {
                if t >= 1. {
                    1.
                } else {
                    1. - 2f32.powf(-10. * t)
                }
            },
        );
        let size = if compact {
            88. - 28. * recede
        } else {
            128. - 40. * recede
        };
        let setup = s.setup_visible() || s.voice_setup.is_downloading();
        ui.scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| {
            ui.set_width(rect.width());
            ui.spacing_mut().item_spacing = Vec2::new(8., if compact { 4. } else { 8. });
            let alert = s.provider_notice.is_some()
                || s.hook_error.is_some()
                || s.mic_error.is_some()
                || s.download_error.is_some()
                || s.safe_check
                || s.check_result.is_some();
            let empty_gap = (rect.height()
                - size
                - 44.
                - if setup { 44. } else { 0. }
                - if s.allows(s.selection()) { 0. } else { 64. })
                * 0.5;
            let feed_gap = if alert || s.turn_log.len() > 1 || setup {
                0.
            } else {
                (rect.height() - if compact { 240. } else { 328. }).max(0.) * 0.46
            };
            if s.pending_confirmation.is_none() {
                ui.add_space(if alert {
                    0.
                } else {
                    egui::lerp(empty_gap.max(0.)..=feed_gap, recede)
                });
                ui.vertical_centered(|ui| {
                    let hint = if !s.voice_setup.is_ready() {
                        "Enable local voice to speak, or type below"
                    } else if s.listening {
                        "Click to pause listening"
                    } else if s.hook_error.is_some() {
                        "Click to talk"
                    } else {
                        "Click or hold Right Ctrl to talk"
                    };
                    let orb = paint_voice_orb(ui, p, s, self.safety_hooks.is_aborted(), size);
                    if orb.clicked() {
                        if s.voice_setup.is_ready() {
                            self.toggle_listening(s.listening);
                        } else {
                            self.switcher = Some(Switcher::Listening);
                        }
                    }
                    ui.label(
                        RichText::new(hint)
                            .font(if has_turns {
                                font_body(13.)
                            } else {
                                font_semibold(16.)
                            })
                            .color(if has_turns { p.text_secondary } else { p.text }),
                    );
                    if let Some(progress) = s.voice_setup.progress_fraction() {
                        ui.add(
                            egui::ProgressBar::new(progress)
                                .desired_width(340.)
                                .fill(p.sky_soft)
                                .text(s.voice_setup.summary()),
                        );
                    } else if setup && s.download_error.is_none() {
                        let kind = s
                            .speech_engine
                            .filter(|k| *k != SpeechEngineKind::Whisper)
                            .unwrap_or_default();
                        let bytes =
                            s.remaining_bytes[usize::from(kind == SpeechEngineKind::Moonshine)];
                        let label = if bytes == 0 {
                            "Enable local voice".into()
                        } else {
                            format!("Enable local voice · {:.0} MB", bytes as f64 / 1e6)
                        };
                        if quiet_pill_button(ui, p, &label, true)
                            .on_hover_text(format!(
                                "{} with ONNX Runtime and Silero VAD. Only missing files download.",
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
                    }
                });
                if has_turns {
                    ui.add_space(if compact { 12. } else { 32. });
                }
            }
            if let Some(confirmation) = &s.pending_confirmation {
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
            }

            let latest = s.turn_log.front().map_or(0, |t| t.id);
            let changed = latest != self.last_turn;
            self.last_turn = latest;
            egui::ScrollArea::vertical()
                .id_salt("conversation")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    if changed {
                        ui.scroll_to_cursor(Some(Align::TOP));
                    }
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
                    let turn_error = s.turn_log.front().is_some_and(|turn| {
                        s.provider_notice.as_ref() == Some(&turn.action_summary)
                    });
                    if !turn_error {
                        self.connection_notice(ui, p, s);
                    }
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
                    for (i, turn) in s.turn_log.iter().enumerate() {
                        render_conversation_turn(ui, p, turn, compact);
                        if i == 0 && turn_error {
                            self.connection_notice(ui, p, s);
                        }
                        if i == 0
                            && let Some(thinking) = &s.thinking_summary
                        {
                            ui.label(RichText::new(thinking).color(p.sky_accent));
                            if !s.stream_preview.is_empty() {
                                let preview = s.stream_preview.trim_start();
                                if !preview.starts_with('<') {
                                    let label = if s.mode == AgentMode::DryRun {
                                        "Dry-Run preview (model note)"
                                    } else {
                                        "Model draft"
                                    };
                                    ui.label(format!("{label}: {preview}"));
                                }
                            }
                        }
                    }
                });
        });
    }

    fn anchor(&mut self, r: egui::Response, switcher: Switcher, index: usize) {
        self.anchors[index] = r.rect;
        if r.clicked() {
            let was_open = self.switcher == Some(switcher);
            self.close_switcher();
            if was_open {
                return;
            }
            if switcher == Switcher::Brain {
                self.select_tab(initial_tab(&self.session.snapshot()));
            }
            self.switcher = Some(switcher);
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
    fn select_tab(&mut self, tab: BrainTab) {
        self.rail = tab;
        self.add_route = None;
        self.server_input.clear();
        self.search.clear();
        self.custom_id.clear();
        self.provider_key_input.clear();
        self.focus_search = true;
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
            ui.add(
                egui::Label::new(
                    RichText::new(crate::session::destination(model))
                        .font(font_semibold(13.))
                        .color(p.text),
                )
                .wrap(),
            );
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
                    self.select_tab(initial_tab(s));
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

    fn engine_buttons(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        ui.horizontal_wrapped(|ui| {
            for (kind, left) in [SpeechEngineKind::ParakeetV3, SpeechEngineKind::Moonshine]
                .into_iter()
                .zip(s.remaining_bytes)
            {
                let label = if left > 0 {
                    format!(
                        "Download {} · {:.2} MB",
                        engine_name(kind),
                        left as f64 / 1e6
                    )
                } else {
                    engine_name(kind).to_string()
                };
                let active = !s.text_only && s.actual_engine_label == engine_name(kind);
                if ui
                    .add_enabled_ui(!s.voice_setup.is_downloading(), |ui| {
                        quiet_pill_button(ui, p, &label, active)
                    })
                    .inner
                    .on_hover_text(
                        "Includes missing ONNX Runtime, Silero VAD and speech model files",
                    )
                    .clicked()
                {
                    self.session.send(if left > 0 {
                        LiveSessionCommand::ApproveAndStartVoiceSetup(kind)
                    } else {
                        LiveSessionCommand::SetSpeechEngine(kind)
                    });
                    self.close_switcher();
                }
            }
            if quiet_pill_button(ui, p, "Text only", s.text_only).clicked() {
                self.session.send(LiveSessionCommand::TextOnly);
                self.close_switcher();
            }
        });
    }

    fn render_bottom_composer(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        let compact = ui.ctx().content_rect().height() < 600.;
        let margin = Margin {
            left: 16,
            right: 16,
            top: 4,
            bottom: if compact { 12 } else { 24 },
        };
        egui::Panel::bottom("composer")
            .show_separator_line(false)
            .frame(egui::Frame::new().fill(p.canvas).inner_margin(margin))
            .show(ui, |ui| {
                let width = ui.available_width().min(STAGE_MAX_WIDTH);
                ui.vertical_centered(|ui| {
                    ui.allocate_ui_with_layout(
                        Vec2::new(width, 0.),
                        Layout::top_down(Align::Min),
                        |ui| {
                            ui.set_width(width);
                            let frame = egui::Frame::new()
                                .fill(p.panel)
                                .stroke(Stroke::new(1., p.border))
                                .corner_radius(16)
                                .inner_margin(Margin::symmetric(12, if compact { 8 } else { 12 }));
                            self.composer_rect = frame
                                .show(ui, |ui| {
                                    ui.spacing_mut().item_spacing =
                                        Vec2::new(8., if compact { 4. } else { 12. });
                                    ui.horizontal(|ui| self.composer_input_row(ui, p, s));
                                    self.composer_tools(ui, p, s);
                                })
                                .response
                                .rect;
                        },
                    );
                });
            });
    }

    fn composer_input_row(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        let hint =
            RichText::new("Say or type what you want SkyStrike to do…").color(p.text_secondary);
        let edit = ui.add(
            egui::TextEdit::singleline(&mut self.composer_input)
                .frame(egui::Frame::NONE)
                .font(font_body(15.))
                .hint_text(hint)
                .desired_width(ui.available_width() - 92.),
        );
        if std::mem::take(&mut self.focus_composer) && self.switcher.is_none() {
            edit.request_focus();
        }
        let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let stop =
                (s.busy || s.listening || s.speaking) && self.composer_input.trim().is_empty();
            if stop {
                if primary_button(ui, p, "Stop").clicked() {
                    self.session.send(LiveSessionCommand::StopAll);
                }
            } else if primary_button(ui, &crate::theme::DARK, "Run").clicked() || enter {
                self.close_switcher();
                self.submit_composer();
                edit.request_focus();
            }
        });
    }

    fn composer_tools(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        let model = composer_model(s);
        let mut listening = s.actual_engine_label.trim_end_matches(" INT8").to_string();
        if !s.actual_accelerator_label.is_empty() && listening != "Text only" {
            listening.push_str(" · ");
            listening.push_str(s.actual_accelerator_label.trim_end_matches(" GPU"));
        }
        let voice = s
            .voice_label()
            .trim_start_matches("Microsoft ")
            .split(" Desktop")
            .next()
            .unwrap_or_default();
        let (status, dot) = verification_label(s, p);
        let model_hint = format!(
            "{} · {}\n{status}",
            s.active_model.display_summary(),
            if s.active_model.route.is_some() {
                locality_label(s.active_model.effective_locality())
            } else {
                "Local"
            }
        );
        let tools = [
            (Switcher::Brain, Icon::Dot, dot, model.as_str(), model_hint),
            (
                Switcher::Listening,
                Icon::Mic,
                p.text_secondary,
                listening.as_str(),
                format!(
                    "Listening · {} {}",
                    s.actual_engine_label, s.actual_accelerator_label
                ),
            ),
            (
                Switcher::Speaking,
                Icon::Speaker,
                p.text_secondary,
                voice,
                format!("Speaking · {}", s.voice_label()),
            ),
        ];
        let widths = tools
            .each_ref()
            .map(|t| (measure_text_width(ui, t.3, font_semibold(13.)) + 54.).ceil());
        let total = ui.available_width();
        let separate = total
            < widths.iter().sum::<f32>()
                + if s.target_window_summary.is_some() {
                    304.
                } else {
                    180.
                };
        let voice_limit = widths[2].min(154.);
        let ears_limit = widths[1].min(210.);
        let limits = [
            total - voice_limit - ears_limit - 20.,
            ears_limit,
            voice_limit,
        ];
        ui.horizontal(|ui| {
            for (index, (switcher, glyph, color, text, hint)) in tools.into_iter().enumerate() {
                let response = composer_pill(
                    ui,
                    p,
                    glyph,
                    color,
                    text,
                    limits[index],
                    self.switcher == Some(switcher),
                )
                .on_hover_text(hint);
                self.anchor(response, switcher, index);
            }
            if !separate {
                self.desktop_tools(ui, p, s);
            }
        });
        if separate {
            ui.horizontal(|ui| self.desktop_tools(ui, p, s));
        }
    }

    fn desktop_tools(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 16.;
            let stop = if s.hook_error.is_some() {
                "Stop"
            } else {
                "Esc×2 Stop"
            };
            if ui
                .add(
                    egui::Button::new(
                        RichText::new(stop)
                            .font(font_body(12.))
                            .color(p.text_secondary),
                    )
                    .frame(false),
                )
                .on_hover_text("Cancel input, approval and playback")
                .clicked()
            {
                self.session.send(LiveSessionCommand::StopAll);
            }
            if ui
                .add(
                    egui::Button::new(RichText::new("Numbers").font(font_semibold(13.)).color(
                        if s.show_numbers {
                            p.sky_accent
                        } else {
                            p.text_secondary
                        },
                    ))
                    .selected(s.show_numbers)
                    .frame(s.show_numbers),
                )
                .on_hover_text("Toggle numbered controls on the target window")
                .clicked()
            {
                self.toggle_overlay();
            }
            if let Some(target) = &s.target_window_summary {
                ui.add(
                    egui::Label::new(
                        RichText::new(format!("Target: {target}"))
                            .font(font_body(12.))
                            .color(p.text_secondary),
                    )
                    .truncate(),
                )
                .on_hover_text(target);
            }
        });
    }

    fn render_switcher(&mut self, ctx: &egui::Context, p: &Palette, s: &LiveSessionSnapshot) {
        let Some(kind) = self.switcher else {
            self.switcher_rect = Rect::NOTHING;
            return;
        };
        let (index, title, desired_height) = match kind {
            Switcher::Brain => (0, "Models", 504.0f32),
            Switcher::Listening => (1, "Listening", 324.),
            Switcher::Speaking => (2, "Speaking", 280.),
        };
        let screen = ctx.content_rect().shrink(12.);
        let anchor = self.anchors[index];
        let width = if kind == Switcher::Brain {
            self.composer_rect.width()
        } else {
            self.composer_rect.width().min(540.)
        };
        let bottom = self.composer_rect.top() - 12.;
        let height = desired_height.min(bottom - (screen.top() + 52.));
        let x = if kind == Switcher::Brain {
            self.composer_rect.left()
        } else {
            anchor.left()
        };
        let pos = Pos2::new(
            x.clamp(screen.left(), (screen.right() - width).max(screen.left())),
            bottom - height,
        );
        let popup = egui::Area::new(Id::new(("composer-switcher", kind as u8)))
            .fixed_pos(pos)
            .fade_in(false)
            .movable(false)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                if kind == Switcher::Brain {
                    let (rect, _) =
                        ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
                    self.brain_menu(ui, p, s, rect);
                    return;
                }
                egui::Frame::new()
                    .fill(p.panel)
                    .stroke(Stroke::new(1., p.border))
                    .inner_margin(14)
                    .corner_radius(12)
                    .show(ui, |ui| {
                        ui.set_width((width - 30.).max(220.));
                        ui.set_max_height((height - 28.).max(120.));
                        ui.spacing_mut().item_spacing = Vec2::new(8., 6.);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(title).font(font_display(18.)).color(p.text));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.button("Close").clicked() {
                                    self.close_switcher();
                                }
                            });
                        });
                        {
                            egui::ScrollArea::vertical()
                                .max_height((height - 88.).max(56.))
                                .auto_shrink([false, false])
                                .show(ui, |ui| match kind {
                                    Switcher::Listening => self.listening_menu(ui, p, s),
                                    Switcher::Speaking => self.speaking_menu(ui, p, s),

                                    _ => {}
                                });
                        }
                    });
            });
        self.switcher_rect = popup.response.rect;
        if !egui::Popup::is_any_open(ctx)
            && ctx.input(|i| {
                i.pointer.any_pressed()
                    && i.pointer.interact_pos().is_some_and(|pos| {
                        !popup.response.rect.contains(pos)
                            && !self.anchors.iter().any(|rect| rect.contains(pos))
                    })
            })
        {
            self.close_switcher();
        }
    }

    fn brain_menu(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot, rect: Rect) {
        let panel = ui.painter_at(rect);
        panel.rect(
            rect,
            16.,
            p.panel,
            Stroke::new(1., p.border),
            StrokeKind::Inside,
        );
        let split = rect.left() + 168.;
        panel.vline(split, rect.y_range(), Stroke::new(1., p.border));
        let side = Rect::from_min_max(
            rect.min + Vec2::splat(8.),
            Pos2::new(split - 8., rect.bottom() - 8.),
        );
        let mut left = ui.new_child(
            egui::UiBuilder::new()
                .id_salt("providers")
                .max_rect(side)
                .layout(Layout::top_down(Align::Min)),
        );
        left.spacing_mut().item_spacing.y = 4.;
        egui::ScrollArea::vertical()
            .id_salt("provider-list")
            .max_height(side.height() - 44.)
            .auto_shrink([false, false])
            .show(&mut left, |ui| {
                for tab in rail_items(s) {
                    if self.provider_button(ui, p, tab) {
                        if tab == BrainTab::Instant {
                            self.instant_only();
                        } else {
                            self.select_tab(tab);
                        }
                    }
                }
            });
        if self.provider_button(&mut left, p, BrainTab::Add) {
            self.select_tab(BrainTab::Add);
        }
        let pane = Rect::from_min_max(
            Pos2::new(split + 16., rect.top() + 12.),
            rect.max - Vec2::new(16., 12.),
        );
        let mut right = ui.new_child(
            egui::UiBuilder::new()
                .id_salt("model-pane")
                .max_rect(pane)
                .layout(Layout::top_down(Align::Min)),
        );
        right.set_clip_rect(pane.expand(4.).intersect(rect));
        right.spacing_mut().item_spacing = Vec2::new(8., 8.);
        if self.rail == BrainTab::Add {
            self.add_provider(&mut right, p, s);
            return;
        }
        self.model_panel(&mut right, p, s);
    }

    fn provider_button(&self, ui: &mut egui::Ui, p: &Palette, tab: BrainTab) -> bool {
        let r = click_area(ui, Vec2::new(ui.available_width(), 36.), tab.name());
        let selected = self.rail == tab && self.search.trim().is_empty();
        paint_choice(ui, p, &r, selected);
        let color = if selected { p.sky_accent } else { p.text };
        let symbol = match tab {
            BrainTab::Favorites => Some(Icon::Star(false)),
            BrainTab::Add => Some(Icon::Plus),
            _ => None,
        };
        if let Some(glyph) = symbol {
            icon(
                ui.painter(),
                glyph,
                r.rect.left_center() + Vec2::new(18., 0.),
                1.,
                color,
            );
        }
        ui.painter().text(
            r.rect.left_center() + Vec2::new(if symbol.is_some() { 34. } else { 12. }, 0.),
            egui::Align2::LEFT_CENTER,
            tab.name(),
            font_semibold(13.),
            color,
        );
        r.clicked()
    }

    fn model_panel(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        if self.rail == BrainTab::Instant
            || matches!(self.rail, BrainTab::Provider(r) if !s.configured_routes.contains(&r))
        {
            self.rail = initial_tab(s);
        }
        let compact = ui.available_height() < 440.;
        let wide = ui.available_width() > 500.;
        ui.spacing_mut().button_padding = Vec2::new(if wide { 10. } else { 7. }, 5.);
        ui.spacing_mut().item_spacing =
            Vec2::new(if wide { 8. } else { 4. }, if compact { 4. } else { 8. });
        ui.horizontal(|ui| {
            let search = ui.add_sized(
                [ui.available_width() - 64., 32.],
                egui::TextEdit::singleline(&mut self.search)
                    .hint_text("Search models…")
                    .margin(Margin::symmetric(10, 6)),
            );
            if std::mem::take(&mut self.focus_search) {
                search.request_focus();
            }
            if ui.add(egui::Button::new("Close").frame(false)).clicked() {
                self.close_switcher();
            }
        });
        let rows = model_rows(s, self.rail, &self.search);
        let route = match self.rail {
            BrainTab::Provider(route) if s.configured_routes.contains(&route) => Some(route),
            _ => s
                .active_model
                .route
                .filter(|r| s.configured_routes.contains(r))
                .or_else(|| s.configured_routes.first().copied()),
        };
        let footer = if compact { 96. } else { 116. };
        let available = ui.available_height() - footer;
        let scroll = egui::ScrollArea::vertical()
            .id_salt(("models", self.rail, &self.search))
            .max_height(available.max(48.))
            .auto_shrink([false, false]);
        if rows.is_empty() {
            scroll.show(ui, |ui| {
                ui.add_space(12.);
                let hint = if s.auto_detecting_provider {
                    "Looking for models…"
                } else if s.configured_routes.is_empty() {
                    "Instant commands run on this PC. Select Add provider for other requests."
                } else if !self.search.trim().is_empty() {
                    "No matches. Try another name or enter a custom ID."
                } else if self.rail == BrainTab::Favorites {
                    "Star a model to keep it here."
                } else {
                    "No models found. Refresh or enter a custom ID."
                };
                ui.label(RichText::new(hint).color(p.text_secondary));
            });
        } else {
            // Only resolve locality and draw controls for visible rows. A
            // gateway catalog can contain thousands of IDs.
            let spacing = ui.spacing().item_spacing.y;
            ui.spacing_mut().item_spacing.y = 2.;
            let height = if compact { 44. } else { 56. };
            scroll.show_rows(ui, height, rows.len(), |ui, range| {
                for pin in &rows[range] {
                    self.model_row(ui, p, s, pin, height);
                }
            });
            ui.spacing_mut().item_spacing.y = spacing;
        }
        ui.separator();
        if let Some(route) = route {
            ui.horizontal(|ui| {
                let mut chosen = route;
                if !matches!(self.rail, BrainTab::Provider(_)) || !self.search.trim().is_empty() {
                    egui::ComboBox::from_id_salt("custom-provider")
                        .width(if wide { 140. } else { 116. })
                        .selected_text(provider_name(route))
                        .show_ui(ui, |ui| {
                            for &r in &s.configured_routes {
                                ui.selectable_value(&mut chosen, r, provider_name(r));
                            }
                        });
                    if chosen != route {
                        self.rail = BrainTab::Provider(chosen);
                        self.search.clear();
                    }
                }
                let width = (ui.available_width() - if wide { 112. } else { 100. }).max(80.);
                let edit = ui.add(
                    egui::TextEdit::singleline(&mut self.custom_id)
                        .hint_text("Custom model ID…")
                        .desired_width(width)
                        .margin(Margin::symmetric(8, 5)),
                );
                let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                let pin = model_pin(chosen, self.custom_id.trim(), s);
                let locality = s.model_config(&pin).effective_locality();
                ui.label(
                    RichText::new(locality_label(locality))
                        .font(font_body(12.))
                        .color(p.text_secondary),
                );
                if (ui
                    .add_enabled(!pin.model_id.is_empty(), egui::Button::new("Use"))
                    .clicked()
                    || enter)
                    && !pin.model_id.is_empty()
                {
                    self.session
                        .send(LiveSessionCommand::AddCustomModel(pin.clone()));
                    self.custom_id.clear();
                    self.pick(pin, None);
                }
            });
        }
        ui.horizontal(|ui| {
            let supports = s.active_model.route.is_some_and(|r| {
                r.supports_effort(s.active_model.model_id.as_deref().unwrap_or_default())
            });
            if supports {
                ui.label(
                    RichText::new("Effort")
                        .font(font_body(12.))
                        .color(p.text_secondary),
                );
                for effort in [
                    ReasoningEffort::Low,
                    ReasoningEffort::Medium,
                    ReasoningEffort::High,
                ] {
                    if quiet_pill_button(ui, p, effort_label(effort), s.reasoning_effort == effort)
                        .clicked()
                    {
                        self.session.send(LiveSessionCommand::SetEffort(effort));
                    }
                }
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add_enabled(
                        !s.auto_detecting_provider,
                        egui::Button::new(if s.auto_detecting_provider {
                            "Refreshing…"
                        } else {
                            "Refresh"
                        }),
                    )
                    .clicked()
                {
                    self.session
                        .send(LiveSessionCommand::RefreshDiscoveredModels);
                }
                if s.active_model.route.is_some() {
                    if s.allows(s.selection()) {
                        if ui
                            .add_enabled(
                                s.selection().verification != Verification::Testing && !s.busy,
                                egui::Button::new("Test"),
                            )
                            .on_hover_text(
                                "Check the active model with a short prompt and no desktop context",
                            )
                            .clicked()
                        {
                            self.session
                                .send(LiveSessionCommand::TestActiveModelConnection);
                        }
                    } else if wide || !supports {
                        ui.label(
                            RichText::new("Review sharing below")
                                .font(font_body(12.))
                                .color(p.warn_text),
                        );
                    }
                    let (tiers, color) = verification_tiers(s, p);
                    if let Some(text) =
                        select_fitting_status(ui, ui.available_width(), &tiers, font_body(12.))
                    {
                        ui.label(RichText::new(text).font(font_body(12.)).color(color));
                    }
                }
            });
        });
        if s.allows(s.selection()) {
            ui.label(
                RichText::new(DISCLOSURE)
                    .font(font_body(12.))
                    .color(p.text_secondary),
            );
        } else {
            ui.horizontal_wrapped(|ui| {
                let dest = crate::session::destination(s.selection());
                let text = format!("{DISCLOSURE} {dest}");
                if measure_text_width(ui, &text, font_body(12.)) + 180. < ui.available_width() {
                    ui.label(
                        RichText::new(text)
                            .font(font_body(12.))
                            .color(p.text_secondary),
                    );
                    self.consent_button(ui, s);
                } else {
                    ui.label(
                        RichText::new(
                            "Close the picker to review the destination and allow sharing.",
                        )
                        .font(font_body(12.))
                        .color(p.text_secondary),
                    );
                }
            });
        }
    }

    fn add_provider(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(self.add_route.map_or("Add provider", provider_name))
                    .font(font_semibold(16.)),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Close").clicked() {
                    self.close_switcher();
                }
                if self.add_route.is_some() && ui.button("Back").clicked() {
                    self.select_tab(BrainTab::Add);
                }
            });
        });
        ui.separator();
        egui::ScrollArea::vertical()
            .id_salt(("provider-setup", self.add_route))
            .show(ui, |ui| {
                if let Some(r) = self.add_route {
                    if r.is_local() {
                        ui.label("Enter the server URL on this PC.");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.server_input)
                                .desired_width(300.)
                                .hint_text(r.default_base_url()),
                        );
                        if ui.button("Save server").clicked() {
                            self.session.send(LiveSessionCommand::SetLocalEndpoint(
                                r,
                                self.server_input.clone(),
                            ));
                        }
                    } else {
                        if r.requires_custom_base_url() {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.azure_input)
                                    .desired_width(320.)
                                    .hint_text("Azure HTTPS endpoint"),
                            );
                            if ui.button("Save endpoint").clicked() {
                                self.provider_key_input.clear();
                                self.session.send(LiveSessionCommand::SetAzureEndpoint(
                                    self.azure_input.clone(),
                                ));
                            }
                        }
                        ui.label(
                            RichText::new(DISCLOSURE)
                                .font(font_body(12.))
                                .color(p.text_secondary),
                        );
                        self.inline_setup(ui, p, r, s);
                    }
                    if let Some(message) = &s.provider_notice {
                        ui.label(message);
                    }
                    if s.configured_routes.contains(&r) && ui.button("Choose model").clicked() {
                        self.select_tab(BrainTab::Provider(r));
                    }
                    return;
                }
                for (category, description) in
                    [(0, "CLI sign-in"), (1, "Server URL"), (2, "API key")]
                {
                    for &r in ProviderRoute::ALL {
                        let kind = if r.is_subscription() {
                            0
                        } else if r.is_local() {
                            1
                        } else {
                            2
                        };
                        if kind != category {
                            continue;
                        }
                        let button =
                            click_area(ui, Vec2::new(ui.available_width(), 32.), provider_name(r));
                        paint_choice(ui, p, &button, false);
                        ui.painter().text(
                            button.rect.left_center() + Vec2::new(10., 0.),
                            egui::Align2::LEFT_CENTER,
                            provider_name(r),
                            font_semibold(14.),
                            p.text,
                        );
                        ui.painter().text(
                            button.rect.right_center() - Vec2::new(12., 0.),
                            egui::Align2::RIGHT_CENTER,
                            description,
                            font_body(13.),
                            p.text_secondary,
                        );
                        if button.clicked() {
                            self.add_route = Some(r);
                            self.server_input = s
                                .catalog_base(r)
                                .unwrap_or_else(|| r.default_base_url().into());
                            self.azure_input = s.azure_base_url.clone().unwrap_or_default();
                        }
                    }
                }
            });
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
            if quiet_pill_button(ui, p, &format!("Sign in to {}", provider_name(r)), false)
                .clicked()
            {
                self.session.send(if r == ProviderRoute::ChatGptCodex {
                    LiveSessionCommand::LaunchCodexSignIn
                } else {
                    LiveSessionCommand::LaunchSubscriptionSignIn(r)
                });
            }
        } else if r.env_var_name().is_some() {
            if r == ProviderRoute::AzureOpenAi {
                ui.add(
                    egui::TextEdit::singleline(&mut self.custom_id)
                        .hint_text("Azure deployment ID"),
                );
                self.azure_key_notice(ui, s);
            }
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.provider_key_input)
                        .password(true)
                        .hint_text(format!("Paste {} API key", provider_name(r)))
                        .desired_width(248.),
                );
                if ui.button("Use key").clicked() {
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

    fn model_row(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        s: &LiveSessionSnapshot,
        pin: &PinnedModel,
        height: f32,
    ) {
        let model = s.model_config(pin);
        let locality = model.effective_locality();
        let chosen = s.active_model.route == Some(pin.route)
            && s.active_model.model_id.as_ref() == Some(&pin.model_id)
            && s.active_model.base_url == pin.base_url;
        let pinned = s.pinned_models.contains(pin);
        let (row, _) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), height), Sense::hover());
        if !ui.is_rect_visible(row) {
            return;
        }
        let id = ui.make_persistent_id(("model", &pin.model_id, pin.route, &pin.base_url));
        let mut select = row;
        select.max.x -= 42.;
        let name = friendly_name(&pin.model_id);
        let item = ui
            .interact(select, id, Sense::click())
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        let mut hint = pin_chip_label(pin, locality);
        if pin.route == ProviderRoute::GeminiCli {
            hint.push_str(" · Chat & preview only");
        }
        item.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, &hint));
        let star = ui
            .interact(
                Rect::from_min_max(select.right_top(), row.max),
                id.with("favorite"),
                Sense::click(),
            )
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        let toggle = if pinned {
            "Remove from favorites"
        } else {
            "Add to favorites"
        };
        star.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Button, true, format!("{toggle} · {name}"))
        });
        let painter = ui.painter();
        if chosen || item.hovered() || item.has_focus() {
            painter.rect(
                row.shrink(1.),
                10.,
                if chosen { p.sky_soft } else { p.surface },
                Stroke::new(
                    1.,
                    if chosen || item.has_focus() {
                        p.sky_accent
                    } else {
                        p.border
                    },
                ),
                StrokeKind::Inside,
            );
        }
        if chosen {
            icon(
                painter,
                Icon::Check,
                row.left_center() + Vec2::new(18., 0.),
                1.,
                p.sky_accent,
            );
        }
        let origin = row.left_center() + Vec2::new(36., 0.);
        let label = locality_label(locality);
        let badge = Rect::from_center_size(
            select.right_center() - Vec2::new(36., 0.),
            Vec2::new(
                if locality == ModelLocality::Unknown {
                    68.
                } else {
                    54.
                },
                22.,
            ),
        );
        painter.rect_filled(badge, 11., if chosen { p.panel } else { p.surface });
        painter.text(
            badge.center(),
            egui::Align2::CENTER_CENTER,
            label,
            font_body(12.),
            p.text_secondary,
        );
        let width = badge.left() - origin.x - 12.;
        let show_provider = !self.search.is_empty() || self.rail == BrainTab::Favorites;
        let mut second = if show_provider {
            format!("{} · {}", pin.model_id, provider_name(pin.route))
        } else {
            pin.model_id.clone()
        };
        if suggested(s, pin) {
            second = format!("Suggested · {second}");
        }
        if pin.route == ProviderRoute::GeminiCli {
            second = format!("Chat & preview only · {second}");
        }
        // Only an entirely visible Cloud row can grant sharing on selection.
        // Narrow, mixed and custom rows defer to the wrapped consent prompt.
        let dest = crate::session::destination(&model);
        let endpoint = if pin.route.is_local() || pin.route.requires_custom_base_url() {
            dest.as_str()
        } else {
            dest.split_once(" · ").map_or(dest.as_str(), |(_, url)| url)
        };
        let detail = format!("{second} · {endpoint}");
        let disclosed = if locality == ModelLocality::Cloud
            && !s.allows(&model)
            && ui.clip_rect().contains_rect(select)
            && measure_text_width(ui, &detail, font_body(12.)) + 4. <= width
        {
            second = detail;
            Some(dest)
        } else {
            None
        };
        fit_label(
            ui,
            origin - Vec2::new(0., 9.),
            width,
            &name,
            font_semibold(14.),
            p.text,
        );
        fit_label(
            ui,
            origin + Vec2::new(0., 10.),
            width,
            &second,
            font_body(12.),
            p.text_secondary,
        );
        if star.hovered() || star.has_focus() {
            painter.circle_filled(star.rect.center(), 15., p.control_hover);
        }
        icon(
            painter,
            Icon::Star(pinned),
            star.rect.center(),
            1.1,
            if pinned {
                p.accent_text
            } else {
                p.text_secondary
            },
        );
        if star.on_hover_text(toggle).clicked() {
            self.session
                .send(LiveSessionCommand::TogglePinModel(pin.clone()));
        } else if item
            .on_hover_text(format!("{hint}\n{}", crate::session::destination(&model)))
            .clicked()
        {
            self.pick(pin.clone(), disclosed);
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
            ui.add(
                egui::TextEdit::singleline(&mut self.provider_key_input)
                    .password(true)
                    .hint_text("Paste API key")
                    .desired_width(190.),
            );
            if ui.button("Use key").clicked() {
                self.session.send(LiveSessionCommand::SaveProviderKey {
                    key: std::mem::take(&mut self.provider_key_input),
                    preferred_route: self.key_route,
                    azure_target: self.azure_target(s),
                });
            }
        });
        ui.label(RichText::new("Choose DeepSeek explicitly for a shared sk- prefix. Keys use Windows Credential Manager.").font(font_body(12.)).color(p.weak_text));
        if let Some(route) = self.key_route {
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.custom_id)
                        .hint_text("Exact model or deployment ID"),
                );
                if ui.button("Use model").clicked() && !self.custom_id.trim().is_empty() {
                    let pin = model_pin(route, self.custom_id.trim(), s);
                    self.session
                        .send(LiveSessionCommand::AddCustomModel(pin.clone()));
                    self.custom_id.clear();
                    self.pick(pin, None);
                }
                if ui.button("Remove saved key").clicked() {
                    self.session.send(LiveSessionCommand::ClearProviderKey {
                        route,
                        azure_target: self.azure_target(s),
                    });
                }
            });
        }
        ui.horizontal_wrapped(|ui| {
            for route in [
                ProviderRoute::ChatGptCodex,
                ProviderRoute::ClaudeCode,
                ProviderRoute::GeminiCli,
            ] {
                self.inline_setup(ui, p, route, s);
            }
        });
        ui.collapsing("Custom deployment endpoint", |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.azure_input).hint_text("HTTPS base URL"),
                );
                if ui.button("Use endpoint").clicked() {
                    self.provider_key_input.clear();
                    self.session.send(LiveSessionCommand::SetAzureEndpoint(
                        self.azure_input.clone(),
                    ));
                }
            });
        });
    }

    fn listening_menu(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        self.engine_buttons(ui, p, s);
        if s.voice_downloads_approved
            && ui
                .button(if s.voice_setup.is_downloading() {
                    "Cancel download"
                } else {
                    "Revoke voice download approval"
                })
                .clicked()
        {
            self.session.send(LiveSessionCommand::RevokeVoiceDownloads);
        }
        if ui
            .add_enabled(
                s.whisper_configured,
                egui::Button::new(if s.whisper_configured {
                    "Whisper"
                } else {
                    "Whisper · Requires local Whisper server"
                }),
            )
            .clicked()
        {
            self.session.send(LiveSessionCommand::SetSpeechEngine(
                SpeechEngineKind::Whisper,
            ));
            self.close_switcher();
        }
        ui.horizontal_wrapped(|ui| {
            ui.label("Microphone");
            let selected = s.microphone.as_ref().map_or("System default", |id| {
                self.audio_endpoints
                    .iter()
                    .find(|ep| ep.id == *id)
                    .map_or("Device unavailable", |ep| ep.name.as_str())
            });
            egui::ComboBox::from_id_salt("microphone")
                .selected_text(selected)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(s.microphone.is_none(), "System default")
                        .clicked()
                    {
                        self.session
                            .send(LiveSessionCommand::SelectMicrophone(None));
                    }
                    for ep in self.audio_endpoints.iter().filter(|ep| ep.is_capture) {
                        if ui
                            .selectable_label(Some(&ep.id) == s.microphone.as_ref(), &ep.name)
                            .on_hover_text(&ep.id)
                            .clicked()
                        {
                            self.session
                                .send(LiveSessionCommand::SelectMicrophone(Some(ep.id.clone())));
                        }
                    }
                });
            if ui
                .add_enabled(
                    s.voice_setup.is_ready(),
                    egui::Button::new("Test microphone"),
                )
                .clicked()
            {
                self.session.send(LiveSessionCommand::RunSafeVoiceCheck);
                self.close_switcher();
                self.view = StudioView::Workspace;
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Acceleration");
            for (a, label) in [
                (AcceleratorMode::Auto, "Auto (DirectML)"),
                (AcceleratorMode::CpuOnly, "CPU"),
            ] {
                if quiet_pill_button(ui, p, label, s.accelerator.unwrap_or_default() == a).clicked()
                {
                    self.session.send(LiveSessionCommand::SetAccelerator(a));
                }
            }
            if let Some(ms) = s.last_transcribe_ms {
                ui.label(format!("Last transcription · {ms} ms"));
            }
        });
        ui.label(
            RichText::new(s.voice_setup.summary())
                .font(font_body(12.))
                .color(p.text_secondary),
        );
    }

    fn speaking_menu(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        let mut muted = s.tts_muted;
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
        if s.available_voices.is_empty() {
            ui.label("No Windows voices found.");
        }
        for v in &s.available_voices {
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

    fn render_models_speech_view(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        s: &LiveSessionSnapshot,
    ) {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Appearance").font(font_semibold(14.)));
            let themes = [
                (ThemeChoice::Dark, "Dark"),
                (ThemeChoice::Light, "Light"),
                (ThemeChoice::System, "System"),
            ];
            for (theme, text) in themes {
                if quiet_pill_button(ui, p, text, self.theme == theme).clicked() {
                    self.set_theme(theme);
                }
            }
            let hidden = (s.text_only || s.onboarding_dismissed) && !s.voice_setup.is_ready();
            if hidden
                && quiet_pill_button(ui, p, "Show voice setup", false)
                    .on_hover_text(
                        "Show the voice offer and keep the model, voice and download permissions.",
                    )
                    .clicked()
            {
                self.session.send(LiveSessionCommand::RestartOnboarding);
                self.view = StudioView::Workspace;
            }
        });
        ui.add_space(8.);
        studio_card(ui, p, "Listening", |ui| {
            ui.set_width(ui.available_width());
            self.listening_menu(ui, p, s);
            if let Some(e) = &s.download_error {
                ui.colored_label(p.warn_text, e);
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
        ui.add_space(12.);
        studio_card(ui, p, "Speaking", |ui| {
            ui.set_width(ui.available_width());
            self.speaking_menu(ui, p, s);
            ui.horizontal_wrapped(|ui| {
                ui.text_edit_singleline(&mut self.live_tts_phrase);
                if ui
                    .add_enabled(!s.tts_muted, egui::Button::new("Play sample"))
                    .clicked()
                {
                    self.session
                        .send(LiveSessionCommand::SpeakTest(self.live_tts_phrase.clone()));
                }
            });
        });
    }

    fn render_providers_view(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        studio_card(ui, p, "AI & Providers", |ui| {
            ui.set_width(ui.available_width());
            ui.label(format!(
                "{} · {}",
                s.active_model.display_summary(),
                verification_label(s, p).0
            ));
            self.key_form(ui, p, s);
            for dest in &s.cloud_consent_destinations {
                ui.horizontal_wrapped(|ui| {
                    ui.label(dest);
                    if ui.button("Revoke cloud sharing").clicked() {
                        self.session
                            .send(LiveSessionCommand::RevokeCloudConsent(dest.clone()));
                    }
                });
            }
            if ui.button("Choose model").clicked() {
                self.select_tab(initial_tab(s));
                self.view = StudioView::Workspace;
                self.switcher = Some(Switcher::Brain);
            }
            if ui.button("Refresh models").clicked() {
                self.session
                    .send(LiveSessionCommand::RefreshDiscoveredModels);
            }
            self.connection_notice(ui, p, s);
        });
    }
    fn render_settings_shell(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        snap: &LiveSessionSnapshot,
    ) {
        let avail_w = ui.available_width();
        let content_w = avail_w.min(STAGE_MAX_WIDTH);
        let pad = ((avail_w - content_w) * 0.5).max(0.0);

        egui::ScrollArea::vertical()
            .id_salt("skystrike-settings-scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if pad > 0.0 {
                        ui.add_space(pad);
                    }
                    ui.vertical(|ui| {
                        ui.set_width(content_w);

                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Settings").font(font_display(20.)));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.add(egui::Button::new("About").frame(false)).clicked() {
                                    self.about_open = true;
                                }
                                if ui
                                    .add(egui::Button::new("Commands (F1)").frame(false))
                                    .clicked()
                                {
                                    self.palette_open = true;
                                }
                            });
                        });
                        ui.horizontal_wrapped(|ui| {
                            for &(tab_view, tab_label) in StudioView::SETTINGS_TABS {
                                let active = self.settings_group_for(self.view) == tab_view;
                                if quiet_pill_button(ui, p, tab_label, active).clicked() {
                                    self.view = tab_view;
                                }
                            }
                        });
                        ui.separator();
                        ui.add_space(14.0);
                        match self.view {
                            StudioView::ModelsSpeech | StudioView::VoiceEcho => {
                                self.render_models_speech_view(ui, p, snap);
                                ui.add_space(14.0);
                                ui.collapsing("Audio diagnostics", |ui| {
                                    self.render_voice_diagnostics_section(ui, p, snap)
                                });
                            }
                            StudioView::Providers => self.render_providers_view(ui, p, snap),
                            StudioView::Safety => self.render_safety_view(ui, p, snap),
                            StudioView::Workflows | StudioView::McpTools => {
                                self.render_workflows_view(ui, p);
                                ui.add_space(14.0);
                                self.render_mcp_view(ui, p);
                            }
                            StudioView::SkyProto | StudioView::UiaPrefetch => {
                                self.render_skyproto_view(ui, p, snap);
                                ui.add_space(14.0);
                                self.render_uia_view(ui, p, snap);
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
                .font(font_mono(11.5))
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
            RichText::new("Safety")
                .font(font_display(20.0))
                .color(p.text),
        );
        ui.label(
            RichText::new(format!(
                "Esc×2 hardware kill <= {DOUBLE_ESC_WINDOW_MS} ms  ·  Takeover grace {TAKEOVER_GRACE_MS} ms  ·  SendInput {TYPE_BATCH_UNITS}-UTF16 ({RICHEDIT_CHAR_DELAY_MS} ms RichEdit fallback)"
            ))
            .font(font_body(13.0))
            .color(p.text_secondary),
        );
        ui.add_space(12.0);

        let has_private_target = self
            .private_target
            .as_deref()
            .is_some_and(|t| !t.trim().is_empty());

        studio_card(ui, p, "Execution mode and safety", |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Mode")
                        .font(font_semibold(13.5))
                        .color(p.text),
                );
                for (mode, label) in [
                    (AgentMode::Drive, "Drive (active desktop)"),
                    (AgentMode::Guide, "Guide (no desktop input)"),
                    (AgentMode::Background, "Background (--private APP)"),
                    (AgentMode::DryRun, "Dry-Run (preview)"),
                ] {
                    let enabled = (mode != AgentMode::Background || has_private_target)
                        && (mode != AgentMode::Drive || !has_private_target);
                    let btn = ui
                        .add_enabled_ui(enabled, |ui| {
                            quiet_pill_button(ui, p, label, self.mode == mode)
                        })
                        .inner
                        .on_disabled_hover_text(if mode == AgentMode::Drive {
                            "Clear the private target before enabling Drive"
                        } else {
                            "Enter a target app name (e.g. notepad.exe) to enable Background mode"
                        });
                    if enabled && btn.clicked() {
                        self.mode = mode;
                        self.evaluate_dsl();
                        self.push_policy_to_session();
                    }
                }
            });
            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Confirmation")
                        .font(font_semibold(13.5))
                        .color(p.text),
                );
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
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Target window (--private):")
                        .font(font_body(13.0))
                        .color(p.text_secondary),
                );
                ui.add(
                    egui::TextEdit::singleline(&mut self.private_app_input)
                        .desired_width(180.0)
                        .hint_text("notepad.exe, code.exe..."),
                );
                let can_bind = !self.private_app_input.trim().is_empty();
                if ui
                    .add_enabled_ui(can_bind, |ui| primary_button(ui, p, "Bind app"))
                    .inner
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
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Enter a target app name (e.g. notepad.exe) to enable Background mode",
                    )
                    .font(font_body(12.0))
                    .color(p.weak_text),
                );
            }
        });

        ui.add_space(12.0);
        studio_card(ui, p, "Windows hooks and integrity levels", |ui| {
            let uipi_line = format_uipi_diagnostic_line(
                &check_uipi_for_hwnd(snap.target_hwnd).unwrap_or(UipiCheckResult {
                    caller_rid: 0,
                    target_rid: 0,
                    allowed: false,
                }),
                snap.target_window_summary.is_some(),
            );
            ui.label(RichText::new(uipi_line).font(font_mono(12.0)).color(p.text));
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!(
                        "Aborted: {}  ·  F8 Approvals: {}",
                        self.safety_hooks.is_aborted(),
                        self.safety_hooks.approval_sequence()
                    ))
                    .color(p.text_secondary),
                );
            });
        });

        ui.add_space(12.0);
        studio_card(ui, p, "DSL safety preview", |ui| {
            ui.add(
                egui::TextEdit::multiline(&mut self.dsl_script)
                    .font(egui::TextStyle::Monospace)
                    .desired_rows(4)
                    .desired_width(f32::INFINITY),
            );
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if primary_button(ui, p, "Evaluate safety").clicked() {
                    self.evaluate_dsl();
                }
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
            });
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
    }

    fn render_workflows_view(&mut self, ui: &mut egui::Ui, p: &Palette) {
        ui.label(
            RichText::new("Workflows and tool permissions")
                .font(font_display(20.0))
                .color(p.text),
        );
        ui.add_space(10.0);
        studio_card(ui, p, "Workflow with {{field}} parameters", |ui| {
            ui.horizontal(|ui| {
                ui.label("Name");
                ui.text_edit_singleline(&mut self.workflow_name);
                if primary_button(ui, p, "Compile and bind").clicked() {
                    self.evaluate_workflow();
                }
            });
            ui.add_space(6.0);
            ui.add(
                egui::TextEdit::multiline(&mut self.workflow_source)
                    .font(egui::TextStyle::Monospace)
                    .desired_rows(4)
                    .desired_width(f32::INFINITY),
            );
            ui.add_space(6.0);
            ui.label(
                RichText::new("Fields (key=value)")
                    .font(font_body(12.5))
                    .color(p.text_secondary),
            );
            ui.text_edit_singleline(&mut self.workflow_fields);
            ui.add_space(6.0);
            ui.label(
                RichText::new(&self.workflow_output)
                    .font(font_mono(12.0))
                    .color(p.accent_text),
            );
        });
    }

    fn render_mcp_view(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let policy = McpApprovalPolicy::from_permission(self.permission);
        studio_card(ui, p, "MCP permission examples", |ui| {
            ui.label(
                RichText::new(format!("Example tools using the {policy:?} policy"))
                    .font(font_body(12.5))
                    .color(p.text_secondary),
            );
            ui.add_space(8.0);
            for tool in &self.sample_mcp_tools {
                let res = check_mcp_tool_policy(tool, policy, false);
                let (tag, col) = match res {
                    Ok(()) => ("Permitted", p.ok_dot),
                    Err(skystrike_providers::ProviderError::ConfirmationRequired(_)) => {
                        ("Approval required", p.warn_text)
                    }
                    Err(_) => ("Blocked", p.error_text),
                };
                ui.horizontal(|ui| {
                    status_pill(ui, tag, col, p.surface, col, p.border);
                    ui.label(
                        RichText::new(format!("{} — {}", tool.name, tool.description))
                            .font(font_body(13.0))
                            .color(p.text),
                    );
                });
            }
        });
    }

    fn render_skyproto_view(&mut self, ui: &mut egui::Ui, p: &Palette, snap: &LiveSessionSnapshot) {
        ui.label(
            RichText::new("Engine diagnostics and SkyProto")
                .font(font_display(20.0))
                .color(p.text),
        );
        ui.label(
            RichText::new(
                "24-byte packed headers, str0m Sans-IO WebRTC (48 kHz Opus + 90 kHz H.264 + dcid=0 SCTP), SHM ring/arena, and 64x64 dirty tiles.",
            )
            .font(font_body(13.0))
            .color(p.text_secondary),
        );
        ui.add_space(12.0);

        studio_card(ui, p, "WebRTC media engine", |ui| {
            ui.horizontal(|ui| {
                if primary_button(ui, p, "Test WebRTC loopback").clicked() {
                    self.session.send(LiveSessionCommand::RunWebRtcSelfTest);
                }
                if let Some(summary) = &snap.webrtc_selftest_summary {
                    ui.label(RichText::new(summary).font(font_mono(12.0)).color(p.ok_dot));
                } else {
                    ui.label(
                        RichText::new("Loopback has not been tested yet.")
                            .font(font_body(12.5))
                            .color(p.text_secondary),
                    );
                }
            });
        });
        ui.add_space(12.0);

        studio_card(ui, p, "Transport priority", |ui| {
            let lanes = [
                (
                    Lane::Action,
                    "Lane 3 — Actions, risk checks and cancellation",
                    FrameFlags::PREEMPT,
                ),
                (
                    Lane::Voice,
                    "Lane 0 — 20 ms Opus or PCM16 audio and voice detection",
                    FrameFlags::NONE,
                ),
                (
                    Lane::Uia,
                    "Lane 2 — UI Automation and shared memory updates",
                    FrameFlags::DELTA,
                ),
                (
                    Lane::Visual,
                    "Lane 1 — Changed DXGI tiles and JPEG keyframes",
                    FrameFlags::KEYFRAME,
                ),
            ];
            for (lane, desc, flags) in lanes {
                let hdr = SkyProtoFrameHeader::new(lane, flags, 42, 123_456, 0, 512);
                let mut raw = [0u8; SKYPROTO_HEADER_LEN];
                hdr.encode_into(&mut raw);
                ui.horizontal(|ui| {
                    status_pill(
                        ui,
                        &format!("L{} P{}", lane as u8, lane.priority_rank(flags)),
                        p.accent,
                        p.accent_soft,
                        p.accent_text,
                        p.accent,
                    );
                    ui.label(RichText::new(desc).color(p.text));
                });
                ui.add_space(2.0);
            }
        });
    }

    fn render_uia_view(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        studio_card(ui, p, "Live UI Automation controls", |ui| {
            ui.label(format!("Worker timeout {UIA_WATCHDOG_TIMEOUT_MS} ms · Refresh debounce {WINEVENT_DEBOUNCE_MS} ms"));
            if s.latest_ui_elements.is_empty() {
                ui.label("No live controls available.");
            }
            for (i, e) in s
                .latest_ui_elements
                .iter()
                .enumerate()
                .filter(|(_, e)| !e.is_password)
            {
                ui.label(format!("#{} · {} · {}", i + 1, e.name, e.control_type));
            }
        });
    }
    fn render_command_palette(
        &mut self,
        ctx: &egui::Context,
        p: &Palette,
        snap: &LiveSessionSnapshot,
    ) {
        let entries = [
            PaletteEntry {
                label: if snap.listening {
                    "Pause listening"
                } else {
                    "Start listening"
                },
                category: "Voice",
                action: PaletteAction::ToggleListening,
            },
            PaletteEntry {
                label: "Voice companion",
                category: "View",
                action: PaletteAction::SwitchView(StudioView::Workspace),
            },
            PaletteEntry {
                label: "Voice & Models",
                category: "Settings",
                action: PaletteAction::SwitchView(StudioView::ModelsSpeech),
            },
            PaletteEntry {
                label: "AI & Providers",
                category: "Settings",
                action: PaletteAction::SwitchView(StudioView::Providers),
            },
            PaletteEntry {
                label: "Safety",
                category: "Settings",
                action: PaletteAction::SwitchView(StudioView::Safety),
            },
            PaletteEntry {
                label: "Workflows and MCP",
                category: "Settings",
                action: PaletteAction::SwitchView(StudioView::Workflows),
            },
            PaletteEntry {
                label: "Engine diagnostics",
                category: "Settings",
                action: PaletteAction::SwitchView(StudioView::SkyProto),
            },
            PaletteEntry {
                label: "Toggle numbers",
                category: "Screen",
                action: PaletteAction::ToggleNumbers,
            },
            PaletteEntry {
                label: "Dark theme",
                category: "Appearance",
                action: PaletteAction::SetTheme(ThemeChoice::Dark),
            },
            PaletteEntry {
                label: "Light theme",
                category: "Appearance",
                action: PaletteAction::SetTheme(ThemeChoice::Light),
            },
            PaletteEntry {
                label: "About SkyStrike",
                category: "Help",
                action: PaletteAction::OpenAbout,
            },
            PaletteEntry {
                label: "Quit SkyStrike",
                category: "App",
                action: PaletteAction::CloseApp,
            },
        ];

        let query = self.palette_query.trim().to_ascii_lowercase();
        let filtered: Vec<PaletteEntry> = entries
            .into_iter()
            .filter(|e| query.is_empty() || e.label.to_ascii_lowercase().contains(&query))
            .collect();

        let mut picked: Option<PaletteAction> = None;
        egui::Modal::new(Id::new("skystrike-command-palette")).show(ctx, |ui| {
            ui.set_min_width(440.0);
            ui.label(
                RichText::new("Quick actions")
                    .font(font_semibold(17.0))
                    .color(p.text),
            );
            ui.add_space(6.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.palette_query)
                    .hint_text("Search views, voice controls, or theme...")
                    .desired_width(f32::INFINITY),
            );
            ui.add_space(8.0);
            for entry in &filtered {
                let row = egui::Button::new(
                    RichText::new(format!("{}  ·  {}", entry.category, entry.label))
                        .font(font_body(13.5))
                        .color(p.text),
                )
                .fill(p.panel)
                .stroke(Stroke::new(1.0, p.border))
                .corner_radius(CornerRadius::same(8))
                .min_size(Vec2::new(420.0, 30.0));
                if ui.add(row).clicked() {
                    picked = Some(entry.action);
                }
            }
            ui.add_space(6.0);
            if quiet_pill_button(ui, p, "Close (Esc)", false).clicked() {
                self.palette_open = false;
            }
        });

        if let Some(action) = picked {
            self.palette_open = false;
            self.palette_query.clear();
            match action {
                PaletteAction::SwitchView(v) => self.view = v,
                PaletteAction::SetTheme(t) => self.set_theme(t),
                PaletteAction::ToggleListening => self.toggle_listening(snap.listening),
                PaletteAction::ToggleNumbers => self.toggle_overlay(),
                PaletteAction::OpenAbout => self.about_open = true,
                PaletteAction::CloseApp => ctx.send_viewport_cmd(ViewportCommand::Close),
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

/// Custom-painted animated interactive Voice Orb with geometric microphone mark,
/// live VU audio ripples, download progress ring, and speaking pulse.
#[derive(Clone, Copy)]
enum Icon {
    Star(bool),
    Mic,
    Speaker,
    Chevron,
    Check,
    Plus,
    Dot,
}

fn icon(painter: &egui::Painter, glyph: Icon, center: Pos2, scale: f32, color: Color32) {
    let stroke = Stroke::new(1.5, color);
    let pos = |x, y| center + Vec2::new(x, y) * scale;
    let line = |points: &[(f32, f32)]| {
        painter.add(egui::Shape::line(
            points.iter().map(|&(x, y)| pos(x, y)).collect(),
            stroke,
        ));
    };
    match glyph {
        Icon::Dot => {
            painter.circle_filled(center, 3.5, color);
        }
        Icon::Plus => {
            line(&[(-5., 0.), (5., 0.)]);
            line(&[(0., -5.), (0., 5.)]);
        }
        Icon::Chevron => line(&[(-4., -2.), (0., 2.), (4., -2.)]),
        Icon::Check => line(&[(-5., 0.), (-1.5, 3.5), (5., -4.)]),
        Icon::Star(filled) => {
            let points: Vec<_> = (0..10)
                .map(|i| {
                    let angle =
                        i as f32 * std::f32::consts::TAU / 10. - std::f32::consts::FRAC_PI_2;
                    center + Vec2::angled(angle) * (if i % 2 == 0 { 7. } else { 3.6 }) * scale
                })
                .collect();
            if filled {
                let mut mesh = egui::Mesh::default();
                mesh.colored_vertex(center, color);
                for point in &points {
                    mesh.colored_vertex(*point, color);
                }
                for i in 0..10 {
                    mesh.add_triangle(0, i + 1, (i + 1) % 10 + 1);
                }
                painter.add(mesh);
            }
            painter.add(egui::Shape::closed_line(points, stroke));
        }
        Icon::Mic => {
            painter.rect_stroke(
                Rect::from_center_size(pos(0., -2.), Vec2::new(5., 9.) * scale),
                8.,
                stroke,
                StrokeKind::Middle,
            );
            let arc = (0..=20)
                .map(|i| {
                    let a = i as f32 * std::f32::consts::PI / 20.;
                    pos(5. * a.cos(), 5. * a.sin() - 0.5)
                })
                .collect();
            painter.add(egui::Shape::line(arc, stroke));
            line(&[(0., 4.5), (0., 7.)]);
            line(&[(-2.5, 7.), (2.5, 7.)]);
        }
        Icon::Speaker => {
            line(&[
                (-6., -2.),
                (-3., -2.),
                (0., -5.),
                (0., 5.),
                (-3., 2.),
                (-6., 2.),
                (-6., -2.),
            ]);
            for radius in [3.5, 6.5] {
                painter.add(egui::Shape::line(
                    (0..=10)
                        .map(|i| {
                            let a = (i as f32 - 5.) * 0.15;
                            pos(radius * a.cos(), radius * a.sin())
                        })
                        .collect(),
                    stroke,
                ));
            }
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

fn paint_voice_orb(
    ui: &mut egui::Ui,
    p: &Palette,
    s: &LiveSessionSnapshot,
    aborted: bool,
    size: f32,
) -> egui::Response {
    let label = if s.listening {
        "Pause listening"
    } else if s.voice_setup.is_ready() {
        "Start listening"
    } else {
        "Choose a microphone and speech engine"
    };
    let response = click_area(ui, Vec2::splat(size), label);
    let center = response.rect.center();
    let painter = ui.painter();
    let color = if aborted {
        p.error_text
    } else if s.listening {
        p.accent
    } else {
        p.sky_accent
    };
    let radius = size * 0.35;
    let soft = if s.listening {
        p.accent_soft
    } else {
        p.sky_soft
    };
    painter.circle_filled(center, size * 0.47, soft);
    painter.circle_filled(
        center,
        radius,
        if response.hovered() || response.has_focus() {
            p.control_hover
        } else {
            p.panel
        },
    );
    painter.circle_stroke(center, radius, Stroke::new(1.5, color));
    if s.listening {
        for (i, level) in s.recent_vu_history.iter().enumerate() {
            let dir =
                Vec2::angled(i as f32 * std::f32::consts::TAU / s.recent_vu_history.len() as f32);
            let start = center + dir * (radius + 3.);
            painter.line_segment(
                [
                    start,
                    start + dir * (2. + level.clamp(0., 1.) * size * 0.08),
                ],
                Stroke::new(1.5, color),
            );
        }
    }
    icon(
        painter,
        Icon::Mic,
        center,
        (size / 44.).clamp(1.5, 2.6),
        if s.listening { color } else { p.text },
    );
    response.on_hover_text(label)
}

fn effort_label(level: ReasoningEffort) -> &'static str {
    match level {
        ReasoningEffort::Low => "Low",
        ReasoningEffort::Medium => "Med",
        ReasoningEffort::High => "High",
    }
}

fn composer_model(s: &LiveSessionSnapshot) -> String {
    let model = &s.active_model;
    let (Some(route), Some(id)) = (model.route, model.model_id.as_deref()) else {
        return "Instant only".into();
    };
    let mut text =
        if id.starts_with("gpt-") || id.starts_with("claude-") || id.starts_with("gemini-") {
            friendly_name(id)
        } else {
            id.to_string()
        };
    if route.supports_effort(id) {
        text.push_str(" · ");
        text.push_str(effort_label(s.reasoning_effort));
    }
    text
}

fn paint_choice(ui: &egui::Ui, p: &Palette, r: &egui::Response, active: bool) {
    if active || r.hovered() || r.has_focus() {
        ui.painter().rect(
            r.rect.shrink(1.),
            8.,
            if active { p.sky_soft } else { p.control_hover },
            Stroke::new(
                1.,
                if active || r.has_focus() {
                    p.sky_accent
                } else {
                    p.border
                },
            ),
            StrokeKind::Inside,
        );
    }
}

fn composer_pill(
    ui: &mut egui::Ui,
    p: &Palette,
    glyph: Icon,
    color: Color32,
    text: &str,
    max: f32,
    open: bool,
) -> egui::Response {
    let width = (measure_text_width(ui, text, font_semibold(13.)) + 54.)
        .ceil()
        .min(max);
    let r = click_area(ui, Vec2::new(width, 30.), text);
    let rect = r.rect;
    let fill = if open {
        p.sky_soft
    } else if r.hovered() {
        p.control_hover
    } else {
        p.surface
    };
    let border = if r.has_focus() || open {
        p.sky_accent
    } else {
        p.border
    };
    ui.painter()
        .rect(rect, 15., fill, Stroke::new(1., border), StrokeKind::Inside);
    icon(
        ui.painter(),
        glyph,
        rect.left_center() + Vec2::new(16., 0.),
        1.,
        color,
    );
    fit_label(
        ui,
        rect.left_center() + Vec2::new(29., 0.),
        width - 50.,
        text,
        font_semibold(13.),
        p.text,
    );
    icon(
        ui.painter(),
        Icon::Chevron,
        rect.right_center() - Vec2::new(14., 0.),
        1.,
        p.text_secondary,
    );
    r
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

fn render_conversation_turn(
    ui: &mut egui::Ui,
    p: &Palette,
    turn: &SessionTurnRecord,
    compact: bool,
) {
    ui.with_layout(Layout::right_to_left(Align::TOP), |ui| {
        egui::Frame::new()
            .fill(p.surface)
            .stroke(Stroke::new(1., p.border))
            .corner_radius(14)
            .inner_margin(Margin::symmetric(16, if compact { 8 } else { 12 }))
            .show(ui, |ui| {
                ui.set_max_width(ui.available_width().min(480.));
                ui.label(
                    RichText::new(&turn.transcript)
                        .font(font_body(15.))
                        .color(p.text),
                );
            });
    });
    if turn.action_summary.is_empty() {
        return;
    }
    ui.add_space(if compact { 4. } else { 12. });
    ui.label(
        RichText::new("SkyStrike")
            .font(font_semibold(13.))
            .color(p.text_secondary),
    );
    ui.label(
        RichText::new(&turn.action_summary)
            .font(font_body(15.))
            .color(p.text),
    );
    if let Some(reply) = &turn.spoken_reply
        && reply.trim() != turn.action_summary.trim()
    {
        ui.label(
            RichText::new(format!("Spoke “{reply}”"))
                .font(font_body(13.))
                .color(p.sky_accent),
        );
    }
    let caption = if let Some((_, id)) = turn.path_summary.split_once(" / ") {
        let voice = turn
            .attribution_line
            .rsplit(" · ")
            .next()
            .unwrap_or_default();
        format!(
            "{} · {} · {voice}",
            friendly_name(id),
            turn.latency.engine_used
        )
    } else {
        turn.attribution_line.clone()
    };
    ui.label(
        RichText::new(caption)
            .font(font_body(12.))
            .color(p.weak_text),
    )
    .on_hover_text(&turn.attribution_line);
    ui.add_space(if compact { 12. } else { 24. });
}

fn studio_card<R>(
    ui: &mut egui::Ui,
    p: &Palette,
    title: &str,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) {
    egui::Frame::new()
        .fill(p.panel)
        .stroke(Stroke::new(1.0, p.border))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(16))
        .show(ui, |ui| {
            ui.label(RichText::new(title).font(font_semibold(15.0)).color(p.text));
            ui.add_space(8.0);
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

fn quiet_pill_button(ui: &mut egui::Ui, p: &Palette, label: &str, active: bool) -> egui::Response {
    let fill = if active { p.sky_soft } else { p.surface };
    let border = if active { p.sky_accent } else { p.border };
    let text_col = if active {
        p.sky_accent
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
        .corner_radius(CornerRadius::same(16))
        .min_size(Vec2::new(0.0, 28.0)),
    )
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
    fn compact_picker_opens_add_provider_and_returns_focus_after_selection() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let mut frame = eframe::Frame::_new_kittest();
        let mut app = SkyStrikeApp::new(HudLaunchConfig {
            capture_out: Some("layout-test.png".into()),
            ..Default::default()
        });
        app.capture_out = None;
        let mut render = |app: &mut SkyStrikeApp, events| {
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(640., 480.))),
                    events,
                    ..Default::default()
                },
                |ui| eframe::App::ui(app, ui, &mut frame),
            );
            output.textures_delta.clear();
            assert!(!output.shapes.is_empty());
        };
        for _ in 0..3 {
            render(&mut app, vec![]);
        }
        let mut click = |app: &mut SkyStrikeApp, pos| {
            for pressed in [true, false] {
                render(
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
            for _ in 0..2 {
                render(app, vec![]);
            }
        };
        let model = app.anchors[0].center();
        click(&mut app, model);
        assert_eq!(app.switcher, Some(Switcher::Brain));
        let picker = app.switcher_rect;
        click(&mut app, picker.left_bottom() + Vec2::new(70., -26.));
        assert_eq!(app.rail, BrainTab::Add);
        click(&mut app, picker.min + Vec2::new(80., 146.));
        assert_eq!(app.rail, BrainTab::Provider(ProviderRoute::GeminiCli));
        click(&mut app, picker.min + Vec2::new(280., 66.));
        assert_eq!(app.switcher, None);
        render(&mut app, vec![egui::Event::Text("Type immediately".into())]);
        assert_eq!(app.composer_input, "Type immediately");
    }

    #[test]
    fn composer_and_picker_fit_both_themes_at_all_supported_sizes() {
        for theme in [ThemeChoice::Dark, ThemeChoice::Light] {
            for size in [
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
                            // The popup frame can fit while its disclosure or
                            // bottom controls are clipped by the inner pane.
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
                            let mut expected = vec![
                                "Dry-Run",
                                "Settings",
                                "Run",
                                "David",
                                "Numbers",
                                "Esc×2 Stop",
                            ];
                            if demo == DemoState::Onboarding {
                                expected.extend([
                                    "Enable local voice · 493 MB",
                                    "Instant only",
                                    "Text only",
                                ]);
                            } else {
                                expected.extend([
                                    "GPT-6.3-Astra · Med",
                                    "Parakeet V3 · DirectML",
                                    "Target: Notepad",
                                ]);
                            }
                            if demo == DemoState::Switcher {
                                if size.x == 1280. {
                                    assert!(visible(
                                        "Chat & preview only · Suggested · gemini-4-neon · Gemini CLI · stdio://gemini-cli"
                                    ));
                                }
                                expected.extend([
                                    "Favorites",
                                    "ChatGPT Codex",
                                    "Claude Code",
                                    "Gemini CLI",
                                    "Instant only",
                                    "Add provider",
                                    "Custom model ID…",
                                    "Use",
                                    "Effort",
                                    "Test",
                                    "Refresh",
                                    DISCLOSURE,
                                ]);
                            } else if demo == DemoState::Onboarding {
                                expected.push("Enable local voice to speak, or type below");
                            } else {
                                expected.push("Click or hold Right Ctrl to talk");
                            }
                            for label in expected {
                                assert!(
                                    visible(label),
                                    "{demo:?} {theme:?} {size:?}: missing or clipped {label}"
                                );
                            }
                        }
                    }
                    let [brain, ears, voice] = app.anchors;
                    for rect in [brain, ears, voice, app.composer_rect] {
                        assert!(
                            rect.is_positive() && rect.is_finite() && screen.contains_rect(rect),
                            "{demo:?} {theme:?} {screen:?} {rect:?}"
                        );
                    }
                    assert!(brain.right() < ears.left() && ears.right() < voice.left());
                    for trigger in [brain, ears, voice] {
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
                            screen.contains_rect(app.switcher_rect)
                                && app.switcher_rect.bottom() <= app.composer_rect.top() - 8.,
                            "switcher {:?} overlapped composer {:?} at {size:?}",
                            app.switcher_rect,
                            app.composer_rect
                        );
                        assert!(
                            (app.switcher_rect.left() - app.composer_rect.left()).abs() <= 2.0,
                            "switcher {:?} not stage-aligned with brain {:?} at {size:?}",
                            app.switcher_rect,
                            brain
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
        let favorites = model_rows(&s, BrainTab::Favorites, "");
        assert_eq!(favorites, s.pinned_models);
        let orphan = model_pin(ProviderRoute::GeminiCli, "retired-snapshot", &s);
        s.settings.pinned_models.push(orphan.clone());
        assert_eq!(
            model_rows(&s, BrainTab::Instant, "snapshot gemini"),
            [orphan]
        );
        assert_eq!(
            model_rows(&s, BrainTab::Favorites, "gemini-4-custom"),
            [custom]
        );
        let claude = model_rows(&s, BrainTab::Provider(ProviderRoute::ClaudeCode), "");
        assert_eq!(
            claude.len(),
            ProviderRoute::ClaudeCode.curated_models().len()
        );
        assert_eq!(claude[0].model_id, "claude-opus-5-6");
        let all = model_rows(&s, BrainTab::Instant, "gemini");
        assert!(all.iter().all(|p| p.route == ProviderRoute::GeminiCli));
        assert!(all.iter().any(|p| p.model_id == "gemini-4-neon"));
        assert!(all.iter().any(|p| p.model_id == "gemini-helium"));
        assert_eq!(
            rail_items(&s).iter().map(|t| t.name()).collect::<Vec<_>>(),
            [
                "Favorites",
                "ChatGPT Codex",
                "Claude Code",
                "Gemini CLI",
                "Instant only"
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
            assert!(
                !model_rows(&s, BrainTab::Provider(ProviderRoute::ChatGptCodex), "")
                    .iter()
                    .any(|p| p.model_id == id)
            );
            assert_eq!(model_rows(&s, BrainTab::Favorites, id)[0].model_id, id);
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
        let tab = BrainTab::Provider(route);
        let pin = model_pin(route, "my-model", &s);
        s.settings.pinned_models.push(pin.clone());
        s.settings.custom_models.push(pin.clone());
        assert!(!rail_items(&s).contains(&tab));
        assert!(model_rows(&s, BrainTab::Favorites, "").is_empty());
        assert!(model_rows(&s, tab, "my-model").is_empty());
        s.configured_routes.push(route);
        assert_eq!(model_rows(&s, tab, ""), [pin]);
        s.settings
            .local_endpoints
            .insert(route, "http://localhost:9876/v1".into());
        assert!(model_rows(&s, BrainTab::Favorites, "").is_empty());
        assert!(model_rows(&s, tab, "my-model").is_empty());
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
                model_rows(&s, BrainTab::Favorites, q)
                    .iter()
                    .any(|p| p.model_id == "claude-fable-5-2")
            );
        }
        for id in [
            "gemini-4-neon",
            "gemini-4-carbon",
            "gemini-4-hydrogen",
            "gemini-helium",
        ] {
            let pin = model_pin(ProviderRoute::GeminiCli, id, &s);
            assert!(model_rows(&s, BrainTab::Provider(pin.route), "").contains(&pin));
            assert!(suggested(&s, &pin));
        }
        assert!(!suggested(
            &s,
            &model_pin(ProviderRoute::GeminiCli, "gemini-3.8-flash", &s)
        ));
    }
}
