//! PWDS 2026 Dark-Studio `eframe`/`egui` Voice Companion HUD for SkyStrike (`v0.3.1`):
//! - Calm single-screen Voice Companion with a custom-painted animated Voice Orb, consent-first
//!   one-click ONNX Runtime + Parakeet V3 provisioning, friendly inline AI onboarding,
//!   plain-English conversation & action feed, and a clean bottom command composer.
//! - Quiet top-bar `Settings` drawer housing Voice & Models, AI & Keys, Safety & Privacy,
//!   Workflows & Tools, and Diagnostics (SkyProto 4-Lane Fabric & UIA Prefetch).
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
const STAGE_MAX_WIDTH: f32 = 740.0;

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
        (Self::ModelsSpeech, "Voice and models"),
        (Self::Providers, "AI and keys"),
        (Self::Safety, "Safety and privacy"),
        (Self::Workflows, "Workflows"),
        (Self::SkyProto, "Diagnostics"),
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Workspace => "Voice companion",
            Self::SkyProto => "Diagnostics",
            Self::UiaPrefetch => "UI inspector",
            Self::VoiceEcho => "Audio and echo",
            Self::ModelsSpeech => "Voice and models",
            Self::Providers => "AI and keys",
            Self::Safety => "Safety and privacy",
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
    Keys,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
enum BrainTab {
    Favorites,
    Instant,
    Provider(ProviderRoute),
}

impl BrainTab {
    fn name(self) -> &'static str {
        match self {
            Self::Favorites => "Favorites",
            Self::Instant => "Instant commands only",
            Self::Provider(r) => provider_name(r),
        }
    }
}

fn rail_items(s: &LiveSessionSnapshot) -> Vec<(BrainTab, &'static str)> {
    use BrainTab::Provider;
    use ProviderRoute::*;
    let mut entries = vec![
        (BrainTab::Favorites, "★"),
        (BrainTab::Instant, "⚡"),
        (Provider(ChatGptCodex), "CDX"),
        (Provider(ClaudeCode), "CLD"),
        (Provider(GeminiCli), "GEM"),
        (Provider(Ollama), "OLL"),
        (Provider(LmStudio), "LMS"),
        (Provider(Vllm), "vLL"),
        (Provider(OpenAi), "OAI"),
        (Provider(Anthropic), "ANT"),
        (Provider(Google), "GMI"),
        (Provider(OpenRouter), "OR"),
        (Provider(DeepSeek), "DS"),
    ];
    if crate::session::valid_azure(s.azure_base_url.as_deref()) {
        entries.push((Provider(AzureOpenAi), "AZ"));
    }
    for (r, label) in [(TrustedRouter, "TR"), (VercelGateway, "VER")] {
        if s.configured_routes.contains(&r) || s.selection().route == Some(r) {
            entries.push((Provider(r), label));
        }
    }
    entries
}

fn friendly_name(id: &str) -> String {
    match id {
        "claude-sonnet-4-6" => "Claude Sonnet 4.6".into(),
        "claude-opus-4-6" => "Claude Opus 4.6".into(),
        "claude-haiku-4-5-20251001" => "Claude Haiku 4.5".into(),
        "sonnet" => "Claude Sonnet · alias".into(),
        "opus" => "Claude Opus · alias".into(),
        "haiku" => "Claude Haiku · alias".into(),
        _ => id
            .rsplit('/')
            .next()
            .unwrap_or(id)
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
            .collect::<Vec<_>>()
            .join(" "),
    }
}

fn model_rows(s: &LiveSessionSnapshot, tab: BrainTab, query: &str) -> Vec<PinnedModel> {
    let query = query.trim().to_lowercase();
    if query.is_empty() && tab == BrainTab::Favorites {
        return s.pinned_models.clone();
    }
    let mut rows = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for &r in ProviderRoute::ALL {
        if r.requires_custom_base_url() && !crate::session::valid_azure(s.azure_base_url.as_deref())
        {
            continue;
        }
        if query.is_empty() && tab != BrainTab::Provider(r) {
            continue;
        }
        let mut add = |pin: PinnedModel| {
            if !seen.insert((pin.route, pin.model_id.clone(), pin.base_url.clone())) {
                return;
            }
            if !query.is_empty() {
                let terms = format!(
                    "{} {} {} {} {}",
                    r.display_name(),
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
        for cfg in [&s.active_model, s.selection()] {
            if cfg.route == Some(r)
                && let Some(id) = &cfg.model_id
            {
                add(PinnedModel {
                    route: r,
                    model_id: id.clone(),
                    base_url: cfg.base_url.clone(),
                })
            }
        }
        for pin in s
            .custom_models
            .iter()
            .chain(&s.pinned_models)
            .filter(|p| p.route == r)
        {
            add(pin.clone());
        }
        for m in s.discovered_models.iter().filter(|m| m.route == r) {
            add(model_pin(r, &m.model_id, s));
        }
        for id in r.curated_models() {
            add(model_pin(r, id, s));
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
    s.configured_routes = vec![ProviderRoute::Ollama, ProviderRoute::OpenAi];
    s.discovered_models = ProviderRoute::Ollama
        .curated_models()
        .iter()
        .map(|m| DiscoveredModel {
            route: ProviderRoute::Ollama,
            model_id: m.to_string(),
            owned_by: None,
            locality: ModelLocality::Local,
            remote_origin: None,
        })
        .collect();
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
    s.settings.active_model.route = Some(ProviderRoute::Ollama);
    s.settings.active_model.model_id = Some(ProviderRoute::Ollama.default_model().into());
    s.settings.active_model.locality = ModelLocality::Local;
    if demo == DemoState::Switcher {
        let route = ProviderRoute::ClaudeCode;
        s.settings.active_model.route = Some(route);
        s.settings.active_model.model_id = Some(route.default_model().into());
        s.settings.active_model.locality = ModelLocality::Cloud;
        s.configured_routes
            .extend([route, ProviderRoute::ChatGptCodex, ProviderRoute::GeminiCli]);
        s.settings
            .cloud_consent_destinations
            .push(crate::session::destination(&s.settings.active_model));
        s.settings
            .pinned_models
            .push(model_pin(route, route.default_model(), s));
    }
    s.settings.active_model.served_model = s.settings.active_model.model_id.clone();
    s.settings.active_model.verification = Verification::Verified {
        latency_ms: 82,
        verified_at_epoch_s: now_epoch_secs(),
    };
    for route in [ProviderRoute::Ollama, ProviderRoute::OpenAi] {
        let id = if route.is_local() {
            "llama3.2:3b"
        } else {
            route.default_model()
        };
        s.settings.pinned_models.push(PinnedModel {
            route,
            model_id: id.into(),
            base_url: None,
        });
    }
    s.target_window_summary = Some("Notepad".into());
    s.last_transcribe_ms = Some(64);
    s.turn_log.push_back(SessionTurnRecord {
        id: 1,
        transcript: "Scroll down".into(),
        action_summary: "Dry-Run: would scroll down".into(),
        attribution_line: attribution(
            "Parakeet V3",
            "Instant local command",
            0.,
            "Microsoft David",
        ),
        commands_executed: 0,
        latency: TurnLatencyMetrics::default(),
        spoken_reply: Some("Dry-Run: would scroll down".into()),
        speech: crate::session::SpeechState::Spoken,
        served_model: None,
        path_summary: "Instant local command".into(),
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

/// Root `eframe::App` state implementing PWDS 2026 Dark-Studio UX and SkyStrike Voice Companion.
pub struct SkyStrikeApp {
    view: StudioView,
    theme: ThemeChoice,
    mode: AgentMode,
    permission: PermissionMode,
    private_target: Option<String>,

    // Voice Companion composer & command evaluation
    composer_input: String,
    onboarding_key_input: String,
    switcher: Option<Switcher>,
    search: String,
    azure_input: String,
    custom_id: String,
    key_route: Option<ProviderRoute>,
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

    // Overlay session
    overlay: OverlaySession,
    overlay_visible: bool,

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
            onboarding_key_input: String::new(),
            switcher: (capture && demo == DemoState::Switcher).then_some(Switcher::Brain),
            search: String::new(),
            azure_input: String::new(),
            custom_id: String::new(),
            key_route: None,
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
            rail,
            focus_search: false,
            overlay,
            overlay_visible: false,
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
                    "Natural language request — requires a verified AI brain".to_string();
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
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.shutdown();
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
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
            self.overlay.sync_scene(
                visible_annotations,
                visible_badges,
                &visible_badges
                    .iter()
                    .filter_map(|b| snap.numbers.badge_target(b.index))
                    .collect::<Vec<_>>(),
                snap.busy || snap.listening || snap.speaking || self.overlay_visible,
                snap.pending_confirmation.is_some(),
                confirmation_context.as_deref(),
            );
            if snap.busy || snap.listening || snap.speaking || self.overlay_visible {
                ctx.request_repaint_after(std::time::Duration::from_millis(40));
            }
        }
        if ctx.input(|i| i.key_pressed(Key::Escape)) {
            if snap.pending_confirmation.is_some() {
                self.session
                    .send(LiveSessionCommand::CancelPendingConfirmation);
            }
            self.switcher = None;
        }
        for action in self.overlay.drain_actions() {
            use crate::overlay::OverlayAction::*;
            match action {
                StopClicked => self.session.send(LiveSessionCommand::StopAll),
                // Physical F8 keyboard edge is required for confirmation; clicks never approve.
                ConfirmClicked | None | BadgeClicked(_) => {}
                TargetClicked(target) => self.session.send(LiveSessionCommand::ClickBadge(target)),
            }
        }

        let p = palette::for_dark(ctx.global_style().visuals.dark_mode);

        self.render_top_header(ui, p, &snap);

        if self.view == StudioView::Workspace {
            self.render_bottom_composer(ui, p, &snap);
        }

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(p.canvas)
                    .inner_margin(Margin::symmetric(16, 8)),
            )
            .show(ui, |ui| {
                if self.view == StudioView::Workspace {
                    self.render_companion_stage(ui, p, &snap);
                } else {
                    self.render_settings_shell(ui, p, &snap);
                }
            });

        if self.view == StudioView::Workspace {
            self.render_switcher(&ctx, p, &snap);
        } else {
            self.switcher = None;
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
    fn render_top_header(&mut self, ui: &mut egui::Ui, p: &Palette, snap: &LiveSessionSnapshot) {
        egui::Panel::top("skystrike-top-bar")
            .frame(
                egui::Frame::new()
                    .fill(p.panel)
                    .inner_margin(Margin::symmetric(18, 10))
                    .stroke(Stroke::new(1.0, p.border)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if let Some(tex) = &self.brand_tex {
                        ui.add(egui::Image::new(tex).fit_to_exact_size(Vec2::splat(24.0)));
                        ui.add_space(4.0);
                    }
                    ui.label(
                        RichText::new("SkyStrike")
                            .font(font_semibold(16.0))
                            .color(p.text),
                    );
                    ui.add_space(8.0);

                    let (pill_label, dot_color, pill_bg, pill_border) =
                        self.header_status_badge(p, snap);
                    status_pill(
                        ui,
                        &pill_label,
                        dot_color,
                        pill_bg,
                        p.text_secondary,
                        pill_border,
                    );

                    if self.mode == AgentMode::Background
                        && let Some(target) = &self.private_target
                        && ui.available_width() > 740.
                    {
                        ui.add_space(6.0);
                        status_pill(
                            ui,
                            &format!("Private: {target}"),
                            p.accent,
                            p.accent_soft,
                            p.accent_text,
                            p.accent,
                        );
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let settings_label = if self.view.is_settings() {
                            "Back"
                        } else {
                            "Settings"
                        };
                        let settings_active = self.view.is_settings();
                        let settings_btn = egui::Button::new(
                            RichText::new(settings_label)
                                .font(font_semibold(13.0))
                                .color(if settings_active {
                                    p.accent_text
                                } else {
                                    p.text
                                }),
                        )
                        .fill(if settings_active {
                            p.accent_soft
                        } else {
                            p.surface
                        })
                        .stroke(Stroke::new(
                            1.0,
                            if settings_active { p.accent } else { p.border },
                        ))
                        .corner_radius(CornerRadius::same(8))
                        .min_size(Vec2::new(78.0, 30.0));
                        if ui.add(settings_btn).clicked() {
                            self.view = if self.view.is_settings() {
                                StudioView::Workspace
                            } else {
                                StudioView::ModelsSpeech
                            };
                        }

                        ui.add_space(4.0);
                        let theme_label = match self.theme {
                            ThemeChoice::Dark => "Dark",
                            ThemeChoice::Light => "Light",
                            ThemeChoice::System => "System",
                        };
                        if quiet_pill_button(ui, p, theme_label, false)
                            .on_hover_text("Switch Dark / Light / System theme")
                            .clicked()
                        {
                            self.set_theme(match self.theme {
                                ThemeChoice::Dark => ThemeChoice::Light,
                                ThemeChoice::Light => ThemeChoice::System,
                                ThemeChoice::System => ThemeChoice::Dark,
                            });
                        }

                        ui.add_space(4.0);
                        if ui.available_width() > 280. {
                            let speak_label = if snap.tts_muted {
                                "Muted"
                            } else {
                                "Speak back"
                            };
                            if quiet_pill_button(ui, p, speak_label, !snap.tts_muted)
                                .on_hover_text("Toggle two-way spoken replies")
                                .clicked()
                            {
                                self.session
                                    .send(LiveSessionCommand::SetTtsMuted(!snap.tts_muted));
                            }

                            ui.add_space(4.0);
                        }
                        let dry_run = self.mode == AgentMode::DryRun;
                        if quiet_pill_button(
                            ui,
                            p,
                            match self.mode {
                                AgentMode::Drive => "Drive",
                                AgentMode::Background => "Background",
                                AgentMode::Guide => "Guide",
                                AgentMode::DryRun => "Dry-Run",
                            },
                            dry_run,
                        )
                        .on_hover_text("Preview actions safely without moving mouse or keyboard")
                        .clicked()
                        {
                            self.mode = if dry_run {
                                AgentMode::Drive
                            } else {
                                AgentMode::DryRun
                            };
                            self.evaluate_dsl();
                            self.push_policy_to_session();
                        }
                    });
                });
            });
    }

    fn header_status_badge(
        &self,
        p: &Palette,
        snap: &LiveSessionSnapshot,
    ) -> (String, Color32, Color32, Color32) {
        if snap.speaking {
            return ("Speaking".into(), p.sky_accent, p.surface, p.border);
        }
        if snap.mic_error.is_some() {
            return ("Mic unavailable".into(), p.error_text, p.surface, p.border);
        }
        if snap.pending_confirmation.is_some() {
            return ("Confirm".into(), p.warn_text, p.surface, p.border);
        }
        if snap.busy {
            return ("Working".into(), p.sky_accent, p.surface, p.border);
        }
        if self.safety_hooks.is_aborted() {
            return ("Stopped".into(), p.error_text, p.surface, p.error_text);
        }
        if snap.listening && snap.voice_setup.is_ready() {
            return (
                if snap.vad_speech_active {
                    "Hearing you".into()
                } else {
                    "Listening".into()
                },
                p.accent,
                p.accent_soft,
                p.accent,
            );
        }
        if snap.voice_setup.is_downloading() {
            let pct = snap
                .voice_setup
                .progress_fraction()
                .map(|f| (f * 100.0).round() as u32)
                .unwrap_or(0);
            return (
                format!("Setting up voice {pct}%"),
                p.sky_accent,
                p.sky_soft,
                p.sky_accent,
            );
        }
        if matches!(snap.voice_setup, VoiceSetupState::NeedsDownload { .. }) {
            return ("Voice setup".into(), p.sky_accent, p.sky_soft, p.sky_accent);
        }
        if matches!(snap.voice_setup, VoiceSetupState::Failed { .. }) {
            return ("Text ready".into(), p.warn_text, p.surface, p.border);
        }
        ("Ready".into(), p.ok_dot, p.surface, p.border)
    }

    fn render_companion_stage(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        let mut rect = ui.available_rect_before_wrap();
        rect = Rect::from_center_size(
            rect.center(),
            Vec2::new(rect.width().min(STAGE_MAX_WIDTH), rect.height()),
        );
        let compact = rect.height() < 540.;
        ui.scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| {
            ui.set_width(rect.width());
            ui.spacing_mut().item_spacing = Vec2::new(8., if compact { 5. } else { 8. });
            let title = if s.listening {
                "Listening"
            } else if s.voice_setup.is_downloading() {
                "Setting up voice"
            } else if s.voice_setup.is_ready() {
                "Click to talk"
            } else {
                "Set up voice"
            };
            let hint = if s.listening {
                "Click to pause"
            } else if s.voice_setup.is_ready() && s.hook_error.is_none() {
                "Hold Right Ctrl to speak"
            } else {
                "You can type anytime"
            };
            let small = compact || s.setup_visible();
            let orb = if small {
                ui.horizontal(|ui| {
                    ui.add_space((ui.available_width() - 235.) * 0.5);
                    let r = paint_voice_orb(
                        ui,
                        p,
                        s,
                        self.safety_hooks.is_aborted(),
                        if compact { 70. } else { 88. },
                    );
                    ui.vertical(|ui| {
                        ui.add_space(if compact { 12. } else { 21. });
                        ui.label(RichText::new(title).font(font_display(18.)).color(p.text));
                        ui.label(
                            RichText::new(hint)
                                .font(font_body(12.))
                                .color(p.text_secondary),
                        );
                    });
                    r
                })
                .inner
            } else {
                ui.vertical_centered(|ui| {
                    let r = paint_voice_orb(ui, p, s, self.safety_hooks.is_aborted(), 108.);
                    ui.label(RichText::new(title).font(font_display(21.)).color(p.text));
                    ui.label(
                        RichText::new(hint)
                            .font(font_body(13.))
                            .color(p.text_secondary),
                    );
                    ui.add_space(4.);
                    r
                })
                .inner
            };
            if orb.clicked() {
                if s.voice_setup.is_ready() {
                    self.toggle_listening(s.listening);
                } else {
                    self.switcher = Some(Switcher::Listening);
                }
            }
            self.stack(ui, p, s, compact);
            if let Some(confirmation) = &s.pending_confirmation {
                ui.horizontal(|ui| {
                    let target = overlay_confirmation_context(s).unwrap_or_default();
                    let prompt = format!(
                        "Confirm: {target} — Press physical F8 to run once, or Esc to cancel"
                    );
                    let short = if target.chars().count() > 32 {
                        format!("{}…", target.chars().take(31).collect::<String>())
                    } else {
                        target
                    };
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!(
                                "Confirm: {short} — Press physical F8 to run once, or Esc to cancel"
                            ))
                            .font(font_semibold(13.))
                            .color(p.warn_text),
                        )
                        .wrap(),
                    )
                    .on_hover_text(format!("{prompt}\n{}", confirmation.reason));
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
                    self.connection_notice(ui, p, s);
                    if let Some(progress) = s.voice_setup.progress_fraction() {
                        ui.add(
                            egui::ProgressBar::new(progress)
                                .fill(p.sky_soft)
                                .text(s.voice_setup.summary()),
                        );
                    }
                    if let Some(e) = &s.download_error {
                        ui.horizontal_wrapped(|ui| {
                            ui.colored_label(p.warn_text, e);
                            if ui.button("Retry setup").clicked() {
                                self.session.send(LiveSessionCommand::RetryVoiceSetup);
                            }
                        });
                    }
                    if s.setup_visible() {
                        self.onboarding(ui, p, s);
                    }
                    if s.safe_check {
                        ui.add(
                            egui::ProgressBar::new(s.vu_level_rms.clamp(0., 1.))
                                .text("Say “Scroll down” · Microphone test only"),
                        );
                    } else if let Some(result) = &s.check_result {
                        ui.label(RichText::new(result).color(p.text_secondary));
                    }
                    if !s.setup_visible() || !s.turn_log.is_empty() {
                        ui.horizontal(|ui| {
                            ui.add_space(((ui.available_width() - 376.) * 0.5).max(0.));
                            for label in ["Scroll down", "New tab", "Open Notepad"] {
                                if quiet_pill_button(ui, p, label, false).clicked() {
                                    self.session
                                        .send(LiveSessionCommand::SubmitTextTurn(label.into()));
                                }
                            }
                            if quiet_pill_button(ui, p, "Numbers", s.show_numbers).clicked() {
                                self.toggle_overlay();
                            }
                        });
                    }
                    for (i, turn) in s.turn_log.iter().enumerate() {
                        if i == 0 && changed {
                            ui.scroll_to_cursor(Some(Align::TOP));
                        }
                        render_conversation_turn(ui, p, turn, compact);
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

    fn stack(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot, compact: bool) {
        let brain = &s.active_model;
        let summary = brain.route.map_or_else(
            || "Instant commands only".into(),
            |route| {
                format!(
                    "{} · {}",
                    provider_name(route),
                    brain.model_id.as_deref().unwrap_or("Choose a model")
                )
            },
        );
        let (tiers, color) = verification_tiers(s, p);
        let width = ui.available_width();
        let height = if compact { 48. } else { 56. };
        let location = if brain.route.is_none() {
            "Local"
        } else {
            locality_label(brain.effective_locality())
        };
        let row = stack_card(
            ui,
            p,
            Vec2::new(width, height),
            "AI brain",
            &summary,
            color,
            Some((location, &tiers)),
        );
        self.anchor(row, Switcher::Brain, 0);
        if !s.pinned_models.is_empty() {
            egui::ScrollArea::horizontal()
                .id_salt("pinned")
                .max_height(32.)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Pinned")
                                .font(font_body(12.))
                                .color(p.weak_text),
                        );
                        for pin in &s.pinned_models {
                            let active = brain.route == Some(pin.route)
                                && brain.model_id.as_ref() == Some(&pin.model_id)
                                && brain.base_url == pin.base_url;
                            let locality = s.model_config(pin).effective_locality();
                            let chip_label = pin_chip_label(pin, locality);
                            let hover = if locality == ModelLocality::Local {
                                chip_label.clone()
                            } else {
                                format!("{chip_label} — {DISCLOSURE}")
                            };
                            if quiet_pill_button(ui, p, &chip_label, active)
                                .on_hover_text(hover)
                                .clicked()
                            {
                                self.pick(pin.clone());
                            }
                        }
                    });
                });
        }
        let ears = if s.actual_accelerator_label.is_empty() {
            s.actual_engine_label.clone()
        } else {
            format!("{} · {}", s.actual_engine_label, s.actual_accelerator_label)
        };
        ui.horizontal(|ui| {
            let size = Vec2::new((width - 8.) * 0.5, height - 2.);
            let ears_color = if s.mic_error.is_some() {
                p.error_text
            } else if s.voice_setup.is_ready() {
                p.ok_dot
            } else if s.text_only {
                p.weak_text
            } else {
                p.warn_text
            };
            let row = stack_card(ui, p, size, "Listening", &ears, ears_color, None);
            self.anchor(row, Switcher::Listening, 1);
            let voice_color = if s.tts_muted {
                p.weak_text
            } else if s.selected_voice_id.is_none() {
                p.warn_text
            } else {
                p.ok_dot
            };
            let row = stack_card(ui, p, size, "Speaking", s.voice_label(), voice_color, None);
            self.anchor(row, Switcher::Speaking, 2);
        });
    }
    fn anchor(&mut self, r: egui::Response, switcher: Switcher, index: usize) {
        self.anchors[index] = r.rect;
        if r.clicked() {
            if switcher == Switcher::Brain {
                let s = self.session.snapshot();
                self.select_tab(
                    s.selection()
                        .route
                        .map_or(BrainTab::Instant, BrainTab::Provider),
                );
            }
            self.switcher = if self.switcher == Some(switcher) {
                None
            } else {
                Some(switcher)
            };
        }
    }
    fn select_tab(&mut self, tab: BrainTab) {
        self.rail = tab;
        self.search.clear();
        self.custom_id.clear();
        self.onboarding_key_input.clear();
        self.focus_search = true;
    }
    fn pick(&mut self, pin: PinnedModel) {
        if self.rail != BrainTab::Provider(pin.route)
            || !self.search.is_empty()
            || self.switcher.is_none()
        {
            self.select_tab(BrainTab::Provider(pin.route));
        }
        self.session.send(LiveSessionCommand::SelectActiveModel {
            route: Some(pin.route),
            model_id: Some(pin.model_id),
            base_url: pin.base_url,
        });
        self.switcher = Some(Switcher::Brain);
    }
    fn instant_only(&mut self) {
        self.session.send(LiveSessionCommand::SelectActiveModel {
            route: None,
            model_id: None,
            base_url: None,
        });
        self.switcher = None;
    }

    fn connection_notice(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        if self.switcher == Some(Switcher::Brain) {
            return;
        }
        let model = s.selection();
        if !s.allows(model) {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(DISCLOSURE)
                        .font(font_body(12.))
                        .color(p.text_secondary),
                );
                self.consent_button(ui, s);
            });
        }
        if model.verification == Verification::Testing {
            ui.label(format!(
                "Testing {}…",
                model.model_id.as_deref().unwrap_or_default()
            ));
        } else if let Some(notice) = &s.provider_notice {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(p.warn_text, notice);
                if ui.button("Choose model").clicked() {
                    self.select_tab(model.route.map_or(BrainTab::Instant, BrainTab::Provider));
                    self.switcher = Some(Switcher::Brain);
                }
            });
        } else if model.route.is_some()
            && s.allows(model)
            && (!model.is_verified() || s.setup_visible() && !s.brain_chosen)
            && ui.button("Test connection").clicked()
        {
            self.session
                .send(LiveSessionCommand::TestActiveModelConnection);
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

    fn onboarding(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        let done = s.steps();
        egui::Frame::new()
            .fill(p.panel)
            .stroke(Stroke::new(1., p.border))
            .corner_radius(12)
            .inner_margin(Margin::symmetric(16, 12))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.spacing_mut().item_spacing = Vec2::new(8., 6.);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Get SkyStrike ready")
                            .font(font_display(18.))
                            .color(p.text),
                    );
                    ui.label(
                        RichText::new(format!(
                            "{} of 3 complete",
                            done.iter().filter(|b| **b).count()
                        ))
                        .font(font_body(12.))
                        .color(p.weak_text),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.link("Finish setup later").clicked() {
                            self.session
                                .send(LiveSessionCommand::SetOnboardingDismissed(true));
                        }
                    });
                });
                ui.separator();
                step(ui, p, 1, "AI brain · Optional", done[0]);
                ui.horizontal_wrapped(|ui| {
                    if quiet_pill_button(
                        ui,
                        p,
                        "Instant only",
                        s.brain_chosen && s.active_model.route.is_none(),
                    )
                    .clicked()
                    {
                        self.instant_only();
                    }
                    for (name, r) in [
                        ("Local AI", ProviderRoute::Ollama),
                        ("ChatGPT (Codex)", ProviderRoute::ChatGptCodex),
                        ("Claude", ProviderRoute::ClaudeCode),
                        ("Gemini", ProviderRoute::GeminiCli),
                    ] {
                        if quiet_pill_button(ui, p, name, s.active_model.route == Some(r)).clicked()
                        {
                            self.select_tab(BrainTab::Provider(r));
                            self.switcher = Some(Switcher::Brain);
                        }
                    }
                    if quiet_pill_button(ui, p, "Paste API key", false).clicked() {
                        self.onboarding_key_input.clear();
                        self.switcher = Some(Switcher::Keys);
                    }
                });
                if s.active_model.route.is_none() || s.active_model.is_local() {
                    ui.label(
                        RichText::new(DISCLOSURE)
                            .font(font_body(12.))
                            .color(p.weak_text),
                    );
                }
                ui.separator();
                step(
                    ui,
                    p,
                    2,
                    "Listening · Choose a local speech engine",
                    done[1],
                );
                self.engine_buttons(ui, p, s);
                ui.separator();
                step(ui, p, 3, "Microphone and voice check", done[2]);
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(
                            s.voice_setup.is_ready() && !s.safe_check,
                            egui::Button::new("Test “Scroll down”"),
                        )
                        .on_hover_text("Say “Scroll down”. This test never controls the desktop.")
                        .clicked()
                    {
                        self.session.send(LiveSessionCommand::RunSafeVoiceCheck);
                    }
                    if ui
                        .add_enabled(!s.tts_muted, egui::Button::new("Play sample"))
                        .clicked()
                    {
                        self.session
                            .send(LiveSessionCommand::SpeakTest(self.live_tts_phrase.clone()));
                    }
                    if ui
                        .add_enabled(s.sample_played, egui::Button::new("Sounds good"))
                        .clicked()
                    {
                        self.session.send(LiveSessionCommand::AcceptVoice);
                    }
                    if ui.button("Change voice").clicked() {
                        self.switcher = Some(Switcher::Speaking);
                    }
                    if ui
                        .button(if s.tts_muted { "Unmute" } else { "Mute" })
                        .clicked()
                    {
                        self.session
                            .send(LiveSessionCommand::SetTtsMuted(!s.tts_muted));
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    if quiet_pill_button(ui, p, "Open Notepad", false).clicked() {
                        self.session
                            .send(LiveSessionCommand::SubmitTextTurn("Open Notepad".into()));
                    }
                    ui.label(
                        RichText::new(if s.mode == AgentMode::DryRun {
                            "Dry-Run previews actions. Switch to Drive to run them."
                        } else {
                            "Press Esc twice to stop."
                        })
                        .font(font_body(12.))
                        .color(p.text_secondary),
                    );
                });
            });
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
                    self.switcher = None;
                }
            }
            if quiet_pill_button(ui, p, "Text only", s.text_only).clicked() {
                self.session.send(LiveSessionCommand::TextOnly);
                self.switcher = None;
            }
        });
    }

    fn render_bottom_composer(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        egui::Panel::bottom("composer")
            .frame(
                egui::Frame::new()
                    .fill(p.panel)
                    .stroke(Stroke::new(1., p.border))
                    .inner_margin(Margin::symmetric(16, 9)),
            )
            .show(ui, |ui| {
                let w = ui.available_width().min(STAGE_MAX_WIDTH);
                ui.vertical_centered(|ui| {
                    ui.allocate_ui_with_layout(
                        Vec2::new(w, 0.),
                        Layout::top_down(Align::Min),
                        |ui| {
                            ui.set_width(w);
                            self.composer_rect = egui::Frame::new()
                                .fill(p.surface)
                                .stroke(Stroke::new(1., p.border))
                                .corner_radius(12)
                                .inner_margin(Margin::symmetric(12, 7))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        let edit = ui.add(
                                            egui::TextEdit::singleline(&mut self.composer_input)
                                                .frame(egui::Frame::NONE)
                                                .font(font_body(14.))
                                                .hint_text(
                                                    "Say or type what you want SkyStrike to do…",
                                                )
                                                .desired_width(w - 215.),
                                        );
                                        let enter = edit.lost_focus()
                                            && ui.input(|i| i.key_pressed(Key::Enter));
                                        ui.with_layout(
                                            Layout::right_to_left(Align::Center),
                                            |ui| {
                                                if s.busy || s.listening || s.speaking {
                                                    if primary_button(ui, p, "Stop").clicked() {
                                                        self.session
                                                            .send(LiveSessionCommand::StopAll);
                                                    }
                                                } else if primary_button(ui, p, "Run").clicked() {
                                                    self.submit_composer();
                                                }
                                                if enter {
                                                    self.submit_composer();
                                                }
                                                if quiet_pill_button(
                                                    ui,
                                                    p,
                                                    "Numbers",
                                                    s.show_numbers,
                                                )
                                                .clicked()
                                                {
                                                    self.toggle_overlay();
                                                }
                                            },
                                        );
                                    });
                                })
                                .response
                                .rect;
                            ui.add_space(2.);
                            ui.horizontal(|ui| {
                                let target = match (s.mode, &s.target_window_summary) {
                                    (AgentMode::DryRun, Some(t)) => {
                                        format!("Dry-Run preview · Target: {t}")
                                    }
                                    (AgentMode::DryRun, None) => "Dry-Run preview".into(),
                                    (_, Some(t)) => format!("Target: {t}"),
                                    _ => "Choose a target window".into(),
                                };
                                let line = if s.status_message == "Ready" {
                                    target
                                } else {
                                    s.status_message.clone()
                                };
                                ui.allocate_ui_with_layout(
                                    Vec2::new(w - 180., 18.),
                                    Layout::left_to_right(Align::Center),
                                    |ui| {
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(&line)
                                                    .font(font_body(12.))
                                                    .color(p.weak_text),
                                            )
                                            .truncate(),
                                        )
                                        .on_hover_text(&line);
                                    },
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new("Esc×2 Stop    ·    F1 Palette")
                                            .font(font_body(12.))
                                            .color(p.weak_text),
                                    );
                                });
                            });
                        },
                    );
                });
            });
    }

    fn render_switcher(&mut self, ctx: &egui::Context, p: &Palette, s: &LiveSessionSnapshot) {
        let Some(kind) = self.switcher else {
            self.switcher_rect = Rect::NOTHING;
            return;
        };
        let (index, title, desired_height): (usize, &str, f32) = match kind {
            Switcher::Brain => (0, "Choose your AI brain", 540.0),
            Switcher::Listening => (1, "Listening", 380.0),
            Switcher::Speaking => (2, "Spoken replies", 380.0),
            Switcher::Keys => (0, "Manage keys", 390.0),
        };
        let anchor = self.anchors[index];
        let screen = ctx.content_rect().shrink(12.);
        let stage_anchor = self.anchors[0];
        let stage_width = if stage_anchor.is_positive() {
            stage_anchor.width()
        } else {
            STAGE_MAX_WIDTH
        };
        let width = match kind {
            Switcher::Brain | Switcher::Keys => screen.width().min(stage_width),
            Switcher::Listening | Switcher::Speaking => screen.width().min(stage_width.min(550.)),
        };
        let max_bottom = if self.composer_rect.is_positive() {
            screen.bottom().min(self.composer_rect.top() - 13.0)
        } else {
            screen.bottom()
        };
        let below_anchor_top = (anchor.bottom() + 4.0).max(screen.top());
        let space_below = max_bottom - below_anchor_top;
        let (pos_y, height) = if space_below
            >= if kind == Switcher::Brain {
                155.0
            } else {
                220.0
            } {
            (below_anchor_top, desired_height.min(space_below))
        } else {
            let max_avail = (max_bottom - screen.top()).max(160.0);
            let clamped_h = desired_height.min(max_avail);
            let y = below_anchor_top
                .min(max_bottom - clamped_h)
                .max(screen.top());
            (y, clamped_h.min((max_bottom - y).max(120.0)))
        };
        let preferred_x = match kind {
            Switcher::Brain | Switcher::Keys if stage_anchor.is_positive() => stage_anchor.left(),
            _ => anchor.left(),
        };
        let pos = Pos2::new(
            preferred_x.min(screen.right() - width).max(screen.left()),
            pos_y,
        );
        let popup = egui::Area::new(Id::new(("stack-switcher", kind as u8)))
            .fixed_pos(pos)
            .movable(false)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                if kind == Switcher::Brain {
                    let (rect, _) =
                        ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
                    self.brain_menu(ui, p, s, rect);
                    return;
                }
                egui::Frame::popup(ui.style())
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
                                    self.switcher = None;
                                }
                            });
                        });
                        {
                            egui::ScrollArea::vertical()
                                .max_height((height - 88.).max(56.))
                                .auto_shrink([false, true])
                                .show(ui, |ui| match kind {
                                    Switcher::Listening => self.listening_menu(ui, p, s),
                                    Switcher::Speaking => self.speaking_menu(ui, p, s),
                                    Switcher::Keys => self.key_form(ui, p, s),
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
            self.switcher = None;
        }
    }

    fn brain_menu(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot, rect: Rect) {
        let panel = ui.painter_at(rect);
        panel.rect_filled(rect, 12., p.panel);
        let rail = Rect::from_min_max(rect.min, Pos2::new(rect.left() + 52., rect.bottom()));
        let tint = if ui.visuals().dark_mode {
            Color32::from_rgb(20, 23, 31)
        } else {
            Color32::from_rgb(232, 235, 240)
        };
        panel.rect_filled(
            rail,
            CornerRadius {
                nw: 12,
                sw: 12,
                ..Default::default()
            },
            tint,
        );
        panel.vline(rail.right(), rail.y_range(), Stroke::new(1., p.border));
        panel.rect_stroke(rect, 12., Stroke::new(1., p.border), StrokeKind::Inside);
        let rail_rect =
            Rect::from_min_max(rail.min + Vec2::new(3., 5.), rail.max - Vec2::new(3., 34.));
        let mut side = ui.new_child(
            egui::UiBuilder::new()
                .id_salt("provider rail")
                .max_rect(rail_rect)
                .layout(Layout::top_down(Align::Center)),
        );
        side.spacing_mut().item_spacing = Vec2::ZERO;
        let tabs = rail_items(s);
        let row_h = ((rail_rect.height() - 16.) / tabs.len() as f32)
            .clamp(21., 32.)
            .floor();
        egui::ScrollArea::vertical()
            .id_salt("providers")
            .max_height(rail_rect.height())
            .auto_shrink([false, false])
            .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
            .show(&mut side, |ui| {
                for (index, (tab, tag)) in tabs.into_iter().enumerate() {
                    if matches!(index, 1 | 2 | 5 | 8) {
                        let (bar, _) = ui.allocate_exact_size(Vec2::new(35., 4.), Sense::hover());
                        ui.painter().hline(
                            bar.x_range(),
                            bar.center().y,
                            Stroke::new(1., p.border),
                        );
                    }
                    let available = match tab {
                        BrainTab::Provider(r) => s.configured_routes.contains(&r),
                        _ => true,
                    };
                    let selected = self.rail == tab;
                    let (slot, response) =
                        ui.allocate_exact_size(Vec2::new(44., row_h), Sense::click());
                    if selected && self.focus_search && !rail_rect.contains_rect(slot) {
                        response.scroll_to_me(Some(Align::Center));
                    }
                    if selected || response.hovered() || response.has_focus() {
                        ui.painter().rect_filled(
                            slot.shrink(1.),
                            5.,
                            if selected {
                                p.accent_soft
                            } else {
                                p.control_hover
                            },
                        );
                    }
                    if selected {
                        ui.painter().rect_filled(
                            Rect::from_center_size(
                                slot.right_center() - Vec2::new(1., 0.),
                                Vec2::new(3., row_h - 7.),
                            ),
                            2.,
                            p.accent,
                        );
                    }
                    ui.painter().text(
                        slot.center(),
                        egui::Align2::CENTER_CENTER,
                        tag,
                        if index < 2 {
                            font_semibold(16.)
                        } else {
                            font_semibold(11.5)
                        },
                        if selected {
                            p.accent_text
                        } else if available {
                            p.text
                        } else {
                            p.weak_text
                        },
                    );
                    let hint = if available {
                        tab.name().to_owned()
                    } else if matches!(tab, BrainTab::Provider(r) if r.is_subscription()) {
                        format!("{} — Sign-in unverified. Click to set up", tab.name())
                    } else {
                        format!("{} — Click to set up", tab.name())
                    };
                    if response.on_hover_text(hint).clicked() {
                        self.select_tab(tab);
                    }
                }
            });
        let add = Rect::from_center_size(
            rail.center_bottom() - Vec2::new(0., 17.),
            Vec2::new(40., 26.),
        );
        if ui
            .put(
                add,
                egui::Button::new(
                    RichText::new("+")
                        .font(font_display(19.))
                        .color(p.text_secondary),
                )
                .frame(false),
            )
            .on_hover_text("Keys / Setup")
            .clicked()
        {
            self.onboarding_key_input.clear();
            self.custom_id.clear();
            self.switcher = Some(Switcher::Keys);
        }
        let area = Rect::from_min_max(
            Pos2::new(rail.right() + 12., rect.top() + 8.),
            rect.max - Vec2::new(12., 7.),
        );
        let tight = area.height() < 240.;
        let mut main = ui.new_child(
            egui::UiBuilder::new()
                .id_salt("model column")
                .max_rect(area)
                .layout(Layout::top_down(Align::Min)),
        );
        main.set_clip_rect(area);
        main.spacing_mut().item_spacing = Vec2::new(6., if tight { 2. } else { 4. });
        main.spacing_mut().button_padding.y = 3.;
        let search = main
            .horizontal(|ui| {
                let input = ui.add(
                    egui::TextEdit::singleline(&mut self.search)
                        .desired_width((area.width() - 66.).max(100.))
                        .hint_text("Search any provider or model…"),
                );
                if self.focus_search {
                    input.request_focus();
                    self.focus_search = false;
                }
                if ui.button("Close").clicked() {
                    self.switcher = None
                }
                input
            })
            .inner;
        let query = self.search.trim().to_owned();
        let searching = !query.is_empty();
        let route = match self.rail {
            BrainTab::Provider(r) => Some(r),
            _ => None,
        };
        let selected = s.selection();
        let can_use = route.is_some() && !searching;
        let notice = !s.allows(selected)
            || selected.verification == Verification::Testing
            || s.provider_notice.is_some();
        let footer_h = if tight { 41. } else { 53. };
        let custom_h = if can_use {
            if tight { 27. } else { 32. }
        } else {
            0.
        };
        let footer_top = area.bottom() - footer_h;
        let top = main.cursor().top();
        let list_rect = Rect::from_min_max(
            Pos2::new(area.left(), top),
            Pos2::new(area.right(), (footer_top - custom_h - 4.).max(top + 20.)),
        );
        let mut list = ui.new_child(
            egui::UiBuilder::new()
                .id_salt("models")
                .max_rect(list_rect)
                .layout(Layout::top_down(Align::Min)),
        );
        list.set_clip_rect(list_rect);
        list.spacing_mut().item_spacing = Vec2::new(6., 2.);
        let mut scroll = egui::ScrollArea::vertical()
            .id_salt((self.rail, searching, notice))
            .max_height(list_rect.height())
            .auto_shrink([false, false]);
        if search.changed() {
            scroll = scroll.vertical_scroll_offset(0.);
        }
        scroll.show(&mut list, |ui| {
            let content_top = ui.cursor().top();
            if notice {
                self.picker_notice(ui, p, s);
            }
            if !searching {
                if !tight {
                    ui.label(
                        RichText::new(self.rail.name())
                            .font(font_semibold(13.))
                            .color(p.text_secondary),
                    );
                }
                if let Some(r) = route
                    && !s.configured_routes.contains(&r)
                {
                    self.inline_setup(ui, p, r);
                }
                if self.rail == BrainTab::Instant {
                    if quiet_pill_button(
                        ui,
                        p,
                        "Use instant only · Local",
                        s.active_model.route.is_none(),
                    )
                    .clicked()
                    {
                        self.instant_only();
                    }
                    return;
                }
            }
            let rows = model_rows(s, self.rail, &query);
            if searching
                && search.lost_focus()
                && ui.input(|i| i.key_pressed(Key::Enter))
                && let Some(first) = rows.first()
            {
                self.pick(first.clone());
            }
            if rows.is_empty() {
                ui.label(if searching {
                    "No matching models"
                } else {
                    "Star a model to add it to Favorites."
                });
            }
            // Header height stays constant as the model list scrolls.
            let remaining = (list_rect.height() - (ui.cursor().top() - content_top)).max(0.);
            let count = ((remaining + 2.) / 36.)
                .floor()
                .max(1.)
                .min(rows.len() as f32);
            let height = if count > 0. {
                ((remaining + 2.) / count).floor().clamp(36., 46.) - 2.
            } else {
                34.
            };
            for pin in rows {
                self.model_row(
                    ui,
                    p,
                    s,
                    pin,
                    searching || tight || self.rail == BrainTab::Favorites,
                    height,
                );
            }
        });
        if let Some(r) = route.filter(|_| can_use) {
            let custom = Rect::from_min_max(
                Pos2::new(area.left(), footer_top - custom_h),
                Pos2::new(area.right(), footer_top),
            );
            let mut bar = ui.new_child(
                egui::UiBuilder::new()
                    .id_salt("custom")
                    .max_rect(custom)
                    .layout(Layout::left_to_right(Align::Center)),
            );
            bar.spacing_mut().button_padding.y = 3.;
            let input = bar.add(
                egui::TextEdit::singleline(&mut self.custom_id)
                    .hint_text("Custom model ID…")
                    .desired_width(area.width() - 80.),
            );
            let id = self.custom_id.trim();
            let apply = bar
                .add_enabled(!id.is_empty(), egui::Button::new("Use"))
                .clicked()
                || input.lost_focus() && bar.input(|i| i.key_pressed(Key::Enter));
            if apply && !id.is_empty() {
                let pin = model_pin(r, id, s);
                self.session
                    .send(LiveSessionCommand::AddCustomModel(pin.clone()));
                self.pick(pin);
                self.custom_id.clear();
            }
        }
        let footer = Rect::from_min_max(Pos2::new(area.left(), footer_top), area.max);
        let mut dock = ui.new_child(
            egui::UiBuilder::new()
                .id_salt("effort")
                .max_rect(footer)
                .layout(Layout::top_down(Align::Min)),
        );
        dock.spacing_mut().item_spacing = Vec2::new(6., 1.);
        if tight {
            dock.spacing_mut().button_padding.y = 2.5;
        }
        dock.painter()
            .hline(footer.x_range(), footer.top(), Stroke::new(1., p.border));
        dock.add_space(if tight { 1. } else { 4. });
        dock.horizontal(|ui| {
            if let Some(r) = route.or(s.active_model.route) {
                let id = if selected.route == Some(r) {
                    selected.model_id.as_deref().unwrap_or_default()
                } else {
                    r.default_model()
                };
                if r.supports_effort(id) {
                    ui.label(
                        RichText::new("Effort")
                            .font(font_body(12.))
                            .color(p.weak_text),
                    );
                    for (level, label) in [
                        (ReasoningEffort::Low, "Low"),
                        (ReasoningEffort::Medium, "Med"),
                        (ReasoningEffort::High, "High"),
                    ] {
                        if ui
                            .add(
                                egui::Button::new(label)
                                    .corner_radius(12.)
                                    .selected(s.reasoning_effort == level),
                            )
                            .clicked()
                        {
                            self.session.send(LiveSessionCommand::SetEffort(level));
                        }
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
                if ui
                    .add_enabled(
                        selected.route.is_some() || route.is_some(),
                        egui::Button::new("Test connection"),
                    )
                    .clicked()
                {
                    if let Some(r) = route
                        && selected.route != Some(r)
                    {
                        self.pick(model_pin(r, r.default_model(), s));
                    } else {
                        self.session
                            .send(LiveSessionCommand::TestActiveModelConnection);
                    }
                }
            });
        });
        dock.painter().text(
            footer.left_bottom(),
            egui::Align2::LEFT_BOTTOM,
            DISCLOSURE,
            font_body(11.5),
            p.weak_text,
        );
    }

    fn picker_notice(&self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        let model = s.selection();
        if !s.allows(model) {
            ui.horizontal_wrapped(|ui| {
                self.consent_button(ui, s);
                ui.label(
                    RichText::new(format!(
                        "Share prompts and context with {}",
                        crate::session::destination(model)
                    ))
                    .font(font_body(12.))
                    .color(p.warn_text),
                );
            });
        } else if model.verification == Verification::Testing {
            ui.colored_label(
                p.sky_accent,
                format!("Testing {}…", model.model_id.as_deref().unwrap_or_default()),
            );
        } else if let Some(notice) = &s.provider_notice {
            ui.colored_label(p.warn_text, notice);
        }
    }

    fn inline_setup(&mut self, ui: &mut egui::Ui, p: &Palette, r: ProviderRoute) {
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
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.onboarding_key_input)
                        .password(true)
                        .hint_text(format!("Paste {} API key", provider_name(r)))
                        .desired_width(248.),
                );
                if ui.button("Use key").clicked() {
                    self.session.send(LiveSessionCommand::SaveProviderKey {
                        preferred_route: Some(r),
                        key: std::mem::take(&mut self.onboarding_key_input),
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
        pin: PinnedModel,
        show_provider: bool,
        height: f32,
    ) {
        let active = s.active_model.route == Some(pin.route)
            && s.active_model.model_id.as_ref() == Some(&pin.model_id)
            && s.active_model.base_url == pin.base_url;
        let pinned = s.pinned_models.contains(&pin);
        let (rect, _) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), height), Sense::hover());
        if !ui.is_rect_visible(rect) {
            return;
        }
        let locality = s.model_config(&pin).effective_locality();
        let star = Rect::from_min_max(Pos2::new(rect.right() - 34., rect.top()), rect.max);
        let body = Rect::from_min_max(rect.min, Pos2::new(star.left(), rect.bottom()));
        let response = ui
            .interact(body, ui.auto_id_with("select"), Sense::click())
            .on_hover_text(pin_chip_label(&pin, locality));
        let favorite = ui
            .interact(star, ui.auto_id_with("favorite"), Sense::click())
            .on_hover_text(if pinned {
                "Remove from Favorites"
            } else {
                "Add to Favorites"
            });
        let painter = ui.painter();
        if active || response.hovered() || response.has_focus() {
            painter.rect_filled(rect, 6., if active { p.sky_soft } else { p.control_hover });
        }
        let name = friendly_name(&pin.model_id);
        let name = if show_provider {
            format!("{} · {name}", provider_name(pin.route))
        } else {
            name
        };
        let left = rect.left() + 9.;
        let y = rect.center().y;
        let badge = Rect::from_center_size(Pos2::new(body.right() - 42., y), Vec2::new(68., 20.));
        let verified = active && s.active_model.is_verified();
        let check = if verified {
            verification_label(s, p).0
        } else {
            String::new()
        };
        let check_w = if verified {
            measure_text_width(ui, &check, font_body(11.5)) + 28.
        } else {
            0.
        };
        let available = badge.left() - left - 8.;
        let check_w = if (measure_text_width(ui, &name, font_semibold(13.))
            .max(measure_text_width(ui, &pin.model_id, font_mono(11.5)))
            + check_w)
            < available
        {
            check_w
        } else {
            0.
        };
        let text_width = available - if verified { check_w.max(19.) } else { 0. };
        for (label, offset, font, color) in [
            (&name, -8., font_semibold(13.), p.text),
            (&pin.model_id, 8., font_mono(11.5), p.text_secondary),
        ] {
            let mut job = egui::text::LayoutJob::simple_singleline(label.clone(), font, color);
            job.wrap.max_width = text_width.max(12.);
            job.wrap.max_rows = 1;
            job.wrap.break_anywhere = true;
            let galley = painter.layout_job(job);
            painter.galley(
                Pos2::new(left, y + offset - galley.size().y * 0.5),
                galley,
                color,
            );
        }
        if verified {
            let at = Pos2::new(badge.left() - check_w.max(19.) + 8., y);
            painter.add(egui::Shape::line(
                vec![
                    at + Vec2::new(-4., 0.),
                    at + Vec2::new(-1., 3.),
                    at + Vec2::new(5., -4.),
                ],
                Stroke::new(1.8, p.ok_dot),
            ));
        }
        if check_w > 0. {
            painter.text(
                Pos2::new(badge.left() - 9., y),
                egui::Align2::RIGHT_CENTER,
                check,
                font_body(11.5),
                p.ok_dot,
            );
        }
        painter.rect_filled(badge, 10., p.surface);
        painter.text(
            badge.center(),
            egui::Align2::CENTER_CENTER,
            locality_label(locality),
            font_semibold(11.5),
            match locality {
                ModelLocality::Local => p.ok_dot,
                ModelLocality::Cloud => p.sky_accent,
                ModelLocality::Unknown => p.warn_text,
            },
        );
        painter.text(
            star.center(),
            egui::Align2::CENTER_CENTER,
            if pinned { "★" } else { "☆" },
            font_body(18.),
            if pinned || favorite.hovered() {
                p.accent_text
            } else {
                p.weak_text
            },
        );
        if favorite.clicked() {
            self.session.send(LiveSessionCommand::TogglePinModel(pin));
        } else if response.clicked() {
            self.pick(pin);
        }
    }

    fn key_form(&mut self, ui: &mut egui::Ui, p: &Palette, s: &LiveSessionSnapshot) {
        ui.label(
            RichText::new(DISCLOSURE)
                .color(p.text_secondary)
                .font(font_body(12.)),
        );
        ui.horizontal_wrapped(|ui| {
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
            ui.add(
                egui::TextEdit::singleline(&mut self.onboarding_key_input)
                    .password(true)
                    .hint_text("Paste API key")
                    .desired_width(190.),
            );
            if ui.button("Use key").clicked() {
                self.session.send(LiveSessionCommand::SaveProviderKey {
                    key: std::mem::take(&mut self.onboarding_key_input),
                    preferred_route: self.key_route,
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
                    self.pick(model_pin(route, self.custom_id.trim(), s));
                }
                if ui.button("Remove saved key").clicked() {
                    self.session
                        .send(LiveSessionCommand::ClearProviderKey { route });
                }
            });
        }
        ui.horizontal_wrapped(|ui| {
            for route in [
                ProviderRoute::ChatGptCodex,
                ProviderRoute::ClaudeCode,
                ProviderRoute::GeminiCli,
            ] {
                self.inline_setup(ui, p, route);
            }
        });
        if let Some(msg) = &s.provider_notice {
            ui.label(msg);
        }
        ui.collapsing("Custom deployment endpoint", |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.azure_input).hint_text("HTTPS base URL"),
                );
                if ui.button("Use endpoint").clicked() {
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
            self.switcher = None;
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
                self.switcher = None;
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
        if ui.checkbox(&mut muted, "Muted").changed() {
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
                    self.switcher = None;
                }
                if ui
                    .add_enabled(!muted, egui::Button::new("▶ Preview"))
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
            ui.label(
                RichText::new("Voice and models")
                    .font(font_display(20.))
                    .color(p.text),
            );
            let resume = ui
                .add_enabled_ui(!s.onboarding_completed, |ui| {
                    quiet_pill_button(ui, p, "Resume setup", false)
                })
                .inner
                .on_hover_text("Return to the setup checklist without clearing completed steps")
                .on_disabled_hover_text(
                    "Setup is already complete — use Reset setup to start over",
                );
            if !s.onboarding_completed && resume.clicked() {
                self.session
                    .send(LiveSessionCommand::SetOnboardingDismissed(false));
                self.view = StudioView::Workspace;
            }
            if quiet_pill_button(ui, p, "Reset setup", false)
                .on_hover_text("Clear completed setup checks and start onboarding from scratch")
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
        studio_card(ui, p, "AI brain and keys", |ui| {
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
            if ui.button("Choose an AI brain").clicked() {
                self.select_tab(
                    s.selection()
                        .route
                        .map_or(BrainTab::Instant, BrainTab::Provider),
                );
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
        let content_w = avail_w.min(920.0);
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

                        // Clean top Settings navigation bar (top-right header already provides Back)
                        ui.horizontal_wrapped(|ui| {
                            for &(tab_view, tab_label) in StudioView::SETTINGS_TABS {
                                let active = self.settings_group_for(self.view) == tab_view;
                                if quiet_pill_button(ui, p, tab_label, active).clicked() {
                                    self.view = tab_view;
                                }
                            }

                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if quiet_pill_button(ui, p, "About", false).clicked() {
                                    self.about_open = true;
                                }
                                if quiet_pill_button(ui, p, "Palette (F1)", false).clicked() {
                                    self.palette_open = true;
                                }
                            });
                        });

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
            RichText::new("Safety and privacy")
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
                    let enabled = mode != AgentMode::Background || has_private_target;
                    let btn = ui
                        .add_enabled_ui(enabled, |ui| {
                            quiet_pill_button(ui, p, label, self.mode == mode)
                        })
                        .inner
                        .on_disabled_hover_text(
                            "Enter a target app name (e.g. notepad.exe) to enable Background mode",
                        );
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
                    if self.mode == AgentMode::Background {
                        self.mode = AgentMode::DryRun;
                        self.permission = PermissionMode::Auto;
                        self.evaluate_dsl();
                    }
                    self.push_policy_to_session();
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
                label: "Voice and models",
                category: "Settings",
                action: PaletteAction::SwitchView(StudioView::ModelsSpeech),
            },
            PaletteEntry {
                label: "AI and keys",
                category: "Settings",
                action: PaletteAction::SwitchView(StudioView::Providers),
            },
            PaletteEntry {
                label: "Safety and privacy",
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
fn paint_voice_orb(
    ui: &mut egui::Ui,
    p: &Palette,
    snap: &LiveSessionSnapshot,
    aborted: bool,
    orb_size: f32,
) -> egui::Response {
    let size = Vec2::splat(orb_size);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
    let painter = ui.painter_at(rect.expand(20.0));
    let center = rect.center();
    let time = if snap.listening {
        ui.input(|i| i.time) as f32
    } else {
        0.
    };

    let (ring_color, halo_color, glyph_color) = if aborted {
        (
            p.error_text,
            Color32::from_rgba_unmultiplied(
                p.error_text.r(),
                p.error_text.g(),
                p.error_text.b(),
                28,
            ),
            p.error_text,
        )
    } else if snap.listening && snap.voice_setup.is_ready() {
        (
            p.accent,
            Color32::from_rgba_unmultiplied(p.accent.r(), p.accent.g(), p.accent.b(), 44),
            p.accent,
        )
    } else if snap.voice_setup.is_downloading() {
        (p.sky_accent, p.sky_soft, p.sky_accent)
    } else {
        (
            p.sky_accent,
            Color32::from_rgba_unmultiplied(
                p.sky_accent.r(),
                p.sky_accent.g(),
                p.sky_accent.b(),
                24,
            ),
            p.text,
        )
    };

    let vu = snap.vu_level_rms.clamp(0.0, 1.0);
    let base_radius = orb_size * 0.33;

    // 1. Concentric reactive outer ripples when listening, or calm breathing halo when idle.
    if snap.listening && snap.voice_setup.is_ready() {
        for ring_idx in 0..3 {
            let phase = (time * 0.9 + ring_idx as f32 * 0.33).fract();
            let ripple_r = base_radius + 8.0 + phase * (24.0 + vu * 24.0);
            let alpha = ((1.0 - phase) * (58.0 + vu * 70.0)).clamp(6.0, 140.0) as u8;
            let col = Color32::from_rgba_unmultiplied(
                ring_color.r(),
                ring_color.g(),
                ring_color.b(),
                alpha,
            );
            painter.circle_stroke(center, ripple_r, Stroke::new(1.6, col));
        }
    } else {
        let hover_boost = if response.hovered() { 4.0 } else { 0.0 };
        let breath = (time * 1.4).sin() * 2.0;
        painter.circle_filled(
            center,
            base_radius + 14.0 + breath + hover_boost,
            halo_color,
        );
    }

    // 2. Orb core disc + crisp perimeter stroke.
    let core_fill = if response.hovered() {
        p.surface
    } else {
        p.panel
    };
    painter.circle_filled(center, base_radius, core_fill);
    painter.circle_stroke(
        center,
        base_radius,
        Stroke::new(
            if snap.listening || response.hovered() {
                2.2
            } else {
                1.5
            },
            ring_color,
        ),
    );

    // 3. Circular setup progress arc when downloading ONNX Runtime / Silero / Parakeet V3.
    if let Some(frac) = snap.voice_setup.progress_fraction() {
        let arc_r = base_radius + 6.0;
        painter.circle_stroke(center, arc_r, Stroke::new(2.5, p.border));
        paint_progress_arc(&painter, center, arc_r, frac, p.sky_accent, 3.0);
    } else if snap.listening && snap.voice_setup.is_ready() {
        // Subtle 12-tick radial acoustic bars around the orb perimeter reacting to live VU.
        let bars = 16;
        for b in 0..bars {
            let angle =
                (b as f32 / bars as f32) * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
            let hist_val = snap
                .recent_vu_history
                .get(b % snap.recent_vu_history.len().max(1))
                .copied()
                .unwrap_or(0.0);
            let bar_len = 3.0 + (hist_val.max(vu) * 10.0);
            let dir = Vec2::new(angle.cos(), angle.sin());
            let start = center + dir * (base_radius + 5.0);
            let end = center + dir * (base_radius + 5.0 + bar_len);
            painter.line_segment([start, end], Stroke::new(2.0, p.accent));
        }
    }

    // 4. Crisp geometric microphone vector icon inside the orb (zero emoji/ASCII).
    paint_mic_glyph(&painter, center, glyph_color);

    response
}

fn paint_progress_arc(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    fraction: f32,
    color: Color32,
    stroke_width: f32,
) {
    let clamped = fraction.clamp(0.02, 1.0);
    let steps = (clamped * 48.0).ceil().max(4.0) as usize;
    let start_angle = -std::f32::consts::FRAC_PI_2;
    let sweep = clamped * std::f32::consts::TAU;
    let points: Vec<Pos2> = (0..=steps)
        .map(|i| {
            let t = i as f32 / steps as f32;
            let a = start_angle + t * sweep;
            Pos2::new(center.x + radius * a.cos(), center.y + radius * a.sin())
        })
        .collect();
    painter.add(egui::Shape::line(points, Stroke::new(stroke_width, color)));
}

fn paint_mic_glyph(painter: &egui::Painter, center: Pos2, color: Color32) {
    // Capsule body
    let capsule = Rect::from_center_size(center + Vec2::new(0.0, -5.0), Vec2::new(13.0, 22.0));
    painter.rect(
        capsule,
        CornerRadius::same(7),
        Color32::TRANSPARENT,
        Stroke::new(2.2, color),
        StrokeKind::Middle,
    );
    // Stand U-arc
    let arc_r = 12.5;
    let arc_center = center + Vec2::new(0.0, -2.0);
    let arc_pts: Vec<Pos2> = (0..=16)
        .map(|i| {
            let t = i as f32 / 16.0;
            let a = t * std::f32::consts::PI;
            Pos2::new(
                arc_center.x + arc_r * a.cos(),
                arc_center.y + arc_r * a.sin(),
            )
        })
        .collect();
    painter.add(egui::Shape::line(arc_pts, Stroke::new(2.0, color)));
    // Stem + base
    painter.line_segment(
        [center + Vec2::new(0.0, 10.5), center + Vec2::new(0.0, 17.5)],
        Stroke::new(2.0, color),
    );
    painter.line_segment(
        [
            center + Vec2::new(-7.0, 17.5),
            center + Vec2::new(7.0, 17.5),
        ],
        Stroke::new(2.0, color),
    );
}

fn step(ui: &mut egui::Ui, p: &Palette, n: usize, label: &str, done: bool) {
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(Vec2::splat(22.), Sense::hover());
        ui.painter()
            .circle_filled(rect.center(), 10., if done { p.ok_dot } else { p.control });
        ui.painter().text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            if done { "✓".into() } else { n.to_string() },
            font_semibold(12.),
            if done { p.canvas } else { p.text },
        );
        ui.label(RichText::new(label).font(font_semibold(14.)).color(p.text));
    });
}

fn model_pin(route: ProviderRoute, id: &str, s: &LiveSessionSnapshot) -> PinnedModel {
    let base_url = if route.requires_custom_base_url() {
        s.azure_base_url.clone()
    } else if s.active_model.route == Some(route) {
        s.active_model.base_url.clone()
    } else {
        None
    };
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
    match &s.active_model.verification {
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

fn overlay_confirmation_context(snap: &LiveSessionSnapshot) -> Option<String> {
    let confirmation = snap.pending_confirmation.as_ref()?;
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

fn fit_label(ui: &egui::Ui, pos: Pos2, width: f32, text: &str, col: Color32) {
    let mut job = egui::text::LayoutJob::simple_singleline(text.into(), font_semibold(14.), col);
    job.wrap.max_width = width.max(12.);
    job.wrap.max_rows = 1;
    job.wrap.break_anywhere = true;
    let galley = ui.painter().layout_job(job);
    ui.painter()
        .galley(pos - Vec2::new(0., galley.size().y * 0.5), galley, col);
}

fn stack_card(
    ui: &mut egui::Ui,
    p: &Palette,
    size: Vec2,
    title: &str,
    value: &str,
    col: Color32,
    brain: Option<(&str, &VerificationTiers)>,
) -> egui::Response {
    let (rect, r) = ui.allocate_exact_size(size, Sense::click());
    let painter = ui.painter();
    let border = if r.hovered() || r.has_focus() {
        p.sky_accent
    } else {
        p.border
    };
    painter.rect(
        rect,
        12,
        p.panel,
        Stroke::new(1., border),
        StrokeKind::Inside,
    );
    let c = rect.right_center() - Vec2::new(21., 0.);
    painter.add(egui::Shape::line(
        vec![
            c + Vec2::new(-4., -2.),
            c + Vec2::new(0., 2.),
            c + Vec2::new(4., -2.),
        ],
        Stroke::new(1.6, p.text_secondary),
    ));
    let left = rect.left_center() + Vec2::new(15., 0.);
    let origin = left + Vec2::new(4., 9.);
    let value_left = origin.x + 12.;
    let right_edge = c.x - 16.;
    let value_w = measure_text_width(ui, value, font_semibold(14.));
    let mut end = right_edge;
    let mut title_text = title.to_string();
    let mut hover_text = value.to_string();

    if let Some((location, tiers)) = brain {
        hover_text = format!("{value} · {location} · {}", tiers.full);
        const PILL_W: f32 = 54.0;
        const PILL_GAP: f32 = 10.0;
        let spare_for_right = (right_edge - value_left - value_w - 14.0).max(0.0);
        // Prioritize preserving the full exact model ID: drop age, then latency, then status text,
        // and only move the Local/Cloud cue to the title line if even the pill would clip the ID.
        if let Some(status_text) = select_fitting_status(
            ui,
            spare_for_right - PILL_W - PILL_GAP,
            tiers,
            font_body(12.5),
        ) {
            let status = painter.text(
                Pos2::new(right_edge, c.y),
                egui::Align2::RIGHT_CENTER,
                status_text,
                font_body(12.5),
                p.text_secondary,
            );
            let pill = Rect::from_center_size(
                Pos2::new(status.left() - PILL_GAP - PILL_W * 0.5, c.y),
                Vec2::new(PILL_W, 23.),
            );
            painter.rect_filled(pill, 12, p.control);
            painter.text(
                pill.center(),
                egui::Align2::CENTER_CENTER,
                location,
                font_semibold(12.),
                p.text_secondary,
            );
            end = pill.left() - 8.;
        } else if spare_for_right >= PILL_W {
            let pill = Rect::from_center_size(
                Pos2::new(right_edge - PILL_W * 0.5, c.y),
                Vec2::new(PILL_W, 23.),
            );
            painter.rect_filled(pill, 12, p.control);
            painter.text(
                pill.center(),
                egui::Align2::CENTER_CENTER,
                location,
                font_semibold(12.),
                p.text_secondary,
            );
            end = pill.left() - 8.;
        } else {
            title_text = format!("{title} · {location}");
        }
    }

    painter.text(
        left - Vec2::new(0., 10.),
        egui::Align2::LEFT_CENTER,
        &title_text,
        font_body(12.),
        p.text_secondary,
    );
    painter.circle_filled(origin, 3.6, col);
    fit_label(
        ui,
        Pos2::new(value_left, origin.y),
        end - value_left,
        value,
        p.text,
    );
    r.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, true, format!("{title} · {value}"))
    });
    r.on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(hover_text)
}
fn render_conversation_turn(
    ui: &mut egui::Ui,
    p: &Palette,
    turn: &SessionTurnRecord,
    compact: bool,
) {
    if compact {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("You")
                    .font(font_semibold(12.))
                    .color(p.text_secondary),
            );
            ui.label(&turn.transcript);
        });
        if !turn.action_summary.is_empty() {
            ui.label(
                RichText::new(&turn.action_summary)
                    .font(font_semibold(14.))
                    .color(p.text),
            );
            ui.label(
                RichText::new(&turn.attribution_line)
                    .font(font_body(12.))
                    .color(p.weak_text),
            );
        }
        return;
    }
    // User utterance bubble (right-aligned)
    ui.with_layout(Layout::right_to_left(Align::TOP), |ui| {
        egui::Frame::new()
            .fill(p.surface)
            .stroke(Stroke::new(1.0, p.border))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::symmetric(14, 10))
            .show(ui, |ui| {
                ui.set_max_width(480.0);
                ui.label(
                    RichText::new(&turn.transcript)
                        .font(font_body(14.0))
                        .color(p.text),
                );
            });
    });

    if turn.action_summary.is_empty() {
        return;
    }
    ui.add_space(6.0);

    // SkyStrike response & action row (left-aligned, flat non-nested)
    ui.with_layout(Layout::left_to_right(Align::TOP), |ui| {
        egui::Frame::new()
            .fill(p.panel)
            .stroke(Stroke::new(1.0, p.border))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::symmetric(14, 10))
            .show(ui, |ui| {
                ui.set_max_width(540.0);
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        let (dot_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                        ui.painter().circle_filled(dot_rect.center(), 3.5, p.accent);
                        ui.label(
                            RichText::new(&turn.action_summary)
                                .font(font_semibold(14.0))
                                .color(p.text),
                        );
                    });

                    if let Some(reply) = &turn.spoken_reply
                        && reply.trim() != turn.action_summary.trim()
                    {
                        ui.add_space(2.0);
                        ui.label(
                            RichText::new(format!("Spoke: \"{reply}\""))
                                .font(font_body(13.0))
                                .color(p.sky_accent),
                        );
                    }

                    ui.add_space(4.0);

                    ui.label(
                        RichText::new(&turn.attribution_line)
                            .font(font_body(12.))
                            .color(p.weak_text),
                    );
                });
            });
    });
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
    fn stack_and_composer_fit_both_themes_at_all_supported_sizes() {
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
                    for _ in 0..3 {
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
                    }
                    let [brain, ears, voice] = app.anchors;
                    for rect in [brain, ears, voice, app.composer_rect] {
                        assert!(
                            rect.is_positive() && rect.is_finite() && screen.contains_rect(rect),
                            "{demo:?} {theme:?} {screen:?} {rect:?}"
                        );
                    }
                    assert!(brain.bottom() < ears.top() && ears.right() < voice.left());
                    assert_eq!(ears.width(), voice.width());
                    assert!(app.composer_rect.top() - voice.bottom() > 90.);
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
                            app.switcher_rect.top() >= brain.bottom()
                                && app.switcher_rect.bottom() <= app.composer_rect.top() - 8.,
                            "switcher {:?} overlapped composer {:?} at {size:?}",
                            app.switcher_rect,
                            app.composer_rect
                        );
                        assert!(
                            (app.switcher_rect.left() - brain.left()).abs() <= 2.0,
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
        let custom = model_pin(ProviderRoute::GeminiCli, "gemini-3-pro", &s);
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
            model_rows(&s, BrainTab::Favorites, "gemini-3-pro"),
            [custom]
        );
        let claude = model_rows(&s, BrainTab::Provider(ProviderRoute::ClaudeCode), "");
        assert_eq!(claude.len(), 6);
        let all = model_rows(&s, BrainTab::Instant, "gemini");
        for r in [ProviderRoute::Google, ProviderRoute::GeminiCli] {
            assert!(all.iter().any(|p| p.route == r));
        }
        assert!(
            rail_items(&s)
                .iter()
                .all(|(t, _)| *t != BrainTab::Provider(ProviderRoute::AzureOpenAi))
        );
        assert_eq!(
            s.model_config(&claude[0]).effective_locality(),
            s.active_model.effective_locality()
        );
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
    fn compact_viewport_and_consent_card_render_cleanly_in_dark_and_light() {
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
}
