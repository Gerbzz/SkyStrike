//! PWDS 2026 Dark-Studio `eframe`/`egui` Voice Companion HUD for SkyStrike (`v0.3.0`):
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
    ActionCommand, AgentMode, CoordinateSpace, UiElement,
    instant::{InstantContext, match_instant},
    numbers::{NumberBadge, NumbersIndex},
    parser::LineParser,
    patch::MAX_CHANGED_FRACTION,
    safety::{PermissionMode, PrefetchRiskState, SafetyDecision, SafetyGate},
    uia_diff::compute_uia_delta,
    workflows::{BoundWorkflowStep, bind_workflow, compile_workflow},
};
use skystrike_providers::{
    codex::{CODEX_TOOL_NAME, DISABLE_FEATURES},
    mcp::{McpApprovalPolicy, McpToolInfo, check_mcp_tool_policy},
    router::{ProviderRoute, detect_route_from_key_prefix},
};
use skystrike_voice::{
    echo::TranscriptEcho,
    local_bridge::{LocalGpuAdapter, detect_local_gpu_adapters},
    models::{
        AcceleratorMode, ModelInstallStatus, SpeechEngineKind, default_models_root, model_spec,
    },
    packetizer::{AudioPacketizer, AudioWireCodec},
    vad::{AdaptiveEnergyVad, EARLY_STT_TRIGGER_MS, PARTIAL_INTENT_INTERVAL_MS, SHORTCUT_PAUSE_MS},
    wasapi::{AudioEndpointInfo, enumerate_wasapi_endpoints},
};
use skystrike_win::{
    hooks::{DOUBLE_ESC_WINDOW_MS, SafetyHookState, TAKEOVER_GRACE_MS},
    input::{RICHEDIT_CHAR_DELAY_MS, TYPE_BATCH_UNITS, UipiCheckResult, check_uipi_integrity},
    uia_worker::{UIA_WATCHDOG_TIMEOUT_MS, WINEVENT_DEBOUNCE_MS},
};

use crate::{
    overlay::{OverlayAnnotation, OverlaySession},
    session::{LiveSessionCommand, LiveSessionHandle, LiveSessionSnapshot, VoiceSetupState},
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
        (Self::ModelsSpeech, "Voice & Models"),
        (Self::Providers, "AI & Keys"),
        (Self::Safety, "Safety & Privacy"),
        (Self::Workflows, "Workflows"),
        (Self::SkyProto, "Diagnostics"),
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Workspace => "Voice Companion",
            Self::SkyProto => "Diagnostics",
            Self::UiaPrefetch => "UI Inspector",
            Self::VoiceEcho => "Audio & Echo",
            Self::ModelsSpeech => "Voice & Models",
            Self::Providers => "AI & Keys",
            Self::Safety => "Safety & Privacy",
            Self::Workflows => "Workflows",
            Self::McpTools => "Tools & MCP",
        }
    }

    pub fn is_settings(self) -> bool {
        self != Self::Workspace
    }
}

/// Launch options consumed when initializing `SkyStrikeApp`.
#[derive(Debug, Clone, Default)]
pub struct HudLaunchConfig {
    pub capture_out: Option<PathBuf>,
    pub private_target: Option<String>,
    pub initial_mode: Option<AgentMode>,
    pub initial_theme: Option<ThemeChoice>,
    pub initial_view: Option<StudioView>,
    pub enable_native_overlay: bool,
    pub enable_hooks: bool,
    pub auto_setup_voice: bool,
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
    ToggleOverlay,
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
    voice_consent_checked: bool,
    voice_setup_dismissed: bool,
    dsl_script: String,
    instant_preview: String,
    parsed_commands: Vec<ActionCommand>,
    safety_decisions: Vec<(String, SafetyDecision)>,
    show_numbers: bool,
    badges: Vec<NumberBadge>,
    sample_elements: Vec<UiElement>,
    uia_delta_preview: String,

    // Prefetch & Safety Hooks
    prefetch_risk: PrefetchRiskState,
    speculative_targets: Vec<usize>,
    safety_hooks: Arc<SafetyHookState>,
    #[cfg(windows)]
    _hook_monitor: Option<skystrike_win::hooks::HookMonitor>,
    uipi_status: UipiCheckResult,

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

    // Providers
    key_prefix_probe: String,
    detected_route: Option<ProviderRoute>,
    selected_route: ProviderRoute,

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
    status_line: String,
}

impl SkyStrikeApp {
    pub fn new(config: HudLaunchConfig) -> Self {
        let safety_hooks = SafetyHookState::new();
        let sample_elements = default_sample_elements();
        let numbers = NumbersIndex::build(&sample_elements, 1920, 1080);
        let badges = numbers.badges;
        let mut next_elements = sample_elements.clone();
        next_elements[1].name = "Deploy Now".into();
        let uia_delta_preview = compute_uia_delta(&sample_elements, &next_elements, 32)
            .unwrap_or_else(|| "In sync".into());

        let mode = config.initial_mode.unwrap_or(AgentMode::Drive);
        let permission = PermissionMode::Auto;
        let theme = config.initial_theme.unwrap_or(ThemeChoice::Dark);
        let view = config.initial_view.unwrap_or(StudioView::Workspace);

        let mut prefetch_risk = PrefetchRiskState::default();
        prefetch_risk.advance_generation(1);
        let speculative_targets = prefetch_risk.speculate_from_request(
            "send report via deploy button",
            &sample_elements,
            mode,
            permission,
        );

        let audio_endpoints = enumerate_wasapi_endpoints().unwrap_or_default();
        let gpu_adapters = detect_local_gpu_adapters();
        let uipi_status = check_uipi_integrity(0).unwrap_or(UipiCheckResult {
            caller_rid: 0x2000,
            target_rid: 0x2000,
            allowed: true,
        });

        let overlay = OverlaySession::start(1280, 720, config.enable_native_overlay);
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

        let private_app_input = config.private_target.clone().unwrap_or_default();
        let session = LiveSessionHandle::start_with_options(
            Arc::clone(&safety_hooks),
            default_models_root(),
            mode,
            permission,
            config.private_target.clone(),
            ProviderRoute::OpenRouter,
            sample_elements.clone(),
            config.auto_setup_voice,
        );

        #[cfg(windows)]
        let hook_monitor = if config.enable_hooks {
            skystrike_win::hooks::HookMonitor::start(Arc::clone(&safety_hooks)).ok()
        } else {
            None
        };

        let mut app = Self {
            view,
            theme,
            mode,
            permission,
            private_target: config.private_target,
            composer_input: String::new(),
            onboarding_key_input: String::new(),
            voice_consent_checked: true,
            voice_setup_dismissed: false,
            dsl_script: "click norm1000 500 480\nwait 150\ntype Hello SkyStrike\npress Enter"
                .into(),
            instant_preview: String::new(),
            parsed_commands: Vec::new(),
            safety_decisions: Vec::new(),
            show_numbers: false,
            badges,
            sample_elements,
            uia_delta_preview,
            prefetch_risk,
            speculative_targets,
            safety_hooks,
            #[cfg(windows)]
            _hook_monitor: hook_monitor,
            uipi_status,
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
            key_prefix_probe: String::new(),
            detected_route: None,
            selected_route: ProviderRoute::OpenRouter,
            workflow_name: "deploy-check".into(),
            workflow_source: "[enabled] click 1\ntype {{summary}}\npress Ctrl+Enter".into(),
            workflow_fields: "summary=Release v0.3.0 ready".into(),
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
            status_line: "Ready — click the microphone or type a command".into(),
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
            selected_route: self.selected_route,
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
                    "Natural language request — routed to connected AI brain".to_string();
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
            self.safety_hooks.reset();
            self.session.send(LiveSessionCommand::SetListening(true));
        }
    }

    fn toggle_overlay(&mut self) {
        self.overlay_visible = !self.overlay_visible;
        if self.overlay_visible {
            self.overlay.set_annotations(vec![
                OverlayAnnotation::strike_box("target-box", 860.0, 440.0, 220.0, 64.0),
                OverlayAnnotation::strike_arrow("pointer-hint", 740.0, 390.0, 890.0, 455.0),
            ]);
            if self.show_numbers {
                self.overlay.set_badges(self.badges.clone());
            } else {
                self.overlay.set_badges(Vec::new());
            }
            self.status_line = "Screen overlay highlights enabled".into();
        } else {
            self.overlay.set_annotations(Vec::new());
            self.overlay.set_badges(Vec::new());
            self.status_line = "Screen overlay cleared".into();
        }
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
            let _ = image::save_buffer(
                &out_path,
                &raw,
                color_img.width() as u32,
                color_img.height() as u32,
                image::ColorType::Rgba8,
            );
            self.capture_out = None;
            ctx.send_viewport_cmd(ViewportCommand::Close);
            return;
        }
        self.capture_frames += 1;
        if self.capture_frames >= 4 && !self.screenshot_requested {
            self.screenshot_requested = true;
            ctx.send_viewport_cmd(ViewportCommand::Screenshot(egui::UserData::default()));
        } else {
            ctx.request_repaint();
        }
    }
}

impl eframe::App for SkyStrikeApp {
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
        if let Some(anns) = self.session.take_pending_annotations()
            && !anns.is_empty()
        {
            self.overlay.set_annotations(anns);
            self.overlay_visible = true;
            if self.show_numbers {
                self.overlay.set_badges(self.badges.clone());
            }
        }
        if snap.listening || snap.voice_setup.is_downloading() || snap.active_download.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(40));
        }

        for action in self.overlay.drain_actions() {
            match action {
                crate::overlay::OverlayAction::StopClicked => {
                    self.session.send(LiveSessionCommand::StopAll);
                    self.status_line = "Stopped from screen overlay".into();
                }
                crate::overlay::OverlayAction::ConfirmClicked => {
                    let _ = self.safety_hooks.arm_approval();
                    self.status_line = "Confirmed pending action".into();
                }
                crate::overlay::OverlayAction::BadgeClicked(idx) => {
                    self.status_line = format!("Selected screen badge #{idx}");
                }
                crate::overlay::OverlayAction::None => {}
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
                    .inner_margin(Margin::symmetric(24, 16)),
            )
            .show(ui, |ui| {
                if self.view == StudioView::Workspace {
                    self.render_companion_stage(ui, p, &snap);
                } else {
                    self.render_settings_shell(ui, p, &snap);
                }
            });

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

                    if let Some(target) = &self.private_target {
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
                            self.theme = match self.theme {
                                ThemeChoice::Dark => ThemeChoice::Light,
                                ThemeChoice::Light => ThemeChoice::System,
                                ThemeChoice::System => ThemeChoice::Dark,
                            };
                        }

                        ui.add_space(4.0);
                        let speak_label = if snap.tts_muted {
                            "Voice Off"
                        } else {
                            "Speak Back"
                        };
                        if quiet_pill_button(ui, p, speak_label, !snap.tts_muted)
                            .on_hover_text("Toggle two-way spoken replies")
                            .clicked()
                        {
                            self.session
                                .send(LiveSessionCommand::SetTtsMuted(!snap.tts_muted));
                        }

                        ui.add_space(4.0);
                        let dry_run = self.mode == AgentMode::DryRun;
                        if quiet_pill_button(ui, p, "Dry-Run", dry_run)
                            .on_hover_text(
                                "Preview actions safely without moving mouse or keyboard",
                            )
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

    fn render_companion_stage(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        snap: &LiveSessionSnapshot,
    ) {
        let avail_w = ui.available_width();
        let avail_h = ui.available_height();
        let compact = avail_h < 520.0;
        let stage_w = avail_w.min(STAGE_MAX_WIDTH);
        let side_pad = ((avail_w - stage_w) * 0.5).max(0.0);
        let orb_size = if compact { 120.0 } else { 144.0 };

        egui::ScrollArea::vertical()
            .id_salt("skystrike-companion-scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if side_pad > 0.0 {
                        ui.add_space(side_pad);
                    }
                    ui.vertical(|ui| {
                        ui.set_width(stage_w);

                        // Hero Voice Orb Stage
                        ui.add_space(if compact { 2.0 } else { 8.0 });
                        ui.vertical_centered(|ui| {
                            let orb_resp = paint_voice_orb(
                                ui,
                                p,
                                snap,
                                self.safety_hooks.is_aborted(),
                                orb_size,
                            );
                            if orb_resp.clicked() {
                                if matches!(snap.voice_setup, VoiceSetupState::NeedsDownload { .. })
                                {
                                    self.voice_setup_dismissed = false;
                                }
                                self.toggle_listening(snap.listening);
                            }

                            ui.add_space(if compact { 8.0 } else { 12.0 });
                            let needs_consent =
                                matches!(snap.voice_setup, VoiceSetupState::NeedsDownload { .. });
                            let hero_title = if self.safety_hooks.is_aborted() {
                                "Actions stopped"
                            } else if snap.listening && snap.voice_setup.is_ready() {
                                if snap.vad_speech_active {
                                    "Listening..."
                                } else {
                                    "Listening — speak a command"
                                }
                            } else if snap.voice_setup.is_downloading() {
                                "Setting up fast offline voice..."
                            } else if matches!(snap.voice_setup, VoiceSetupState::Failed { .. }) {
                                "Voice setup paused"
                            } else if needs_consent {
                                if self.voice_setup_dismissed {
                                    "Text commands ready"
                                } else {
                                    "Talk offline with SkyStrike"
                                }
                            } else {
                                "Click to Talk"
                            };

                            ui.label(
                                RichText::new(hero_title)
                                    .font(font_display(if compact { 20.0 } else { 22.0 }))
                                    .color(p.text),
                            );
                            ui.add_space(4.0);

                            if snap.voice_setup.is_downloading() {
                                if let Some(frac) = snap.voice_setup.progress_fraction() {
                                    ui.add(
                                        egui::ProgressBar::new(frac)
                                            .desired_width(320.0)
                                            .fill(p.sky_accent)
                                            .text(snap.voice_setup.summary()),
                                    );
                                }
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(
                                        "You can type commands below while voice finishes installing.",
                                    )
                                    .font(font_body(13.0))
                                    .color(p.text_secondary),
                                );
                            } else if let VoiceSetupState::Failed { message } = &snap.voice_setup {
                                ui.label(
                                    RichText::new(format!(
                                        "Couldn't finish downloading local voice ({message}). Typing commands still works."
                                    ))
                                    .font(font_body(13.0))
                                    .color(p.text_secondary),
                                );
                                ui.add_space(6.0);
                                if primary_button(ui, p, "Retry Voice Setup").clicked() {
                                    self.session.send(LiveSessionCommand::RetryVoiceSetup);
                                }
                            } else if needs_consent && self.voice_setup_dismissed {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "Type below anytime  ·  {}",
                                            snap.provider_label
                                        ))
                                        .font(font_body(13.0))
                                        .color(p.text_secondary),
                                    );
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("Enable offline voice (~680 MB)")
                                                    .font(font_semibold(12.5))
                                                    .color(p.accent_text),
                                            )
                                            .frame(false),
                                        )
                                        .clicked()
                                    {
                                        self.voice_setup_dismissed = false;
                                    }
                                });
                            } else if needs_consent {
                                ui.label(
                                    RichText::new(format!(
                                        "Approve local voice download below to talk  ·  {}",
                                        snap.provider_label
                                    ))
                                    .font(font_body(13.0))
                                    .color(p.text_secondary),
                                );
                            } else if snap.listening {
                                ui.horizontal(|ui| {
                                    let label_w = 340.0;
                                    ui.allocate_ui_with_layout(
                                        Vec2::new(label_w, 26.0),
                                        Layout::centered_and_justified(
                                            egui::Direction::LeftToRight,
                                        ),
                                        |ui| {
                                            ui.label(
                                                RichText::new(
                                                    "Click orb to pause  ·  Press Esc twice anytime to stop",
                                                )
                                                .font(font_body(13.0))
                                                .color(p.text_secondary),
                                            );
                                        },
                                    );
                                });
                                ui.add_space(6.0);
                                let stop_btn = egui::Button::new(
                                    RichText::new("Stop (Esc×2)")
                                        .font(font_semibold(12.5))
                                        .color(Color32::WHITE),
                                )
                                .fill(p.danger_fill)
                                .corner_radius(CornerRadius::same(16))
                                .min_size(Vec2::new(112.0, 28.0));
                                if ui.add(stop_btn).clicked() {
                                    self.session.send(LiveSessionCommand::StopAll);
                                }
                            } else {
                                let sub = format!(
                                    "Hold Right Ctrl anytime  ·  {}  ·  {}",
                                    match &snap.voice_setup {
                                        VoiceSetupState::Ready { engine_name, .. } =>
                                            format!("{engine_name} ready"),
                                        _ => "Voice ready".into(),
                                    },
                                    snap.provider_label
                                );
                                ui.label(
                                    RichText::new(sub)
                                        .font(font_body(13.0))
                                        .color(p.text_secondary),
                                );
                            }
                        });

                        // First-Time Voice Setup consent card (~680 MB downloaded only on approval)
                        if matches!(snap.voice_setup, VoiceSetupState::NeedsDownload { .. })
                            && !self.voice_setup_dismissed
                        {
                            ui.add_space(if compact { 10.0 } else { 14.0 });
                            self.render_voice_consent_card(ui, p, compact);
                        }

                        // Conditional inline onboarding card when a complex request needs an AI brain
                        if snap.needs_provider_setup {
                            ui.add_space(if compact { 10.0 } else { 14.0 });
                            self.render_inline_ai_onboarding(ui, p, snap);
                        }

                        ui.add_space(if compact { 12.0 } else { 16.0 });

                        // Conversation & Action Feed
                        if snap.turn_log.is_empty() {
                            self.render_starter_chips(ui, p, snap);
                        } else {
                            for turn in &snap.turn_log {
                                render_conversation_turn(ui, p, turn);
                                ui.add_space(12.0);
                            }
                        }
                        ui.add_space(8.0);
                    });
                });
            });
    }

    fn render_voice_consent_card(&mut self, ui: &mut egui::Ui, p: &Palette, compact: bool) {
        let pad_y = if compact { 10 } else { 14 };
        egui::Frame::new()
            .fill(p.surface)
            .stroke(Stroke::new(1.0, p.border))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::symmetric(16, pad_y))
            .show(ui, |ui| {
                ui.label(
                    RichText::new("Set up fast offline voice (~680 MB)")
                        .font(font_semibold(15.0))
                        .color(p.text),
                );
                ui.add_space(3.0);
                ui.label(
                    RichText::new(
                        "Everything runs locally on your PC — no audio leaves your device. Stored in %LOCALAPPDATA%\\PWDS\\SkyStrike\\.",
                    )
                    .font(font_body(12.5))
                    .color(p.text_secondary),
                );
                ui.add_space(if compact { 6.0 } else { 8.0 });

                for (dot_color, name, detail) in [
                    (
                        p.accent,
                        "NVIDIA Parakeet V3 INT8",
                        "On-device speech recognition (~660 MB · CC-BY-4.0)",
                    ),
                    (
                        p.sky_accent,
                        "Silero VAD v4",
                        "Smart speech pause & barge-in detection (~2 MB · MIT)",
                    ),
                    (
                        p.ok_dot,
                        "Microsoft ONNX Runtime",
                        "Local neural runtime (~20 MB · MIT)",
                    ),
                ] {
                    ui.horizontal(|ui| {
                        let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                        ui.painter().circle_filled(dot_rect.center(), 3.5, dot_color);
                        ui.label(RichText::new(name).font(font_semibold(12.5)).color(p.text));
                        ui.label(
                            RichText::new(format!("— {detail}"))
                                .font(font_body(12.0))
                                .color(p.text_secondary),
                        );
                    });
                }

                ui.add_space(if compact { 6.0 } else { 10.0 });
                ui.checkbox(
                    &mut self.voice_consent_checked,
                    RichText::new(
                        "Allow SkyStrike to download and store local voice models (~680 MB)",
                    )
                    .font(font_body(12.5))
                    .color(p.text),
                );

                ui.add_space(if compact { 6.0 } else { 8.0 });
                ui.horizontal(|ui| {
                    let approve_btn = ui.add_enabled(
                        self.voice_consent_checked,
                        primary_button_widget(p, "Download & Enable Voice"),
                    );
                    if approve_btn.clicked() {
                        self.voice_setup_dismissed = false;
                        self.session
                            .send(LiveSessionCommand::ApproveAndStartVoiceSetup);
                    }
                    ui.add_space(8.0);
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("Use text only for now")
                                    .font(font_body(12.5))
                                    .color(p.weak_text),
                            )
                            .frame(false),
                        )
                        .clicked()
                    {
                        self.voice_setup_dismissed = true;
                    }
                });
            });
    }

    fn render_inline_ai_onboarding(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        snap: &LiveSessionSnapshot,
    ) {
        egui::Frame::new()
            .fill(p.surface)
            .stroke(Stroke::new(1.0, p.border))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::same(16))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Connect an AI brain")
                            .font(font_semibold(15.0))
                            .color(p.text),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Dismiss")
                                        .font(font_body(12.0))
                                        .color(p.weak_text),
                                )
                                .frame(false),
                            )
                            .clicked()
                        {
                            self.session.send(LiveSessionCommand::DismissProviderSetup);
                        }
                    });
                });
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Sign in with ChatGPT or paste any OpenAI, Gemini, Claude, or OpenRouter API key. Simple desktop commands like scroll, zoom, and open already work locally.",
                    )
                    .font(font_body(13.0))
                    .color(p.text_secondary),
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    let key_edit = ui.add(
                        egui::TextEdit::singleline(&mut self.onboarding_key_input)
                            .password(true)
                            .desired_width((ui.available_width() - 250.0).max(200.0))
                            .hint_text("Paste API key (sk-..., AIza..., sk-ant-..., sk-or-...)"),
                    );
                    let enter_save =
                        key_edit.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                    if primary_button(ui, p, "Save Key").clicked() || enter_save {
                        let key = std::mem::take(&mut self.onboarding_key_input);
                        self.session.send(LiveSessionCommand::SaveProviderKey {
                            key,
                            preferred_route: None,
                        });
                    }
                    if quiet_pill_button(ui, p, "Sign in with ChatGPT", false).clicked() {
                        self.session.send(LiveSessionCommand::LaunchCodexSignIn);
                    }
                });
                if let Some(notice) = &snap.provider_notice {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(notice)
                            .font(font_body(12.5))
                            .color(p.accent_text),
                    );
                }
            });
    }

    fn render_starter_chips(&mut self, ui: &mut egui::Ui, p: &Palette, snap: &LiveSessionSnapshot) {
        ui.vertical_centered(|ui| {
            ui.label(
                RichText::new("Try a command")
                    .font(font_body(13.0))
                    .color(p.weak_text),
            );
            ui.add_space(10.0);
            ui.horizontal_wrapped(|ui| {
                let chip_space = 8.0;
                let suggestions = [
                    "Scroll down",
                    "New tab",
                    "Show screen numbers",
                    "Open Notepad",
                ];
                let est_row_w = 460.0_f32.min(ui.available_width());
                let pad = ((ui.available_width() - est_row_w) * 0.5).max(0.0);
                if pad > 0.0 {
                    ui.add_space(pad);
                }
                for phrase in suggestions {
                    let btn = egui::Button::new(
                        RichText::new(phrase)
                            .font(font_body(13.0))
                            .color(p.text_secondary),
                    )
                    .fill(p.surface)
                    .stroke(Stroke::new(1.0, p.border))
                    .corner_radius(CornerRadius::same(18))
                    .min_size(Vec2::new(0.0, 32.0));
                    if ui.add(btn).clicked() {
                        if phrase == "Show screen numbers" {
                            self.show_numbers = !self.show_numbers;
                            self.overlay.set_badges(if self.show_numbers {
                                self.badges.clone()
                            } else {
                                Vec::new()
                            });
                            self.push_policy_to_session();
                            self.toggle_overlay();
                        } else {
                            self.session
                                .send(LiveSessionCommand::SubmitTextTurn(phrase.to_string()));
                        }
                    }
                    ui.add_space(chip_space);
                }
            });

            if !snap.provider_ready && !snap.auto_detecting_provider {
                ui.add_space(14.0);
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("Connect an AI key or ChatGPT for multi-step tasks ->")
                                .font(font_body(12.5))
                                .color(p.sky_accent),
                        )
                        .frame(false),
                    )
                    .clicked()
                {
                    self.view = StudioView::Providers;
                }
            }
        });
    }

    fn render_bottom_composer(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        snap: &LiveSessionSnapshot,
    ) {
        egui::Panel::bottom("skystrike-composer-bar")
            .frame(
                egui::Frame::new()
                    .fill(p.panel)
                    .inner_margin(Margin::symmetric(24, 12))
                    .stroke(Stroke::new(1.0, p.border)),
            )
            .show(ui, |ui| {
                let avail_w = ui.available_width();
                let dock_w = avail_w.min(STAGE_MAX_WIDTH);
                let side_pad = ((avail_w - dock_w) * 0.5).max(0.0);

                ui.horizontal(|ui| {
                    if side_pad > 0.0 {
                        ui.add_space(side_pad);
                    }
                    ui.vertical(|ui| {
                        ui.set_width(dock_w);
                        egui::Frame::new()
                            .fill(p.surface)
                            .stroke(Stroke::new(1.0, p.border))
                            .corner_radius(CornerRadius::same(12))
                            .inner_margin(Margin::symmetric(12, 8))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    let input_w = (dock_w - 190.0).max(220.0);
                                    let edit = ui.add(
                                        egui::TextEdit::singleline(&mut self.composer_input)
                                            .desired_width(input_w)
                                            .frame(egui::Frame::NONE)
                                            .font(font_body(14.0))
                                            .hint_text(
                                                "Say or type what you want SkyStrike to do...",
                                            ),
                                    );
                                    let submit_enter = edit.lost_focus()
                                        && ui.input(|i| i.key_pressed(Key::Enter));

                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        if primary_button(ui, p, "Run").clicked() || submit_enter {
                                            self.submit_composer();
                                        }
                                        ui.add_space(4.0);
                                        if quiet_pill_button(ui, p, "Numbers", self.show_numbers)
                                            .on_hover_text(
                                                "Show clickable element numbers on screen",
                                            )
                                            .clicked()
                                        {
                                            self.show_numbers = !self.show_numbers;
                                            self.overlay.set_badges(if self.show_numbers {
                                                self.badges.clone()
                                            } else {
                                                Vec::new()
                                            });
                                            self.push_policy_to_session();
                                        }
                                    });
                                });
                            });

                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            let left_note = if !snap.status_message.is_empty() {
                                snap.status_message.as_str()
                            } else {
                                self.status_line.as_str()
                            };
                            ui.label(
                                RichText::new(left_note)
                                    .font(font_body(11.5))
                                    .color(p.weak_text),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let timing = if snap.latency.e2e_ms > 0.0 {
                                    format!(
                                        "Last {:.0} ms  ·  Esc×2 Stop  ·  F1 Palette",
                                        snap.latency.e2e_ms
                                    )
                                } else {
                                    "Esc×2 Stop  ·  F1 Palette".to_string()
                                };
                                ui.label(
                                    RichText::new(timing)
                                        .font(font_mono(11.0))
                                        .color(p.weak_text),
                                );
                            });
                        });
                    });
                });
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

        ui.horizontal(|ui| {
            if pad > 0.0 {
                ui.add_space(pad);
            }
            ui.vertical(|ui| {
                ui.set_width(content_w);

                // Clean top Settings navigation bar (no left sidebar!)
                ui.horizontal_wrapped(|ui| {
                    let back_btn = egui::Button::new(
                        RichText::new("<- Back")
                            .font(font_semibold(13.0))
                            .color(p.text),
                    )
                    .fill(p.surface)
                    .stroke(Stroke::new(1.0, p.border))
                    .corner_radius(CornerRadius::same(8))
                    .min_size(Vec2::new(76.0, 30.0));
                    if ui.add(back_btn).clicked() {
                        self.view = StudioView::Workspace;
                    }
                    ui.add_space(10.0);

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

                ui.add_space(12.0);
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.set_width(content_w);
                        match self.view {
                            StudioView::ModelsSpeech | StudioView::VoiceEcho => {
                                self.render_models_speech_view(ui, p, snap);
                                ui.add_space(14.0);
                                self.render_voice_diagnostics_section(ui, p, snap);
                            }
                            StudioView::Providers => self.render_providers_view(ui, p, snap),
                            StudioView::Safety => self.render_safety_view(ui, p),
                            StudioView::Workflows | StudioView::McpTools => {
                                self.render_workflows_view(ui, p);
                                ui.add_space(14.0);
                                self.render_mcp_view(ui, p);
                            }
                            StudioView::SkyProto | StudioView::UiaPrefetch => {
                                self.render_skyproto_view(ui, p, snap);
                                ui.add_space(14.0);
                                self.render_uia_view(ui, p);
                            }
                            StudioView::Workspace => {}
                        }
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

    fn render_models_speech_view(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        snap: &LiveSessionSnapshot,
    ) {
        ui.label(
            RichText::new("Voice & Speech Models")
                .font(font_display(20.0))
                .color(p.text),
        );
        ui.label(
            RichText::new(format!(
                "Auto-managed cache: {}  ·  ONNX Runtime: {}",
                snap.models_root.display(),
                if snap.ort_present {
                    "Installed"
                } else {
                    "Pending download"
                }
            ))
            .font(font_body(13.0))
            .color(p.text_secondary),
        );
        ui.add_space(12.0);

        studio_card(ui, p, "Speech Recognition & Hardware", |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Engine")
                        .font(font_semibold(13.5))
                        .color(p.text),
                );
                for &engine in SpeechEngineKind::ALL {
                    if quiet_pill_button(ui, p, engine.display_name(), snap.speech_engine == engine)
                        .clicked()
                    {
                        self.session
                            .send(LiveSessionCommand::SetSpeechEngine(engine));
                    }
                }
            });
            ui.add_space(4.0);
            ui.label(
                RichText::new(snap.speech_engine.language_summary())
                    .font(font_body(12.5))
                    .color(p.text_secondary),
            );
            ui.add_space(10.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Accelerator")
                        .font(font_semibold(13.5))
                        .color(p.text),
                );
                for &acc in AcceleratorMode::ALL {
                    if quiet_pill_button(ui, p, acc.label(), snap.accelerator == acc).clicked() {
                        self.session.send(LiveSessionCommand::SetAccelerator(acc));
                    }
                }
            });
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if quiet_pill_button(ui, p, "Verify / Auto-Install Voice Setup", false).clicked() {
                    self.session.send(LiveSessionCommand::RetryVoiceSetup);
                }
                ui.label(
                    RichText::new(snap.voice_setup.summary())
                        .font(font_body(12.5))
                        .color(p.sky_accent),
                );
            });
        });

        ui.add_space(12.0);
        studio_card(ui, p, "Two-Way Spoken Reply (TTS)", |ui| {
            ui.horizontal_wrapped(|ui| {
                let mut muted = snap.tts_muted;
                if ui.checkbox(&mut muted, "Mute spoken replies").changed() {
                    self.session.send(LiveSessionCommand::SetTtsMuted(muted));
                }
                ui.add_space(8.0);
                let active_voice_label = snap
                    .selected_voice_id
                    .as_ref()
                    .and_then(|id| snap.available_voices.iter().find(|v| &v.id == id))
                    .map_or("System Default", |v| v.display_name.as_str());
                egui::ComboBox::from_id_salt("settings-tts-voice")
                    .selected_text(active_voice_label)
                    .width(210.0)
                    .show_ui(ui, |ui| {
                        for voice in &snap.available_voices {
                            let is_sel =
                                snap.selected_voice_id.as_deref() == Some(voice.id.as_str());
                            if ui
                                .selectable_label(
                                    is_sel,
                                    format!("{} ({})", voice.display_name, voice.language),
                                )
                                .clicked()
                            {
                                self.session
                                    .send(LiveSessionCommand::SetTtsVoice(Some(voice.id.clone())));
                            }
                        }
                    });
            });
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.live_tts_phrase)
                        .desired_width(300.0)
                        .hint_text("Phrase to speak aloud"),
                );
                if primary_button(ui, p, "Speak Test").clicked() {
                    self.session
                        .send(LiveSessionCommand::SpeakTest(self.live_tts_phrase.clone()));
                }
                if quiet_pill_button(ui, p, "Stop Audio", false).clicked() {
                    self.session.send(LiveSessionCommand::StopAll);
                }
            });
        });

        ui.add_space(12.0);
        studio_card(ui, p, "Installed & Optional Voice Models", |ui| {
            if let Some(err) = &snap.download_error {
                ui.label(RichText::new(format!("Download error: {err}")).color(p.error_text));
                ui.add_space(6.0);
            }
            for (idx, entry) in snap.catalog.iter().enumerate() {
                let is_downloading = snap
                    .active_download
                    .as_ref()
                    .filter(|(id, _)| *id == entry.spec.id);
                if idx > 0 {
                    ui.add_space(8.0);
                    ui.separator();
                    ui.add_space(8.0);
                }
                ui.horizontal(|ui| {
                    let (status_txt, status_col) = match &entry.status {
                        ModelInstallStatus::Ready { total_bytes } => (
                            format!("Ready ({:.0} MB)", (*total_bytes as f64) / 1_048_576.0),
                            p.ok_dot,
                        ),
                        ModelInstallStatus::Partial { downloaded_bytes } => (
                            format!(
                                "Partial ({:.0} MB)",
                                (*downloaded_bytes as f64) / 1_048_576.0
                            ),
                            p.warn_text,
                        ),
                        ModelInstallStatus::Missing => ("Not installed".into(), p.weak_text),
                    };
                    ui.label(
                        RichText::new(entry.spec.title)
                            .font(font_semibold(14.0))
                            .color(p.text),
                    );
                    ui.label(
                        RichText::new(format!(
                            "~{} MB  ·  {status_txt}",
                            entry.spec.approx_size_mb
                        ))
                        .font(font_body(12.5))
                        .color(status_col),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if entry.status.is_ready() {
                            if quiet_pill_button(ui, p, "Remove", false).clicked() {
                                self.session
                                    .send(LiveSessionCommand::DeleteModel(entry.spec.id));
                            }
                        } else if is_downloading.is_none()
                            && primary_button(
                                ui,
                                p,
                                &format!("Download {}", model_spec(entry.spec.id).slug),
                            )
                            .clicked()
                        {
                            self.session
                                .send(LiveSessionCommand::DownloadModel(entry.spec.id));
                        }
                    });
                });
                ui.label(
                    RichText::new(entry.spec.description)
                        .font(font_body(12.5))
                        .color(p.text_secondary),
                );
                if let Some((_, prog)) = is_downloading {
                    ui.add_space(4.0);
                    ui.add(
                        egui::ProgressBar::new((prog.percentage / 100.0).clamp(0.0, 1.0)).text(
                            format!(
                                "{} — {:.0}% ({:.1} MB/s)",
                                prog.stage,
                                prog.percentage,
                                prog.bytes_per_sec / 1_048_576.0
                            ),
                        ),
                    );
                }
            }
        });
    }

    fn render_voice_diagnostics_section(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        snap: &LiveSessionSnapshot,
    ) {
        studio_card(ui, p, "Audio Hardware, Echo Cancel & GPU", |ui| {
            ui.horizontal(|ui| {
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
            ui.horizontal(|ui| {
                ui.label(RichText::new("Spoken:").color(p.text_secondary));
                ui.text_edit_singleline(&mut self.echo_test_tts);
                ui.label(RichText::new("Mic:").color(p.text_secondary));
                ui.text_edit_singleline(&mut self.echo_test_heard);
                if quiet_pill_button(ui, p, "Check Self-Echo", false).clicked() {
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

    fn render_providers_view(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        snap: &LiveSessionSnapshot,
    ) {
        ui.label(
            RichText::new("AI Brain & Provider Keys")
                .font(font_display(20.0))
                .color(p.text),
        );
        ui.label(
            RichText::new(format!(
                "Status: {}  ·  Auto-detects Windows Credential Manager, env keys, Ollama/LM Studio, and ChatGPT Codex.",
                snap.provider_label
            ))
            .font(font_body(13.0))
            .color(p.text_secondary),
        );
        ui.add_space(12.0);

        studio_card(ui, p, "Add API Key or Sign In", |ui| {
            ui.horizontal(|ui| {
                let edit = ui.add(
                    egui::TextEdit::singleline(&mut self.key_prefix_probe)
                        .password(true)
                        .desired_width(340.0)
                        .hint_text("Paste any API key (sk-..., AIza..., sk-ant-..., sk-or-...)"),
                );
                if edit.changed() {
                    self.detected_route = detect_route_from_key_prefix(&self.key_prefix_probe);
                    if let Some(r) = self.detected_route {
                        self.selected_route = r;
                    }
                }
                if primary_button(ui, p, "Save to Vault").clicked() {
                    let key = std::mem::take(&mut self.key_prefix_probe);
                    self.session.send(LiveSessionCommand::SaveProviderKey {
                        key,
                        preferred_route: Some(self.selected_route),
                    });
                }
                if quiet_pill_button(ui, p, "Sign in with ChatGPT", false).clicked() {
                    self.session.send(LiveSessionCommand::LaunchCodexSignIn);
                }
                if quiet_pill_button(ui, p, "Re-detect", false).clicked() {
                    self.session.send(LiveSessionCommand::ProbeProviders);
                }
            });
            ui.add_space(6.0);
            let detected = self.detected_route.map_or(
                "Select a provider below or paste a key to auto-detect",
                |r| r.display_name(),
            );
            ui.label(
                RichText::new(format!(
                    "Detected: {detected}  ·  Active route: {}  ·  Codex tool `{CODEX_TOOL_NAME}` ({} disabled risky tools)",
                    self.selected_route.display_name(),
                    DISABLE_FEATURES.len()
                ))
                .font(font_body(12.5))
                .color(p.accent_text),
            );
            if let Some(notice) = &snap.provider_notice {
                ui.add_space(4.0);
                ui.label(RichText::new(notice).color(p.ok_dot));
            }
        });

        ui.add_space(12.0);
        studio_card(ui, p, "Available Providers", |ui| {
            for &route in ProviderRoute::ALL {
                let selected = self.selected_route == route;
                ui.horizontal(|ui| {
                    if quiet_pill_button(ui, p, route.display_name(), selected).clicked() {
                        self.selected_route = route;
                        self.push_policy_to_session();
                    }
                    ui.label(
                        RichText::new(format!(
                            "{}  ·  {}",
                            route.default_model(),
                            route.default_base_url()
                        ))
                        .font(font_mono(11.5))
                        .color(p.weak_text),
                    );
                });
            }
        });
    }

    fn render_safety_view(&mut self, ui: &mut egui::Ui, p: &Palette) {
        ui.label(
            RichText::new("Safety, Mode & Privacy")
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

        studio_card(ui, p, "Execution Mode & Guard Policy", |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Mode")
                        .font(font_semibold(13.5))
                        .color(p.text),
                );
                for (mode, label) in [
                    (AgentMode::Drive, "Drive (Active Desktop)"),
                    (AgentMode::Guide, "Guide (Highlight Only)"),
                    (AgentMode::Background, "Background (--private APP)"),
                    (AgentMode::DryRun, "Dry-Run (Preview)"),
                ] {
                    if quiet_pill_button(ui, p, label, self.mode == mode).clicked() {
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
                    (PermissionMode::Auto, "Auto (Ask critical)"),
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
                        .hint_text("notepad, code, chrome..."),
                );
                if primary_button(ui, p, "Bind App").clicked() {
                    let trimmed = self.private_app_input.trim().to_string();
                    self.private_target = (!trimmed.is_empty()).then_some(trimmed);
                    if self.private_target.is_some() {
                        self.mode = AgentMode::Background;
                    }
                    self.push_policy_to_session();
                }
                if self.private_target.is_some()
                    && quiet_pill_button(ui, p, "Clear", false).clicked()
                {
                    self.private_target = None;
                    self.private_app_input.clear();
                    self.push_policy_to_session();
                }
            });
        });

        ui.add_space(12.0);
        studio_card(ui, p, "Windows Hook & UIPI Integrity", |ui| {
            ui.label(
                RichText::new(format!(
                    "Caller RID 0x{:04X}  ·  Target RID 0x{:04X}  ·  UIPI Allowed: {}  ·  Drift Guard <= {:.1}%",
                    self.uipi_status.caller_rid,
                    self.uipi_status.target_rid,
                    self.uipi_status.allowed,
                    MAX_CHANGED_FRACTION * 100.0
                ))
                .font(font_mono(12.0))
                .color(p.text),
            );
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
                if quiet_pill_button(ui, p, "Reset Safety Latch", false).clicked() {
                    self.safety_hooks.reset();
                    self.status_line = "Safety latch reset".into();
                }
            });
        });

        ui.add_space(12.0);
        studio_card(ui, p, "DSL Sandbox Evaluator", |ui| {
            ui.add(
                egui::TextEdit::multiline(&mut self.dsl_script)
                    .font(egui::TextStyle::Monospace)
                    .desired_rows(4)
                    .desired_width(f32::INFINITY),
            );
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if primary_button(ui, p, "Evaluate Safety").clicked() {
                    self.evaluate_dsl();
                }
                if quiet_pill_button(
                    ui,
                    p,
                    if self.overlay_visible {
                        "Hide Overlay Preview"
                    } else {
                        "Preview Screen Overlay"
                    },
                    self.overlay_visible,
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
            RichText::new("Macro Workflows & Guarded Tools")
                .font(font_display(20.0))
                .color(p.text),
        );
        ui.add_space(10.0);
        studio_card(ui, p, "Parameterized {{field}} Workflow Compiler", |ui| {
            ui.horizontal(|ui| {
                ui.label("Name");
                ui.text_edit_singleline(&mut self.workflow_name);
                if primary_button(ui, p, "Compile & Bind").clicked() {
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
        studio_card(ui, p, "Guarded MCP JSON-RPC 2.0 Tool Registry", |ui| {
            ui.label(
                RichText::new(format!(
                    "Active Policy: {policy:?} (derived from Safety guard)"
                ))
                .font(font_body(12.5))
                .color(p.text_secondary),
            );
            ui.add_space(8.0);
            for tool in &self.sample_mcp_tools {
                let res = check_mcp_tool_policy(tool, policy, false);
                let (tag, col) = match res {
                    Ok(()) => ("Permitted", p.ok_dot),
                    Err(skystrike_providers::ProviderError::ConfirmationRequired(_)) => {
                        ("Approval Required", p.warn_text)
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
            RichText::new("Engine Diagnostics & SkyProto Fabric")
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

        studio_card(ui, p, "Native WebRTC Media Engine", |ui| {
            ui.horizontal(|ui| {
                if primary_button(ui, p, "Run WebRTC Loopback Self-Test").clicked() {
                    self.session.send(LiveSessionCommand::RunWebRtcSelfTest);
                }
                if let Some(summary) = &snap.webrtc_selftest_summary {
                    ui.label(RichText::new(summary).font(font_mono(12.0)).color(p.ok_dot));
                } else {
                    ui.label(
                        RichText::new("SDP offer/answer + DTLS/SRTP + dcid=0 SCTP ready")
                            .font(font_body(12.5))
                            .color(p.text_secondary),
                    );
                }
            });
        });
        ui.add_space(12.0);

        studio_card(
            ui,
            p,
            "Priority Lanes (Strict Preemption Hierarchy)",
            |ui| {
                let lanes = [
                    (
                        Lane::Action,
                        "Lane 3 — Action DSL, Speculative Risk, and P0 Cancel Preemption",
                        FrameFlags::PREEMPT,
                    ),
                    (
                        Lane::Voice,
                        "Lane 0 — Full-Duplex 20 ms Opus/PCM16 Audio & VAD Early-STT Frames",
                        FrameFlags::NONE,
                    ),
                    (
                        Lane::Uia,
                        "Lane 2 — Postcard Compact Binary UIA Tree & SHM Arena Deltas",
                        FrameFlags::DELTA,
                    ),
                    (
                        Lane::Visual,
                        "Lane 1 — DXGI 64x64 Dirty Tiles & Pre-Redacted JPEG Keyframes",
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
            },
        );
    }

    fn render_uia_view(&mut self, ui: &mut egui::Ui, p: &Palette) {
        studio_card(ui, p, "Speculative UIA Prefetch & Delta Inspector", |ui| {
            ui.label(
                RichText::new(format!(
                    "Job-Object --uia-worker ({UIA_WATCHDOG_TIMEOUT_MS} ms watchdog)  ·  SetWinEventHook ({WINEVENT_DEBOUNCE_MS} ms debounce)  ·  Arena Gen {}  ·  {} speculative target(s)",
                    self.prefetch_risk.generation(),
                    self.speculative_targets.len(),
                ))
                .font(font_body(12.5))
                .color(p.text_secondary),
            );
            ui.add_space(8.0);
            for (idx, el) in self.sample_elements.iter().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("#{} {} ({})", idx + 1, el.name, el.control_type))
                            .color(p.text),
                    );
                    ui.label(
                        RichText::new(format!("{:?}", el.bounds))
                            .font(font_mono(11.5))
                            .color(p.weak_text),
                    );
                });
            }
            ui.add_space(6.0);
            ui.label(
                RichText::new(format!("Delta diff: {}", self.uia_delta_preview))
                    .font(font_mono(11.5))
                    .color(p.accent_text),
            );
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
                    "Pause Voice Listening"
                } else {
                    "Start Voice Listening"
                },
                category: "Voice",
                action: PaletteAction::ToggleListening,
            },
            PaletteEntry {
                label: "Voice Companion (Home)",
                category: "View",
                action: PaletteAction::SwitchView(StudioView::Workspace),
            },
            PaletteEntry {
                label: "Settings: Voice & Models",
                category: "Settings",
                action: PaletteAction::SwitchView(StudioView::ModelsSpeech),
            },
            PaletteEntry {
                label: "Settings: AI Brain & Keys",
                category: "Settings",
                action: PaletteAction::SwitchView(StudioView::Providers),
            },
            PaletteEntry {
                label: "Settings: Safety & Privacy",
                category: "Settings",
                action: PaletteAction::SwitchView(StudioView::Safety),
            },
            PaletteEntry {
                label: "Settings: Macro Workflows & MCP",
                category: "Settings",
                action: PaletteAction::SwitchView(StudioView::Workflows),
            },
            PaletteEntry {
                label: "Settings: Engine Diagnostics",
                category: "Settings",
                action: PaletteAction::SwitchView(StudioView::SkyProto),
            },
            PaletteEntry {
                label: "Toggle Screen Overlay Preview",
                category: "Screen",
                action: PaletteAction::ToggleOverlay,
            },
            PaletteEntry {
                label: "Toggle Element Numbers",
                category: "Screen",
                action: PaletteAction::ToggleNumbers,
            },
            PaletteEntry {
                label: "Theme: PWDS Dark Studio",
                category: "Appearance",
                action: PaletteAction::SetTheme(ThemeChoice::Dark),
            },
            PaletteEntry {
                label: "Theme: Studio Light",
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
                RichText::new("Quick Actions")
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
                PaletteAction::SetTheme(t) => self.theme = t,
                PaletteAction::ToggleOverlay => self.toggle_overlay(),
                PaletteAction::ToggleListening => self.toggle_listening(snap.listening),
                PaletteAction::ToggleNumbers => {
                    self.show_numbers = !self.show_numbers;
                    self.push_policy_to_session();
                }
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
                    "Native Windows voice companion and ultra-low-latency desktop automation powered by local Parakeet V3 speech, 4-lane SkyProto transport, and hardware-enforced safety.",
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
    let time = ui.input(|i| i.time) as f32;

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

fn render_conversation_turn(
    ui: &mut egui::Ui,
    p: &Palette,
    turn: &crate::session::SessionTurnRecord,
) {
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
                    let meta = format!("{:.0} ms  ·  {}", turn.latency.e2e_ms, turn.path_summary);
                    ui.label(RichText::new(meta).font(font_mono(11.5)).color(p.weak_text));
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

fn default_sample_elements() -> Vec<UiElement> {
    vec![
        UiElement {
            name: "File".into(),
            control_type: "MenuItem".into(),
            bounds: [24, 34, 72, 56],
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: Some(false),
        },
        UiElement {
            name: "Send Report".into(),
            control_type: "Button".into(),
            bounds: [860, 440, 980, 474],
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        },
        UiElement {
            name: "Search Commands".into(),
            control_type: "Edit".into(),
            bounds: [320, 72, 580, 100],
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        },
    ]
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
