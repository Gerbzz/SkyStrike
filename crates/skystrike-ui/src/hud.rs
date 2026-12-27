//! PWDS 2026 Dark-Studio `eframe`/`egui` HUD for SkyStrike:
//! - Unified top studio bar, left view switcher, `#0c0e13` optical viewport, `#f97316` Strike
//!   Orange primary accent, Dark/Light/System theme selector, and `Ctrl+Shift+P` / `F1` Command
//!   Palette.
//! - Live interactive panels for Workspace, SkyProto 4-Lane Fabric, UIA Prefetch Inspector,
//!   Voice & Echo Cancel, 9-Route BYOK Providers + DPAPI Vault, Safety Gate & LL Hooks,
//!   `{{field}}` Macro Workflows, and Guarded MCP Tools.
//! - Embedded `SkyStrike-128.rgba` window icon + `PWDS-logo.png` About modal + `--capture OUT.png`
//!   deterministic proof screenshot exporter.

use std::{path::PathBuf, sync::Arc};

use egui::{
    Align, Color32, ColorImage, CornerRadius, FontId, Id, Key, KeyboardShortcut, Layout, Margin,
    Modifiers, RichText, Stroke, TextureHandle, TextureOptions, Vec2, ViewportCommand,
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
    workflows::{bind_workflow, compile_workflow},
};
use skystrike_providers::{
    codex::{CODEX_TOOL_NAME, DISABLE_FEATURES},
    mcp::{McpApprovalPolicy, McpToolInfo, check_mcp_tool_policy},
    router::{ProviderRoute, detect_route_from_key_prefix},
};
use skystrike_voice::{
    echo::TranscriptEcho,
    local_bridge::{LocalGpuAdapter, detect_local_gpu_adapters},
    models::{AcceleratorMode, ModelInstallStatus, SpeechEngineKind, model_spec},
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
    session::{LiveSessionCommand, LiveSessionHandle, LiveSessionSnapshot},
    theme::{ThemeChoice, apply_studio_visuals, palette, theme_preference},
};

const ICON_RGBA_BYTES: &[u8] = include_bytes!("../../../assets/branding/SkyStrike-128.rgba");
const PWDS_LOGO_PNG: &[u8] = include_bytes!("../../../assets/branding/PWDS-logo.png");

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

/// Active sidebar section in the PWDS Dark-Studio HUD.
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
        Self::SkyProto,
        Self::UiaPrefetch,
        Self::VoiceEcho,
        Self::ModelsSpeech,
        Self::Providers,
        Self::Safety,
        Self::Workflows,
        Self::McpTools,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Workspace => "Workspace",
            Self::SkyProto => "SkyProto Fabric",
            Self::UiaPrefetch => "UIA Prefetch",
            Self::VoiceEcho => "Voice & Echo",
            Self::ModelsSpeech => "Models & Speech",
            Self::Providers => "Providers & Vault",
            Self::Safety => "Safety & Hooks",
            Self::Workflows => "Macro Workflows",
            Self::McpTools => "MCP Tools",
        }
    }

    pub const fn short_tag(self) -> &'static str {
        match self {
            Self::Workspace => "CMD",
            Self::SkyProto => "4L",
            Self::UiaPrefetch => "UIA",
            Self::VoiceEcho => "AUD",
            Self::ModelsSpeech => "STT",
            Self::Providers => "LLM",
            Self::Safety => "SEC",
            Self::Workflows => "WFL",
            Self::McpTools => "MCP",
        }
    }
}

/// Launch options consumed when initializing `SkyStrikeApp`.
#[derive(Debug, Clone, Default)]
pub struct HudLaunchConfig {
    pub capture_out: Option<PathBuf>,
    pub private_target: Option<String>,
    pub initial_mode: Option<AgentMode>,
    pub enable_native_overlay: bool,
    pub enable_hooks: bool,
}

#[derive(Debug, Clone)]
struct PaletteEntry {
    label: &'static str,
    hint: &'static str,
    action: PaletteAction,
}

#[derive(Debug, Clone, Copy)]
enum PaletteAction {
    SwitchView(StudioView),
    SetTheme(ThemeChoice),
    ToggleOverlay,
    RunCommandDryRun,
    ToggleNumbers,
    OpenAbout,
    CloseApp,
}

/// Root `eframe::App` state implementing PWDS 2026 Dark-Studio UX and SkyStrike diagnostics.
pub struct SkyStrikeApp {
    view: StudioView,
    theme: ThemeChoice,
    mode: AgentMode,
    permission: PermissionMode,
    private_target: Option<String>,

    // Workspace & Command evaluation
    prompt_input: String,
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

    // Live Voice & Desktop Agent Session (v0.2.0)
    session: LiveSessionHandle,
    private_app_input: String,
    live_tts_phrase: String,

    // Voice & Local GPU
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
            .unwrap_or_else(|| "Full sync".into());

        let mode = config.initial_mode.unwrap_or(AgentMode::Drive);
        let permission = PermissionMode::Auto;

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
        let session = LiveSessionHandle::start(
            Arc::clone(&safety_hooks),
            mode,
            permission,
            config.private_target.clone(),
            ProviderRoute::OpenRouter,
            sample_elements.clone(),
        );

        #[cfg(windows)]
        let hook_monitor = if config.enable_hooks {
            skystrike_win::hooks::HookMonitor::start(Arc::clone(&safety_hooks)).ok()
        } else {
            None
        };

        let mut app = Self {
            view: StudioView::Workspace,
            theme: ThemeChoice::Dark,
            mode,
            permission,
            private_target: config.private_target,
            prompt_input: "scroll down".into(),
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
            live_tts_phrase: "SkyStrike two-way voice ready.".into(),
            audio_endpoints,
            gpu_adapters,
            vad_silence_threshold_db: AdaptiveEnergyVad::new(16_000).noise_floor_db(),
            echo_test_tts: "Click Submit to deploy release".into(),
            echo_test_heard: "click submit to deploy".into(),
            echo_suppressed_result: None,
            key_prefix_probe: "sk-or-v1-example".into(),
            detected_route: detect_route_from_key_prefix("sk-or-v1-example"),
            selected_route: ProviderRoute::OpenRouter,
            workflow_name: "deploy-check".into(),
            workflow_source: "[enabled] click 1\ntype {{summary}}\npress Ctrl+Enter".into(),
            workflow_fields: "summary=Release v0.2.0 ready".into(),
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
            status_line: "Ready — SkyStrike v0.2.0 Dark-Studio HUD active (Parakeet V3 + WebRTC)"
                .into(),
        };
        app.evaluate_prompt();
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

    pub fn evaluate_prompt(&mut self) {
        let ctx = InstantContext::default();
        match match_instant(&self.prompt_input, &ctx) {
            Some(cmd) => {
                self.instant_preview = format!("Instant Match (<10 us): {cmd:?}");
            }
            None => {
                self.instant_preview =
                    "No deterministic instant match — routes to VLM / planner".to_string();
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
                    let summary = format!("{cmd:?}");
                    let decision = gate.evaluate_with_permission(self.mode, self.permission, &cmd);
                    self.parsed_commands.push(cmd);
                    self.safety_decisions.push((summary, decision));
                }
                Err(e) => {
                    self.safety_decisions.push((
                        format!("DSL error: {e}"),
                        SafetyDecision::Block {
                            reason: e.to_string(),
                        },
                    ));
                }
            }
        }
        self.status_line = format!(
            "Evaluated {} DSL command(s) under {:?} ({:?})",
            self.parsed_commands.len(),
            self.mode,
            self.permission
        );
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
                            .map(|(i, s)| format!("{}. {s:?}", i + 1))
                            .collect::<Vec<_>>()
                            .join("\n");
                    }
                    Err(e) => {
                        self.workflow_output = format!("Bind error: {e}");
                    }
                }
            }
            Err(e) => {
                self.workflow_output = format!("Compile error: {e}");
            }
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
            self.status_line = "Overlay preview armed".into();
        } else {
            self.overlay.set_annotations(Vec::new());
            self.overlay.set_badges(Vec::new());
            self.status_line = "Overlay cleared".into();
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
        if self.capture_frames >= 3 && !self.screenshot_requested {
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
        if snap.listening || snap.active_download.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }

        for action in self.overlay.drain_actions() {
            match action {
                crate::overlay::OverlayAction::StopClicked => {
                    self.session.send(LiveSessionCommand::StopAll);
                    self.status_line = "STOP triggered from overlay pill".into();
                }
                crate::overlay::OverlayAction::ConfirmClicked => {
                    let _ = self.safety_hooks.arm_approval();
                    self.status_line = "Action confirmed via overlay pill".into();
                }
                crate::overlay::OverlayAction::BadgeClicked(idx) => {
                    self.status_line = format!("Clicked number badge #{idx}");
                }
                crate::overlay::OverlayAction::None => {}
            }
        }

        let p = palette::for_dark(ctx.global_style().visuals.dark_mode);

        // Top studio header bar
        egui::Panel::top("skystrike-top-bar")
            .frame(
                egui::Frame::new()
                    .fill(p.panel)
                    .inner_margin(Margin::symmetric(14, 8))
                    .stroke(Stroke::new(1.0, p.border)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if let Some(tex) = &self.brand_tex {
                        ui.add(egui::Image::new(tex).fit_to_exact_size(Vec2::splat(22.0)));
                    }
                    ui.label(
                        RichText::new("SkyStrike")
                            .font(FontId::proportional(16.0))
                            .strong()
                            .color(p.text),
                    );
                    pill_badge(ui, "PWDS STUDIO", p.surface, p.accent_text, p.border);
                    if let Some(target) = &self.private_target {
                        pill_badge(
                            ui,
                            &format!("PRIVATE: {target}"),
                            p.accent_soft,
                            p.accent_text,
                            p.accent,
                        );
                    }

                    ui.separator();
                    ui.label(RichText::new("Mode").small().color(p.text_secondary));
                    for (mode, label) in [
                        (AgentMode::Guide, "Guide"),
                        (AgentMode::Drive, "Drive"),
                        (AgentMode::Background, "Bg"),
                        (AgentMode::DryRun, "DryRun"),
                    ] {
                        if ui.selectable_label(self.mode == mode, label).clicked() {
                            self.mode = mode;
                            self.evaluate_dsl();
                            self.push_policy_to_session();
                        }
                    }

                    ui.separator();
                    ui.label(RichText::new("Guard").small().color(p.text_secondary));
                    for (perm, label) in [
                        (PermissionMode::RequestReview, "Review"),
                        (PermissionMode::Auto, "Auto"),
                        (PermissionMode::Turbo, "Turbo"),
                    ] {
                        if ui
                            .selectable_label(self.permission == perm, label)
                            .clicked()
                        {
                            self.permission = perm;
                            self.evaluate_dsl();
                            self.push_policy_to_session();
                        }
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.button("About").clicked() {
                            self.about_open = true;
                        }
                        if ui.button("Palette (F1)").clicked() {
                            self.palette_open = true;
                        }
                        for (choice, label) in [
                            (ThemeChoice::System, "Sys"),
                            (ThemeChoice::Light, "Light"),
                            (ThemeChoice::Dark, "Dark"),
                        ] {
                            if ui.selectable_label(self.theme == choice, label).clicked() {
                                self.theme = choice;
                            }
                        }
                    });
                });
            });

        // Bottom status strip
        egui::Panel::bottom("skystrike-status-bar")
            .frame(
                egui::Frame::new()
                    .fill(p.panel)
                    .inner_margin(Margin::symmetric(14, 5))
                    .stroke(Stroke::new(1.0, p.border)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let dot_color = if self.safety_hooks.is_aborted() {
                        p.error_text
                    } else {
                        p.ok_dot
                    };
                    ui.label(RichText::new("●").color(dot_color));
                    let footer_text = if snap.status_message.is_empty() {
                        &self.status_line
                    } else {
                        &snap.status_message
                    };
                    ui.label(RichText::new(footer_text).small().color(p.text_secondary));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!(
                                "v{}  |  STT {:.1}ms  |  E2E {:.1}ms  |  SkyProto {}B  |  UIPI {}",
                                env!("CARGO_PKG_VERSION"),
                                snap.latency.stt_ms,
                                snap.latency.e2e_ms,
                                SKYPROTO_HEADER_LEN,
                                if self.uipi_status.allowed {
                                    "OK"
                                } else {
                                    "BLOCKED"
                                }
                            ))
                            .small()
                            .color(p.weak_text),
                        );
                    });
                });
            });

        // Left navigation rail
        egui::Panel::left("skystrike-nav-rail")
            .exact_size(196.0)
            .frame(
                egui::Frame::new()
                    .fill(p.panel)
                    .inner_margin(Margin::symmetric(10, 12))
                    .stroke(Stroke::new(1.0, p.border)),
            )
            .show(ui, |ui| {
                ui.label(
                    RichText::new("SUBSYSTEMS")
                        .small()
                        .strong()
                        .color(p.weak_text),
                );
                ui.add_space(6.0);
                for &view in StudioView::ALL {
                    let selected = self.view == view;
                    let fill = if selected {
                        p.accent_soft
                    } else {
                        Color32::TRANSPARENT
                    };
                    let text_col = if selected { p.accent_text } else { p.text };
                    let border = if selected {
                        Stroke::new(1.0, p.accent)
                    } else {
                        Stroke::NONE
                    };
                    let btn = egui::Button::new(
                        RichText::new(format!("[{}] {}", view.short_tag(), view.label()))
                            .color(text_col),
                    )
                    .fill(fill)
                    .stroke(border)
                    .min_size(Vec2::new(174.0, 28.0));
                    if ui.add(btn).clicked() {
                        self.view = view;
                    }
                    ui.add_space(2.0);
                }

                ui.add_space(12.0);
                ui.separator();
                ui.add_space(8.0);
                let stop_btn = egui::Button::new(
                    RichText::new("EMERGENCY STOP (Escx2)")
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(Color32::from_rgb(0xb9, 0x1c, 0x1c))
                .min_size(Vec2::new(174.0, 30.0));
                if ui.add(stop_btn).clicked() {
                    self.session.send(LiveSessionCommand::StopAll);
                    self.status_line = "Emergency stop armed".into();
                }
            });

        // Main studio stage
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(p.canvas)
                    .inner_margin(Margin::same(16)),
            )
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| match self.view {
                    StudioView::Workspace => self.render_workspace_view(ui, p, &snap),
                    StudioView::SkyProto => self.render_skyproto_view(ui, p, &snap),
                    StudioView::UiaPrefetch => self.render_uia_view(ui, p),
                    StudioView::VoiceEcho => self.render_voice_view(ui, p, &snap),
                    StudioView::ModelsSpeech => self.render_models_speech_view(ui, p, &snap),
                    StudioView::Providers => self.render_providers_view(ui, p),
                    StudioView::Safety => self.render_safety_view(ui, p),
                    StudioView::Workflows => self.render_workflows_view(ui, p),
                    StudioView::McpTools => self.render_mcp_view(ui, p),
                });
            });

        if self.palette_open {
            self.render_command_palette(&ctx, p);
        }
        if self.about_open {
            self.render_about_modal(&ctx, p);
        }

        self.maybe_capture_proof(&ctx);
    }
}

impl SkyStrikeApp {
    fn render_workspace_view(
        &mut self,
        ui: &mut egui::Ui,
        p: &crate::theme::Palette,
        snap: &LiveSessionSnapshot,
    ) {
        ui.heading(RichText::new("Command Workspace & Live Voice Session").color(p.text));
        ui.label(
            RichText::new(
                "Handy Parakeet V3 STT -> Zero-LLM instant grammar (<10 us) -> SHM UIA + patchMatches -> Two-Way Spoken Voice-Back.",
            )
            .color(p.text_secondary),
        );
        ui.add_space(10.0);

        studio_card(ui, p, "Live Voice & Agent Session Bar", |ui| {
            ui.horizontal_wrapped(|ui| {
                if snap.listening {
                    let stop_btn = egui::Button::new(
                        RichText::new("Pause Listening")
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(Color32::from_rgb(0xb9, 0x1c, 0x1c));
                    if ui.add(stop_btn).clicked() {
                        self.session.send(LiveSessionCommand::SetListening(false));
                    }
                } else if primary_button(ui, p, "Start Listening").clicked() {
                    self.safety_hooks.reset();
                    self.session.send(LiveSessionCommand::SetListening(true));
                }

                let ptt_resp = ui.button(if snap.ptt_pressed {
                    "PTT ACTIVE (Release)"
                } else {
                    "Push-to-Talk (Hold / RCtrl)"
                });
                if ptt_resp.is_pointer_button_down_on() != snap.ptt_pressed {
                    self.session.send(LiveSessionCommand::SetPttPressed(
                        ptt_resp.is_pointer_button_down_on(),
                    ));
                }

                let mut ptt_mode = snap.ptt_mode;
                if ui.checkbox(&mut ptt_mode, "PTT Only").changed() {
                    self.session.send(LiveSessionCommand::SetPttMode(ptt_mode));
                }

                let mut dry_run = self.mode == AgentMode::DryRun;
                if ui.checkbox(&mut dry_run, "Dry-Run").changed() {
                    self.mode = if dry_run {
                        AgentMode::DryRun
                    } else {
                        AgentMode::Drive
                    };
                    self.evaluate_dsl();
                    self.push_policy_to_session();
                }

                let mut show_nums = self.show_numbers;
                if ui.checkbox(&mut show_nums, "Show Numbers").changed() {
                    self.show_numbers = show_nums;
                    self.overlay.set_badges(if self.show_numbers {
                        self.badges.clone()
                    } else {
                        Vec::new()
                    });
                    self.push_policy_to_session();
                }

                let mut muted = snap.tts_muted;
                if ui.checkbox(&mut muted, "Mute TTS").changed() {
                    self.session.send(LiveSessionCommand::SetTtsMuted(muted));
                }
            });

            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("--private APP:")
                        .small()
                        .color(p.text_secondary),
                );
                ui.add(
                    egui::TextEdit::singleline(&mut self.private_app_input)
                        .desired_width(140.0)
                        .hint_text("notepad, code, chrome..."),
                );
                if ui.button("Bind App").clicked() {
                    let trimmed = self.private_app_input.trim().to_string();
                    self.private_target = (!trimmed.is_empty()).then_some(trimmed);
                    if self.private_target.is_some() {
                        self.mode = AgentMode::Background;
                    }
                    self.push_policy_to_session();
                }
                if self.private_target.is_some() && ui.button("Clear App").clicked() {
                    self.private_target = None;
                    self.private_app_input.clear();
                    self.push_policy_to_session();
                }

                ui.separator();
                ui.label(RichText::new("Voice:").small().color(p.text_secondary));
                let active_voice_label = snap
                    .selected_voice_id
                    .as_ref()
                    .and_then(|id| snap.available_voices.iter().find(|v| &v.id == id))
                    .map_or("Default Voice", |v| v.display_name.as_str());
                egui::ComboBox::from_id_salt("workspace-tts-voice")
                    .selected_text(active_voice_label)
                    .width(180.0)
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

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                pill_badge(
                    ui,
                    if snap.vad_speech_active {
                        "VAD SPEECH"
                    } else if snap.listening {
                        "MIC ARMED"
                    } else {
                        "MIC IDLE"
                    },
                    if snap.vad_speech_active {
                        p.accent_soft
                    } else {
                        p.surface
                    },
                    if snap.vad_speech_active {
                        p.accent_text
                    } else {
                        p.text_secondary
                    },
                    if snap.vad_speech_active {
                        p.accent
                    } else {
                        p.border
                    },
                );
                ui.add(
                    egui::ProgressBar::new(snap.vu_level_rms.clamp(0.0, 1.0))
                        .desired_width(180.0)
                        .text(format!("{:.1} dBFS", snap.vu_dbfs)),
                );
                ui.label(
                    RichText::new(format!(
                        "Engine: {}  |  STT: {:.1} ms  |  UIA: {:.1} ms  |  Wire: {:.1} ms  |  E2E: {:.1} ms",
                        snap.speech_engine.display_name(),
                        snap.latency.stt_ms,
                        snap.latency.uia_ms,
                        snap.latency.wire_ms,
                        snap.latency.e2e_ms,
                    ))
                    .monospace()
                    .small()
                    .color(p.accent_text),
                );
            });
        });

        ui.add_space(10.0);
        studio_card(ui, p, "Instant Match Grammar & Live Turn Dispatch", |ui| {
            ui.horizontal(|ui| {
                let edit = ui.add(
                    egui::TextEdit::singleline(&mut self.prompt_input)
                        .desired_width(340.0)
                        .hint_text("Try: scroll down, next tab, type hello, click 2"),
                );
                if edit.changed() {
                    self.evaluate_prompt();
                }
                if primary_button(ui, p, "Run Live Turn").clicked() {
                    self.session.send(LiveSessionCommand::SubmitTextTurn(
                        self.prompt_input.clone(),
                    ));
                }
                if ui.button("Match").clicked() {
                    self.evaluate_prompt();
                }
                if ui
                    .button(if self.overlay_visible {
                        "Hide Overlay"
                    } else {
                        "Preview Overlay"
                    })
                    .clicked()
                {
                    self.toggle_overlay();
                }
            });
            ui.add_space(6.0);
            ui.label(
                RichText::new(&self.instant_preview)
                    .monospace()
                    .color(p.accent_text),
            );
            if !snap.turn_log.is_empty() {
                ui.add_space(6.0);
                for turn in snap.turn_log.iter().take(4) {
                    let reply_note = turn
                        .spoken_reply
                        .as_deref()
                        .map(|r| format!("  |  TTS: \"{r}\""))
                        .unwrap_or_default();
                    ui.label(
                        RichText::new(format!(
                            "• \"{}\" -> {} ({} cmd, {:.1} ms E2E{})",
                            turn.transcript,
                            turn.path_summary,
                            turn.commands_executed,
                            turn.latency.e2e_ms,
                            reply_note
                        ))
                        .small()
                        .color(p.text_secondary),
                    );
                }
            }
        });

        ui.add_space(10.0);
        ui.columns(2, |cols| {
            studio_card(&mut cols[0], p, "1-Command/Line DSL & Safety Evaluation", |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut self.dsl_script)
                        .font(egui::TextStyle::Monospace)
                        .desired_rows(6)
                        .desired_width(f32::INFINITY),
                );
                ui.add_space(6.0);
                if primary_button(ui, p, "Parse & Evaluate Safety").clicked() {
                    self.evaluate_dsl();
                }
                ui.add_space(6.0);
                for (cmd_text, decision) in &self.safety_decisions {
                    let (badge, col) = match decision {
                        SafetyDecision::Allow => ("ALLOW", p.ok_dot),
                        SafetyDecision::RequireConfirm { .. } => ("CONFIRM", p.warn_text),
                        SafetyDecision::Block { .. } => ("BLOCK", p.error_text),
                    };
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("[{badge}]")).strong().color(col));
                        ui.label(RichText::new(cmd_text).monospace().small().color(p.text));
                    });
                }
            });

            studio_card(&mut cols[1], p, "Optical Capture Viewport (#0c0e13)", |ui| {
                egui::Frame::new()
                    .fill(p.viewport)
                    .corner_radius(CornerRadius::same(6))
                    .stroke(Stroke::new(1.0, p.border))
                    .inner_margin(Margin::same(12))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(format!(
                                "Target Space: 1920x1080 | Drift Guard: patchMatches 240x108 (<= {:.1}%)",
                                MAX_CHANGED_FRACTION * 100.0
                            ))
                            .monospace()
                            .small()
                            .color(p.text_secondary),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(format!(
                                "Indexed UIA Badges: {}  |  Overlay Excluded Readback: {}",
                                self.badges.len(),
                                self.overlay.is_capture_excluded()
                            ))
                            .small()
                            .color(p.weak_text),
                        );
                        if self.show_numbers {
                            ui.add_space(6.0);
                            for b in &self.badges {
                                ui.label(
                                    RichText::new(format!(
                                        "  [{}] {} @ {},{}",
                                        b.index, b.label, b.target_x, b.target_y
                                    ))
                                    .monospace()
                                    .small()
                                    .color(p.accent_text),
                                );
                            }
                        }
                    });
            });
        });
    }

    fn render_skyproto_view(
        &mut self,
        ui: &mut egui::Ui,
        p: &crate::theme::Palette,
        snap: &LiveSessionSnapshot,
    ) {
        ui.heading(
            RichText::new("SkyProto 4-Lane Multiplexed Fabric & Native WebRTC").color(p.text),
        );
        ui.label(
            RichText::new(
                "24-byte packed headers, str0m Sans-IO WebRTC (48 kHz Opus + 90 kHz H.264 + dcid=0 SCTP), SHM ring/arena, and 64x64 dirty tiles.",
            )
            .color(p.text_secondary),
        );
        ui.add_space(10.0);

        studio_card(
            ui,
            p,
            "Native Rust WebRTC Media Engine (Zero Base64)",
            |ui| {
                ui.horizontal(|ui| {
                    if primary_button(ui, p, "Run WebRTC Loopback Self-Test").clicked() {
                        self.session.send(LiveSessionCommand::RunWebRtcSelfTest);
                    }
                    if let Some(summary) = &snap.webrtc_selftest_summary {
                        ui.label(RichText::new(summary).monospace().small().color(p.ok_dot));
                    } else {
                        ui.label(
                            RichText::new("SDP offer/answer + DTLS/SRTP + dcid=0 SCTP ready")
                                .small()
                                .color(p.text_secondary),
                        );
                    }
                });
            },
        );
        ui.add_space(10.0);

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
                        pill_badge(
                            ui,
                            &format!("L{} P{}", lane as u8, lane.priority_rank(flags)),
                            p.accent_soft,
                            p.accent_text,
                            p.accent,
                        );
                        ui.label(RichText::new(desc).color(p.text));
                        ui.label(
                            RichText::new(format!("magic={:?}", &raw[0..2]))
                                .monospace()
                                .small()
                                .color(p.weak_text),
                        );
                    });
                    ui.add_space(4.0);
                }
            },
        );
    }

    fn render_uia_view(&mut self, ui: &mut egui::Ui, p: &crate::theme::Palette) {
        ui.heading(RichText::new("Speculative UIA Prefetch & Delta Inspector").color(p.text));
        ui.label(
            RichText::new(format!(
                "Job-Object --uia-worker ({UIA_WATCHDOG_TIMEOUT_MS} ms watchdog) + SetWinEventHook ({WINEVENT_DEBOUNCE_MS} ms debounce) double-buffered SHM arena.",
            ))
            .color(p.text_secondary),
        );
        ui.add_space(10.0);

        studio_card(ui, p, "Speculative Prefetch Risk State Machine", |ui| {
            ui.label(
                RichText::new(format!(
                    "Arena Generation: {}  |  Pre-evaluated Targets: {:?}",
                    self.prefetch_risk.generation(),
                    self.speculative_targets
                ))
                .monospace()
                .color(p.accent_text),
            );
            ui.add_space(6.0);
            for (idx, el) in self.sample_elements.iter().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("#{} [{}] {}", idx + 1, el.control_type, el.name))
                            .color(p.text),
                    );
                    ui.label(
                        RichText::new(format!("bounds={:?}", el.bounds))
                            .monospace()
                            .small()
                            .color(p.weak_text),
                    );
                });
            }
        });
        ui.add_space(10.0);
        studio_card(ui, p, "UIA Delta Diff Output (+ / ~ / -)", |ui| {
            ui.label(
                RichText::new(&self.uia_delta_preview)
                    .monospace()
                    .small()
                    .color(p.text_secondary),
            );
        });
    }

    fn render_voice_view(
        &mut self,
        ui: &mut egui::Ui,
        p: &crate::theme::Palette,
        snap: &LiveSessionSnapshot,
    ) {
        ui.heading(RichText::new("WASAPI Voice, Adaptive VAD & Local RTX Bridge").color(p.text));
        ui.label(
            RichText::new(format!(
                "Early-STT {EARLY_STT_TRIGGER_MS} ms  |  Shortcut Pause {SHORTCUT_PAUSE_MS} ms  |  Partial Intent {PARTIAL_INTENT_INTERVAL_MS} ms  |  20 ms PCM16/Opus Frames",
            ))
            .color(p.text_secondary),
        );
        ui.add_space(10.0);
        studio_card(ui, p, "Live Two-Way Voice Telemetry", |ui| {
            ui.horizontal(|ui| {
                ui.add(
                    egui::ProgressBar::new(snap.vu_level_rms.clamp(0.0, 1.0))
                        .desired_width(220.0)
                        .text(format!("Mic VU {:.1} dBFS", snap.vu_dbfs)),
                );
                ui.label(
                    RichText::new(format!(
                        "STT: {}  |  Last Heard: \"{}\"",
                        snap.speech_engine.display_name(),
                        if snap.last_transcript.is_empty() {
                            "<none>"
                        } else {
                            &snap.last_transcript
                        }
                    ))
                    .small()
                    .color(p.text_secondary),
                );
            });
        });
        ui.add_space(10.0);

        studio_card(ui, p, "Acoustic Echo & Barge-In Verifier", |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("TTS Spoken:").color(p.text_secondary));
                ui.text_edit_singleline(&mut self.echo_test_tts);
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Mic Heard: ").color(p.text_secondary));
                ui.text_edit_singleline(&mut self.echo_test_heard);
                if primary_button(ui, p, "Test Self-Echo").clicked() {
                    let mut te = TranscriptEcho::new();
                    te.record_tts(&self.echo_test_tts, 10.0);
                    self.echo_suppressed_result =
                        Some(te.is_self_echo(&self.echo_test_heard, 11.0));
                }
            });
            if let Some(is_echo) = self.echo_suppressed_result {
                ui.label(
                    RichText::new(if is_echo {
                        "Suppressed: matches active TTS output"
                    } else {
                        "Passed: treated as valid user speech / barge-in"
                    })
                    .color(if is_echo { p.warn_text } else { p.ok_dot }),
                );
            }
            let pkt = AudioPacketizer::new(16_000, AudioWireCodec::Pcm16);
            ui.label(
                RichText::new(format!(
                    "Adaptive Noise Floor: {:.1} dBFS  |  Packetizer Frame: {} samples (20 ms)",
                    self.vad_silence_threshold_db,
                    pkt.frame_samples()
                ))
                .monospace()
                .small()
                .color(p.weak_text),
            );
        });

        ui.add_space(10.0);
        ui.columns(2, |cols| {
            studio_card(&mut cols[0], p, "WASAPI Audio Endpoints", |ui| {
                if self.audio_endpoints.is_empty() {
                    ui.label(
                        RichText::new("No active endpoints reported in sandbox").color(p.weak_text),
                    );
                } else {
                    for ep in self.audio_endpoints.iter().take(6) {
                        let dir = if ep.is_capture { "CAP" } else { "OUT" };
                        let def_tag = if ep.is_default { " *" } else { "" };
                        ui.label(
                            RichText::new(format!("[{dir}{def_tag}] {}", ep.name))
                                .small()
                                .color(p.text),
                        );
                    }
                }
            });
            studio_card(&mut cols[1], p, "Local DXGI GPU Adapters", |ui| {
                if self.gpu_adapters.is_empty() {
                    ui.label(
                        RichText::new("No hardware DXGI adapters enumerated").color(p.weak_text),
                    );
                } else {
                    for gpu in &self.gpu_adapters {
                        ui.label(
                            RichText::new(format!(
                                "{} ({} MB VRAM, {})",
                                gpu.name, gpu.dedicated_vram_mb, gpu.backend
                            ))
                            .small()
                            .color(p.text),
                        );
                    }
                }
            });
        });
    }

    fn render_models_speech_view(
        &mut self,
        ui: &mut egui::Ui,
        p: &crate::theme::Palette,
        snap: &LiveSessionSnapshot,
    ) {
        ui.heading(
            RichText::new("Models & Multi-Engine Speech (Handy Architecture)").color(p.text),
        );
        ui.label(
            RichText::new(format!(
                "Model Cache: {}  |  Default Engine: NVIDIA Parakeet V3 (INT8, ~20x RT)",
                snap.models_root.display()
            ))
            .color(p.text_secondary),
        );
        ui.add_space(10.0);

        studio_card(ui, p, "Local Speech Engine & GPU Accelerator", |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Active Engine:").strong().color(p.text));
                for &engine in SpeechEngineKind::ALL {
                    if ui
                        .selectable_label(snap.speech_engine == engine, engine.display_name())
                        .clicked()
                    {
                        self.session
                            .send(LiveSessionCommand::SetSpeechEngine(engine));
                    }
                }
            });
            ui.label(
                RichText::new(snap.speech_engine.language_summary())
                    .small()
                    .color(p.text_secondary),
            );
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("ONNX Accelerator:").strong().color(p.text));
                for &acc in AcceleratorMode::ALL {
                    if ui
                        .selectable_label(snap.accelerator == acc, acc.label())
                        .clicked()
                    {
                        self.session.send(LiveSessionCommand::SetAccelerator(acc));
                    }
                }
            });
        });

        ui.add_space(10.0);
        studio_card(ui, p, "Two-Way Spoken TTS Synthesizer", |ui| {
            ui.horizontal_wrapped(|ui| {
                let mut muted = snap.tts_muted;
                if ui.checkbox(&mut muted, "Mute Spoken Replies").changed() {
                    self.session.send(LiveSessionCommand::SetTtsMuted(muted));
                }
                ui.add(
                    egui::TextEdit::singleline(&mut self.live_tts_phrase)
                        .desired_width(260.0)
                        .hint_text("Phrase to speak via WASAPI render"),
                );
                if primary_button(ui, p, "Speak Test").clicked() {
                    self.session
                        .send(LiveSessionCommand::SpeakTest(self.live_tts_phrase.clone()));
                }
                if ui.button("Stop Speaking").clicked() {
                    self.session.send(LiveSessionCommand::StopAll);
                }
            });
            if let Some(last) = &snap.last_spoken {
                ui.label(
                    RichText::new(format!("Last Spoken (TranscriptEcho active): \"{last}\""))
                        .small()
                        .color(p.weak_text),
                );
            }
        });

        ui.add_space(10.0);
        studio_card(ui, p, "Speech, VAD & Neural TTS Model Registry", |ui| {
            ui.horizontal(|ui| {
                if ui.button("Refresh Cache Status").clicked() {
                    self.session.send(LiveSessionCommand::RefreshCatalog);
                }
                ui.add(
                    egui::ProgressBar::new(snap.vu_level_rms.clamp(0.0, 1.0))
                        .desired_width(180.0)
                        .text(format!("VU {:.1} dBFS", snap.vu_dbfs)),
                );
            });
            if let Some(err) = &snap.download_error {
                ui.label(RichText::new(format!("Download error: {err}")).color(p.error_text));
            }
            ui.add_space(6.0);
            for entry in &snap.catalog {
                let is_downloading = snap
                    .active_download
                    .as_ref()
                    .filter(|(id, _)| *id == entry.spec.id);
                ui.group(|ui| {
                    ui.horizontal(|ui| {
                        let (status_txt, status_col) = match &entry.status {
                            ModelInstallStatus::Ready { total_bytes } => (
                                format!("READY ({:.1} MB)", (*total_bytes as f64) / 1_048_576.0),
                                p.ok_dot,
                            ),
                            ModelInstallStatus::Partial { downloaded_bytes } => (
                                format!(
                                    "PARTIAL ({:.1} MB)",
                                    (*downloaded_bytes as f64) / 1_048_576.0
                                ),
                                p.warn_text,
                            ),
                            ModelInstallStatus::Missing => ("NOT INSTALLED".into(), p.weak_text),
                        };
                        ui.label(RichText::new(entry.spec.title).strong().color(p.text));
                        pill_badge(
                            ui,
                            entry.spec.license,
                            p.surface,
                            p.text_secondary,
                            p.border,
                        );
                        ui.label(
                            RichText::new(format!(
                                "~{} MB  |  {status_txt}",
                                entry.spec.approx_size_mb
                            ))
                            .small()
                            .color(status_col),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if entry.status.is_ready() {
                                if ui.button("Delete").clicked() {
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
                            .small()
                            .color(p.text_secondary),
                    );
                    if let Some((_, prog)) = is_downloading {
                        ui.add(
                            egui::ProgressBar::new((prog.percentage / 100.0).clamp(0.0, 1.0)).text(
                                format!(
                                    "{} — {:.1}% ({:.2} MB/s)",
                                    prog.stage,
                                    prog.percentage,
                                    prog.bytes_per_sec / 1_048_576.0
                                ),
                            ),
                        );
                    }
                });
                ui.add_space(4.0);
            }
        });
    }

    fn render_providers_view(&mut self, ui: &mut egui::Ui, p: &crate::theme::Palette) {
        ui.heading(RichText::new("BYOK Provider Router, DPAPI Vault & Codex Runner").color(p.text));
        ui.label(
            RichText::new(format!(
                "{} configured routes  |  Codex dynamic tool `{CODEX_TOOL_NAME}` ({} disabled risky features)",
                ProviderRoute::ALL.len(),
                DISABLE_FEATURES.len()
            ))
            .color(p.text_secondary),
        );
        ui.add_space(10.0);

        studio_card(ui, p, "Key-Prefix Auto-Router", |ui| {
            ui.horizontal(|ui| {
                if ui
                    .text_edit_singleline(&mut self.key_prefix_probe)
                    .changed()
                {
                    self.detected_route = detect_route_from_key_prefix(&self.key_prefix_probe);
                    if let Some(r) = self.detected_route {
                        self.selected_route = r;
                        self.push_policy_to_session();
                    }
                }
                ui.label(
                    RichText::new(format!(
                        "Detected Route: {}",
                        self.detected_route
                            .map_or("None (select manually)", |r| r.display_name())
                    ))
                    .color(p.accent_text),
                );
            });
        });

        ui.add_space(10.0);
        studio_card(ui, p, "Supported Endpoints", |ui| {
            for &route in ProviderRoute::ALL {
                let selected = self.selected_route == route;
                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(selected, route.display_name())
                        .clicked()
                    {
                        self.selected_route = route;
                    }
                    ui.label(
                        RichText::new(format!(
                            "{}  —  {}",
                            route.default_model(),
                            route.default_base_url()
                        ))
                        .monospace()
                        .small()
                        .color(p.weak_text),
                    );
                });
            }
        });
    }

    fn render_safety_view(&mut self, ui: &mut egui::Ui, p: &crate::theme::Palette) {
        ui.heading(RichText::new("Safety Gate, Adaptive Input & LL Hooks").color(p.text));
        ui.label(
            RichText::new(format!(
                "Escx2 <= {DOUBLE_ESC_WINDOW_MS} ms  |  Takeover Grace {TAKEOVER_GRACE_MS} ms  |  SendInput {TYPE_BATCH_UNITS}-UTF16 batch ({RICHEDIT_CHAR_DELAY_MS} ms RichEdit fallback)",
            ))
            .color(p.text_secondary),
        );
        ui.add_space(10.0);

        studio_card(ui, p, "UIPI & Hook Status", |ui| {
            ui.label(
                RichText::new(format!(
                    "Caller RID: 0x{:04X}  |  Target RID: 0x{:04X}  |  UIPI Allowed: {}",
                    self.uipi_status.caller_rid,
                    self.uipi_status.target_rid,
                    self.uipi_status.allowed
                ))
                .monospace()
                .color(p.text),
            );
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!(
                        "Aborted: {}  |  Approval Seq: {}",
                        self.safety_hooks.is_aborted(),
                        self.safety_hooks.approval_sequence()
                    ))
                    .color(p.text_secondary),
                );
                if ui.button("Reset Hook Latch").clicked() {
                    self.safety_hooks.reset();
                    self.status_line = "Hook safety latch reset".into();
                }
            });
        });
    }

    fn render_workflows_view(&mut self, ui: &mut egui::Ui, p: &crate::theme::Palette) {
        ui.heading(RichText::new("Parameterized {{field}} Macro Workflows").color(p.text));
        ui.add_space(10.0);
        studio_card(ui, p, "Workflow Compiler & Condition Binder", |ui| {
            ui.horizontal(|ui| {
                ui.label("Name:");
                ui.text_edit_singleline(&mut self.workflow_name);
                if primary_button(ui, p, "Compile & Bind").clicked() {
                    self.evaluate_workflow();
                }
            });
            ui.add(
                egui::TextEdit::multiline(&mut self.workflow_source)
                    .font(egui::TextStyle::Monospace)
                    .desired_rows(4)
                    .desired_width(f32::INFINITY),
            );
            ui.label(
                RichText::new("Fields (key=value):")
                    .small()
                    .color(p.text_secondary),
            );
            ui.text_edit_singleline(&mut self.workflow_fields);
            ui.add_space(6.0);
            ui.label(
                RichText::new(&self.workflow_output)
                    .monospace()
                    .small()
                    .color(p.accent_text),
            );
        });
    }

    fn render_mcp_view(&mut self, ui: &mut egui::Ui, p: &crate::theme::Palette) {
        let policy = McpApprovalPolicy::from_permission(self.permission);
        ui.heading(RichText::new("Guarded MCP JSON-RPC 2.0 Tool Registry").color(p.text));
        ui.label(
            RichText::new(format!(
                "Active Policy: {policy:?} (derived from Guard mode)"
            ))
            .color(p.accent_text),
        );
        ui.add_space(10.0);
        studio_card(ui, p, "Registered Tool Policy Decisions", |ui| {
            for tool in &self.sample_mcp_tools {
                let res = check_mcp_tool_policy(tool, policy, false);
                let (tag, col) = match res {
                    Ok(()) => ("PERMITTED", p.ok_dot),
                    Err(skystrike_providers::ProviderError::ConfirmationRequired(_)) => {
                        ("CONFIRM_REQUIRED", p.warn_text)
                    }
                    Err(_) => ("BLOCKED", p.error_text),
                };
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("[{tag}]")).strong().color(col));
                    ui.label(
                        RichText::new(format!("{} — {}", tool.name, tool.description))
                            .monospace()
                            .color(p.text),
                    );
                });
            }
        });
    }

    fn render_command_palette(&mut self, ctx: &egui::Context, p: &crate::theme::Palette) {
        let entries = [
            PaletteEntry {
                label: "View: Workspace",
                hint: "CMD",
                action: PaletteAction::SwitchView(StudioView::Workspace),
            },
            PaletteEntry {
                label: "View: SkyProto Fabric",
                hint: "4L",
                action: PaletteAction::SwitchView(StudioView::SkyProto),
            },
            PaletteEntry {
                label: "View: UIA Prefetch Inspector",
                hint: "UIA",
                action: PaletteAction::SwitchView(StudioView::UiaPrefetch),
            },
            PaletteEntry {
                label: "View: Voice & Echo",
                hint: "AUD",
                action: PaletteAction::SwitchView(StudioView::VoiceEcho),
            },
            PaletteEntry {
                label: "View: Models & Speech Engine",
                hint: "STT",
                action: PaletteAction::SwitchView(StudioView::ModelsSpeech),
            },
            PaletteEntry {
                label: "View: Providers & Vault",
                hint: "LLM",
                action: PaletteAction::SwitchView(StudioView::Providers),
            },
            PaletteEntry {
                label: "View: Safety & Hooks",
                hint: "SEC",
                action: PaletteAction::SwitchView(StudioView::Safety),
            },
            PaletteEntry {
                label: "View: Macro Workflows",
                hint: "WFL",
                action: PaletteAction::SwitchView(StudioView::Workflows),
            },
            PaletteEntry {
                label: "View: MCP Tools",
                hint: "MCP",
                action: PaletteAction::SwitchView(StudioView::McpTools),
            },
            PaletteEntry {
                label: "Action: Parse & Evaluate DSL",
                hint: "RUN",
                action: PaletteAction::RunCommandDryRun,
            },
            PaletteEntry {
                label: "Action: Toggle Layered Overlay",
                hint: "INK",
                action: PaletteAction::ToggleOverlay,
            },
            PaletteEntry {
                label: "Action: Toggle Show Numbers",
                hint: "BADGE",
                action: PaletteAction::ToggleNumbers,
            },
            PaletteEntry {
                label: "Theme: PWDS Dark Studio",
                hint: "DARK",
                action: PaletteAction::SetTheme(ThemeChoice::Dark),
            },
            PaletteEntry {
                label: "Theme: Studio Light",
                hint: "LIGHT",
                action: PaletteAction::SetTheme(ThemeChoice::Light),
            },
            PaletteEntry {
                label: "Help: About SkyStrike",
                hint: "INFO",
                action: PaletteAction::OpenAbout,
            },
            PaletteEntry {
                label: "App: Quit SkyStrike",
                hint: "EXIT",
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
            ui.heading(RichText::new("Command Palette").color(p.text));
            ui.add_space(6.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.palette_query)
                    .hint_text("Type a view, action, or theme...")
                    .desired_width(f32::INFINITY),
            );
            ui.add_space(8.0);
            for entry in &filtered {
                if ui
                    .add(
                        egui::Button::new(format!("[{}] {}", entry.hint, entry.label))
                            .min_size(Vec2::new(420.0, 26.0)),
                    )
                    .clicked()
                {
                    picked = Some(entry.action);
                }
            }
            ui.add_space(6.0);
            if ui.button("Close (Esc)").clicked() {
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
                PaletteAction::RunCommandDryRun => self.evaluate_dsl(),
                PaletteAction::ToggleNumbers => self.show_numbers = !self.show_numbers,
                PaletteAction::OpenAbout => self.about_open = true,
                PaletteAction::CloseApp => ctx.send_viewport_cmd(ViewportCommand::Close),
            }
        }
    }

    fn render_about_modal(&mut self, ctx: &egui::Context, p: &crate::theme::Palette) {
        egui::Modal::new(Id::new("skystrike-about-modal")).show(ctx, |ui| {
            ui.set_max_width(420.0);
            ui.horizontal(|ui| {
                if let Some(tex) = &self.brand_tex {
                    ui.add(egui::Image::new(tex).fit_to_exact_size(Vec2::splat(48.0)));
                }
                ui.vertical(|ui| {
                    ui.heading(RichText::new("SkyStrike").color(p.text));
                    ui.label(
                        RichText::new(format!(
                            "Version {}  —  PWDS Strike Suite",
                            env!("CARGO_PKG_VERSION")
                        ))
                        .color(p.text_secondary),
                    );
                });
            });
            ui.add_space(8.0);
            ui.label(
                RichText::new(
                    "Ultra-low-latency Windows native desktop perception, 4-lane SkyProto transport, speculative WinEvent UIA prefetch, acoustic-echo-hardened voice, and PWDS 2026 Dark-Studio HUD.",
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

fn studio_card<R>(
    ui: &mut egui::Ui,
    p: &crate::theme::Palette,
    title: &str,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) {
    egui::Frame::new()
        .fill(p.panel)
        .stroke(Stroke::new(1.0, p.border))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(14))
        .show(ui, |ui| {
            ui.label(RichText::new(title).strong().color(p.text));
            ui.add_space(6.0);
            add_contents(ui);
        });
}

fn primary_button(ui: &mut egui::Ui, p: &crate::theme::Palette, label: &str) -> egui::Response {
    ui.add(
        egui::Button::new(RichText::new(label).strong().color(p.accent_ink))
            .fill(p.accent)
            .stroke(Stroke::NONE),
    )
}

fn pill_badge(ui: &mut egui::Ui, text: &str, bg: Color32, fg: Color32, border: Color32) {
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).small().strong().color(fg));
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
        let mut frame = eframe::Frame::_new_kittest();
        let mut app = SkyStrikeApp::new(HudLaunchConfig::default());

        for theme in [ThemeChoice::Dark, ThemeChoice::Light] {
            app.set_theme(theme);
            for &view in StudioView::ALL {
                app.set_view(view);
                let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
                    eframe::App::ui(&mut app, ui, &mut frame);
                });
                out.textures_delta.clear();
            }
        }
        assert!(!app.safety_decisions.is_empty());
        assert!(!app.workflow_output.is_empty());
    }
}
