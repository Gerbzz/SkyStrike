#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;

use skystrike_core::{AgentMode, instant::warmup_instant_grammar};
use skystrike_ui::{
    SkyStrikeApp, StudioView, ThemeChoice,
    hud::{DemoState, HudLaunchConfig},
    window_icon,
};
use skystrike_win::{uia_worker::run_uia_worker_loop, wgc::validate_private_target_name};

const DEFAULT_GUI_WIDTH: f32 = 760.0;
const DEFAULT_GUI_HEIGHT: f32 = 300.0;
const DEFAULT_CAPTURE_WIDTH: f32 = 1280.0;
const DEFAULT_CAPTURE_HEIGHT: f32 = 800.0;
const MIN_GUI_WIDTH: f32 = 560.0;
const MIN_GUI_HEIGHT: f32 = 220.0;

#[derive(Debug, Clone, PartialEq)]
enum LaunchCommand {
    UiaWorker {
        pipe: String,
        shm: String,
    },
    Gui {
        capture_out: Option<PathBuf>,
        private_target: Option<String>,
        initial_mode: Option<AgentMode>,
        initial_theme: Option<ThemeChoice>,
        initial_view: Option<StudioView>,
        demo_state: Option<DemoState>,
        width: f32,
        height: f32,
        enable_overlay: bool,
        preferred_renderer: Option<eframe::Renderer>,
    },
}

fn parse_args<I>(args: I) -> Result<LaunchCommand, String>
where
    I: IntoIterator<Item = String>,
{
    let mut iter = args.into_iter().skip(1);
    let mut uia_worker = false;
    let mut pipe = None;
    let mut shm = None;
    let mut capture_out = None;
    let mut private_target = None;
    let mut initial_mode = None;
    let mut initial_theme = None;
    let mut initial_view = None;
    let mut width: Option<f32> = None;
    let mut height: Option<f32> = None;
    let mut enable_overlay = true;
    let mut demo_state = None;
    let mut preferred_renderer = None;

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--uia-worker" => uia_worker = true,
            "--overlay" => enable_overlay = true,
            "--no-overlay" => enable_overlay = false,
            "--demo-state" => {
                demo_state = Some(match iter.next().as_deref() {
                    Some("ready") => DemoState::Ready,
                    Some("switcher") => DemoState::Switcher,
                    Some("onboarding") => DemoState::Onboarding,
                    _ => return Err("--demo-state requires ready|switcher|onboarding".into()),
                })
            }
            "--pipe" => {
                pipe = Some(iter.next().ok_or("--pipe requires a pipe name")?);
            }
            "--shm" => {
                shm = Some(iter.next().ok_or("--shm requires a shared-memory name")?);
            }
            "--capture" => {
                capture_out = Some(PathBuf::from(
                    iter.next().ok_or("--capture requires an output PNG path")?,
                ));
            }
            "--private" => {
                let target = iter
                    .next()
                    .ok_or("--private requires an application name")?;
                validate_private_target_name(&target)?;
                private_target = Some(target);
            }
            "--mode" => {
                let m = iter
                    .next()
                    .ok_or("--mode requires guide|drive|background|dry-run")?;
                initial_mode = Some(match m.to_ascii_lowercase().as_str() {
                    "guide" => AgentMode::Guide,
                    "drive" => AgentMode::Drive,
                    "background" | "bg" => AgentMode::Background,
                    "dry-run" | "dryrun" => AgentMode::DryRun,
                    other => return Err(format!("unknown agent mode: {other}")),
                });
            }
            "--theme" => {
                let t = iter.next().ok_or("--theme requires dark|light|system")?;
                initial_theme = Some(match t.to_ascii_lowercase().as_str() {
                    "dark" => ThemeChoice::Dark,
                    "light" => ThemeChoice::Light,
                    "system" | "sys" => ThemeChoice::System,
                    other => return Err(format!("unknown theme: {other}")),
                });
            }
            "--view" => {
                let v = iter.next().ok_or(
                    "--view requires main|settings|providers|safety|workflows|diagnostics",
                )?;
                initial_view = Some(match v.to_ascii_lowercase().as_str() {
                    "main" | "workspace" | "home" => StudioView::Workspace,
                    "settings" | "voice" | "models" => StudioView::ModelsSpeech,
                    "providers" | "keys" => StudioView::Providers,
                    "safety" | "privacy" => StudioView::Safety,
                    "workflows" | "tools" => StudioView::Workflows,
                    "diagnostics" | "skyproto" => StudioView::SkyProto,
                    other => return Err(format!("unknown view: {other}")),
                });
            }
            "--width" => {
                let raw = iter.next().ok_or("--width requires a pixel value")?;
                let parsed: f32 = raw.parse().map_err(|_| format!("invalid width: {raw}"))?;
                width = Some(parsed.clamp(MIN_GUI_WIDTH, 3840.0));
            }
            "--height" => {
                let raw = iter.next().ok_or("--height requires a pixel value")?;
                let parsed: f32 = raw.parse().map_err(|_| format!("invalid height: {raw}"))?;
                height = Some(parsed.clamp(MIN_GUI_HEIGHT, 2160.0));
            }
            "--renderer" => {
                let r = iter.next().ok_or("--renderer requires glow|wgpu")?;
                preferred_renderer = Some(match r.to_ascii_lowercase().as_str() {
                    "glow" | "gl" => eframe::Renderer::Glow,
                    "wgpu" | "dx12" => eframe::Renderer::Wgpu,
                    other => return Err(format!("unknown renderer: {other}")),
                });
            }
            other => {
                return Err(format!("unknown flag: {other}"));
            }
        }
    }

    if demo_state.is_some() && (capture_out.is_none() || uia_worker) {
        return Err("--demo-state requires a GUI --capture".into());
    }
    if capture_out.is_some() {
        // Evidence uses a fixed fixture and scale, independent of personal settings.
        demo_state.get_or_insert(DemoState::Ready);
        enable_overlay = false;
    }
    let (default_width, default_height) = if capture_out.is_some() {
        (DEFAULT_CAPTURE_WIDTH, DEFAULT_CAPTURE_HEIGHT)
    } else {
        (DEFAULT_GUI_WIDTH, DEFAULT_GUI_HEIGHT)
    };
    let width = width.unwrap_or(default_width);
    let height = height.unwrap_or(default_height);
    if uia_worker {
        let pid = std::process::id();
        return Ok(LaunchCommand::UiaWorker {
            pipe: pipe.unwrap_or_else(|| skyproto::pipe::control_pipe_name(pid)),
            shm: shm.unwrap_or_else(|| format!("Local\\SkyStrikeUiaArena-{pid}")),
        });
    }

    Ok(LaunchCommand::Gui {
        capture_out,
        private_target,
        initial_mode,
        initial_theme,
        initial_view,
        demo_state,
        width,
        height,
        enable_overlay,
        preferred_renderer,
    })
}

fn build_viewport(width: f32, height: f32) -> egui::ViewportBuilder {
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("SkyStrike")
        .with_inner_size([width, height])
        .with_min_inner_size([MIN_GUI_WIDTH, MIN_GUI_HEIGHT]);
    if let Some(icon) = window_icon() {
        viewport = viewport.with_icon(icon);
    }
    viewport
}

fn build_wgpu_options() -> eframe::WgpuConfiguration {
    let mut wgpu_options = eframe::WgpuConfiguration::default()
        .with_surface_config(eframe::SurfaceConfig::LOW_LATENCY);
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(ref mut create_new) = wgpu_options.wgpu_setup {
        create_new.native_adapter_selector = Some(std::sync::Arc::new(|adapters, surface| {
            let mut compatible: Vec<&eframe::wgpu::Adapter> = adapters
                .iter()
                .filter(|a| surface.is_none_or(|s| a.is_surface_supported(s)))
                .collect();
            compatible.sort_by_key(|a| {
                let info = a.get_info();
                let type_score = match info.device_type {
                    eframe::wgpu::DeviceType::DiscreteGpu => 0,
                    eframe::wgpu::DeviceType::IntegratedGpu => 1,
                    eframe::wgpu::DeviceType::VirtualGpu => 2,
                    eframe::wgpu::DeviceType::Other => 3,
                    eframe::wgpu::DeviceType::Cpu => 4,
                };
                let backend_score = match info.backend {
                    eframe::wgpu::Backend::Dx12 => 0,
                    eframe::wgpu::Backend::Vulkan => 1,
                    eframe::wgpu::Backend::Gl => 2,
                    _ => 3,
                };
                (type_score, backend_score)
            });
            compatible
                .into_iter()
                .next()
                .cloned()
                .ok_or_else(|| "No compatible wgpu adapter available".to_string())
        }));
    }
    wgpu_options
}

fn run_gui_with_renderer(
    renderer: eframe::Renderer,
    width: f32,
    height: f32,
    config: HudLaunchConfig,
) -> eframe::Result {
    let persist_window = config.capture_out.is_none();
    let native_options = eframe::NativeOptions {
        viewport: build_viewport(width, height).with_clamp_size_to_monitor_size(persist_window),
        renderer,
        persist_window,
        wgpu_options: build_wgpu_options(),
        ..Default::default()
    };
    eframe::run_native(
        "SkyStrike",
        native_options,
        Box::new(move |cc| {
            skystrike_ui::theme::apply_studio_visuals(&cc.egui_ctx);
            if config.capture_out.is_some() {
                cc.egui_ctx.set_pixels_per_point(1.);
            }
            let session = SkyStrikeApp::new(config);
            session.attach_egui_ctx(cc.egui_ctx.clone());
            Ok(Box::new(session))
        }),
    )
}

fn write_capture_error_log(capture_path: &std::path::Path, msg: &str) {
    let log_path = PathBuf::from(format!("{}.log", capture_path.display()));
    if let Some(parent) = log_path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(log_path, msg);
}

fn main() -> eframe::Result {
    let cmd = match parse_args(std::env::args()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("SkyStrike launch error: {e}");
            std::process::exit(2);
        }
    };

    match cmd {
        LaunchCommand::UiaWorker { pipe, shm } => {
            if let Err(e) = run_uia_worker_loop(&pipe, &shm) {
                eprintln!("SkyStrike UIA worker exited with error: {e}");
                std::process::exit(1);
            }
            Ok(())
        }
        LaunchCommand::Gui {
            capture_out,
            private_target,
            initial_mode,
            initial_theme,
            initial_view,
            demo_state,
            width,
            height,
            enable_overlay,
            preferred_renderer,
        } => {
            warmup_instant_grammar();
            let capture_path_for_log = capture_out.clone();
            let is_capture = capture_out.is_some();
            if !is_capture {
                let _ = skystrike_voice::models::ensure_ort_initialized();
            }
            let config = HudLaunchConfig {
                capture_out,
                private_target,
                initial_mode,
                initial_theme,
                initial_view,
                demo_state,
                enable_native_overlay: enable_overlay,
                enable_hooks: !is_capture,
                auto_setup_voice: !is_capture,
            };

            if let Some(renderer) = preferred_renderer {
                return run_gui_with_renderer(renderer, width, height, config);
            }

            if is_capture {
                let fallback_config = config.clone();
                // WGPU DX12 (including WARP CPU fallback) works reliably on headless Windows runners.
                return match run_gui_with_renderer(eframe::Renderer::Wgpu, width, height, config) {
                    Ok(()) => Ok(()),
                    Err(wgpu_err) => {
                        match run_gui_with_renderer(
                            eframe::Renderer::Glow,
                            width,
                            height,
                            fallback_config,
                        ) {
                            Ok(()) => Ok(()),
                            Err(glow_err) => {
                                if let Some(ref cap_path) = capture_path_for_log {
                                    write_capture_error_log(
                                        cap_path,
                                        &format!(
                                            "wgpu capture failed: {wgpu_err}\nglow fallback failed: {glow_err}\n"
                                        ),
                                    );
                                }
                                Err(glow_err)
                            }
                        }
                    }
                };
            }

            let fallback_config = config.clone();
            match run_gui_with_renderer(eframe::Renderer::Glow, width, height, config) {
                Ok(()) => Ok(()),
                Err(_) => {
                    run_gui_with_renderer(eframe::Renderer::Wgpu, width, height, fallback_config)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_uia_worker_and_gui_flags() {
        let cmd = parse_args([
            "skystrike.exe".into(),
            "--uia-worker".into(),
            "--pipe".into(),
            "\\\\.\\pipe\\test".into(),
            "--shm".into(),
            "Local\\TestArena".into(),
        ])
        .unwrap();
        assert_eq!(
            cmd,
            LaunchCommand::UiaWorker {
                pipe: "\\\\.\\pipe\\test".into(),
                shm: "Local\\TestArena".into(),
            }
        );

        let gui = parse_args([
            "skystrike.exe".into(),
            "--capture".into(),
            "proof.png".into(),
            "--private".into(),
            "notepad.exe".into(),
            "--mode".into(),
            "background".into(),
            "--theme".into(),
            "light".into(),
            "--view".into(),
            "settings".into(),
            "--width".into(),
            "960".into(),
            "--height".into(),
            "640".into(),
            "--overlay".into(),
        ])
        .unwrap();
        assert_eq!(
            gui,
            LaunchCommand::Gui {
                capture_out: Some(PathBuf::from("proof.png")),
                private_target: Some("notepad.exe".into()),
                initial_mode: Some(AgentMode::Background),
                initial_theme: Some(ThemeChoice::Light),
                initial_view: Some(StudioView::ModelsSpeech),
                width: 960.0,
                height: 640.0,
                enable_overlay: false,
                demo_state: Some(DemoState::Ready),
                preferred_renderer: None,
            }
        );
    }

    #[test]
    fn demo_is_capture_only_and_overlay_defaults_to_live() {
        assert!(parse_args(["skystrike", "--demo-state", "ready"].map(String::from)).is_err());
        assert!(matches!(
            parse_args(["skystrike"].map(String::from)),
            Ok(LaunchCommand::Gui {
                enable_overlay: true,
                demo_state: None,
                ..
            })
        ));
        assert!(matches!(
            parse_args(["skystrike", "--no-overlay"].map(String::from)),
            Ok(LaunchCommand::Gui {
                enable_overlay: false,
                ..
            })
        ));
        assert!(matches!(
            parse_args(
                [
                    "skystrike",
                    "--capture",
                    "test.png",
                    "--demo-state",
                    "switcher"
                ]
                .map(String::from)
            ),
            Ok(LaunchCommand::Gui {
                enable_overlay: false,
                demo_state: Some(DemoState::Switcher),
                ..
            })
        ));
    }

    #[test]
    fn rejects_invalid_private_target() {
        let err = parse_args([
            "skystrike.exe".into(),
            "--private".into(),
            "WindowsTerminal.exe".into(),
        ])
        .unwrap_err();
        assert!(err.contains("WindowsTerminal"));

        let empty_err =
            parse_args(["skystrike.exe".into(), "--private".into(), "   ".into()]).unwrap_err();
        assert!(!empty_err.is_empty());
    }

    #[test]
    fn default_gui_launches_compact_command_bar_while_capture_keeps_1280x800() {
        assert!(matches!(
            parse_args(["skystrike"].map(String::from)),
            Ok(LaunchCommand::Gui {
                width,
                height,
                enable_overlay: true,
                capture_out: None,
                ..
            }) if (width - 760.0).abs() < f32::EPSILON && (height - 300.0).abs() < f32::EPSILON
        ));
        assert!(matches!(
            parse_args(["skystrike", "--capture", "proof.png"].map(String::from)),
            Ok(LaunchCommand::Gui {
                width,
                height,
                enable_overlay: false,
                capture_out: Some(_),
                ..
            }) if (width - 1280.0).abs() < f32::EPSILON && (height - 800.0).abs() < f32::EPSILON
        ));
    }
}
