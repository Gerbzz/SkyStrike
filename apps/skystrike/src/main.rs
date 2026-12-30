#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;

#[cfg(any(not(windows), feature = "portable-backend"))]
use skystrike_core::desktop_backend::validate_private_target_name;
use skystrike_core::{
    AgentMode,
    instant::warmup_instant_grammar,
    logging::{
        LogFilter, LogFormat, LogWorkerGuard, OperationalLayer, Redactor,
        install_sanitized_panic_hook, start_logger_with_filter,
    },
};
use skystrike_ui::{
    SkyStrikeApp, StudioView, ThemeChoice,
    hud::{DemoState, HudLaunchConfig},
    window_icon,
};
#[cfg(all(windows, not(feature = "portable-backend")))]
use skystrike_win::{uia_worker::run_uia_worker_loop, wgc::validate_private_target_name};

const DEFAULT_GUI_WIDTH: f32 = 760.0;
const DEFAULT_GUI_HEIGHT: f32 = 300.0;
const DEFAULT_CAPTURE_WIDTH: f32 = 1280.0;
const DEFAULT_CAPTURE_HEIGHT: f32 = 800.0;
const MIN_GUI_WIDTH: f32 = 560.0;
const MIN_GUI_HEIGHT: f32 = 268.0;

#[cfg(windows)]
mod single_instance {
    use std::ffi::c_void;
    use std::ptr;

    /// Per-user named Win32 mutex guarding live interactive SkyStrike GUI instances.
    pub(super) const LIVE_MUTEX_NAME: &str = "Local\\SkyStrike_LiveOverlay_SingleInstance_v1";

    /// Top-level window titles checked when bringing an already-running SkyStrike
    /// instance to the foreground (prefer the interactive HUD window, falling back
    /// to the layered ink overlay window).
    const EXISTING_WINDOW_TITLES: &[&str] = &["SkyStrike", "SkyStrike Overlay"];

    const ERROR_ACCESS_DENIED: u32 = 5;
    const ERROR_INVALID_PARAMETER: u32 = 87;
    const ERROR_ALREADY_EXISTS: u32 = 183;
    const SW_SHOW: i32 = 5;
    const SW_RESTORE: i32 = 9;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateMutexW(
            lp_mutex_attributes: *const c_void,
            b_initial_owner: i32,
            lp_name: *const u16,
        ) -> *mut c_void;
        fn SetLastError(dw_err_code: u32);
        fn GetLastError() -> u32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn FindWindowW(lp_class_name: *const u16, lp_window_name: *const u16) -> *mut c_void;
        fn IsIconic(h_wnd: *mut c_void) -> i32;
        fn ShowWindow(h_wnd: *mut c_void, n_cmd_show: i32) -> i32;
        fn SetForegroundWindow(h_wnd: *mut c_void) -> i32;
    }

    /// RAII handle holding the single-instance Win32 named mutex until process exit.
    #[derive(Debug)]
    #[must_use = "dropping SingleInstanceGuard immediately releases the single-instance mutex"]
    pub(super) struct SingleInstanceGuard {
        handle: *mut c_void,
    }

    // SAFETY: The mutex is created with `bInitialOwner = FALSE`, so the kernel
    // handle has no thread-affine ownership and can be safely closed from any thread.
    unsafe impl Send for SingleInstanceGuard {}

    impl Drop for SingleInstanceGuard {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: `self.handle` was returned by `CreateMutexW`, is non-null,
                // and is uniquely owned by this guard; it is closed exactly once here.
                unsafe {
                    let _ = CloseHandle(self.handle);
                }
                self.handle = ptr::null_mut();
            }
        }
    }

    #[derive(Debug)]
    pub(super) enum AcquireResult {
        Acquired(SingleInstanceGuard),
        AlreadyRunning,
        Failed(u32),
    }

    fn encode_wide_null(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(std::iter::once(0)).collect()
    }

    impl SingleInstanceGuard {
        /// Attempts to create or open the named per-user Win32 mutex.
        ///
        /// Returns [`AcquireResult::AlreadyRunning`] if another live SkyStrike
        /// instance already holds the mutex, immediately closing the duplicate
        /// handle so the kernel object's lifetime remains tied solely to the
        /// original owner.
        pub(super) fn acquire(mutex_name: &str) -> AcquireResult {
            if mutex_name.is_empty() || mutex_name.contains('\0') {
                return AcquireResult::Failed(ERROR_INVALID_PARAMETER);
            }
            let wide_name = encode_wide_null(mutex_name);
            // SAFETY: `wide_name` is a valid NUL-terminated UTF-16 string and
            // `lp_mutex_attributes` is null (default per-user security descriptor).
            // Resetting `SetLastError(0)` before `CreateMutexW` and reading
            // `GetLastError()` immediately afterwards ensures an accurate check for
            // `ERROR_ALREADY_EXISTS`.
            let (handle, last_error) = unsafe {
                SetLastError(0);
                let handle = CreateMutexW(ptr::null(), 0, wide_name.as_ptr());
                let last_error = GetLastError();
                (handle, last_error)
            };

            if handle.is_null() {
                return if last_error == ERROR_ACCESS_DENIED {
                    AcquireResult::AlreadyRunning
                } else {
                    AcquireResult::Failed(last_error)
                };
            }

            if last_error == ERROR_ALREADY_EXISTS {
                // SAFETY: `handle` is a valid non-null handle returned by `CreateMutexW`.
                // Close it immediately so we do not hold an extra reference to the
                // existing mutex object.
                unsafe {
                    let _ = CloseHandle(handle);
                }
                return AcquireResult::AlreadyRunning;
            }

            AcquireResult::Acquired(Self { handle })
        }
    }

    pub(super) fn focus_window_by_title(title: &str) -> bool {
        if title.is_empty() || title.contains('\0') {
            return false;
        }
        let wide_title = encode_wide_null(title);
        // SAFETY: `wide_title` is a valid NUL-terminated UTF-16 string; passing a
        // null class name matches any top-level window with that exact title.
        let hwnd = unsafe { FindWindowW(ptr::null(), wide_title.as_ptr()) };
        if hwnd.is_null() {
            return false;
        }
        // SAFETY: `hwnd` is a non-null HWND returned by `FindWindowW`. Calling
        // `IsIconic`, `ShowWindow`, and `SetForegroundWindow` on an existing (or
        // concurrently closing) HWND is safe in Win32.
        unsafe {
            if IsIconic(hwnd) != 0 {
                let _ = ShowWindow(hwnd, SW_RESTORE);
            } else {
                let _ = ShowWindow(hwnd, SW_SHOW);
            }
            let _ = SetForegroundWindow(hwnd);
        }
        true
    }

    pub(super) fn focus_existing_window() -> bool {
        EXISTING_WINDOW_TITLES
            .iter()
            .any(|title| focus_window_by_title(title))
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
fn requires_single_instance_guard(cmd: &LaunchCommand) -> bool {
    matches!(
        cmd,
        LaunchCommand::Gui {
            capture_out: None,
            ..
        }
    )
}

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
        initial_prompt: Option<String>,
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
    let mut initial_prompt = None;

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
            "--prompt" => {
                let text = iter.next().ok_or("--prompt requires a prompt string")?;
                if text.trim().is_empty() {
                    return Err("--prompt cannot be empty".into());
                }
                initial_prompt = Some(text);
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
        initial_prompt,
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

fn should_run_startup_warmup(is_capture: bool) -> bool {
    !is_capture
}

fn spawn_startup_warmup(is_capture: bool) {
    if !should_run_startup_warmup(is_capture) {
        return;
    }
    std::thread::spawn(|| {
        warmup_instant_grammar();
        let _ = skystrike_voice::models::ensure_ort_initialized();
    });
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

fn init_operational_logging(is_live_gui: bool) -> Option<LogWorkerGuard> {
    if !is_live_gui {
        return None;
    }
    let log_path = std::env::var_os("APPDATA").map(PathBuf::from).map(|root| {
        root.join("PWDS")
            .join("SkyStrike")
            .join("logs")
            .join("skystrike.jsonl")
    });
    let filter = std::env::var("SKYSTRIKE_LOG")
        .ok()
        .and_then(|spec| LogFilter::parse_env(&spec).ok())
        .unwrap_or_default();
    let redactor = Redactor::from_process_home();
    let started = start_logger_with_filter(
        log_path.as_deref(),
        LogFormat::Jsonl,
        2 * 1024 * 1024,
        256,
        filter.clone(),
        redactor.clone(),
    )
    .or_else(|_| start_logger_with_filter(None, LogFormat::Jsonl, 0, 256, filter, redactor));
    match started {
        Ok((logger, guard)) => {
            install_sanitized_panic_hook(logger.clone());
            let _ = OperationalLayer::new(logger).install_global();
            Some(guard)
        }
        Err(_) => None,
    }
}

fn main() -> eframe::Result {
    // Establish Per-Monitor DPI Awareness v2 before ANY Win32 monitor, capture, or layered
    // overlay geometry query so multi-monitor highlights and clicks stay 1:1 physical-pixel exact.
    #[cfg(all(windows, not(feature = "portable-backend")))]
    let _ = skystrike_win::ff_win_displays::ensure_dpi_aware();

    let cmd = match parse_args(std::env::args()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("SkyStrike launch error: {e}");
            std::process::exit(2);
        }
    };

    let _operational_log_guard = init_operational_logging(requires_single_instance_guard(&cmd));

    #[cfg(windows)]
    let _single_instance_guard = if requires_single_instance_guard(&cmd) {
        match single_instance::SingleInstanceGuard::acquire(single_instance::LIVE_MUTEX_NAME) {
            single_instance::AcquireResult::Acquired(guard) => Some(guard),
            single_instance::AcquireResult::AlreadyRunning => {
                single_instance::focus_existing_window();
                return Ok(());
            }
            single_instance::AcquireResult::Failed(code) => {
                tracing::warn!(
                    win32_error = code,
                    "Single-instance mutex acquisition failed; continuing startup"
                );
                None
            }
        }
    } else {
        None
    };

    match cmd {
        LaunchCommand::UiaWorker { pipe, shm } => {
            #[cfg(all(windows, not(feature = "portable-backend")))]
            {
                if let Err(e) = run_uia_worker_loop(&pipe, &shm) {
                    eprintln!("SkyStrike UIA worker exited with error: {e}");
                    std::process::exit(1);
                }
                Ok(())
            }
            #[cfg(any(not(windows), feature = "portable-backend"))]
            {
                eprintln!(
                    "SkyStrike --uia-worker ({pipe}, {shm}) is Windows-only; Linux/macOS use native AT-SPI2 / AXUIElement via DesktopBackend."
                );
                std::process::exit(1);
            }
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
            initial_prompt,
        } => {
            let capture_path_for_log = capture_out.clone();
            let is_capture = capture_out.is_some();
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
                initial_prompt,
            };

            // Warm instant grammar and ONNX Runtime off the UI thread right before
            // `eframe::run_native` (and skip both in `--capture` mode) so the GUI window
            // and Top Bar open immediately on launch.
            spawn_startup_warmup(is_capture);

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
                initial_prompt: None,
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

    #[test]
    fn single_instance_guard_only_applies_to_live_gui_launches() {
        let live_default = parse_args(["skystrike.exe"].map(String::from)).unwrap();
        assert!(requires_single_instance_guard(&live_default));

        let live_no_overlay =
            parse_args(["skystrike.exe", "--no-overlay"].map(String::from)).unwrap();
        assert!(requires_single_instance_guard(&live_no_overlay));

        let live_with_flags =
            parse_args(["skystrike.exe", "--mode", "drive", "--theme", "dark"].map(String::from))
                .unwrap();
        assert!(requires_single_instance_guard(&live_with_flags));

        let uia_worker = parse_args(
            [
                "skystrike.exe",
                "--uia-worker",
                "--pipe",
                "\\\\.\\pipe\\test",
                "--shm",
                "Local\\TestArena",
            ]
            .map(String::from),
        )
        .unwrap();
        assert!(!requires_single_instance_guard(&uia_worker));

        let capture =
            parse_args(["skystrike.exe", "--capture", "proof.png"].map(String::from)).unwrap();
        assert!(!requires_single_instance_guard(&capture));

        let capture_demo = parse_args(
            [
                "skystrike.exe",
                "--capture",
                "proof.png",
                "--demo-state",
                "ready",
            ]
            .map(String::from),
        )
        .unwrap();
        assert!(!requires_single_instance_guard(&capture_demo));

        // Help/version flags fail argument parsing before any single-instance lock is touched.
        assert!(parse_args(["skystrike.exe", "--help"].map(String::from)).is_err());
        assert!(parse_args(["skystrike.exe", "--version"].map(String::from)).is_err());
    }

    #[test]
    fn startup_warmup_runs_for_live_gui_and_skips_capture_mode() {
        assert!(should_run_startup_warmup(false));
        assert!(!should_run_startup_warmup(true));
    }

    #[cfg(windows)]
    #[test]
    fn single_instance_guard_blocks_duplicate_and_releases_on_drop() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static TEST_MUTEX_SEQ: AtomicU64 = AtomicU64::new(0);

        assert_eq!(
            single_instance::LIVE_MUTEX_NAME,
            "Local\\SkyStrike_LiveOverlay_SingleInstance_v1"
        );

        let seq = TEST_MUTEX_SEQ.fetch_add(1, Ordering::Relaxed);
        let mutex_name = format!(
            "Local\\SkyStrike_SingleInstance_UnitTest_{}_{seq}",
            std::process::id()
        );

        let first_guard = match single_instance::SingleInstanceGuard::acquire(&mutex_name) {
            single_instance::AcquireResult::Acquired(guard) => guard,
            other => panic!("expected first mutex acquisition to succeed, got {other:?}"),
        };

        assert!(matches!(
            single_instance::SingleInstanceGuard::acquire(&mutex_name),
            single_instance::AcquireResult::AlreadyRunning
        ));

        // Also confirm a second thread observes the active mutex while held.
        let thread_name = mutex_name.clone();
        let thread_result =
            std::thread::spawn(move || single_instance::SingleInstanceGuard::acquire(&thread_name))
                .join()
                .expect("worker thread panicked");
        assert!(matches!(
            thread_result,
            single_instance::AcquireResult::AlreadyRunning
        ));

        // Dropping the guard closes the Win32 handle so the next launch can acquire it cleanly.
        drop(first_guard);

        let reacquired_guard = match single_instance::SingleInstanceGuard::acquire(&mutex_name) {
            single_instance::AcquireResult::Acquired(guard) => guard,
            other => panic!("expected mutex acquisition after drop to succeed, got {other:?}"),
        };
        drop(reacquired_guard);

        assert!(matches!(
            single_instance::SingleInstanceGuard::acquire(""),
            single_instance::AcquireResult::Failed(_)
        ));
        assert!(matches!(
            single_instance::SingleInstanceGuard::acquire("Local\\Bad\0Name"),
            single_instance::AcquireResult::Failed(_)
        ));
        assert!(!single_instance::focus_window_by_title(&format!(
            "SkyStrike_NonExistent_Window_{}_{seq}",
            std::process::id()
        )));
    }
}
