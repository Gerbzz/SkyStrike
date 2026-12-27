#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;

use skystrike_core::{AgentMode, instant::warmup_instant_grammar};
use skystrike_ui::{SkyStrikeApp, hud::HudLaunchConfig, window_icon};
use skystrike_win::{uia_worker::run_uia_worker_loop, wgc::validate_private_target_name};

#[derive(Debug, Clone, PartialEq, Eq)]
enum LaunchCommand {
    UiaWorker {
        pipe: String,
        shm: String,
    },
    Gui {
        capture_out: Option<PathBuf>,
        private_target: Option<String>,
        initial_mode: Option<AgentMode>,
        enable_overlay: bool,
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
    let mut enable_overlay = false;

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--uia-worker" => uia_worker = true,
            "--overlay" => enable_overlay = true,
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
            other => {
                return Err(format!("unknown flag: {other}"));
            }
        }
    }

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
        enable_overlay,
    })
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
            enable_overlay,
        } => {
            warmup_instant_grammar();
            let mut viewport = egui::ViewportBuilder::default()
                .with_title("SkyStrike — PWDS Studio")
                .with_inner_size([1240.0, 820.0])
                .with_min_inner_size([860.0, 580.0]);
            if let Some(icon) = window_icon() {
                viewport = viewport.with_icon(icon);
            }

            let native_options = eframe::NativeOptions {
                viewport,
                ..Default::default()
            };

            let enable_hooks = capture_out.is_none();
            let config = HudLaunchConfig {
                capture_out,
                private_target,
                initial_mode,
                enable_native_overlay: enable_overlay,
                enable_hooks,
            };

            eframe::run_native(
                "SkyStrike",
                native_options,
                Box::new(move |_cc| Ok(Box::new(SkyStrikeApp::new(config)))),
            )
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
            "--overlay".into(),
        ])
        .unwrap();
        assert_eq!(
            gui,
            LaunchCommand::Gui {
                capture_out: Some(PathBuf::from("proof.png")),
                private_target: Some("notepad.exe".into()),
                initial_mode: Some(AgentMode::Background),
                enable_overlay: true,
            }
        );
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
}
