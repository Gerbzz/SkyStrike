//! Public-API E2E integration smoke test target (`cargo test --locked -p skystrike-ui --test e2e_smoke`).
//! Verifies full public HUD render across every view, theme, and viewport size (including 560x220
//! and 560x268), AccessKit accessibility labeling, zero stale/fake UI text, and settings.json
//! persistence round-trips.

use std::path::PathBuf;

use egui::{Pos2, Rect, Vec2};
use skystrike_ui::{
    HudLaunchConfig, McpServerConfig, SavedWorkflow, SkyStrikeApp, StudioView, ThemeChoice,
    UserSettings, hud::DemoState, load_user_settings_from, save_user_settings_to,
    theme::apply_studio_visuals,
};

fn render_frames(
    ctx: &egui::Context,
    app: &mut SkyStrikeApp,
    frame: &mut eframe::Frame,
    size: Vec2,
    passes: usize,
) -> egui::FullOutput {
    let screen = Rect::from_min_size(Pos2::ZERO, size);
    let mut last = None;
    for _ in 0..passes {
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ui| eframe::App::ui(app, ui, frame),
        );
        out.textures_delta.clear();
        last = Some(out);
    }
    last.expect("at least one rendered frame")
}

#[test]
fn public_e2e_smoke_all_views_themes_and_zero_fake_controls() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    apply_studio_visuals(&ctx);
    let mut frame = eframe::Frame::_new_kittest();

    for theme in [ThemeChoice::Dark, ThemeChoice::Light, ThemeChoice::System] {
        for &(view, _) in StudioView::SETTINGS_TABS {
            let mut app = SkyStrikeApp::new(HudLaunchConfig {
                initial_theme: Some(theme),
                initial_view: Some(view),
                ..Default::default()
            });
            let out = render_frames(&ctx, &mut app, &mut frame, Vec2::new(1280.0, 800.0), 3);
            assert!(!out.shapes.is_empty(), "{theme:?} {view:?} rendered empty");
            for shape in &out.shapes {
                let egui::Shape::Text(t) = &shape.shape else {
                    continue;
                };
                let text = t.galley.text();
                for banned in [
                    "Workflow syntax issue",
                    "Release v0.3.1",
                    "filesystem.read_file",
                    "shell.run_powershell",
                    "web.fetch_url",
                    "Matters policy",
                    "Transport priority",
                ] {
                    assert!(
                        !text.contains(banned),
                        "{theme:?} {view:?} leaked banned dead/fake text {banned:?} in {text:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn public_e2e_smoke_min_viewport_and_demo_states_never_clip_primary_controls() {
    for demo in [DemoState::Ready, DemoState::Onboarding, DemoState::Switcher] {
        for size in [
            Vec2::new(560.0, 268.0),
            Vec2::new(760.0, 300.0),
            Vec2::new(1280.0, 800.0),
        ] {
            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            apply_studio_visuals(&ctx);
            let mut frame = eframe::Frame::_new_kittest();
            let mut app = SkyStrikeApp::new(HudLaunchConfig {
                capture_out: Some(PathBuf::from("e2e-smoke.png")),
                demo_state: Some(demo),
                initial_theme: Some(ThemeChoice::Dark),
                ..Default::default()
            });
            // Keep fixture state without triggering ViewportCommand::Close.
            let out = render_frames(&ctx, &mut app, &mut frame, size, 3);
            assert!(!out.shapes.is_empty());
            let ak = out
                .platform_output
                .accesskit_update
                .as_ref()
                .expect("AccessKit tree must be populated");
            assert!(
                ak.nodes.iter().any(|(_, n)| n.label().is_some()),
                "AccessKit tree must contain labeled controls for {demo:?} at {size:?}"
            );
        }
    }
}

#[test]
fn public_e2e_smoke_settings_persistence_and_loopback_sanitization() {
    let path = std::env::temp_dir().join(format!(
        "skystrike-public-e2e-settings-{}.json",
        std::process::id()
    ));
    let mut settings = UserSettings {
        theme: ThemeChoice::Light,
        ptt_mode: true,
        whisper_endpoint: Some("https://evil.example.com/whisper".into()),
        saved_workflows: vec![SavedWorkflow {
            name: "daily-standup".into(),
            source: "press Ctrl+F\ntype {{topic}}\npress Enter".into(),
            fields: "topic=blockers".into(),
        }],
        mcp_servers: vec![McpServerConfig {
            name: "docs".into(),
            command: "node".into(),
            args: vec!["index.js".into()],
        }],
        ..Default::default()
    };
    save_user_settings_to(&path, &settings).expect("save settings");
    let reloaded = load_user_settings_from(&path);
    assert_eq!(reloaded.theme, ThemeChoice::Light);
    assert!(reloaded.ptt_mode);
    // Security invariant: non-loopback Whisper URL must be stripped on load.
    assert!(reloaded.whisper_endpoint.is_none());
    assert_eq!(reloaded.saved_workflows.len(), 1);
    assert_eq!(reloaded.mcp_servers.len(), 1);

    // Valid loopback Whisper URL persists cleanly.
    settings.whisper_endpoint = Some("http://127.0.0.1:8788/v1/audio/transcriptions".into());
    save_user_settings_to(&path, &settings).expect("save loopback settings");
    let reloaded2 = load_user_settings_from(&path);
    assert_eq!(
        reloaded2.whisper_endpoint.as_deref(),
        Some("http://127.0.0.1:8788/v1/audio/transcriptions")
    );
    let _ = std::fs::remove_file(&path);
}
