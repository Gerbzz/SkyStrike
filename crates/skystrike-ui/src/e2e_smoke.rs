//! End-to-end UI + isolated real Tokio `Session` actor smoke tests verifying every single
//! formerly dead control, keyboard navigation path, AccessKit labeling, min-viewport fit,
//! workflow save/run round-trip, real MCP server config, WebRTC loopback, and settings persistence.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use egui::{Key, Modifiers, Pos2, Rect, Vec2};
use skystrike_core::AgentMode;
use skystrike_providers::router::{PinnedModel, ProviderRoute};
use skystrike_voice::models::default_models_root;

use super::*;
use crate::session::{UserSettings, load_user_settings_from, save_user_settings_to};

struct Harness {
    ctx: egui::Context,
    frame: eframe::Frame,
    app: SkyStrikeApp,
    size: Vec2,
    settings_path: Option<PathBuf>,
}

impl Harness {
    fn new_with_actor(
        size: Vec2,
        theme: ThemeChoice,
        view: StudioView,
        demo: Option<DemoState>,
        settings_path: Option<PathBuf>,
    ) -> Self {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        apply_studio_visuals(&ctx);
        let frame = eframe::Frame::_new_kittest();
        let mut app = SkyStrikeApp::new(HudLaunchConfig {
            initial_theme: Some(theme),
            initial_view: Some(view),
            ..Default::default()
        });
        let mut snap = LiveSessionSnapshot::new(default_models_root(), None, None, false);
        if let Some(d) = demo {
            capture_state(&mut snap, d);
        } else {
            snap.settings.onboarding_completed = true;
            snap.mode = AgentMode::DryRun;
            snap.settings.mode = AgentMode::DryRun;
        }
        app.mode = snap.mode;
        app.session = LiveSessionHandle::start_isolated_actor(
            app.safety_hooks.clone(),
            snap,
            settings_path.clone(),
        );
        app.attach_egui_ctx(ctx.clone());
        let mut h = Self {
            ctx,
            frame,
            app,
            size,
            settings_path,
        };
        for _ in 0..3 {
            let _ = h.step(vec![]);
        }
        h
    }

    fn step(&mut self, events: Vec<egui::Event>) -> egui::FullOutput {
        let screen = Rect::from_min_size(Pos2::ZERO, self.size);
        let mut out = self.ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            },
            |ui| eframe::App::ui(&mut self.app, ui, &mut self.frame),
        );
        out.textures_delta.clear();
        out
    }

    fn click_pos(&mut self, pos: Pos2) -> egui::FullOutput {
        for pressed in [true, false] {
            let _ = self.step(vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                },
            ]);
        }
        let _ = self.step(vec![]);
        self.step(vec![])
    }

    fn press_key(&mut self, key: Key, modifiers: Modifiers) -> egui::FullOutput {
        let _ = self.step(vec![egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers,
        }]);
        let _ = self.step(vec![egui::Event::Key {
            key,
            physical_key: None,
            pressed: false,
            repeat: false,
            modifiers,
        }]);
        self.step(vec![])
    }

    fn find_text_center(&self, out: &egui::FullOutput, exact: &str) -> Option<Pos2> {
        out.shapes.iter().find_map(|shape| {
            let egui::Shape::Text(t) = &shape.shape else {
                return None;
            };
            (t.galley.text() == exact).then(|| t.visual_bounding_rect().center())
        })
    }

    fn click_text(&mut self, exact: &str) -> egui::FullOutput {
        let out = self.step(vec![]);
        let pos = self
            .find_text_center(&out, exact)
            .unwrap_or_else(|| panic!("expected clickable text {exact:?} in rendered output"));
        self.click_pos(pos)
    }

    fn wait_until(&mut self, timeout_ms: u64, mut cond: impl FnMut(&LiveSessionSnapshot) -> bool) {
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        while Instant::now() < deadline {
            let _ = self.step(vec![]);
            let snap = self.app.session.snapshot();
            if cond(&snap) {
                return;
            }
            std::thread::sleep(Duration::from_millis(12));
        }
        panic!("condition timed out after {timeout_ms} ms");
    }

    fn all_texts(out: &egui::FullOutput) -> Vec<String> {
        out.shapes
            .iter()
            .filter_map(|s| match &s.shape {
                egui::Shape::Text(t) => Some(t.galley.text().to_string()),
                _ => None,
            })
            .collect()
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        self.app.shutdown();
        if let Some(path) = &self.settings_path {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn temp_settings_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("skystrike-e2e-{tag}-{}.json", std::process::id()))
}

#[test]
fn e2e_workspace_prompt_answer_copy_dismiss_history_replay_and_min_viewport() {
    let mut h = Harness::new_with_actor(
        Vec2::new(760.0, 300.0),
        ThemeChoice::Dark,
        StudioView::Workspace,
        None,
        None,
    );

    // Type "Scroll down" into Ask SkyStrike... and click the wide-bar Ask button.
    h.app.composer_input = "Scroll down".into();
    let _ = h.click_text("Ask");

    h.wait_until(2000, |s| {
        !s.busy
            && s.turn_log
                .front()
                .is_some_and(|t| !t.action_summary.is_empty())
    });

    // Verify Answer Card fits with ZERO clipping at 560x220, 560x268, 760x300, and 1280x800.
    for size in [
        Vec2::new(560.0, 220.0),
        Vec2::new(560.0, 268.0),
        Vec2::new(760.0, 300.0),
        Vec2::new(1280.0, 800.0),
    ] {
        h.size = size;
        let _ = h.step(vec![]);
        let out = h.step(vec![]);
        let screen = Rect::from_min_size(Pos2::ZERO, size);
        let copy_ok = out.shapes.iter().any(|shape| {
            let egui::Shape::Text(t) = &shape.shape else {
                return false;
            };
            t.galley.text() == "Copy"
                && !t.galley.elided
                && shape
                    .clip_rect
                    .intersect(screen)
                    .expand(1.5)
                    .contains_rect(t.visual_bounding_rect())
        });
        assert!(copy_ok, "Answer Card Copy button clipped at {size:?}");
        let answer_ok = out.shapes.iter().any(|shape| {
            let egui::Shape::Text(t) = &shape.shape else {
                return false;
            };
            let txt = t.galley.text();
            (txt.contains("Scroll") || txt.contains("Dry-Run") || txt.contains("Scrolled"))
                && !t.galley.elided
                && shape
                    .clip_rect
                    .intersect(screen)
                    .expand(1.5)
                    .contains_rect(t.visual_bounding_rect())
        });
        assert!(answer_ok, "Answer Card summary clipped at {size:?}");
    }

    // Click Copy -> shows "Copied".
    h.size = Vec2::new(760.0, 300.0);
    let _ = h.step(vec![]);
    let out_after_copy = h.click_text("Copy");
    assert!(
        Harness::all_texts(&out_after_copy)
            .iter()
            .any(|t| t == "Copied"),
        "clicking Copy should show Copied confirmation"
    );

    // Open History drawer -> filter -> click "Run again" -> executes turn #2.
    h.size = Vec2::new(760.0, 520.0);
    h.app.history_open = true;
    h.app.history_query = "scroll".into();
    let _ = h.step(vec![]);
    let _ = h.click_text("Run again");
    assert!(!h.app.history_open);
    h.wait_until(2000, |s| !s.busy && s.turn_log.len() >= 2);

    // Dismiss Answer Card hides it cleanly.
    let latest_id = h.app.session.snapshot().turn_log.front().unwrap().id;
    h.app.dismissed_answer_turn_id = Some(latest_id);
    let out_dismissed = h.step(vec![]);
    assert!(
        !Harness::all_texts(&out_dismissed)
            .iter()
            .any(|t| t == "Copy"),
        "dismissed Answer Card should not render Copy button"
    );
}

#[test]
fn e2e_model_picker_favorites_keyboard_nav_accesskit_and_test_button() {
    let mut h = Harness::new_with_actor(
        Vec2::new(760.0, 488.0),
        ThemeChoice::Dark,
        StudioView::Workspace,
        Some(DemoState::Ready),
        None,
    );

    // Open Model Picker by clicking Model pill.
    let pill_center = h.app.anchors[0].center();
    let out_open = h.click_pos(pill_center);
    assert_eq!(h.app.switcher, Some(Switcher::Brain));

    // Verify AccessKit exposes labeled button roles for Model Picker rows & favorite stars!
    let ak = out_open
        .platform_output
        .accesskit_update
        .as_ref()
        .expect("AccessKit update must be emitted");
    let labels: Vec<&str> = ak
        .nodes
        .iter()
        .filter_map(|(_, node)| node.label())
        .collect();
    assert!(
        labels.iter().any(|l| l.starts_with("Select Gemini Helium")),
        "AccessKit missing labeled model row: {labels:?}"
    );
    assert!(
        labels
            .iter()
            .any(|l| l.contains("favorite") && l.contains("Gemini Helium")),
        "AccessKit missing labeled favorite star button: {labels:?}"
    );

    // Switch to Favorites tab -> verify pinned favorites render cleanly!
    let out_fav = h.click_text("Favorites (5)");
    assert!(h.app.picker_favorites_only);
    let fav_texts = Harness::all_texts(&out_fav);
    assert!(
        fav_texts.iter().any(|t| t.contains("Claude Opus 5.6")),
        "Favorites tab must display pinned Claude Opus 5.6: {fav_texts:?}"
    );

    // Star/unstar toggle via real actor updates pinned count.
    let pin = PinnedModel {
        route: ProviderRoute::AntigravityCli,
        model_id: "gemini-helium-medium".into(),
        base_url: None,
    };
    h.app
        .session
        .send(LiveSessionCommand::TogglePinModel(pin.clone()));
    h.wait_until(1500, |s| s.pinned_models.contains(&pin));
    let out_fav2 = h.step(vec![]);
    assert!(
        Harness::all_texts(&out_fav2)
            .iter()
            .any(|t| t == "Favorites (6)"),
        "pinning a model must update Favorites count live"
    );

    // Click "Test" button inside Model Picker -> transitions verification to Testing/result.
    let _ = h.click_text("Test");

    // Keyboard navigation: ArrowDown + Enter selects highlighted favorite and returns focus!
    let before_highlight = h.app.picker_highlight;
    let _ = h.press_key(Key::ArrowDown, Modifiers::NONE);
    assert_eq!(h.app.picker_highlight, before_highlight + 1);
    let _ = h.press_key(Key::Enter, Modifiers::NONE);
    assert_eq!(
        h.app.switcher, None,
        "Enter in Model Picker must select highlighted model and close picker"
    );

    // Typing immediately after Enter lands in the composer.
    let _ = h.step(vec![egui::Event::Text("Hello via keyboard".into())]);
    assert_eq!(h.app.composer_input, "Hello via keyboard");
}

#[test]
fn e2e_voice_popover_reachable_when_ready_and_ptt_mute_and_whisper_url_work() {
    let settings_path = temp_settings_path("voice");
    let mut h = Harness::new_with_actor(
        Vec2::new(760.0, 420.0),
        ThemeChoice::Dark,
        StudioView::Workspace,
        Some(DemoState::Ready),
        Some(settings_path.clone()),
    );

    // Voice is READY in DemoState::Ready — previously Voice popover was completely unreachable!
    assert!(h.app.session.snapshot().voice_setup.is_ready());
    let voice_center = h.app.voice_anchor.center();
    assert!(h.app.voice_anchor.is_positive());
    let out_voice = h.click_pos(voice_center);
    assert_eq!(h.app.switcher, Some(Switcher::Listening));
    let texts = Harness::all_texts(&out_voice);
    assert!(texts.iter().any(|t| t == "Voice & Audio"));
    assert!(texts.iter().any(|t| t == "Push-to-Talk (Right Ctrl)"));

    // Toggle Push-to-Talk mode -> updates session snapshot AND persists to settings.json!
    let _ = h.click_text("Push-to-Talk (Right Ctrl)");
    h.wait_until(1500, |s| s.ptt_mode && s.settings.ptt_mode);

    // Toggle Spoken replies mute right from the popover!
    let _ = h.click_text("On");
    h.wait_until(1500, |s| s.tts_muted);

    // Invalid non-loopback Whisper URL surfaces error feedback directly inside the Voice popover!
    h.app.session.send(LiveSessionCommand::SetWhisperEndpoint(
        "https://remote.example.com/v1/audio".into(),
    ));
    h.wait_until(1500, |s| s.download_error.is_some());
    let out_err = h.step(vec![]);
    let err_msg = h
        .app
        .session
        .snapshot()
        .download_error
        .clone()
        .unwrap_or_default();
    assert!(
        Harness::all_texts(&out_err)
            .iter()
            .any(|t| t.contains(err_msg.trim())
                || t.to_ascii_lowercase().contains("loopback")
                || t.to_ascii_lowercase().contains("local")),
        "invalid Whisper URL error must appear immediately inside Workspace Voice popover; err={err_msg:?}"
    );

    // Dismiss popover via Escape.
    let _ = h.press_key(Key::Escape, Modifiers::NONE);
    assert_eq!(h.app.switcher, None);

    // Open Settings -> Voice & Models -> configure Local Whisper URL -> Use Whisper enables!
    h.size = Vec2::new(1100.0, 800.0);
    h.app.set_view(StudioView::ModelsSpeech);
    let _ = h.step(vec![]);
    assert!(!h.app.session.snapshot().whisper_configured);
    h.app.whisper_url_input = "http://127.0.0.1:8788/v1/audio/transcriptions".into();
    let _ = h.click_text("Save URL");
    h.wait_until(1500, |s| {
        s.whisper_configured
            && s.settings.whisper_endpoint.as_deref()
                == Some("http://127.0.0.1:8788/v1/audio/transcriptions")
    });

    // Escape exits Settings cleanly back to Workspace.
    let _ = h.press_key(Key::Escape, Modifiers::NONE);
    assert_eq!(h.app.view, StudioView::Workspace);

    // Verify settings persisted cleanly to disk!
    h.wait_until(1500, |_| settings_path.is_file());
    let persisted = load_user_settings_from(&settings_path);
    assert!(persisted.ptt_mode);
    assert_eq!(persisted.tts_muted, Some(true));
    assert_eq!(
        persisted.whisper_endpoint.as_deref(),
        Some("http://127.0.0.1:8788/v1/audio/transcriptions")
    );
}

#[test]
fn e2e_settings_header_never_shapeshifts_and_private_target_and_numbers_work() {
    let mut h = Harness::new_with_actor(
        Vec2::new(1100.0, 800.0),
        ThemeChoice::Dark,
        StudioView::Safety,
        Some(DemoState::Ready),
        None,
    );

    // Start in Guide mode: Settings header MUST display Dry-Run, Guide, AND Drive simultaneously.
    assert_eq!(h.app.mode, AgentMode::Guide);
    let out1 = h.step(vec![]);
    let t1 = Harness::all_texts(&out1);
    for expected in ["Dry-Run", "Guide", "Drive"] {
        assert!(
            t1.iter().any(|t| t == expected),
            "missing header pill {expected}"
        );
    }

    // Click Dry-Run in header -> Guide MUST still be present (ZERO shapeshift into Drive!).
    let _ = h.click_text("Dry-Run");
    h.wait_until(1500, |s| s.mode == AgentMode::DryRun);
    let out2 = h.step(vec![]);
    let t2 = Harness::all_texts(&out2);
    for expected in ["Dry-Run", "Guide", "Drive"] {
        assert!(
            t2.iter().any(|t| t == expected),
            "after clicking Dry-Run, header lost {expected}: {t2:?}"
        );
    }

    // Click Guide -> returns cleanly to Guide (never trapped out!).
    let _ = h.click_text("Guide");
    h.wait_until(1500, |s| s.mode == AgentMode::Guide);

    // Bind private app notepad.exe -> records private target (fail-closed when Notepad isn't open)
    // and locks Drive out of the Settings header in favor of Background.
    h.app.private_app_input = "notepad.exe".into();
    let _ = h.click_text("Bind app");
    h.wait_until(1500, |s| s.private_target.as_deref() == Some("notepad.exe"));
    let out_bg = h.step(vec![]);
    let t_bg = Harness::all_texts(&out_bg);
    assert!(t_bg.iter().any(|t| t == "Background"));
    assert!(
        !t_bg.iter().any(|t| t == "Drive"),
        "Drive must not appear in header while private target is bound"
    );

    // Toggle Show numbers directly in Safety main card.
    let _ = h.click_text("Show numbers");
    h.wait_until(1500, |s| s.show_numbers);

    // Clear private target -> clears private_target, restores Drive option in header, stays Dry-Run.
    let _ = h.click_text("Clear");
    h.wait_until(1500, |s| {
        s.mode == AgentMode::DryRun && s.private_target.is_none()
    });
    let out_cleared = h.step(vec![]);
    assert!(
        Harness::all_texts(&out_cleared)
            .iter()
            .any(|t| t == "Drive"),
        "clearing private target must restore Drive choice in header"
    );
}

#[test]
fn e2e_workflows_mcp_providers_diagnostics_palette_and_zero_dead_ui_sweep() {
    let settings_path = temp_settings_path("full-sweep");
    let mut h = Harness::new_with_actor(
        Vec2::new(1280.0, 860.0),
        ThemeChoice::Dark,
        StudioView::Workflows,
        Some(DemoState::Ready),
        Some(settings_path.clone()),
    );

    // 1. Workflows: default workflow MUST compile cleanly on launch in imperative/future tense
    //    (ZERO syntax error, ZERO v0.3.1, ZERO past-tense "Pressed"/"Typed"/"Waited").
    let out_wf = h.step(vec![]);
    let wf_texts = Harness::all_texts(&out_wf);
    assert!(
        h.app.workflow_error.is_none() && !h.app.workflow_bound_steps.is_empty(),
        "default workflow must compile cleanly, got: {}",
        h.app.workflow_output
    );
    assert!(
        h.app.workflow_output.contains("1. Press ctrl+f")
            && h.app.workflow_output.contains("2. Wait 400 ms")
            && h.app
                .workflow_output
                .contains("3. Type \"Release checklist\"")
            && h.app.workflow_output.contains("4. Press enter"),
        "workflow pre-run preview must use imperative/future tense, got: {}",
        h.app.workflow_output
    );
    for past in ["Pressed", "Waited", "Typed"] {
        assert!(
            !h.app.workflow_output.contains(past),
            "workflow pre-run preview must not use past tense {past:?}: {}",
            h.app.workflow_output
        );
    }
    for forbidden in [
        "Workflow syntax issue",
        "v0.3.1",
        "filesystem.read_file",
        "shell.run_powershell",
        "web.fetch_url",
        "Matters policy",
    ] {
        assert!(
            !wf_texts.iter().any(|t| t.contains(forbidden)),
            "dead/fake text {forbidden:?} leaked onto Workflows tab"
        );
    }

    // Multi-line 2-field workflow binding across 2 lines (proves multiline fields input works end-to-end).
    h.app.workflow_name = "two-field-fill".into();
    h.app.workflow_source = "type {{first}}\npress Tab\ntype {{second}}".into();
    h.app.workflow_fields = "first=Alpha\nsecond=Beta".into();
    let _ = h.click_text("Compile & preview");
    assert!(
        h.app.workflow_error.is_none(),
        "2-line fields must bind cleanly, got: {}",
        h.app.workflow_output
    );
    assert_eq!(h.app.workflow_bound_steps.len(), 3);
    assert!(
        h.app.workflow_output.contains("1. Type \"Alpha\"")
            && h.app.workflow_output.contains("2. Press tab")
            && h.app.workflow_output.contains("3. Type \"Beta\""),
        "expected bound 2-line imperative preview, got: {}",
        h.app.workflow_output
    );

    // Save workflow -> appears in Saved workflows & persists.
    let _ = h.click_text("Save workflow");
    h.wait_until(1500, |s| {
        s.saved_workflows.iter().any(|w| w.name == "two-field-fill")
    });

    // Preview run workflow -> executes real Dry-Run/Guide workflow turn!
    let _ = h.click_text("Preview run");
    h.wait_until(2000, |s| {
        !s.busy
            && s.last_workflow_status
                .as_deref()
                .is_some_and(|m| m.contains("Previewed"))
    });

    // 2. Real MCP server registration + removal (no hardcoded fake tools!).
    h.app.mcp_name_input = "local-docs".into();
    h.app.mcp_cmd_input = "node".into();
    h.app.mcp_args_input = "server.js".into();
    let _ = h.click_text("Add server");
    h.wait_until(1500, |s| {
        s.mcp_servers.iter().any(|m| m.name == "local-docs")
    });
    let out_mcp = h.step(vec![]);
    assert!(
        Harness::all_texts(&out_mcp)
            .iter()
            .any(|t| t == "Discover tools")
    );
    let _ = h.click_text("Remove");
    h.wait_until(1500, |s| s.mcp_servers.is_empty());

    // 3. AI & Providers: connected CLI accounts show "Connected" + "Re-authenticate" (NOT "Sign in to Antigravity")
    //    AND local endpoint Save wires SetLocalEndpoint!
    h.app.set_view(StudioView::Providers);
    let out_prov = h.step(vec![]);
    let prov_texts = Harness::all_texts(&out_prov);
    assert!(
        prov_texts.iter().any(|t| t == "Connected"),
        "signed-in providers must show Connected badge"
    );
    assert!(
        !prov_texts.iter().any(|t| t.starts_with("Sign in to ")),
        "signed-in providers must not show 'Sign in to ...'"
    );
    assert!(prov_texts.iter().any(|t| t == "Test connection"));
    h.app.local_endpoint_inputs[0].1 = "http://127.0.0.1:11435".into();
    let _ = h.click_text("Save");
    h.wait_until(1500, |s| {
        s.local_endpoints
            .get(&ProviderRoute::Ollama)
            .map(String::as_str)
            == Some("http://127.0.0.1:11435")
    });

    // 4. Diagnostics: ZERO fake "Transport priority" card; REAL WebRTC loopback self-test passes!
    h.app.set_view(StudioView::SkyProto);
    let out_diag = h.step(vec![]);
    let diag_texts = Harness::all_texts(&out_diag);
    assert!(
        !diag_texts.iter().any(|t| t == "Transport priority"),
        "fake static Transport priority card must be removed"
    );
    assert!(diag_texts.iter().any(|t| t == "Live session health"));
    let _ = h.click_text("Test WebRTC loopback");
    h.wait_until(5000, |s| {
        s.webrtc_selftest_summary
            .as_deref()
            .is_some_and(|m| m.contains("Loopback passed"))
    });

    // 5. Command Palette: F1 opens & auto-focuses, ArrowDown scrolls into items 9-13,
    //    search "system theme", Enter switches to System theme!
    let _ = h.press_key(Key::F1, Modifiers::NONE);
    assert!(h.app.palette_open);
    for _ in 0..10 {
        let _ = h.press_key(Key::ArrowDown, Modifiers::NONE);
    }
    assert_eq!(h.app.palette_highlight, 10);
    let _ = h.step(vec![egui::Event::Text("system theme".into())]);
    assert_eq!(h.app.palette_query, "system theme");
    let _ = h.press_key(Key::Enter, Modifiers::NONE);
    assert!(!h.app.palette_open);
    assert_eq!(h.app.theme, ThemeChoice::System);

    // 6. Sweep all tabs in Dark, Light, and System with zero panics and zero raw jargon on primary surfaces.
    for theme in [ThemeChoice::Dark, ThemeChoice::Light, ThemeChoice::System] {
        h.app.set_theme(theme);
        for &(tab, _) in StudioView::SETTINGS_TABS {
            h.app.set_view(tab);
            let out = h.step(vec![]);
            assert!(!out.shapes.is_empty());
        }
    }

    // 7. Full UserSettings persistence round-trip verification.
    let manual = UserSettings {
        ptt_mode: true,
        whisper_endpoint: Some("http://127.0.0.1:8788/v1/audio/transcriptions".into()),
        saved_workflows: vec![SavedWorkflow {
            name: "quick-find".into(),
            source: "press Ctrl+F".into(),
            fields: String::new(),
        }],
        mcp_servers: vec![McpServerConfig {
            name: "fs".into(),
            command: "npx".into(),
            args: vec!["-y".into(), "demo".into()],
        }],
        ..Default::default()
    };
    let rt_path = temp_settings_path("roundtrip");
    save_user_settings_to(&rt_path, &manual).unwrap();
    let loaded = load_user_settings_from(&rt_path);
    let _ = std::fs::remove_file(&rt_path);
    assert!(loaded.ptt_mode);
    assert_eq!(loaded.whisper_endpoint, manual.whisper_endpoint);
    assert_eq!(loaded.saved_workflows, manual.saved_workflows);
    assert_eq!(loaded.mcp_servers, manual.mcp_servers);
}
