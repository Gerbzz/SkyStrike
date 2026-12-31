//! Local-only operator surfaces. Never hold screenshots or expose provider keys.
use crate::{
    palette::{RunCatalog, RunLogEntry, RunLogLevel},
    session::LiveSessionSnapshot,
    snapshot::{
        ConfigNode, ConfigOrigin, ConfigValue, FleetGridView, FleetLayout, FleetTargetStatus,
        FleetTile, RuntimeSnapshot,
    },
};
use egui::{RichText, Ui};
use std::collections::BTreeSet;

#[derive(Default, Copy, Clone, PartialEq, Eq)]
pub(crate) enum Section {
    #[default]
    Health,
    Start,
    Runs,
    Fleet,
    Settings,
}
#[derive(Default)]
pub(crate) struct Inspector {
    pub section: Section,
    tour: Option<crate::palette::Wizard<bool, u8>>,
    selected: Option<String>,
    filter: String,
    fleet: FleetGridView,
    targets: BTreeSet<String>,
}
fn runs(s: &LiveSessionSnapshot) -> RunCatalog {
    let mut catalog = RunCatalog::new();
    for turn in s.turn_log.iter().rev() {
        let id = format!("Turn {}", turn.id);
        let rows = [
            format!("{} actions dispatched", turn.commands_executed),
            format!(
                "{} · {:.0} ms",
                if turn.latency.fast_path {
                    "Local command"
                } else {
                    "Planned turn"
                },
                turn.latency.e2e_ms
            ),
            format!("Speech · {:?}", turn.speech),
        ];
        for (seq, message) in rows.into_iter().enumerate() {
            catalog.push(RunLogEntry {
                run_id: id.clone(),
                timestamp_ms: turn.started_ms.saturating_add(turn.latency.e2e_ms as u64),
                seq: turn.id.saturating_mul(3).saturating_add(seq as u64),
                level: RunLogLevel::Info,
                message,
            });
        }
    }
    for event in &s.run_events {
        if s.turn_log
            .iter()
            .any(|t| event.run_id == format!("Turn {}", t.id))
        {
            catalog.push(event.clone());
        }
    }
    catalog
}
fn settings(s: &LiveSessionSnapshot) -> ConfigNode {
    let mut tree = ConfigNode::new_root();
    let source = ConfigOrigin::UserFile("settings.json".into());
    for (name, value) in [
        ("desktop.mode", format!("{:?}", s.settings.mode)),
        ("desktop.approval", format!("{:?}", s.settings.permission)),
        ("voice.text_only", s.settings.text_only.to_string()),
        ("voice.push_to_talk", s.settings.ptt_mode.to_string()),
        ("voice.live", s.settings.live_stream_enabled.to_string()),
        (
            "voice.downloads",
            s.settings.voice_downloads_approved.to_string(),
        ),
        (
            "model.route",
            s.active_model
                .route
                .map_or("local commands", |r| r.id())
                .to_string(),
        ),
    ] {
        tree.set_entry(name, ConfigValue::Text(value), source.clone(), "");
    }
    for (key, value) in [
        ("desktop.mode", format!("{:?}", s.mode)),
        ("desktop.approval", format!("{:?}", s.permission)),
        ("voice.push_to_talk", s.ptt_mode.to_string()),
        ("voice.live", s.live_stream_enabled.to_string()),
    ] {
        let val = ConfigValue::Text(value);
        if tree.get(key).and_then(|v| v.value.as_ref()) != Some(&val) {
            tree.set_entry(key, val, ConfigOrigin::RuntimeOverride, "");
        }
    }
    for (key, name) in [
        ("safety.verifier", "SKYSTRIKE_LOCAL_GUARDRAIL_URL"),
        ("budget.limit", "SKYSTRIKE_MAX_SESSION_MICRO_USD"),
        ("motor.dexter", "SKYSTRIKE_DEXTER_URL"),
        ("voice.smartturn", "SKYSTRIKE_SMART_TURN_ONNX"),
    ] {
        if std::env::var_os(name).is_some() {
            tree.set_entry(
                key,
                ConfigValue::Text("Configured".into()),
                ConfigOrigin::EnvVar(name.to_owned()),
                "",
            );
        }
    }
    tree
}
impl Inspector {
    fn quick_start(&mut self, ui: &mut Ui, s: &LiveSessionSnapshot) {
        use crate::palette::Wizard;
        use skystrike_core::AgentMode;
        let guide = self.tour.get_or_insert_with(|| {
            Wizard::new(
                false,
                0,
                |voice, step| match step {
                    0 if *voice => Some(1),
                    0 | 1 => Some(2),
                    2 => Some(3),
                    _ => None,
                },
                |_, step| step == 3,
            )
        });
        ui.heading("Try a local command");
        match guide.current() {
            0 => {
                ui.label("Choose how you want to give commands. This walkthrough leaves your settings unchanged.");
                ui.radio_value(guide.state_mut(), false, "Type a command");
                ui.radio_value(guide.state_mut(), true, "Speak a command");
            }
            1 => {
                ui.label(if s.text_only{"Text only is on. To use your microphone, open Listening and turn off text-only mode."}else if !s.voice_setup.is_ready(){"Open Listening and check your speech engine before using voice."}else if s.ptt_mode{"Hold your push-to-talk shortcut while speaking, then release it."}else{"Use the microphone control to start and stop listening."});
            }
            2 => {
                ui.label(format!(
                    "Current mode · {:?}     Permission · {:?}",
                    s.mode, s.permission
                ));
                ui.label(match s.mode{
                    AgentMode::Guide=>"Guide explains the step. It leaves applications and the pointer alone.",
                    AgentMode::DryRun=>"Dry-Run previews the action and shows how safety checks apply.",
                    AgentMode::Background=>"Background is limited to the selected private application.",
                    AgentMode::Drive=>"Drive can act on the current desktop. Confirm the target and review any approval request."
                });
                ui.weak("For a safe preview, choose Dry-Run in the workspace before submitting a command.");
            }
            _ => {
                ui.label(if *guide.state(){"Return to the workspace. With Dry-Run selected, say “scroll down”."}else{"Return to the workspace. With Dry-Run selected, type “open Discord” and press Enter."});
                ui.label("Check the transcript and action preview. For a real scroll, select the intended window first. Only Drive can send foreground input.");
            }
        }
        ui.horizontal(|ui| {
            if ui
                .add_enabled(guide.can_go_back(), egui::Button::new("Back"))
                .clicked()
            {
                guide.back();
            }
            if guide.can_finish() {
                if ui.button("Done").clicked() {
                    self.section = Section::Health;
                    while guide.back().is_some() {}
                }
            } else if ui.button("Next").clicked() {
                guide.advance();
            }
        });
    }

    pub(crate) fn render(
        &mut self,
        ui: &mut Ui,
        s: &LiveSessionSnapshot,
        r: &RuntimeSnapshot,
    ) -> bool {
        ui.horizontal_wrapped(|ui| {
            for (section, label) in [
                (Section::Health, "Health"),
                (Section::Start, "Quick start"),
                (Section::Runs, "Run inspector"),
                (Section::Fleet, "Target grid"),
                (Section::Settings, "Configuration"),
            ] {
                ui.selectable_value(&mut self.section, section, label);
            }
        });
        ui.add_space(8.);
        match self.section {
            Section::Health => return false,
            Section::Start => self.quick_start(ui, s),
            Section::Runs => {
                if !s.active_plan_steps.is_empty() {
                    use crate::palette::{BannerStep, BannerStepStatus, PhaseBanner};
                    let next = s.active_plan_steps.iter().position(|step| !step.completed);
                    let plan = PhaseBanner::new(
                        "Current plan",
                        s.active_plan_steps
                            .iter()
                            .enumerate()
                            .map(|(idx, step)| BannerStep {
                                id: format!("s{}", idx + 1),
                                label: step.label.clone(),
                                phase: if Some(idx) == next {
                                    r.action_phase
                                } else {
                                    None
                                },
                                elapsed_ms: None,
                                status: if step.completed {
                                    BannerStepStatus::Completed
                                } else if s.busy && Some(idx) == next {
                                    BannerStepStatus::Active
                                } else {
                                    BannerStepStatus::Pending
                                },
                            })
                            .collect(),
                    );
                    let counts = plan.summary_counts();
                    ui.label(format!(
                        "Plan · {} of {} complete",
                        counts.completed, counts.total
                    ));
                    ui.add(egui::ProgressBar::new(
                        counts.completed as f32 / counts.total as f32,
                    ));
                    if let Some(active) = plan.active_step() {
                        ui.weak(format!("Checking step {}", active.id));
                    }
                }
                let catalog = runs(s);
                let ids = catalog.run_ids();
                if self
                    .selected
                    .as_ref()
                    .is_some_and(|id| !ids.contains(&id.as_str()))
                {
                    self.selected = None;
                }
                ui.heading("Session activity");
                ui.weak(
                    "Dispatch and timing only. Prompts and screen contents stay out of this view.",
                );
                if ids.is_empty() {
                    ui.label("No turns in this session.");
                    return true;
                }
                ui.add(egui::TextEdit::singleline(&mut self.filter).hint_text("Filter events"));
                ui.columns(2, |cols| {
                    cols[0].selectable_value(&mut self.selected, None, "All turns");
                    for id in ids {
                        cols[0].selectable_value(&mut self.selected, Some(id.into()), id);
                    }
                    let select = self.selected.clone().map(|id| BTreeSet::from([id]));
                    for event in catalog
                        .merged_timeline(select.as_ref(), RunLogLevel::Info, &self.filter)
                        .entries
                    {
                        let t = event.timestamp_ms / 1000;
                        cols[1].label(
                            RichText::new(format!(
                                "{} · {:02}:{:02}:{:02} UTC",
                                event.run_id,
                                t / 3600 % 24,
                                t / 60 % 60,
                                t % 60
                            ))
                            .small()
                            .weak(),
                        );
                        cols[1].label(event.message);
                        cols[1].separator();
                    }
                });
            }
            Section::Settings => {
                ui.heading("Effective configuration");
                let tree = settings(s);
                for leaf in tree.flatten_leaves() {
                    ui.horizontal_wrapped(|ui| {
                        ui.strong(&leaf.full_path);
                        if let Some(v) = &leaf.value {
                            ui.label(v.display_value());
                        }
                        ui.weak(leaf.origin.badge_label());
                    });
                }
            }
            Section::Fleet => self.grid(ui, s, r),
        }
        true
    }
    fn update(&mut self, s: &LiveSessionSnapshot, r: &RuntimeSnapshot) {
        let mut entries = Vec::new();
        entries.push((
            "local".to_string(),
            "This PC".to_string(),
            if s.private_target.is_some() {
                FleetTargetStatus::Protected
            } else if s.busy {
                FleetTargetStatus::Active
            } else {
                FleetTargetStatus::Idle
            },
        ));
        for route in &s.configured_routes {
            let status = if s.active_model.route == Some(*route) && s.active_model.is_verified() {
                FleetTargetStatus::Active
            } else {
                FleetTargetStatus::Idle
            };
            entries.push((
                format!("provider/{}", route.id()),
                route.id().into(),
                status,
            ));
        }
        for server in &s.mcp_servers {
            entries.push((
                format!("stdio/{}", server.name),
                server.name.clone(),
                if s.mcp_inspecting.as_ref() == Some(&server.name) {
                    FleetTargetStatus::Active
                } else {
                    FleetTargetStatus::Idle
                },
            ));
        }
        for (name, _) in &s.shared_mcp {
            entries.push((
                format!("registry/{name}"),
                name.clone(),
                FleetTargetStatus::Idle,
            ));
        }
        let active: BTreeSet<_> = entries.iter().map(|e| e.0.clone()).collect();
        for stale in self.targets.difference(&active) {
            self.fleet.remove_tile(stale);
        }
        self.targets = active;
        for (id, label, status) in entries {
            let mut tile = FleetTile::new(&id, label);
            tile.status = status;
            if id == "local" {
                tile.latency_ms = s.latency.e2e_ms;
                tile.action_phase = r.action_phase;
            }
            self.fleet.upsert_tile(tile);
        }
        let ids: Vec<_> = self
            .fleet
            .visible_tiles()
            .iter()
            .map(|t| t.target_id.clone())
            .collect();
        let token = self.fleet.render_nonce();
        for id in ids {
            self.fleet.accept_frame(&id, token, r.revision);
        }
    }
    fn grid(&mut self, ui: &mut Ui, s: &LiveSessionSnapshot, r: &RuntimeSnapshot) {
        self.update(s, r);
        ui.heading("Configured targets");
        ui.weak("Local session, model routes and tool servers. Idle entries have no live connectivity check.");
        ui.horizontal_wrapped(|ui| {
            for (layout, label) in [
                (FleetLayout::Single1x1, "1 × 1"),
                (FleetLayout::Quad2x2, "2 × 2"),
                (FleetLayout::Grid3x3, "3 × 3"),
            ] {
                if ui
                    .selectable_label(self.fleet.layout() == layout, label)
                    .clicked()
                {
                    self.fleet.set_layout(layout);
                }
            }
            if ui.button("Previous").clicked() {
                self.fleet.prev_page();
            }
            ui.label(format!(
                "{} / {}",
                self.fleet.page() + 1,
                self.fleet.page_count()
            ));
            if ui.button("Next").clicked() {
                self.fleet.next_page();
            }
        });
        let cols = self.fleet.layout().cols();
        let mut pick = None;
        for row in self.fleet.visible_tiles().chunks(cols) {
            ui.columns(cols, |cells| {
                for (tile, cell) in row.iter().zip(cells) {
                    cell.group(|ui| {
                        if ui
                            .selectable_label(
                                self.fleet.selected_target_id() == Some(tile.target_id.as_str()),
                                &tile.display_name,
                            )
                            .clicked()
                        {
                            pick = Some(tile.target_id.clone());
                        }
                        ui.label(format!("{:?}", tile.status));
                        if tile.target_id == "local" {
                            ui.weak(format!("{:.0} ms", tile.latency_ms));
                        }
                    });
                }
            });
        }
        if let Some(id) = pick {
            self.fleet.select_target(&id);
        }
        if let Some(id) = self.fleet.selected_target_id() {
            ui.monospace(id);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn diagnostics_are_reachable_without_prompt_or_key_disclosure() {
        let mut s = LiveSessionSnapshot::new(std::env::temp_dir(), None, None, false);
        s.last_transcript = "sensitive prompt".into();
        let mut i = Inspector::default();
        let r = RuntimeSnapshot::default();
        let ctx = egui::Context::default();
        for section in [
            Section::Start,
            Section::Runs,
            Section::Settings,
            Section::Fleet,
        ] {
            i.section = section;
            let mut out = ctx.run_ui(Default::default(), |ui| {
                assert!(i.render(ui, &s, &r));
            });
            out.textures_delta.clear();
        }
        assert_eq!(i.fleet.total_tiles(), 1);
        assert!(!format!("{:?}", settings(&s)).contains("sensitive prompt"));
    }
}
