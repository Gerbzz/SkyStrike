//! Optional first-run walkthrough. Navigation never selects a model, grants
//! screen access, starts a download, or changes the desktop mode.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SetupStep {
    Model,
    Voice,
    Controls,
}

fn model_note(s: &LiveSessionSnapshot) -> &'static str {
    let model = s.selection();
    if model.route.is_none() {
        "Type simple commands now. Choose a model for questions and multi-step tasks."
    } else if !s.allows(model) {
        "Review where your prompt and screen will go before allowing this model."
    } else if !model.is_verified() || model.effective_locality() == ModelLocality::Unknown {
        "The selected model is unverified. Check its connection in Settings."
    } else if model.effective_locality() == ModelLocality::Local {
        "Verified local model. You can change it from the model menu."
    } else {
        "Verified cloud model. Desktop requests can include visible window content."
    }
}

impl SkyStrikeApp {
    fn setup_actions(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        s: &LiveSessionSnapshot,
        step: SetupStep,
    ) {
        use SetupStep::*;
        match step {
            Model => {
                let label = if s.selection().route.is_some() {
                    "Model options"
                } else {
                    "Choose model"
                };
                if quiet_pill_button(ui, p, label, true).clicked() {
                    self.toggle_switcher(Switcher::Brain);
                }
                if quiet_pill_button(ui, p, "Next", false).clicked() {
                    self.setup_step = Some(Voice);
                }
            }
            Voice => {
                if quiet_pill_button(ui, p, "Voice options", !s.voice_setup.is_ready()).clicked() {
                    self.toggle_switcher(Switcher::Listening);
                }
                let can_test = !s.safe_check && !s.listening && !s.busy;
                if s.voice_setup.is_ready()
                    && quiet_pill_button_enabled(ui, p, "Test microphone", true, can_test).clicked()
                {
                    self.session.send(LiveSessionCommand::RunSafeVoiceCheck);
                }
                if quiet_pill_button(ui, p, "Next", false).clicked() {
                    self.setup_step = Some(Controls);
                }
            }
            Controls => {
                if quiet_pill_button(ui, p, "Review modes", false).clicked() {
                    self.toggle_switcher(Switcher::Mode);
                }
                if quiet_pill_button(ui, p, "Finish setup", true).clicked() {
                    self.dismiss_setup(s);
                }
            }
        }
    }

    fn dismiss_setup(&mut self, s: &LiveSessionSnapshot) {
        self.setup_step = None;
        self.focus_composer = true;
        if !s.onboarding_completed && !s.onboarding_dismissed {
            self.session
                .send(LiveSessionCommand::SetOnboardingDismissed(true));
        }
    }

    pub(super) fn render_quick_setup(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        glass: &GlassTokens,
        s: &LiveSessionSnapshot,
    ) {
        use SetupStep::*;
        let Some(step) = self.setup_step else {
            return;
        };
        let note = match step {
            Model => model_note(s).to_owned(),
            Voice if s.voice_setup.is_ready() => {
                "Test speech without desktop actions. Hold Right Ctrl to talk during normal use."
                    .into()
            }
            Voice => {
                "Type now or review the speech engine and download size in Voice options.".into()
            }
            Controls => format!(
                "{} · {}",
                mode_short_label(s.mode),
                mode_plain_description(s.mode)
            ),
        };
        const KEYS: &str =
            "Double Esc stops a task. Press F8 only after reviewing a request for approval.";
        egui::Frame::new()
            .fill(glass.card_bg)
            .stroke(Stroke::new(1.0, glass.border))
            .corner_radius(CornerRadius::same(16))
            .inner_margin(Margin::symmetric(14, 10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.spacing_mut().item_spacing = Vec2::new(8., 6.);
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Quick setup")
                            .font(font_semibold(15.))
                            .color(p.text),
                    );
                    ui.add_space(4.);
                    for (key, title) in [
                        (Model, "1  Model"),
                        (Voice, "2  Voice"),
                        (Controls, "3  Controls"),
                    ] {
                        if quiet_pill_button(ui, p, title, step == key).clicked() {
                            self.setup_step = Some(key);
                        }
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .button("Skip")
                            .on_hover_text("Keep your current settings")
                            .clicked()
                        {
                            self.dismiss_setup(s);
                        }
                    });
                });
                ui.label(
                    RichText::new(note)
                        .font(font_body(13.))
                        .color(p.text_secondary),
                );
                if step == Controls {
                    ui.label(
                        RichText::new(KEYS)
                            .font(font_body(12.))
                            .color(p.text_secondary),
                    );
                }
                ui.horizontal_wrapped(|ui| self.setup_actions(ui, p, s, step));
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quick_setup_navigation_and_example_never_submit_or_select() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let mut frame = eframe::Frame::_new_kittest();
        let mut app = SkyStrikeApp::new(HudLaunchConfig::default());
        app.setup_step = Some(SetupStep::Model);
        let mut commands = app.session.capture_headless_commands();
        let mut draw = |events| {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(760., 420.))),
                    events,
                    ..Default::default()
                },
                |ui| eframe::App::ui(&mut app, ui, &mut frame),
            );
            out.textures_delta.clear();
            out
        };
        for label in ["Next", "Next", "Scroll down"] {
            let _ = draw(vec![]);
            let out = draw(vec![]);
            let pos = out
                .shapes
                .iter()
                .find_map(|item| {
                    let egui::Shape::Text(t) = &item.shape else {
                        return None;
                    };
                    (t.galley.text() == label).then(|| t.pos + t.galley.size() * 0.5)
                })
                .unwrap_or_else(|| panic!("missing {label}"));
            for pressed in [true, false] {
                let _ = draw(vec![
                    egui::Event::PointerMoved(pos),
                    egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ]);
            }
        }
        assert_eq!(app.setup_step, Some(SetupStep::Controls));
        assert_eq!(app.composer_input, "Scroll down");
        assert!(commands.try_recv().is_err());
    }
}
