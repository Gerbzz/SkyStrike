//! Pure-Rust `egui` clean-room port of Freefall's `ShareView.swift`
//! (`ShareConsent` and standalone `DisclosureView`).
//!
//! Renders the one plain screen shown once before any frame is sent: what
//! SkyStrike sends, and to whom, with a one-click switch into Private mode
//! (sharing only one chosen app's windows) and a standalone `480 × 250`
//! pre-connection disclosure window for installs that skipped or pre-dated
//! onboarding disclosure.
//!
//! All side effects (recording consent, connecting, enabling Live, changing
//! capture scope, choosing a Private-mode app, and refreshing the running-app
//! list on first appearance) are returned as typed [`ShareViewAction`] values
//! so the view stays deterministic, pure, and headlessly testable.

use std::collections::HashSet;

use egui::{
    Align2, Color32, CornerRadius, FontId, Id, Margin, Order, Pos2, Response, RichText, Sense,
    Shape, Stroke, Ui, Vec2,
};
use serde::{Deserialize, Serialize};
use skystrike_core::ff_disclosure::{self, CaptureMode, Consent, PRIVATE_MODE_HINT};

use crate::theme::{Palette, active_fonts_ready, font_body, font_display, font_semibold, palette};

/// Width of the standalone disclosure window matching Freefall's `480 × 250` frame.
pub const DISCLOSURE_WINDOW_WIDTH: f32 = 480.0;
/// Height of the standalone disclosure window matching Freefall's `480 × 250` frame.
pub const DISCLOSURE_WINDOW_HEIGHT: f32 = 250.0;
/// Inner padding of the standalone disclosure window (`28` pt).
pub const DISCLOSURE_WINDOW_PADDING: i8 = 28;
/// Vertical gap below the standalone disclosure window header (`14` pt).
pub const DISCLOSURE_HEADER_GAP: f32 = 14.0;
/// Brand mark size in the standalone disclosure window header (`28` pt).
pub const DROP_MARK_SIZE: f32 = 28.0;
/// Width of the Private-mode app picker (`200` pt).
pub const APP_PICKER_WIDTH: f32 = 200.0;
/// Height of the primary `"I understand"` action button (`28` pt).
pub const ACTION_BUTTON_HEIGHT: f32 = 28.0;
/// Bottom spacing beneath the disclosure paragraph when no new-recipients line is shown (`10` pt).
pub const DISCLOSURE_GAP_NO_NEW_LINE: f32 = 10.0;
/// Bottom spacing beneath the disclosure paragraph when a new-recipients line follows (`4` pt).
pub const DISCLOSURE_GAP_WITH_NEW_LINE: f32 = 4.0;

/// Default title for the standalone pre-connection disclosure window.
pub const DEFAULT_DISCLOSURE_TITLE: &str = "Before SkyStrike starts";
/// Label for the primary consent button.
pub const ACCEPT_BUTTON_LABEL: &str = "I understand";
/// Label for switching from whole-screen capture into Private mode.
pub const USE_PRIVATE_MODE_LABEL: &str = "Use Private mode instead";
/// Label for switching from Private mode back to whole-screen capture.
pub const SHARE_WHOLE_SCREEN_LABEL: &str = "Share the whole screen";
/// Label preceding the Private-mode app picker.
pub const APP_TO_SHARE_LABEL: &str = "App to share";
/// Placeholder entry in the Private-mode app picker when no app is selected.
pub const PICK_AN_APP_LABEL: &str = "Pick an app";
/// Accessibility / hover description for the Private-mode app picker.
pub const APP_PICKER_ACCESSIBILITY_LABEL: &str = "App to share in Private mode";

/// Follow-up action requested after the user accepts the disclosure.
///
/// Mirrors `AppState.acceptDisclosure()` in Freefall: if Live was waiting for
/// consent, enable Live; otherwise if a connection or pending work was waiting,
/// connect; otherwise stay idle.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcceptFollowUp {
    #[default]
    None,
    Connect,
    EnableLive,
}

/// Typed side-effect events emitted by [`show_share_consent`],
/// [`show_disclosure_view`], and [`show_disclosure_window`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShareViewAction {
    /// The user clicked `"I understand"` and consent was recorded for all
    /// `accepted_recipients`.
    Accepted {
        accepted_recipients: Vec<String>,
        capture_mode: CaptureMode,
        shared_app: Option<String>,
        follow_up: AcceptFollowUp,
    },
    /// The user switched between whole-screen capture and Private mode.
    CaptureModeChanged(CaptureMode),
    /// The user selected or cleared the Private-mode app.
    PrivateAppChanged(Option<String>),
    /// Emitted once when the view first appears so the host can populate
    /// [`ShareConsentState::apps`] via [`ShareConsentState::refresh_apps`].
    RequestAppChoices,
}

impl ShareViewAction {
    /// Returns `true` if this action represents disclosure acceptance.
    pub const fn is_accepted(&self) -> bool {
        matches!(self, Self::Accepted { .. })
    }
}

/// Returns `true` if any action in `actions` is [`ShareViewAction::Accepted`].
pub fn was_accepted(actions: &[ShareViewAction]) -> bool {
    actions.iter().any(ShareViewAction::is_accepted)
}

/// Filters running application names for Private mode: removes blank entries
/// and `own_app_name` (case-insensitively), deduplicates, and sorts
/// case-insensitively (mirroring `AppState.shareableApps()`).
pub fn filter_shareable_apps<S: AsRef<str>>(
    running_apps: &[S],
    own_app_name: Option<&str>,
) -> Vec<String> {
    let own = own_app_name.map(|s| s.trim().to_ascii_lowercase());
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for raw in running_apps {
        let trimmed = raw.as_ref().trim();
        if trimmed.is_empty() {
            continue;
        }
        if own
            .as_deref()
            .is_some_and(|o| !o.is_empty() && trimmed.to_ascii_lowercase() == o)
        {
            continue;
        }
        if seen.insert(trimmed.to_string()) {
            out.push(trimmed.to_string());
        }
    }
    out.sort_by(|a, b| {
        a.to_ascii_lowercase()
            .cmp(&b.to_ascii_lowercase())
            .then_with(|| a.cmp(b))
    });
    out
}

/// Builds the Private-mode picker choices from currently running applications,
/// keeping a previously saved app listed at the top even if it is not running
/// right now (mirroring `SettingsView.appChoices(_:)`).
pub fn app_choices<S: AsRef<str>>(running_apps: &[S], saved_app: &str) -> Vec<String> {
    let mut apps = filter_shareable_apps(running_apps, None);
    let saved = saved_app.trim();
    if !saved.is_empty() && !apps.iter().any(|app| app == saved) {
        apps.insert(0, saved.to_string());
    }
    apps
}

/// Complete state backing [`show_share_consent`], [`show_disclosure_view`], and
/// [`show_disclosure_window`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShareConsentState {
    /// Accepted consent history (recipient set, or `None` prior to first acceptance).
    pub consent: Consent,
    /// Recipients named by the currently shown disclosure.
    pub shown_recipients: Vec<String>,
    /// Optional separate recipient list used for the Private-mode `sending_text`
    /// indicator (e.g. `recipients(includeLive: live)`). When `None`,
    /// [`Self::shown_recipients`] is used.
    pub active_recipients: Option<Vec<String>>,
    /// Whether speech-to-text stays local on this device.
    pub voice_local: bool,
    /// Whether cross-session memory is enabled.
    pub memory_on: bool,
    /// Whether only voice leaves the device (screen & app text confirmed local).
    pub voice_only: bool,
    /// Whether a capture/streaming session is currently active.
    pub active: bool,
    /// Current capture scope (`Screen` or `App` for Private mode).
    pub capture_mode: CaptureMode,
    /// Selected app name for Private mode (`""` when none is picked).
    pub private_app: String,
    /// Picker choices populated on appear via [`Self::refresh_apps`].
    pub apps: Vec<String>,
    /// Tracks whether the initial on-appear app-choices refresh has been requested.
    pub apps_loaded: bool,
    /// True when an action attempted to connect before consent was granted.
    pub needs_disclosure: bool,
    /// True when Live mode was requested and is waiting for consent.
    pub wants_live: bool,
    /// True when a pending user prompt or running demo should connect after consent.
    pub has_pending_work: bool,
    /// Optional host-supplied disclosure paragraph override.
    pub disclosure_text_override: Option<String>,
    /// Optional host-supplied sending indicator line override.
    pub sending_text_override: Option<String>,
    /// Title shown in the standalone disclosure window header.
    pub title: String,
}

impl Default for ShareConsentState {
    fn default() -> Self {
        Self {
            consent: Consent::new(),
            shown_recipients: Vec::new(),
            active_recipients: None,
            voice_local: false,
            memory_on: false,
            voice_only: false,
            active: false,
            capture_mode: CaptureMode::Screen,
            private_app: String::new(),
            apps: Vec::new(),
            apps_loaded: false,
            needs_disclosure: false,
            wants_live: false,
            has_pending_work: false,
            disclosure_text_override: None,
            sending_text_override: None,
            title: DEFAULT_DISCLOSURE_TITLE.to_string(),
        }
    }
}

impl ShareConsentState {
    /// Creates a new disclosure view state for the given recipient names.
    pub fn new<I, S>(shown_recipients: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            shown_recipients: shown_recipients.into_iter().map(Into::into).collect(),
            ..Self::default()
        }
    }

    /// Sets the existing [`Consent`] record (e.g. loaded from persisted preferences).
    pub fn with_consent(mut self, consent: Consent) -> Self {
        self.consent = consent;
        self
    }

    /// Overrides the standalone disclosure window title.
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = title.into();
        self
    }

    /// Sets the initial capture mode.
    pub fn with_capture_mode(mut self, mode: CaptureMode) -> Self {
        self.capture_mode = mode;
        self
    }

    /// Sets the initial Private-mode target app and keeps it present in `apps`.
    pub fn with_private_app(mut self, app: impl Into<String>) -> Self {
        self.private_app = app.into();
        self.ensure_saved_app_listed();
        self
    }

    /// Sets an explicit recipient list for [`Self::sending_text`].
    pub fn with_active_recipients<I, S>(mut self, recipients: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.active_recipients = Some(recipients.into_iter().map(Into::into).collect());
        self
    }

    /// The app Private mode shares, or `None` when none is picked (`AppState.sharedApp`).
    pub fn shared_app(&self) -> Option<&str> {
        let trimmed = self.private_app.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    }

    /// Plain-English disclosure body paragraph (`AppState.disclosureText`).
    pub fn disclosure_text(&self) -> String {
        if let Some(custom) = &self.disclosure_text_override {
            return custom.clone();
        }
        ff_disclosure::first_run(&self.shown_recipients, self.voice_local, self.memory_on)
    }

    /// Extra highlight line shown when consent was previously accepted and new
    /// recipients were added (`AppState.disclosureNewLine`). Always `None` on
    /// first run before the first acceptance.
    pub fn disclosure_new_line(&self) -> Option<String> {
        self.consent.accepted()?;
        ff_disclosure::new_recipients_line(&self.consent.unaccepted(&self.shown_recipients))
    }

    /// Exact bottom padding beneath the disclosure text (`10` pt without a new
    /// recipients line, `4` pt when a new recipients line follows).
    pub fn disclosure_bottom_padding(&self) -> f32 {
        if self.disclosure_new_line().is_none() {
            DISCLOSURE_GAP_NO_NEW_LINE
        } else {
            DISCLOSURE_GAP_WITH_NEW_LINE
        }
    }

    /// Plain-English streaming indicator sentence shown in Private mode
    /// (`AppState.sendingText`).
    pub fn sending_text(&self) -> String {
        if let Some(custom) = &self.sending_text_override {
            return custom.clone();
        }
        let recs = self
            .active_recipients
            .as_deref()
            .unwrap_or(&self.shown_recipients);
        ff_disclosure::indicator(
            self.capture_mode,
            self.shared_app(),
            recs,
            self.active,
            self.voice_local,
            self.voice_only,
        )
    }

    /// Hint shown beneath the disclosure text while whole-screen mode is active.
    pub const fn private_mode_hint(&self) -> &'static str {
        PRIVATE_MODE_HINT
    }

    /// Returns `true` when the `"I understand"` primary button is enabled.
    ///
    /// Disabled in Private mode (`CaptureMode::App`) until an app is picked.
    pub fn can_accept(&self) -> bool {
        !(self.capture_mode == CaptureMode::App && self.shared_app().is_none())
    }

    /// Returns `true` when stored consent already covers every shown recipient.
    pub fn is_covered(&self) -> bool {
        self.consent.covers(&self.shown_recipients)
    }

    /// Label for the secondary link button toggling between whole-screen and Private mode.
    pub const fn toggle_mode_label(&self) -> &'static str {
        match self.capture_mode {
            CaptureMode::Screen => USE_PRIVATE_MODE_LABEL,
            CaptureMode::App => SHARE_WHOLE_SCREEN_LABEL,
        }
    }

    /// Switches `capture_mode` between `Screen` and `App`, returning the new mode.
    pub fn toggle_capture_mode(&mut self) -> CaptureMode {
        self.capture_mode = match self.capture_mode {
            CaptureMode::Screen => CaptureMode::App,
            CaptureMode::App => CaptureMode::Screen,
        };
        self.capture_mode
    }

    /// Updates `private_app`, keeping any non-empty value present in `apps`.
    /// Returns `true` if the value changed.
    pub fn set_private_app(&mut self, app: impl Into<String>) -> bool {
        let next = app.into();
        if self.private_app == next {
            return false;
        }
        self.private_app = next;
        self.ensure_saved_app_listed();
        true
    }

    /// Populates `apps` from running applications, preserving `private_app` at
    /// the top if it is non-empty and not currently running.
    pub fn refresh_apps<S: AsRef<str>>(&mut self, running_apps: &[S]) {
        self.apps = app_choices(running_apps, &self.private_app);
        self.apps_loaded = true;
    }

    /// Ensures a saved non-empty `private_app` appears in `apps` so the picker
    /// never hides the current selection.
    pub fn ensure_saved_app_listed(&mut self) {
        let saved = self.private_app.trim();
        if !saved.is_empty() && !self.apps.iter().any(|app| app == saved) {
            self.apps.insert(0, saved.to_string());
        }
    }

    /// Records acceptance for all `shown_recipients`, clears pending disclosure
    /// flags, and returns the resulting [`AcceptFollowUp`] (`AppState.acceptDisclosure()`).
    pub fn accept_disclosure(&mut self) -> AcceptFollowUp {
        let wanted = self.needs_disclosure;
        let live_wanted = self.wants_live;
        self.consent.accept(&self.shown_recipients);
        self.needs_disclosure = false;
        self.wants_live = false;
        if live_wanted {
            AcceptFollowUp::EnableLive
        } else if wanted || self.has_pending_work {
            AcceptFollowUp::Connect
        } else {
            AcceptFollowUp::None
        }
    }

    /// Gate-enforcing wrapper around [`Self::accept_disclosure`]: returns `None`
    /// without mutating consent when [`Self::can_accept`] is `false`.
    pub fn try_accept(&mut self) -> Option<AcceptFollowUp> {
        if !self.can_accept() {
            return None;
        }
        Some(self.accept_disclosure())
    }
}

fn semibold_or_body(ui: &Ui, size: f32) -> FontId {
    if active_fonts_ready(ui) {
        font_semibold(size)
    } else {
        font_body(size)
    }
}

fn display_or_body(ui: &Ui, size: f32) -> FontId {
    if active_fonts_ready(ui) {
        font_display(size)
    } else {
        font_body(size)
    }
}

/// Paints the Strike Orange teardrop brand mark (`DropMark` in `Components.swift`).
pub fn paint_drop_mark(ui: &mut Ui, size: f32, p: &Palette) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    let painter = ui.painter();
    let center = rect.center();
    let r = size * 0.44;

    // Subtle Strike Orange ambient halo behind the Drop.
    painter.circle_filled(
        center,
        size * 0.50,
        Color32::from_rgba_unmultiplied(p.accent.r(), p.accent.g(), p.accent.b(), 36),
    );

    // Teardrop polygon: crisp tip pointing top-left curving smoothly into full body.
    let tip = Pos2::new(center.x - r * 0.85, center.y - r * 0.85);
    let mut pts = Vec::with_capacity(14);
    pts.push(tip);
    for i in 0..=12 {
        let angle = -0.35 + (i as f32 / 12.0) * (std::f32::consts::PI * 1.45);
        pts.push(Pos2::new(
            center.x + r * 0.85 * angle.cos(),
            center.y + r * 0.85 * angle.sin(),
        ));
    }
    painter.add(Shape::convex_polygon(
        pts,
        p.accent,
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 230)),
    ));

    // Specular highlight droplet on the upper-left curve.
    painter.circle_filled(
        Pos2::new(center.x - r * 0.12, center.y - r * 0.16),
        (size * 0.11).max(1.5),
        Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 72),
    );

    response
}

/// Renders the core `ShareConsent` disclosure block inside `ui`.
///
/// Mirrors `ShareConsent` in `ShareView.swift`:
/// - Selectable disclosure text explaining what is sent and to whom
/// - Optional semibold `"New since you last agreed: ..."` line on re-disclosure
/// - Either the Private-mode app picker + live sending summary, or the Private-mode hint
/// - Primary `"I understand"` button (disabled in Private mode until an app is chosen)
///   paired with the secondary mode-switch link button
pub fn show_share_consent(ui: &mut Ui, state: &mut ShareConsentState) -> Vec<ShareViewAction> {
    let mut actions = Vec::new();
    let p = palette::for_dark(ui.visuals().dark_mode);

    if !state.apps_loaded {
        state.apps_loaded = true;
        state.ensure_saved_app_listed();
        actions.push(ShareViewAction::RequestAppChoices);
    }

    let disclosure_text = state.disclosure_text();
    let new_line = state.disclosure_new_line();
    let disclosure_gap = if new_line.is_none() {
        DISCLOSURE_GAP_NO_NEW_LINE
    } else {
        DISCLOSURE_GAP_WITH_NEW_LINE
    };

    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 0.0;

        ui.add(
            egui::Label::new(
                RichText::new(disclosure_text)
                    .font(font_body(13.5))
                    .color(p.text),
            )
            .wrap()
            .selectable(true),
        );
        ui.add_space(disclosure_gap);

        if let Some(new_text) = new_line {
            ui.add(
                egui::Label::new(
                    RichText::new(new_text)
                        .font(semibold_or_body(ui, 12.5))
                        .strong()
                        .color(p.text),
                )
                .wrap()
                .selectable(true),
            );
            ui.add_space(DISCLOSURE_GAP_NO_NEW_LINE);
        }

        if state.capture_mode == CaptureMode::App {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.label(
                    RichText::new(APP_TO_SHARE_LABEL)
                        .font(font_body(12.5))
                        .color(p.text_secondary),
                );

                let selected_label = state.shared_app().unwrap_or(PICK_AN_APP_LABEL).to_string();
                let choices = state.apps.clone();
                let mut picked = state.private_app.clone();

                let combo_resp = egui::ComboBox::from_id_salt("ff-share-private-app")
                    .width(APP_PICKER_WIDTH)
                    .selected_text(selected_label)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut picked, String::new(), PICK_AN_APP_LABEL);
                        for app in &choices {
                            ui.selectable_value(&mut picked, app.clone(), app);
                        }
                    });
                combo_resp
                    .response
                    .on_hover_text(APP_PICKER_ACCESSIBILITY_LABEL);

                if state.set_private_app(picked) {
                    actions.push(ShareViewAction::PrivateAppChanged(
                        state.shared_app().map(str::to_owned),
                    ));
                }
            });
            ui.add_space(6.0);

            ui.add(
                egui::Label::new(
                    RichText::new(state.sending_text())
                        .font(font_body(12.5))
                        .color(p.text_secondary),
                )
                .wrap(),
            );
            ui.add_space(12.0);
        } else {
            ui.add(
                egui::Label::new(
                    RichText::new(state.private_mode_hint())
                        .font(font_body(12.5))
                        .color(p.text_secondary),
                )
                .wrap(),
            );
            ui.add_space(12.0);
        }

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;

            let accept_enabled = state.can_accept();
            let primary_fill = if accept_enabled { p.accent } else { p.control };
            let primary_ink = if accept_enabled {
                p.accent_ink
            } else {
                p.weak_text
            };
            let primary_btn = egui::Button::new(
                RichText::new(ACCEPT_BUTTON_LABEL)
                    .font(semibold_or_body(ui, 12.5))
                    .color(primary_ink),
            )
            .fill(primary_fill)
            .stroke(Stroke::NONE)
            .corner_radius(CornerRadius::same(7))
            .min_size(Vec2::new(0.0, ACTION_BUTTON_HEIGHT));

            let accept_resp = ui.add_enabled(accept_enabled, primary_btn);
            if accept_resp.clicked()
                && let Some(follow_up) = state.try_accept()
            {
                actions.push(ShareViewAction::Accepted {
                    accepted_recipients: state.shown_recipients.clone(),
                    capture_mode: state.capture_mode,
                    shared_app: state.shared_app().map(str::to_owned),
                    follow_up,
                });
            }

            let link_btn = egui::Button::new(
                RichText::new(state.toggle_mode_label())
                    .font(font_body(12.5))
                    .color(p.text_secondary),
            )
            .fill(Color32::TRANSPARENT)
            .stroke(Stroke::NONE)
            .min_size(Vec2::new(0.0, ACTION_BUTTON_HEIGHT));

            if ui.add(link_btn).clicked() {
                let next_mode = state.toggle_capture_mode();
                actions.push(ShareViewAction::CaptureModeChanged(next_mode));
            }
        });
    });

    actions
}

/// Renders the standalone `DisclosureView` surface (`480 × 250`, `28` pt padding,
/// Drop mark + title header, and embedded [`show_share_consent`]) inside `ui`.
pub fn show_disclosure_view(ui: &mut Ui, state: &mut ShareConsentState) -> Vec<ShareViewAction> {
    let p = palette::for_dark(ui.visuals().dark_mode);
    let mut actions = Vec::new();

    egui::Frame::new()
        .fill(p.surface)
        .stroke(Stroke::new(1.0, p.border))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::same(DISCLOSURE_WINDOW_PADDING))
        .show(ui, |ui| {
            let inner_w =
                (DISCLOSURE_WINDOW_WIDTH - f32::from(DISCLOSURE_WINDOW_PADDING) * 2.0).max(200.0);
            let inner_h =
                (DISCLOSURE_WINDOW_HEIGHT - f32::from(DISCLOSURE_WINDOW_PADDING) * 2.0).max(120.0);
            ui.set_min_size(Vec2::new(inner_w, inner_h));
            ui.set_max_width(inner_w);

            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 0.0;

                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    paint_drop_mark(ui, DROP_MARK_SIZE, p);
                    ui.label(
                        RichText::new(&state.title)
                            .font(display_or_body(ui, 18.0))
                            .strong()
                            .color(p.text),
                    );
                });
                ui.add_space(DISCLOSURE_HEADER_GAP);

                actions.extend(show_share_consent(ui, state));
            });
        });

    actions
}

/// Renders the standalone pre-connection `DisclosureView` centered in a foreground
/// `egui::Area` over `ctx`.
pub fn show_disclosure_window(
    ctx: &egui::Context,
    state: &mut ShareConsentState,
) -> Vec<ShareViewAction> {
    let mut actions = Vec::new();
    egui::Area::new(Id::new("ff-share-disclosure-window"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .order(Order::Foreground)
        .interactable(true)
        .show(ctx, |ui| {
            actions.extend(show_disclosure_view(ui, state));
        });
    actions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::apply_studio_visuals;
    use egui::Rect;

    #[test]
    fn first_run_disclosure_has_no_new_line_and_standard_padding() {
        let state = ShareConsentState::new(["OpenAI"]);
        assert!(state.disclosure_text().contains("OpenAI"));
        assert_eq!(state.disclosure_new_line(), None);
        assert_eq!(
            state.disclosure_bottom_padding(),
            DISCLOSURE_GAP_NO_NEW_LINE
        );
        assert!(!state.is_covered());
        assert!(state.can_accept());
        assert_eq!(state.toggle_mode_label(), USE_PRIVATE_MODE_LABEL);
    }

    #[test]
    fn adding_new_provider_after_acceptance_shows_new_recipients_line() {
        let mut state = ShareConsentState::new(["OpenAI", "Anthropic"])
            .with_consent(Consent::with_accepted(["OpenAI"]));
        assert_eq!(
            state.disclosure_new_line().as_deref(),
            Some("New since you last agreed: Anthropic.")
        );
        assert_eq!(
            state.disclosure_bottom_padding(),
            DISCLOSURE_GAP_WITH_NEW_LINE
        );
        assert!(!state.is_covered());

        let follow_up = state.try_accept();
        assert_eq!(follow_up, Some(AcceptFollowUp::None));
        assert!(state.is_covered());
        assert_eq!(state.disclosure_new_line(), None);
        assert_eq!(
            state.disclosure_bottom_padding(),
            DISCLOSURE_GAP_NO_NEW_LINE
        );
    }

    #[test]
    fn private_mode_gates_accept_until_an_app_is_picked() {
        let mut state = ShareConsentState::new(["OpenAI"]);
        assert_eq!(state.toggle_capture_mode(), CaptureMode::App);
        assert_eq!(state.toggle_mode_label(), SHARE_WHOLE_SCREEN_LABEL);
        assert!(!state.can_accept());
        assert_eq!(state.try_accept(), None);
        assert!(state.consent.accepted().is_none());

        // Whitespace-only app name must still be treated as unpicked.
        state.set_private_app("   ");
        assert_eq!(state.shared_app(), None);
        assert!(!state.can_accept());
        assert_eq!(state.try_accept(), None);

        // Selecting a real app unlocks acceptance and updates sending text.
        assert!(state.set_private_app("Firefox"));
        assert_eq!(state.shared_app(), Some("Firefox"));
        assert!(state.apps.contains(&"Firefox".to_string()));
        assert!(state.sending_text().contains("Firefox"));
        assert!(state.can_accept());

        assert_eq!(state.try_accept(), Some(AcceptFollowUp::None));
        assert!(state.is_covered());
    }

    #[test]
    fn accept_disclosure_follow_up_matches_app_state_priority() {
        // Live waiting takes priority over everything else.
        let mut live_state = ShareConsentState::new(["Google"]);
        live_state.wants_live = true;
        live_state.needs_disclosure = true;
        live_state.has_pending_work = true;
        assert_eq!(live_state.accept_disclosure(), AcceptFollowUp::EnableLive);
        assert!(!live_state.wants_live);
        assert!(!live_state.needs_disclosure);
        assert!(live_state.is_covered());

        // Pending connection request triggers Connect.
        let mut connect_state = ShareConsentState::new(["OpenAI"]);
        connect_state.needs_disclosure = true;
        assert_eq!(connect_state.accept_disclosure(), AcceptFollowUp::Connect);
        assert!(!connect_state.needs_disclosure);

        // Pending prompt / running demo triggers Connect even if needs_disclosure is false.
        let mut pending_state = ShareConsentState::new(["OpenAI"]);
        pending_state.has_pending_work = true;
        assert_eq!(pending_state.accept_disclosure(), AcceptFollowUp::Connect);

        // Local-only setup still records acceptance when clicked.
        let mut local_state = ShareConsentState::default();
        assert!(!local_state.is_covered());
        assert_eq!(local_state.accept_disclosure(), AcceptFollowUp::None);
        assert!(local_state.is_covered());
    }

    #[test]
    fn app_choices_sorts_case_insensitively_dedups_and_keeps_saved_app_first() {
        let running = ["zed", "Chrome", "chrome", "  ", "Alacritty", "Chrome"];
        let choices = app_choices(&running, "Obsidian");
        assert_eq!(
            choices,
            vec!["Obsidian", "Alacritty", "Chrome", "chrome", "zed"]
        );

        // Already-running saved app is not duplicated at index 0.
        let already_present = app_choices(&["Firefox", "Code"], "Firefox");
        assert_eq!(already_present, vec!["Code", "Firefox"]);

        // Own app exclusion filters case-insensitively.
        let filtered =
            filter_shareable_apps(&["SkyStrike", "Notepad", "skystrike"], Some("SkyStrike"));
        assert_eq!(filtered, vec!["Notepad"]);
    }

    #[test]
    fn sending_text_respects_active_recipients_voice_local_and_voice_only() {
        let mut state = ShareConsentState::new(["OpenAI", "Google"])
            .with_active_recipients(["OpenAI"])
            .with_capture_mode(CaptureMode::App)
            .with_private_app("VS Code");
        state.active = true;
        state.voice_local = true;

        let line = state.sending_text();
        assert!(line.contains("VS Code"));
        assert!(line.contains("OpenAI"));
        assert!(!line.contains("Google"));
        assert!(line.contains("voice stays"));

        state.voice_local = false;
        state.voice_only = true;
        let voice_only_line = state.sending_text();
        assert!(voice_only_line.contains("sending your voice to OpenAI"));
    }

    #[test]
    fn headless_render_share_consent_and_disclosure_views_in_dark_and_light() {
        for install_fonts in [false, true] {
            let ctx = egui::Context::default();
            if install_fonts {
                apply_studio_visuals(&ctx);
            }

            for dark in [true, false] {
                ctx.set_theme(if dark {
                    egui::Theme::Dark
                } else {
                    egui::Theme::Light
                });

                let mut state = ShareConsentState::new(["OpenAI", "Anthropic"])
                    .with_consent(Consent::with_accepted(["OpenAI"]));
                state.apps = app_choices(&["Firefox", "Terminal"], "");

                let input = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(640.0, 400.0))),
                    ..Default::default()
                };

                // First frame emits RequestAppChoices once.
                let mut first_actions = Vec::new();
                let mut out = ctx.run_ui(input.clone(), |ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        first_actions = show_disclosure_view(ui, &mut state);
                    });
                });
                out.textures_delta.clear();
                assert_eq!(first_actions, vec![ShareViewAction::RequestAppChoices]);
                assert!(state.apps_loaded);
                assert!(!was_accepted(&first_actions));

                // Second frame in Private mode does not re-emit RequestAppChoices.
                state.capture_mode = CaptureMode::App;
                state.refresh_apps(&["Firefox", "Terminal"]);
                let mut second_actions = Vec::new();
                let mut out = ctx.run_ui(input.clone(), |ui| {
                    second_actions = show_disclosure_window(ui.ctx(), &mut state);
                });
                out.textures_delta.clear();
                assert!(second_actions.is_empty());
            }
        }
    }

    #[test]
    fn was_accepted_detects_accepted_action() {
        let actions = vec![
            ShareViewAction::CaptureModeChanged(CaptureMode::App),
            ShareViewAction::PrivateAppChanged(Some("Browser".to_string())),
            ShareViewAction::Accepted {
                accepted_recipients: vec!["OpenAI".to_string()],
                capture_mode: CaptureMode::App,
                shared_app: Some("Browser".to_string()),
                follow_up: AcceptFollowUp::Connect,
            },
        ];
        assert!(was_accepted(&actions));
        assert!(!was_accepted(&actions[..2]));
    }
}
