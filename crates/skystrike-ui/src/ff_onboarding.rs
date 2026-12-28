//! Pure-Rust `egui` rewrite of Freefall's minimal 1-screen instant onboarding,
//! safe-preview card, and gated multi-step onboarding flow.
//!
//! Ported from `FreefallApp/OnboardingView.swift` and `FreefallApp/OnboardingStyle.swift`
//! (with the pure state-machine gates from `FreefallCore/Onboarding.swift` and sky-band
//! visual art from `FreefallApp/OnboardingArt.swift`).
//!
//! # Safety & Privacy Gates
//! - Nothing is captured or sent before the disclosure is accepted for every company
//!   that would receive data.
//! - `Skip` never bypasses a gate (`Share` or `Permissions`).
//! - The safe-preview practice stage runs completely offline inside the card: no model,
//!   no capture, no synthetic OS events.
//! - The optional first-look dry run (`"scroll down"`) is allowed before consent only
//!   when auto-starting a local loopback brain with the scripted `Demo` provider and no
//!   session is already open.
//! - Every foreground/background text pair in [`ObPalette`] meets WCAG 2.1 AA (`>= 4.5:1`)
//!   in both light and dark modes, verified by [`verify_wcag_aa`] and unit tests.

use std::collections::BTreeSet;

use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Id, Key, Layout, Margin, Mesh, Pos2, Rect,
    Response, RichText, Sense, Stroke, StrokeKind, Ui, Vec2,
};
use serde::{Deserialize, Serialize};

/// Canonical window size of Freefall's onboarding sheet (`720 x 700`).
pub const ONBOARDING_WINDOW_SIZE: Vec2 = Vec2::new(720.0, 700.0);

/// Height of the interactive safe-preview practice stage in logical points.
pub const PRACTICE_STAGE_HEIGHT: f32 = 168.0;

/// Built-in zero-key dry-run command text.
pub const INSTANT_DEMO_TEXT: &str = "scroll down";

/// Scripted local provider used for a pre-consent first look: no key, no network.
pub const FIRST_LOOK_PROVIDER: &str = "Demo";

/// Speech fallback disclosure shown beneath the first-run disclosure card.
pub const ON_DEVICE_SPEECH_NOTE: &str = "If your speech setting cannot turn a push to talk into text, on-device speech recognition handles it locally. Nothing is sent for that.";

/// Hint displayed next to the Private mode toggle when whole-screen sharing is active.
pub const PRIVATE_MODE_HINT: &str = "Private mode sends only the windows of one app you pick.";

/// Explanation under the scripted Demo option.
pub const DEMO_LINE: &str = "Demo runs locally and never acts. It shows a plan and where it would act. Pick a real model to get work done.";

/// Accessibility hint for the pre-consent first-look dry run.
pub const FIRST_LOOK_HINT: &str = "A dry run with no model, no key and no permission: SkyStrike turns the words into a scroll and shows it. Nothing moves, nothing is captured and nothing leaves your device.";

/// Fallback copy when no global open shortcut is registered.
pub const FALLBACK_OPEN_LINE: &str =
    "Open anytime from the system tray icon, or relaunch the app from your launcher.";

// ============================================================================
// Design System & WCAG 2.1 AA Palette (OnboardingStyle.swift)
// ============================================================================

/// Light/dark 24-bit sRGB hex color pair (`0xRRGGBB`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ObColorPair {
    pub light: u32,
    pub dark: u32,
}

impl ObColorPair {
    pub const fn new(light: u32, dark: u32) -> Self {
        Self { light, dark }
    }

    pub const fn hex(self, dark: bool) -> u32 {
        if dark { self.dark } else { self.light }
    }

    pub const fn color(self, dark: bool) -> Color32 {
        hex_to_color32(self.hex(dark))
    }
}

/// Converts a `0xRRGGBB` hex literal into an opaque `egui::Color32`.
pub const fn hex_to_color32(hex: u32) -> Color32 {
    Color32::from_rgb(
        ((hex >> 16) & 0xFF) as u8,
        ((hex >> 8) & 0xFF) as u8,
        (hex & 0xFF) as u8,
    )
}

/// Exact Freefall onboarding palette tokens (`OnboardingStyle.swift` `enum OB`).
pub struct ObPalette;

impl ObPalette {
    // Text and surfaces
    pub const INK_HEX: ObColorPair = ObColorPair::new(0x15171C, 0xF3F4F7);
    pub const INK2_HEX: ObColorPair = ObColorPair::new(0x50555F, 0xB4B9C4);
    pub const SURFACE_HEX: ObColorPair = ObColorPair::new(0xFFFFFF, 0x17191F);
    pub const CARD_HEX: ObColorPair = ObColorPair::new(0xF6F7F9, 0x22252D);
    pub const CARD_ON_HEX: ObColorPair = ObColorPair::new(0xFFF3EE, 0x3A2620);
    /// Primary buttons and selected borders. White text on this passes AA in both modes.
    pub const ACTION_HEX: ObColorPair = ObColorPair::new(0xC93C12, 0xC93C12);
    pub const ACTION_TEXT_HEX: ObColorPair = ObColorPair::new(0xFFFFFF, 0xFFFFFF);
    /// Accent text (links, `"Selected"` tag) on surface and card.
    pub const ACCENT_TEXT_HEX: ObColorPair = ObColorPair::new(0xB33A10, 0xFF9A78);
    /// Granted / success indicator.
    pub const OK_HEX: ObColorPair = ObColorPair::new(0x137A50, 0x4FD39A);
    pub const LINE_HEX: ObColorPair = ObColorPair::new(0xD5D8DE, 0x3A3E48);
    /// Hero text drawn over the sky gradient band.
    pub const HERO_INK_HEX: ObColorPair = ObColorPair::new(0x15171C, 0xFFFFFF);

    /// Sky band stops: day in light mode, dusk in dark mode.
    pub const SKY_LIGHT: [u32; 4] = [0xA9C6F2, 0xD3DCEF, 0xF8D9C2, 0xF6BE9E];
    pub const SKY_DARK: [u32; 4] = [0x121A33, 0x1E2747, 0x3B2E4A, 0x5A3542];

    /// All 12 foreground/background text pairs checked by WCAG 2.1 AA (`>= 4.5:1`).
    pub const TEXT_PAIRS: &'static [(&'static str, ObColorPair, ObColorPair)] = &[
        ("ink on surface", Self::INK_HEX, Self::SURFACE_HEX),
        ("ink2 on surface", Self::INK2_HEX, Self::SURFACE_HEX),
        ("ink on card", Self::INK_HEX, Self::CARD_HEX),
        ("ink2 on card", Self::INK2_HEX, Self::CARD_HEX),
        ("ink on selected card", Self::INK_HEX, Self::CARD_ON_HEX),
        ("ink2 on selected card", Self::INK2_HEX, Self::CARD_ON_HEX),
        (
            "accent on surface",
            Self::ACCENT_TEXT_HEX,
            Self::SURFACE_HEX,
        ),
        ("accent on card", Self::ACCENT_TEXT_HEX, Self::CARD_HEX),
        (
            "accent on selected card",
            Self::ACCENT_TEXT_HEX,
            Self::CARD_ON_HEX,
        ),
        ("ok on card", Self::OK_HEX, Self::CARD_HEX),
        ("ok on surface", Self::OK_HEX, Self::SURFACE_HEX),
        ("button text", Self::ACTION_TEXT_HEX, Self::ACTION_HEX),
    ];

    /// Resolves all onboarding colors for the requested color scheme.
    pub const fn resolve(dark: bool) -> ObColors {
        let sky_hex = if dark {
            Self::SKY_DARK
        } else {
            Self::SKY_LIGHT
        };
        ObColors {
            dark,
            ink: Self::INK_HEX.color(dark),
            ink2: Self::INK2_HEX.color(dark),
            surface: Self::SURFACE_HEX.color(dark),
            card: Self::CARD_HEX.color(dark),
            card_on: Self::CARD_ON_HEX.color(dark),
            action: Self::ACTION_HEX.color(dark),
            action_text: Self::ACTION_TEXT_HEX.color(dark),
            accent_text: Self::ACCENT_TEXT_HEX.color(dark),
            ok: Self::OK_HEX.color(dark),
            line: Self::LINE_HEX.color(dark),
            hero_ink: Self::HERO_INK_HEX.color(dark),
            sky: [
                hex_to_color32(sky_hex[0]),
                hex_to_color32(sky_hex[1]),
                hex_to_color32(sky_hex[2]),
                hex_to_color32(sky_hex[3]),
            ],
        }
    }
}

/// Resolved concrete `Color32` tokens for the active light/dark theme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObColors {
    pub dark: bool,
    pub ink: Color32,
    pub ink2: Color32,
    pub surface: Color32,
    pub card: Color32,
    pub card_on: Color32,
    pub action: Color32,
    pub action_text: Color32,
    pub accent_text: Color32,
    pub ok: Color32,
    pub line: Color32,
    pub hero_ink: Color32,
    pub sky: [Color32; 4],
}

/// Relative sRGB luminance per WCAG 2.1 (`OnboardingStyle.swift` `OB.luminance`).
pub fn wcag_luminance(hex: u32) -> f64 {
    fn channel(v: u32) -> f64 {
        let c = f64::from(v) / 255.0;
        if c <= 0.03928 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    }
    0.2126 * channel((hex >> 16) & 0xFF)
        + 0.7152 * channel((hex >> 8) & 0xFF)
        + 0.0722 * channel(hex & 0xFF)
}

/// WCAG 2.1 contrast ratio between two `0xRRGGBB` sRGB colors (`1.0..=21.0`).
pub fn wcag_contrast(a: u32, b: u32) -> f64 {
    let la = wcag_luminance(a);
    let lb = wcag_luminance(b);
    (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
}

/// Verifies every onboarding text pair and sky-band hero pair meets WCAG 2.1 AA (`>= 4.5:1`).
pub fn verify_wcag_aa() -> Result<(), Vec<String>> {
    let mut failures = Vec::new();
    for &(name, fg, bg) in ObPalette::TEXT_PAIRS {
        for dark in [false, true] {
            let ratio = wcag_contrast(fg.hex(dark), bg.hex(dark));
            if ratio < 4.5 {
                failures.push(format!(
                    "{} ({}): contrast {:.2} < 4.50",
                    name,
                    if dark { "dark" } else { "light" },
                    ratio
                ));
            }
        }
    }
    for (idx, &stop) in ObPalette::SKY_LIGHT.iter().enumerate() {
        let ratio = wcag_contrast(ObPalette::HERO_INK_HEX.light, stop);
        if ratio < 4.5 {
            failures.push(format!(
                "hero_ink on sky_light[{idx}]: contrast {ratio:.2} < 4.50"
            ));
        }
    }
    for (idx, &stop) in ObPalette::SKY_DARK.iter().enumerate() {
        let ratio = wcag_contrast(ObPalette::HERO_INK_HEX.dark, stop);
        if ratio < 4.5 {
            failures.push(format!(
                "hero_ink on sky_dark[{idx}]: contrast {ratio:.2} < 4.50"
            ));
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures)
    }
}

// ============================================================================
// Accessibility Audit Log (OBAccessibilityLog)
// ============================================================================

/// One recorded semantic label or interactive control emitted during rendering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccessibilityEntry {
    pub label: String,
    pub hint: Option<String>,
    pub value: Option<String>,
    pub is_control: bool,
}

/// Captures accessibility metadata during rendering so tests can verify every
/// control carries a non-empty label and hint (`OBAccessibilityLog`).
#[derive(Debug, Clone, Default)]
pub struct AccessibilityLog {
    pub recording: bool,
    pub entries: Vec<AccessibilityEntry>,
}

impl AccessibilityLog {
    pub fn recording() -> Self {
        Self {
            recording: true,
            entries: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn record_control(
        &mut self,
        label: impl Into<String>,
        hint: impl Into<String>,
        value: Option<String>,
    ) {
        if self.recording {
            self.entries.push(AccessibilityEntry {
                label: label.into(),
                hint: Some(hint.into()),
                value,
                is_control: true,
            });
        }
    }

    pub fn record_label(&mut self, label: impl Into<String>) {
        if self.recording {
            self.entries.push(AccessibilityEntry {
                label: label.into(),
                hint: None,
                value: None,
                is_control: false,
            });
        }
    }
}

// ============================================================================
// Pure Onboarding State Machine & Gates (Onboarding.swift + OnboardingView.swift)
// ============================================================================

/// The three top-bar step pills.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnboardingTab {
    Agent = 0,
    Permissions = 1,
    Voice = 2,
}

impl OnboardingTab {
    pub const ALL: &'static [Self] = &[Self::Agent, Self::Permissions, Self::Voice];

    pub const fn number(self) -> usize {
        self as usize + 1
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Agent => "Agent",
            Self::Permissions => "Permissions",
            Self::Voice => "Voice",
        }
    }
}

/// Ordered pages of the onboarding flow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnboardingStep {
    Agent = 0,
    Share = 1,
    Permissions = 2,
    Voice = 3,
    Practice = 4,
}

impl OnboardingStep {
    pub const ALL: &'static [Self] = &[
        Self::Agent,
        Self::Share,
        Self::Permissions,
        Self::Voice,
        Self::Practice,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Agent => "Agent",
            Self::Share => "What is sent",
            Self::Permissions => "Permissions",
            Self::Voice => "Voice",
            Self::Practice => "Practice",
        }
    }

    pub const fn tab(self) -> Option<OnboardingTab> {
        match self {
            Self::Agent | Self::Share => Some(OnboardingTab::Agent),
            Self::Permissions => Some(OnboardingTab::Permissions),
            Self::Voice => Some(OnboardingTab::Voice),
            Self::Practice => None,
        }
    }

    /// Stable persistence key for resuming first-run onboarding after relaunch.
    pub const fn key(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::Share => "share",
            Self::Permissions => "permissions",
            Self::Voice => "voice",
            Self::Practice => "practice",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|step| step.key() == key)
    }

    /// `Skip` never moves past a gate.
    pub const fn is_gate(self) -> bool {
        matches!(self, Self::Share | Self::Permissions)
    }

    /// Height of the decorative sky hero band for each page.
    pub const fn hero_height(self) -> f32 {
        match self {
            Self::Agent | Self::Voice => 0.0,
            Self::Share => 160.0,
            Self::Permissions => 132.0,
            Self::Practice => PRACTICE_STAGE_HEIGHT,
        }
    }

    pub const fn next_step(self) -> Option<Self> {
        match self {
            Self::Agent => Some(Self::Share),
            Self::Share => Some(Self::Permissions),
            Self::Permissions => Some(Self::Voice),
            Self::Voice => Some(Self::Practice),
            Self::Practice => None,
        }
    }

    pub const fn prev_step(self) -> Option<Self> {
        match self {
            Self::Agent => None,
            Self::Share => Some(Self::Agent),
            Self::Permissions => Some(Self::Share),
            Self::Voice => Some(Self::Permissions),
            Self::Practice => Some(Self::Voice),
        }
    }
}

/// Live external facts evaluated on every navigation move.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OnboardingFacts {
    /// Accepted consent covers every recipient that would receive data now.
    pub consent_covered: bool,
    /// Every needed permission is currently granted.
    pub permissions_granted: bool,
}

impl OnboardingFacts {
    pub const fn new(consent_covered: bool, permissions_granted: bool) -> Self {
        Self {
            consent_covered,
            permissions_granted,
        }
    }
}

/// Pure, gate-enforcing onboarding state machine (`FreefallCore/Onboarding.swift`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnboardingFlow {
    step: OnboardingStep,
    seen: BTreeSet<OnboardingStep>,
    finished: bool,
}

impl Default for OnboardingFlow {
    fn default() -> Self {
        Self::new(OnboardingStep::Agent)
    }
}

impl OnboardingFlow {
    pub const TAB_COUNT: usize = OnboardingTab::ALL.len();

    pub fn new(step: OnboardingStep) -> Self {
        let mut seen = BTreeSet::new();
        seen.insert(step);
        Self {
            step,
            seen,
            finished: false,
        }
    }

    pub const fn step(&self) -> OnboardingStep {
        self.step
    }

    pub fn seen(&self) -> &BTreeSet<OnboardingStep> {
        &self.seen
    }

    pub const fn finished(&self) -> bool {
        self.finished
    }

    /// `"Step 2 of 3"`, or `"Practice, optional"` after the three steps.
    pub fn position(&self) -> String {
        match self.step.tab() {
            Some(tab) => format!("Step {} of {}", tab.number(), Self::TAB_COUNT),
            None => "Practice, optional".to_owned(),
        }
    }

    /// Accessibility progress label matching `OnboardingView.progressLabel`.
    pub fn progress_label(&self) -> String {
        match self.step.tab() {
            Some(tab) => {
                let suffix = if self.step == OnboardingStep::Share {
                    ", what is sent"
                } else {
                    ""
                };
                format!(
                    "Step {} of {}: {}{}",
                    tab.number(),
                    Self::TAB_COUNT,
                    tab.name(),
                    suffix
                )
            }
            None => "All three steps done. Practice, optional.".to_owned(),
        }
    }

    pub const fn can_go_back(&self) -> bool {
        !matches!(self.step, OnboardingStep::Agent) && !self.finished
    }

    /// `Skip` is offered on `Agent` (lands on `Share`) and `Voice` (lands on `Practice`).
    /// Never on a gate, and not on `Practice`.
    pub const fn can_skip(&self) -> bool {
        matches!(self.step, OnboardingStep::Agent | OnboardingStep::Voice) && !self.finished
    }

    pub fn can_continue(&self, facts: OnboardingFacts) -> bool {
        if self.finished {
            return false;
        }
        match self.step {
            OnboardingStep::Share => facts.consent_covered,
            OnboardingStep::Practice => self.can_finish(facts),
            _ => true,
        }
    }

    /// Pre-consent first look (`"scroll down"` dry run) is allowed only when the app
    /// can auto-start a local loopback brain itself and no session is currently open.
    pub fn first_look_allowed(auto_start_brain: bool, brain_url: &str, session_open: bool) -> bool {
        auto_start_brain && is_local_endpoint(brain_url) && !session_open
    }

    /// May anything be sent (frame, audio, model request)?
    /// Only after `Share` was shown and consent currently covers every recipient.
    pub fn may_send(&self, facts: OnboardingFacts) -> bool {
        facts.consent_covered
            && self.seen.contains(&OnboardingStep::Share)
            && self.step > OnboardingStep::Share
    }

    /// `Done` requires consent plus both `Share` and `Permissions` seen (or auto-passed).
    pub fn can_finish(&self, facts: OnboardingFacts) -> bool {
        facts.consent_covered
            && self.seen.contains(&OnboardingStep::Share)
            && self.seen.contains(&OnboardingStep::Permissions)
    }

    /// Every page after `Share` requires accepted consent and `Share` having been shown.
    pub fn can_enter(&self, target: OnboardingStep, facts: OnboardingFacts) -> bool {
        target <= OnboardingStep::Share
            || (facts.consent_covered && self.seen.contains(&OnboardingStep::Share))
    }

    fn go(&mut self, target: OnboardingStep) {
        self.step = target;
        self.seen.insert(target);
    }

    /// Advances forward; passes over `Permissions` automatically if already granted.
    pub fn next(&mut self, facts: OnboardingFacts) -> bool {
        if !self.can_continue(facts) {
            return false;
        }
        let Some(mut next_step) = self.step.next_step() else {
            self.finished = true;
            return true;
        };
        if !self.can_enter(next_step, facts) {
            return false;
        }
        if next_step == OnboardingStep::Permissions && facts.permissions_granted {
            self.seen.insert(OnboardingStep::Permissions);
            next_step = OnboardingStep::Voice;
        }
        self.go(next_step);
        true
    }

    pub fn back(&mut self) -> bool {
        if !self.can_go_back() {
            return false;
        }
        let Some(prev) = self.step.prev_step() else {
            return false;
        };
        self.go(prev);
        true
    }

    /// Where `Skip` lands: the next gate, otherwise `Practice`. Never skips past a gate.
    pub fn skip_target(&self, _facts: OnboardingFacts) -> Option<OnboardingStep> {
        if !self.can_skip() {
            return None;
        }
        Some(
            OnboardingStep::ALL
                .iter()
                .copied()
                .find(|&s| s > self.step && s.is_gate())
                .unwrap_or(OnboardingStep::Practice),
        )
    }

    pub fn skip(&mut self, facts: OnboardingFacts) -> bool {
        let Some(target) = self.skip_target(facts) else {
            return false;
        };
        if !self.can_enter(target, facts) {
            return false;
        }
        self.go(target);
        true
    }

    /// Walks through every page up to `step` with consent covered (previews & tests).
    pub fn walked(to: OnboardingStep) -> Self {
        let mut flow = Self::default();
        let facts = OnboardingFacts::new(true, false);
        while flow.step < to && flow.next(facts) {}
        flow
    }

    /// Resumes a first run from `saved_key` through the exact same gates.
    pub fn resume(saved_key: Option<&str>, facts: OnboardingFacts) -> Self {
        let mut flow = Self::default();
        let Some(target) = saved_key.and_then(OnboardingStep::from_key) else {
            return flow;
        };
        while flow.step < target && flow.next(facts) {}
        flow
    }
}

/// Returns `true` when `url` targets a loopback address (`localhost`, `127.0.0.0/8`, `::1`).
pub fn is_local_endpoint(url: &str) -> bool {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return false;
    }
    let after_scheme = trimmed
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(trimmed);
    let authority = after_scheme.split('/').next().unwrap_or("");
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, hp)| hp)
        .unwrap_or(authority);
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    if host.eq_ignore_ascii_case("localhost") || matches!(host, "::1" | "0:0:0:0:0:0:0:1") {
        return true;
    }
    let mut parts = host.split('.');
    parts.next() == Some("127")
        && parts.next().is_some_and(|o| o.parse::<u8>().is_ok())
        && parts.next().is_some_and(|o| o.parse::<u8>().is_ok())
        && parts.next().is_some_and(|o| o.parse::<u8>().is_ok())
        && parts.next().is_none()
}

// ============================================================================
// Permissions Model (OnboardingPermission & PermissionFocus)
// ============================================================================

/// The four permission rows in page order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnboardingPermission {
    Accessibility = 0,
    ScreenRecording = 1,
    Microphone = 2,
    InputMonitoring = 3,
}

/// Display metadata for a permission row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PermissionInfo {
    pub icon: &'static str,
    pub name: &'static str,
    pub why: &'static str,
    pub pane: &'static str,
    pub settings_hint: &'static str,
}

impl OnboardingPermission {
    pub const ALL: &'static [Self] = &[
        Self::Accessibility,
        Self::ScreenRecording,
        Self::Microphone,
        Self::InputMonitoring,
    ];

    pub const fn index(self) -> usize {
        self as usize
    }

    /// Input Monitoring is only needed when Drive or Live mode is enabled.
    pub const fn only_for_drive_and_live(self) -> bool {
        matches!(self, Self::InputMonitoring)
    }

    pub fn needed(drive_or_live: bool) -> Vec<Self> {
        Self::ALL
            .iter()
            .copied()
            .filter(|p| drive_or_live || !p.only_for_drive_and_live())
            .collect()
    }

    pub fn all_needed_granted(grants: &[bool], drive_or_live: bool) -> bool {
        Self::ALL
            .iter()
            .copied()
            .filter(|p| drive_or_live || !p.only_for_drive_and_live())
            .all(|p| grants.get(p.index()).copied().unwrap_or(false))
    }

    pub const fn info(self) -> PermissionInfo {
        match self {
            Self::Accessibility => PermissionInfo {
                icon: "ACT",
                name: "Accessibility",
                why: "Press buttons and type for you. Stops the moment you touch the mouse.",
                pane: "Privacy_Accessibility",
                settings_hint: "Opens Privacy & Security > Accessibility. Enable control there.",
            },
            Self::ScreenRecording => PermissionInfo {
                icon: "SEE",
                name: "Screen Recording",
                why: "See your screen, so it knows where to click.",
                pane: "Privacy_ScreenCapture",
                settings_hint: "Opens Privacy & Security > Screen Recording. Turn it on there.",
            },
            Self::Microphone => PermissionInfo {
                icon: "MIC",
                name: "Microphone",
                why: "Hear you while you hold the talk keys.",
                pane: "Privacy_Microphone",
                settings_hint: "Opens Privacy & Security > Microphone. Turn it on there.",
            },
            Self::InputMonitoring => PermissionInfo {
                icon: "KEY",
                name: "Input Monitoring",
                why: "Drive and Live only: notice when you touch the mouse or keyboard, so it stops at once.",
                pane: "Privacy_ListenEvent",
                settings_hint: "Opens Privacy & Security > Input Monitoring. Turn it on there.",
            },
        }
    }
}

/// Folding state of a permission row (`Onboarding.swift` `PermissionFocus`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermissionFocus {
    Done,
    Current,
    Waiting,
}

impl PermissionFocus {
    /// Computes focus for each permission row: granted ones fold to `Done`, the first
    /// missing required one is `Current`, and the rest are `Waiting`.
    pub fn rows(granted: &[bool], optional: &[usize]) -> Vec<Self> {
        let mut first_required = None;
        let mut first_any = None;
        for (i, &is_granted) in granted.iter().enumerate() {
            if !is_granted {
                first_any.get_or_insert(i);
                if !optional.contains(&i) {
                    first_required = Some(i);
                    break;
                }
            }
        }
        let first = first_required.or(first_any);
        granted
            .iter()
            .enumerate()
            .map(|(i, &is_granted)| {
                if is_granted {
                    Self::Done
                } else if Some(i) == first {
                    Self::Current
                } else {
                    Self::Waiting
                }
            })
            .collect()
    }
}

// ============================================================================
// Onboarding View State, Safe-Preview Practice Stage & Actions
// ============================================================================

/// Screen-sharing scope selected on the disclosure / instant onboarding card.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureMode {
    #[default]
    Screen,
    App,
}

/// Companion execution mode selectable in onboarding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputMode {
    #[default]
    Background,
    Guide,
}

/// OS microphone authorization status.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MicPermissionStatus {
    #[default]
    NotDetermined,
    Authorized,
    Denied,
    Restricted,
}

/// Status of an optional live dry-run on the user's own screen.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum DemoRunState {
    #[default]
    Idle,
    Running {
        note: Option<String>,
    },
    Done {
        steps: usize,
        instant: bool,
    },
    Failed(String),
}

/// Layout mode: Freefall's minimal 1-screen instant onboarding & safe-preview card,
/// or the full 3-step guided onboarding flow (`OnboardingView.swift`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnboardingLayoutMode {
    #[default]
    InstantCard,
    GuidedSteps,
}

/// Scripted offline safe-preview run (`GuidePhase` in `OnboardingView.swift`).
///
/// No model, no screen capture, and no OS input events are posted.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum GuidePhase {
    #[default]
    Idle = 0,
    Asked = 1,
    ClickField = 2,
    Typing = 3,
    PressSearch = 4,
    Done = 5,
}

impl GuidePhase {
    pub const SCRIPT: &'static [Self] = &[
        Self::Asked,
        Self::ClickField,
        Self::Typing,
        Self::PressSearch,
        Self::Done,
    ];

    pub const fn running(self) -> bool {
        !matches!(self, Self::Idle | Self::Done)
    }

    pub const fn caption(self) -> &'static str {
        match self {
            Self::Idle => "Watch it search a practice app.",
            Self::Asked => "You said: search the directory for Jev.",
            Self::ClickField => "Clicking the search field",
            Self::Typing => "Typing Jev",
            Self::PressSearch => "Pressing Search",
            Self::Done => "Done. Your pointer never moved.",
        }
    }

    pub const fn query(self) -> &'static str {
        if (self as u8) >= (Self::Typing as u8) {
            "Jev"
        } else {
            ""
        }
    }

    pub const fn result_text(self) -> &'static str {
        if matches!(self, Self::Done) {
            "Results for Jev: Jev Lindqvist"
        } else {
            "No search yet"
        }
    }

    pub const fn next_phase(self) -> Option<Self> {
        match self {
            Self::Idle => Some(Self::Asked),
            Self::Asked => Some(Self::ClickField),
            Self::ClickField => Some(Self::Typing),
            Self::Typing => Some(Self::PressSearch),
            Self::PressSearch => Some(Self::Done),
            Self::Done => None,
        }
    }

    pub const fn step_duration_secs(reduce_motion: bool) -> f64 {
        if reduce_motion { 0.7 } else { 1.1 }
    }
}

/// Coordinate geometry of the `720 x 168` practice stage (`OnboardingArt.swift`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PracticeStageGeometry;

impl PracticeStageGeometry {
    pub const STAGE_WIDTH: f32 = 720.0;
    pub const STAGE_HEIGHT: f32 = PRACTICE_STAGE_HEIGHT;
    pub const CARD_MIN: Vec2 = Vec2::new(150.0, 22.0);
    pub const CARD_SIZE: Vec2 = Vec2::new(380.0, 126.0);
    pub const FIELD_TARGET: Vec2 =
        Vec2::new(150.0 + 16.0 + 150.0, 22.0 + 14.0 + 17.0 + 10.0 + 14.0);
    pub const SEARCH_TARGET: Vec2 = Vec2::new(
        150.0 + 16.0 + 230.0 + 8.0 + 66.0,
        22.0 + 14.0 + 17.0 + 10.0 + 20.0,
    );
    pub const REST_TARGET: Vec2 = Vec2::new(610.0, 116.0);

    pub const fn drop_target(phase: GuidePhase) -> Vec2 {
        match phase {
            GuidePhase::Idle | GuidePhase::Asked => Self::REST_TARGET,
            GuidePhase::ClickField | GuidePhase::Typing => Self::FIELD_TARGET,
            GuidePhase::PressSearch | GuidePhase::Done => Self::SEARCH_TARGET,
        }
    }
}

/// Title and subtitle copy pair for an onboarding step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OnboardingCopy {
    pub title: &'static str,
    pub subtitle: &'static str,
}

/// Selectable agent choice displayed on the Agent step or quick-pick section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentOption {
    pub id: String,
    pub icon: String,
    pub title: String,
    pub line: String,
    pub footnote: Option<String>,
    pub enabled: bool,
}

/// Download/install state of an on-device speech model.
#[derive(Debug, Clone, PartialEq)]
pub enum SpeechInstallStatus {
    Available,
    Downloading(f32),
    Ready,
    Failed(String),
}

/// Selectable local speech-to-text model row on the Voice step.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechModelOption {
    pub id: String,
    pub name: String,
    pub size_label: String,
    pub note: String,
    pub is_default: bool,
    pub status: SpeechInstallStatus,
}

/// Typed side-effect events emitted by onboarding widgets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OnboardingAction {
    StepChanged(OnboardingStep),
    LayoutModeChanged(OnboardingLayoutMode),
    AcceptDisclosure,
    OpenPermissionSettings {
        permission: OnboardingPermission,
        pane: &'static str,
    },
    RequestMicrophonePermission,
    StartPracticeGuide,
    RunDryRun {
        instant: bool,
    },
    RunInstantFirstLook,
    SetCaptureMode(CaptureMode),
    SetPrivateApp(String),
    SetInputMode(InputMode),
    SetLaunchAtLogin(bool),
    SetMemoryEnabled(bool),
    SetAgentChoice(String),
    SetSpeechModel(String),
    Completed,
}

/// Complete UI state backing both [`show_instant_onboarding_card`] and [`show_onboarding_view`].
#[derive(Debug, Clone)]
pub struct OnboardingState {
    pub layout_mode: OnboardingLayoutMode,
    pub flow: OnboardingFlow,
    pub disclosure_accepted: bool,
    pub disclosure_text: String,
    pub disclosure_new_line: Option<String>,
    pub shown_recipients: Vec<String>,
    pub capture_mode: CaptureMode,
    pub private_app: String,
    pub app_choices: Vec<String>,
    pub sending_text: String,

    // Permissions (Accessibility, Screen Recording, Microphone, Input Monitoring)
    pub grants: [bool; 4],
    pub mic_status: MicPermissionStatus,
    pub mic_requesting: bool,
    pub drive_or_live: bool,

    // Agent & Voice options
    pub selected_agent: String,
    pub has_api_key: bool,
    pub agent_options: Vec<AgentOption>,
    pub talk_shortcut_display: String,
    pub selected_speech_model: String,
    pub speech_models: Vec<SpeechModelOption>,

    // Practice & Safety
    pub guide: GuidePhase,
    pub guide_elapsed_secs: f64,
    pub demo: DemoRunState,
    pub first_look_state: DemoRunState,
    pub auto_start_brain: bool,
    pub brain_url: String,
    pub session_open: bool,
    pub mode: InputMode,
    pub confirm_risky: bool,
    pub launch_at_login: bool,
    pub launch_note: Option<String>,
    pub memory_enabled: bool,
    pub open_shortcut_display: Option<String>,
    pub open_shortcut_note: Option<String>,

    // Presentation & Accessibility
    pub reduce_motion: bool,
    pub is_static: bool,
    pub onboarded: bool,
    pub resume_step_key: Option<String>,
    pub a11y: AccessibilityLog,
}

impl Default for OnboardingState {
    fn default() -> Self {
        Self {
            layout_mode: OnboardingLayoutMode::InstantCard,
            flow: OnboardingFlow::default(),
            disclosure_accepted: false,
            disclosure_text: "SkyStrike reads your screen, your voice and the text of the app you are using locally only, while it is running.".to_owned(),
            disclosure_new_line: None,
            shown_recipients: Vec::new(),
            capture_mode: CaptureMode::Screen,
            private_app: String::new(),
            app_choices: vec![
                "Browser".to_owned(),
                "Editor".to_owned(),
                "Terminal".to_owned(),
                "Notes".to_owned(),
            ],
            sending_text: "Private: pick an app to share".to_owned(),
            grants: [true, true, false, false],
            mic_status: MicPermissionStatus::NotDetermined,
            mic_requesting: false,
            drive_or_live: false,
            selected_agent: FIRST_LOOK_PROVIDER.to_owned(),
            has_api_key: false,
            agent_options: vec![
                AgentOption {
                    id: "Local".to_owned(),
                    icon: "LOC".to_owned(),
                    title: "Local model".to_owned(),
                    line: "Runs on your machine via Ollama or LM Studio.".to_owned(),
                    footnote: Some("Data stays on this device".to_owned()),
                    enabled: true,
                },
                AgentOption {
                    id: FIRST_LOOK_PROVIDER.to_owned(),
                    icon: "TRY".to_owned(),
                    title: "Instant safe preview".to_owned(),
                    line: DEMO_LINE.to_owned(),
                    footnote: Some("No API key · Nothing leaves this device".to_owned()),
                    enabled: true,
                },
            ],
            talk_shortcut_display: "Ctrl + Space".to_owned(),
            selected_speech_model: String::new(),
            speech_models: vec![SpeechModelOption {
                id: "parakeet-v3".to_owned(),
                name: "Parakeet V3".to_owned(),
                size_label: "Recommended · 640 MB".to_owned(),
                note: "Fast on-device speech recognition. Nothing leaves this device.".to_owned(),
                is_default: true,
                status: SpeechInstallStatus::Available,
            }],
            guide: GuidePhase::Idle,
            guide_elapsed_secs: 0.0,
            demo: DemoRunState::Idle,
            first_look_state: DemoRunState::Idle,
            auto_start_brain: true,
            brain_url: "http://127.0.0.1:8765".to_owned(),
            session_open: false,
            mode: InputMode::Background,
            confirm_risky: true,
            launch_at_login: false,
            launch_note: None,
            memory_enabled: true,
            open_shortcut_display: Some("Ctrl + Shift + Space".to_owned()),
            open_shortcut_note: None,
            reduce_motion: false,
            is_static: false,
            onboarded: false,
            resume_step_key: None,
            a11y: AccessibilityLog::default(),
        }
    }
}

impl OnboardingState {
    /// Current facts passed into [`OnboardingFlow`] gates.
    pub fn facts(&self) -> OnboardingFacts {
        OnboardingFacts::new(self.disclosure_accepted, self.all_needed_granted())
    }

    pub fn shared_app(&self) -> Option<&str> {
        let trimmed = self.private_app.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    }

    pub fn needed_permissions(&self) -> Vec<OnboardingPermission> {
        OnboardingPermission::needed(self.drive_or_live)
    }

    pub fn needed_count(&self) -> usize {
        OnboardingPermission::ALL
            .iter()
            .filter(|p| self.drive_or_live || !p.only_for_drive_and_live())
            .count()
    }

    pub fn granted_count(&self) -> usize {
        OnboardingPermission::ALL
            .iter()
            .filter(|p| {
                (self.drive_or_live || !p.only_for_drive_and_live()) && self.grants[p.index()]
            })
            .count()
    }

    pub fn all_needed_granted(&self) -> bool {
        OnboardingPermission::all_needed_granted(&self.grants, self.drive_or_live)
    }

    pub fn first_look_allowed(&self) -> bool {
        OnboardingFlow::first_look_allowed(
            self.auto_start_brain,
            &self.brain_url,
            self.session_open,
        )
    }

    /// Title and subtitle copy for the current step (`OnboardingView.copy`).
    pub fn copy(&self) -> OnboardingCopy {
        match self.flow.step() {
            OnboardingStep::Agent => OnboardingCopy {
                title: "Pick your agent",
                subtitle: "It plans every step. Use an account already on this device, or set one up.",
            },
            OnboardingStep::Share => OnboardingCopy {
                title: "What is sent, and to whom",
                subtitle: "Nothing leaves your device until you agree.",
            },
            OnboardingStep::Permissions => {
                if self.all_needed_granted() && !self.grants.iter().all(|&g| g) {
                    OnboardingCopy {
                        title: "Ready for Background and Guide",
                        subtitle: "Input Monitoring is only for Drive and Live. Turn it on now, or later if you use them.",
                    }
                } else if self.all_needed_granted() {
                    OnboardingCopy {
                        title: "All allowed",
                        subtitle: "It can see, hear and act. Nothing more to do here.",
                    }
                } else {
                    OnboardingCopy {
                        title: "Let it see, hear and act",
                        subtitle: "Allowed ones fold away. Each button opens the right page in system settings.",
                    }
                }
            }
            OnboardingStep::Voice => OnboardingCopy {
                title: "Talk to it",
                subtitle: "Pick a speech model to keep your voice on this device. Answers appear written on screen.",
            },
            OnboardingStep::Practice => OnboardingCopy {
                title: "Try it safely",
                subtitle: "Optional. A practice app, right here; nothing on your computer is touched.",
            },
        }
    }

    pub fn primary_title(&self) -> &'static str {
        match self.flow.step() {
            OnboardingStep::Share => "I understand",
            OnboardingStep::Practice => "Done",
            _ => "Continue",
        }
    }

    pub fn primary_enabled(&self) -> bool {
        match self.flow.step() {
            OnboardingStep::Share => {
                !(self.capture_mode == CaptureMode::App && self.shared_app().is_none())
            }
            OnboardingStep::Practice => self.flow.can_finish(self.facts()),
            _ => true,
        }
    }

    /// Whether the minimal 1-screen instant onboarding card's primary action is enabled.
    pub fn instant_primary_enabled(&self) -> bool {
        !(self.capture_mode == CaptureMode::App && self.shared_app().is_none())
    }

    pub fn primary_hint(&self) -> String {
        match self.flow.step() {
            OnboardingStep::Share => {
                "Agrees to what is sent and to whom, then goes on. Nothing is sent before this."
                    .to_owned()
            }
            OnboardingStep::Practice => {
                "Finishes setup. You can change all of this in Settings.".to_owned()
            }
            OnboardingStep::Permissions => "Goes to Voice".to_owned(),
            _ => {
                let facts = self.facts();
                if self.flow.can_continue(facts)
                    && let Some(mut next_step) = self.flow.step().next_step()
                    && self.flow.can_enter(next_step, facts)
                {
                    if next_step == OnboardingStep::Permissions && facts.permissions_granted {
                        next_step = OnboardingStep::Voice;
                    }
                    format!("Goes to {}", next_step.name())
                } else {
                    "Goes to the next step".to_owned()
                }
            }
        }
    }

    pub fn skip_hint(&self) -> String {
        if let Some(target) = self.flow.skip_target(self.facts()) {
            format!("Keeps the defaults and goes to {}", target.name())
        } else {
            "Keeps the defaults and finishes setup".to_owned()
        }
    }

    pub fn footer_note(&self) -> Option<String> {
        match self.flow.step() {
            OnboardingStep::Permissions => Some(format!(
                "{} of {} allowed",
                self.granted_count(),
                self.needed_count()
            )),
            OnboardingStep::Practice if !self.flow.can_finish(self.facts()) => {
                Some("Agree to what is sent first".to_owned())
            }
            _ => None,
        }
    }

    pub fn mic_note(&self) -> Option<&'static str> {
        match self.mic_status {
            MicPermissionStatus::Denied => {
                Some("Turn on access in Privacy & Security > Microphone.")
            }
            MicPermissionStatus::Restricted => Some("This device restricts microphone access."),
            MicPermissionStatus::NotDetermined | MicPermissionStatus::Authorized => None,
        }
    }

    pub fn demo_line(&self) -> Option<String> {
        match &self.demo {
            DemoRunState::Idle => None,
            DemoRunState::Running { note } => Some(
                note.clone()
                    .unwrap_or_else(|| "Planning on your screen".to_owned()),
            ),
            DemoRunState::Done { steps, instant } => {
                if *instant {
                    Some("Ran instantly. Dry run, nothing moved.".to_owned())
                } else {
                    let plural = if *steps == 1 { "" } else { "s" };
                    Some(format!(
                        "Planned {steps} step{plural}. Nothing was clicked."
                    ))
                }
            }
            DemoRunState::Failed(why) => Some(why.clone()),
        }
    }

    pub fn first_look_line(&self) -> Option<String> {
        match &self.first_look_state {
            DemoRunState::Idle => None,
            DemoRunState::Running { note } => Some(
                note.clone()
                    .unwrap_or_else(|| "Starting locally".to_owned()),
            ),
            DemoRunState::Done { .. } => Some(format!(
                "Done: \u{201C}{INSTANT_DEMO_TEXT}\u{201D} became a scroll, with no model. Dry run, nothing moved."
            )),
            DemoRunState::Failed(why) => Some(why.clone()),
        }
    }

    /// Starts the scripted safe-preview directory run from the beginning.
    pub fn start_guide(&mut self) {
        self.guide = GuidePhase::Asked;
        self.guide_elapsed_secs = 0.0;
    }

    /// Advances the scripted safe-preview directory run by `dt_secs`.
    /// Returns `true` when the phase changed.
    pub fn advance_guide(&mut self, dt_secs: f64) -> bool {
        if !self.guide.running() || dt_secs <= 0.0 {
            return false;
        }
        self.guide_elapsed_secs += dt_secs;
        let step_dur = GuidePhase::step_duration_secs(self.reduce_motion);
        let mut changed = false;
        while self.guide.running() && self.guide_elapsed_secs >= step_dur {
            self.guide_elapsed_secs -= step_dur;
            if let Some(next) = self.guide.next_phase() {
                self.guide = next;
                changed = true;
            } else {
                break;
            }
        }
        if !self.guide.running() {
            self.guide_elapsed_secs = 0.0;
        }
        changed
    }

    /// Executes the primary footer action of the multi-step flow.
    pub fn trigger_primary(&mut self) -> Vec<OnboardingAction> {
        let mut actions = Vec::new();
        if !self.primary_enabled() {
            return actions;
        }
        if self.flow.step() == OnboardingStep::Share {
            self.disclosure_accepted = true;
            actions.push(OnboardingAction::AcceptDisclosure);
        }
        let prev_step = self.flow.step();
        let facts = self.facts();
        if self.flow.next(facts) {
            if self.flow.finished() {
                self.complete(&mut actions);
            } else if self.flow.step() != prev_step {
                self.remember_step(self.flow.step());
                actions.push(OnboardingAction::StepChanged(self.flow.step()));
            }
        }
        actions
    }

    /// Accepts disclosure and completes onboarding from the 1-screen instant card.
    pub fn complete_instant_card(&mut self) -> Vec<OnboardingAction> {
        let mut actions = Vec::new();
        if !self.instant_primary_enabled() {
            return actions;
        }
        if !self.disclosure_accepted {
            self.disclosure_accepted = true;
            actions.push(OnboardingAction::AcceptDisclosure);
        }
        self.complete(&mut actions);
        actions
    }

    fn complete(&mut self, actions: &mut Vec<OnboardingAction>) {
        self.onboarded = true;
        self.resume_step_key = None;
        actions.push(OnboardingAction::Completed);
    }

    fn remember_step(&mut self, step: OnboardingStep) {
        if !self.onboarded && !self.is_static {
            self.resume_step_key = Some(step.key().to_owned());
        }
    }
}

// ============================================================================
// Reusable Onboarding Style Widgets (OnboardingStyle.swift)
// ============================================================================

/// Primary solid-fill action button (`OBPrimaryButton`).
pub fn ob_primary_button(
    ui: &mut Ui,
    colors: &ObColors,
    label: &str,
    enabled: bool,
    hint: &str,
    a11y: &mut AccessibilityLog,
) -> Response {
    a11y.record_control(label, hint, None);
    let fill = if enabled {
        colors.action
    } else {
        colors.action.linear_multiply(0.45)
    };
    let text_color = if enabled {
        colors.action_text
    } else {
        colors.action_text.linear_multiply(0.75)
    };
    ui.add_enabled(
        enabled,
        egui::Button::new(
            RichText::new(label)
                .font(FontId::proportional(14.5))
                .strong()
                .color(text_color),
        )
        .fill(fill)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(10))
        .min_size(Vec2::new(88.0, 38.0)),
    )
    .on_hover_text(hint)
}

/// Secondary card-fill button with hairline border (`OBSecondaryButton`).
pub fn ob_secondary_button(
    ui: &mut Ui,
    colors: &ObColors,
    label: &str,
    enabled: bool,
    hint: &str,
    a11y: &mut AccessibilityLog,
) -> Response {
    a11y.record_control(label, hint, None);
    ui.add_enabled(
        enabled,
        egui::Button::new(
            RichText::new(label)
                .font(FontId::proportional(14.0))
                .strong()
                .color(colors.ink),
        )
        .fill(colors.card)
        .stroke(Stroke::new(1.0, colors.line))
        .corner_radius(CornerRadius::same(10))
        .min_size(Vec2::new(72.0, 36.0)),
    )
    .on_hover_text(hint)
}

/// Quiet frameless text button (`OBTextButton`: Back, Skip, links).
pub fn ob_text_button(
    ui: &mut Ui,
    colors: &ObColors,
    label: &str,
    accent: bool,
    enabled: bool,
    hint: &str,
    a11y: &mut AccessibilityLog,
) -> Response {
    a11y.record_control(label, hint, None);
    let color = if accent {
        colors.accent_text
    } else {
        colors.ink2
    };
    let mut text = RichText::new(label)
        .font(FontId::proportional(14.0))
        .color(color);
    if accent {
        text = text.underline();
    }
    ui.add_enabled(enabled, egui::Button::new(text).frame(false))
        .on_hover_text(hint)
}

/// Selectable choice card (`OBChoiceCard`) with thick border + `"Selected"` tag (never color alone).
#[allow(clippy::too_many_arguments)]
pub fn ob_choice_card(
    ui: &mut Ui,
    colors: &ObColors,
    icon: &str,
    title: &str,
    line: &str,
    footnote: Option<&str>,
    selected: bool,
    enabled: bool,
    a11y: &mut AccessibilityLog,
) -> Response {
    let hint = match footnote {
        Some(f) if !f.is_empty() => format!("{line}. {f}"),
        _ => line.to_owned(),
    };
    if a11y.recording {
        a11y.record_control(
            title,
            hint.clone(),
            Some(if selected { "Selected" } else { "Not selected" }.to_owned()),
        );
    }

    let bg = if selected {
        colors.card_on
    } else {
        colors.card
    };
    let stroke = if selected {
        Stroke::new(2.5, colors.action)
    } else {
        Stroke::new(1.0, colors.line)
    };

    ui.add_enabled_ui(enabled, |ui| {
        let frame_resp = egui::Frame::new()
            .fill(bg)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(14))
            .inner_margin(Margin::same(12))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        // Icon badge
                        let (badge_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(30.0), Sense::hover());
                        ui.painter().rect_filled(
                            badge_rect,
                            CornerRadius::same(8),
                            if selected {
                                colors.action
                            } else {
                                colors.surface
                            },
                        );
                        ui.painter().text(
                            badge_rect.center(),
                            Align2::CENTER_CENTER,
                            icon,
                            FontId::proportional(10.5),
                            if selected {
                                colors.action_text
                            } else {
                                colors.ink
                            },
                        );
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(title)
                                .font(FontId::proportional(15.5))
                                .strong()
                                .color(colors.ink),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if selected {
                                ui.label(
                                    RichText::new("✓ Selected")
                                        .font(FontId::proportional(12.5))
                                        .strong()
                                        .color(colors.accent_text),
                                );
                            }
                        });
                    });
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(line)
                            .font(FontId::proportional(13.0))
                            .color(colors.ink2),
                    );
                    if let Some(f) = footnote {
                        ui.add_space(3.0);
                        ui.label(
                            RichText::new(f)
                                .font(FontId::proportional(12.5))
                                .strong()
                                .color(colors.ink),
                        );
                    }
                });
            })
            .response;
        ui.interact(
            frame_resp.rect,
            Id::new(("ob-choice-card", title)),
            Sense::click(),
        )
        .on_hover_text(hint)
    })
    .inner
}

/// Multi-way pill segment selector (`OBSegments`). Returns `true` if `selection` changed.
pub fn ob_segments<T: Copy + PartialEq>(
    ui: &mut Ui,
    colors: &ObColors,
    label: &str,
    options: &[(T, &str)],
    selection: &mut T,
    enabled: bool,
    a11y: &mut AccessibilityLog,
) -> bool {
    let mut changed = false;
    ui.add_enabled_ui(enabled, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
            for &(val, title) in options {
                let on = val == *selection;
                if a11y.recording {
                    a11y.record_control(
                        format!("{label}: {title}"),
                        format!("Choose {title} for {}", label.to_ascii_lowercase()),
                        Some(if on { "Selected" } else { "Not selected" }.to_owned()),
                    );
                }
                let display = if on {
                    format!("✓ {title}")
                } else {
                    title.to_owned()
                };
                let fill = if on { colors.action } else { colors.surface };
                let fg = if on { colors.action_text } else { colors.ink };
                let stroke = if on {
                    Stroke::NONE
                } else {
                    Stroke::new(1.0, colors.line)
                };
                let mut rt = RichText::new(display)
                    .font(FontId::proportional(13.0))
                    .color(fg);
                if on {
                    rt = rt.strong();
                }
                if ui
                    .add(
                        egui::Button::new(rt)
                            .fill(fill)
                            .stroke(stroke)
                            .corner_radius(CornerRadius::same(15))
                            .min_size(Vec2::new(0.0, 30.0)),
                    )
                    .clicked()
                    && !on
                {
                    *selection = val;
                    changed = true;
                }
            }
        });
    });
    changed
}

/// Accessible on/off switch with explicit `"On"` / `"Off"` text (`OBSwitch`, never color alone).
/// Returns `true` when toggled.
pub fn ob_switch(
    ui: &mut Ui,
    colors: &ObColors,
    title: &str,
    detail: Option<&str>,
    is_on: &mut bool,
    hint: &str,
    a11y: &mut AccessibilityLog,
) -> bool {
    if a11y.recording {
        a11y.record_control(
            title,
            hint,
            Some(if *is_on { "On" } else { "Off" }.to_owned()),
        );
    }
    let mut toggled = false;
    let row = ui
        .horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(
                    RichText::new(title)
                        .font(FontId::proportional(14.0))
                        .strong()
                        .color(colors.ink),
                );
                if let Some(d) = detail {
                    ui.label(
                        RichText::new(d)
                            .font(FontId::proportional(12.5))
                            .color(colors.ink2),
                    );
                }
            });
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let (track_rect, track_resp) =
                    ui.allocate_exact_size(Vec2::new(38.0, 22.0), Sense::click());
                let painter = ui.painter();
                painter.rect_filled(
                    track_rect,
                    CornerRadius::same(11),
                    if *is_on { colors.action } else { colors.line },
                );
                let thumb_x = if *is_on {
                    track_rect.right() - 11.0
                } else {
                    track_rect.left() + 11.0
                };
                painter.circle_filled(
                    Pos2::new(thumb_x, track_rect.center().y),
                    9.0,
                    Color32::WHITE,
                );
                if track_resp.on_hover_text(hint).clicked() {
                    *is_on = !*is_on;
                    toggled = true;
                }
                ui.add_space(6.0);
                ui.label(
                    RichText::new(if *is_on { "On" } else { "Off" })
                        .font(FontId::proportional(12.5))
                        .strong()
                        .color(colors.ink2),
                );
            });
        })
        .response;

    if row.clicked() && !toggled {
        *is_on = !*is_on;
        toggled = true;
    }
    toggled
}

/// Capsule status tag (`OBStatusTag`): `"✓ Allowed"` or `"○ Not yet"`.
pub fn ob_status_tag(ui: &mut Ui, colors: &ObColors, on: bool, on_text: &str, off_text: &str) {
    let fg = if on { colors.ok } else { colors.ink2 };
    let border = if on { colors.ok } else { colors.line };
    let prefix = if on { "✓ " } else { "○ " };
    let text = format!("{prefix}{}", if on { on_text } else { off_text });
    egui::Frame::new()
        .fill(colors.surface)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(13))
        .inner_margin(Margin::symmetric(10, 4))
        .show(ui, |ui| {
            ui.label(
                RichText::new(text)
                    .font(FontId::proportional(12.5))
                    .strong()
                    .color(fg),
            );
        });
}

/// Tactile rounded keyboard keycap (`OBKeycap`).
pub fn ob_keycap(ui: &mut Ui, colors: &ObColors, text: &str, small: bool) {
    let font_size = if small { 12.0 } else { 14.5 };
    let min_size = if small {
        Vec2::new(32.0, 26.0)
    } else {
        Vec2::new(44.0, 38.0)
    };
    let h_pad = if small { 7 } else { 12 };
    let v_pad = if small { 4 } else { 8 };
    let frame_resp = egui::Frame::new()
        .fill(colors.surface)
        .stroke(Stroke::new(1.0, colors.line))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::symmetric(h_pad, v_pad))
        .show(ui, |ui| {
            ui.set_min_size(min_size - Vec2::new((h_pad * 2) as f32, (v_pad * 2) as f32));
            ui.vertical_centered(|ui| {
                ui.label(
                    RichText::new(text)
                        .font(FontId::proportional(font_size))
                        .strong()
                        .color(colors.ink),
                );
            });
        })
        .response;
    // Subtle keycap bottom edge highlight (mimics OBKeycap 2pt y-shadow).
    let shadow_rect = Rect::from_min_max(
        Pos2::new(frame_resp.rect.left() + 3.0, frame_resp.rect.bottom()),
        Pos2::new(
            frame_resp.rect.right() - 3.0,
            frame_resp.rect.bottom() + 2.0,
        ),
    );
    ui.painter().rect_filled(
        shadow_rect,
        CornerRadius::same(1),
        Color32::from_black_alpha(22),
    );
}

/// Static text-field / menu lookalike (`OBFieldLook`) for screenshot rendering.
pub fn ob_field_look(
    ui: &mut Ui,
    colors: &ObColors,
    text: &str,
    placeholder: bool,
    mono: bool,
    menu: bool,
    width: f32,
) {
    egui::Frame::new()
        .fill(colors.surface)
        .stroke(Stroke::new(1.0, colors.line))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.set_width((width - 16.0).max(40.0));
            ui.horizontal(|ui| {
                let font = if mono {
                    FontId::monospace(13.0)
                } else {
                    FontId::proportional(13.0)
                };
                ui.label(RichText::new(text).font(font).color(if placeholder {
                    colors.ink2
                } else {
                    colors.ink
                }));
                if menu {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new("⇅")
                                .font(FontId::proportional(11.0))
                                .color(colors.ink2),
                        );
                    });
                }
            });
        });
}

/// Capsule progress bar (`OBProgressBar`).
pub fn ob_progress_bar(ui: &mut Ui, colors: &ObColors, progress: f32, width: f32) {
    let clamped = progress.clamp(0.0, 1.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 8.0), Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(4), colors.line);
    if clamped > 0.0 {
        let fill_rect =
            Rect::from_min_size(rect.min, Vec2::new(rect.width() * clamped, rect.height()));
        painter.rect_filled(fill_rect, CornerRadius::same(4), colors.action);
    }
}

/// Paints a smooth 4-stop vertical sky gradient across `rect`.
pub fn paint_sky_gradient(painter: &egui::Painter, rect: Rect, stops: [Color32; 4]) {
    let mut mesh = Mesh::default();
    let bands = stops.len() - 1;
    mesh.vertices.reserve(bands * 4);
    mesh.indices.reserve(bands * 6);
    for i in 0..bands {
        let t0 = i as f32 / bands as f32;
        let t1 = (i + 1) as f32 / bands as f32;
        let y0 = rect.top() + rect.height() * t0;
        let y1 = rect.top() + rect.height() * t1;
        let base = mesh.vertices.len() as u32;
        mesh.colored_vertex(Pos2::new(rect.left(), y0), stops[i]);
        mesh.colored_vertex(Pos2::new(rect.right(), y0), stops[i]);
        mesh.colored_vertex(Pos2::new(rect.right(), y1), stops[i + 1]);
        mesh.colored_vertex(Pos2::new(rect.left(), y1), stops[i + 1]);
        mesh.add_triangle(base, base + 1, base + 2);
        mesh.add_triangle(base, base + 2, base + 3);
    }
    painter.add(mesh);
}

// ============================================================================
// Decorative Hero & Safe-Preview Painters (OnboardingArt.swift)
// ============================================================================

const PAPER: Color32 = hex_to_color32(0xFFFFFF);
const PAPER_INK: Color32 = hex_to_color32(0x15171C);
const PAPER_INK2: Color32 = hex_to_color32(0x50555F);
const PAPER_LINE: Color32 = hex_to_color32(0xD5D8DE);
const ACTION_ORANGE: Color32 = hex_to_color32(0xC93C12);
const OK_GREEN: Color32 = hex_to_color32(0x137A50);
const TRAFFIC_LIGHTS: [Color32; 3] = [
    hex_to_color32(0xFF5F57),
    hex_to_color32(0xFEBC2E),
    hex_to_color32(0x28C840),
];

/// Paints the `"What is sent"` diagram (`ShareArt`): screen/private-app preview -> recipients.
pub fn paint_share_art(
    painter: &egui::Painter,
    rect: Rect,
    colors: &ObColors,
    recipients: &[String],
    private_app: Option<&str>,
) {
    paint_sky_gradient(painter, rect, colors.sky);
    let cy = rect.center().y;
    let cx = rect.center().x;

    // Mini window on the left half
    let win_size = Vec2::new(186.0, 106.0);
    let win_rect = Rect::from_center_size(Pos2::new(cx - 120.0, cy - 6.0), win_size);
    if private_app.is_some() {
        // Other windows blacked out before anything is sent
        let bg1 = Rect::from_center_size(
            win_rect.center() + Vec2::new(-38.0, -14.0),
            Vec2::new(140.0, 88.0),
        );
        let bg2 = Rect::from_center_size(
            win_rect.center() + Vec2::new(50.0, 18.0),
            Vec2::new(112.0, 72.0),
        );
        painter.rect_filled(bg1, CornerRadius::same(10), Color32::from_black_alpha(210));
        painter.rect_filled(bg2, CornerRadius::same(10), Color32::from_black_alpha(210));
    }
    painter.rect_filled(win_rect, CornerRadius::same(10), PAPER);
    painter.rect_stroke(
        win_rect,
        CornerRadius::same(10),
        Stroke::new(1.0, PAPER_LINE),
        StrokeKind::Inside,
    );
    for (idx, dot) in TRAFFIC_LIGHTS.iter().enumerate() {
        painter.circle_filled(
            Pos2::new(
                win_rect.left() + 14.0 + idx as f32 * 13.0,
                win_rect.top() + 12.0,
            ),
            3.5,
            *dot,
        );
    }
    // Sidebar + skeleton content bars
    let side = Rect::from_min_size(win_rect.min + Vec2::new(10.0, 24.0), Vec2::new(48.0, 68.0));
    painter.rect_filled(side, CornerRadius::same(5), Color32::from_black_alpha(16));
    for (i, w) in [92.0, 76.0, 100.0, 58.0].iter().enumerate() {
        let bar = Rect::from_min_size(
            win_rect.min + Vec2::new(66.0, 28.0 + i as f32 * 13.0),
            Vec2::new(*w, 5.0),
        );
        painter.rect_filled(bar, CornerRadius::same(2), Color32::from_black_alpha(28));
    }

    // Caption capsule under mini window
    let cap_text = match private_app {
        Some(app) => format!("Only {app}"),
        None => "Your screen".to_owned(),
    };
    let cap_rect = Rect::from_center_size(
        Pos2::new(win_rect.center().x, win_rect.bottom() + 8.0),
        Vec2::new(112.0, 22.0),
    );
    painter.rect_filled(cap_rect, CornerRadius::same(11), PAPER);
    painter.rect_stroke(
        cap_rect,
        CornerRadius::same(11),
        Stroke::new(1.0, PAPER_LINE),
        StrokeKind::Inside,
    );
    painter.text(
        cap_rect.center(),
        Align2::CENTER_CENTER,
        cap_text,
        FontId::proportional(11.5),
        PAPER_INK,
    );

    // Dotted arrow in center
    for i in 0..5 {
        painter.circle_filled(
            Pos2::new(cx - 10.0 + i as f32 * 10.0, cy),
            2.5,
            Color32::from_white_alpha(230),
        );
    }
    painter.text(
        Pos2::new(cx + 42.0, cy),
        Align2::CENTER_CENTER,
        "▶",
        FontId::proportional(12.0),
        Color32::WHITE,
    );

    // Recipient chips on right
    let chip_x = cx + 148.0;
    if recipients.is_empty() {
        paint_sky_chip(painter, Pos2::new(chip_x, cy), "This device only", true);
    } else {
        let shown = &recipients[..recipients.len().min(3)];
        let start_y = cy - ((shown.len().saturating_sub(1)) as f32 * 38.0) * 0.5;
        for (i, name) in shown.iter().enumerate() {
            paint_sky_chip(
                painter,
                Pos2::new(chip_x, start_y + i as f32 * 38.0),
                name,
                false,
            );
        }
    }
}

fn paint_sky_chip(painter: &egui::Painter, center: Pos2, text: &str, selected: bool) {
    let chip_w = (text.len() as f32 * 7.5 + 34.0).clamp(112.0, 200.0);
    let rect = Rect::from_center_size(center, Vec2::new(chip_w, 30.0));
    painter.rect_filled(
        rect,
        CornerRadius::same(15),
        if selected {
            PAPER
        } else {
            Color32::from_rgba_unmultiplied(255, 255, 255, 232)
        },
    );
    if selected {
        painter.rect_stroke(
            rect,
            CornerRadius::same(15),
            Stroke::new(2.0, ACTION_ORANGE),
            StrokeKind::Inside,
        );
    }
    let display = if selected {
        format!("✓ {text}")
    } else {
        text.to_owned()
    };
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        display,
        FontId::proportional(12.5),
        PAPER_INK,
    );
}

/// Paints the `"Permissions"` 3-tile diagram (`PermissionsArt`: Act, See, Hear).
pub fn paint_permissions_art(
    painter: &egui::Painter,
    rect: Rect,
    colors: &ObColors,
    granted: [bool; 3],
) {
    paint_sky_gradient(painter, rect, colors.sky);
    let tiles = [
        ("ACT", "Act", granted[0]),
        ("SEE", "See", granted[1]),
        ("MIC", "Hear", granted[2]),
    ];
    let spacing = 108.0;
    let start_x = rect.center().x - spacing;
    let tile_y = rect.center().y - 10.0;

    for (i, &(badge, word, on)) in tiles.iter().enumerate() {
        let cx = start_x + i as f32 * spacing;
        let box_rect = Rect::from_center_size(Pos2::new(cx, tile_y), Vec2::splat(72.0));
        painter.rect_filled(box_rect, CornerRadius::same(18), PAPER);
        painter.rect_stroke(
            box_rect,
            CornerRadius::same(18),
            Stroke::new(1.0, PAPER_LINE),
            StrokeKind::Inside,
        );
        painter.text(
            box_rect.center(),
            Align2::CENTER_CENTER,
            badge,
            FontId::proportional(16.0),
            PAPER_INK,
        );
        // Corner status circle
        let status_center = Pos2::new(box_rect.right() - 2.0, box_rect.top() + 2.0);
        painter.circle_filled(status_center, 11.0, PAPER);
        painter.circle_stroke(
            status_center,
            10.0,
            Stroke::new(1.5, if on { OK_GREEN } else { PAPER_INK2 }),
        );
        painter.text(
            status_center,
            Align2::CENTER_CENTER,
            if on { "✓" } else { "·" },
            FontId::proportional(12.0),
            if on { OK_GREEN } else { PAPER_INK2 },
        );
        // Word pill
        let pill = Rect::from_center_size(
            Pos2::new(cx, box_rect.bottom() + 14.0),
            Vec2::new(56.0, 22.0),
        );
        painter.rect_filled(
            pill,
            CornerRadius::same(11),
            Color32::from_rgba_unmultiplied(255, 255, 255, 232),
        );
        painter.text(
            pill.center(),
            Align2::CENTER_CENTER,
            word,
            FontId::proportional(12.0),
            PAPER_INK,
        );
    }
}

/// Paints the interactive offline safe-preview directory stage (`PracticeStage`).
///
/// Scales cleanly to any card width while preserving Freefall's `720 x 168` proportions.
pub fn paint_practice_stage(
    painter: &egui::Painter,
    rect: Rect,
    colors: &ObColors,
    phase: GuidePhase,
) {
    paint_sky_gradient(painter, rect, colors.sky);

    let sx = (rect.width() / PracticeStageGeometry::STAGE_WIDTH).min(1.0);
    let sy = (rect.height() / PracticeStageGeometry::STAGE_HEIGHT).min(1.0);
    let origin = Pos2::new(
        rect.center().x - PracticeStageGeometry::STAGE_WIDTH * sx * 0.5,
        rect.center().y - PracticeStageGeometry::STAGE_HEIGHT * sy * 0.5,
    );
    let pt = |v: Vec2| Pos2::new(origin.x + v.x * sx, origin.y + v.y * sy);

    // Practice: Directory card
    let card_min = pt(PracticeStageGeometry::CARD_MIN);
    let card_size = Vec2::new(
        PracticeStageGeometry::CARD_SIZE.x * sx,
        PracticeStageGeometry::CARD_SIZE.y * sy,
    );
    let card_rect = Rect::from_min_size(card_min, card_size);
    painter.rect_filled(card_rect, CornerRadius::same(12), PAPER);
    painter.rect_stroke(
        card_rect,
        CornerRadius::same(12),
        Stroke::new(1.0, PAPER_LINE),
        StrokeKind::Inside,
    );

    // Traffic lights + window title
    for (idx, dot) in TRAFFIC_LIGHTS.iter().enumerate() {
        painter.circle_filled(
            Pos2::new(
                card_rect.left() + (18.0 + idx as f32 * 13.0) * sx,
                card_rect.top() + 18.0 * sy,
            ),
            4.0 * sx.min(sy),
            *dot,
        );
    }
    painter.text(
        Pos2::new(card_rect.left() + 62.0 * sx, card_rect.top() + 18.0 * sy),
        Align2::LEFT_CENTER,
        "Practice: Directory",
        FontId::proportional((13.0 * sx).max(10.5)),
        PAPER_INK,
    );

    // Search input box
    let field_active = matches!(phase, GuidePhase::ClickField | GuidePhase::Typing);
    let field_rect = Rect::from_min_size(
        Pos2::new(card_rect.left() + 16.0 * sx, card_rect.top() + 40.0 * sy),
        Vec2::new(230.0 * sx, 28.0 * sy),
    );
    painter.rect_filled(field_rect, CornerRadius::same(7), PAPER);
    painter.rect_stroke(
        field_rect,
        CornerRadius::same(7),
        Stroke::new(
            if field_active { 2.0 } else { 1.0 },
            if field_active {
                ACTION_ORANGE
            } else {
                PAPER_LINE
            },
        ),
        StrokeKind::Inside,
    );
    let query = phase.query();
    painter.text(
        Pos2::new(field_rect.left() + 10.0 * sx, field_rect.center().y),
        Align2::LEFT_CENTER,
        if query.is_empty() {
            "Search people"
        } else {
            query
        },
        FontId::proportional((13.0 * sx).max(10.0)),
        if query.is_empty() {
            PAPER_INK2
        } else {
            PAPER_INK
        },
    );

    // Search button
    let btn_active = matches!(phase, GuidePhase::PressSearch);
    let btn_rect = Rect::from_min_size(
        Pos2::new(field_rect.right() + 8.0 * sx, field_rect.top()),
        Vec2::new(76.0 * sx, 28.0 * sy),
    );
    painter.rect_filled(btn_rect, CornerRadius::same(7), hex_to_color32(0xEEF0F3));
    painter.rect_stroke(
        btn_rect,
        CornerRadius::same(7),
        Stroke::new(
            if btn_active { 2.0 } else { 1.0 },
            if btn_active {
                ACTION_ORANGE
            } else {
                PAPER_LINE
            },
        ),
        StrokeKind::Inside,
    );
    painter.text(
        btn_rect.center(),
        Align2::CENTER_CENTER,
        "Search",
        FontId::proportional((12.5 * sx).max(10.0)),
        PAPER_INK,
    );

    // Result line
    let result_pos = Pos2::new(
        card_rect.left() + 16.0 * sx,
        field_rect.bottom() + 20.0 * sy,
    );
    let result_display = if phase == GuidePhase::Done {
        format!("✓ {}", phase.result_text())
    } else {
        phase.result_text().to_owned()
    };
    painter.text(
        result_pos,
        Align2::LEFT_CENTER,
        result_display,
        FontId::monospace((11.5 * sx).max(9.5)),
        if phase == GuidePhase::Done {
            OK_GREEN
        } else {
            PAPER_INK2
        },
    );

    // Speech bubble when phase == Asked
    if phase == GuidePhase::Asked {
        let bubble_rect =
            Rect::from_min_size(pt(Vec2::new(455.0, 56.0)), Vec2::new(230.0 * sx, 30.0 * sy));
        painter.rect_filled(bubble_rect, CornerRadius::same(15), PAPER);
        painter.rect_stroke(
            bubble_rect,
            CornerRadius::same(15),
            Stroke::new(1.0, PAPER_LINE),
            StrokeKind::Inside,
        );
        painter.text(
            bubble_rect.center(),
            Align2::CENTER_CENTER,
            "\u{201C}Search the directory for Jev\u{201D}",
            FontId::proportional((12.0 * sx).max(9.5)),
            PAPER_INK,
        );
    }

    // Companion "Drop" indicator sitting on the target
    let drop_center = pt(PracticeStageGeometry::drop_target(phase));
    let drop_color = match phase {
        GuidePhase::Done => OK_GREEN,
        GuidePhase::Idle => hex_to_color32(0xF97316),
        _ => ACTION_ORANGE,
    };
    painter.circle_filled(drop_center, 14.0 * sx.min(sy), drop_color);
    painter.circle_stroke(
        drop_center,
        14.0 * sx.min(sy),
        Stroke::new(2.0, Color32::WHITE),
    );
    painter.circle_filled(
        drop_center + Vec2::new(-3.5, -3.5) * sx.min(sy),
        3.5 * sx.min(sy),
        Color32::from_white_alpha(150),
    );

    // Live action caption pill next to the Drop while running
    if phase.running() && phase != GuidePhase::Asked {
        let cap = phase.caption();
        let pill_w = (cap.len() as f32 * 6.8 + 22.0) * sx;
        let pill_rect = Rect::from_min_size(
            drop_center + Vec2::new(18.0 * sx, 14.0 * sy),
            Vec2::new(
                pill_w.min(rect.right() - drop_center.x - 24.0).max(80.0),
                24.0 * sy,
            ),
        );
        painter.rect_filled(pill_rect, CornerRadius::same(12), ACTION_ORANGE);
        painter.text(
            pill_rect.center(),
            Align2::CENTER_CENTER,
            cap,
            FontId::proportional((11.5 * sx).max(9.5)),
            Color32::WHITE,
        );
    }
}

// ============================================================================
// Top-Level Entry Points
// ============================================================================

/// Renders onboarding according to `state.layout_mode` (`InstantCard` or `GuidedSteps`).
pub fn show_onboarding(ui: &mut Ui, state: &mut OnboardingState) -> Vec<OnboardingAction> {
    match state.layout_mode {
        OnboardingLayoutMode::InstantCard => show_instant_onboarding_card(ui, state),
        OnboardingLayoutMode::GuidedSteps => show_onboarding_view(ui, state),
    }
}

/// Renders Freefall's minimal 1-screen instant onboarding & safe-preview card in pure `egui`.
///
/// Combines:
/// 1. Calm brand header with `"Nothing sent until you agree"` status tag.
/// 2. Interactive offline safe-preview stage (`PracticeStage`) + `"Show me"` / `"Try \"scroll down\""` dry run.
/// 3. Inline disclosure card with Whole screen / Private mode selector.
/// 4. Explicit safety guarantees (`Esc` `Esc` instant stop + confirmation before risky actions).
/// 5. Primary consent CTA (`"I understand & start"`) and optional `"Full 3-step setup"` switcher.
pub fn show_instant_onboarding_card(
    ui: &mut Ui,
    state: &mut OnboardingState,
) -> Vec<OnboardingAction> {
    let mut actions = Vec::new();
    let colors = ObPalette::resolve(ui.visuals().dark_mode);

    // Advance safe-preview animation smoothly using frame delta time
    if state.guide.running() && !state.is_static {
        let dt = f64::from(ui.input(|i| i.stable_dt));
        if dt > 0.0 {
            state.advance_guide(dt);
        }
        ui.ctx().request_repaint();
    }

    egui::Frame::new()
        .fill(colors.surface)
        .stroke(Stroke::new(1.0, colors.line))
        .corner_radius(CornerRadius::same(16))
        .inner_margin(Margin::same(24))
        .show(ui, |ui| {
            let max_w = ui.available_width().min(ONBOARDING_WINDOW_SIZE.x);
            ui.set_width(max_w);

            // Top brand bar + safe-preview pill
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Freefall")
                        .font(FontId::proportional(20.0))
                        .strong()
                        .color(colors.ink),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ob_status_tag(
                        ui,
                        &colors,
                        state.disclosure_accepted,
                        "Consent agreed",
                        "Safe preview",
                    );
                });
            });
            state.a11y.record_label("Instant onboarding and safe preview");

            ui.add_space(10.0);
            ui.label(
                RichText::new("Try it safely, then agree to start")
                    .font(FontId::proportional(24.0))
                    .strong()
                    .color(colors.ink),
            );
            ui.label(
                RichText::new("Watch an offline practice run below. Nothing leaves your device until you agree.")
                    .font(FontId::proportional(14.5))
                    .color(colors.ink2),
            );

            ui.add_space(12.0);

            // Safe-preview interactive stage inside a rounded sky card
            let stage_w = ui.available_width();
            let (stage_rect, _) =
                ui.allocate_exact_size(Vec2::new(stage_w, PRACTICE_STAGE_HEIGHT), Sense::hover());
            let clipped = ui.painter_at(stage_rect);
            paint_practice_stage(&clipped, stage_rect, &colors, state.guide);
            clipped.rect_stroke(
                stage_rect,
                CornerRadius::same(12),
                Stroke::new(1.0, colors.line),
                StrokeKind::Inside,
            );

            ui.add_space(10.0);

            // Safe-preview controls row
            ui.horizontal_wrapped(|ui| {
                let show_label = if state.guide == GuidePhase::Idle {
                    "▶ Show me"
                } else {
                    "▶ Run again"
                };
                if ob_secondary_button(
                    ui,
                    &colors,
                    show_label,
                    !state.guide.running(),
                    "Searches a practice directory in the preview above. Nothing on your computer is touched.",
                    &mut state.a11y,
                )
                .clicked()
                {
                    state.start_guide();
                    actions.push(OnboardingAction::StartPracticeGuide);
                }
                ui.label(
                    RichText::new(state.guide.caption())
                        .font(FontId::proportional(13.5))
                        .color(colors.ink2),
                );
                if state.a11y.recording {
                    state
                        .a11y
                        .record_label(format!("Practice: {}", state.guide.caption()));
                }
            });

            if state.first_look_allowed() {
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    let btn_text = format!(
                        "Or try \u{201C}{INSTANT_DEMO_TEXT}\u{201D} dry run (no key, offline)"
                    );
                    let running = matches!(state.first_look_state, DemoRunState::Running { .. });
                    if ob_text_button(
                        ui,
                        &colors,
                        &btn_text,
                        true,
                        !running,
                        FIRST_LOOK_HINT,
                        &mut state.a11y,
                    )
                    .clicked()
                    {
                        actions.push(OnboardingAction::RunInstantFirstLook);
                    }
                    if let Some(line) = state.first_look_line() {
                        ui.label(
                            RichText::new(line)
                                .font(FontId::proportional(12.5))
                                .color(colors.ink2),
                        );
                    }
                });
            }

            ui.add_space(12.0);

            // Disclosure card with left accent bar
            render_disclosure_card(ui, &colors, state, &mut actions);

            ui.add_space(10.0);

            // Compact safety guarantees strip
            render_safety_rows(ui, &colors, state);

            ui.add_space(14.0);
            paint_divider(ui, &colors);
            ui.add_space(12.0);

            // Footer actions
            let can_submit = state.instant_primary_enabled();
            let enter_pressed = !ui.ctx().egui_wants_keyboard_input()
                && ui.input(|i| i.key_pressed(Key::Enter))
                && can_submit;

            ui.horizontal(|ui| {
                if ob_text_button(
                    ui,
                    &colors,
                    "Full 3-step setup",
                    false,
                    true,
                    "Opens the step-by-step Agent, Permissions, and Voice walkthrough.",
                    &mut state.a11y,
                )
                .clicked()
                {
                    state.layout_mode = OnboardingLayoutMode::GuidedSteps;
                    actions.push(OnboardingAction::LayoutModeChanged(
                        OnboardingLayoutMode::GuidedSteps,
                    ));
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let primary_label = if state.disclosure_accepted {
                        "Done"
                    } else {
                        "I understand & start"
                    };
                    let clicked = ob_primary_button(
                        ui,
                        &colors,
                        primary_label,
                        can_submit,
                        "Agrees to what is sent and finishes setup. You can change all of this in Settings.",
                        &mut state.a11y,
                    )
                    .clicked();
                    if clicked || enter_pressed {
                        actions.extend(state.complete_instant_card());
                    }
                    if !can_submit {
                        ui.label(
                            RichText::new("Pick an app for Private mode first")
                                .font(FontId::proportional(12.5))
                                .color(colors.ink2),
                        );
                    }
                });
            });
        });

    actions
}

/// Renders the full 3-step Freefall onboarding flow (`OnboardingView.swift`, `720 x 700`).
pub fn show_onboarding_view(ui: &mut Ui, state: &mut OnboardingState) -> Vec<OnboardingAction> {
    let mut actions = Vec::new();
    let colors = ObPalette::resolve(ui.visuals().dark_mode);

    if state.guide.running() && !state.is_static {
        let dt = f64::from(ui.input(|i| i.stable_dt));
        if dt > 0.0 {
            state.advance_guide(dt);
        }
        ui.ctx().request_repaint();
    }

    egui::Frame::new()
        .fill(colors.surface)
        .stroke(Stroke::new(1.0, colors.line))
        .corner_radius(CornerRadius::same(14))
        .show(ui, |ui| {
            let width = ui.available_width().min(ONBOARDING_WINDOW_SIZE.x);
            ui.set_width(width);

            // Top bar ("Freefall" + 3-pill step indicator)
            egui::Frame::new()
                .inner_margin(Margin {
                    left: 28,
                    right: 28,
                    top: 22,
                    bottom: 12,
                })
                .show(ui, |ui| {
                    render_top_bar(ui, &colors, state);
                });

            // Optional sky hero band
            let hero_h = state.flow.step().hero_height();
            if hero_h > 0.0 {
                let (hero_rect, _) =
                    ui.allocate_exact_size(Vec2::new(ui.available_width(), hero_h), Sense::hover());
                let painter = ui.painter_at(hero_rect);
                match state.flow.step() {
                    OnboardingStep::Share => paint_share_art(
                        &painter,
                        hero_rect,
                        &colors,
                        &state.shown_recipients,
                        if state.capture_mode == CaptureMode::App {
                            Some(state.shared_app().unwrap_or("One app"))
                        } else {
                            None
                        },
                    ),
                    OnboardingStep::Permissions => paint_permissions_art(
                        &painter,
                        hero_rect,
                        &colors,
                        [state.grants[0], state.grants[1], state.grants[2]],
                    ),
                    OnboardingStep::Practice => {
                        paint_practice_stage(&painter, hero_rect, &colors, state.guide);
                    }
                    OnboardingStep::Agent | OnboardingStep::Voice => {}
                }
            }

            // Scrollable (or static) step body
            let body_margin = Margin {
                left: 40,
                right: 40,
                top: 14,
                bottom: 12,
            };
            let render_inner =
                |ui: &mut Ui, state: &mut OnboardingState, actions: &mut Vec<OnboardingAction>| {
                    egui::Frame::new().inner_margin(body_margin).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        let copy = state.copy();
                        state.a11y.record_label(copy.title);
                        ui.label(
                            RichText::new(copy.title)
                                .font(FontId::proportional(26.0))
                                .strong()
                                .color(colors.ink),
                        );
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(copy.subtitle)
                                .font(FontId::proportional(15.0))
                                .color(colors.ink2),
                        );
                        ui.add_space(14.0);

                        match state.flow.step() {
                            OnboardingStep::Agent => render_agent_step(ui, &colors, state, actions),
                            OnboardingStep::Share => render_share_step(ui, &colors, state, actions),
                            OnboardingStep::Permissions => {
                                render_permissions_step(ui, &colors, state, actions)
                            }
                            OnboardingStep::Voice => render_voice_step(ui, &colors, state, actions),
                            OnboardingStep::Practice => {
                                render_practice_step(ui, &colors, state, actions)
                            }
                        }
                    });
                };

            if state.is_static {
                render_inner(ui, state, &mut actions);
            } else {
                egui::ScrollArea::vertical()
                    .id_salt(("ff-onboarding-body", state.flow.step()))
                    .max_height((ONBOARDING_WINDOW_SIZE.y - hero_h - 150.0).max(220.0))
                    .show(ui, |ui| {
                        render_inner(ui, state, &mut actions);
                    });
            }

            // 1px divider + footer
            paint_divider(ui, &colors);
            egui::Frame::new()
                .inner_margin(Margin::symmetric(40, 14))
                .show(ui, |ui| {
                    render_footer(ui, &colors, state, &mut actions);
                });
        });

    actions
}

// ============================================================================
// Internal Step Renderers
// ============================================================================

fn paint_divider(ui: &mut Ui, colors: &ObColors) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
    ui.painter()
        .rect_filled(rect, CornerRadius::ZERO, colors.line);
}

fn render_top_bar(ui: &mut Ui, colors: &ObColors, state: &mut OnboardingState) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Freefall")
                .font(FontId::proportional(19.0))
                .strong()
                .color(colors.ink),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if state.a11y.recording {
                let progress_label = state.flow.progress_label();
                state.a11y.record_label(progress_label);
            }
            egui::Frame::new()
                .fill(colors.card)
                .stroke(Stroke::new(1.0, colors.line))
                .corner_radius(CornerRadius::same(18))
                .inner_margin(Margin::same(3))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(2.0, 0.0);
                        for &tab in OnboardingTab::ALL {
                            let current = state.flow.step().tab() == Some(tab);
                            let done = state
                                .flow
                                .step()
                                .tab()
                                .map(|active| tab < active)
                                .unwrap_or(true);
                            let pill_fill = if current {
                                colors.action
                            } else {
                                Color32::TRANSPARENT
                            };
                            let fg = if current {
                                colors.action_text
                            } else {
                                colors.ink2
                            };
                            let pill_text = if done && !current {
                                format!("✓  {}", tab.name())
                            } else {
                                format!("{}  {}", tab.number(), tab.name())
                            };
                            egui::Frame::new()
                                .fill(pill_fill)
                                .corner_radius(CornerRadius::same(14))
                                .inner_margin(Margin::symmetric(12, 5))
                                .show(ui, |ui| {
                                    let mut rt = RichText::new(pill_text)
                                        .font(FontId::proportional(13.0))
                                        .color(fg);
                                    if current {
                                        rt = rt.strong();
                                    }
                                    ui.label(rt);
                                });
                        }
                    });
                });
        });
    });
}

fn render_agent_step(
    ui: &mut Ui,
    colors: &ObColors,
    state: &mut OnboardingState,
    actions: &mut Vec<OnboardingAction>,
) {
    for opt in &state.agent_options {
        let selected = state.selected_agent == opt.id;
        if ob_choice_card(
            ui,
            colors,
            &opt.icon,
            &opt.title,
            &opt.line,
            opt.footnote.as_deref(),
            selected,
            opt.enabled,
            &mut state.a11y,
        )
        .clicked()
        {
            state.selected_agent = opt.id.clone();
            actions.push(OnboardingAction::SetAgentChoice(opt.id.clone()));
        }
        ui.add_space(8.0);
    }

    if state.first_look_allowed() {
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            let label = format!("Try \u{201C}{INSTANT_DEMO_TEXT}\u{201D} first (dry run)");
            let running = matches!(state.first_look_state, DemoRunState::Running { .. });
            if ob_text_button(
                ui,
                colors,
                &label,
                true,
                !running,
                FIRST_LOOK_HINT,
                &mut state.a11y,
            )
            .clicked()
            {
                actions.push(OnboardingAction::RunInstantFirstLook);
            }
            if let Some(line) = state.first_look_line() {
                ui.label(
                    RichText::new(line)
                        .font(FontId::proportional(12.5))
                        .color(colors.ink2),
                );
            }
        });
    }
}

fn render_disclosure_card(
    ui: &mut Ui,
    colors: &ObColors,
    state: &mut OnboardingState,
    actions: &mut Vec<OnboardingAction>,
) {
    // Disclosure box with 4px left accent bar
    let card_resp = egui::Frame::new()
        .fill(colors.card)
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin {
            left: 20,
            right: 16,
            top: 14,
            bottom: 14,
        })
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            if state.a11y.recording {
                state.a11y.record_label(state.disclosure_text.clone());
            }
            ui.label(
                RichText::new(&state.disclosure_text)
                    .font(FontId::proportional(15.0))
                    .strong()
                    .color(colors.ink),
            );
        })
        .response;
    let bar_rect = Rect::from_min_max(
        Pos2::new(card_resp.rect.left() + 6.0, card_resp.rect.top() + 12.0),
        Pos2::new(card_resp.rect.left() + 10.0, card_resp.rect.bottom() - 12.0),
    );
    ui.painter()
        .rect_filled(bar_rect, CornerRadius::same(2), colors.action);

    ui.add_space(8.0);
    ui.label(
        RichText::new(ON_DEVICE_SPEECH_NOTE)
            .font(FontId::proportional(12.5))
            .color(colors.ink2),
    );

    if let Some(new_line) = &state.disclosure_new_line {
        ui.add_space(6.0);
        ui.label(
            RichText::new(format!("! {new_line}"))
                .font(FontId::proportional(13.5))
                .strong()
                .color(colors.ink),
        );
    }

    ui.add_space(10.0);
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("Share")
                .font(FontId::proportional(13.0))
                .strong()
                .color(colors.ink2),
        );
        ui.add_space(6.0);
        let mut mode = state.capture_mode;
        if ob_segments(
            ui,
            colors,
            "Share",
            &[
                (CaptureMode::Screen, "Whole screen"),
                (CaptureMode::App, "Private mode: one app"),
            ],
            &mut mode,
            true,
            &mut state.a11y,
        ) {
            state.capture_mode = mode;
            actions.push(OnboardingAction::SetCaptureMode(mode));
        }
    });

    ui.add_space(6.0);
    if state.capture_mode == CaptureMode::App {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("App to share")
                    .font(FontId::proportional(13.0))
                    .strong()
                    .color(colors.ink2),
            );
            ui.add_space(6.0);
            if state.a11y.recording {
                state.a11y.record_control(
                    "App to share in Private mode",
                    "Only this app's windows are sent. The rest is blacked out.",
                    Some(state.private_app.clone()),
                );
            }
            if state.is_static {
                let placeholder = state.private_app.is_empty();
                let label = if placeholder {
                    "Pick an app"
                } else {
                    state.private_app.as_str()
                };
                ob_field_look(ui, colors, label, placeholder, false, true, 220.0);
            } else {
                let selected_label = if state.private_app.is_empty() {
                    "Pick an app"
                } else {
                    state.private_app.as_str()
                };
                let mut picked = state.private_app.clone();
                egui::ComboBox::from_id_salt("ff-onboarding-private-app")
                    .width(220.0)
                    .selected_text(selected_label)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut picked, String::new(), "Pick an app");
                        for app in &state.app_choices {
                            ui.selectable_value(&mut picked, app.clone(), app);
                        }
                    });
                if picked != state.private_app {
                    state.private_app = picked.clone();
                    actions.push(OnboardingAction::SetPrivateApp(picked));
                }
            }
        });
        ui.add_space(4.0);
        ui.label(
            RichText::new(format!("{}.", state.sending_text))
                .font(FontId::proportional(12.5))
                .color(colors.ink2),
        );
    } else {
        ui.label(
            RichText::new(format!(
                "{PRIVATE_MODE_HINT} Turn it on here or later in Settings > Privacy."
            ))
            .font(FontId::proportional(12.5))
            .color(colors.ink2),
        );
    }
}

fn render_share_step(
    ui: &mut Ui,
    colors: &ObColors,
    state: &mut OnboardingState,
    actions: &mut Vec<OnboardingAction>,
) {
    render_disclosure_card(ui, colors, state, actions);
}

fn render_permissions_step(
    ui: &mut Ui,
    colors: &ObColors,
    state: &mut OnboardingState,
    actions: &mut Vec<OnboardingAction>,
) {
    let optional: &[usize] = if state.drive_or_live {
        &[]
    } else {
        &[OnboardingPermission::InputMonitoring.index()]
    };
    let focus = PermissionFocus::rows(&state.grants, optional);

    for (idx, &perm) in OnboardingPermission::ALL.iter().enumerate() {
        let info = perm.info();
        if focus[idx] == PermissionFocus::Done {
            // Folded granted row
            if state.a11y.recording {
                state.a11y.record_label(format!("{}: allowed", info.name));
            }
            egui::Frame::new()
                .fill(colors.card)
                .stroke(Stroke::new(1.5, colors.ok))
                .corner_radius(CornerRadius::same(12))
                .inner_margin(Margin::symmetric(14, 8))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(info.icon)
                                .font(FontId::proportional(11.5))
                                .strong()
                                .color(colors.ink2),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(info.name)
                                .font(FontId::proportional(14.0))
                                .strong()
                                .color(colors.ink),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ob_status_tag(ui, colors, true, "Allowed", "Not yet");
                        });
                    });
                });
        } else {
            let current = focus[idx] == PermissionFocus::Current;
            let is_mic = perm == OnboardingPermission::Microphone;
            let btn_label = if is_mic && state.mic_status == MicPermissionStatus::NotDetermined {
                "Allow"
            } else {
                "Open Settings"
            };
            let btn_hint = if btn_label == "Allow" {
                "The OS asks you once"
            } else {
                info.settings_hint
            };

            if state.a11y.recording {
                state
                    .a11y
                    .record_label(format!("{}: not allowed yet", info.name));
            }

            egui::Frame::new()
                .fill(if current { colors.card_on } else { colors.card })
                .stroke(Stroke::new(
                    if current { 2.0 } else { 1.0 },
                    if current { colors.action } else { colors.line },
                ))
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::same(14))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let (icon_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(38.0), Sense::hover());
                        ui.painter()
                            .rect_filled(icon_rect, CornerRadius::same(10), colors.surface);
                        ui.painter().text(
                            icon_rect.center(),
                            Align2::CENTER_CENTER,
                            info.icon,
                            FontId::proportional(11.5),
                            colors.ink,
                        );
                        ui.add_space(6.0);
                        ui.vertical(|ui| {
                            ui.label(
                                RichText::new(info.name)
                                    .font(FontId::proportional(15.5))
                                    .strong()
                                    .color(colors.ink),
                            );
                            ui.label(
                                RichText::new(info.why)
                                    .font(FontId::proportional(12.5))
                                    .color(colors.ink2),
                            );
                            if is_mic && let Some(note) = state.mic_note() {
                                ui.label(
                                    RichText::new(note)
                                        .font(FontId::proportional(12.5))
                                        .strong()
                                        .color(colors.ink),
                                );
                            }
                        });
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let enabled = !(is_mic && state.mic_requesting);
                            let resp = if current {
                                ob_primary_button(
                                    ui,
                                    colors,
                                    btn_label,
                                    enabled,
                                    btn_hint,
                                    &mut state.a11y,
                                )
                            } else {
                                ob_secondary_button(
                                    ui,
                                    colors,
                                    btn_label,
                                    enabled,
                                    btn_hint,
                                    &mut state.a11y,
                                )
                            };
                            if resp.clicked() {
                                if is_mic && state.mic_status == MicPermissionStatus::NotDetermined
                                {
                                    actions.push(OnboardingAction::RequestMicrophonePermission);
                                } else {
                                    actions.push(OnboardingAction::OpenPermissionSettings {
                                        permission: perm,
                                        pane: info.pane,
                                    });
                                }
                            }
                            ui.add_space(8.0);
                            ob_status_tag(
                                ui,
                                colors,
                                false,
                                "Allowed",
                                if current { "Next" } else { "Not yet" },
                            );
                        });
                    });
                });
        }
        ui.add_space(8.0);
    }

    if !state.all_needed_granted() {
        ui.add_space(4.0);
        ui.label(
            RichText::new(
                "Not now? Continue, and turn them on later in Settings > Privacy. If the OS asks to quit and reopen, setup comes back here.",
            )
            .font(FontId::proportional(12.5))
            .color(colors.ink2),
        );
    }
}

fn render_voice_step(
    ui: &mut Ui,
    colors: &ObColors,
    state: &mut OnboardingState,
    actions: &mut Vec<OnboardingAction>,
) {
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("Hold")
                .font(FontId::proportional(16.0))
                .strong()
                .color(colors.ink),
        );
        ob_keycap(ui, colors, &state.talk_shortcut_display, false);
        ui.label(
            RichText::new("to talk, in any app.")
                .font(FontId::proportional(16.0))
                .strong()
                .color(colors.ink),
        );
    });
    if state.a11y.recording {
        state.a11y.record_label(format!(
            "Hold {} to talk, in any app. Change it in Settings > Shortcuts.",
            state.talk_shortcut_display
        ));
    }

    ui.add_space(12.0);
    ui.label(
        RichText::new("Speech to text")
            .font(FontId::proportional(15.0))
            .strong()
            .color(colors.ink),
    );
    state.a11y.record_label("Speech to text");
    ui.add_space(6.0);

    egui::Frame::new()
        .fill(colors.card)
        .stroke(Stroke::new(1.0, colors.line))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            for (idx, model) in state.speech_models.iter().enumerate() {
                if idx > 0 {
                    paint_divider(ui, colors);
                    ui.add_space(8.0);
                }
                let in_use = state.selected_speech_model == model.id
                    && matches!(model.status, SpeechInstallStatus::Ready);
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(&model.name)
                                    .font(FontId::proportional(14.0))
                                    .strong()
                                    .color(colors.ink),
                            );
                            ui.label(
                                RichText::new(&model.size_label)
                                    .font(FontId::proportional(12.5))
                                    .color(colors.ink2),
                            );
                        });
                        match &model.status {
                            SpeechInstallStatus::Downloading(p) => {
                                ui.horizontal(|ui| {
                                    ob_progress_bar(ui, colors, *p, 180.0);
                                    ui.label(
                                        RichText::new(format!(
                                            "Downloading {}%",
                                            (*p * 100.0) as u32
                                        ))
                                        .font(FontId::monospace(12.0))
                                        .color(colors.ink2),
                                    );
                                });
                            }
                            SpeechInstallStatus::Failed(why) => {
                                ui.label(
                                    RichText::new(why)
                                        .font(FontId::proportional(12.5))
                                        .color(colors.ink),
                                );
                            }
                            _ => {
                                ui.label(
                                    RichText::new(&model.note)
                                        .font(FontId::proportional(12.5))
                                        .color(colors.ink2),
                                );
                            }
                        }
                    });
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if in_use {
                            ob_status_tag(ui, colors, true, "In use", "Off");
                        } else {
                            let label = match model.status {
                                SpeechInstallStatus::Ready => "Use",
                                SpeechInstallStatus::Downloading(_) => "Downloading",
                                _ => "Download",
                            };
                            let enabled =
                                !matches!(model.status, SpeechInstallStatus::Downloading(_));
                            if ob_secondary_button(
                                ui,
                                colors,
                                label,
                                enabled,
                                "Select or download this local speech model.",
                                &mut state.a11y,
                            )
                            .clicked()
                            {
                                state.selected_speech_model = model.id.clone();
                                actions.push(OnboardingAction::SetSpeechModel(model.id.clone()));
                            }
                        }
                    });
                });
                ui.add_space(6.0);
            }
        });

    ui.add_space(6.0);
    let speech_note = if state.selected_speech_model.is_empty() {
        "Nothing downloads until you pick a model. You can continue without one and pick it later in Settings > Voice."
    } else {
        "Your voice stays on this device. The text of what you say still goes to your selected agent."
    };
    ui.label(
        RichText::new(speech_note)
            .font(FontId::proportional(12.5))
            .color(colors.ink2),
    );
}

fn render_practice_step(
    ui: &mut Ui,
    colors: &ObColors,
    state: &mut OnboardingState,
    actions: &mut Vec<OnboardingAction>,
) {
    ui.horizontal_wrapped(|ui| {
        let label = if state.guide == GuidePhase::Idle {
            "▶ Show me"
        } else {
            "▶ Run again"
        };
        if ob_secondary_button(
            ui,
            colors,
            label,
            !state.guide.running(),
            "Searches a practice directory in the picture above. Nothing on your computer is touched.",
            &mut state.a11y,
        )
        .clicked()
        {
            state.start_guide();
            actions.push(OnboardingAction::StartPracticeGuide);
        }
        ui.label(
            RichText::new(state.guide.caption())
                .font(FontId::proportional(14.0))
                .color(colors.ink2),
        );
        if state.a11y.recording {
            state
                .a11y
                .record_label(format!("Practice: {}", state.guide.caption()));
        }
    });

    ui.add_space(8.0);
    ui.horizontal_wrapped(|ui| {
        let dry_label = if state.has_api_key {
            "Or try a dry run on your own screen".to_owned()
        } else {
            format!("Or try \u{201C}{INSTANT_DEMO_TEXT}\u{201D} on your screen")
        };
        let can_send = state.flow.may_send(state.facts())
            && !matches!(state.demo, DemoRunState::Running { .. });
        if ob_text_button(
            ui,
            colors,
            &dry_label,
            true,
            can_send,
            "Dry run: looks and plans on your real screen, and clicks nothing. Uses the model you picked.",
            &mut state.a11y,
        )
        .clicked()
        {
            actions.push(OnboardingAction::RunDryRun {
                instant: !state.has_api_key,
            });
        }
        if let Some(line) = state.demo_line() {
            ui.label(
                RichText::new(line)
                    .font(FontId::proportional(12.5))
                    .color(colors.ink2),
            );
        }
    });

    ui.add_space(10.0);
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("Mode")
                .font(FontId::proportional(13.0))
                .strong()
                .color(colors.ink2),
        );
        ui.add_space(6.0);
        let mut mode = state.mode;
        if ob_segments(
            ui,
            colors,
            "Mode",
            &[
                (InputMode::Background, "Background: acts for you"),
                (InputMode::Guide, "Guide: points, you click"),
            ],
            &mut mode,
            true,
            &mut state.a11y,
        ) {
            state.mode = mode;
            actions.push(OnboardingAction::SetInputMode(mode));
        }
    });

    ui.add_space(10.0);
    render_safety_rows(ui, colors, state);

    ui.add_space(10.0);
    egui::Frame::new()
        .fill(colors.card)
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            let mut launch = state.launch_at_login;
            if ob_switch(
                ui,
                colors,
                "Open at login",
                state.launch_note.as_deref(),
                &mut launch,
                "Starts automatically when you log in",
                &mut state.a11y,
            ) {
                state.launch_at_login = launch;
                actions.push(OnboardingAction::SetLaunchAtLogin(launch));
            }
            ui.add_space(8.0);
            let mut mem = state.memory_enabled;
            if ob_switch(
                ui,
                colors,
                "Remember my recent tasks",
                Some("Kept locally. A short summary goes with each request."),
                &mut mem,
                "Memory of your recent tasks and stated preferences",
                &mut state.a11y,
            ) {
                state.memory_enabled = mem;
                actions.push(OnboardingAction::SetMemoryEnabled(mem));
            }
        });

    ui.add_space(10.0);
    render_open_line(ui, colors, state);
}

fn render_safety_rows(ui: &mut Ui, colors: &ObColors, state: &mut OnboardingState) {
    ui.horizontal(|ui| {
        ob_keycap(ui, colors, "esc", true);
        ob_keycap(ui, colors, "esc", true);
        ui.add_space(6.0);
        ui.label(
            RichText::new("Press Esc twice to stop everything, any time.")
                .font(FontId::proportional(13.5))
                .strong()
                .color(colors.ink),
        );
    });
    state
        .a11y
        .record_label("Press Escape twice to stop everything, any time.");

    ui.add_space(4.0);
    let risky_text = if state.confirm_risky {
        "It asks first before sends, deletes, purchases, payments and passwords."
    } else {
        "Asking first is off. Turn it on in Settings > Safety."
    };
    ui.horizontal(|ui| {
        ob_status_tag(ui, colors, state.confirm_risky, "Guard", "Off");
        ui.add_space(6.0);
        ui.label(
            RichText::new(risky_text)
                .font(FontId::proportional(13.5))
                .strong()
                .color(colors.ink),
        );
    });
    state.a11y.record_label(risky_text);
}

fn render_open_line(ui: &mut Ui, colors: &ObColors, state: &mut OnboardingState) {
    ui.horizontal_wrapped(|ui| {
        if let Some(shortcut) = &state.open_shortcut_display {
            ob_keycap(ui, colors, shortcut, false);
            ui.label(
                RichText::new("opens the command box from any app.")
                    .font(FontId::proportional(13.5))
                    .strong()
                    .color(colors.ink),
            );
            if state.a11y.recording {
                state
                    .a11y
                    .record_label(format!("Press {shortcut} to open from any app."));
            }
        } else {
            ui.label(
                RichText::new(FALLBACK_OPEN_LINE)
                    .font(FontId::proportional(13.5))
                    .strong()
                    .color(colors.ink),
            );
            state.a11y.record_label(FALLBACK_OPEN_LINE);
        }
    });
    if let Some(note) = &state.open_shortcut_note {
        ui.label(
            RichText::new(format!("⚠ {note}"))
                .font(FontId::proportional(12.5))
                .color(colors.ink),
        );
    }
}

fn render_footer(
    ui: &mut Ui,
    colors: &ObColors,
    state: &mut OnboardingState,
    actions: &mut Vec<OnboardingAction>,
) {
    let no_kb_focus = !ui.ctx().egui_wants_keyboard_input();
    let esc_pressed = no_kb_focus && ui.input(|i| i.key_pressed(Key::Escape));
    let enter_pressed = no_kb_focus && ui.input(|i| i.key_pressed(Key::Enter));

    ui.horizontal(|ui| {
        if state.flow.can_go_back() {
            let clicked = ob_text_button(
                ui,
                colors,
                "‹ Back",
                false,
                true,
                "Goes to the previous step. Esc also goes back.",
                &mut state.a11y,
            )
            .clicked();
            if (clicked || esc_pressed) && state.flow.back() {
                state.remember_step(state.flow.step());
                actions.push(OnboardingAction::StepChanged(state.flow.step()));
            }
        }

        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let title = state.primary_title();
            let enabled = state.primary_enabled();
            let hint = format!("{}. Return also does this.", state.primary_hint());
            let clicked =
                ob_primary_button(ui, colors, title, enabled, &hint, &mut state.a11y).clicked();
            if clicked || (enter_pressed && enabled) {
                actions.extend(state.trigger_primary());
            }

            if state.flow.can_skip() {
                ui.add_space(6.0);
                let skip_hint = state.skip_hint();
                if ob_text_button(ui, colors, "Skip", false, true, &skip_hint, &mut state.a11y)
                    .clicked()
                {
                    let facts = state.facts();
                    if state.flow.skip(facts) {
                        state.remember_step(state.flow.step());
                        actions.push(OnboardingAction::StepChanged(state.flow.step()));
                    }
                }
            }

            if let Some(note) = state.footer_note() {
                ui.add_space(8.0);
                ui.label(
                    RichText::new(note)
                        .font(FontId::proportional(13.0))
                        .color(colors.ink2),
                );
            }
        });
    });
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wcag_aa_contrast_passes_all_pairs_and_sky_bands() {
        assert_eq!(verify_wcag_aa(), Ok(()));
        assert!(wcag_contrast(0xFFFFFF, 0x000000) > 20.9);
        assert!((wcag_contrast(0x15171C, 0x15171C) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn onboarding_flow_enforces_disclosure_and_permission_gates() {
        let mut flow = OnboardingFlow::default();
        assert_eq!(flow.step(), OnboardingStep::Agent);
        assert!(!flow.can_go_back());
        assert!(flow.can_skip());
        assert_eq!(
            flow.skip_target(OnboardingFacts::default()),
            Some(OnboardingStep::Share)
        );

        // Skip from Agent lands on Share (never past the disclosure gate).
        assert!(flow.skip(OnboardingFacts::default()));
        assert_eq!(flow.step(), OnboardingStep::Share);
        assert!(!flow.can_skip());
        assert!(!flow.may_send(OnboardingFacts::default()));

        // Cannot advance past Share without consent.
        assert!(!flow.next(OnboardingFacts::new(false, false)));
        assert_eq!(flow.step(), OnboardingStep::Share);

        // With consent covered, moves to Permissions; now may_send is true.
        let consent_only = OnboardingFacts::new(true, false);
        assert!(flow.next(consent_only));
        assert_eq!(flow.step(), OnboardingStep::Permissions);
        assert!(flow.may_send(consent_only));
        assert!(!flow.can_skip());

        // Permissions allows Continue even if not all granted yet.
        assert!(flow.next(consent_only));
        assert_eq!(flow.step(), OnboardingStep::Voice);
        assert!(flow.can_skip());
        assert_eq!(
            flow.skip_target(consent_only),
            Some(OnboardingStep::Practice)
        );

        // Skip on Voice lands on Practice.
        assert!(flow.skip(consent_only));
        assert_eq!(flow.step(), OnboardingStep::Practice);
        assert!(flow.can_finish(consent_only));
        assert!(!flow.can_finish(OnboardingFacts::new(false, true)));

        // Final next marks flow finished.
        assert!(flow.next(consent_only));
        assert!(flow.finished());
        assert!(!flow.can_go_back());
        assert!(!flow.can_continue(consent_only));
    }

    #[test]
    fn flow_passes_over_permissions_when_already_granted() {
        let mut flow = OnboardingFlow::new(OnboardingStep::Agent);
        let all_ready = OnboardingFacts::new(true, true);
        assert!(flow.next(all_ready));
        assert_eq!(flow.step(), OnboardingStep::Share);
        // Leaving Share with all permissions granted skips directly to Voice,
        // while still recording Permissions as seen so Finish succeeds.
        assert!(flow.next(all_ready));
        assert_eq!(flow.step(), OnboardingStep::Voice);
        assert!(flow.seen().contains(&OnboardingStep::Permissions));
        assert!(flow.can_finish(all_ready));
    }

    #[test]
    fn resume_respects_gates_and_restores_step() {
        let no_consent = OnboardingFacts::new(false, false);
        let resumed = OnboardingFlow::resume(Some("practice"), no_consent);
        assert_eq!(resumed.step(), OnboardingStep::Share);

        let with_consent = OnboardingFacts::new(true, false);
        let resumed = OnboardingFlow::resume(Some("voice"), with_consent);
        assert_eq!(resumed.step(), OnboardingStep::Voice);
        assert!(resumed.seen().contains(&OnboardingStep::Share));
        assert!(resumed.seen().contains(&OnboardingStep::Permissions));

        let unknown = OnboardingFlow::resume(Some("nonexistent"), with_consent);
        assert_eq!(unknown.step(), OnboardingStep::Agent);
    }

    #[test]
    fn first_look_only_allowed_for_local_loopback_auto_started_brain() {
        assert!(OnboardingFlow::first_look_allowed(
            true,
            "http://127.0.0.1:8765",
            false
        ));
        assert!(OnboardingFlow::first_look_allowed(
            true,
            "http://localhost:8080/api",
            false
        ));
        assert!(OnboardingFlow::first_look_allowed(
            true,
            "http://[::1]:8765",
            false
        ));
        assert!(!OnboardingFlow::first_look_allowed(
            false,
            "http://127.0.0.1:8765",
            false
        ));
        assert!(!OnboardingFlow::first_look_allowed(
            true,
            "http://127.0.0.1:8765",
            true
        ));
        assert!(!OnboardingFlow::first_look_allowed(
            true,
            "https://api.openai.com",
            false
        ));
        assert!(!OnboardingFlow::first_look_allowed(true, "", false));
    }

    #[test]
    fn permissions_needed_and_focus_folding() {
        assert_eq!(OnboardingPermission::needed(false).len(), 3);
        assert_eq!(OnboardingPermission::needed(true).len(), 4);

        let three_granted = [true, true, true, false];
        assert!(OnboardingPermission::all_needed_granted(
            &three_granted,
            false
        ));
        assert!(!OnboardingPermission::all_needed_granted(
            &three_granted,
            true
        ));

        // Optional index 3 stays Waiting while required index 1 is Current.
        let grants = [true, false, false, false];
        assert_eq!(
            PermissionFocus::rows(&grants, &[3]),
            vec![
                PermissionFocus::Done,
                PermissionFocus::Current,
                PermissionFocus::Waiting,
                PermissionFocus::Waiting,
            ]
        );

        // Once all required permissions are granted, the optional one becomes Current.
        assert_eq!(
            PermissionFocus::rows(&three_granted, &[3]),
            vec![
                PermissionFocus::Done,
                PermissionFocus::Done,
                PermissionFocus::Done,
                PermissionFocus::Current,
            ]
        );
    }

    #[test]
    fn practice_guide_advances_through_full_script() {
        let mut state = OnboardingState::default();
        assert_eq!(state.guide, GuidePhase::Idle);
        assert_eq!(state.guide.query(), "");
        assert_eq!(state.guide.result_text(), "No search yet");

        state.start_guide();
        assert_eq!(state.guide, GuidePhase::Asked);
        assert!(state.guide.running());

        let step = GuidePhase::step_duration_secs(false);
        assert!(state.advance_guide(step));
        assert_eq!(state.guide, GuidePhase::ClickField);
        assert_eq!(
            PracticeStageGeometry::drop_target(state.guide),
            PracticeStageGeometry::FIELD_TARGET
        );

        assert!(state.advance_guide(step));
        assert_eq!(state.guide, GuidePhase::Typing);
        assert_eq!(state.guide.query(), "Jev");

        assert!(state.advance_guide(step));
        assert_eq!(state.guide, GuidePhase::PressSearch);
        assert_eq!(
            PracticeStageGeometry::drop_target(state.guide),
            PracticeStageGeometry::SEARCH_TARGET
        );

        assert!(state.advance_guide(step));
        assert_eq!(state.guide, GuidePhase::Done);
        assert!(!state.guide.running());
        assert_eq!(state.guide.result_text(), "Results for Jev: Jev Lindqvist");
    }

    #[test]
    fn private_mode_requires_selected_app_before_primary_is_enabled() {
        let mut state = OnboardingState {
            flow: OnboardingFlow::walked(OnboardingStep::Share),
            capture_mode: CaptureMode::App,
            private_app: String::new(),
            ..OnboardingState::default()
        };
        assert!(!state.primary_enabled());
        assert!(!state.instant_primary_enabled());
        assert!(state.trigger_primary().is_empty());
        assert!(state.complete_instant_card().is_empty());

        state.private_app = "Browser".to_owned();
        assert!(state.primary_enabled());
        assert!(state.instant_primary_enabled());

        let actions = state.trigger_primary();
        assert!(actions.contains(&OnboardingAction::AcceptDisclosure));
        assert!(state.disclosure_accepted);
    }

    #[test]
    fn instant_onboarding_card_renders_cleanly_in_dark_and_light_with_a11y() {
        let ctx = egui::Context::default();
        for dark in [true, false] {
            ctx.set_theme(if dark {
                egui::Theme::Dark
            } else {
                egui::Theme::Light
            });
            let mut state = OnboardingState {
                layout_mode: OnboardingLayoutMode::InstantCard,
                a11y: AccessibilityLog::recording(),
                ..OnboardingState::default()
            };
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 760.0))),
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    let _ = show_onboarding(ui, &mut state);
                });
            });
            out.textures_delta.clear();

            let controls: Vec<&AccessibilityEntry> =
                state.a11y.entries.iter().filter(|e| e.is_control).collect();
            assert!(
                controls.len() >= 4,
                "expected interactive controls to be logged for a11y"
            );
            for ctrl in controls {
                assert!(!ctrl.label.is_empty(), "control must have non-empty label");
                assert!(
                    ctrl.hint.as_deref().is_some_and(|h| !h.is_empty()),
                    "control `{}` must have non-empty hint",
                    ctrl.label
                );
            }
        }
    }

    #[test]
    fn guided_onboarding_renders_all_five_steps_and_static_mode() {
        let ctx = egui::Context::default();
        for &step in OnboardingStep::ALL {
            for is_static in [false, true] {
                let mut state = OnboardingState {
                    layout_mode: OnboardingLayoutMode::GuidedSteps,
                    flow: OnboardingFlow::walked(step),
                    disclosure_accepted: step > OnboardingStep::Share,
                    capture_mode: if step == OnboardingStep::Share {
                        CaptureMode::App
                    } else {
                        CaptureMode::Screen
                    },
                    is_static,
                    a11y: AccessibilityLog::recording(),
                    ..OnboardingState::default()
                };
                if step == OnboardingStep::Practice {
                    state.guide = GuidePhase::Typing;
                }
                let input = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, ONBOARDING_WINDOW_SIZE)),
                    ..Default::default()
                };
                let mut out = ctx.run_ui(input, |ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let _ = show_onboarding(ui, &mut state);
                    });
                });
                out.textures_delta.clear();
                assert!(
                    !state.a11y.entries.is_empty(),
                    "step {step:?} (static={is_static}) should emit accessibility entries"
                );
            }
        }
    }
}
