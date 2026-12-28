//! Clean tucked-away Freefall-inspired settings drawer for SkyStrike in pure Rust `egui`.
//!
//! Ported from Freefall's `SettingsView.swift` (700 × 520 sidebar + grouped forms) into the
//! PWDS 2026 Dark-Studio visual language: obsidian translucent glass (`#0d1017` / `#131722`),
//! Strike Orange (`#f97316`) interactive accents, high-contrast WCAG AA typography, and zero
//! main-pill clutter.
//!
//! All OS/network side effects are emitted as typed [`SettingsAction`] values so the drawer
//! remains deterministic, pure, and headlessly testable.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use egui::{
    Align, Align2, Color32, CornerRadius, Event, Id, Key, Layout, Margin, Modifiers, Order, Pos2,
    Rect, RichText, Sense, Stroke, StrokeKind, Vec2,
};
use serde::{Deserialize, Serialize};
use skystrike_core::AgentMode;
use skystrike_voice::models::{AcceleratorMode, SpeechEngineKind};

use skystrike_core::safety::PermissionMode;

use crate::theme::{Palette, ThemeChoice};

use crate::theme::{font_body, font_display, font_mono, font_semibold, palette};

/// Default floating drawer width matching Freefall's 700 × 520 layout.
pub const DRAWER_WIDTH: f32 = 700.0;
/// Default floating drawer height matching Freefall's 700 × 520 layout.
pub const DRAWER_HEIGHT: f32 = 520.0;
/// Sidebar column width inside the settings drawer.
pub const SIDEBAR_WIDTH: f32 = 176.0;
/// Maximum character length for a single per-app note.
pub const MAX_APP_NOTE_CHARS: usize = 200;
/// Default local Whisper endpoint URL displayed in Voice privacy copy.
pub const DEFAULT_LOCAL_WHISPER_URL: &str = "http://127.0.0.1:8080/inference";
/// Minimum confirmation countdown duration in seconds.
pub const MIN_COUNTDOWN_SECS: u8 = 1;
/// Maximum confirmation countdown duration in seconds.
pub const MAX_COUNTDOWN_SECS: u8 = 10;

/// Supported API key accounts managed in the Models vault section.
pub const KEY_ACCOUNTS: &[&str] = &[
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "GROQ_API_KEY",
];

/// Supported cloud TTS voice presets.
pub const CLOUD_TTS_VOICES: &[&str] = &[
    "alloy", "ash", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer",
];

/// Supported speech-to-text language choices (`code`, `display_name`).
pub const VOICE_LANGUAGES: &[(&str, &str)] = &[
    ("", "Auto-detect"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("nl", "Dutch"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("zh", "Chinese"),
];

/// Built-in provider presets for the Brain configuration row.
pub const BRAIN_PROVIDERS: &[(&str, &str)] = &[
    ("openai", "gpt-5.4-mini"),
    ("anthropic", "claude-sonnet-4-6"),
    ("gemini", "gemini-2.5-flash"),
    ("chatgpt", "gpt-5.4"),
    ("ollama", "llama3.2:3b"),
];

/// Obsidian translucent surface palette derived from the active [`ThemeChoice`].
#[derive(Debug, Clone, Copy)]
struct DrawerChrome {
    backdrop: Color32,
    shell_fill: Color32,
    sidebar_fill: Color32,
    card_fill: Color32,
    track_fill: Color32,
    keycap_fill: Color32,
    hairline: Color32,
    hairline_strong: Color32,
    sidebar_active_fill: Color32,
    switch_off_fill: Color32,
    accent: Color32,
    accent_hi: Color32,
    accent_ink: Color32,
    sky: Color32,
    landed: Color32,
    hold: Color32,
    cutaway: Color32,
    danger_soft: Color32,
    slate_badge: Color32,
}

impl DrawerChrome {
    fn for_palette(p: &Palette, dark: bool) -> Self {
        if dark {
            Self {
                backdrop: Color32::from_rgba_unmultiplied(6, 8, 13, 152),
                shell_fill: Color32::from_rgba_unmultiplied(0x0D, 0x10, 0x17, 250),
                sidebar_fill: Color32::from_rgba_unmultiplied(0x10, 0x14, 0x1E, 250),
                card_fill: Color32::from_rgba_unmultiplied(0x13, 0x17, 0x22, 244),
                track_fill: Color32::from_rgb(0x0B, 0x0E, 0x15),
                keycap_fill: Color32::from_rgb(0x1A, 0x20, 0x2E),
                hairline: Color32::from_rgb(0x23, 0x29, 0x38),
                hairline_strong: Color32::from_rgb(0x32, 0x3A, 0x4E),
                sidebar_active_fill: Color32::from_rgba_unmultiplied(0xF9, 0x73, 0x16, 30),
                switch_off_fill: Color32::from_rgb(0x2A, 0x31, 0x42),
                accent: p.accent,
                accent_hi: Color32::from_rgb(0xFB, 0x92, 0x3C),
                accent_ink: p.accent_ink,
                sky: p.sky_accent,
                landed: p.ok_dot,
                hold: p.warn_text,
                cutaway: p.error_text,
                danger_soft: Color32::from_rgba_unmultiplied(0xDC, 0x26, 0x26, 34),
                slate_badge: Color32::from_rgb(0x47, 0x55, 0x69),
            }
        } else {
            Self {
                backdrop: Color32::from_rgba_unmultiplied(15, 23, 42, 96),
                shell_fill: Color32::from_rgba_unmultiplied(0xF8, 0xFA, 0xFC, 252),
                sidebar_fill: Color32::from_rgba_unmultiplied(0xF1, 0xF5, 0xF9, 252),
                card_fill: Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 250),
                track_fill: Color32::from_rgb(0xE2, 0xE8, 0xF0),
                keycap_fill: Color32::from_rgb(0xF1, 0xF5, 0xF9),
                hairline: Color32::from_rgb(0xD8, 0xDF, 0xEA),
                hairline_strong: Color32::from_rgb(0xBD, 0xC6, 0xD6),
                sidebar_active_fill: Color32::from_rgba_unmultiplied(0xC2, 0x41, 0x0C, 22),
                switch_off_fill: Color32::from_rgb(0xCB, 0xD5, 0xE1),
                accent: p.accent,
                accent_hi: Color32::from_rgb(0xEA, 0x58, 0x0C),
                accent_ink: p.accent_ink,
                sky: p.sky_accent,
                landed: p.ok_dot,
                hold: p.warn_text,
                cutaway: p.error_text,
                danger_soft: Color32::from_rgba_unmultiplied(0xB9, 0x1C, 0x1C, 22),
                slate_badge: Color32::from_rgb(0x64, 0x74, 0x8B),
            }
        }
    }
}

/// Sidebar panes mirroring Freefall's `SettingsView.Pane`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SettingsPane {
    #[default]
    General,
    Voice,
    Models,
    Safety,
    Shortcuts,
    Privacy,
    About,
}

impl SettingsPane {
    pub const ALL: &'static [Self] = &[
        Self::General,
        Self::Voice,
        Self::Models,
        Self::Safety,
        Self::Shortcuts,
        Self::Privacy,
        Self::About,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::General => "General",
            Self::Voice => "Voice",
            Self::Models => "Models",
            Self::Safety => "Safety",
            Self::Shortcuts => "Shortcuts",
            Self::Privacy => "Privacy",
            Self::About => "About",
        }
    }

    pub const fn glyph(self) -> &'static str {
        match self {
            Self::General => "G",
            Self::Voice => "V",
            Self::Models => "M",
            Self::Safety => "S",
            Self::Shortcuts => "K",
            Self::Privacy => "P",
            Self::About => "i",
        }
    }

    fn badge_color(self, c: &DrawerChrome) -> Color32 {
        match self {
            Self::General => c.slate_badge,
            Self::Voice => c.accent,
            Self::Models => c.sky,
            Self::Safety => c.hold,
            Self::Shortcuts => c.slate_badge,
            Self::Privacy => c.landed,
            Self::About => c.slate_badge,
        }
    }
}

/// Step-pacing speed matching Freefall's 3-stop `speed` slider (`0.0`, `0.5`, `1.0`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionSpeed {
    Careful,
    #[default]
    Balanced,
    Fast,
}

impl ExecutionSpeed {
    pub const ALL: &'static [Self] = &[Self::Careful, Self::Balanced, Self::Fast];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Careful => "Careful",
            Self::Balanced => "Balanced",
            Self::Fast => "Fast",
        }
    }

    pub const fn scalar(self) -> f32 {
        match self {
            Self::Careful => 0.0,
            Self::Balanced => 0.5,
            Self::Fast => 1.0,
        }
    }

    pub fn from_scalar(v: f32) -> Self {
        if v < 0.25 {
            Self::Careful
        } else if v < 0.75 {
            Self::Balanced
        } else {
            Self::Fast
        }
    }
}

/// On-screen buddy pointer speed (`Theme.Buddy.Speed`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointerSpeed {
    Slow,
    #[default]
    Normal,
    Fast,
}

impl PointerSpeed {
    pub const ALL: &'static [Self] = &[Self::Slow, Self::Normal, Self::Fast];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Slow => "Slow",
            Self::Normal => "Normal",
            Self::Fast => "Fast",
        }
    }
}

/// Physical mouse movement tolerance before SkyStrike yields control to the user.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointerTolerance {
    Strict,
    #[default]
    Normal,
    Relaxed,
}

impl PointerTolerance {
    pub const ALL: &'static [Self] = &[Self::Strict, Self::Normal, Self::Relaxed];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Strict => "Strict",
            Self::Normal => "Normal",
            Self::Relaxed => "Relaxed",
        }
    }

    pub const fn note(self) -> &'static str {
        match self {
            Self::Strict => "Any deliberate nudge stops the agent right away.",
            Self::Normal => "Ignores tiny desk bumps; stops as soon as you move the mouse.",
            Self::Relaxed => "Allows larger incidental pointer jitter before taking over.",
        }
    }
}

/// Screen sharing scope (`CaptureMode` in Freefall).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureScope {
    #[default]
    WholeScreen,
    SingleApp,
}

impl CaptureScope {
    pub const fn label(self) -> &'static str {
        match self {
            Self::WholeScreen => "Whole screen",
            Self::SingleApp => "Private mode: one app",
        }
    }
}

/// Connection state of the SkyStrike brain process.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrainConnectionStatus {
    Connected,
    Connecting,
    Unreachable,
    #[default]
    Off,
}

impl BrainConnectionStatus {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Connected => "Connected",
            Self::Connecting => "Connecting",
            Self::Unreachable => "Not reachable",
            Self::Off => "Not connected",
        }
    }

    fn dot_color(self, p: &Palette, c: &DrawerChrome) -> Color32 {
        match self {
            Self::Connected => c.landed,
            Self::Connecting => c.hold,
            Self::Unreachable => c.cutaway,
            Self::Off => p.weak_text,
        }
    }
}

/// Output speech synthesis engine (`SpeechSettings.Engine`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpokenVoiceEngine {
    #[default]
    System,
    OpenAi,
}

impl SpokenVoiceEngine {
    pub const fn label(self) -> &'static str {
        match self {
            Self::System => "On this PC",
            Self::OpenAi => "OpenAI (cloud)",
        }
    }
}

/// Download/availability state of a single on-device speech model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechModelState {
    Checking,
    Unavailable,
    Missing,
    Downloading(f32),
    Ready,
    Failed(String),
}

/// Display metadata + current state for an on-device speech model row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalSpeechModelEntry {
    pub id: String,
    pub name: String,
    pub size_label: String,
    pub note: String,
    pub state: SpeechModelState,
    pub removal_error: Option<String>,
}

/// Pure state machine for on-device speech model downloads (ported from `SpeechInstall.swift`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SpeechInstallState {
    pub available: bool,
    pub needs_runtime: bool,
    pub status_error: Option<String>,
    pub working_model: Option<String>,
    pub removing_model: Option<String>,
    pub models: Vec<LocalSpeechModelEntry>,
}

impl SpeechInstallState {
    /// Returns a sensible default catalog matching SkyStrike's local speech engines.
    pub fn default_catalog() -> Self {
        Self {
            available: true,
            needs_runtime: false,
            status_error: None,
            working_model: None,
            removing_model: None,
            models: vec![
                LocalSpeechModelEntry {
                    id: "parakeet:v3".into(),
                    name: "Parakeet V3 INT8".into(),
                    size_label: "640 MB".into(),
                    note: "Fast, accurate, 25 languages with automatic punctuation.".into(),
                    state: SpeechModelState::Ready,
                    removal_error: None,
                },
                LocalSpeechModelEntry {
                    id: "moonshine:base".into(),
                    name: "Moonshine Base".into(),
                    size_label: "240 MB".into(),
                    note: "Lightweight English fallback for low-VRAM devices.".into(),
                    state: SpeechModelState::Missing,
                    removal_error: None,
                },
                LocalSpeechModelEntry {
                    id: "whisper:small".into(),
                    name: "Whisper Small".into(),
                    size_label: "488 MB".into(),
                    note: "100+ languages via local Whisper server.".into(),
                    state: SpeechModelState::Missing,
                    removal_error: None,
                },
            ],
        }
    }

    /// Any model currently being downloaded or removed.
    pub fn busy_model(&self) -> Option<&str> {
        self.working_model
            .as_deref()
            .or(self.removing_model.as_deref())
    }

    /// Starts downloading `id` when idle and not already ready.
    pub fn begin_download(&mut self, id: &str) -> bool {
        if self.busy_model().is_some() || self.needs_runtime {
            return false;
        }
        let Some(entry) = self.models.iter_mut().find(|m| m.id == id) else {
            return false;
        };
        if matches!(entry.state, SpeechModelState::Ready) {
            return false;
        }
        entry.removal_error = None;
        entry.state = SpeechModelState::Downloading(0.0);
        self.working_model = Some(id.to_string());
        true
    }

    /// Advances monotonic download progress in `[0.0, 1.0]`.
    pub fn update_download_progress(&mut self, progress: f32) {
        let Some(id) = self.working_model.as_deref() else {
            return;
        };
        let clamped = progress.clamp(0.0, 1.0);
        if let Some(entry) = self.models.iter_mut().find(|m| m.id == id) {
            if let SpeechModelState::Downloading(prev) = entry.state
                && clamped < prev
            {
                return;
            }
            entry.state = SpeechModelState::Downloading(clamped);
        }
    }

    /// Marks the active download finished (`ok = true` -> `Ready`, else `Failed`).
    pub fn finish_download(&mut self, ok: bool, error: Option<String>) -> Option<String> {
        let id = self.working_model.take()?;
        if let Some(entry) = self.models.iter_mut().find(|m| m.id == id) {
            if ok {
                entry.state = SpeechModelState::Ready;
                return Some(id);
            }
            entry.state = SpeechModelState::Failed(
                error.unwrap_or_else(|| "The download stopped. Try again.".into()),
            );
        }
        None
    }

    /// Cancels an active download and returns the model to `Missing`.
    pub fn cancel_download(&mut self) -> Option<String> {
        let id = self.working_model.take()?;
        if let Some(entry) = self.models.iter_mut().find(|m| m.id == id) {
            entry.state = SpeechModelState::Missing;
        }
        Some(id)
    }

    /// Marks a ready model removed from disk.
    pub fn mark_removed(&mut self, id: &str) {
        if self.working_model.as_deref() == Some(id) {
            return;
        }
        if self.removing_model.as_deref() == Some(id) {
            self.removing_model = None;
        }
        if let Some(entry) = self.models.iter_mut().find(|m| m.id == id) {
            entry.state = SpeechModelState::Missing;
            entry.removal_error = None;
        }
    }

    /// Looks up display metadata for `id`.
    pub fn find(&self, id: &str) -> Option<&LocalSpeechModelEntry> {
        self.models.iter().find(|m| m.id == id)
    }
}

/// Audio input device listed in the Voice microphone picker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioInputDevice {
    pub uid: String,
    pub name: String,
}

/// Output TTS voice entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputVoiceOption {
    pub id: String,
    pub name: String,
}

/// Resolves a saved microphone UID against currently attached devices.
pub fn resolve_microphone<'a>(
    uid: Option<&str>,
    devices: &'a [AudioInputDevice],
) -> Option<&'a AudioInputDevice> {
    let target = uid.filter(|u| !u.is_empty())?;
    devices.iter().find(|d| d.uid == target)
}

/// ChatGPT / Codex CLI sign-in detection status (`ChatGPTPlan.SignIn`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatGptSignIn {
    #[default]
    Unchecked,
    ChatGpt,
    ApiKey,
    SignedOut,
    Missing,
    Unknown,
}

impl ChatGptSignIn {
    pub const fn is_usable(self) -> bool {
        matches!(self, Self::ChatGpt)
    }

    pub const fn can_sign_in(self) -> bool {
        matches!(self, Self::SignedOut | Self::ApiKey | Self::Unknown)
    }

    pub const fn summary(self) -> &'static str {
        match self {
            Self::Unchecked => "Not checked yet.",
            Self::ChatGpt => "Signed in with ChatGPT via Codex CLI.",
            Self::ApiKey => "Codex CLI is using an API key, not a ChatGPT sign-in.",
            Self::SignedOut => "Codex CLI is installed, not signed in.",
            Self::Missing => "Codex CLI was not found on this PC.",
            Self::Unknown => "Could not read Codex CLI sign-in status.",
        }
    }
}

/// Interactive state of the `Sign in with ChatGPT` flow.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatGptSignInFlow {
    #[default]
    Idle,
    Waiting {
        page_url: Option<String>,
    },
    Failed(String),
}

/// Draft state for replacing or entering a secret API key.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KeychainDraft {
    pub value: String,
    pub replacing: bool,
    pub save_failed: bool,
}

impl KeychainDraft {
    pub fn begin_replacement(&mut self) {
        self.replacing = true;
        self.save_failed = false;
        self.value.clear();
    }

    pub fn can_save(&self) -> bool {
        !self.value.trim().is_empty()
    }

    pub fn reset(&mut self) {
        self.value.clear();
        self.replacing = false;
        self.save_failed = false;
    }
}

/// Modifier flags for a global keyboard shortcut.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShortcutModifiers {
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
    pub win: bool,
}

impl ShortcutModifiers {
    pub const NONE: Self = Self {
        ctrl: false,
        alt: false,
        shift: false,
        win: false,
    };

    pub const CTRL: Self = Self {
        ctrl: true,
        alt: false,
        shift: false,
        win: false,
    };

    pub const CTRL_SHIFT: Self = Self {
        ctrl: true,
        alt: false,
        shift: true,
        win: false,
    };

    pub const fn is_empty(self) -> bool {
        !self.ctrl && !self.alt && !self.shift && !self.win
    }

    /// True when at least one non-Shift modifier (`Ctrl`, `Alt`, `Win`) is held.
    pub const fn has_strong_modifier(self) -> bool {
        self.ctrl || self.alt || self.win
    }

    pub fn from_egui(m: Modifiers) -> Self {
        Self {
            ctrl: m.ctrl,
            alt: m.alt,
            shift: m.shift,
            win: m.mac_cmd || (m.command && !m.ctrl),
        }
    }
}

/// A pure, serializable global keyboard shortcut (ported from `Shortcuts.swift`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Shortcut {
    pub key: String,
    pub modifiers: ShortcutModifiers,
}

impl Shortcut {
    pub fn new(key: impl Into<String>, modifiers: ShortcutModifiers) -> Self {
        Self {
            key: key.into(),
            modifiers,
        }
    }

    /// Default push-to-talk chord: `Ctrl+Space`.
    pub fn default_talk() -> Self {
        Self::new("Space", ShortcutModifiers::CTRL)
    }

    /// Default command-box toggle chord: `Ctrl+Shift+Space`.
    pub fn default_open() -> Self {
        Self::new("Space", ShortcutModifiers::CTRL_SHIFT)
    }

    /// True for `F1`..=`F20`.
    pub fn is_function_key(&self) -> bool {
        self.key
            .strip_prefix('F')
            .and_then(|n| n.parse::<u8>().ok())
            .is_some_and(|n| (1..=20).contains(&n))
    }

    /// True when this shortcut uses the `Esc` key.
    pub fn is_escape(&self) -> bool {
        self.key.eq_ignore_ascii_case("Esc") || self.key.eq_ignore_ascii_case("Escape")
    }

    /// Human-readable display label (e.g. `"Ctrl+Space"`, `"Ctrl+Shift+Space"`).
    pub fn display(&self) -> String {
        let mut out = String::with_capacity(self.key.len() + 20);
        if self.modifiers.ctrl {
            out.push_str("Ctrl+");
        }
        if self.modifiers.alt {
            out.push_str("Alt+");
        }
        if self.modifiers.shift {
            out.push_str("Shift+");
        }
        if self.modifiers.win {
            out.push_str("Win+");
        }
        out.push_str(&self.key);
        out
    }
}

/// Which editable shortcut slot is being configured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShortcutSlot {
    Talk,
    OpenCommandBox,
    ExtraStop,
}

/// Conflict check outcome for a candidate keyboard shortcut.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShortcutConflict {
    pub message: String,
    pub blocking: bool,
}

/// Validates a candidate shortcut against SkyStrike's safety rules and reserved OS chords.
///
/// Blocking conflicts refuse saving the shortcut; non-blocking conflicts display an amber
/// warning while still allowing the user to keep the binding.
pub fn check_shortcut_conflict(
    candidate: &Shortcut,
    others: &[&Shortcut],
) -> Option<ShortcutConflict> {
    if candidate.is_escape() {
        return Some(ShortcutConflict {
            message: "Esc is kept for stopping: Esc twice always stops everything.".into(),
            blocking: true,
        });
    }
    if others.contains(&candidate) {
        return Some(ShortcutConflict {
            message: format!(
                "{} is already a SkyStrike shortcut. Each one needs its own keys.",
                candidate.display()
            ),
            blocking: true,
        });
    }
    if !candidate.modifiers.has_strong_modifier() && !candidate.is_function_key() {
        return Some(ShortcutConflict {
            message: "Add Ctrl, Alt, or Win so normal typing never triggers it.".into(),
            blocking: true,
        });
    }

    let m = candidate.modifiers;
    let key = candidate.key.as_str();

    // Common OS & universal editing shortcuts that must never be hijacked.
    let reserved_blocking: Option<&'static str> = match (m.ctrl, m.alt, m.shift, m.win, key) {
        (false, true, false, false, "Tab") | (false, true, true, false, "Tab") => {
            Some("switching windows")
        }
        (false, true, false, false, "F4") => Some("closing the active window"),
        (true, true, false, false, "Delete") => Some("Windows Security"),
        (true, false, true, false, "Esc") => Some("Task Manager"),
        (false, false, false, true, "L") => Some("Lock Screen"),
        (false, false, false, true, "D") => Some("Show Desktop"),
        (false, false, false, true, "Tab") => Some("Task View"),
        (false, false, false, true, "Space") => Some("switching input language"),
        (false, false, true, true, "S") => Some("Snipping Tool"),
        (true, false, false, false, "C") => Some("Copy"),
        (true, false, false, false, "V") => Some("Paste"),
        (true, false, false, false, "X") => Some("Cut"),
        (true, false, false, false, "Z") => Some("Undo"),
        (true, false, false, false, "Y") | (true, false, true, false, "Z") => Some("Redo"),
        (true, false, false, false, "A") => Some("Select All"),
        (true, false, false, false, "S") => Some("Save"),
        (true, false, false, false, "P") => Some("Print"),
        (true, false, false, false, "W") => Some("Close Tab"),
        (true, false, false, false, "F") => Some("Find"),
        _ => None,
    };

    if let Some(name) = reserved_blocking {
        return Some(ShortcutConflict {
            message: format!("{} is used by Windows for {name}.", candidate.display()),
            blocking: true,
        });
    }

    // Soft (non-blocking) warning for IME input-source toggling when multiple layouts exist.
    if (m.ctrl && !m.alt && !m.shift && !m.win && key == "Space")
        || (m.ctrl && m.alt && !m.shift && !m.win && key == "Space")
    {
        return Some(ShortcutConflict {
            message: format!(
                "{} may toggle IME input methods if you use multiple keyboard layouts.",
                candidate.display()
            ),
            blocking: false,
        });
    }

    None
}

/// Converts an `egui::Key` into a canonical SkyStrike shortcut key name.
pub fn key_name_from_egui(key: Key) -> Option<String> {
    let name = match key {
        Key::Escape => "Esc",
        Key::Space => "Space",
        Key::Enter => "Enter",
        Key::Tab => "Tab",
        Key::Backspace => "Backspace",
        Key::Delete => "Delete",
        Key::Home => "Home",
        Key::End => "End",
        Key::PageUp => "Page Up",
        Key::PageDown => "Page Down",
        Key::ArrowLeft => "Left",
        Key::ArrowRight => "Right",
        Key::ArrowUp => "Up",
        Key::ArrowDown => "Down",
        Key::A => "A",
        Key::B => "B",
        Key::C => "C",
        Key::D => "D",
        Key::E => "E",
        Key::F => "F",
        Key::G => "G",
        Key::H => "H",
        Key::I => "I",
        Key::J => "J",
        Key::K => "K",
        Key::L => "L",
        Key::M => "M",
        Key::N => "N",
        Key::O => "O",
        Key::P => "P",
        Key::Q => "Q",
        Key::R => "R",
        Key::S => "S",
        Key::T => "T",
        Key::U => "U",
        Key::V => "V",
        Key::W => "W",
        Key::X => "X",
        Key::Y => "Y",
        Key::Z => "Z",
        Key::Num0 => "0",
        Key::Num1 => "1",
        Key::Num2 => "2",
        Key::Num3 => "3",
        Key::Num4 => "4",
        Key::Num5 => "5",
        Key::Num6 => "6",
        Key::Num7 => "7",
        Key::Num8 => "8",
        Key::Num9 => "9",
        Key::F1 => "F1",
        Key::F2 => "F2",
        Key::F3 => "F3",
        Key::F4 => "F4",
        Key::F5 => "F5",
        Key::F6 => "F6",
        Key::F7 => "F7",
        Key::F8 => "F8",
        Key::F9 => "F9",
        Key::F10 => "F10",
        Key::F11 => "F11",
        Key::F12 => "F12",
        Key::F13 => "F13",
        Key::F14 => "F14",
        Key::F15 => "F15",
        Key::F16 => "F16",
        Key::F17 => "F17",
        Key::F18 => "F18",
        Key::F19 => "F19",
        Key::F20 => "F20",
        _ => return None,
    };
    Some(name.to_string())
}

/// A remembered preference or recent task shown in Privacy > Memory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub id: String,
    pub text: String,
}

/// Snapshot of local memory contents (`~/.skystrike/memory.json`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryContents {
    pub preferences: Vec<MemoryEntry>,
    pub tasks: Vec<MemoryEntry>,
}

impl MemoryContents {
    pub fn is_empty(&self) -> bool {
        self.preferences.is_empty() && self.tasks.is_empty()
    }
}

/// Snapshot of per-app instructions (`Notes for one app` in Privacy).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppNotesSnapshot {
    pub enabled: bool,
    pub working: bool,
    pub error: Option<String>,
    pub apps: BTreeMap<String, Vec<String>>,
    pub recipient_label: String,
}

impl Default for AppNotesSnapshot {
    fn default() -> Self {
        Self {
            enabled: true,
            working: false,
            error: None,
            apps: BTreeMap::new(),
            recipient_label: "the active model".into(),
        }
    }
}

/// Microphone authorization status for Privacy > Permissions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MicrophoneAuthStatus {
    Authorized,
    #[default]
    NotDetermined,
    Denied,
}

/// Which OS permission row the user clicked to open or authorize.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionKind {
    ScreenCapture,
    Accessibility,
    Microphone,
}

/// Current OS permission readiness snapshot shown in Privacy > Permissions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionsSnapshot {
    pub screen_capture_ok: bool,
    pub accessibility_ok: bool,
    pub control_permission_name: String,
    pub control_note: Option<String>,
    pub stale_grant_note: Option<String>,
    pub microphone: MicrophoneAuthStatus,
    pub microphone_requesting: bool,
}

impl Default for PermissionsSnapshot {
    fn default() -> Self {
        Self {
            screen_capture_ok: true,
            accessibility_ok: true,
            control_permission_name: "UI Automation & Input".into(),
            control_note: Some(
                "Elevated administrator windows require running SkyStrike with matching privileges."
                    .into(),
            ),
            stale_grant_note: None,
            microphone: MicrophoneAuthStatus::Authorized,
            microphone_requesting: false,
        }
    }
}

/// Returns the Private-mode app choices, preserving `saved` even if that app is not running.
pub fn app_choices(running: &[String], saved: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(running.len() + 1);
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let trimmed = saved.trim();
    if !trimmed.is_empty() && !running.iter().any(|r| r == trimmed) {
        seen.insert(trimmed.to_lowercase());
        out.push(trimmed.to_string());
    }
    for app in running {
        let a = app.trim();
        if !a.is_empty() && seen.insert(a.to_lowercase()) {
            out.push(a.to_string());
        }
    }
    out
}

/// Returns candidate app names for per-app notes, keeping `selected` first and deduplicating
/// case-insensitively across running and saved apps (ported from `AppNotesModel.noteChoices`).
pub fn note_choices(running: &[String], saved: &[String], selected: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(running.len() + saved.len() + 1);
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut push_unique = |name: &str| {
        let trimmed = name.trim();
        if !trimmed.is_empty() && seen.insert(trimmed.to_lowercase()) {
            out.push(trimmed.to_string());
        }
    };
    push_unique(selected);
    for r in running {
        push_unique(r);
    }
    for s in saved {
        push_unique(s);
    }
    out
}

/// General pane settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneralSettings {
    pub theme: ThemeChoice,
    pub mode: AgentMode,
    pub speed: ExecutionSpeed,
    pub show_buddy: bool,
    pub follow_cursor: bool,
    pub drawing_on: bool,
    pub drawings_visible_to_model: bool,
    pub pointer_speed: PointerSpeed,
    pub launch_at_login: bool,
    pub launch_note: Option<String>,
    pub update_daily: bool,
}

impl Default for GeneralSettings {
    fn default() -> Self {
        Self {
            theme: ThemeChoice::Dark,
            mode: AgentMode::DryRun,
            speed: ExecutionSpeed::Balanced,
            show_buddy: true,
            follow_cursor: false,
            drawing_on: true,
            drawings_visible_to_model: false,
            pointer_speed: PointerSpeed::Normal,
            launch_at_login: false,
            launch_note: None,
            update_daily: true,
        }
    }
}

/// Voice pane settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceSettings {
    pub microphone_uid: Option<String>,
    pub microphones: Vec<AudioInputDevice>,
    pub speech_engine: SpeechEngineKind,
    pub accelerator: AcceleratorMode,
    pub voice_local: bool,
    pub local_whisper_url: String,
    pub voice_language: String,
    pub selected_speech_model: String,
    pub speech_install: SpeechInstallState,
    pub voice_output_enabled: bool,
    pub speak_replies: bool,
    pub spoken_engine: SpokenVoiceEngine,
    pub spoken_voice_id: String,
    pub system_voices: Vec<OutputVoiceOption>,
    pub voice_rate: f32,
}

impl Default for VoiceSettings {
    fn default() -> Self {
        Self {
            microphone_uid: None,
            microphones: Vec::new(),
            speech_engine: SpeechEngineKind::ParakeetV3,
            accelerator: AcceleratorMode::Auto,
            voice_local: true,
            local_whisper_url: DEFAULT_LOCAL_WHISPER_URL.into(),
            voice_language: String::new(),
            selected_speech_model: "parakeet:v3".into(),
            speech_install: SpeechInstallState::default_catalog(),
            voice_output_enabled: true,
            speak_replies: false,
            spoken_engine: SpokenVoiceEngine::System,
            spoken_voice_id: String::new(),
            system_voices: Vec::new(),
            voice_rate: 0.5,
        }
    }
}

/// Models & Brain pane settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelsSettings {
    pub status: BrainConnectionStatus,
    pub brain_url: String,
    pub offers_retry: bool,
    pub remote_brain_note: Option<String>,
    pub brain_note: Option<String>,
    pub lan_host_awaiting_allow: Option<String>,
    pub auto_start_brain: bool,
    pub provider: String,
    pub model: String,
    pub model_pick_note: Option<String>,
    pub use_chatgpt_plan: bool,
    pub chatgpt_sign_in: ChatGptSignIn,
    pub chatgpt_sign_in_flow: ChatGptSignInFlow,
    pub saved_key_accounts: BTreeSet<String>,
}

impl Default for ModelsSettings {
    fn default() -> Self {
        Self {
            status: BrainConnectionStatus::Connected,
            brain_url: "ws://127.0.0.1:8765".into(),
            offers_retry: false,
            remote_brain_note: None,
            brain_note: None,
            lan_host_awaiting_allow: None,
            auto_start_brain: true,
            provider: "openai".into(),
            model: "gpt-5.4-mini".into(),
            model_pick_note: Some(
                "Fast multimodal planner; switch to a local provider anytime for offline privacy."
                    .into(),
            ),
            use_chatgpt_plan: false,
            chatgpt_sign_in: ChatGptSignIn::Unchecked,
            chatgpt_sign_in_flow: ChatGptSignInFlow::Idle,
            saved_key_accounts: BTreeSet::new(),
        }
    }
}

/// Safety pane settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetySettings {
    pub confirm_risky: bool,
    pub permission_mode: PermissionMode,
    pub countdown_secs: u8,
    pub drive_consent: bool,
    pub pointer_tolerance: PointerTolerance,
}

impl Default for SafetySettings {
    fn default() -> Self {
        Self {
            confirm_risky: true,
            permission_mode: PermissionMode::Auto,
            countdown_secs: 5,
            drive_consent: false,
            pointer_tolerance: PointerTolerance::Normal,
        }
    }
}

/// Shortcuts pane settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShortcutsSettings {
    pub talk: Shortcut,
    pub open_command_box: Option<Shortcut>,
    pub extra_stop: Option<Shortcut>,
    pub open_shortcut_note: Option<String>,
    pub shortcut_note: Option<String>,
}

impl Default for ShortcutsSettings {
    fn default() -> Self {
        Self {
            talk: Shortcut::default_talk(),
            open_command_box: Some(Shortcut::default_open()),
            extra_stop: None,
            open_shortcut_note: None,
            shortcut_note: None,
        }
    }
}

/// Privacy pane settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrivacySettings {
    pub capture_scope: CaptureScope,
    pub private_app: String,
    pub running_apps: Vec<String>,
    pub sending_summary: String,
    pub let_model_see_skystrike: bool,
    pub hide_password_managers: bool,
    pub memory_enabled: bool,
    pub memory_sent_to_cloud: bool,
    pub memory: MemoryContents,
    pub app_notes: AppNotesSnapshot,
    pub permissions: PermissionsSnapshot,
}

impl Default for PrivacySettings {
    fn default() -> Self {
        Self {
            capture_scope: CaptureScope::WholeScreen,
            private_app: String::new(),
            running_apps: Vec::new(),
            sending_summary: "Sending the active display and text context to the chosen model"
                .into(),
            let_model_see_skystrike: false,
            hide_password_managers: true,
            memory_enabled: false,
            memory_sent_to_cloud: false,
            memory: MemoryContents::default(),
            app_notes: AppNotesSnapshot::default(),
            permissions: PermissionsSnapshot::default(),
        }
    }
}

/// About pane metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AboutSettings {
    pub app_name: String,
    pub version: String,
    pub diagnostic_contents: String,
}

impl Default for AboutSettings {
    fn default() -> Self {
        Self {
            app_name: "SkyStrike".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            diagnostic_contents:
                "Includes OS build, app version, active mode, voice engine status, and recent error codes. Never includes screenshots, passwords, or API keys."
                    .into(),
        }
    }
}

/// Typed side-effect events emitted by [`SettingsDrawerState`] during rendering.
#[derive(Debug, Clone, PartialEq)]
pub enum SettingsAction {
    CloseDrawer,
    PaneChanged(SettingsPane),
    ThemeChanged(ThemeChoice),
    ModeChanged(AgentMode),
    SpeedChanged(ExecutionSpeed),
    ShowBuddyChanged(bool),
    FollowCursorChanged(bool),
    DrawingOnChanged(bool),
    DrawingsVisibleChanged(bool),
    PointerSpeedChanged(PointerSpeed),
    LaunchAtLoginChanged(bool),
    UpdateDailyChanged(bool),
    RunOnboarding,
    MicrophoneChanged(Option<String>),
    SpeechEngineChanged(SpeechEngineKind),
    AcceleratorChanged(AcceleratorMode),
    VoiceLocalChanged(bool),
    VoiceLanguageChanged(String),
    SpeechModelSelected(String),
    DownloadSpeechModel(String),
    RemoveSpeechModel(String),
    CancelSpeechModelOp,
    RetrySpeechModelCheck,
    SpeakRepliesChanged(bool),
    SpokenVoiceEngineChanged(SpokenVoiceEngine),
    SpokenVoiceIdChanged(String),
    VoiceRateChanged(f32),
    PlayTestReply,
    BrainUrlChanged(String),
    RetryBrainConnection,
    AllowLanBrainHost(String),
    AutoStartBrainChanged(bool),
    BrainModelChanged {
        provider: String,
        model: String,
    },
    UseChatGptPlanChanged(bool),
    CheckChatGptPlan,
    SignInChatGpt,
    CancelChatGptSignIn,
    OpenUrl(String),
    SaveApiKey {
        account: String,
        value: String,
    },
    ConfirmRiskyChanged(bool),
    PermissionModeChanged(PermissionMode),
    CountdownChanged(u8),
    DriveConsentChanged(bool),
    PointerToleranceChanged(PointerTolerance),
    ShortcutChanged {
        slot: ShortcutSlot,
        shortcut: Option<Shortcut>,
    },
    CaptureScopeChanged(CaptureScope),
    PrivateAppChanged(String),
    LetModelSeeSkyStrikeChanged(bool),
    HidePasswordManagersChanged(bool),
    MemoryEnabledChanged(bool),
    ClearMemory,
    AddAppNote {
        app: String,
        note: String,
    },
    RemoveAppNotes {
        app: String,
    },
    OpenPermission(PermissionKind),
    CopyDiagnosticReport,
}

/// Self-contained UI state for Freefall's tucked-away Settings Drawer.
#[derive(Debug, Clone)]
pub struct SettingsDrawerState {
    pub open: bool,
    pub pane: SettingsPane,
    pub general: GeneralSettings,
    pub voice: VoiceSettings,
    pub models: ModelsSettings,
    pub safety: SafetySettings,
    pub shortcuts: ShortcutsSettings,
    pub privacy: PrivacySettings,
    pub about: AboutSettings,

    // Transient UI interaction drafts
    pub key_account: String,
    pub key_draft: KeychainDraft,
    pub note_app: String,
    pub note_text: String,
    pub pending_remove_notes_app: Option<String>,
    pub recording_shortcut: Option<ShortcutSlot>,
    pub shortcut_problem: Option<(ShortcutSlot, ShortcutConflict)>,
    pub report_note: Option<String>,
}

impl Default for SettingsDrawerState {
    fn default() -> Self {
        Self::new()
    }
}

impl SettingsDrawerState {
    pub fn new() -> Self {
        Self {
            open: false,
            pane: SettingsPane::General,
            general: GeneralSettings::default(),
            voice: VoiceSettings::default(),
            models: ModelsSettings::default(),
            safety: SafetySettings::default(),
            shortcuts: ShortcutsSettings::default(),
            privacy: PrivacySettings::default(),
            about: AboutSettings::default(),
            key_account: KEY_ACCOUNTS[0].into(),
            key_draft: KeychainDraft::default(),
            note_app: String::new(),
            note_text: String::new(),
            pending_remove_notes_app: None,
            recording_shortcut: None,
            shortcut_problem: None,
            report_note: None,
        }
    }

    /// Opens the settings drawer directly on `pane`.
    pub fn open_pane(&mut self, pane: SettingsPane) {
        self.open = true;
        self.pane = pane;
        self.recording_shortcut = None;
    }

    /// Closes the settings drawer and clears transient modal prompts.
    pub fn close(&mut self) {
        self.open = false;
        self.recording_shortcut = None;
        self.pending_remove_notes_app = None;
    }

    /// Marks whether the last diagnostic report copy succeeded.
    pub fn set_report_copied(&mut self, ok: bool) {
        self.report_note = Some(if ok { "Copied" } else { "Could not copy" }.into());
    }

    /// Records the result of saving the currently drafted API key.
    pub fn complete_key_save(&mut self, account: &str, ok: bool) {
        if ok {
            self.models.saved_key_accounts.insert(account.to_string());
            self.key_draft.reset();
        } else {
            self.key_draft.save_failed = true;
        }
    }

    /// Renders the settings drawer as a centered floating translucent dark-glass overlay
    /// when `self.open` is `true`, returning all user actions emitted this frame.
    pub fn show_drawer(&mut self, ctx: &egui::Context) -> Vec<SettingsAction> {
        if !self.open {
            return Vec::new();
        }

        let mut actions = Vec::new();
        let dark = self.effective_dark(ctx);
        let p = palette::for_dark(dark);
        let chrome = DrawerChrome::for_palette(p, dark);

        // Escape priority: cancel shortcut recording -> cancel delete confirm -> close drawer.
        if self.recording_shortcut.is_none() && ctx.input(|i| i.key_pressed(Key::Escape)) {
            if self.pending_remove_notes_app.is_some() {
                self.pending_remove_notes_app = None;
            } else {
                self.close();
                actions.push(SettingsAction::CloseDrawer);
                return actions;
            }
        }

        let screen = ctx.content_rect();
        // Subtle obsidian scrim behind the tucked-away drawer.
        egui::Area::new(Id::new("ff-settings-backdrop"))
            .fixed_pos(screen.min)
            .order(Order::Middle)
            .interactable(true)
            .show(ctx, |ui| {
                let (rect, resp) = ui.allocate_exact_size(screen.size(), Sense::click());
                ui.painter()
                    .rect_filled(rect, CornerRadius::ZERO, chrome.backdrop);
                if resp.clicked() && self.recording_shortcut.is_none() {
                    self.close();
                    actions.push(SettingsAction::CloseDrawer);
                }
            });

        if !self.open {
            return actions;
        }

        let target_w = (screen.width() - 32.0).clamp(440.0, DRAWER_WIDTH);
        let target_h = (screen.height() - 32.0).clamp(360.0, DRAWER_HEIGHT);

        egui::Area::new(Id::new("ff-settings-drawer"))
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .order(Order::Foreground)
            .interactable(true)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(chrome.shell_fill)
                    .stroke(Stroke::new(1.0, chrome.hairline_strong))
                    .corner_radius(CornerRadius::same(14))
                    .inner_margin(Margin::ZERO)
                    .show(ui, |ui| {
                        ui.set_min_size(Vec2::new(target_w, target_h));
                        ui.set_max_size(Vec2::new(target_w, target_h));
                        self.render_body(ui, p, &chrome, true, &mut actions);
                    });
            });

        actions
    }

    /// Renders the settings drawer embedded inside an existing `egui::Ui` surface.
    pub fn show_embedded(&mut self, ui: &mut egui::Ui) -> Vec<SettingsAction> {
        let dark = self.effective_dark(ui.ctx());
        let p = palette::for_dark(dark);
        let chrome = DrawerChrome::for_palette(p, dark);

        let mut actions = Vec::new();
        egui::Frame::new()
            .fill(chrome.shell_fill)
            .stroke(Stroke::new(1.0, chrome.hairline_strong))
            .corner_radius(CornerRadius::same(14))
            .inner_margin(Margin::ZERO)
            .show(ui, |ui| {
                self.render_body(ui, p, &chrome, false, &mut actions);
            });
        actions
    }

    fn effective_dark(&self, ctx: &egui::Context) -> bool {
        match self.general.theme {
            ThemeChoice::Dark => true,
            ThemeChoice::Light => false,
            ThemeChoice::System => ctx.global_style().visuals.dark_mode,
        }
    }

    fn render_body(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        c: &DrawerChrome,
        show_close_button: bool,
        actions: &mut Vec<SettingsAction>,
    ) {
        let total_height = ui.available_height().max(320.0);

        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing = Vec2::ZERO;

            // Left sidebar navigation (176 px)
            egui::Frame::new()
                .fill(c.sidebar_fill)
                .corner_radius(CornerRadius {
                    nw: 14,
                    sw: 14,
                    ne: 0,
                    se: 0,
                })
                .inner_margin(Margin::symmetric(10, 14))
                .show(ui, |ui| {
                    ui.set_min_width(SIDEBAR_WIDTH);
                    ui.set_max_width(SIDEBAR_WIDTH);
                    ui.set_min_height((total_height - 28.0).max(280.0));

                    ui.horizontal(|ui| {
                        ui.add_space(6.0);
                        draw_drop_mark(ui, 16.0, c);
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new("Settings")
                                .font(font_semibold(13.5))
                                .color(p.text_secondary),
                        );
                    });
                    ui.add_space(12.0);

                    for &pane in SettingsPane::ALL {
                        let selected = self.pane == pane;
                        if sidebar_row(ui, pane, selected, p, c).clicked() && !selected {
                            self.pane = pane;
                            self.recording_shortcut = None;
                            actions.push(SettingsAction::PaneChanged(pane));
                        }
                        ui.add_space(3.0);
                    }
                });

            // Hairline vertical divider
            let (div_rect, _) =
                ui.allocate_exact_size(Vec2::new(1.0, total_height), Sense::hover());
            ui.painter()
                .rect_filled(div_rect, CornerRadius::ZERO, c.hairline);

            // Right detail pane (pinned header + grouped scroll form)
            ui.vertical(|ui| {
                ui.set_min_height(total_height);
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 10.0);

                // Pinned pane header
                egui::Frame::new()
                    .inner_margin(Margin {
                        left: 20,
                        right: 16,
                        top: 14,
                        bottom: 10,
                    })
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(self.pane.label())
                                    .font(font_display(19.0))
                                    .color(p.text),
                            );
                            if show_close_button {
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let close_btn = egui::Button::new(
                                        RichText::new("Close")
                                            .font(font_semibold(12.0))
                                            .color(p.text_secondary),
                                    )
                                    .fill(c.card_fill)
                                    .stroke(Stroke::new(1.0, c.hairline))
                                    .corner_radius(CornerRadius::same(7))
                                    .min_size(Vec2::new(56.0, 26.0));
                                    if ui.add(close_btn).clicked() {
                                        self.close();
                                        actions.push(SettingsAction::CloseDrawer);
                                    }
                                });
                            }
                        });
                    });

                // Subtle header separator
                let sep_w = ui.available_width();
                let (sep_rect, _) = ui.allocate_exact_size(Vec2::new(sep_w, 1.0), Sense::hover());
                ui.painter()
                    .rect_filled(sep_rect, CornerRadius::ZERO, c.hairline);

                // Scrollable grouped forms
                egui::ScrollArea::vertical()
                    .id_salt(("ff-settings-scroll", self.pane))
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        egui::Frame::new()
                            .inner_margin(Margin::symmetric(20, 14))
                            .show(ui, |ui| match self.pane {
                                SettingsPane::General => self.render_general(ui, p, c, actions),
                                SettingsPane::Voice => self.render_voice(ui, p, c, actions),
                                SettingsPane::Models => self.render_models(ui, p, c, actions),
                                SettingsPane::Safety => self.render_safety(ui, p, c, actions),
                                SettingsPane::Shortcuts => self.render_shortcuts(ui, p, c, actions),
                                SettingsPane::Privacy => self.render_privacy(ui, p, c, actions),
                                SettingsPane::About => self.render_about(ui, p, c, actions),
                            });
                    });
            });
        });
    }

    fn render_general(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        c: &DrawerChrome,
        actions: &mut Vec<SettingsAction>,
    ) {
        section_card(ui, "APPEARANCE", p, c, |ui| {
            labeled_row(ui, "Theme", p, |ui| {
                let choices = [
                    (ThemeChoice::Dark, "Dark"),
                    (ThemeChoice::Light, "Light"),
                    (ThemeChoice::System, "System"),
                ];
                if let Some(next) = segmented_picker(ui, &choices, self.general.theme, 210.0, p, c)
                {
                    self.general.theme = next;
                    actions.push(SettingsAction::ThemeChanged(next));
                }
            });
        });

        ui.add_space(12.0);
        section_card(ui, "BEHAVIOUR", p, c, |ui| {
            labeled_row(ui, "Input mode", p, |ui| {
                if let Some(next) = mode_segments(
                    ui,
                    self.general.mode,
                    self.safety.drive_consent,
                    292.0,
                    p,
                    c,
                ) {
                    self.general.mode = next;
                    actions.push(SettingsAction::ModeChanged(next));
                }
            });
            row_divider(ui, c);

            labeled_row(ui, "Speed", p, |ui| {
                let choices = [
                    (ExecutionSpeed::Careful, "Careful"),
                    (ExecutionSpeed::Balanced, "Balanced"),
                    (ExecutionSpeed::Fast, "Fast"),
                ];
                if let Some(next) = segmented_picker(ui, &choices, self.general.speed, 224.0, p, c)
                {
                    self.general.speed = next;
                    actions.push(SettingsAction::SpeedChanged(next));
                }
            });
            callout_label(
                ui,
                "Careful waits for the screen to settle after every step.",
                p,
            );
            row_divider(ui, c);

            if toggle_row(
                ui,
                "Show the buddy",
                None,
                &mut self.general.show_buddy,
                true,
                p,
                c,
            ) {
                actions.push(SettingsAction::ShowBuddyChanged(self.general.show_buddy));
            }
            row_divider(ui, c);

            if toggle_row(
                ui,
                "Follow my cursor when idle",
                None,
                &mut self.general.follow_cursor,
                true,
                p,
                c,
            ) {
                actions.push(SettingsAction::FollowCursorChanged(
                    self.general.follow_cursor,
                ));
            }
        });

        ui.add_space(12.0);
        section_card(ui, "DRAWING ON SCREEN", p, c, |ui| {
            if toggle_row(
                ui,
                "Let SkyStrike draw on my screen",
                Some(
                    "Boxes, arrows, numbered steps, notes and written answers. Esc clears them; click one to dismiss it.",
                ),
                &mut self.general.drawing_on,
                true,
                p,
                c,
            ) {
                actions.push(SettingsAction::DrawingOnChanged(self.general.drawing_on));
            }
            row_divider(ui, c);

            if toggle_row(
                ui,
                "Let the model see its drawings",
                Some(
                    "On: the drawings are in the screenshots, so the model can check where it drew. Private mode never includes them.",
                ),
                &mut self.general.drawings_visible_to_model,
                true,
                p,
                c,
            ) {
                actions.push(SettingsAction::DrawingsVisibleChanged(
                    self.general.drawings_visible_to_model,
                ));
            }
            row_divider(ui, c);

            labeled_row(ui, "Pointer speed", p, |ui| {
                let choices = [
                    (PointerSpeed::Slow, "Slow"),
                    (PointerSpeed::Normal, "Normal"),
                    (PointerSpeed::Fast, "Fast"),
                ];
                if let Some(next) =
                    segmented_picker(ui, &choices, self.general.pointer_speed, 210.0, p, c)
                {
                    self.general.pointer_speed = next;
                    actions.push(SettingsAction::PointerSpeedChanged(next));
                }
            });
        });

        ui.add_space(12.0);
        section_card(ui, "STARTUP", p, c, |ui| {
            if toggle_row(
                ui,
                "Open SkyStrike at login",
                self.general.launch_note.as_deref(),
                &mut self.general.launch_at_login,
                true,
                p,
                c,
            ) {
                actions.push(SettingsAction::LaunchAtLoginChanged(
                    self.general.launch_at_login,
                ));
            }
            row_divider(ui, c);

            if toggle_row(
                ui,
                "Check for updates once a day",
                Some(
                    "Checks for a newer signed release and only tells you; nothing downloads without your OK.",
                ),
                &mut self.general.update_daily,
                true,
                p,
                c,
            ) {
                actions.push(SettingsAction::UpdateDailyChanged(
                    self.general.update_daily,
                ));
            }
        });

        ui.add_space(12.0);
        section_card(ui, "SETUP", p, c, |ui| {
            labeled_row(ui, "Onboarding", p, |ui| {
                if secondary_button(ui, "Run onboarding again", p, c).clicked() {
                    actions.push(SettingsAction::RunOnboarding);
                }
            });
            callout_label(
                ui,
                "Opens the first-run setup from the start. Your settings and consent stay.",
                p,
            );
        });
    }

    fn render_voice(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        c: &DrawerChrome,
        actions: &mut Vec<SettingsAction>,
    ) {
        section_card(ui, "VOICE", p, c, |ui| {
            labeled_row(ui, "Microphone", p, |ui| {
                let selected_mic_label = match self.voice.microphone_uid.as_deref() {
                    None | Some("") => "System default",
                    Some(uid) => resolve_microphone(Some(uid), &self.voice.microphones)
                        .map(|d| d.name.as_str())
                        .unwrap_or("Not connected (system default)"),
                };
                let current_uid = self.voice.microphone_uid.as_deref().unwrap_or("");
                let mut next_selection: Option<Option<String>> = None;
                egui::ComboBox::from_id_salt("ff-settings-mic")
                    .selected_text(selected_mic_label)
                    .width(230.0)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_label(current_uid.is_empty(), "System default")
                            .clicked()
                            && !current_uid.is_empty()
                        {
                            next_selection = Some(None);
                        }
                        for dev in &self.voice.microphones {
                            let selected = current_uid == dev.uid;
                            if ui.selectable_label(selected, &dev.name).clicked() && !selected {
                                next_selection = Some(Some(dev.uid.clone()));
                            }
                        }
                        if !current_uid.is_empty()
                            && resolve_microphone(Some(current_uid), &self.voice.microphones)
                                .is_none()
                        {
                            let _ = ui.selectable_label(true, "Not connected (system default)");
                        }
                    });
                if let Some(next) = next_selection {
                    self.voice.microphone_uid = next.clone();
                    actions.push(SettingsAction::MicrophoneChanged(next));
                }
            });
            row_divider(ui, c);

            labeled_row(ui, "Format", p, |ui| {
                ui.label(
                    RichText::new("24 kHz mono, 40 ms chunks")
                        .font(font_mono(12.0))
                        .color(p.text_secondary),
                );
            });
            callout_label(
                ui,
                "The microphone opens while you hold the talk keys, and stays open while Live is on. A chosen microphone that is unplugged falls back to the system default.",
                p,
            );
        });

        ui.add_space(12.0);
        section_card(ui, "VOICE ENGINE & HARDWARE", p, c, |ui| {
            labeled_row(ui, "Speech engine", p, |ui| {
                let before = self.voice.speech_engine;
                egui::ComboBox::from_id_salt("ff-settings-speech-engine")
                    .selected_text(self.voice.speech_engine.display_name())
                    .width(240.0)
                    .show_ui(ui, |ui| {
                        for &eng in SpeechEngineKind::ALL {
                            ui.selectable_value(
                                &mut self.voice.speech_engine,
                                eng,
                                eng.display_name(),
                            );
                        }
                    });
                if self.voice.speech_engine != before {
                    actions.push(SettingsAction::SpeechEngineChanged(
                        self.voice.speech_engine,
                    ));
                }
            });
            callout_label(ui, self.voice.speech_engine.language_summary(), p);
            row_divider(ui, c);

            labeled_row(ui, "Accelerator", p, |ui| {
                let before = self.voice.accelerator;
                egui::ComboBox::from_id_salt("ff-settings-accelerator")
                    .selected_text(self.voice.accelerator.label())
                    .width(180.0)
                    .show_ui(ui, |ui| {
                        for &acc in AcceleratorMode::ALL {
                            ui.selectable_value(&mut self.voice.accelerator, acc, acc.label());
                        }
                    });
                if self.voice.accelerator != before {
                    actions.push(SettingsAction::AcceleratorChanged(self.voice.accelerator));
                }
            });
        });

        ui.add_space(12.0);
        section_card(ui, "SPEECH TO TEXT", p, c, |ui| {
            let local_note = format!(
                "Your speech is turned into text locally ({}), never sent to a cloud service. The text of your request still goes to the model you picked. Live mode stays off while this is on.",
                self.voice.local_whisper_url
            );
            if toggle_row(
                ui,
                "Voice stays on this PC",
                Some(&local_note),
                &mut self.voice.voice_local,
                true,
                p,
                c,
            ) {
                actions.push(SettingsAction::VoiceLocalChanged(self.voice.voice_local));
            }
            if let Some(local_model) = self
                .voice
                .speech_install
                .find(&self.voice.selected_speech_model)
            {
                let override_note = format!(
                    "{} is picked below, in Speech recognition. Live mode stays off while it is active, even with this switch off.",
                    local_model.name
                );
                callout_label(ui, &override_note, p);
            }
            row_divider(ui, c);

            let current_lang_label = VOICE_LANGUAGES
                .iter()
                .find(|(code, _)| *code == self.voice.voice_language.as_str())
                .map(|(_, name)| *name)
                .unwrap_or("Auto-detect");
            labeled_row(ui, "Language", p, |ui| {
                let mut next_lang: Option<&str> = None;
                egui::ComboBox::from_id_salt("ff-settings-voice-lang")
                    .selected_text(current_lang_label)
                    .width(180.0)
                    .show_ui(ui, |ui| {
                        for &(code, name) in VOICE_LANGUAGES {
                            let selected = self.voice.voice_language == code;
                            if ui.selectable_label(selected, name).clicked() && !selected {
                                next_lang = Some(code);
                            }
                        }
                    });
                if let Some(code) = next_lang {
                    self.voice.voice_language.clear();
                    self.voice.voice_language.push_str(code);
                    actions.push(SettingsAction::VoiceLanguageChanged(code.to_string()));
                }
            });
            callout_label(
                ui,
                "The language you speak. It guides speech to text and tells the model how to read your request.",
                p,
            );
        });

        ui.add_space(12.0);
        section_card(ui, "SPEECH RECOGNITION", p, c, |ui| {
            labeled_row(ui, "Understand speech with", p, |ui| {
                let selected_label: Cow<'_, str> = if self.voice.selected_speech_model.is_empty() {
                    Cow::Borrowed("Cloud")
                } else {
                    self.voice
                        .speech_install
                        .find(&self.voice.selected_speech_model)
                        .map(|m| Cow::Owned(format!("{} (on this PC)", m.name)))
                        .unwrap_or_else(|| Cow::Borrowed(self.voice.selected_speech_model.as_str()))
                };
                let mut next_model: Option<String> = None;
                egui::ComboBox::from_id_salt("ff-settings-speech-model")
                    .selected_text(selected_label.as_ref())
                    .width(230.0)
                    .show_ui(ui, |ui| {
                        let is_cloud = self.voice.selected_speech_model.is_empty();
                        if ui.selectable_label(is_cloud, "Cloud").clicked() && !is_cloud {
                            next_model = Some(String::new());
                        }
                        for m in &self.voice.speech_install.models {
                            let selected = m.id == self.voice.selected_speech_model;
                            if (matches!(m.state, SpeechModelState::Ready) || selected)
                                && ui
                                    .selectable_label(selected, format!("{} (on this PC)", m.name))
                                    .clicked()
                                && !selected
                            {
                                next_model = Some(m.id.clone());
                            }
                        }
                    });
                drop(selected_label);
                if let Some(next) = next_model {
                    self.voice.selected_speech_model = next.clone();
                    actions.push(SettingsAction::SpeechModelSelected(next));
                }
            });

            let rec_note = if self.voice.selected_speech_model.is_empty() {
                "Your voice goes to a cloud service. Download a model below to transcribe on this PC instead, with no key."
            } else {
                "Used for push-to-talk. Your voice stays on this PC; the text of what you say still goes to your model."
            };
            callout_label(ui, rec_note, p);
        });

        ui.add_space(12.0);
        section_card(ui, "MODELS ON THIS PC", p, c, |ui| {
            if !self.voice.speech_install.available {
                callout_label(
                    ui,
                    "On-device speech runtime is unavailable on this machine. Install the ONNX Runtime voice bundle to enable local transcription.",
                    p,
                );
                return;
            }
            if self.voice.speech_install.needs_runtime {
                callout_label(
                    ui,
                    "On-device speech runtime is missing. Run Voice Setup to download ONNX Runtime before installing local models.",
                    p,
                );
            }
            if let Some(err) = &self.voice.speech_install.status_error {
                ui.label(RichText::new(err).font(font_body(12.0)).color(c.cutaway));
                if secondary_button(ui, "Retry model check", p, c).clicked() {
                    actions.push(SettingsAction::RetrySpeechModelCheck);
                }
            }

            let busy = self.voice.speech_install.busy_model().is_some();
            let needs_runtime = self.voice.speech_install.needs_runtime;
            let status_error_present = self.voice.speech_install.status_error.is_some();
            let active_model = self.voice.selected_speech_model.as_str();

            let mut to_download: Option<String> = None;
            let mut to_remove: Option<String> = None;
            let mut cancel_op = false;

            let model_count = self.voice.speech_install.models.len();
            for (idx, m) in self.voice.speech_install.models.iter().enumerate() {
                if idx > 0 {
                    row_divider(ui, c);
                }
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(&m.name)
                            .font(font_semibold(13.0))
                            .color(p.text),
                    );
                    ui.label(
                        RichText::new(&m.size_label)
                            .font(font_mono(11.5))
                            .color(p.weak_text),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| match &m.state {
                        SpeechModelState::Checking | SpeechModelState::Unavailable => {
                            if !status_error_present {
                                ui.label(
                                    RichText::new("Checking...")
                                        .font(font_body(12.0))
                                        .color(p.weak_text),
                                );
                            }
                        }
                        SpeechModelState::Missing | SpeechModelState::Failed(_) => {
                            let can_dl = !busy && !needs_runtime;
                            ui.add_enabled_ui(can_dl, |ui| {
                                if secondary_button(ui, "Download", p, c).clicked() {
                                    to_download = Some(m.id.clone());
                                }
                            });
                        }
                        SpeechModelState::Downloading(prog) => {
                            if secondary_button(ui, "Cancel", p, c).clicked() {
                                cancel_op = true;
                            }
                            ui.label(
                                RichText::new(format!(
                                    "{} %",
                                    (prog.clamp(0.0, 1.0) * 100.0) as u32
                                ))
                                .font(font_mono(11.5))
                                .color(p.text_secondary),
                            );
                            ui.add(
                                egui::ProgressBar::new(prog.clamp(0.0, 1.0))
                                    .desired_width(96.0)
                                    .fill(c.accent),
                            );
                        }
                        SpeechModelState::Ready => {
                            ui.add_enabled_ui(!busy, |ui| {
                                if secondary_button(ui, "Remove", p, c).clicked() {
                                    to_remove = Some(m.id.clone());
                                }
                            });
                            if active_model == m.id {
                                ui.label(
                                    RichText::new("In use")
                                        .font(font_semibold(11.5))
                                        .color(c.landed),
                                );
                            }
                        }
                    });
                });
                callout_label(ui, &m.note, p);
                if let SpeechModelState::Failed(why) = &m.state {
                    ui.label(RichText::new(why).font(font_body(12.0)).color(c.cutaway));
                }
                if let Some(why) = &m.removal_error {
                    ui.label(RichText::new(why).font(font_body(12.0)).color(c.cutaway));
                }
            }
            if model_count == 0 {
                callout_label(ui, "No local speech models registered.", p);
            }

            if let Some(id) = to_download
                && self.voice.speech_install.begin_download(&id)
            {
                actions.push(SettingsAction::DownloadSpeechModel(id));
            }
            if let Some(id) = to_remove {
                self.voice.speech_install.removing_model = Some(id.clone());
                actions.push(SettingsAction::RemoveSpeechModel(id));
            }
            if cancel_op {
                self.voice.speech_install.cancel_download();
                actions.push(SettingsAction::CancelSpeechModelOp);
            }
        });

        if self.voice.voice_output_enabled {
            ui.add_space(12.0);
            section_card(ui, "SPOKEN REPLIES", p, c, |ui| {
                if toggle_row(
                    ui,
                    "Speak replies",
                    Some(
                        "Off by default. Answers are always written on screen; this reads them out loud too.",
                    ),
                    &mut self.voice.speak_replies,
                    true,
                    p,
                    c,
                ) {
                    actions.push(SettingsAction::SpeakRepliesChanged(
                        self.voice.speak_replies,
                    ));
                }

                let enabled = self.voice.speak_replies;
                ui.add_enabled_ui(enabled, |ui| {
                    row_divider(ui, c);
                    labeled_row(ui, "Voice engine", p, |ui| {
                        let before = self.voice.spoken_engine;
                        let choices = [
                            (SpokenVoiceEngine::System, "On this PC"),
                            (SpokenVoiceEngine::OpenAi, "OpenAI (cloud)"),
                        ];
                        if let Some(next) =
                            segmented_picker(ui, &choices, self.voice.spoken_engine, 224.0, p, c)
                        {
                            self.voice.spoken_engine = next;
                            if next != before {
                                self.voice.spoken_voice_id.clear();
                                actions.push(SettingsAction::SpokenVoiceEngineChanged(next));
                                actions.push(SettingsAction::SpokenVoiceIdChanged(String::new()));
                            }
                        }
                    });
                    row_divider(ui, c);

                    labeled_row(ui, "Voice", p, |ui| {
                        let voice_label: Cow<'_, str> = if self.voice.spoken_voice_id.is_empty() {
                            Cow::Borrowed("Default")
                        } else if self.voice.spoken_engine == SpokenVoiceEngine::System {
                            Cow::Borrowed(
                                self.voice
                                    .system_voices
                                    .iter()
                                    .find(|v| v.id == self.voice.spoken_voice_id)
                                    .map(|v| v.name.as_str())
                                    .unwrap_or(self.voice.spoken_voice_id.as_str()),
                            )
                        } else {
                            Cow::Owned(capitalize(&self.voice.spoken_voice_id))
                        };
                        let mut next_voice: Option<String> = None;
                        egui::ComboBox::from_id_salt("ff-settings-tts-voice")
                            .selected_text(voice_label.as_ref())
                            .width(200.0)
                            .show_ui(ui, |ui| {
                                let is_default = self.voice.spoken_voice_id.is_empty();
                                if ui.selectable_label(is_default, "Default").clicked()
                                    && !is_default
                                {
                                    next_voice = Some(String::new());
                                }
                                match self.voice.spoken_engine {
                                    SpokenVoiceEngine::System => {
                                        for v in &self.voice.system_voices {
                                            let selected = self.voice.spoken_voice_id == v.id;
                                            if ui.selectable_label(selected, &v.name).clicked()
                                                && !selected
                                            {
                                                next_voice = Some(v.id.clone());
                                            }
                                        }
                                    }
                                    SpokenVoiceEngine::OpenAi => {
                                        for &v in CLOUD_TTS_VOICES {
                                            let selected = self.voice.spoken_voice_id == v;
                                            if ui
                                                .selectable_label(selected, capitalize(v))
                                                .clicked()
                                                && !selected
                                            {
                                                next_voice = Some(v.to_string());
                                            }
                                        }
                                    }
                                }
                            });
                        drop(voice_label);
                        if let Some(next) = next_voice {
                            self.voice.spoken_voice_id = next.clone();
                            actions.push(SettingsAction::SpokenVoiceIdChanged(next));
                        }
                    });
                    row_divider(ui, c);

                    labeled_row(ui, "Rate", p, |ui| {
                        let before = self.voice.voice_rate;
                        ui.label(
                            RichText::new("Slow")
                                .font(font_body(11.5))
                                .color(p.weak_text),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.voice.voice_rate, 0.0..=1.0)
                                .show_value(false),
                        );
                        ui.label(
                            RichText::new("Fast")
                                .font(font_body(11.5))
                                .color(p.weak_text),
                        );
                        if (self.voice.voice_rate - before).abs() > f32::EPSILON {
                            actions.push(SettingsAction::VoiceRateChanged(self.voice.voice_rate));
                        }
                    });
                    row_divider(ui, c);

                    labeled_row(ui, "Test", p, |ui| {
                        if secondary_button(ui, "Play a test reply", p, c).clicked() {
                            actions.push(SettingsAction::PlayTestReply);
                        }
                    });
                });

                let has_openai = self.models.saved_key_accounts.contains("OPENAI_API_KEY");
                let tts_note = match self.voice.spoken_engine {
                    SpokenVoiceEngine::System => {
                        "Spoken on this PC: no key, nothing leaves your computer. The talk keys or Esc stop it at once."
                    }
                    SpokenVoiceEngine::OpenAi if has_openai => {
                        "Each reply's text goes to OpenAI with your OpenAI key and plays as it streams. The talk keys or Esc stop it at once."
                    }
                    SpokenVoiceEngine::OpenAi => {
                        "Needs an OpenAI key (Settings > Models). Until then replies are spoken on this PC."
                    }
                };
                callout_label(ui, tts_note, p);
            });
        }
    }

    fn render_models(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        c: &DrawerChrome,
        actions: &mut Vec<SettingsAction>,
    ) {
        section_card(ui, "BRAIN", p, c, |ui| {
            labeled_row(ui, "Brain", p, |ui| {
                if self.models.offers_retry && secondary_button(ui, "Retry", p, c).clicked() {
                    actions.push(SettingsAction::RetryBrainConnection);
                }
                let url_resp = ui.add(
                    egui::TextEdit::singleline(&mut self.models.brain_url)
                        .font(font_mono(12.0))
                        .desired_width(210.0),
                );
                if url_resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                    actions.push(SettingsAction::BrainUrlChanged(
                        self.models.brain_url.clone(),
                    ));
                }
                status_dot(ui, self.models.status, p, c);
            });

            if let Some(remote) = &self.models.remote_brain_note {
                let duplicate = self
                    .models
                    .brain_note
                    .as_deref()
                    .is_some_and(|n| n.starts_with(remote.as_str()));
                if !duplicate {
                    ui.label(RichText::new(remote).font(font_body(12.5)).color(p.text));
                }
            }
            if let Some(note) = &self.models.brain_note {
                callout_label(ui, note, p);
            }
            if let Some(host) = self.models.lan_host_awaiting_allow.clone() {
                ui.add_space(4.0);
                callout_label(
                    ui,
                    &format!(
                        "Plain ws:// to {host} is unencrypted: anyone on your network could see your screen frames."
                    ),
                    p,
                );
                if secondary_button(ui, &format!("Allow plain ws:// to {host}"), p, c).clicked() {
                    self.models.lan_host_awaiting_allow = None;
                    actions.push(SettingsAction::AllowLanBrainHost(host));
                }
            }

            row_divider(ui, c);
            if toggle_row(
                ui,
                "Start the brain automatically",
                Some(
                    "When nothing answers at a local brain URL, SkyStrike starts one with your model and keys.",
                ),
                &mut self.models.auto_start_brain,
                true,
                p,
                c,
            ) {
                actions.push(SettingsAction::AutoStartBrainChanged(
                    self.models.auto_start_brain,
                ));
            }
            row_divider(ui, c);

            labeled_row(ui, "Provider and model", p, |ui| {
                let model_resp = ui.add(
                    egui::TextEdit::singleline(&mut self.models.model)
                        .font(font_mono(12.0))
                        .desired_width(142.0),
                );
                if model_resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                    actions.push(SettingsAction::BrainModelChanged {
                        provider: self.models.provider.clone(),
                        model: self.models.model.clone(),
                    });
                }

                let mut next_provider: Option<(&str, &str)> = None;
                egui::ComboBox::from_id_salt("ff-settings-provider")
                    .selected_text(&self.models.provider)
                    .width(108.0)
                    .show_ui(ui, |ui| {
                        for &(name, default_model) in BRAIN_PROVIDERS {
                            let selected = self.models.provider == name;
                            if ui.selectable_label(selected, name).clicked() && !selected {
                                next_provider = Some((name, default_model));
                            }
                        }
                    });
                if let Some((provider, default_model)) = next_provider {
                    self.models.provider.clear();
                    self.models.provider.push_str(provider);
                    self.models.model.clear();
                    self.models.model.push_str(default_model);
                    actions.push(SettingsAction::BrainModelChanged {
                        provider: provider.to_string(),
                        model: default_model.to_string(),
                    });
                }
            });

            if let Some(pick_note) = &self.models.model_pick_note {
                callout_label(ui, pick_note, p);
            }

            row_divider(ui, c);
            self.render_chatgpt_plan_row(ui, p, c, actions);
        });

        ui.add_space(12.0);
        section_card(ui, "API KEYS", p, c, |ui| {
            labeled_row(ui, "Key", p, |ui| {
                let mut next_account: Option<&str> = None;
                egui::ComboBox::from_id_salt("ff-settings-key-account")
                    .selected_text(RichText::new(&self.key_account).font(font_mono(12.0)))
                    .width(220.0)
                    .show_ui(ui, |ui| {
                        for &acc in KEY_ACCOUNTS {
                            let selected = self.key_account == acc;
                            if ui
                                .selectable_label(
                                    selected,
                                    RichText::new(acc).font(font_mono(12.0)),
                                )
                                .clicked()
                                && !selected
                            {
                                next_account = Some(acc);
                            }
                        }
                    });
                if let Some(acc) = next_account {
                    self.key_account.clear();
                    self.key_account.push_str(acc);
                    self.key_draft.reset();
                }
            });
            row_divider(ui, c);

            let is_saved = self.models.saved_key_accounts.contains(&self.key_account);
            if is_saved && !self.key_draft.replacing {
                labeled_row(ui, "Saved in Windows Credential Manager", p, |ui| {
                    if secondary_button(ui, "Replace", p, c).clicked() {
                        self.key_draft.begin_replacement();
                    }
                });
            } else {
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.key_draft.value)
                            .password(true)
                            .hint_text("Paste the key")
                            .desired_width((ui.available_width() - 80.0).max(160.0)),
                    );
                    let can_save = self.key_draft.can_save();
                    ui.add_enabled_ui(can_save, |ui| {
                        if primary_button(ui, "Save", c).clicked() {
                            let value = self.key_draft.value.trim().to_string();
                            actions.push(SettingsAction::SaveApiKey {
                                account: self.key_account.clone(),
                                value,
                            });
                        }
                    });
                });
            }

            if self.key_draft.save_failed {
                ui.label(
                    RichText::new("Could not save to Windows Credential Manager. Try again.")
                        .font(font_body(12.0))
                        .color(c.cutaway),
                );
            }

            callout_label(
                ui,
                "Keys stay in Windows Credential Manager. SkyStrike passes only the selected provider's key to the local brain process environment: never to logs or plain files.",
                p,
            );
        });
    }

    fn render_chatgpt_plan_row(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        c: &DrawerChrome,
        actions: &mut Vec<SettingsAction>,
    ) {
        let can_toggle = self.models.use_chatgpt_plan || self.models.chatgpt_sign_in.is_usable();
        if toggle_row(
            ui,
            "Use my ChatGPT plan",
            Some(
                "Uses your existing Codex CLI sign-in instead of an API key. SkyStrike never reads or stores your session token.",
            ),
            &mut self.models.use_chatgpt_plan,
            can_toggle,
            p,
            c,
        ) {
            actions.push(SettingsAction::UseChatGptPlanChanged(
                self.models.use_chatgpt_plan,
            ));
        }

        ui.horizontal(|ui| {
            let dot_color = if self.models.chatgpt_sign_in.is_usable() {
                c.landed
            } else {
                p.weak_text
            };
            status_circle(ui, dot_color);
            ui.label(
                RichText::new(self.models.chatgpt_sign_in.summary())
                    .font(font_body(12.0))
                    .color(p.weak_text),
            );
            if link_button(ui, "Check again", p.text_secondary).clicked() {
                actions.push(SettingsAction::CheckChatGptPlan);
            }
        });

        let mut cancel_sign_in = false;
        match &self.models.chatgpt_sign_in_flow {
            ChatGptSignInFlow::Waiting { page_url } => {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(
                            "Finish signing in on the page Codex opened in your browser.",
                        )
                        .font(font_body(12.0))
                        .color(p.text_secondary),
                    );
                    if link_button(ui, "Cancel", p.text_secondary).clicked() {
                        cancel_sign_in = true;
                        actions.push(SettingsAction::CancelChatGptSignIn);
                    }
                });
                if let Some(url) = page_url
                    && link_button(ui, "No page opened? Open the sign-in page", c.accent_hi)
                        .clicked()
                {
                    actions.push(SettingsAction::OpenUrl(url.clone()));
                }
            }
            ChatGptSignInFlow::Failed(why) => {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(why).font(font_body(12.0)).color(c.cutaway));
                    if self.models.chatgpt_sign_in != ChatGptSignIn::Missing
                        && link_button(ui, "Try again", p.text_secondary).clicked()
                    {
                        actions.push(SettingsAction::SignInChatGpt);
                    }
                });
            }
            ChatGptSignInFlow::Idle => {
                if self.models.chatgpt_sign_in.can_sign_in()
                    && secondary_button(ui, "Sign in with ChatGPT", p, c).clicked()
                {
                    actions.push(SettingsAction::SignInChatGpt);
                }
            }
        }
        if cancel_sign_in {
            self.models.chatgpt_sign_in_flow = ChatGptSignInFlow::Idle;
        }
    }

    fn render_safety(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        c: &DrawerChrome,
        actions: &mut Vec<SettingsAction>,
    ) {
        section_card(ui, "SAFETY", p, c, |ui| {
            if toggle_row(
                ui,
                "Ask before sending, deleting, paying or entering a password",
                Some("Off: SkyStrike asks only before quitting an app or closing a window or tab."),
                &mut self.safety.confirm_risky,
                true,
                p,
                c,
            ) {
                actions.push(SettingsAction::ConfirmRiskyChanged(
                    self.safety.confirm_risky,
                ));
            }
            row_divider(ui, c);

            labeled_row(ui, "Permission level", p, |ui| {
                let choices = [
                    (PermissionMode::RequestReview, "Review"),
                    (PermissionMode::Auto, "Auto"),
                    (PermissionMode::Turbo, "Turbo"),
                ];
                if let Some(next) =
                    segmented_picker(ui, &choices, self.safety.permission_mode, 210.0, p, c)
                {
                    self.safety.permission_mode = next;
                    actions.push(SettingsAction::PermissionModeChanged(next));
                }
            });
            let perm_note = match self.safety.permission_mode {
                PermissionMode::RequestReview => {
                    "Asks for physical F8 confirmation before high-risk and critical actions."
                }
                PermissionMode::Auto => {
                    "Allows routine actions automatically; holds critical actions for physical F8."
                }
                PermissionMode::Turbo => {
                    "Skips discretionary prompts. Irreversible controls and shell commands still require F8."
                }
            };
            callout_label(ui, perm_note, p);
            row_divider(ui, c);

            labeled_row(ui, "Countdown", p, |ui| {
                let can_inc = self.safety.countdown_secs < MAX_COUNTDOWN_SECS;
                let can_dec = self.safety.countdown_secs > MIN_COUNTDOWN_SECS;
                ui.add_enabled_ui(can_inc, |ui| {
                    if step_button(ui, "+", p, c).clicked() {
                        self.safety.countdown_secs =
                            (self.safety.countdown_secs + 1).min(MAX_COUNTDOWN_SECS);
                        actions.push(SettingsAction::CountdownChanged(self.safety.countdown_secs));
                    }
                });
                ui.add_enabled_ui(can_dec, |ui| {
                    if step_button(ui, "-", p, c).clicked() {
                        self.safety.countdown_secs = self
                            .safety
                            .countdown_secs
                            .saturating_sub(1)
                            .max(MIN_COUNTDOWN_SECS);
                        actions.push(SettingsAction::CountdownChanged(self.safety.countdown_secs));
                    }
                });
                ui.label(
                    RichText::new(format!("{} s", self.safety.countdown_secs))
                        .font(font_mono(12.5))
                        .color(p.text_secondary),
                );
            });
            callout_label(
                ui,
                "How long a confirmation waits. If you don't confirm in time, SkyStrike does not do it.",
                p,
            );
            row_divider(ui, c);

            if toggle_row(
                ui,
                "Allow Drive mode",
                Some("Drive uses your real mouse and keyboard. Press Esc twice to stop."),
                &mut self.safety.drive_consent,
                true,
                p,
                c,
            ) {
                if !self.safety.drive_consent && self.general.mode == AgentMode::Drive {
                    self.general.mode = AgentMode::DryRun;
                    actions.push(SettingsAction::ModeChanged(AgentMode::DryRun));
                }
                actions.push(SettingsAction::DriveConsentChanged(
                    self.safety.drive_consent,
                ));
            }
            row_divider(ui, c);

            labeled_row(ui, "Stop", p, |ui| {
                ui.label(
                    RichText::new("Esc twice, always on")
                        .font(font_body(12.5))
                        .color(p.text_secondary),
                );
                keycap(ui, "Esc Esc", false, p, c);
            });
            row_divider(ui, c);

            labeled_row(ui, "Pointer tolerance", p, |ui| {
                let choices = [
                    (PointerTolerance::Strict, "Strict"),
                    (PointerTolerance::Normal, "Normal"),
                    (PointerTolerance::Relaxed, "Relaxed"),
                ];
                if let Some(next) =
                    segmented_picker(ui, &choices, self.safety.pointer_tolerance, 224.0, p, c)
                {
                    self.safety.pointer_tolerance = next;
                    actions.push(SettingsAction::PointerToleranceChanged(next));
                }
            });
            let tol_note = match self.safety.pointer_tolerance {
                PointerTolerance::Strict => {
                    "Any deliberate nudge stops the agent right away. Used in Drive and Dry-run."
                }
                PointerTolerance::Normal => {
                    "Ignores tiny desk bumps; stops as soon as you move the mouse. Used in Drive and Dry-run."
                }
                PointerTolerance::Relaxed => {
                    "Allows larger incidental pointer jitter before taking over. Used in Drive and Dry-run."
                }
            };
            callout_label(ui, tol_note, p);
        });
    }

    fn render_shortcuts(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        c: &DrawerChrome,
        actions: &mut Vec<SettingsAction>,
    ) {
        // Capture pressed key while a recorder slot is armed.
        if let Some(slot) = self.recording_shortcut {
            let captured = ui.input(|i| {
                i.events.iter().find_map(|ev| {
                    if let Event::Key {
                        key,
                        pressed: true,
                        modifiers,
                        ..
                    } = ev
                    {
                        key_name_from_egui(*key).map(|name| {
                            Shortcut::new(name, ShortcutModifiers::from_egui(*modifiers))
                        })
                    } else {
                        None
                    }
                })
            });

            if let Some(candidate) = captured {
                if candidate.is_escape() && candidate.modifiers.is_empty() {
                    self.recording_shortcut = None;
                } else {
                    let conflict = self.validate_shortcut_for_slot(slot, &candidate);
                    let blocked = conflict.as_ref().is_some_and(|x| x.blocking);
                    self.shortcut_problem = conflict.map(|x| (slot, x));
                    if !blocked {
                        self.assign_shortcut(slot, Some(candidate.clone()));
                        actions.push(SettingsAction::ShortcutChanged {
                            slot,
                            shortcut: Some(candidate),
                        });
                    }
                    self.recording_shortcut = None;
                }
            }
        }

        section_card(ui, "KEYS", p, c, |ui| {
            self.render_shortcut_row(
                ui,
                "Push to talk (hold)",
                ShortcutSlot::Talk,
                false,
                p,
                c,
                actions,
            );
            row_divider(ui, c);

            self.render_shortcut_row(
                ui,
                "Open the command box",
                ShortcutSlot::OpenCommandBox,
                true,
                p,
                c,
                actions,
            );
            if let Some(note) = &self.shortcuts.open_shortcut_note {
                ui.label(RichText::new(note).font(font_body(12.0)).color(c.cutaway));
            }
            row_divider(ui, c);

            labeled_row(ui, "Stop everything", p, |ui| {
                keycap(ui, "Esc Esc", false, p, c);
            });
            row_divider(ui, c);

            self.render_shortcut_row(
                ui,
                "Also stop with",
                ShortcutSlot::ExtraStop,
                true,
                p,
                c,
                actions,
            );
            row_divider(ui, c);

            labeled_row(ui, "Confirm / cancel", p, |ui| {
                keycap(ui, "Esc", false, p, c);
                keycap(ui, "F8 / Enter", false, p, c);
            });

            if let Some(note) = &self.shortcuts.shortcut_note {
                ui.label(RichText::new(note).font(font_body(12.0)).color(c.cutaway));
            }
            row_divider(ui, c);

            callout_label(
                ui,
                "Esc twice always stops everything and cannot be changed. Shortcuts Windows already uses (window switching, copy/paste, lock screen and others) are refused.",
                p,
            );

            let is_default_talk = self.shortcuts.talk.modifiers == ShortcutModifiers::CTRL
                && self.shortcuts.talk.key == "Space";
            if !is_default_talk && link_button(ui, "Restore Ctrl+Space", c.accent_hi).clicked() {
                let default_talk = Shortcut::default_talk();
                self.shortcuts.talk = default_talk.clone();
                self.shortcut_problem = None;
                actions.push(SettingsAction::ShortcutChanged {
                    slot: ShortcutSlot::Talk,
                    shortcut: Some(default_talk),
                });
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn render_shortcut_row(
        &mut self,
        ui: &mut egui::Ui,
        label: &str,
        slot: ShortcutSlot,
        clearable: bool,
        p: &Palette,
        c: &DrawerChrome,
        actions: &mut Vec<SettingsAction>,
    ) {
        let recording = self.recording_shortcut == Some(slot);
        let has_current = self.shortcut_for_slot(slot).is_some();
        let display_text: Cow<'static, str> = if recording {
            Cow::Borrowed("Press keys...")
        } else {
            self.shortcut_for_slot(slot)
                .map(|s| Cow::Owned(s.display()))
                .unwrap_or(Cow::Borrowed("None"))
        };

        labeled_row(ui, label, p, |ui| {
            if clearable
                && has_current
                && !recording
                && secondary_button(ui, "Remove", p, c).clicked()
            {
                self.assign_shortcut(slot, None);
                if self
                    .shortcut_problem
                    .as_ref()
                    .is_some_and(|(s, _)| *s == slot)
                {
                    self.shortcut_problem = None;
                }
                actions.push(SettingsAction::ShortcutChanged {
                    slot,
                    shortcut: None,
                });
            }
            let btn_label = if recording { "Cancel" } else { "Change" };
            if secondary_button(ui, btn_label, p, c).clicked() {
                if recording {
                    self.recording_shortcut = None;
                } else {
                    self.recording_shortcut = Some(slot);
                    if self
                        .shortcut_problem
                        .as_ref()
                        .is_some_and(|(s, _)| *s == slot)
                    {
                        self.shortcut_problem = None;
                    }
                }
            }
            keycap(ui, &display_text, recording, p, c);
        });

        // Show active conflict (recorded refusal or soft warning on current binding).
        let stored_conflict = self
            .shortcut_problem
            .as_ref()
            .filter(|(s, _)| *s == slot)
            .map(|(_, conflict)| conflict);
        let computed_conflict;
        let active_conflict = if let Some(conflict) = stored_conflict {
            Some(conflict)
        } else {
            computed_conflict = self
                .shortcut_for_slot(slot)
                .and_then(|s| self.validate_shortcut_for_slot(slot, s));
            computed_conflict.as_ref()
        };

        if let Some(conflict) = active_conflict {
            let color = if conflict.blocking { c.cutaway } else { c.hold };
            ui.label(
                RichText::new(&conflict.message)
                    .font(font_body(11.5))
                    .color(color),
            );
        }
    }

    fn shortcut_for_slot(&self, slot: ShortcutSlot) -> Option<&Shortcut> {
        match slot {
            ShortcutSlot::Talk => Some(&self.shortcuts.talk),
            ShortcutSlot::OpenCommandBox => self.shortcuts.open_command_box.as_ref(),
            ShortcutSlot::ExtraStop => self.shortcuts.extra_stop.as_ref(),
        }
    }

    fn assign_shortcut(&mut self, slot: ShortcutSlot, value: Option<Shortcut>) {
        match slot {
            ShortcutSlot::Talk => {
                if let Some(v) = value {
                    self.shortcuts.talk = v;
                }
            }
            ShortcutSlot::OpenCommandBox => self.shortcuts.open_command_box = value,
            ShortcutSlot::ExtraStop => self.shortcuts.extra_stop = value,
        }
    }

    fn validate_shortcut_for_slot(
        &self,
        slot: ShortcutSlot,
        candidate: &Shortcut,
    ) -> Option<ShortcutConflict> {
        let mut others: [&Shortcut; 2] = [&self.shortcuts.talk, &self.shortcuts.talk];
        let mut len = 0;
        if slot != ShortcutSlot::Talk {
            others[len] = &self.shortcuts.talk;
            len += 1;
        }
        if slot != ShortcutSlot::OpenCommandBox
            && let Some(ref s) = self.shortcuts.open_command_box
        {
            others[len] = s;
            len += 1;
        }
        if slot != ShortcutSlot::ExtraStop
            && let Some(ref s) = self.shortcuts.extra_stop
        {
            others[len] = s;
            len += 1;
        }
        check_shortcut_conflict(candidate, &others[..len])
    }

    fn render_privacy(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        c: &DrawerChrome,
        actions: &mut Vec<SettingsAction>,
    ) {
        section_card(ui, "WHAT LEAVES YOUR PC", p, c, |ui| {
            labeled_row(ui, "Share", p, |ui| {
                let choices = [
                    (CaptureScope::WholeScreen, "Whole screen"),
                    (CaptureScope::SingleApp, "Private: one app"),
                ];
                if let Some(next) =
                    segmented_picker(ui, &choices, self.privacy.capture_scope, 240.0, p, c)
                {
                    self.privacy.capture_scope = next;
                    actions.push(SettingsAction::CaptureScopeChanged(next));
                }
            });

            if self.privacy.capture_scope == CaptureScope::SingleApp {
                row_divider(ui, c);
                labeled_row(ui, "App to share", p, |ui| {
                    let selected_label = if self.privacy.private_app.is_empty() {
                        "Pick an app"
                    } else {
                        self.privacy.private_app.as_str()
                    };
                    let mut next_app: Option<String> = None;
                    egui::ComboBox::from_id_salt("ff-settings-private-app")
                        .selected_text(selected_label)
                        .width(220.0)
                        .show_ui(ui, |ui| {
                            let is_empty = self.privacy.private_app.is_empty();
                            if ui.selectable_label(is_empty, "Pick an app").clicked() && !is_empty {
                                next_app = Some(String::new());
                            }
                            let choices =
                                app_choices(&self.privacy.running_apps, &self.privacy.private_app);
                            for app in &choices {
                                let selected = self.privacy.private_app == *app;
                                if ui.selectable_label(selected, app).clicked() && !selected {
                                    next_app = Some(app.clone());
                                }
                            }
                        });
                    if let Some(next) = next_app {
                        self.privacy.private_app = next.clone();
                        actions.push(SettingsAction::PrivateAppChanged(next));
                    }
                });
            }

            if !self.privacy.sending_summary.is_empty() {
                callout_label(
                    ui,
                    &format!("{}.", self.privacy.sending_summary.trim_end_matches('.')),
                    p,
                );
            }
            let scope_note = match self.privacy.capture_scope {
                CaptureScope::WholeScreen => {
                    "Every window on the display you are using streams to the model while SkyStrike runs, plus your voice and the text of the app you are using."
                }
                CaptureScope::SingleApp => {
                    "Only that app's windows are sent; everything else is blacked out, and SkyStrike reads and acts in that app only."
                }
            };
            callout_label(ui, scope_note, p);

            if self.privacy.memory_enabled {
                let mem_note = if self.privacy.memory_sent_to_cloud {
                    "A short summary of your saved preferences and recent tasks is included with cloud requests."
                } else {
                    "Memory is stored locally on this PC and only used by your local model."
                };
                callout_label(ui, mem_note, p);
            }
            if self.privacy.app_notes.enabled && !self.privacy.app_notes.apps.is_empty() {
                callout_label(
                    ui,
                    &format!(
                        "Per-app notes are sent to {} only while that app is active.",
                        self.privacy.app_notes.recipient_label
                    ),
                    p,
                );
            }
        });

        ui.add_space(12.0);
        section_card(ui, "WHAT THE MODEL SEES", p, c, |ui| {
            if toggle_row(
                ui,
                "Let the model see SkyStrike",
                Some("Off: the buddy, command pill and popover are hidden from screen capture."),
                &mut self.privacy.let_model_see_skystrike,
                true,
                p,
                c,
            ) {
                actions.push(SettingsAction::LetModelSeeSkyStrikeChanged(
                    self.privacy.let_model_see_skystrike,
                ));
            }
            row_divider(ui, c);

            if toggle_row(
                ui,
                "Hide password managers",
                Some(
                    "On: visible windows of 1Password, Bitwarden, KeePassXC, Dashlane, LastPass, Proton Pass, and Windows password prompts are masked black in every frame. Browser extension popups are not covered.",
                ),
                &mut self.privacy.hide_password_managers,
                true,
                p,
                c,
            ) {
                actions.push(SettingsAction::HidePasswordManagersChanged(
                    self.privacy.hide_password_managers,
                ));
            }
        });

        ui.add_space(12.0);
        section_card(ui, "MEMORY", p, c, |ui| {
            if toggle_row(
                ui,
                "Remember my recent tasks and preferences",
                Some(
                    "Kept only on this PC in %APPDATA%\\PWDS\\SkyStrike\\memory.json. A short summary goes to your chosen model with each request.",
                ),
                &mut self.privacy.memory_enabled,
                true,
                p,
                c,
            ) {
                actions.push(SettingsAction::MemoryEnabledChanged(
                    self.privacy.memory_enabled,
                ));
            }
            row_divider(ui, c);

            if self.privacy.memory.is_empty() {
                ui.label(
                    RichText::new("Nothing remembered yet.")
                        .font(font_body(12.0))
                        .color(p.weak_text),
                );
            } else {
                for pref in &self.privacy.memory.preferences {
                    labeled_row(ui, "Preference", p, |ui| {
                        ui.label(
                            RichText::new(&pref.text)
                                .font(font_body(12.0))
                                .color(p.text_secondary),
                        );
                    });
                }
                for task in &self.privacy.memory.tasks {
                    labeled_row(ui, "Task", p, |ui| {
                        ui.label(
                            RichText::new(&task.text)
                                .font(font_body(12.0))
                                .color(p.text_secondary),
                        );
                    });
                }
            }
            ui.add_space(4.0);
            ui.add_enabled_ui(!self.privacy.memory.is_empty(), |ui| {
                if secondary_button(ui, "Clear memory", p, c).clicked() {
                    self.privacy.memory = MemoryContents::default();
                    actions.push(SettingsAction::ClearMemory);
                }
            });
        });

        ui.add_space(12.0);
        self.render_app_notes_section(ui, p, c, actions);

        ui.add_space(12.0);
        section_card(ui, "PERMISSIONS", p, c, |ui| {
            if permission_row(
                ui,
                "Screen Capture",
                self.privacy.permissions.screen_capture_ok,
                "Open",
                true,
                p,
                c,
            ) {
                actions.push(SettingsAction::OpenPermission(
                    PermissionKind::ScreenCapture,
                ));
            }
            row_divider(ui, c);

            if permission_row(
                ui,
                &self.privacy.permissions.control_permission_name,
                self.privacy.permissions.accessibility_ok,
                "Open",
                true,
                p,
                c,
            ) {
                actions.push(SettingsAction::OpenPermission(
                    PermissionKind::Accessibility,
                ));
            }
            if let Some(note) = &self.privacy.permissions.control_note {
                callout_label(ui, note, p);
            }
            if let Some(stale) = &self.privacy.permissions.stale_grant_note {
                callout_label(ui, stale, p);
            }
            row_divider(ui, c);

            let mic_ok = self.privacy.permissions.microphone == MicrophoneAuthStatus::Authorized;
            let mic_btn =
                if self.privacy.permissions.microphone == MicrophoneAuthStatus::NotDetermined {
                    "Allow"
                } else {
                    "Open"
                };
            if permission_row(
                ui,
                "Microphone",
                mic_ok,
                mic_btn,
                !self.privacy.permissions.microphone_requesting,
                p,
                c,
            ) {
                actions.push(SettingsAction::OpenPermission(PermissionKind::Microphone));
            }
        });
    }

    fn render_app_notes_section(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        c: &DrawerChrome,
        actions: &mut Vec<SettingsAction>,
    ) {
        section_card(ui, "NOTES FOR ONE APP", p, c, |ui| {
            callout_label(
                ui,
                "Instructions the model follows in one app only, such as how to sign emails in your mail app. They never turn confirmations off.",
                p,
            );
            if !self.privacy.app_notes.enabled {
                ui.label(
                    RichText::new(
                        "Notes are off in the brain's config (app_notes = false), so none are sent.",
                    )
                    .font(font_body(12.0))
                    .color(p.weak_text),
                );
            }

            let working = self.privacy.app_notes.working;

            for (app, lines) in &self.privacy.app_notes.apps {
                row_divider(ui, c);
                ui.horizontal_top(|ui| {
                    ui.label(RichText::new(app).font(font_semibold(13.0)).color(p.text));
                    ui.with_layout(Layout::right_to_left(Align::Min), |ui| {
                        ui.add_enabled_ui(!working, |ui| {
                            if secondary_button(ui, "Remove", p, c).clicked() {
                                self.pending_remove_notes_app = Some(app.clone());
                            }
                        });
                        ui.vertical(|ui| {
                            for line in lines {
                                ui.label(
                                    RichText::new(line)
                                        .font(font_body(12.0))
                                        .color(p.text_secondary),
                                );
                            }
                        });
                    });
                });
            }

            // Inline destructive confirmation prompt before deleting all notes for an app.
            let mut confirm_remove = false;
            let mut cancel_remove = false;
            if let Some(target_app) = self.pending_remove_notes_app.as_deref() {
                ui.add_space(6.0);
                egui::Frame::new()
                    .fill(c.danger_soft)
                    .stroke(Stroke::new(1.0, c.cutaway))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(12, 10))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(format!("Remove all notes for {target_app}?"))
                                .font(font_semibold(13.0))
                                .color(p.text),
                        );
                        callout_label(
                            ui,
                            "Every note for this app is deleted. This cannot be undone.",
                            p,
                        );
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            let del_btn = egui::Button::new(
                                RichText::new("Remove all notes")
                                    .font(font_semibold(12.0))
                                    .color(Color32::WHITE),
                            )
                            .fill(p.danger_fill)
                            .corner_radius(CornerRadius::same(7))
                            .min_size(Vec2::new(112.0, 26.0));
                            if ui.add(del_btn).clicked() {
                                confirm_remove = true;
                            }
                            if secondary_button(ui, "Cancel", p, c).clicked() {
                                cancel_remove = true;
                            }
                        });
                    });
            }
            if confirm_remove {
                if let Some(target_app) = self.pending_remove_notes_app.take() {
                    self.privacy.app_notes.apps.remove(&target_app);
                    actions.push(SettingsAction::RemoveAppNotes { app: target_app });
                }
            } else if cancel_remove {
                self.pending_remove_notes_app = None;
            }

            row_divider(ui, c);
            labeled_row(ui, "App", p, |ui| {
                let app_label = if self.note_app.is_empty() {
                    "Choose a running app"
                } else {
                    self.note_app.as_str()
                };
                let mut next_note_app: Option<String> = None;
                egui::ComboBox::from_id_salt("ff-settings-note-app")
                    .selected_text(app_label)
                    .width(220.0)
                    .show_ui(ui, |ui| {
                        let is_empty = self.note_app.is_empty();
                        if ui
                            .selectable_label(is_empty, "Choose a running app")
                            .clicked()
                            && !is_empty
                        {
                            next_note_app = Some(String::new());
                        }
                        let saved_names: Vec<String> =
                            self.privacy.app_notes.apps.keys().cloned().collect();
                        let choices =
                            note_choices(&self.privacy.running_apps, &saved_names, &self.note_app);
                        for app in &choices {
                            let selected = self.note_app == *app;
                            if ui.selectable_label(selected, app).clicked() && !selected {
                                next_note_app = Some(app.clone());
                            }
                        }
                    });
                if let Some(next) = next_note_app {
                    self.note_app = next;
                }
            });

            ui.add(
                egui::TextEdit::singleline(&mut self.note_text)
                    .hint_text("One line, up to 200 characters")
                    .char_limit(MAX_APP_NOTE_CHARS)
                    .desired_width(f32::INFINITY),
            );

            let can_add =
                !working && !self.note_app.is_empty() && !self.note_text.trim().is_empty();
            ui.add_enabled_ui(can_add, |ui| {
                if secondary_button(ui, "Add note", p, c).clicked() {
                    let app = self.note_app.clone();
                    let note = self.note_text.trim().to_string();
                    self.privacy
                        .app_notes
                        .apps
                        .entry(app.clone())
                        .or_default()
                        .push(note.clone());
                    self.note_text.clear();
                    actions.push(SettingsAction::AddAppNote { app, note });
                }
            });

            if let Some(err) = &self.privacy.app_notes.error {
                ui.label(RichText::new(err).font(font_body(12.0)).color(c.cutaway));
            }
        });
    }

    fn render_about(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        c: &DrawerChrome,
        actions: &mut Vec<SettingsAction>,
    ) {
        section_card(ui, "", p, c, |ui| {
            ui.horizontal(|ui| {
                draw_drop_mark(ui, 36.0, c);
                ui.add_space(10.0);
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new(&self.about.app_name)
                            .font(font_display(18.0))
                            .color(p.text),
                    );
                    ui.label(
                        RichText::new(format!(
                            "Version {}. Open source, model-agnostic.",
                            self.about.version
                        ))
                        .font(font_body(12.5))
                        .color(p.text_secondary),
                    );
                });
            });
        });

        ui.add_space(12.0);
        section_card(ui, "SOMETHING NOT WORKING?", p, c, |ui| {
            ui.horizontal(|ui| {
                if secondary_button(ui, "Copy a report", p, c).clicked() {
                    actions.push(SettingsAction::CopyDiagnosticReport);
                }
                if let Some(note) = &self.report_note {
                    ui.label(
                        RichText::new(note)
                            .font(font_body(12.0))
                            .color(p.text_secondary),
                    );
                }
            });
            callout_label(ui, &self.about.diagnostic_contents, p);
        });
    }
}

// ---------------------------------------------------------------------------
// Custom PWDS 2026 Dark-Studio primitives
// ---------------------------------------------------------------------------

fn sidebar_row(
    ui: &mut egui::Ui,
    pane: SettingsPane,
    selected: bool,
    p: &Palette,
    c: &DrawerChrome,
) -> egui::Response {
    let desired = Vec2::new(ui.available_width(), 30.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());

    if ui.is_rect_visible(rect) {
        let bg = if selected {
            c.sidebar_active_fill
        } else if resp.hovered() {
            Color32::from_rgba_unmultiplied(p.text.r(), p.text.g(), p.text.b(), 14)
        } else {
            Color32::TRANSPARENT
        };
        ui.painter().rect_filled(rect, CornerRadius::same(7), bg);

        if selected {
            let indicator = Rect::from_min_size(
                Pos2::new(rect.min.x + 2.0, rect.min.y + 6.0),
                Vec2::new(3.0, rect.height() - 12.0),
            );
            ui.painter()
                .rect_filled(indicator, CornerRadius::same(2), c.accent);
        }

        // 20x20 rounded color icon badge
        let badge_rect = Rect::from_min_size(
            Pos2::new(rect.min.x + 10.0, rect.center().y - 10.0),
            Vec2::splat(20.0),
        );
        let badge_fill = pane.badge_color(c);
        ui.painter()
            .rect_filled(badge_rect, CornerRadius::same(5), badge_fill);
        ui.painter().text(
            badge_rect.center(),
            Align2::CENTER_CENTER,
            pane.glyph(),
            font_semibold(11.0),
            Color32::WHITE,
        );

        let text_color = if selected { p.text } else { p.text_secondary };
        let font = if selected {
            font_semibold(13.0)
        } else {
            font_body(13.0)
        };
        ui.painter().text(
            Pos2::new(badge_rect.max.x + 9.0, rect.center().y),
            Align2::LEFT_CENTER,
            pane.label(),
            font,
            text_color,
        );
    }

    resp
}

fn section_card(
    ui: &mut egui::Ui,
    title: &str,
    p: &Palette,
    c: &DrawerChrome,
    add_contents: impl FnOnce(&mut egui::Ui),
) {
    if !title.is_empty() {
        ui.label(
            RichText::new(title)
                .font(font_semibold(11.0))
                .color(p.weak_text),
        );
        ui.add_space(4.0);
    }
    egui::Frame::new()
        .fill(c.card_fill)
        .stroke(Stroke::new(1.0, c.hairline))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(14, 12))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);
            add_contents(ui);
        });
}

fn row_divider(ui: &mut egui::Ui, c: &DrawerChrome) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 1.0), Sense::hover());
    ui.painter()
        .rect_filled(rect, CornerRadius::ZERO, c.hairline);
}

fn labeled_row(
    ui: &mut egui::Ui,
    label: &str,
    p: &Palette,
    right_controls: impl FnOnce(&mut egui::Ui),
) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).font(font_body(13.0)).color(p.text));
        ui.with_layout(Layout::right_to_left(Align::Center), right_controls);
    });
}

fn callout_label(ui: &mut egui::Ui, text: &str, p: &Palette) {
    ui.label(
        RichText::new(text)
            .font(font_body(12.0))
            .color(p.text_secondary),
    );
}

/// Toggle row pairing title + optional muted subtitle with a custom-painted Strike Orange switch.
fn toggle_row(
    ui: &mut egui::Ui,
    title: &str,
    subtitle: Option<&str>,
    value: &mut bool,
    enabled: bool,
    p: &Palette,
    c: &DrawerChrome,
) -> bool {
    let mut changed = false;
    ui.add_enabled_ui(enabled, |ui| {
        ui.horizontal_top(|ui| {
            let text_w = (ui.available_width() - 46.0).max(120.0);
            ui.vertical(|ui| {
                ui.set_max_width(text_w);
                ui.label(RichText::new(title).font(font_body(13.0)).color(p.text));
                if let Some(sub) = subtitle {
                    ui.label(
                        RichText::new(sub)
                            .font(font_body(11.5))
                            .color(p.text_secondary),
                    );
                }
            });
            ui.with_layout(Layout::right_to_left(Align::Min), |ui| {
                if canopy_switch(ui, value, enabled, c).clicked() {
                    changed = true;
                }
            });
        });
    });
    changed
}

/// Capsule switch tinted Strike Orange (`#f97316`) even in unfocused windows (port of `CanopySwitch`).
fn canopy_switch(
    ui: &mut egui::Ui,
    on: &mut bool,
    enabled: bool,
    c: &DrawerChrome,
) -> egui::Response {
    let desired = Vec2::new(34.0, 20.0);
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, mut resp) = ui.allocate_exact_size(desired, sense);
    if enabled && resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }

    if ui.is_rect_visible(rect) {
        let radius = rect.height() * 0.5;
        let track_color = if *on {
            if enabled {
                c.accent
            } else {
                c.accent.gamma_multiply(0.55)
            }
        } else {
            c.switch_off_fill
        };
        ui.painter()
            .rect_filled(rect, CornerRadius::same(radius as u8), track_color);
        if resp.hovered() && enabled {
            ui.painter().rect_stroke(
                rect,
                CornerRadius::same(radius as u8),
                Stroke::new(1.0, c.accent_hi),
                StrokeKind::Inside,
            );
        }

        let thumb_x = if *on {
            rect.max.x - radius
        } else {
            rect.min.x + radius
        };
        let thumb_center = Pos2::new(thumb_x, rect.center().y);
        ui.painter()
            .circle_filled(thumb_center, radius - 2.0, Color32::WHITE);
    }

    resp
}

/// 4-way mode segmented control (`Dry-run`, `Background`, `Drive`, `Guide`).
fn mode_segments(
    ui: &mut egui::Ui,
    current: AgentMode,
    drive_allowed: bool,
    width: f32,
    p: &Palette,
    c: &DrawerChrome,
) -> Option<AgentMode> {
    let items = [
        (
            AgentMode::DryRun,
            "Dry-run",
            "Shows what it would do. Nothing is clicked.",
        ),
        (
            AgentMode::Background,
            "Background",
            "Acts in your private app while you keep working. Your pointer stays put.",
        ),
        (
            AgentMode::Drive,
            "Drive",
            "Uses your real mouse and keyboard. Move to take over.",
        ),
        (
            AgentMode::Guide,
            "Guide",
            "Explains, points and draws. You do the clicking; it never acts.",
        ),
    ];

    let mut chosen = None;
    egui::Frame::new()
        .fill(c.track_fill)
        .stroke(Stroke::new(1.0, c.hairline))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::same(2))
        .show(ui, |ui| {
            ui.set_min_width(width);
            ui.set_max_width(width);
            let seg_w = ((width - 10.0) / items.len() as f32).max(48.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for (mode, label, note) in items {
                    let disabled = mode == AgentMode::Drive && !drive_allowed;
                    let selected = current == mode;
                    let (rect, resp) = ui.allocate_exact_size(
                        Vec2::new(seg_w, 24.0),
                        if disabled {
                            Sense::hover()
                        } else {
                            Sense::click()
                        },
                    );
                    if ui.is_rect_visible(rect) {
                        if selected {
                            ui.painter()
                                .rect_filled(rect, CornerRadius::same(7), c.accent);
                        } else if resp.hovered() && !disabled {
                            ui.painter().rect_filled(
                                rect,
                                CornerRadius::same(7),
                                Color32::from_rgba_unmultiplied(
                                    p.text.r(),
                                    p.text.g(),
                                    p.text.b(),
                                    16,
                                ),
                            );
                        }
                        let fg = if selected {
                            c.accent_ink
                        } else if disabled {
                            p.weak_text.gamma_multiply(0.65)
                        } else {
                            p.text_secondary
                        };
                        ui.painter().text(
                            rect.center(),
                            Align2::CENTER_CENTER,
                            label,
                            if selected {
                                font_semibold(11.5)
                            } else {
                                font_body(11.5)
                            },
                            fg,
                        );
                    }
                    let tip = if disabled {
                        "Turn on Allow Drive mode in Safety first"
                    } else {
                        note
                    };
                    let resp = resp.on_hover_text(tip);
                    if !disabled && resp.clicked() && !selected {
                        chosen = Some(mode);
                    }
                }
            });
        });
    chosen
}

/// Generic sunken-track segmented control used for Theme, Speed, Pointer speed, and Tolerance.
fn segmented_picker<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    options: &[(T, &str)],
    current: T,
    width: f32,
    p: &Palette,
    c: &DrawerChrome,
) -> Option<T> {
    let mut chosen = None;
    egui::Frame::new()
        .fill(c.track_fill)
        .stroke(Stroke::new(1.0, c.hairline))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::same(2))
        .show(ui, |ui| {
            ui.set_min_width(width);
            ui.set_max_width(width);
            let seg_w = ((width - 4.0 - (options.len().saturating_sub(1) as f32 * 2.0))
                / options.len().max(1) as f32)
                .max(44.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for &(val, label) in options {
                    let selected = val == current;
                    let (rect, resp) =
                        ui.allocate_exact_size(Vec2::new(seg_w, 24.0), Sense::click());
                    if ui.is_rect_visible(rect) {
                        if selected {
                            ui.painter()
                                .rect_filled(rect, CornerRadius::same(7), c.accent);
                        } else if resp.hovered() {
                            ui.painter().rect_filled(
                                rect,
                                CornerRadius::same(7),
                                Color32::from_rgba_unmultiplied(
                                    p.text.r(),
                                    p.text.g(),
                                    p.text.b(),
                                    16,
                                ),
                            );
                        }
                        let fg = if selected {
                            c.accent_ink
                        } else {
                            p.text_secondary
                        };
                        ui.painter().text(
                            rect.center(),
                            Align2::CENTER_CENTER,
                            label,
                            if selected {
                                font_semibold(11.5)
                            } else {
                                font_body(11.5)
                            },
                            fg,
                        );
                    }
                    if resp.clicked() && !selected {
                        chosen = Some(val);
                    }
                }
            });
        });
    chosen
}

fn keycap(ui: &mut egui::Ui, text: &str, lit: bool, p: &Palette, c: &DrawerChrome) {
    let stroke = if lit {
        Stroke::new(1.5, c.accent)
    } else {
        Stroke::new(1.0, c.hairline_strong)
    };
    egui::Frame::new()
        .fill(c.keycap_fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.label(RichText::new(text).font(font_mono(11.5)).color(if lit {
                c.accent_hi
            } else {
                p.text
            }));
        });
}

fn status_dot(ui: &mut egui::Ui, status: BrainConnectionStatus, p: &Palette, c: &DrawerChrome) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        status_circle(ui, status.dot_color(p, c));
        ui.label(
            RichText::new(status.label())
                .font(font_body(11.5))
                .color(p.text_secondary),
        );
    });
}

fn status_circle(ui: &mut egui::Ui, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
    ui.painter().circle_filled(rect.center(), 3.5, color);
}

fn permission_row(
    ui: &mut egui::Ui,
    name: &str,
    ok: bool,
    button_label: &str,
    enabled: bool,
    p: &Palette,
    c: &DrawerChrome,
) -> bool {
    let mut clicked = false;
    labeled_row(ui, name, p, |ui| {
        ui.add_enabled_ui(enabled, |ui| {
            if secondary_button(ui, button_label, p, c).clicked() {
                clicked = true;
            }
        });
        let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::hover());
        if ok {
            ui.painter().circle_filled(dot_rect.center(), 6.0, c.landed);
            ui.painter().text(
                dot_rect.center(),
                Align2::CENTER_CENTER,
                "ok",
                font_semibold(8.0),
                Color32::WHITE,
            );
        } else {
            ui.painter()
                .circle_stroke(dot_rect.center(), 5.5, Stroke::new(1.5, p.weak_text));
        }
    });
    clicked
}

fn primary_button(ui: &mut egui::Ui, label: &str, c: &DrawerChrome) -> egui::Response {
    let btn = egui::Button::new(
        RichText::new(label)
            .font(font_semibold(12.5))
            .color(c.accent_ink),
    )
    .fill(c.accent)
    .stroke(Stroke::new(1.0, c.accent_hi))
    .corner_radius(CornerRadius::same(7))
    .min_size(Vec2::new(64.0, 26.0));
    ui.add(btn)
}

fn secondary_button(
    ui: &mut egui::Ui,
    label: &str,
    p: &Palette,
    c: &DrawerChrome,
) -> egui::Response {
    let btn = egui::Button::new(RichText::new(label).font(font_semibold(12.0)).color(p.text))
        .fill(c.keycap_fill)
        .stroke(Stroke::new(1.0, c.hairline_strong))
        .corner_radius(CornerRadius::same(7))
        .min_size(Vec2::new(54.0, 26.0));
    ui.add(btn)
}

fn step_button(ui: &mut egui::Ui, glyph: &str, p: &Palette, c: &DrawerChrome) -> egui::Response {
    let btn = egui::Button::new(RichText::new(glyph).font(font_semibold(13.0)).color(p.text))
        .fill(c.keycap_fill)
        .stroke(Stroke::new(1.0, c.hairline_strong))
        .corner_radius(CornerRadius::same(6))
        .min_size(Vec2::new(26.0, 24.0));
    ui.add(btn)
}

fn link_button(ui: &mut egui::Ui, label: &str, color: Color32) -> egui::Response {
    ui.add(egui::Button::new(RichText::new(label).font(font_body(12.0)).color(color)).frame(false))
}

/// Custom-painted SkyStrike/Freefall brand drop badge.
fn draw_drop_mark(ui: &mut egui::Ui, size: f32, c: &DrawerChrome) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let center = rect.center();
    let r = size * 0.44;
    ui.painter().circle_filled(center, r, c.accent);
    ui.painter().circle_filled(
        Pos2::new(center.x - r * 0.24, center.y - r * 0.24),
        r * 0.34,
        c.accent_hi,
    );
    ui.painter()
        .circle_stroke(center, r, Stroke::new(1.0, Color32::from_white_alpha(200)));
}

fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) => {
            let mut out = String::with_capacity(s.len());
            for c in first.to_uppercase() {
                out.push(c);
            }
            out.push_str(chars.as_str());
            out
        }
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::apply_studio_visuals;

    fn render_drawer_frame(
        ctx: &egui::Context,
        state: &mut SettingsDrawerState,
        size: Vec2,
    ) -> Vec<SettingsAction> {
        let mut emitted = Vec::new();
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                ..Default::default()
            },
            |ui| {
                emitted = state.show_drawer(ui.ctx());
            },
        );
        out.textures_delta.clear();
        emitted
    }

    #[test]
    fn all_seven_panes_render_cleanly_in_dark_and_light_themes() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        for theme in [ThemeChoice::Dark, ThemeChoice::Light] {
            let mut state = SettingsDrawerState::new();
            state.open = true;
            state.general.theme = theme;
            state.privacy.capture_scope = CaptureScope::SingleApp;
            state.privacy.running_apps = vec!["Notepad".into(), "Code".into()];
            state.privacy.private_app = "Notepad".into();
            state.privacy.memory_enabled = true;
            state.privacy.memory.preferences.push(MemoryEntry {
                id: "p1".into(),
                text: "Prefer concise replies".into(),
            });
            state
                .privacy
                .app_notes
                .apps
                .insert("Mail".into(), vec!["Sign with Regards".into()]);
            state.models.lan_host_awaiting_allow = Some("192.168.1.42".into());
            state.models.offers_retry = true;
            state.voice.speak_replies = true;

            for &pane in SettingsPane::ALL {
                state.pane = pane;
                let actions = render_drawer_frame(&ctx, &mut state, Vec2::new(960.0, 680.0));
                assert!(
                    actions.is_empty(),
                    "passive render emitted actions: {actions:?}"
                );
            }
        }
    }

    #[test]
    fn closed_drawer_emits_nothing_and_renders_nothing() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let mut state = SettingsDrawerState::new();
        assert!(!state.open);

        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let actions = state.show_drawer(ui.ctx());
            assert!(actions.is_empty());
        });
        let shapes_count = out.shapes.len();
        out.textures_delta.clear();
        assert_eq!(shapes_count, 0);
    }

    #[test]
    fn escape_closes_drawer_unless_confirming_or_recording() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        // 1. Escape cancels pending note deletion first.
        let mut state = SettingsDrawerState::new();
        state.open_pane(SettingsPane::Privacy);
        state.pending_remove_notes_app = Some("Mail".into());
        let esc_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 640.0))),
            events: vec![Event::Key {
                key: Key::Escape,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            }],
            ..Default::default()
        };
        let mut out = ctx.run_ui(esc_input.clone(), |ui| {
            let actions = state.show_drawer(ui.ctx());
            assert!(actions.is_empty());
        });
        out.textures_delta.clear();
        assert!(state.open);
        assert!(state.pending_remove_notes_app.is_none());

        // 2. Next Escape closes the drawer.
        let mut closed_actions = Vec::new();
        let mut out = ctx.run_ui(esc_input, |ui| {
            closed_actions = state.show_drawer(ui.ctx());
        });
        out.textures_delta.clear();
        assert!(!state.open);
        assert_eq!(closed_actions, vec![SettingsAction::CloseDrawer]);
    }

    #[test]
    fn shortcut_rules_block_escape_duplicates_plain_typing_and_os_chords() {
        let talk = Shortcut::default_talk();
        let open = Shortcut::default_open();

        // Bare Esc is always blocked.
        let esc = Shortcut::new("Esc", ShortcutModifiers::NONE);
        let c = check_shortcut_conflict(&esc, &[&talk]).unwrap();
        assert!(c.blocking);

        // Duplicate of another SkyStrike shortcut is blocked.
        let c = check_shortcut_conflict(&open, &[&talk, &open]).unwrap();
        assert!(c.blocking);
        assert!(c.message.contains("already a SkyStrike shortcut"));

        // Plain typing (or Shift-only letter) is blocked.
        let plain_k = Shortcut::new("K", ShortcutModifiers::NONE);
        assert!(check_shortcut_conflict(&plain_k, &[]).unwrap().blocking);
        let shift_k = Shortcut::new(
            "K",
            ShortcutModifiers {
                shift: true,
                ..ShortcutModifiers::NONE
            },
        );
        assert!(check_shortcut_conflict(&shift_k, &[]).unwrap().blocking);

        // Bare function key is allowed.
        let f9 = Shortcut::new("F9", ShortcutModifiers::NONE);
        assert!(check_shortcut_conflict(&f9, &[]).is_none());

        // Windows reserved chords are blocked.
        let ctrl_c = Shortcut::new("C", ShortcutModifiers::CTRL);
        assert!(check_shortcut_conflict(&ctrl_c, &[]).unwrap().blocking);
        let alt_tab = Shortcut::new(
            "Tab",
            ShortcutModifiers {
                alt: true,
                ..ShortcutModifiers::NONE
            },
        );
        assert!(check_shortcut_conflict(&alt_tab, &[]).unwrap().blocking);

        // Ctrl+Space produces a non-blocking IME warning.
        let soft = check_shortcut_conflict(&talk, &[]).unwrap();
        assert!(!soft.blocking);
    }

    #[test]
    fn shortcut_recorder_captures_valid_key_and_rejects_blocked_key() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let mut state = SettingsDrawerState::new();
        state.open_pane(SettingsPane::Shortcuts);
        state.recording_shortcut = Some(ShortcutSlot::ExtraStop);

        // Try a blocked chord: Ctrl+C
        let mut actions = Vec::new();
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 640.0))),
                events: vec![Event::Key {
                    key: Key::C,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::CTRL,
                }],
                ..Default::default()
            },
            |ui| {
                actions = state.show_drawer(ui.ctx());
            },
        );
        out.textures_delta.clear();
        assert!(actions.is_empty());
        assert!(state.shortcuts.extra_stop.is_none());
        assert!(state.recording_shortcut.is_none());
        let is_blocking = state
            .shortcut_problem
            .as_ref()
            .is_some_and(|(_, c)| c.blocking);
        assert!(is_blocking);

        // Now record a valid chord: Ctrl+Alt+K
        state.recording_shortcut = Some(ShortcutSlot::ExtraStop);
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 640.0))),
                events: vec![Event::Key {
                    key: Key::K,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers {
                        ctrl: true,
                        alt: true,
                        ..Modifiers::NONE
                    },
                }],
                ..Default::default()
            },
            |ui| {
                actions = state.show_drawer(ui.ctx());
            },
        );
        out.textures_delta.clear();
        let expected = Shortcut::new(
            "K",
            ShortcutModifiers {
                ctrl: true,
                alt: true,
                shift: false,
                win: false,
            },
        );
        assert_eq!(state.shortcuts.extra_stop.as_ref(), Some(&expected));
        assert_eq!(
            actions,
            vec![SettingsAction::ShortcutChanged {
                slot: ShortcutSlot::ExtraStop,
                shortcut: Some(expected),
            }]
        );
    }

    #[test]
    fn speech_install_state_machine_enforces_single_active_download_and_monotonic_progress() {
        let mut install = SpeechInstallState::default_catalog();
        // Parakeet V3 starts Ready -> cannot redownload.
        assert!(!install.begin_download("parakeet:v3"));

        // Moonshine starts Missing -> can download.
        assert!(install.begin_download("moonshine:base"));
        assert_eq!(install.busy_model(), Some("moonshine:base"));
        // Second simultaneous download is refused.
        assert!(!install.begin_download("whisper:small"));

        install.update_download_progress(0.45);
        install.update_download_progress(0.20); // Regression ignored
        assert_eq!(
            install.find("moonshine:base").unwrap().state,
            SpeechModelState::Downloading(0.45)
        );

        let ready = install.finish_download(true, None);
        assert_eq!(ready.as_deref(), Some("moonshine:base"));
        assert_eq!(
            install.find("moonshine:base").unwrap().state,
            SpeechModelState::Ready
        );
        assert!(install.busy_model().is_none());

        // Start Whisper then cancel -> back to Missing.
        assert!(install.begin_download("whisper:small"));
        assert_eq!(install.cancel_download().as_deref(), Some("whisper:small"));
        assert_eq!(
            install.find("whisper:small").unwrap().state,
            SpeechModelState::Missing
        );

        // Removing a ready model transitions back to Missing.
        install.mark_removed("moonshine:base");
        assert_eq!(
            install.find("moonshine:base").unwrap().state,
            SpeechModelState::Missing
        );
    }

    #[test]
    fn app_and_note_choices_preserve_saved_selection_and_deduplicate() {
        let running = vec!["Chrome".into(), "Code".into(), "notepad".into()];
        let choices = app_choices(&running, "Slack");
        assert_eq!(choices, vec!["Slack", "Chrome", "Code", "notepad"]);

        let saved = vec!["NOTEPAD".into(), "Mail".into()];
        let note_list = note_choices(&running, &saved, "Notepad");
        assert_eq!(note_list, vec!["Notepad", "Chrome", "Code", "Mail"]);
    }

    #[test]
    fn resolve_microphone_detects_unplugged_device() {
        let devices = vec![AudioInputDevice {
            uid: "mic-1".into(),
            name: "Studio USB Mic".into(),
        }];
        assert_eq!(
            resolve_microphone(Some("mic-1"), &devices).map(|d| d.name.as_str()),
            Some("Studio USB Mic")
        );
        assert!(resolve_microphone(Some("mic-unplugged"), &devices).is_none());
        assert!(resolve_microphone(None, &devices).is_none());
    }

    #[test]
    fn execution_speed_scalar_roundtrip() {
        for speed in ExecutionSpeed::ALL {
            assert_eq!(ExecutionSpeed::from_scalar(speed.scalar()), *speed);
        }
    }

    #[test]
    fn keychain_draft_lifecycle_and_completion() {
        let mut state = SettingsDrawerState::new();
        assert!(!state.key_draft.can_save());
        state.key_draft.value = "   ".into();
        assert!(!state.key_draft.can_save());
        state.key_draft.value = "sk-test-123".into();
        assert!(state.key_draft.can_save());

        state.complete_key_save("OPENAI_API_KEY", false);
        assert!(state.key_draft.save_failed);
        assert!(!state.models.saved_key_accounts.contains("OPENAI_API_KEY"));

        state.complete_key_save("OPENAI_API_KEY", true);
        assert!(!state.key_draft.save_failed);
        assert!(state.key_draft.value.is_empty());
        assert!(state.models.saved_key_accounts.contains("OPENAI_API_KEY"));
    }

    #[test]
    fn embedded_view_renders_with_all_panes() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let mut state = SettingsDrawerState::new();
        for &pane in SettingsPane::ALL {
            state.pane = pane;
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(720.0, 540.0))),
                    ..Default::default()
                },
                |ui| {
                    let actions = state.show_embedded(ui);
                    assert!(actions.is_empty());
                },
            );
            out.textures_delta.clear();
        }
    }
}
