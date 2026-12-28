//! Pure-Rust `egui` port of Opensky's first-run setup wizard and setup window
//! coordinator (`opensky/app/setup.js` + `opensky/app/setup-window.js`).
//!
//! Includes the supporting helpers directly used by setup:
//! - AI catalog & local API key recognition (`app/ai.js`)
//! - Drag-into-Settings helper panel (`app/helper.js`)
//! - Floating desktop practice coach panel (`app/coach.js`)
//! - Static "Things you can say" example cards (`app/examples.js`)
//! - Altitude-driven sky backdrop & mountain-ridge voice waveform (`app/sky.js`, `app/wave.js`)
//! - Setup design tokens & platform radii (`app/tokens.css`, `app/setup.css`)
//!
//! Every OS/IPC side effect is emitted as a declarative [`OsSetupAction`] or
//! [`SetupWindowCommand`] so the state machine and all three surfaces are
//! deterministic, pure-Rust, and exhaustively testable without Electron.

use std::borrow::Cow;
use std::fmt::Write as _;
use std::sync::OnceLock;

use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Id, Key, Layout, Margin, Mesh, Painter, Pos2,
    Rect, Response, RichText, Sense, Shape, Stroke, StrokeKind, Ui, Vec2,
};
use serde::{Deserialize, Serialize};

// ============================================================================
// Constants & Geometry (`setup-window.js`, `setup.css`, `tokens.css`)
// ============================================================================

/// Canonical setup window dimensions in logical pixels (`720 x 596`).
pub const SETUP_WINDOW_WIDTH: f32 = 720.0;
pub const SETUP_WINDOW_HEIGHT: f32 = 596.0;
pub const SETUP_WINDOW_SIZE: Vec2 = Vec2::new(SETUP_WINDOW_WIDTH, SETUP_WINDOW_HEIGHT);

/// Minimum scale factor when fitting the setup window on small displays.
pub const SETUP_WINDOW_MIN_SCALE: f32 = 0.8;
/// Outer work-area padding reserved around the setup window.
pub const SETUP_WINDOW_PADDING: f32 = 32.0;
/// Vertical placement bias (slightly below center to leave room for the bar above).
pub const SETUP_WINDOW_Y_BIAS: f32 = 0.55;

/// Canonical macOS drag-into-System-Settings helper window size (`500 x 112`).
pub const HELPER_WINDOW_WIDTH: f32 = 500.0;
pub const HELPER_WINDOW_HEIGHT: f32 = 112.0;
pub const HELPER_WINDOW_SIZE: Vec2 = Vec2::new(HELPER_WINDOW_WIDTH, HELPER_WINDOW_HEIGHT);
/// Bottom margin from desktop work area for the helper window.
pub const HELPER_BOTTOM_MARGIN: f32 = 28.0;
/// Permission polling cadence (ms) while the helper window is open.
pub const HELPER_POLL_INTERVAL_MS: u64 = 500;

/// Floating desktop practice coach panel dimensions and margins.
pub const COACH_MAX_WIDTH: f32 = 660.0;
pub const COACH_HORIZONTAL_GUTTER: f32 = 140.0;
pub const COACH_DEFAULT_HEIGHT: f32 = 158.0;
pub const COACH_MIN_HEIGHT: f32 = 120.0;
pub const COACH_MAX_HEIGHT: f32 = 320.0;
pub const COACH_BOTTOM_MARGIN: f32 = 22.0;

/// Vertical altimeter rail height and tick density (`setup.js`, `setup.css`).
pub const RAIL_HEIGHT_PX: f32 = 368.0;
pub const RAIL_TICKS_PER_STEP: usize = 4;
pub const RAIL_NEEDLE_OFFSET_PX: f32 = 0.7;

/// Fallback delay (ms) to show a window after `did-finish-load` if first paint stalls.
pub const WHEN_DRAWN_FALLBACK_MS: u64 = 1000;
/// Delay (ms) before showing the "Nothing yet" hint on the voice check screen.
pub const VOICE_HINT_TIMEOUT_MS: u64 = 8000;
/// Polling cadence (ms) for macOS microphone permission changes.
pub const MIC_POLL_INTERVAL_MS: u64 = 800;
/// Visual press duration (ms) for keycaps on the shortcut screen.
pub const SHORTCUT_FLASH_MS: u64 = 220;
/// Maximum number of models rendered from a custom OpenAI-compatible server.
pub const SERVER_VISIBLE_MODEL_LIMIT: usize = 40;
/// Vertical scroll distance (px) for the "Things you can say" roll preview.
pub const EXAMPLE_ROLL_STEP_PX: f32 = 294.0;
/// Local voice trial sample rate (Hz) used by `setup-window.js`.
pub const TRIAL_SAMPLE_RATE_HZ: u32 = 16_000;
/// Sky climb transition duration (ms) matching `sky.js` / `tokens.css`.
pub const SKY_CLIMB_DURATION_MS: f32 = 1400.0;
/// Motion timing for text arrival (ms) matching `tokens.css`.
pub const ARRIVE_DURATION_MS: f32 = 700.0;
/// Fixed timestamp (s) used for static sky rendering when reduced motion is enabled.
pub const REDUCED_MOTION_SKY_TIME_S: f64 = 52.0;

// ============================================================================
// Design Tokens (`tokens.css`, `setup.css`)
// ============================================================================

/// Color palette ported from `opensky/app/tokens.css`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OsSetupPalette {
    pub text: Color32,
    pub text_2: Color32,
    pub text_3: Color32,
    pub on_light: Color32,
    pub on_light_2: Color32,
    pub surface_top: Color32,
    pub surface_bottom: Color32,
    pub surface_solid: Color32,
    pub well: Color32,
    pub line: Color32,
    pub fill: Color32,
    pub fill_hover: Color32,
    pub primary: Color32,
    pub accent: Color32,
    pub sky: Color32,
    pub ice: Color32,
    pub indigo: Color32,
    pub ok: Color32,
    pub warn: Color32,
    pub stop: Color32,
    pub shadow: Color32,
    pub glow: Color32,
    pub off: Color32,
    pub key_face: Color32,
    pub key_side: Color32,
    pub daylight: Color32,
}

impl Default for OsSetupPalette {
    fn default() -> Self {
        Self::OPENSKY
    }
}

impl OsSetupPalette {
    pub const OPENSKY: Self = Self {
        text: Color32::WHITE,
        text_2: Color32::from_rgba_unmultiplied_const(0xD3, 0xE3, 0xFA, 0xD9),
        text_3: Color32::from_rgba_unmultiplied_const(0xC9, 0xDC, 0xF8, 0xB8),
        on_light: Color32::from_rgb(0x0A, 0x23, 0x50),
        on_light_2: Color32::from_rgb(0x2B, 0x4A, 0x76),
        surface_top: Color32::from_rgba_unmultiplied_const(0x22, 0x36, 0x5F, 0xF7),
        surface_bottom: Color32::from_rgba_unmultiplied_const(0x10, 0x1C, 0x3A, 0xFA),
        surface_solid: Color32::from_rgb(0x1A, 0x2A, 0x4D),
        well: Color32::from_rgba_unmultiplied_const(0x04, 0x10, 0x2C, 0x99),
        line: Color32::from_rgba_unmultiplied_const(0xFF, 0xFF, 0xFF, 0x1F),
        fill: Color32::from_rgba_unmultiplied_const(0xFF, 0xFF, 0xFF, 0x1C),
        fill_hover: Color32::from_rgba_unmultiplied_const(0xFF, 0xFF, 0xFF, 0x30),
        primary: Color32::WHITE,
        accent: Color32::from_rgb(0x17, 0x63, 0xE6),
        sky: Color32::from_rgb(0x26, 0x8B, 0xFF),
        ice: Color32::from_rgb(0x66, 0xD7, 0xFF),
        indigo: Color32::from_rgb(0x38, 0x44, 0xDF),
        ok: Color32::from_rgb(0x4F, 0xE0, 0xB0),
        warn: Color32::from_rgb(0xFF, 0xC8, 0x61),
        stop: Color32::from_rgb(0xFF, 0x8D, 0x85),
        shadow: Color32::from_rgba_unmultiplied_const(0x02, 0x07, 0x15, 0xA6),
        glow: Color32::from_rgba_unmultiplied_const(0x7C, 0xC4, 0xFF, 0x80),
        off: Color32::from_rgb(0x59, 0x63, 0x7A),
        key_face: Color32::from_rgb(0xD7, 0xE7, 0xFA),
        key_side: Color32::from_rgb(0x7F, 0x9F, 0xC6),
        daylight: Color32::from_rgb(0xEE, 0xF6, 0xFF),
    };
}

/// Platform-aware corner radii matching `tokens.css` (macOS rounded vs `.win`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OsSetupRadii {
    pub window: u8,
    pub sheet: u8,
    pub card: u8,
    pub tile: u8,
    pub control: u8,
    pub small: u8,
    pub pill: u8,
}

impl OsSetupRadii {
    #[must_use]
    pub const fn for_platform(platform: SetupPlatform) -> Self {
        match platform {
            SetupPlatform::Win32 => Self {
                window: 8,
                sheet: 12,
                card: 8,
                tile: 8,
                control: 6,
                small: 4,
                pill: 8,
            },
            SetupPlatform::Darwin | SetupPlatform::Linux => Self {
                window: 24,
                sheet: 22,
                card: 20,
                tile: 14,
                control: 10,
                small: 6,
                pill: 255,
            },
        }
    }
}

// ============================================================================
// Platform, Permissions, Languages & Prefs (`setup.js`)
// ============================================================================

/// Target platform matching Node/Electron `process.platform`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SetupPlatform {
    Darwin,
    #[default]
    Win32,
    Linux,
}

impl SetupPlatform {
    /// Returns the compile-time host platform.
    #[must_use]
    pub const fn current() -> Self {
        if cfg!(target_os = "macos") {
            Self::Darwin
        } else if cfg!(target_os = "windows") {
            Self::Win32
        } else {
            Self::Linux
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Darwin => "darwin",
            Self::Win32 => "win32",
            Self::Linux => "linux",
        }
    }

    #[must_use]
    pub const fn is_mac(self) -> bool {
        matches!(self, Self::Darwin)
    }

    #[must_use]
    pub const fn is_windows(self) -> bool {
        matches!(self, Self::Win32)
    }

    #[must_use]
    pub const fn is_linux(self) -> bool {
        matches!(self, Self::Linux)
    }

    /// Mirrors `here()` in `setup.js`.
    #[must_use]
    pub const fn here_label(self) -> &'static str {
        match self {
            Self::Darwin => "this Mac",
            Self::Win32 => "this PC",
            Self::Linux => "this computer",
        }
    }
}

/// Permission status string values returned by Opensky's permissions probe.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PermissionStatus {
    #[default]
    Unknown,
    Allow,
    Settings,
    Restricted,
    Test,
    Help,
    Ready,
}

impl PermissionStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Allow => "allow",
            Self::Settings => "settings",
            Self::Restricted => "restricted",
            Self::Test => "test",
            Self::Help => "help",
            Self::Ready => "ready",
        }
    }

    #[must_use]
    pub fn from_str_lossy(value: &str) -> Self {
        let trimmed = value.trim();
        if trimmed.eq_ignore_ascii_case("allow") {
            Self::Allow
        } else if trimmed.eq_ignore_ascii_case("settings") {
            Self::Settings
        } else if trimmed.eq_ignore_ascii_case("restricted") {
            Self::Restricted
        } else if trimmed.eq_ignore_ascii_case("test") {
            Self::Test
        } else if trimmed.eq_ignore_ascii_case("help") {
            Self::Help
        } else if trimmed.eq_ignore_ascii_case("ready") {
            Self::Ready
        } else {
            Self::Unknown
        }
    }
}

/// OS permission snapshot for microphone, input control, and screen capture.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetupPermissions {
    pub mic: PermissionStatus,
    pub input: PermissionStatus,
    pub screen: PermissionStatus,
}

/// Spoken language entry used to pick the localized `"Scroll down"` phrase.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpokenLanguage {
    pub id: String,
    pub examples: Vec<String>,
}

/// Preferences snapshot mirrored from Opensky's main process into setup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetupPrefs {
    pub platform: SetupPlatform,
    pub locale: String,
    pub language: String,
    pub languages: Vec<SpokenLanguage>,
    pub voice: bool,
    pub packaged_voice: bool,
    pub gnome: bool,
    pub configured: bool,
    pub onboarded: bool,
    pub provider: String,
    pub hears: String,
    pub custom_base_url: String,
    pub shortcut_keys: Vec<String>,
    pub start_at_login: bool,
    pub start_at_login_available: bool,
    pub permissions: SetupPermissions,
}

impl Default for SetupPrefs {
    fn default() -> Self {
        let platform = SetupPlatform::current();
        let default_keys = if platform.is_mac() {
            vec!["⌥".to_owned(), "Space".to_owned()]
        } else {
            vec!["Ctrl".to_owned(), "Space".to_owned()]
        };
        Self {
            platform,
            locale: "en".to_owned(),
            language: "auto".to_owned(),
            languages: vec![SpokenLanguage {
                id: "en".to_owned(),
                examples: vec!["Scroll down".to_owned()],
            }],
            voice: true,
            packaged_voice: true,
            gnome: false,
            configured: false,
            onboarded: false,
            provider: "chatgpt".to_owned(),
            hears: "local".to_owned(),
            custom_base_url: String::new(),
            shortcut_keys: default_keys,
            start_at_login: false,
            start_at_login_available: true,
            permissions: SetupPermissions::default(),
        }
    }
}

/// Mirrors `spokenLanguage()` in `setup.js`: exact match first, then base tag.
#[must_use]
pub fn spoken_language(prefs: &SetupPrefs) -> Option<&SpokenLanguage> {
    let wanted = if prefs.language == "auto" {
        prefs.locale.as_str()
    } else {
        prefs.language.as_str()
    };
    fn base(id: &str) -> &str {
        id.split('-').next().unwrap_or(id)
    }
    prefs
        .languages
        .iter()
        .find(|l| l.id == wanted)
        .or_else(|| prefs.languages.iter().find(|l| base(&l.id) == base(wanted)))
}

/// Mirrors `scrollPhrase()` in `setup.js`.
#[must_use]
pub fn scroll_phrase(prefs: &SetupPrefs) -> &str {
    match spoken_language(prefs) {
        Some(lang) if lang.id == "en" => "Scroll down",
        Some(lang) => lang
            .examples
            .first()
            .map(String::as_str)
            .unwrap_or("Scroll down"),
        None => "Scroll down",
    }
}

/// Maps macOS modifier symbols to spoken words matching `signs` in `setup.js`.
#[must_use]
pub fn modifier_word(key: &str) -> Option<&'static str> {
    match key {
        "⌃" => Some("control"),
        "⌥" => Some("option"),
        "⌘" => Some("command"),
        "⇧" => Some("shift"),
        _ => None,
    }
}

/// Mirrors `spelled(keys)` in `setup.js`: capitalizes each word and joins with `" + "`.
#[must_use]
pub fn spelled_keys(keys: &[String]) -> String {
    let cap: usize = keys
        .iter()
        .map(|k| modifier_word(k).unwrap_or(k.as_str()).len())
        .sum::<usize>()
        + keys.len().saturating_sub(1) * 3;
    let mut out = String::with_capacity(cap);
    for (i, k) in keys.iter().enumerate() {
        if i > 0 {
            out.push_str(" + ");
        }
        let word = modifier_word(k).unwrap_or(k.as_str());
        let mut chars = word.chars();
        if let Some(first) = chars.next() {
            for c in first.to_uppercase() {
                out.push(c);
            }
            out.push_str(chars.as_str());
        }
    }
    out
}

/// Keycap top glyph + bottom label matching `shortcut()` in `setup.js`.
#[must_use]
pub fn key_cap_parts(key: &str, mac: bool) -> (&str, String) {
    if let Some(name) = modifier_word(key) {
        let label = if mac {
            name.to_ascii_lowercase()
        } else {
            name.to_owned()
        };
        (key, label)
    } else {
        let label = if mac {
            key.to_ascii_lowercase()
        } else {
            key.to_owned()
        };
        ("", label)
    }
}

/// Wraps text in typographic double quotes matching `say(text)` in `setup.js`.
#[must_use]
pub fn say_quoted(text: &str) -> String {
    format!("“{text}”")
}

/// Formats bytes as GB with one decimal place (`(bytes / 1e9).toFixed(1)`).
#[must_use]
pub fn format_gb(bytes: u64) -> String {
    format!("{:.1}", (bytes as f64) / 1.0e9)
}

/// Formats bytes as rounded MB (`Math.round(bytes / 1e6)`).
#[must_use]
pub fn format_mb(bytes: u64) -> u64 {
    ((bytes as f64) / 1.0e6).round() as u64
}

/// Replaces `{key}` placeholders in a template string.
fn fmt_tpl(template: &str, pairs: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(template.len() + 16);
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        if let Some(close) = after_open.find('}') {
            let key = &after_open[..close];
            if let Some(&(_, val)) = pairs.iter().find(|&&(k, _)| k == key) {
                out.push_str(val);
            } else {
                out.push('{');
                out.push_str(key);
                out.push('}');
            }
            rest = &after_open[close + 1..];
        } else {
            out.push('{');
            rest = after_open;
        }
    }
    out.push_str(rest);
    out
}

/// Formats a ready-summary shortcut list (`keys.join(mac ? " " : " + ")`).
#[must_use]
pub fn join_shortcut_summary(keys: &[String], mac: bool) -> String {
    keys.join(if mac { " " } else { " + " })
}

// ============================================================================
// Setup Steps & Altimeter Rail (`setup.js`, `setup-window.js`)
// ============================================================================

/// All 12 screens of Opensky's setup wizard (`steps` in `setup-window.js`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SetupStep {
    #[default]
    Welcome,
    Mic,
    Voice,
    Ai,
    Chatgpt,
    Local,
    Key,
    Server,
    Access,
    Shortcut,
    Practice,
    Ready,
}

impl SetupStep {
    /// Canonical ordered list of all 12 steps.
    pub const ALL: &'static [Self] = &[
        Self::Welcome,
        Self::Mic,
        Self::Voice,
        Self::Ai,
        Self::Chatgpt,
        Self::Local,
        Self::Key,
        Self::Server,
        Self::Access,
        Self::Shortcut,
        Self::Practice,
        Self::Ready,
    ];

    /// IPC/string identifier matching `setup.js` and `setup-window.js`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Welcome => "welcome",
            Self::Mic => "mic",
            Self::Voice => "voice",
            Self::Ai => "ai",
            Self::Chatgpt => "chatgpt",
            Self::Local => "local",
            Self::Key => "key",
            Self::Server => "server",
            Self::Access => "access",
            Self::Shortcut => "shortcut",
            Self::Practice => "practice",
            Self::Ready => "ready",
        }
    }

    /// Parses a step identifier, returning `None` for unknown strings.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "welcome" => Some(Self::Welcome),
            "mic" => Some(Self::Mic),
            "voice" => Some(Self::Voice),
            "ai" => Some(Self::Ai),
            "chatgpt" => Some(Self::Chatgpt),
            "local" => Some(Self::Local),
            "key" => Some(Self::Key),
            "server" => Some(Self::Server),
            "access" => Some(Self::Access),
            "shortcut" => Some(Self::Shortcut),
            "practice" => Some(Self::Practice),
            "ready" => Some(Self::Ready),
            _ => None,
        }
    }

    /// Normalized sky altitude `[0.0, 1.0]` matching `heights` in `setup.js`.
    #[must_use]
    pub const fn height(self) -> f32 {
        match self {
            Self::Welcome => 0.0,
            Self::Mic | Self::Voice => 0.12,
            Self::Ai | Self::Chatgpt | Self::Local | Self::Key | Self::Server => 0.24,
            Self::Access => 0.36,
            Self::Shortcut => 0.47,
            Self::Practice => 0.56,
            Self::Ready => 1.0,
        }
    }

    /// Parent milestone step on the altimeter rail matching `place` in `setup.js`.
    #[must_use]
    pub const fn parent_step(self) -> Option<Self> {
        match self {
            Self::Voice => Some(Self::Mic),
            Self::Chatgpt | Self::Local | Self::Key | Self::Server => Some(Self::Ai),
            _ => None,
        }
    }

    #[must_use]
    pub const fn is_sub_step(self) -> bool {
        self.parent_step().is_some()
    }

    /// Whether the daylight scrim fades out and ink switches to dark-on-light.
    #[must_use]
    pub const fn is_bright(self) -> bool {
        matches!(self, Self::Ready)
    }

    /// Whether entering this step from Settings counts as a single-screen visit
    /// (`!["welcome", "mic"].includes(data)` in `setup.js`).
    #[must_use]
    pub const fn allows_single_mode(self) -> bool {
        !matches!(self, Self::Welcome | Self::Mic)
    }
}

const SETUP_PATH_DEFAULT: &[SetupStep] = &[
    SetupStep::Welcome,
    SetupStep::Mic,
    SetupStep::Ai,
    SetupStep::Access,
    SetupStep::Shortcut,
    SetupStep::Practice,
    SetupStep::Ready,
];

const SETUP_PATH_WINDOWS: &[SetupStep] = &[
    SetupStep::Welcome,
    SetupStep::Mic,
    SetupStep::Ai,
    SetupStep::Shortcut,
    SetupStep::Practice,
    SetupStep::Ready,
];

#[must_use]
const fn setup_path_slice(platform: SetupPlatform) -> &'static [SetupStep] {
    if platform.is_windows() {
        SETUP_PATH_WINDOWS
    } else {
        SETUP_PATH_DEFAULT
    }
}

/// Ordered main milestone path matching `path()` in `setup.js`.
/// Windows skips the `access` screen.
#[must_use]
pub fn setup_path(platform: SetupPlatform) -> Vec<SetupStep> {
    setup_path_slice(platform).to_vec()
}

/// Index of `step` (or its parent milestone) along `setup_path(platform)`.
#[must_use]
pub fn step_index(step: SetupStep, platform: SetupPlatform) -> usize {
    let target = step.parent_step().unwrap_or(step);
    setup_path_slice(platform)
        .iter()
        .position(|&s| s == target)
        .unwrap_or(0)
}

/// Normalized altimeter progress in `[0.0, 1.0]`.
#[must_use]
pub fn rail_progress(step: SetupStep, platform: SetupPlatform) -> f32 {
    let last = setup_path_slice(platform).len().saturating_sub(1);
    if last == 0 {
        return 0.0;
    }
    (step_index(step, platform) as f32 / last as f32).clamp(0.0, 1.0)
}

/// One tick mark along the vertical altimeter rail.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RailTick {
    pub top_px: f32,
    pub tall: bool,
    pub done: bool,
}

/// Generates all altimeter rail tick marks matching `rail()` in `setup.js`.
#[must_use]
pub fn rail_ticks(step: SetupStep, platform: SetupPlatform) -> Vec<RailTick> {
    let last = setup_path_slice(platform).len().saturating_sub(1);
    let now = rail_progress(step, platform);
    let total = last * RAIL_TICKS_PER_STEP;
    let mut ticks = Vec::with_capacity(total + 1);
    for i in 0..=total {
        let part = if total == 0 {
            0.0
        } else {
            i as f32 / total as f32
        };
        ticks.push(RailTick {
            top_px: (1.0 - part) * RAIL_HEIGHT_PX,
            tall: i % RAIL_TICKS_PER_STEP == 0,
            done: part <= now + f32::EPSILON,
        });
    }
    ticks
}

/// Target Y offset (px) of the altimeter needle within the 368 px rail.
#[must_use]
pub fn needle_top_px(progress: f32) -> f32 {
    (1.0 - progress.clamp(0.0, 1.0)) * RAIL_HEIGHT_PX - RAIL_NEEDLE_OFFSET_PX
}

// ============================================================================
// AI Service Catalog & Key Recognition (`app/ai.js`)
// ============================================================================

const TERRA_DETAIL: &str = "Sees your screen well, and answers quickly.";

/// One selectable model belonging to an API-key service provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AiModelOption {
    pub connection: &'static str,
    pub id: &'static str,
    pub name: &'static str,
    pub detail: &'static str,
    pub live: bool,
}

/// One API-key AI provider shown on the `key` screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AiService {
    pub name: &'static str,
    pub key_page: &'static str,
    pub models: &'static [AiModelOption],
}

/// One ChatGPT subscription model candidate ranked during `chatgpt` setup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatModelOption {
    pub id: &'static str,
    pub name: &'static str,
    pub detail: &'static str,
}

/// Ranked ChatGPT models matching `chatModels` in `app/ai.js`.
pub const CHAT_MODELS: &[ChatModelOption] = &[
    ChatModelOption {
        id: "gpt-6.1-terra",
        name: "GPT-6.1 Terra",
        detail: "Quick, and sees your screen well.",
    },
    ChatModelOption {
        id: "gpt-6.2-sol",
        name: "GPT-6.2 Sol",
        detail: "Better at long tasks. Uses more of your plan.",
    },
    ChatModelOption {
        id: "gpt-6.3-astra",
        name: "GPT-6.3 Astra",
        detail: "The most capable. Uses the most of your plan.",
    },
];

/// Supported API-key services matching `services` in `app/ai.js`.
pub const AI_SERVICES: &[AiService] = &[
    AiService {
        name: "OpenAI",
        key_page: "api",
        models: &[
            AiModelOption {
                connection: "openai",
                id: "gpt-6.1-terra",
                name: "GPT-6.1 Terra",
                detail: "Sees your screen well. Billed separately from ChatGPT.",
                live: false,
            },
            AiModelOption {
                connection: "openai",
                id: "gpt-6.2-sol",
                name: "GPT-6.2 Sol",
                detail: "Better at long tasks. Costs more.",
                live: false,
            },
            AiModelOption {
                connection: "api",
                id: "gpt-realtime-2.1",
                name: "GPT Realtime 2.1",
                detail: "Hears you directly, so your voice goes to OpenAI.",
                live: true,
            },
        ],
    },
    AiService {
        name: "Google",
        key_page: "gemini",
        models: &[
            AiModelOption {
                connection: "gemini",
                id: "gemini-4-live",
                name: "Gemini 4 Live",
                detail: "Follows along live. Your voice and screen go to Google.",
                live: true,
            },
            AiModelOption {
                connection: "gemini",
                id: "gemini-3.8-live",
                name: "Gemini 3.8 Live",
                detail: "The earlier version. Also hears you directly.",
                live: true,
            },
            AiModelOption {
                connection: "google",
                id: "gemini-4-neon",
                name: "Gemini 4 Neon",
                detail: "Your voice stays on this computer.",
                live: false,
            },
        ],
    },
    AiService {
        name: "OpenRouter",
        key_page: "openrouter",
        models: &[
            AiModelOption {
                connection: "openrouter",
                id: "openai/gpt-6.1-terra",
                name: "GPT-6.1 Terra",
                detail: TERRA_DETAIL,
                live: false,
            },
            AiModelOption {
                connection: "openrouter",
                id: "anthropic/claude-haiku-5.5",
                name: "Claude Haiku 5.5",
                detail: "Anthropic’s small, quick model.",
                live: false,
            },
            AiModelOption {
                connection: "openrouter",
                id: "google/gemini-4-neon",
                name: "Gemini 4 Neon",
                detail: "Google’s quick model.",
                live: false,
            },
            AiModelOption {
                connection: "routerlive",
                id: "google/gemini-3.8-live",
                name: "Gemini 3.8 Live",
                detail: "Your voice and screen go to OpenRouter and Google.",
                live: true,
            },
        ],
    },
    AiService {
        name: "Vercel",
        key_page: "vercel",
        models: &[
            AiModelOption {
                connection: "vercel",
                id: "openai/gpt-6.1-terra",
                name: "GPT-6.1 Terra",
                detail: TERRA_DETAIL,
                live: false,
            },
            AiModelOption {
                connection: "vercel",
                id: "anthropic/claude-haiku-5.5",
                name: "Claude Haiku 5.5",
                detail: "Anthropic’s small, quick model.",
                live: false,
            },
            AiModelOption {
                connection: "vercel",
                id: "google/gemini-4-neon",
                name: "Gemini 4 Neon",
                detail: "Google’s quick model.",
                live: false,
            },
        ],
    },
    AiService {
        name: "DeepSeek",
        key_page: "deepseek",
        models: &[AiModelOption {
            connection: "deepseek",
            id: "deepseek-flash",
            name: "DeepSeek Flash",
            detail: TERRA_DETAIL,
            live: false,
        }],
    },
    AiService {
        name: "TrustedRouter",
        key_page: "trustedrouter",
        models: &[AiModelOption {
            connection: "trustedrouter",
            id: "anthropic/claude-haiku-5.5",
            name: "Claude Haiku 5.5",
            detail: TERRA_DETAIL,
            live: false,
        }],
    },
];

/// Result of inspecting an API key locally before sending anything.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyRecognition {
    /// Unambiguously identified service name.
    Service(&'static str),
    /// Prefix shared by multiple services; ask the user which one.
    Ask(&'static [&'static str]),
    /// Not recognized (`true` when long enough to be a pasted key).
    Unknown(bool),
}

/// Mirrors `recognize(value)` in `app/ai.js` using exact prefix matching.
#[must_use]
pub fn recognize_api_key(value: &str) -> KeyRecognition {
    let key = value.trim();
    if key.starts_with("sk-proj-") || key.starts_with("sk-svcacct-") || key.starts_with("sk-admin-")
    {
        return KeyRecognition::Service("OpenAI");
    }
    if key.starts_with("AIza") || key.starts_with("AQ.") {
        return KeyRecognition::Service("Google");
    }
    if key.starts_with("sk-or-") {
        return KeyRecognition::Service("OpenRouter");
    }
    if key.starts_with("vck_") || key.starts_with("vck-") {
        return KeyRecognition::Service("Vercel");
    }
    if key.starts_with("sk-tr-v1-") {
        return KeyRecognition::Service("TrustedRouter");
    }
    if key.starts_with("sk-") && key.len() > 8 {
        return KeyRecognition::Ask(&["OpenAI", "DeepSeek"]);
    }
    KeyRecognition::Unknown(key.len() > 8)
}

#[must_use]
pub fn service_by_name(name: &str) -> Option<&'static AiService> {
    AI_SERVICES.iter().find(|s| s.name == name)
}

#[must_use]
pub fn service_for_connection(connection: &str) -> Option<&'static AiService> {
    AI_SERVICES
        .iter()
        .find(|s| s.models.iter().any(|m| m.connection == connection))
}

/// Mirrors `serviceName(connection)` in `app/ai.js`.
#[must_use]
pub fn service_name(connection: &str) -> &'static str {
    match connection {
        "chatgpt" => "ChatGPT",
        "custom" => "Your server",
        "ollama" => "Ollama",
        "studio" => "MonstarX Studio",
        "minicpm" => "MiniCPM",
        "here" => "On-device AI",
        other => service_for_connection(other)
            .map(|s| s.name)
            .unwrap_or("ChatGPT"),
    }
}

/// Mirrors `modelName(id)` in `app/ai.js`.
#[must_use]
pub fn model_name(id: &str) -> &str {
    for service in AI_SERVICES {
        if let Some(m) = service.models.iter().find(|m| m.id == id) {
            return m.name;
        }
    }
    if let Some(m) = CHAT_MODELS.iter().find(|m| m.id == id) {
        return m.name;
    }
    if id == "qwen3-vl-2b" {
        return "Qwen3-VL 2B";
    }
    id
}

#[must_use]
pub fn is_live_connection(connection: &str) -> bool {
    matches!(connection, "api" | "gemini" | "routerlive" | "minicpm")
}

/// Returns `(live, quiet)` model options sharing the same service key, if both exist.
#[must_use]
pub fn live_pair(connection: &str) -> Option<(&'static AiModelOption, &'static AiModelOption)> {
    let models = service_for_connection(connection)?.models;
    let live = models.iter().find(|m| m.live)?;
    let quiet = models.iter().find(|m| !m.live)?;
    Some((live, quiet))
}

/// Picks the highest-ranked vision-capable ChatGPT model matching `chatgpt()` in `setup.js`.
#[must_use]
pub fn pick_best_chat_model(available_ids: &[String]) -> Option<&str> {
    for candidate in CHAT_MODELS {
        if let Some(found) = available_ids.iter().find(|id| id.as_str() == candidate.id) {
            return Some(found.as_str());
        }
    }
    available_ids.first().map(String::as_str)
}

// ============================================================================
// Screen-Specific Sub-States (`setup.js`, `examples.js`)
// ============================================================================

/// The 3 scripted requests played on the welcome preview bar (`demo()` in `setup.js`).
pub const WELCOME_DEMO_PAIRS: &[(&str, &str)] = &[
    ("Put my screenshots in a folder", "Moved 9 screenshots"),
    ("Where did I go over budget?", "Groceries and eating out"),
    ("Turn on dark mode", "Dark mode is on"),
];

/// Phase of the welcome screen animated bar preview.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WelcomeDemoPhase {
    #[default]
    Talk,
    Work,
    Done,
}

/// Pure timer-driven state for the `welcome` screen bar preview.
#[derive(Debug, Clone, PartialEq)]
pub struct WelcomeDemoState {
    pub index: usize,
    pub phase: WelcomeDemoPhase,
    pub typed_count: usize,
    pub phase_elapsed_ms: f32,
    pub wave_target: f32,
}

impl Default for WelcomeDemoState {
    fn default() -> Self {
        Self {
            index: 0,
            phase: WelcomeDemoPhase::Talk,
            typed_count: 1,
            phase_elapsed_ms: 0.0,
            wave_target: 0.5,
        }
    }
}

impl WelcomeDemoState {
    #[must_use]
    pub fn current_pair(&self) -> (&'static str, &'static str) {
        WELCOME_DEMO_PAIRS[self.index % WELCOME_DEMO_PAIRS.len()]
    }

    #[must_use]
    pub fn display_text(&self, reduced_motion: bool) -> String {
        let (ask, answer) = self.current_pair();
        if self.phase == WelcomeDemoPhase::Done {
            return answer.to_owned();
        }
        if reduced_motion || self.phase == WelcomeDemoPhase::Work {
            return ask.to_owned();
        }
        let take = self.typed_count.max(1);
        if ask.contains(' ') {
            match ask.match_indices(' ').nth(take - 1) {
                Some((idx, _)) => ask[..idx].to_owned(),
                None => ask.to_owned(),
            }
        } else {
            match ask.char_indices().nth(take) {
                Some((idx, _)) => ask[..idx].to_owned(),
                None => ask.to_owned(),
            }
        }
    }

    fn total_parts(ask: &str) -> usize {
        if ask.contains(' ') {
            ask.split(' ').count().max(1)
        } else {
            ask.chars().count().max(1)
        }
    }

    /// Advances the demo loop by `dt_ms`. Returns `true` when state changed visibly.
    pub fn advance(&mut self, dt_ms: f32, reduced_motion: bool) -> bool {
        if dt_ms <= 0.0 {
            return false;
        }
        let (ask, _) = self.current_pair();
        let total = Self::total_parts(ask);
        let step_ms = if ask.contains(' ') { 190.0 } else { 80.0 };
        self.phase_elapsed_ms += dt_ms;

        if reduced_motion {
            self.typed_count = total;
            let hold = match self.phase {
                WelcomeDemoPhase::Talk => 400.0,
                WelcomeDemoPhase::Work => 1400.0,
                WelcomeDemoPhase::Done => 1800.0,
            };
            if self.phase_elapsed_ms >= hold {
                self.phase_elapsed_ms -= hold;
                self.wave_target = 0.1;
                self.phase = match self.phase {
                    WelcomeDemoPhase::Talk => WelcomeDemoPhase::Work,
                    WelcomeDemoPhase::Work => WelcomeDemoPhase::Done,
                    WelcomeDemoPhase::Done => {
                        self.index = (self.index + 1) % WELCOME_DEMO_PAIRS.len();
                        WelcomeDemoPhase::Talk
                    }
                };
                return true;
            }
            return false;
        }

        let mut changed = false;
        match self.phase {
            WelcomeDemoPhase::Talk => {
                while self.typed_count < total && self.phase_elapsed_ms >= step_ms {
                    self.phase_elapsed_ms -= step_ms;
                    self.typed_count += 1;
                    self.wave_target = 0.35 + 0.5 * ((self.typed_count as f32) * 2.1).sin().abs();
                    changed = true;
                }
                if self.typed_count >= total && self.phase_elapsed_ms >= 400.0 {
                    self.phase_elapsed_ms -= 400.0;
                    self.phase = WelcomeDemoPhase::Work;
                    self.wave_target = 0.1;
                    changed = true;
                }
            }
            WelcomeDemoPhase::Work => {
                if self.phase_elapsed_ms >= 1400.0 {
                    self.phase_elapsed_ms -= 1400.0;
                    self.phase = WelcomeDemoPhase::Done;
                    self.wave_target = 0.1;
                    changed = true;
                }
            }
            WelcomeDemoPhase::Done => {
                if self.phase_elapsed_ms >= 1800.0 {
                    self.phase_elapsed_ms -= 1800.0;
                    self.index = (self.index + 1) % WELCOME_DEMO_PAIRS.len();
                    self.phase = WelcomeDemoPhase::Talk;
                    self.typed_count = 1;
                    self.wave_target = 0.35 + 0.5 * (2.1_f32).sin().abs();
                    changed = true;
                }
            }
        }
        changed
    }
}

/// Linux loopback Whisper probe state when `packaged_voice` is false.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LinuxVoiceCheckState {
    #[default]
    Checking,
    Available,
    Unavailable,
}

/// Incoming voice trial transcript event (`heard` in `setup.js` / `setup-window.js`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceHeardEvent {
    pub text: String,
    pub scroll: bool,
    pub failed: bool,
    pub reason: String,
}

/// State of the `voice` check screen.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VoiceScreenState {
    pub heard_text: Option<String>,
    pub scroll_matched: bool,
    pub timed_out: bool,
    pub elapsed_ms: f32,
    pub roll_offset_px: f32,
    pub roll_target_px: f32,
    pub error_message: Option<String>,
}

impl VoiceScreenState {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Advances the 8-second `"Nothing yet"` hint timer and smooth roll animation.
    pub fn advance(&mut self, dt_ms: f32, reduced_motion: bool) {
        if dt_ms <= 0.0 {
            return;
        }
        self.elapsed_ms += dt_ms;
        if !self.scroll_matched && self.elapsed_ms >= VOICE_HINT_TIMEOUT_MS as f32 {
            self.timed_out = true;
        }
        if reduced_motion {
            self.roll_offset_px = self.roll_target_px;
        } else {
            let alpha = (dt_ms / 180.0).clamp(0.0, 1.0);
            self.roll_offset_px += (self.roll_target_px - self.roll_offset_px) * alpha;
        }
    }
}

/// Identifier for each of the 6 static mini illustrations in `app/examples.js`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExampleArtId {
    DarkMode,
    Captions,
    OverBudget,
    ScreenshotsFolder,
    FillForm,
    ErrorHelp,
}

/// Static card shown in the `"Things you can say"` paper roll on the `voice` screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExampleCard {
    pub title: &'static str,
    pub text: &'static str,
    pub art: ExampleArtId,
}

/// All 6 fixed example cards ported from `opensky/app/examples.js`.
pub const EXAMPLES: &[ExampleCard] = &[
    ExampleCard {
        title: "“Turn on dark mode”",
        text: "Changes a setting without the hunt.",
        art: ExampleArtId::DarkMode,
    },
    ExampleCard {
        title: "“Where do I turn on captions?”",
        text: "Points to it on your screen.",
        art: ExampleArtId::Captions,
    },
    ExampleCard {
        title: "“Where did I go over budget?”",
        text: "Reads the sheet in front of you and explains it.",
        art: ExampleArtId::OverBudget,
    },
    ExampleCard {
        title: "“Put my screenshots in a folder”",
        text: "Tidies up, and checks before it moves anything.",
        art: ExampleArtId::ScreenshotsFolder,
    },
    ExampleCard {
        title: "“Fill in this form from the PDF”",
        text: "Copies details from one window to another.",
        art: ExampleArtId::FillForm,
    },
    ExampleCard {
        title: "“What does this error mean?”",
        text: "Tells you in plain words, and what to do next.",
        art: ExampleArtId::ErrorHelp,
    },
];

/// Download progress for the ChatGPT connector helper binary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConnectorProgress {
    pub done: u64,
    pub total: u64,
}

impl ConnectorProgress {
    #[must_use]
    pub fn fraction(self) -> f32 {
        if self.total == 0 {
            0.0
        } else {
            (self.done as f32 / self.total as f32).clamp(0.0, 1.0)
        }
    }
}

/// Lifecycle phase of the `chatgpt` connector screen.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatGptStage {
    #[default]
    AddingConnector,
    WaitingSignIn,
    PickingModel,
    Ready,
    Saving,
    Failed(String),
}

/// State of the `chatgpt` screen.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChatGptState {
    pub stage: ChatGptStage,
    pub progress: Option<ConnectorProgress>,
    pub selected_model_id: Option<String>,
}

impl ChatGptState {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn set_progress(&mut self, progress: ConnectorProgress) {
        self.progress = Some(progress);
    }

    pub fn connector_added(&mut self) {
        self.progress = None;
        self.stage = ChatGptStage::WaitingSignIn;
    }

    /// Selects the best vision-capable model from the signed-in account's list.
    pub fn models_loaded(&mut self, available_ids: &[String]) -> Result<String, String> {
        self.stage = ChatGptStage::PickingModel;
        let Some(best) = pick_best_chat_model(available_ids) else {
            let msg = "Your plan has no model that can see the screen yet.".to_owned();
            self.stage = ChatGptStage::Failed(msg.clone());
            return Err(msg);
        };
        self.selected_model_id = Some(best.to_owned());
        self.stage = ChatGptStage::Ready;
        Ok(best.to_owned())
    }

    pub fn fail(&mut self, reason: impl Into<String>) {
        self.progress = None;
        self.stage = ChatGptStage::Failed(reason.into());
    }
}

/// Actions dispatched for the local on-device Qwen3-VL 2B model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OnDeviceAction {
    Check,
    Download,
    Cancel,
}

/// Status string values mirrored from `onDevice` IPC in `setup.js`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OnDevicePhase {
    #[default]
    Idle,
    Checking,
    Getting,
    Ready,
    Certificate,
    Stopped,
    Failed,
    Changed,
}

impl OnDevicePhase {
    #[must_use]
    pub const fn is_active(self) -> bool {
        matches!(self, Self::Getting | Self::Checking)
    }

    #[must_use]
    pub const fn is_stopped(self) -> bool {
        matches!(
            self,
            Self::Certificate | Self::Stopped | Self::Failed | Self::Changed
        )
    }
}

/// Hardware requirements for the local Qwen3-VL 2B model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OnDeviceNeeds {
    pub memory_gb: f64,
    pub storage_gb: f64,
}

impl Default for OnDeviceNeeds {
    fn default() -> Self {
        Self {
            memory_gb: 8.0,
            storage_gb: 2.5,
        }
    }
}

/// State of the `local` on-device model screen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnDeviceState {
    pub phase: OnDevicePhase,
    pub supported: bool,
    pub have: bool,
    pub memory_gb: f64,
    pub storage_gb: f64,
    pub needs: OnDeviceNeeds,
    pub done_bytes: u64,
    pub total_bytes: u64,
    pub busy: bool,
    pub error: Option<String>,
}

impl Default for OnDeviceState {
    fn default() -> Self {
        Self {
            phase: OnDevicePhase::Idle,
            supported: true,
            have: false,
            memory_gb: 16.0,
            storage_gb: 20.0,
            needs: OnDeviceNeeds::default(),
            done_bytes: 0,
            total_bytes: 1_900_000_000,
            busy: false,
            error: None,
        }
    }
}

/// Derived display strings and primary action for the `local` screen.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalModelViewModel {
    pub subtitle: String,
    pub memory_ok: bool,
    pub memory_detail: String,
    pub memory_right: String,
    pub storage_ok: bool,
    pub storage_detail: String,
    pub storage_right: String,
    pub model_status_kind: StatusKind,
    pub model_right: String,
    pub show_cancel: bool,
    pub primary_label: &'static str,
    pub primary_kind: LocalPrimaryKind,
    pub progress_fraction: f32,
}

/// Semantic behavior of the primary button on the `local` screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalPrimaryKind {
    ChooseAnotherWay,
    Check,
    Download,
    UseLocal,
}

impl OnDeviceState {
    /// Computes the exact copy, status states, and button action from `local()` in `setup.js`.
    #[must_use]
    pub fn view_model(&self, here: &str) -> LocalModelViewModel {
        let base_desc = "Your screen and voice stay here. Works offline once downloaded.";
        let memory_ok = self.memory_gb >= self.needs.memory_gb;
        let memory_detail = format!("Needs {} GB", self.needs.memory_gb);
        let memory_right = format!("{} GB", self.memory_gb.round() as i64);

        let room = self.have || self.storage_gb >= self.needs.storage_gb;
        let storage_detail = if room {
            format!("Needs {} GB free", self.needs.storage_gb)
        } else {
            let need = ((self.needs.storage_gb - self.storage_gb) * 10.0).ceil() / 10.0;
            format!("Free {need} GB, then check again")
        };
        let free_floor = (self.storage_gb * 10.0).floor() / 10.0;
        let storage_right = format!("{free_floor} GB free");

        let mut subtitle = self.error.clone().unwrap_or_else(|| base_desc.to_owned());
        let mut progress_fraction = if self.total_bytes == 0 {
            0.0
        } else {
            (self.done_bytes as f32 / self.total_bytes as f32).clamp(0.0, 1.0)
        };
        let show_cancel = self.phase.is_active();

        let (model_status_kind, model_right, primary_label, primary_kind) = match self.phase {
            OnDevicePhase::Ready => {
                progress_fraction = 1.0;
                (
                    StatusKind::Ok,
                    "Ready".to_owned(),
                    "Continue",
                    LocalPrimaryKind::UseLocal,
                )
            }
            OnDevicePhase::Checking => (
                StatusKind::Go,
                "Checking".to_owned(),
                "Continue while it downloads",
                LocalPrimaryKind::UseLocal,
            ),
            OnDevicePhase::Getting => (
                StatusKind::Go,
                format!(
                    "{:.1} of {:.1} GB",
                    (self.done_bytes as f64) / 1.0e9,
                    (self.total_bytes as f64) / 1.0e9
                ),
                "Continue while it downloads",
                LocalPrimaryKind::UseLocal,
            ),
            phase => {
                let refused = phase == OnDevicePhase::Certificate;
                let stopped = phase.is_stopped();
                let resume = self.done_bytes > 0;
                let right = if resume {
                    format!(
                        "{:.1} of {:.1} GB",
                        (self.done_bytes as f64) / 1.0e9,
                        (self.total_bytes as f64) / 1.0e9
                    )
                } else {
                    format!("{:.1} GB", (self.total_bytes as f64) / 1.0e9)
                };
                if stopped && self.error.is_none() {
                    subtitle = if refused {
                        "Opensky couldn’t verify the server’s certificate. Check this computer’s clock, or ask whoever runs your network.".to_owned()
                    } else {
                        "The download stopped. What’s here is kept. Check your internet connection, then carry on.".to_owned()
                    };
                }
                let mut label = if !room {
                    "Check again"
                } else if resume {
                    "Resume"
                } else {
                    "Download"
                };
                let mut kind = if room {
                    LocalPrimaryKind::Download
                } else {
                    LocalPrimaryKind::Check
                };
                if !self.supported {
                    subtitle = "This needs the Opensky app for macOS or Windows. Connect Ollama or another server instead.".to_owned();
                    label = "Choose another way";
                    kind = LocalPrimaryKind::ChooseAnotherWay;
                } else if !memory_ok {
                    subtitle = format!(
                        "This model needs more memory than {here} has. ChatGPT or an API key works well here."
                    );
                    label = "Choose another way";
                    kind = LocalPrimaryKind::ChooseAnotherWay;
                }
                let status = if stopped {
                    StatusKind::No
                } else {
                    StatusKind::Idle
                };
                (status, right, label, kind)
            }
        };

        LocalModelViewModel {
            subtitle,
            memory_ok,
            memory_detail,
            memory_right,
            storage_ok: room,
            storage_detail,
            storage_right,
            model_status_kind,
            model_right,
            show_cancel,
            primary_label,
            primary_kind,
            progress_fraction,
        }
    }
}

/// Visual status dot variant matching CSS `.st`, `.st.ok`, `.st.go`, `.st.no`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum StatusKind {
    #[default]
    Idle,
    Go,
    Ok,
    No,
}

/// State of the `key` (API key) screen.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ApiKeyState {
    pub raw_input: String,
    pub selected_service: Option<&'static str>,
    pub selected_model_index: usize,
    pub checking: bool,
    pub error_message: Option<String>,
    pub attempt: u64,
}

impl ApiKeyState {
    #[must_use]
    pub fn trimmed(&self) -> &str {
        self.raw_input.trim()
    }

    /// Masks the input once non-empty (`field.type = value ? "password" : "text"`).
    #[must_use]
    pub fn is_masked(&self) -> bool {
        !self.trimmed().is_empty()
    }

    #[must_use]
    pub fn recognition(&self) -> KeyRecognition {
        recognize_api_key(&self.raw_input)
    }

    /// Mirrors `read()` in `setup.js`: resets selection and re-recognizes key prefix.
    pub fn on_input_changed(&mut self) {
        self.selected_service = None;
        self.selected_model_index = 0;
        self.checking = false;
        self.error_message = None;
        if let KeyRecognition::Service(name) = self.recognition() {
            self.selected_service = Some(name);
        }
    }

    pub fn pick_service(&mut self, name: &'static str) {
        if service_by_name(name).is_some() {
            self.selected_service = Some(name);
            self.selected_model_index = 0;
            self.error_message = None;
        }
    }

    #[must_use]
    pub fn active_service(&self) -> Option<&'static AiService> {
        self.selected_service.and_then(service_by_name)
    }

    #[must_use]
    pub fn selected_model(&self) -> Option<&'static AiModelOption> {
        let svc = self.active_service()?;
        svc.models
            .get(self.selected_model_index)
            .or_else(|| svc.models.first())
    }

    /// Mirrors `privacy()` in `setup.js`.
    #[must_use]
    pub fn privacy_note(&self, here: &str) -> String {
        match self.selected_service {
            Some("Google") => format!(
                "Encrypted on {here}. Only ever sent to Google. On its free plan, Google may use what you send to improve its products."
            ),
            Some(service) => {
                format!("Encrypted on {here}. Only ever sent to {service}, never to Opensky.")
            }
            None => format!("Encrypted on {here}. Only ever sent to the service it belongs to."),
        }
    }

    pub fn begin_check(&mut self) -> Option<(u64, &'static str, &'static str, String)> {
        let model = self.selected_model()?;
        self.attempt = self.attempt.wrapping_add(1);
        self.checking = true;
        self.error_message = None;
        Some((
            self.attempt,
            model.connection,
            model.id,
            self.trimmed().to_owned(),
        ))
    }

    pub fn fail_check(&mut self, attempt: u64, reason: impl Into<String>) {
        if self.attempt == attempt {
            self.checking = false;
            self.error_message = Some(reason.into());
        }
    }

    pub fn clear_secret(&mut self) {
        self.raw_input.clear();
        self.checking = false;
    }
}

/// One model discovered on a custom OpenAI-compatible server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerModelInfo {
    pub id: String,
    /// `Some(true)` passed vision test, `Some(false)` cannot see pictures, `None` untested.
    pub sees: Option<bool>,
    pub named: bool,
    pub busy: bool,
}

impl ServerModelInfo {
    #[must_use]
    pub fn detail(&self) -> &'static str {
        match self.sees {
            Some(true) => "Can see your screen. Passed a quick test.",
            Some(false) => "Can’t see pictures, so it can’t help on screen.",
            None if self.named => "It answers, but may not see pictures.",
            None => "Not tested yet.",
        }
    }
}

/// Connection badge state on the `server` screen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerTag {
    None,
    Going(String),
    Connected,
    Failed(String),
}

/// Returns `true` for URLs matching `/^https?:\/\/[^/\s]+/i`.
#[must_use]
pub fn is_valid_server_url(value: &str) -> bool {
    let trimmed = value.trim();
    let rest = if let Some(r) = strip_ascii_prefix_ignore_case(trimmed, "https://") {
        r
    } else if let Some(r) = strip_ascii_prefix_ignore_case(trimmed, "http://") {
        r
    } else {
        return false;
    };
    !rest.is_empty()
        && !rest.starts_with('/')
        && !rest.chars().next().is_some_and(char::is_whitespace)
}

/// Returns `true` when `value` is `http://` targeting a non-loopback host.
#[must_use]
pub fn is_unencrypted_remote_http(value: &str) -> bool {
    let trimmed = value.trim();
    let Some(rest) = strip_ascii_prefix_ignore_case(trimmed, "http://") else {
        return false;
    };
    for host in ["localhost", "127.0.0.1", "[::1]"] {
        if let Some(after) = strip_ascii_prefix_ignore_case(rest, host)
            && (after.is_empty() || after.starts_with(':') || after.starts_with('/'))
        {
            return false;
        }
    }
    true
}

fn strip_ascii_prefix_ignore_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    if s.as_bytes()
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix.as_bytes()))
    {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

/// Known error strings on `server` that allow the user to type a model name manually.
pub fn is_nameable_server_error(text: &str) -> bool {
    matches!(
        text,
        "This server didn’t list any models. Load one, or type its name."
            | "None of its models can see pictures. Load one that can, or type its name."
    )
}

/// State of the `server` (custom OpenAI-compatible server) screen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomServerState {
    pub address: String,
    pub api_key: String,
    pub custom_model_name: String,
    pub named_visible: bool,
    pub key_visible: bool,
    pub models: Vec<ServerModelInfo>,
    pub chosen_model_id: Option<String>,
    pub root_url: Option<String>,
    pub deferred: bool,
    pub has_saved_session: bool,
    pub tag: ServerTag,
    pub error_message: Option<String>,
    pub error_is_silent: bool,
    pub attempt: u64,
    pub busy: bool,
}

impl Default for CustomServerState {
    fn default() -> Self {
        Self {
            address: String::new(),
            api_key: String::new(),
            custom_model_name: String::new(),
            named_visible: false,
            key_visible: true,
            models: Vec::new(),
            chosen_model_id: None,
            root_url: None,
            deferred: false,
            has_saved_session: false,
            tag: ServerTag::None,
            error_message: None,
            error_is_silent: false,
            attempt: 0,
            busy: false,
        }
    }
}

impl CustomServerState {
    /// Mirrors `forget()` in `setup.js`.
    pub fn forget(&mut self) {
        self.attempt = self.attempt.wrapping_add(1);
        self.chosen_model_id = None;
        self.has_saved_session = false;
        self.models.clear();
        self.tag = ServerTag::None;
        self.error_message = None;
        self.error_is_silent = false;
        self.busy = false;
    }

    /// Mirrors `read()` in `setup.js` when the address field changes.
    pub fn on_address_changed(&mut self) {
        self.named_visible = false;
        self.custom_model_name.clear();
        self.key_visible = true;
        self.forget();
    }

    /// Mirrors `named.oninput` in `setup.js`.
    pub fn on_named_changed(&mut self) {
        self.attempt = self.attempt.wrapping_add(1);
        self.busy = false;
        self.tag = if self.has_saved_session {
            ServerTag::Connected
        } else {
            ServerTag::None
        };
    }

    #[must_use]
    pub fn note(&self, here: &str) -> (String, bool) {
        let open = is_unencrypted_remote_http(&self.address);
        let text = if open {
            "This address isn’t encrypted. Fine at home, but others on a shared network could see what’s sent.".to_owned()
        } else {
            format!("Your screen and requests go only to this address. Voice stays on {here}.")
        };
        (text, open)
    }

    #[must_use]
    pub fn is_testing_action(&self) -> bool {
        !self.has_saved_session || !self.custom_model_name.trim().is_empty()
    }

    #[must_use]
    pub fn primary_label(&self) -> &'static str {
        if self.error_message.is_some()
            && !self
                .error_message
                .as_deref()
                .is_some_and(is_nameable_server_error)
            && self.is_testing_action()
        {
            "Try again"
        } else if self.is_testing_action() {
            "Connect"
        } else {
            "Continue"
        }
    }

    #[must_use]
    pub fn primary_enabled(&self) -> bool {
        !self.busy && is_valid_server_url(&self.address)
    }

    pub fn begin_inspect(&mut self) -> u64 {
        self.attempt = self.attempt.wrapping_add(1);
        self.busy = true;
        self.error_message = None;
        self.error_is_silent = false;
        self.has_saved_session = false;
        let status = if self.custom_model_name.trim().is_empty() {
            "Connecting"
        } else {
            "Testing"
        };
        self.tag = ServerTag::Going(status.to_owned());
        self.attempt
    }

    /// Applies an `inspectServer` response, capping visible models to 40.
    pub fn apply_inspect_result(
        &mut self,
        attempt: u64,
        root: String,
        mut models: Vec<ServerModelInfo>,
        deferred: bool,
    ) {
        if attempt != self.attempt {
            return;
        }
        self.busy = false;
        self.named_visible = true;
        self.custom_model_name.clear();
        self.root_url = Some(root);
        self.deferred = deferred;
        models.truncate(SERVER_VISIBLE_MODEL_LIMIT);
        let first_id = models
            .iter()
            .find(|m| m.sees != Some(false))
            .map(|m| m.id.clone());
        self.models = models;
        let Some(first_id) = first_id else {
            self.apply_error(
                attempt,
                "None of its models can see pictures. Load one that can, or type its name.",
            );
            return;
        };
        self.chosen_model_id = Some(first_id);
        self.key_visible = false;
        self.has_saved_session = true;
        self.tag = ServerTag::Connected;
    }

    /// Marks a previously chosen model as unable to see pictures after deferred testing.
    pub fn mark_model_blind(&mut self, attempt: u64, model_id: &str) {
        if attempt != self.attempt {
            return;
        }
        self.busy = false;
        if let Some(m) = self.models.iter_mut().find(|m| m.id == model_id) {
            m.sees = Some(false);
        }
        let first_id = self
            .models
            .iter()
            .find(|m| m.sees != Some(false))
            .map(|m| m.id.clone());
        if let Some(id) = first_id {
            self.chosen_model_id = Some(id);
            self.tag = ServerTag::Connected;
        } else {
            self.apply_error(
                attempt,
                "None of its models can see pictures. Load one that can, or type its name.",
            );
        }
    }

    /// Mirrors `problem(error)` in `setup.js`.
    pub fn apply_error(&mut self, attempt: u64, reason: &str) {
        if attempt != self.attempt {
            return;
        }
        self.busy = false;
        self.has_saved_session = false;
        self.key_visible = true;
        let silent = reason == "No answer from this address.";
        let nameable = is_nameable_server_error(reason);
        if nameable {
            self.named_visible = true;
        }
        self.error_is_silent = silent;
        self.error_message = Some(if silent {
            "Nothing answered there. Check that the server is on, allows connections from other computers, and is on the same network.".to_owned()
        } else {
            reason.to_owned()
        });
        self.tag = ServerTag::Failed(if silent {
            "No answer".to_owned()
        } else {
            "Not connected".to_owned()
        });
    }

    /// Whether saving the chosen model requires a deferred vision probe first.
    #[must_use]
    pub fn chosen_needs_retest(&self) -> bool {
        let Some(chosen) = self.chosen_model_id.as_deref() else {
            return false;
        };
        self.deferred
            || self
                .models
                .iter()
                .find(|m| m.id == chosen)
                .is_some_and(|m| m.busy)
    }

    pub fn select_model(&mut self, id: &str) {
        if self.chosen_model_id.as_deref() == Some(id) {
            return;
        }
        self.attempt = self.attempt.wrapping_add(1);
        self.busy = false;
        self.chosen_model_id = Some(id.to_owned());
        self.tag = ServerTag::Connected;
    }

    pub fn clear_secret(&mut self) {
        self.api_key.clear();
        self.busy = false;
    }
}

/// Which macOS/Linux permission list is being requested on `access`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AccessKind {
    /// Accessibility / click & type (`"ctl"`).
    Ctl,
    /// Screen recording / see your screen (`"scr"`).
    Scr,
}

impl AccessKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ctl => "ctl",
            Self::Scr => "scr",
        }
    }

    #[must_use]
    pub const fn permission_action(self) -> &'static str {
        match self {
            Self::Ctl => "input",
            Self::Scr => "screen",
        }
    }
}

/// Mirrors `fine(state)` on the `access` screen in `setup.js`.
#[must_use]
pub const fn access_is_fine(state: PermissionStatus, access_checked: bool) -> bool {
    matches!(state, PermissionStatus::Ready)
        || (matches!(state, PermissionStatus::Test) && access_checked)
}

/// State of the `shortcut` key-press test screen.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ShortcutTestState {
    pub flash_remaining_ms: f32,
    pub pressed_once: bool,
}

impl ShortcutTestState {
    #[must_use]
    pub fn keys_down(&self) -> bool {
        self.flash_remaining_ms > 0.0
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn trigger_flash(&mut self) {
        self.flash_remaining_ms = SHORTCUT_FLASH_MS as f32;
    }

    /// Advances the 220 ms key press animation. Returns `true` when it finishes
    /// and transitions to `"There it is"`.
    pub fn advance(&mut self, dt_ms: f32) -> bool {
        if self.flash_remaining_ms <= 0.0 || dt_ms <= 0.0 {
            return false;
        }
        self.flash_remaining_ms = (self.flash_remaining_ms - dt_ms).max(0.0);
        if self.flash_remaining_ms == 0.0 && !self.pressed_once {
            self.pressed_once = true;
            return true;
        }
        false
    }
}

/// One guided real-desktop practice task matching `tasks` in `setup.js`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PracticeTask {
    pub ask: &'static str,
    pub text: &'static str,
    pub done_title: &'static str,
    pub done_text: &'static str,
}

/// The three guided desktop practice tasks from `opensky/app/setup.js`.
pub const PRACTICE_TASKS: &[PracticeTask] = &[
    PracticeTask {
        ask: "Turn on dark mode",
        text: "This one happens on your real computer, and it’s easy to undo.",
        done_title: "Done",
        done_text: "Ask to switch it back whenever you like.",
    },
    PracticeTask {
        ask: "How do I make text bigger?",
        text: "Ask how, and it shows you where to click.",
        done_title: "There it is",
        done_text: "Click it yourself, or ask Opensky to do it.",
    },
    PracticeTask {
        ask: "Put my screenshots in a folder",
        text: "Before it moves, sends or buys anything, it checks with you.",
        done_title: "That’s all it takes",
        done_text: "Opensky always asks before a step like that.",
    },
];

/// Payload pushed from `setup.js` to the floating `coach.js` panel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoachCard {
    pub title: String,
    pub text: String,
    pub at: usize,
    pub done: bool,
    pub next: String,
    pub skip: String,
    pub back: String,
}

/// Button / focus handoff action emitted by `coach.js`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoachAction {
    Back,
    Next,
    FocusBar,
    FocusBarLast,
}

/// Task completion event passed to `setup.ended(kind)` during practice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PracticeEndedKind {
    Done,
    Reply,
    Cancelled,
    Error,
}

impl PracticeEndedKind {
    #[must_use]
    pub const fn completes_task(self) -> bool {
        matches!(self, Self::Done | Self::Reply)
    }
}

/// Summary pill rendered on the `ready` screen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadySummaryItem {
    pub ok: bool,
    pub label: String,
    pub fix_step: Option<SetupStep>,
}

// ============================================================================
// Setup Window Coordinator (`opensky/app/setup-window.js`)
// ============================================================================

/// Screen rectangle in logical pixels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

/// Primary display work area in logical pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkArea {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl Default for WorkArea {
    fn default() -> Self {
        Self {
            x: 0,
            y: 0,
            width: 1440,
            height: 900,
        }
    }
}

/// Computes the scaled, centered setup window bounds and zoom factor (`setup-window.js`).
#[must_use]
pub fn compute_setup_window_bounds(work_area: WorkArea) -> (WindowRect, f32) {
    let w = work_area.width.max(1) as f32;
    let h = work_area.height.max(1) as f32;
    let scale = (w / (SETUP_WINDOW_WIDTH + SETUP_WINDOW_PADDING))
        .min(h / (SETUP_WINDOW_HEIGHT + SETUP_WINDOW_PADDING))
        .clamp(SETUP_WINDOW_MIN_SCALE, 1.0);
    let width = (SETUP_WINDOW_WIDTH * scale).round() as i32;
    let height = (SETUP_WINDOW_HEIGHT * scale).round() as i32;
    let x = (work_area.x as f32 + (w - width as f32) / 2.0).round() as i32;
    let y =
        (work_area.y as f32 + ((h - height as f32) * SETUP_WINDOW_Y_BIAS).max(0.0)).round() as i32;
    (
        WindowRect {
            x,
            y,
            width,
            height,
        },
        scale,
    )
}

/// Computes the floating drag-helper window bounds (`500 x 112`, bottom centered).
#[must_use]
pub fn compute_helper_window_bounds(work_area: WorkArea) -> WindowRect {
    let width = HELPER_WINDOW_WIDTH as i32;
    let height = HELPER_WINDOW_HEIGHT as i32;
    let x = work_area.x + ((work_area.width - width) as f32 / 2.0).round() as i32;
    let y = work_area.y + work_area.height - height - HELPER_BOTTOM_MARGIN as i32;
    WindowRect {
        x,
        y,
        width,
        height,
    }
}

/// Clamps a measured coach panel height to `[COACH_MIN_HEIGHT, COACH_MAX_HEIGHT]`.
#[must_use]
pub fn fit_coach_height(measured_height: f32) -> f32 {
    if !measured_height.is_finite() {
        return COACH_DEFAULT_HEIGHT;
    }
    measured_height
        .ceil()
        .clamp(COACH_MIN_HEIGHT, COACH_MAX_HEIGHT)
}

/// Computes coach panel width matching `Math.min(660, workArea.width - 140)`.
#[must_use]
pub fn coach_panel_width(work_area_width: f32) -> f32 {
    if !work_area_width.is_finite() || work_area_width <= 0.0 {
        return COACH_MAX_WIDTH;
    }
    (work_area_width - COACH_HORIZONTAL_GUTTER)
        .clamp(280.0, COACH_MAX_WIDTH)
        .min(work_area_width)
}

/// Computes the floating practice coach panel bounds matching `startCoach()` / `fitCoach()`.
#[must_use]
pub fn compute_coach_window_bounds(work_area: WorkArea, height: f32) -> WindowRect {
    let width = coach_panel_width(work_area.width as f32).round() as i32;
    let h = fit_coach_height(height) as i32;
    let x = work_area.x + ((work_area.width - width) as f32 / 2.0).round() as i32;
    let y = work_area.y + work_area.height - h - COACH_BOTTOM_MARGIN as i32;
    WindowRect {
        x,
        y,
        width,
        height: h,
    }
}

/// Mirrors `bundle()` in `setup-window.js`: trims macOS executable path to `.app`.
#[must_use]
pub fn bundle_path_from_exe(exe_path: &str) -> &str {
    match exe_path.find(".app/") {
        Some(idx) => &exe_path[..idx + 4],
        None => exe_path,
    }
}

/// Mirrors `whenDrawn(win, show)` in `setup-window.js`.
/// Ensures a window is revealed exactly once—either on `ready-to-show` or
/// `1000 ms` after `did-finish-load` if first paint stalls.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WhenDrawnGate {
    pub loaded: bool,
    pub elapsed_after_load_ms: u64,
    pub shown: bool,
    pub cancelled: bool,
}

impl WhenDrawnGate {
    pub fn on_did_finish_load(&mut self) {
        if !self.shown && !self.cancelled {
            self.loaded = true;
            self.elapsed_after_load_ms = 0;
        }
    }

    /// Returns `true` on the single call that triggers showing the window.
    pub fn on_ready_to_show(&mut self) -> bool {
        if self.shown || self.cancelled {
            return false;
        }
        self.shown = true;
        true
    }

    /// Advances the fallback timer; returns `true` once if 1000 ms elapsed after load.
    pub fn advance_ms(&mut self, dt_ms: u64) -> bool {
        if !self.loaded || self.shown || self.cancelled {
            return false;
        }
        self.elapsed_after_load_ms = self.elapsed_after_load_ms.saturating_add(dt_ms);
        if self.elapsed_after_load_ms >= WHEN_DRAWN_FALLBACK_MS {
            self.shown = true;
            return true;
        }
        false
    }

    pub fn cancel(&mut self) {
        self.cancelled = true;
    }
}

/// Identifies the IPC sender origin for `Setup.owns(event)` security filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SetupChannelSender {
    SetupWindowMainFrame,
    HelperWindowMainFrame,
    CoachWindowMainFrame,
    SubFrame,
    ExternalWindow,
}

/// Pure lifecycle state for the `setup-window.js` local voice trial.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SetupTrialSession {
    pub preparing: bool,
    pub listening: bool,
    pub aborted: bool,
    pub trial_id: u64,
    pub sample_rate_hz: u32,
    pub received_bytes: usize,
}

impl SetupTrialSession {
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.preparing || self.listening
    }
}

/// Declarative commands emitted by [`SetupWindowCoordinator`] to the host windowing layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SetupWindowCommand {
    OpenWindow {
        bounds: WindowRect,
        zoom_percent: u32,
    },
    ShowWindow,
    HideWindow,
    FocusWindow,
    RestoreWindow,
    MinimizeWindow,
    DestroyWindow,
    SendToSetupGo(SetupStep),
    SendHeard(VoiceHeardEvent),
    SendAccess(SetupPermissions),
    SendGranted(AccessKind),
    SendPressed,
    SendPracticeEnded(PracticeEndedKind),
    SendCoachAction(CoachAction),
    SendCoachCard(CoachCard),
    SendCoachFocus {
        last: bool,
    },
    ShowHelper {
        kind: AccessKind,
        bounds: WindowRect,
    },
    DestroyHelper,
    StartDragBundle,
    RevealBundle,
    ShowCoach {
        bounds: WindowRect,
    },
    ResizeCoach {
        bounds: WindowRect,
    },
    DestroyCoach,
    ShowBar,
    FocusBar {
        last: bool,
    },
    GuideBar(Option<CoachCard>),
    RememberStep(SetupStep),
    StartTrialListen {
        trial_id: u64,
    },
    PushTrialAudio(Vec<u8>),
    StopTrialListening,
    NotifyOpened,
    NotifyClosed,
}

/// Pure-Rust port of `class Setup` in `opensky/app/setup-window.js`.
///
/// Owns the lifecycle of all three setup windows (main wizard, macOS drag helper,
/// and floating desktop practice coach), the local voice trial gate, and IPC
/// sender ownership validation.
#[derive(Debug, Clone)]
pub struct SetupWindowCoordinator {
    pub window_active: bool,
    pub window_minimized: bool,
    pub window_hidden: bool,
    pub window_bounds: WindowRect,
    pub window_zoom: f32,
    pub window_drawn: WhenDrawnGate,
    pub helper_active: bool,
    pub helper_kind: Option<AccessKind>,
    pub helper_bounds: WindowRect,
    pub helper_drawn: WhenDrawnGate,
    pub helper_poll_ms: u64,
    pub coach_active: bool,
    pub coach_visible: bool,
    pub coach_bounds: WindowRect,
    pub coach_drawn: WhenDrawnGate,
    pub card: Option<CoachCard>,
    pub step: SetupStep,
    pub start_step: Option<SetupStep>,
    pub trial: SetupTrialSession,
    pub last_work_area: WorkArea,
}

impl Default for SetupWindowCoordinator {
    fn default() -> Self {
        Self {
            window_active: false,
            window_minimized: false,
            window_hidden: false,
            window_bounds: WindowRect::default(),
            window_zoom: 1.0,
            window_drawn: WhenDrawnGate::default(),
            helper_active: false,
            helper_kind: None,
            helper_bounds: WindowRect::default(),
            helper_drawn: WhenDrawnGate::default(),
            helper_poll_ms: 0,
            coach_active: false,
            coach_visible: false,
            coach_bounds: WindowRect::default(),
            coach_drawn: WhenDrawnGate::default(),
            card: None,
            step: SetupStep::Welcome,
            start_step: None,
            trial: SetupTrialSession::default(),
            last_work_area: WorkArea::default(),
        }
    }
}

impl SetupWindowCoordinator {
    /// Security check mirroring `owns(event)`: only main frames of the three owned
    /// windows may send messages on setup channels.
    #[must_use]
    pub fn owns(&self, sender: SetupChannelSender) -> bool {
        match sender {
            SetupChannelSender::SetupWindowMainFrame => self.window_active,
            SetupChannelSender::HelperWindowMainFrame => self.helper_active,
            SetupChannelSender::CoachWindowMainFrame => self.coach_active,
            SetupChannelSender::SubFrame | SetupChannelSender::ExternalWindow => false,
        }
    }

    /// Mirrors `open(step)` in `setup-window.js`.
    pub fn open(
        &mut self,
        step: Option<SetupStep>,
        work_area: WorkArea,
    ) -> Vec<SetupWindowCommand> {
        let mut cmds = Vec::new();
        self.last_work_area = work_area;
        if self.window_active {
            if let Some(wanted) = step {
                cmds.push(SetupWindowCommand::SendToSetupGo(wanted));
            }
            cmds.extend(self.return_to_window());
            return cmds;
        }
        self.start_step = step;
        let (bounds, scale) = compute_setup_window_bounds(work_area);
        self.window_active = true;
        self.window_minimized = false;
        self.window_hidden = false;
        self.window_bounds = bounds;
        self.window_zoom = scale;
        self.window_drawn = WhenDrawnGate::default();
        cmds.push(SetupWindowCommand::OpenWindow {
            bounds,
            zoom_percent: (scale * 100.0).round() as u32,
        });
        cmds
    }

    /// Mirrors `begin()` in `setup-window.js`.
    #[must_use]
    pub fn begin(&self) -> (Option<SetupStep>, Vec2) {
        (self.start_step, SETUP_WINDOW_SIZE)
    }

    /// Mirrors `whenDrawn` firing on the main setup window.
    pub fn on_window_ready_to_show(&mut self) -> Vec<SetupWindowCommand> {
        if self.window_active && self.window_drawn.on_ready_to_show() {
            vec![
                SetupWindowCommand::ShowWindow,
                SetupWindowCommand::NotifyOpened,
            ]
        } else {
            Vec::new()
        }
    }

    /// Mirrors `returnToWindow()`.
    pub fn return_to_window(&mut self) -> Vec<SetupWindowCommand> {
        let mut cmds = self.end_helper(true);
        if !self.window_active {
            return cmds;
        }
        if self.window_minimized {
            self.window_minimized = false;
            cmds.push(SetupWindowCommand::RestoreWindow);
        }
        self.window_hidden = false;
        cmds.push(SetupWindowCommand::ShowWindow);
        cmds.push(SetupWindowCommand::FocusWindow);
        cmds
    }

    /// Mirrors `moved(step)`: tears down voice trial or coach when leaving their screens.
    pub fn moved(&mut self, next: SetupStep) -> Vec<SetupWindowCommand> {
        let mut cmds = Vec::new();
        let before = self.step;
        self.step = next;
        if before == SetupStep::Voice && next != SetupStep::Voice {
            cmds.extend(self.stop_trial());
        }
        if before == SetupStep::Practice && next != SetupStep::Practice {
            cmds.extend(self.end_coach());
        }
        if next == SetupStep::Practice {
            cmds.extend(self.start_coach(self.last_work_area));
        }
        cmds.push(SetupWindowCommand::RememberStep(next));
        cmds
    }

    // -- Voice trial lifecycle --

    /// Begins preparing a local voice trial (only while active on `Voice`).
    pub fn start_trial_prepare(&mut self) -> bool {
        if !self.window_active || self.step != SetupStep::Voice || self.trial.is_active() {
            return false;
        }
        self.trial.preparing = true;
        self.trial.listening = false;
        self.trial.aborted = false;
        self.trial.sample_rate_hz = TRIAL_SAMPLE_RATE_HZ;
        true
    }

    /// Marks the prepared speech server ready and starts listening.
    pub fn mark_trial_ready(&mut self) -> Vec<SetupWindowCommand> {
        if !self.trial.preparing || self.trial.aborted {
            return Vec::new();
        }
        if !self.window_active || self.step != SetupStep::Voice {
            return self.stop_trial();
        }
        self.trial.preparing = false;
        self.trial.listening = true;
        self.trial.trial_id = self.trial.trial_id.wrapping_add(1);
        vec![SetupWindowCommand::StartTrialListen {
            trial_id: self.trial.trial_id,
        }]
    }

    pub fn push_trial_audio(&mut self, bytes: Vec<u8>) -> Vec<SetupWindowCommand> {
        if !self.trial.listening {
            return Vec::new();
        }
        self.trial.received_bytes = self.trial.received_bytes.saturating_add(bytes.len());
        vec![SetupWindowCommand::PushTrialAudio(bytes)]
    }

    pub fn trial_heard(&self, text: String, is_scroll: bool) -> Vec<SetupWindowCommand> {
        if !self.trial.listening {
            return Vec::new();
        }
        let scroll = !text.is_empty() && is_scroll;
        vec![SetupWindowCommand::SendHeard(VoiceHeardEvent {
            text,
            scroll,
            failed: false,
            reason: String::new(),
        })]
    }

    pub fn fail_trial(&mut self, reason: impl Into<String>) -> Vec<SetupWindowCommand> {
        let mut cmds = self.stop_trial();
        cmds.push(SetupWindowCommand::SendHeard(VoiceHeardEvent {
            text: String::new(),
            scroll: false,
            failed: true,
            reason: reason.into(),
        }));
        cmds
    }

    pub fn stop_trial(&mut self) -> Vec<SetupWindowCommand> {
        let was_listening = self.trial.listening;
        let was_preparing = self.trial.preparing;
        if !was_listening && !was_preparing {
            return Vec::new();
        }
        self.trial.aborted = true;
        self.trial.preparing = false;
        self.trial.listening = false;
        if was_listening {
            vec![SetupWindowCommand::StopTrialListening]
        } else {
            Vec::new()
        }
    }

    // -- macOS drag helper lifecycle --

    pub fn show_helper(
        &mut self,
        kind: AccessKind,
        work_area: WorkArea,
    ) -> Vec<SetupWindowCommand> {
        let mut cmds = self.end_helper(false);
        self.last_work_area = work_area;
        self.helper_active = true;
        self.helper_kind = Some(kind);
        self.helper_bounds = compute_helper_window_bounds(work_area);
        self.helper_drawn = WhenDrawnGate::default();
        self.helper_poll_ms = 0;
        cmds.push(SetupWindowCommand::ShowHelper {
            kind,
            bounds: self.helper_bounds,
        });
        if self.window_active {
            self.window_hidden = true;
            cmds.push(SetupWindowCommand::HideWindow);
        }
        cmds
    }

    /// Advances the 500 ms helper permission watch interval.
    pub fn poll_helper(
        &mut self,
        dt_ms: u64,
        permissions: SetupPermissions,
    ) -> Vec<SetupWindowCommand> {
        if !self.helper_active {
            return Vec::new();
        }
        self.helper_poll_ms = self.helper_poll_ms.saturating_add(dt_ms);
        if self.helper_poll_ms < HELPER_POLL_INTERVAL_MS {
            return Vec::new();
        }
        self.helper_poll_ms %= HELPER_POLL_INTERVAL_MS;
        let mut cmds = vec![SetupWindowCommand::SendAccess(permissions)];
        if let Some(kind) = self.helper_kind {
            let status = match kind {
                AccessKind::Ctl => permissions.input,
                AccessKind::Scr => permissions.screen,
            };
            if status == PermissionStatus::Ready {
                cmds.extend(self.granted(kind));
            }
        }
        cmds
    }

    pub fn granted(&mut self, kind: AccessKind) -> Vec<SetupWindowCommand> {
        let mut cmds = self.end_helper(true);
        cmds.push(SetupWindowCommand::SendGranted(kind));
        cmds
    }

    pub fn end_helper(&mut self, back: bool) -> Vec<SetupWindowCommand> {
        if !self.helper_active {
            return Vec::new();
        }
        self.helper_active = false;
        self.helper_kind = None;
        self.helper_drawn.cancel();
        self.helper_poll_ms = 0;
        let mut cmds = vec![SetupWindowCommand::DestroyHelper];
        if back && self.window_active {
            self.window_hidden = false;
            cmds.push(SetupWindowCommand::ShowWindow);
            cmds.push(SetupWindowCommand::FocusWindow);
        }
        cmds
    }

    pub fn drag_from(&self, sender: SetupChannelSender) -> Vec<SetupWindowCommand> {
        if sender == SetupChannelSender::HelperWindowMainFrame && self.helper_active {
            vec![SetupWindowCommand::StartDragBundle]
        } else {
            Vec::new()
        }
    }

    // -- Floating practice coach lifecycle --

    pub fn start_coach(&mut self, work_area: WorkArea) -> Vec<SetupWindowCommand> {
        if self.coach_active {
            return Vec::new();
        }
        self.last_work_area = work_area;
        self.coach_active = true;
        self.coach_visible = false;
        self.coach_bounds = compute_coach_window_bounds(work_area, COACH_DEFAULT_HEIGHT);
        self.coach_drawn = WhenDrawnGate::default();
        vec![SetupWindowCommand::ShowCoach {
            bounds: self.coach_bounds,
        }]
    }

    pub fn on_coach_ready_to_show(&mut self) -> Vec<SetupWindowCommand> {
        if !self.coach_active || !self.coach_drawn.on_ready_to_show() {
            return Vec::new();
        }
        self.coach_visible = true;
        let mut cmds = Vec::new();
        if self.window_active {
            self.window_hidden = true;
            cmds.push(SetupWindowCommand::HideWindow);
        }
        cmds.push(SetupWindowCommand::ShowBar);
        if let Some(card) = &self.card {
            cmds.push(SetupWindowCommand::GuideBar(Some(card.clone())));
        }
        cmds
    }

    pub fn focus_coach(&self, last: bool) -> Vec<SetupWindowCommand> {
        if !self.window_active || !self.coach_active || !self.coach_visible {
            return Vec::new();
        }
        vec![SetupWindowCommand::SendCoachFocus { last }]
    }

    pub fn guide(&mut self, card: CoachCard) -> Vec<SetupWindowCommand> {
        if self.step != SetupStep::Practice {
            return Vec::new();
        }
        self.card = Some(card.clone());
        let mut cmds = Vec::new();
        if self.coach_active {
            cmds.push(SetupWindowCommand::SendCoachCard(card.clone()));
            if self.coach_visible {
                cmds.push(SetupWindowCommand::GuideBar(Some(card)));
            }
        }
        cmds
    }

    pub fn fit_coach(&mut self, height: f32, work_area: WorkArea) -> Vec<SetupWindowCommand> {
        if !self.coach_active || !height.is_finite() {
            return Vec::new();
        }
        let next = fit_coach_height(height) as i32;
        self.coach_bounds.height = next;
        self.coach_bounds.y = work_area.y + work_area.height - next - COACH_BOTTOM_MARGIN as i32;
        vec![SetupWindowCommand::ResizeCoach {
            bounds: self.coach_bounds,
        }]
    }

    pub fn coach_ipc(
        &self,
        action: CoachAction,
        sender: SetupChannelSender,
        coach_focused: bool,
    ) -> Vec<SetupWindowCommand> {
        if self.step != SetupStep::Practice
            || sender != SetupChannelSender::CoachWindowMainFrame
            || !self.coach_active
        {
            return Vec::new();
        }
        match action {
            CoachAction::FocusBar | CoachAction::FocusBarLast => {
                if coach_focused {
                    vec![SetupWindowCommand::FocusBar {
                        last: action == CoachAction::FocusBarLast,
                    }]
                } else {
                    Vec::new()
                }
            }
            CoachAction::Back | CoachAction::Next => {
                vec![SetupWindowCommand::SendCoachAction(action)]
            }
        }
    }

    pub fn end_coach(&mut self) -> Vec<SetupWindowCommand> {
        if !self.coach_active {
            return Vec::new();
        }
        self.coach_active = false;
        self.coach_visible = false;
        self.coach_drawn.cancel();
        self.card = None;
        let mut cmds = vec![
            SetupWindowCommand::GuideBar(None),
            SetupWindowCommand::DestroyCoach,
        ];
        if self.window_active {
            cmds.extend(self.return_to_window());
        }
        cmds
    }

    /// Mirrors `pressed()`: only returns `true` while active on `Shortcut`.
    pub fn shortcut_pressed(&self) -> (bool, Vec<SetupWindowCommand>) {
        if !self.window_active || self.step != SetupStep::Shortcut {
            return (false, Vec::new());
        }
        (true, vec![SetupWindowCommand::SendPressed])
    }

    /// Mirrors `ended(kind)`: only notifies while active on `Practice`.
    pub fn practice_ended(&self, kind: PracticeEndedKind) -> Vec<SetupWindowCommand> {
        if self.step == SetupStep::Practice && self.window_active {
            vec![SetupWindowCommand::SendPracticeEnded(kind)]
        } else {
            Vec::new()
        }
    }

    /// Mirrors `close()` + the window `"closed"` cleanup handler.
    pub fn close(&mut self) -> Vec<SetupWindowCommand> {
        let mut cmds = self.end_coach();
        cmds.extend(self.end_helper(false));
        cmds.extend(self.stop_trial());
        if self.window_active {
            self.window_active = false;
            self.window_drawn.cancel();
            cmds.push(SetupWindowCommand::DestroyWindow);
            cmds.push(SetupWindowCommand::NotifyClosed);
        }
        cmds
    }
}

// ============================================================================
// Unified Setup Wizard State & Actions
// ============================================================================

/// Declarative actions emitted by the setup, helper, and coach UIs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OsSetupAction {
    Close,
    Minimize,
    StepChanged(SetupStep),
    Finish,
    SetVoice(bool),
    SetLocalVoice(bool),
    CheckWhisper,
    OpenVoiceGuide,
    AskMicPermission,
    OpenMicSettings,
    StartListening,
    QuietVoice,
    InvokeConnector,
    FetchChatGptModels,
    ConnectAi {
        connection: String,
        model: String,
        key: Option<String>,
        address: Option<String>,
    },
    OnDevice(OnDeviceAction),
    OpenKeyPage(String),
    InspectServer {
        address: String,
        key: String,
        model_name: String,
        attempt: u64,
    },
    OpenAccess(AccessKind),
    ShowHelper(AccessKind),
    DragBundle,
    RevealBundle,
    EndHelper,
    ShowBar,
    FocusBar {
        last: bool,
    },
    GuideCoach(CoachCard),
    CoachAction(CoachAction),
    SetStartAtLogin(bool),
    RefreshSettings,
}

/// Complete pure-Rust state for Opensky's setup wizard, drag helper, and coach panel.
#[derive(Debug, Clone)]
pub struct OsSetupState {
    pub prefs: SetupPrefs,
    pub step: SetupStep,
    pub start_step: Option<SetupStep>,
    pub single: bool,
    pub trouble: String,
    pub guide_visit: Option<u64>,
    pub access_checked: bool,
    pub token: u64,
    pub task_index: usize,
    pub task_done: bool,
    pub live_announcement: String,
    pub sky_height: f32,
    pub sky_from: f32,
    pub sky_target: f32,
    pub sky_anim_ms: f32,
    pub clock_s: f64,
    pub wave_level: f32,
    pub wave_target: f32,
    pub reduced_motion: bool,
    pub demo: WelcomeDemoState,
    pub linux_voice: LinuxVoiceCheckState,
    pub voice: VoiceScreenState,
    pub chatgpt: ChatGptState,
    pub local: OnDeviceState,
    pub api_key: ApiKeyState,
    pub server: CustomServerState,
    pub shortcut: ShortcutTestState,
    pub helper_kind: AccessKind,
    pub helper_revealed: bool,
    pub coach_card: Option<CoachCard>,
    pub coach_focused: bool,
    pub window: SetupWindowCoordinator,
    pub palette: OsSetupPalette,
}

impl Default for OsSetupState {
    fn default() -> Self {
        Self::new(SetupPrefs::default(), None)
    }
}

impl OsSetupState {
    #[must_use]
    pub fn new(prefs: SetupPrefs, start_step: Option<SetupStep>) -> Self {
        let initial = start_step.unwrap_or(SetupStep::Welcome);
        let single = prefs.onboarded && start_step.is_some_and(SetupStep::allows_single_mode);
        let mut state = Self {
            prefs,
            step: initial,
            start_step,
            single,
            trouble: String::new(),
            guide_visit: None,
            access_checked: false,
            token: 0,
            task_index: 0,
            task_done: false,
            live_announcement: String::new(),
            sky_height: initial.height(),
            sky_from: initial.height(),
            sky_target: initial.height(),
            sky_anim_ms: SKY_CLIMB_DURATION_MS,
            clock_s: 0.0,
            wave_level: 0.0,
            wave_target: 0.0,
            reduced_motion: false,
            demo: WelcomeDemoState::default(),
            linux_voice: LinuxVoiceCheckState::Checking,
            voice: VoiceScreenState::default(),
            chatgpt: ChatGptState::default(),
            local: OnDeviceState::default(),
            api_key: ApiKeyState::default(),
            server: CustomServerState::default(),
            shortcut: ShortcutTestState::default(),
            helper_kind: AccessKind::Ctl,
            helper_revealed: false,
            coach_card: None,
            coach_focused: false,
            window: SetupWindowCoordinator::default(),
            palette: OsSetupPalette::OPENSKY,
        };
        state.server.address = state.prefs.custom_base_url.clone();
        state
    }

    #[must_use]
    pub fn here(&self) -> &'static str {
        self.prefs.platform.here_label()
    }

    #[must_use]
    pub fn radii(&self) -> OsSetupRadii {
        OsSetupRadii::for_platform(self.prefs.platform)
    }

    #[must_use]
    pub fn show_back_button(&self) -> bool {
        !(self.step == SetupStep::Welcome || (self.single && self.start_step == Some(self.step)))
    }

    /// Mirrors `go(next, problem)` in `setup.js`.
    pub fn go(&mut self, next: SetupStep, problem: impl Into<String>) -> Vec<OsSetupAction> {
        let problem = problem.into();
        self.token = self.token.wrapping_add(1);
        self.trouble = problem;
        self.step = next;
        if next != SetupStep::Access || !self.trouble.is_empty() {
            self.access_checked = false;
        }
        self.sky_from = self.sky_height;
        self.sky_target = next.height();
        self.sky_anim_ms = 0.0;
        if self.reduced_motion {
            self.sky_height = self.sky_target;
            self.sky_anim_ms = SKY_CLIMB_DURATION_MS;
        }

        let mut actions = vec![OsSetupAction::StepChanged(next)];
        let _ = self.window.moved(next);

        match next {
            SetupStep::Mic => {
                if self.prefs.platform.is_linux()
                    && !self.prefs.packaged_voice
                    && self.linux_voice != LinuxVoiceCheckState::Available
                {
                    self.linux_voice = LinuxVoiceCheckState::Checking;
                    actions.push(OsSetupAction::CheckWhisper);
                }
            }
            SetupStep::Voice => {
                self.voice.reset();
                actions.push(OsSetupAction::StartListening);
            }
            SetupStep::Chatgpt => {
                self.chatgpt.reset();
                if self.trouble.is_empty() {
                    actions.push(OsSetupAction::InvokeConnector);
                } else {
                    self.chatgpt.fail(self.trouble.clone());
                }
            }
            SetupStep::Local => {
                self.local.busy = true;
                self.local.phase = OnDevicePhase::Checking;
                actions.push(OsSetupAction::OnDevice(OnDeviceAction::Check));
            }
            SetupStep::Key => {
                self.api_key.on_input_changed();
            }
            SetupStep::Server => {
                if !self.prefs.custom_base_url.is_empty() && self.server.address.is_empty() {
                    self.server.address = self.prefs.custom_base_url.clone();
                }
                self.server.on_address_changed();
            }
            SetupStep::Shortcut => {
                self.shortcut.reset();
            }
            SetupStep::Practice => {
                self.task_index = 0;
                actions.push(self.build_and_store_coach_action(false));
            }
            _ => {}
        }
        actions
    }

    /// Mirrors `after()` in `setup.js`.
    pub fn after(&mut self) -> Vec<OsSetupAction> {
        if self.single {
            return vec![OsSetupAction::Close];
        }
        let list = setup_path_slice(self.prefs.platform);
        let idx = step_index(self.step, self.prefs.platform);
        let next = list.get(idx + 1).copied().unwrap_or(SetupStep::Ready);
        self.go(next, "")
    }

    /// Mirrors `goBack()` in `setup.js`.
    pub fn go_back(&mut self) -> Vec<OsSetupAction> {
        if let Some(parent) = self.step.parent_step() {
            let target = if !self.trouble.is_empty() && self.step != SetupStep::Voice {
                self.step
            } else {
                parent
            };
            return self.go(target, "");
        }
        let list = setup_path_slice(self.prefs.platform);
        let idx = step_index(self.step, self.prefs.platform);
        let prev = list
            .get(idx.saturating_sub(1))
            .copied()
            .unwrap_or(SetupStep::Welcome);
        self.go(prev, "")
    }

    /// Advances animations, demo typing, voice timeout, and shortcut flash.
    pub fn tick(&mut self, dt_ms: f32) {
        if dt_ms <= 0.0 {
            return;
        }
        if !self.reduced_motion {
            self.clock_s += (dt_ms as f64) / 1000.0;
        }
        if self.sky_anim_ms < SKY_CLIMB_DURATION_MS {
            if self.reduced_motion {
                self.sky_height = self.sky_target;
                self.sky_anim_ms = SKY_CLIMB_DURATION_MS;
            } else {
                self.sky_anim_ms = (self.sky_anim_ms + dt_ms).min(SKY_CLIMB_DURATION_MS);
                let t = (self.sky_anim_ms / SKY_CLIMB_DURATION_MS).clamp(0.0, 1.0);
                let ease = 1.0 - (1.0 - t).powi(3);
                self.sky_height = self.sky_from + (self.sky_target - self.sky_from) * ease;
            }
        }
        if self.step == SetupStep::Welcome {
            self.demo.advance(dt_ms, self.reduced_motion);
            self.wave_target = self.demo.wave_target;
        }
        if self.step == SetupStep::Voice {
            self.voice.advance(dt_ms, self.reduced_motion);
        }
        if self.step == SetupStep::Shortcut {
            self.shortcut.advance(dt_ms);
        }
        self.wave_level += (self.wave_target - self.wave_level) * 0.22;
    }

    /// Records the accessible announcement matching `copy()` in `setup.js`.
    pub fn announce_copy(&mut self, title: &str, text: &str) {
        let now = step_index(self.step, self.prefs.platform) + 1;
        let total = setup_path_slice(self.prefs.platform).len();
        self.live_announcement.clear();
        if self.single {
            let _ = write!(self.live_announcement, "{title}. {text}");
        } else {
            let _ = write!(
                self.live_announcement,
                "{title}. {text} Step {now} of {total}"
            );
        }
    }

    /// Handles a `"heard"` event from the voice trial (`heard()` in `setup.js`).
    pub fn on_heard(&mut self, event: VoiceHeardEvent) -> Vec<OsSetupAction> {
        if self.step != SetupStep::Voice {
            return Vec::new();
        }
        if event.failed {
            return self.on_voice_trouble(&event.reason);
        }
        if event.text.is_empty() {
            return Vec::new();
        }
        if !event.scroll {
            self.voice.heard_text = Some(event.text);
            return Vec::new();
        }
        self.voice.heard_text = Some(event.text);
        self.voice.scroll_matched = true;
        self.voice.roll_target_px = EXAMPLE_ROLL_STEP_PX;
        self.live_announcement = "It heard you".to_owned();
        Vec::new()
    }

    /// Mirrors `voiceTrouble(error)` in `setup.js`.
    pub fn on_voice_trouble(&mut self, reason: &str) -> Vec<OsSetupAction> {
        if reason
            .as_bytes()
            .windows(10)
            .any(|w| w.eq_ignore_ascii_case(b"microphone"))
        {
            return self.go(SetupStep::Mic, "mic");
        }
        self.voice.error_message = Some(
            "Voice couldn’t start. You can skip this and type, then try again later.".to_owned(),
        );
        Vec::new()
    }

    /// Handles `checkWhisper` result on Linux when `packaged_voice` is false.
    pub fn on_linux_whisper_checked(&mut self, available: bool) {
        if self.step != SetupStep::Mic {
            return;
        }
        if available {
            self.guide_visit = None;
            self.linux_voice = LinuxVoiceCheckState::Available;
        } else {
            self.linux_voice = LinuxVoiceCheckState::Unavailable;
        }
    }

    /// Handles `"pressed"` from the global shortcut listener.
    pub fn on_shortcut_pressed(&mut self) -> Vec<OsSetupAction> {
        if self.step != SetupStep::Shortcut || self.shortcut.pressed_once {
            return Vec::new();
        }
        self.shortcut.trigger_flash();
        self.live_announcement = "There it is".to_owned();
        vec![OsSetupAction::ShowBar]
    }

    /// Builds the coach card matching `coach(done)` in `setup.js`.
    #[must_use]
    pub fn build_coach_card(&self, done: bool) -> CoachCard {
        let task = PRACTICE_TASKS[self.task_index % PRACTICE_TASKS.len()];
        let phrase = say_quoted(task.ask);
        let title = if done {
            task.done_title.to_owned()
        } else if self.prefs.voice {
            fmt_tpl("Say {phrase}", &[("phrase", &phrase)])
        } else {
            fmt_tpl("Type {phrase}", &[("phrase", &phrase)])
        };
        let text = if done { task.done_text } else { task.text }.to_owned();
        CoachCard {
            title,
            text,
            at: self.task_index,
            done,
            next: "Continue".to_owned(),
            skip: "Skip".to_owned(),
            back: "Back".to_owned(),
        }
    }

    fn build_and_store_coach_action(&mut self, done: bool) -> OsSetupAction {
        self.task_done = done;
        let card = self.build_coach_card(done);
        self.coach_card = Some(card.clone());
        let _ = self.window.guide(card.clone());
        OsSetupAction::GuideCoach(card)
    }

    /// Mirrors `coachButton(action)` in `setup.js`.
    pub fn on_coach_action(&mut self, action: CoachAction) -> Vec<OsSetupAction> {
        if self.step != SetupStep::Practice {
            return Vec::new();
        }
        match action {
            CoachAction::Back => {
                if self.task_done {
                    return vec![self.build_and_store_coach_action(false)];
                }
                if self.task_index == 0 {
                    return self.go(SetupStep::Shortcut, "");
                }
                self.task_index -= 1;
                vec![self.build_and_store_coach_action(false)]
            }
            CoachAction::Next => {
                self.task_index += 1;
                if self.task_index >= PRACTICE_TASKS.len() {
                    return self.go(SetupStep::Ready, "");
                }
                vec![self.build_and_store_coach_action(false)]
            }
            CoachAction::FocusBar => vec![OsSetupAction::FocusBar { last: false }],
            CoachAction::FocusBarLast => vec![OsSetupAction::FocusBar { last: true }],
        }
    }

    /// Mirrors `"ended"` message handling during `practice`.
    pub fn on_practice_ended(&mut self, kind: PracticeEndedKind) -> Vec<OsSetupAction> {
        if self.step == SetupStep::Practice && kind.completes_task() && !self.task_done {
            vec![self.build_and_store_coach_action(true)]
        } else {
            Vec::new()
        }
    }

    /// Mirrors `"granted"` handling on the `access` screen (chains `ctl` -> `scr`).
    pub fn on_access_granted(
        &mut self,
        kind: AccessKind,
        next_prefs: SetupPrefs,
    ) -> Vec<OsSetupAction> {
        self.prefs = next_prefs;
        let mut actions = self.go(SetupStep::Access, "");
        if kind == AccessKind::Ctl
            && self.prefs.permissions.input == PermissionStatus::Ready
            && self.prefs.permissions.screen != PermissionStatus::Ready
        {
            actions.push(OsSetupAction::OpenAccess(AccessKind::Scr));
            if self.prefs.platform.is_mac() {
                self.helper_kind = AccessKind::Scr;
                actions.push(OsSetupAction::ShowHelper(AccessKind::Scr));
            }
        }
        actions
    }

    /// Mirrors the window focus listener in `setup.js`.
    pub fn on_window_focus(&mut self) -> Vec<OsSetupAction> {
        if self.step == SetupStep::Mic && self.guide_visit == Some(self.token) {
            self.guide_visit = None;
            let trouble = self.trouble.clone();
            return self.go(SetupStep::Mic, trouble);
        }
        vec![OsSetupAction::RefreshSettings]
    }

    /// Builds the summary pills rendered on the `ready` screen.
    #[must_use]
    pub fn ready_summary(&self) -> Vec<ReadySummaryItem> {
        let perms = self.prefs.permissions;
        let hears = self.prefs.voice
            && !matches!(
                perms.mic,
                PermissionStatus::Settings | PermissionStatus::Restricted | PermissionStatus::Allow
            );
        let live = self.prefs.hears == "ai" && self.prefs.configured;
        let svc = service_name(&self.prefs.provider);
        let mut items = Vec::with_capacity(4);

        if hears {
            let label = if live {
                fmt_tpl("Voice through {service}", &[("service", svc)])
            } else {
                fmt_tpl("Voice on {computer}", &[("computer", self.here())])
            };
            items.push(ReadySummaryItem {
                ok: true,
                label,
                fix_step: None,
            });
        } else {
            items.push(ReadySummaryItem {
                ok: false,
                label: "Voice is off.".to_owned(),
                fix_step: Some(SetupStep::Mic),
            });
        }

        if self.prefs.configured {
            items.push(ReadySummaryItem {
                ok: true,
                label: svc.to_owned(),
                fix_step: None,
            });
        } else {
            items.push(ReadySummaryItem {
                ok: false,
                label: "No AI yet.".to_owned(),
                fix_step: Some(SetupStep::Ai),
            });
        }

        if !self.prefs.platform.is_windows() {
            let seen = !self.prefs.platform.is_mac()
                || (perms.input == PermissionStatus::Ready
                    && perms.screen == PermissionStatus::Ready);
            if seen {
                items.push(ReadySummaryItem {
                    ok: true,
                    label: "Screen access".to_owned(),
                    fix_step: None,
                });
            } else {
                items.push(ReadySummaryItem {
                    ok: false,
                    label: "Screen access is off.".to_owned(),
                    fix_step: Some(SetupStep::Access),
                });
            }
        }

        if !self.prefs.shortcut_keys.is_empty() {
            items.push(ReadySummaryItem {
                ok: true,
                label: join_shortcut_summary(
                    &self.prefs.shortcut_keys,
                    self.prefs.platform.is_mac(),
                ),
                fix_step: None,
            });
        }

        items
    }
}

// ============================================================================
// Audio Loudness & Procedural Sky / Wave Painter (`sky.js`, `wave.js`)
// ============================================================================

/// Deterministic hash in `[0.0, 1.0)` matching `hash()` in `opensky/app/wave.js`.
#[must_use]
pub fn hash01(n: f64) -> f64 {
    let s = (n * 127.1).sin() * 43_758.545_3;
    s - s.floor()
}

/// 1D Hermite-interpolated value noise matching `noise()` in `opensky/app/wave.js`.
#[must_use]
pub fn value_noise(x: f64) -> f64 {
    let i = x.floor();
    let f = x - i;
    let u = f * f * (3.0 - 2.0 * f);
    hash01(i) * (1.0 - u) + hash01(i + 1.0) * u
}

/// 6-octave ridged multifractal function matching `ridge()` in `opensky/app/wave.js`.
#[must_use]
pub fn ridge_noise(x: f64, seed: f64) -> f64 {
    let mut value = 0.0;
    let mut size = 0.56;
    let mut rate = 1.0;
    for octave in 0..6 {
        value += size
            * (1.0 - (2.0 * value_noise(x * rate + seed + f64::from(octave) * 17.0) - 1.0).abs());
        size *= 0.46;
        rate *= 2.07;
    }
    value
}

/// Mirrors `measureAudio(bytes)` in `opensky/app/wave.js`.
/// Returns `(mean_square_power, normalized_level_0_to_1)`.
#[must_use]
pub fn measure_audio_pcm16_le(bytes: &[u8]) -> (f64, f32) {
    let count = bytes.len() / 2;
    let mut power = 0.0_f64;
    for chunk in bytes.as_chunks::<2>().0 {
        let sample = i16::from_le_bytes([chunk[0], chunk[1]]) as f64;
        power += sample * sample;
    }
    let mean = if count > 0 { power / count as f64 } else { 0.0 };
    let db = 10.0 * (mean / (2_f64.powi(30)) + 1e-9).log10();
    let level = ((db + 52.0) / 36.0).clamp(0.0, 1.0) as f32;
    (mean, level)
}

/// Mirrors `loudness(bytes)` in `opensky/app/wave.js`.
#[must_use]
pub fn audio_loudness(bytes: &[u8]) -> f32 {
    measure_audio_pcm16_le(bytes).1
}

fn smoothstep(from: f32, to: f32, x: f32) -> f32 {
    let t = ((x - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mix_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn rgb_color(c: [f32; 3], alpha: f32) -> Color32 {
    Color32::from_rgba_unmultiplied(
        c[0].round().clamp(0.0, 255.0) as u8,
        c[1].round().clamp(0.0, 255.0) as u8,
        c[2].round().clamp(0.0, 255.0) as u8,
        (alpha.clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}

const SKY_LIGHT_STOPS: [[[f32; 3]; 4]; 3] = [
    [
        [5.0, 10.0, 28.0],
        [14.0, 37.0, 84.0],
        [58.0, 114.0, 180.0],
        [4.0, 8.0, 25.0],
    ],
    [
        [8.0, 32.0, 90.0],
        [29.0, 93.0, 192.0],
        [143.0, 203.0, 246.0],
        [5.0, 18.0, 51.0],
    ],
    [
        [15.0, 91.0, 214.0],
        [73.0, 165.0, 248.0],
        [217.0, 242.0, 255.0],
        [18.0, 60.0, 134.0],
    ],
];

const RIDGE_ROWS: &[(f32, f32, f64, f64, f32)] = &[
    (292.0, 150.0, 0.011, 3.0, 0.20),
    (342.0, 140.0, 0.0125, 41.0, 0.42),
    (396.0, 128.0, 0.0105, 87.0, 0.63),
    (462.0, 112.0, 0.0095, 133.0, 0.83),
    (540.0, 96.0, 0.008, 211.0, 0.97),
];

const RIDGE_SAMPLES: usize = 60;

#[derive(Clone, Copy)]
struct StarSpec {
    x_frac: f32,
    y_base: f32,
    size: f32,
    brightness: f32,
}

fn cached_star_specs() -> &'static [StarSpec; 120] {
    static STARS: OnceLock<[StarSpec; 120]> = OnceLock::new();
    STARS.get_or_init(|| {
        std::array::from_fn(|i| {
            let fi = i as f64;
            let y_base = hash01(fi + 9.0) as f32 * 340.0;
            let size = if hash01(fi + 200.0) > 0.93 { 1.9 } else { 1.05 };
            let brightness = (0.2 + 0.7 * hash01(fi + 50.0) as f32) * (1.0 - y_base / 400.0);
            StarSpec {
                x_frac: hash01(fi) as f32,
                y_base,
                size,
                brightness,
            }
        })
    })
}

fn cached_ridge_heights() -> &'static [[f32; RIDGE_SAMPLES + 1]; 5] {
    static HEIGHTS: OnceLock<[[f32; RIDGE_SAMPLES + 1]; 5]> = OnceLock::new();
    HEIGHTS.get_or_init(|| {
        std::array::from_fn(|depth| {
            let (_, _, rate, seed, _) = RIDGE_ROWS[depth];
            std::array::from_fn(|i| {
                let fx = (i as f32 / RIDGE_SAMPLES as f32) * SETUP_WINDOW_WIDTH;
                ridge_noise(fx as f64 * rate, seed) as f32
            })
        })
    })
}

/// Paints the altitude-driven sky gradient, twinkling stars, horizon glow,
/// 5 mountain ridges, and daylight cloud cover ported from `opensky/app/sky.js`.
pub fn paint_sky_backdrop(
    painter: &Painter,
    rect: Rect,
    up: f32,
    time_s: f64,
    reduced_motion: bool,
    bright_scrim_off: bool,
) {
    let up = up.clamp(0.0, 1.0);
    let t_s = if reduced_motion {
        REDUCED_MOTION_SKY_TIME_S
    } else {
        time_s
    };
    let half = if up < 0.5 { 0 } else { 1 };
    let local_t = (up - half as f32 * 0.5) / 0.5;
    let top = mix_rgb(
        SKY_LIGHT_STOPS[half][0],
        SKY_LIGHT_STOPS[half + 1][0],
        local_t,
    );
    let mid = mix_rgb(
        SKY_LIGHT_STOPS[half][1],
        SKY_LIGHT_STOPS[half + 1][1],
        local_t,
    );
    let horizon = mix_rgb(
        SKY_LIGHT_STOPS[half][2],
        SKY_LIGHT_STOPS[half + 1][2],
        local_t,
    );
    let ink = mix_rgb(
        SKY_LIGHT_STOPS[half][3],
        SKY_LIGHT_STOPS[half + 1][3],
        local_t,
    );

    let sx = rect.width() / SETUP_WINDOW_WIDTH;
    let sy = rect.height() / SETUP_WINDOW_HEIGHT;
    let mid_y = rect.top() + rect.height() * 0.44;
    let hor_y = rect.top() + rect.height() * 0.79;

    // 3-stop sky gradient via vertex-colored mesh.
    let mut mesh = Mesh::default();
    mesh.vertices.reserve(8);
    mesh.indices.reserve(18);
    let c_top = rgb_color(top, 1.0);
    let c_mid = rgb_color(mid, 1.0);
    let c_hor = rgb_color(horizon, 1.0);
    let ys = [
        (rect.top(), c_top),
        (mid_y, c_mid),
        (hor_y, c_hor),
        (rect.bottom(), c_hor),
    ];
    for (i, &(y, col)) in ys.iter().enumerate() {
        mesh.colored_vertex(Pos2::new(rect.left(), y), col);
        mesh.colored_vertex(Pos2::new(rect.right(), y), col);
        if i > 0 {
            let base = (i * 2) as u32;
            mesh.add_triangle(base - 2, base - 1, base);
            mesh.add_triangle(base - 1, base + 1, base);
        }
    }
    painter.add(Shape::mesh(mesh));

    // Twinkling stars fading out between altitudes 0.1 and 0.5.
    let stars = 1.0 - smoothstep(0.1, 0.5, up);
    if stars > 0.0 {
        for (i, star) in cached_star_specs().iter().enumerate() {
            let twinkle = 0.75 + 0.25 * (t_s / 0.9 + i as f64).sin() as f32;
            let alpha = stars * star.brightness * twinkle;
            let px = rect.left() + star.x_frac * rect.width();
            let py = rect.top() + (star.y_base + up * 90.0) * sy;
            painter.rect_filled(
                Rect::from_min_size(Pos2::new(px, py), Vec2::new(star.size * sx, star.size * sy)),
                CornerRadius::ZERO,
                Color32::from_rgba_unmultiplied(
                    225,
                    240,
                    255,
                    (alpha.clamp(0.0, 1.0) * 255.0) as u8,
                ),
            );
        }
    }

    // Soft horizon glow discs.
    let glow_center = Pos2::new(
        rect.left() + 540.0 * sx,
        rect.top() + (330.0 - up * 60.0) * sy,
    );
    let glow_rgb = mix_rgb(horizon, [255.0, 255.0, 255.0], 0.5);
    for (frac, alpha) in [(1.0_f32, 0.08_f32), (0.65, 0.14), (0.35, 0.22)] {
        painter.circle_filled(
            glow_center,
            320.0 * frac * sx.min(sy),
            rgb_color(glow_rgb, alpha),
        );
    }

    // 5 layered mountain silhouettes.
    let fall = smoothstep(0.68, 1.0, up);
    let base_col = mix_rgb(horizon, mid, 0.35);
    let ridge_heights = cached_ridge_heights();
    for (depth, &(row_y, tall, _rate, _seed, mix_t)) in RIDGE_ROWS.iter().enumerate() {
        let y_row = row_y + up * 26.0 * depth as f32 + fall * (120.0 + depth as f32 * 95.0);
        let col = mix_rgb(base_col, ink, mix_t);
        let ridge_col = rgb_color(col, 1.0);
        let edge_col = rgb_color(
            mix_rgb(col, [255.0, 255.0, 255.0], 0.5),
            0.34 - depth as f32 * 0.06,
        );

        let mut pts = Vec::with_capacity(RIDGE_SAMPLES + 1);
        for (i, &h) in ridge_heights[depth].iter().enumerate() {
            let fx = (i as f32 / RIDGE_SAMPLES as f32) * SETUP_WINDOW_WIDTH;
            let py = rect.top() + (y_row - (h - 0.42) * tall * 1.5) * sy;
            pts.push(Pos2::new(rect.left() + fx * sx, py));
        }

        // Fill ridge quads down to the bottom edge.
        let mut ridge_mesh = Mesh::default();
        ridge_mesh.vertices.reserve(RIDGE_SAMPLES * 4);
        ridge_mesh.indices.reserve(RIDGE_SAMPLES * 6);
        let bottom_col = if depth < 4 {
            rgb_color(mix_rgb(col, horizon, 0.42 - depth as f32 * 0.08), 1.0)
        } else {
            ridge_col
        };
        for i in 0..RIDGE_SAMPLES {
            let p0 = pts[i];
            let p1 = pts[i + 1];
            let base = ridge_mesh.vertices.len() as u32;
            ridge_mesh.colored_vertex(p0, ridge_col);
            ridge_mesh.colored_vertex(p1, ridge_col);
            ridge_mesh.colored_vertex(Pos2::new(p1.x, rect.bottom()), bottom_col);
            ridge_mesh.colored_vertex(Pos2::new(p0.x, rect.bottom()), bottom_col);
            ridge_mesh.add_triangle(base, base + 1, base + 2);
            ridge_mesh.add_triangle(base, base + 2, base + 3);
        }
        painter.add(Shape::mesh(ridge_mesh));
        painter.add(Shape::line(pts, Stroke::new(1.0, edge_col)));
    }

    // Daylight cloud cover emerging near `ready`.
    let cover = smoothstep(0.66, 0.98, up);
    if cover > 0.0 {
        for r in 0..5 {
            for i in 0..6 {
                let scale = (0.9 + r as f32 * 0.32) * 0.65;
                let drift = ((i * 190 + r * 83) as f64 + t_s * (2.0 + r as f64 * 2.2)) % 1140.0;
                let cx = rect.left() + (drift as f32 - 330.0 + 180.0 * scale) * sx;
                let cy = rect.top() + (350.0 + r as f32 * 56.0 + (1.0 - cover) * 240.0) * sy;
                painter.circle_filled(
                    Pos2::new(cx, cy),
                    110.0 * scale * sx.min(sy),
                    Color32::from_rgba_unmultiplied(245, 250, 255, (cover * 0.42 * 255.0) as u8),
                );
            }
        }
        let mut haze = Mesh::default();
        let top_h = Color32::from_rgba_unmultiplied(236, 247, 255, 0);
        let bot_h = Color32::from_rgba_unmultiplied(236, 247, 255, (0.96 * cover * 255.0) as u8);
        let y0 = rect.top() + 400.0 * sy;
        haze.colored_vertex(Pos2::new(rect.left(), y0), top_h);
        haze.colored_vertex(Pos2::new(rect.right(), y0), top_h);
        haze.colored_vertex(Pos2::new(rect.right(), rect.bottom()), bot_h);
        haze.colored_vertex(Pos2::new(rect.left(), rect.bottom()), bot_h);
        haze.add_triangle(0, 1, 2);
        haze.add_triangle(0, 2, 3);
        painter.add(Shape::mesh(haze));
    }

    // Bottom readability scrim (hidden on `ready`).
    if !bright_scrim_off {
        let mut scrim = Mesh::default();
        let y0 = rect.top() + rect.height() * 0.45;
        let y1 = rect.top() + rect.height() * 0.88;
        let clear = Color32::from_rgba_unmultiplied(0x10, 0x1C, 0x3A, 0);
        let dark = Color32::from_rgba_unmultiplied(0x10, 0x1C, 0x3A, 198);
        scrim.colored_vertex(Pos2::new(rect.left(), y0), clear);
        scrim.colored_vertex(Pos2::new(rect.right(), y0), clear);
        scrim.colored_vertex(Pos2::new(rect.right(), y1), dark);
        scrim.colored_vertex(Pos2::new(rect.left(), y1), dark);
        scrim.colored_vertex(Pos2::new(rect.right(), rect.bottom()), dark);
        scrim.colored_vertex(Pos2::new(rect.left(), rect.bottom()), dark);
        scrim.add_triangle(0, 1, 2);
        scrim.add_triangle(0, 2, 3);
        scrim.add_triangle(3, 2, 4);
        scrim.add_triangle(3, 4, 5);
        painter.add(Shape::mesh(scrim));
    }
}

/// Paints the dual-layer mountain-ridge microphone waveform (`drawWave()` in `wave.js`).
pub fn paint_voice_wave(
    painter: &Painter,
    rect: Rect,
    level: f32,
    time_s: f64,
    reduced_motion: bool,
    ice: Color32,
    text: Color32,
) {
    let w = rect.width();
    let h = rect.height();
    if w <= 1.0 || h <= 1.0 {
        return;
    }
    let t = if reduced_motion { 0.0 } else { time_s };
    let base = rect.bottom() - 1.5;
    let steps = (w / 2.0).ceil().max(8.0) as usize;
    let layers = [(ice, 0.35_f32, 1.7_f64, 1.12_f32), (text, 0.95, 1.0, 0.85)];

    for (color, alpha, pace, stretch) in layers {
        let fill = Color32::from_rgba_unmultiplied(
            color.r(),
            color.g(),
            color.b(),
            (alpha * 255.0).round() as u8,
        );
        let mut mesh = Mesh::default();
        mesh.vertices.reserve((steps + 1) * 2);
        mesh.indices.reserve(steps * 6);
        for i in 0..=steps {
            let x_frac = i as f32 / steps as f32;
            let px = rect.left() + x_frac * w;
            let edge = (std::f32::consts::PI * x_frac).sin();
            let peak = ridge_noise(x_frac as f64 * 4.5 + t / (0.9 * pace), 5.0 + pace * 9.0) as f32;
            let py = (base - edge * (2.0 + peak * (4.0 + level * 19.0) * (h / 26.0)) * stretch)
                .clamp(rect.top(), base);
            let idx = mesh.vertices.len() as u32;
            mesh.colored_vertex(Pos2::new(px, py), fill);
            mesh.colored_vertex(Pos2::new(px, base), fill);
            if i > 0 {
                mesh.add_triangle(idx - 2, idx - 1, idx);
                mesh.add_triangle(idx - 1, idx + 1, idx);
            }
        }
        painter.add(Shape::mesh(mesh));
    }
}

/// Paints one of the 6 static mini illustrations from `opensky/app/examples.js`.
pub fn paint_example_illustration(painter: &Painter, rect: Rect, art: ExampleArtId) {
    let sx = rect.width() / 118.0;
    let sy = rect.height() / 72.0;
    let r = |x: f32, y: f32, w: f32, h: f32| {
        Rect::from_min_size(
            Pos2::new(rect.left() + x * sx, rect.top() + y * sy),
            Vec2::new(w * sx, h * sy),
        )
    };
    let bx = |x: f32, y: f32, w: f32, h: f32, c: Color32| {
        painter.rect_filled(
            r(x, y, w, h),
            CornerRadius::same((4.0 * sx.min(sy)).round() as u8),
            c,
        );
    };
    let white = Color32::WHITE;
    match art {
        ExampleArtId::DarkMode => {
            painter.rect_filled(
                rect,
                CornerRadius::same(8),
                Color32::from_rgb(0x8C, 0xC8, 0xFA),
            );
            painter.rect_filled(
                r(59.0, 0.0, 59.0, 72.0),
                CornerRadius::ZERO,
                Color32::from_rgb(0x0B, 0x1C, 0x44),
            );
            bx(22.0, 16.0, 37.0, 40.0, white);
            bx(59.0, 16.0, 37.0, 40.0, Color32::from_rgb(0x25, 0x30, 0x4A));
            bx(30.0, 25.0, 22.0, 4.0, Color32::from_rgb(0xB9, 0xC9, 0xDE));
            bx(30.0, 34.0, 16.0, 4.0, Color32::from_rgb(0xD5, 0xDF, 0xEC));
            bx(66.0, 25.0, 22.0, 4.0, Color32::from_rgb(0x5D, 0x6D, 0x8E));
            bx(66.0, 34.0, 16.0, 4.0, Color32::from_rgb(0x46, 0x54, 0x6F));
        }
        ExampleArtId::Captions => {
            painter.rect_filled(
                rect,
                CornerRadius::same(8),
                Color32::from_rgb(0xDC, 0xEB, 0xFB),
            );
            bx(14.0, 12.0, 90.0, 48.0, white);
            bx(22.0, 22.0, 40.0, 4.0, Color32::from_rgb(0xB9, 0xC9, 0xDE));
            bx(22.0, 33.0, 52.0, 4.0, Color32::from_rgb(0xD5, 0xDF, 0xEC));
            bx(22.0, 44.0, 34.0, 4.0, Color32::from_rgb(0xD5, 0xDF, 0xEC));
            bx(80.0, 28.0, 16.0, 10.0, Color32::from_rgb(0x9F, 0xB2, 0xCD));
            painter.rect_stroke(
                r(74.0, 22.0, 28.0, 22.0),
                CornerRadius::same(9),
                Stroke::new(3.0 * sx.min(sy), Color32::from_rgb(0x26, 0x8B, 0xFF)),
                StrokeKind::Middle,
            );
        }
        ExampleArtId::OverBudget => {
            painter.rect_filled(
                rect,
                CornerRadius::same(8),
                Color32::from_rgb(0xE8, 0xF1, 0xFB),
            );
            for (i, &h) in [18.0_f32, 20.0, 17.0, 22.0, 24.0, 46.0].iter().enumerate() {
                let col = if i > 4 {
                    Color32::from_rgb(0x1F, 0x6F, 0xE5)
                } else {
                    Color32::from_rgb(0xA9, 0xC9, 0xEE)
                };
                bx(17.0 + i as f32 * 15.0, 60.0 - h, 10.0, h, col);
            }
        }
        ExampleArtId::ScreenshotsFolder => {
            painter.rect_filled(
                rect,
                CornerRadius::same(8),
                Color32::from_rgb(0x2F, 0x7B, 0xD8),
            );
            for (x, y) in [(16.0, 10.0), (24.0, 17.0), (32.0, 24.0)] {
                painter.rect(
                    r(x, y, 36.0, 26.0),
                    CornerRadius::same(3),
                    Color32::from_rgb(0x9F, 0xD2, 0xFB),
                    Stroke::new(2.0 * sx.min(sy), white),
                    StrokeKind::Inside,
                );
            }
            bx(72.0, 26.0, 40.0, 32.0, Color32::from_rgb(0xBF, 0xE4, 0xFF));
            bx(72.0, 22.0, 18.0, 8.0, Color32::from_rgb(0xBF, 0xE4, 0xFF));
        }
        ExampleArtId::FillForm => {
            painter.rect_filled(
                rect,
                CornerRadius::same(8),
                Color32::from_rgb(0xDC, 0xEB, 0xFB),
            );
            bx(12.0, 12.0, 38.0, 48.0, white);
            bx(18.0, 20.0, 20.0, 4.0, Color32::from_rgb(0x1F, 0x6F, 0xE5));
            bx(18.0, 30.0, 26.0, 4.0, Color32::from_rgb(0xC4, 0xD2, 0xE4));
            bx(18.0, 40.0, 18.0, 4.0, Color32::from_rgb(0xC4, 0xD2, 0xE4));
            bx(62.0, 12.0, 44.0, 48.0, white);
            for (i, y) in [20.0_f32, 33.0, 46.0].iter().enumerate() {
                let fill = if i < 2 {
                    Color32::from_rgb(0xCF, 0xE3, 0xFB)
                } else {
                    Color32::TRANSPARENT
                };
                painter.rect(
                    r(68.0, *y, 32.0, 8.0),
                    CornerRadius::same(3),
                    fill,
                    Stroke::new(1.5 * sx.min(sy), Color32::from_rgb(0x7F, 0xB2, 0xEE)),
                    StrokeKind::Inside,
                );
            }
        }
        ExampleArtId::ErrorHelp => {
            painter.rect_filled(
                rect,
                CornerRadius::same(8),
                Color32::from_rgb(0xC9, 0xD8, 0xEA),
            );
            bx(24.0, 14.0, 70.0, 44.0, white);
            painter.circle_filled(
                Pos2::new(rect.left() + 38.0 * sx, rect.top() + 29.0 * sy),
                6.0 * sx.min(sy),
                Color32::from_rgb(0xF0, 0x56, 0x4F),
            );
            bx(50.0, 25.0, 34.0, 4.0, Color32::from_rgb(0x8F, 0xA3, 0xBF));
            bx(50.0, 34.0, 24.0, 4.0, Color32::from_rgb(0xC4, 0xD2, 0xE4));
            bx(64.0, 44.0, 22.0, 8.0, Color32::from_rgb(0x1F, 0x6F, 0xE5));
        }
    }
}

fn paint_status_dot(
    painter: &Painter,
    center: Pos2,
    radius: f32,
    kind: StatusKind,
    p: &OsSetupPalette,
) {
    match kind {
        StatusKind::Idle => {
            painter.circle_stroke(center, radius * 0.72, Stroke::new(1.6, p.text_3));
        }
        StatusKind::Go => {
            painter.circle_stroke(center, radius * 0.72, Stroke::new(2.0, p.ice));
            painter.circle_filled(center, radius * 0.3, p.ice);
        }
        StatusKind::Ok => {
            painter.circle_filled(center, radius * 0.78, p.ok);
            let pts = vec![
                Pos2::new(center.x - radius * 0.34, center.y + radius * 0.02),
                Pos2::new(center.x - radius * 0.08, center.y + radius * 0.28),
                Pos2::new(center.x + radius * 0.36, center.y - radius * 0.26),
            ];
            painter.add(Shape::line(pts, Stroke::new(1.9, p.on_light)));
        }
        StatusKind::No => {
            painter.circle_filled(center, radius * 0.78, p.stop);
            let d = radius * 0.28;
            painter.line_segment(
                [
                    Pos2::new(center.x - d, center.y - d),
                    Pos2::new(center.x + d, center.y + d),
                ],
                Stroke::new(1.9, p.on_light),
            );
            painter.line_segment(
                [
                    Pos2::new(center.x + d, center.y - d),
                    Pos2::new(center.x - d, center.y + d),
                ],
                Stroke::new(1.9, p.on_light),
            );
        }
    }
}

fn paint_mic_glyph(painter: &Painter, center: Pos2, scale: f32, color: Color32, crossed: bool) {
    let cap = Rect::from_center_size(
        Pos2::new(center.x, center.y - 6.0 * scale),
        Vec2::new(16.0 * scale, 26.0 * scale),
    );
    painter.rect_filled(cap, CornerRadius::same((8.0 * scale).round() as u8), color);
    painter.add(Shape::line(
        vec![
            Pos2::new(center.x - 14.0 * scale, center.y - 4.0 * scale),
            Pos2::new(center.x - 14.0 * scale, center.y + 8.0 * scale),
            Pos2::new(center.x, center.y + 16.0 * scale),
            Pos2::new(center.x + 14.0 * scale, center.y + 8.0 * scale),
            Pos2::new(center.x + 14.0 * scale, center.y - 4.0 * scale),
        ],
        Stroke::new(3.0 * scale, color),
    ));
    painter.line_segment(
        [
            Pos2::new(center.x, center.y + 16.0 * scale),
            Pos2::new(center.x, center.y + 24.0 * scale),
        ],
        Stroke::new(3.0 * scale, color),
    );
    if crossed {
        painter.line_segment(
            [
                Pos2::new(center.x - 22.0 * scale, center.y - 22.0 * scale),
                Pos2::new(center.x + 22.0 * scale, center.y + 22.0 * scale),
            ],
            Stroke::new(5.0 * scale, color),
        );
    }
}

// ============================================================================
// Pure-Rust `egui` Rendering: Setup Wizard, Helper Window & Coach Panel
// ============================================================================

fn primary_btn(ui: &mut Ui, label: &str, p: &OsSetupPalette, r: u8, enabled: bool) -> Response {
    ui.add_enabled(
        enabled,
        egui::Button::new(RichText::new(label).size(15.0).color(p.text))
            .fill(if enabled { p.accent } else { p.off })
            .stroke(Stroke::NONE)
            .corner_radius(CornerRadius::same(r))
            .min_size(Vec2::new(112.0, 42.0)),
    )
}

fn secondary_btn(ui: &mut Ui, label: &str, p: &OsSetupPalette, r: u8) -> Response {
    ui.add(
        egui::Button::new(RichText::new(label).size(14.0).color(p.text))
            .fill(p.fill)
            .stroke(Stroke::new(1.0, p.line))
            .corner_radius(CornerRadius::same(r))
            .min_size(Vec2::new(84.0, 36.0)),
    )
}

fn link_btn(ui: &mut Ui, label: &str, p: &OsSetupPalette, bright: bool) -> Response {
    let color = if bright { p.on_light_2 } else { p.text_2 };
    ui.add(
        egui::Button::new(RichText::new(label).size(14.0).color(color))
            .fill(Color32::TRANSPARENT)
            .stroke(Stroke::NONE)
            .frame(false),
    )
}

fn back_btn(ui: &mut Ui, p: &OsSetupPalette, radii: OsSetupRadii, bright: bool) -> Response {
    let fill = if bright {
        Color32::from_rgba_unmultiplied(0x0A, 0x23, 0x50, 30)
    } else {
        p.fill
    };
    let fg = if bright { p.on_light } else { p.text };
    let r = if radii.pill == 255 { 19 } else { radii.pill };
    ui.add(
        egui::Button::new(RichText::new("←").size(16.0).color(fg))
            .fill(fill)
            .stroke(Stroke::NONE)
            .corner_radius(CornerRadius::same(r))
            .min_size(Vec2::new(38.0, 38.0)),
    )
}

fn paint_rail(
    painter: &Painter,
    origin: Pos2,
    step: SetupStep,
    platform: SetupPlatform,
    p: &OsSetupPalette,
) {
    let last = setup_path_slice(platform).len().saturating_sub(1);
    let now = rail_progress(step, platform);
    let total = last * RAIL_TICKS_PER_STEP;
    for i in 0..=total {
        let part = if total == 0 {
            0.0
        } else {
            i as f32 / total as f32
        };
        let top_px = (1.0 - part) * RAIL_HEIGHT_PX;
        let tall = i % RAIL_TICKS_PER_STEP == 0;
        let done = part <= now + f32::EPSILON;
        let w = if tall { 13.0 } else { 7.0 };
        let alpha: f32 = if done {
            1.0
        } else if tall {
            0.6
        } else {
            0.3
        };
        let col = Color32::from_rgba_unmultiplied(
            p.primary.r(),
            p.primary.g(),
            p.primary.b(),
            (alpha * 255.0).round() as u8,
        );
        painter.rect_filled(
            Rect::from_min_size(Pos2::new(origin.x, origin.y + top_px), Vec2::new(w, 1.5)),
            CornerRadius::ZERO,
            col,
        );
    }
    let needle_y = origin.y + needle_top_px(now);
    painter.rect_filled(
        Rect::from_min_size(Pos2::new(origin.x, needle_y), Vec2::new(20.0, 2.5)),
        CornerRadius::ZERO,
        p.primary,
    );
}

fn paint_copy(ui: &mut Ui, rect: Rect, title: &str, sub: &str, bright: bool, p: &OsSetupPalette) {
    let title_col = if bright { p.on_light } else { p.text };
    let sub_col = if bright { p.on_light_2 } else { p.text_2 };
    ui.scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| {
        ui.label(
            RichText::new(title)
                .font(FontId::proportional(32.0))
                .strong()
                .color(title_col),
        );
        ui.add_space(6.0);
        ui.label(RichText::new(sub).size(15.5).color(sub_col));
    });
}

fn status_line(
    ui: &mut Ui,
    kind: StatusKind,
    title: &str,
    detail: &str,
    right: &str,
    p: &OsSetupPalette,
) {
    ui.horizontal(|ui| {
        let (dot_rect, _) = ui.allocate_exact_size(Vec2::new(26.0, 26.0), Sense::hover());
        paint_status_dot(ui.painter(), dot_rect.center(), 11.0, kind, p);
        ui.vertical(|ui| {
            ui.label(RichText::new(title).size(15.0).strong().color(p.text));
            if !detail.is_empty() {
                ui.label(RichText::new(detail).size(12.5).color(p.text_2));
            }
        });
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if !right.is_empty() {
                ui.label(RichText::new(right).size(13.5).color(p.text_2));
            }
        });
    });
}

fn card_frame(p: &OsSetupPalette, radii: OsSetupRadii) -> egui::Frame {
    egui::Frame::new()
        .fill(Color32::from_rgba_unmultiplied(
            p.surface_solid.r(),
            p.surface_solid.g(),
            p.surface_solid.b(),
            204,
        ))
        .stroke(Stroke::new(1.0, p.line))
        .corner_radius(CornerRadius::same(radii.sheet))
        .inner_margin(Margin::symmetric(20, 14))
}

/// Renders the main `720 x 596` Opensky setup wizard and returns any emitted actions.
pub fn show_setup_window(ui: &mut Ui, state: &mut OsSetupState) -> Vec<OsSetupAction> {
    let mut actions = Vec::new();
    let p = state.palette;
    let radii = state.radii();
    let bright = state.step.is_bright();

    let (win_rect, _) = ui.allocate_exact_size(
        Vec2::new(
            ui.available_width().clamp(320.0, SETUP_WINDOW_WIDTH),
            ui.available_height().clamp(320.0, SETUP_WINDOW_HEIGHT),
        ),
        Sense::hover(),
    );

    let painter = ui.painter_at(win_rect);
    paint_sky_backdrop(
        &painter,
        win_rect,
        state.sky_height,
        state.clock_s,
        state.reduced_motion,
        bright,
    );
    painter.rect_stroke(
        win_rect,
        CornerRadius::same(radii.window),
        Stroke::new(1.0, p.line),
        StrokeKind::Inside,
    );

    // Close button (top-left circle on macOS, top-right flat on Windows/Linux).
    let close_rect = if state.prefs.platform.is_mac() {
        Rect::from_min_size(
            Pos2::new(win_rect.left() + 15.0, win_rect.top() + 15.0),
            Vec2::new(24.0, 24.0),
        )
    } else {
        Rect::from_min_size(
            Pos2::new(win_rect.right() - 46.0, win_rect.top()),
            Vec2::new(46.0, 34.0),
        )
    };
    let close_resp = ui.interact(close_rect, Id::new("os_setup_close"), Sense::click());
    painter.rect_filled(
        close_rect,
        CornerRadius::same(if state.prefs.platform.is_mac() {
            12
        } else {
            radii.small
        }),
        if close_resp.hovered() {
            p.fill_hover
        } else if state.prefs.platform.is_mac() {
            p.fill
        } else {
            Color32::TRANSPARENT
        },
    );
    painter.text(
        close_rect.center(),
        Align2::CENTER_CENTER,
        "×",
        FontId::proportional(16.0),
        p.text,
    );
    if close_resp.clicked() {
        actions.push(OsSetupAction::Close);
    }

    // Vertical altimeter rail.
    paint_rail(
        &painter,
        Pos2::new(win_rect.left() + 20.0, win_rect.top() + 112.0),
        state.step,
        state.prefs.platform,
        &p,
    );

    // Layout zones matching `setup.css`.
    let stage_rect = Rect::from_min_max(
        Pos2::new(win_rect.left() + 72.0, win_rect.top() + 50.0),
        Pos2::new(win_rect.right() - 40.0, win_rect.top() + 382.0),
    );
    let copy_bottom_rect = Rect::from_min_max(
        Pos2::new(win_rect.left() + 72.0, win_rect.bottom() - 196.0),
        Pos2::new(win_rect.right() - 40.0, win_rect.bottom() - 88.0),
    );
    let copy_top_rect = Rect::from_min_max(
        Pos2::new(win_rect.left() + 72.0, win_rect.top() + 52.0),
        Pos2::new(win_rect.right() - 40.0, win_rect.top() + 160.0),
    );
    let card_rect = Rect::from_min_max(
        Pos2::new(win_rect.left() + 72.0, win_rect.top() + 172.0),
        Pos2::new(win_rect.right() - 40.0, win_rect.bottom() - 86.0),
    );
    let foot_rect = Rect::from_min_max(
        Pos2::new(win_rect.left() + 20.0, win_rect.bottom() - 66.0),
        Pos2::new(win_rect.right() - 28.0, win_rect.bottom() - 18.0),
    );

    let mut foot_link: Option<(&str, bool)> = None;
    let mut foot_primary: Option<(&str, bool)> = None;
    let mut foot_secondary_only: Option<&str> = None;
    let mut clicked_link = false;
    let mut clicked_primary = false;

    match state.step {
        SetupStep::Welcome => {
            let bar_rect = Rect::from_center_size(stage_rect.center(), Vec2::new(372.0, 46.0));
            painter.rect(
                bar_rect,
                CornerRadius::same(radii.sheet),
                Color32::from_rgba_unmultiplied(0x1A, 0x2A, 0x4D, 235),
                Stroke::new(1.0, p.line),
                StrokeKind::Inside,
            );
            painter.rect_filled(
                Rect::from_min_size(
                    Pos2::new(bar_rect.left() + 9.0, bar_rect.top() + 8.0),
                    Vec2::new(30.0, 30.0),
                ),
                CornerRadius::same(radii.small),
                p.accent,
            );
            let txt = state.demo.display_text(state.reduced_motion);
            painter.text(
                Pos2::new(bar_rect.left() + 48.0, bar_rect.center().y),
                Align2::LEFT_CENTER,
                txt,
                FontId::proportional(14.5),
                p.text,
            );
            if state.demo.phase == WelcomeDemoPhase::Talk {
                let wave_rect = Rect::from_min_size(
                    Pos2::new(bar_rect.right() - 78.0, bar_rect.top() + 10.0),
                    Vec2::new(64.0, 26.0),
                );
                paint_voice_wave(
                    &painter,
                    wave_rect,
                    state.wave_level,
                    state.clock_s,
                    state.reduced_motion,
                    p.ice,
                    p.text,
                );
            } else {
                let kind = if state.demo.phase == WelcomeDemoPhase::Done {
                    StatusKind::Ok
                } else {
                    StatusKind::Go
                };
                paint_status_dot(
                    &painter,
                    Pos2::new(bar_rect.right() - 22.0, bar_rect.center().y),
                    9.0,
                    kind,
                    &p,
                );
            }
            let title = "Your computer, by voice";
            let sub =
                "Say what you want, or type it. Opensky sees your screen and does the clicking.";
            state.announce_copy(title, sub);
            paint_copy(ui, copy_bottom_rect, title, sub, false, &p);
            foot_primary = Some(("Set up Opensky", true));
        }

        SetupStep::Mic => {
            if state.prefs.platform.is_linux()
                && !state.prefs.packaged_voice
                && state.linux_voice != LinuxVoiceCheckState::Available
            {
                painter.circle_filled(stage_rect.center(), 56.0, p.off);
                paint_mic_glyph(&painter, stage_rect.center(), 1.0, p.text, true);
                let title = "Voice needs one more step";
                let sub = "The built-in voice isn’t in the Linux app yet. You can add it with a short guide, or type for now.";
                state.announce_copy(title, sub);
                paint_copy(ui, copy_bottom_rect, title, sub, false, &p);
                foot_link = Some(("Open the guide", false));
                let checking = state.linux_voice == LinuxVoiceCheckState::Checking;
                foot_primary = Some((
                    if checking {
                        "Checking…"
                    } else {
                        "Type for now"
                    },
                    !checking,
                ));
            } else {
                let linux_retry = state.prefs.platform.is_linux() && state.trouble == "mic";
                let off = (state.trouble == "mic" && !linux_retry)
                    || (state.prefs.platform.is_mac()
                        && matches!(
                            state.prefs.permissions.mic,
                            PermissionStatus::Settings | PermissionStatus::Restricted
                        ));
                let mic_rect = Rect::from_center_size(stage_rect.center(), Vec2::splat(112.0));
                let mic_resp = ui.interact(mic_rect, Id::new("os_setup_mic_btn"), Sense::click());
                painter.circle_filled(mic_rect.center(), 56.0, if off { p.off } else { p.sky });
                paint_mic_glyph(&painter, mic_rect.center(), 1.0, p.text, off);
                if mic_resp.clicked() {
                    if !state.prefs.voice {
                        state.prefs.voice = true;
                        actions.push(OsSetupAction::SetVoice(true));
                    }
                    actions.push(if off {
                        OsSetupAction::OpenMicSettings
                    } else {
                        OsSetupAction::AskMicPermission
                    });
                }
                let (title, sub) = if linux_retry {
                    (
                        "The microphone is off",
                        "Voice couldn’t start. You can skip this and type, then try again later.",
                    )
                } else if off {
                    (
                        "The microphone is off",
                        if state.prefs.platform.is_mac() {
                            "Wrong button? Easy to fix. macOS only asks once, so the switch is now in System Settings. Opensky takes you straight to it."
                        } else {
                            "Windows keeps the switch in Settings. Opensky takes you straight to it."
                        },
                    )
                } else {
                    (
                        "Let Opensky hear you",
                        if state.prefs.platform.is_mac() {
                            "Press the button, then choose Allow when your Mac asks. Your speech turns into text right on this Mac."
                        } else {
                            "Press the button and start talking. Your speech turns into text right on this computer."
                        },
                    )
                };
                state.announce_copy(title, sub);
                paint_copy(ui, copy_bottom_rect, title, sub, false, &p);
                foot_link = Some((
                    if off {
                        "Type instead"
                    } else {
                        "Continue without voice"
                    },
                    false,
                ));
                foot_primary = Some((
                    if linux_retry {
                        "Try again"
                    } else if off {
                        "Open Microphone Settings"
                    } else {
                        "Turn on microphone"
                    },
                    true,
                ));
            }
        }

        SetupStep::Voice => {
            let paper = Rect::from_min_max(
                Pos2::new(stage_rect.left(), stage_rect.top()),
                Pos2::new(stage_rect.right(), stage_rect.bottom() - 8.0),
            );
            painter.rect_filled(paper, CornerRadius::same(radii.tile), p.primary);
            painter.text(
                Pos2::new(paper.left() + 20.0, paper.top() + 24.0),
                Align2::LEFT_CENTER,
                "Things you can say",
                FontId::proportional(16.0),
                p.on_light,
            );
            let roll_clip =
                Rect::from_min_max(Pos2::new(paper.left(), paper.top() + 44.0), paper.max);
            let roll_painter = ui.painter_at(roll_clip);
            for (i, card) in EXAMPLES.iter().enumerate() {
                let y = roll_clip.top() + 10.0 + i as f32 * 92.0 - state.voice.roll_offset_px;
                let art_rect = Rect::from_min_size(
                    Pos2::new(roll_clip.left() + 20.0, y),
                    Vec2::new(118.0, 72.0),
                );
                if art_rect.bottom() < roll_clip.top() || art_rect.top() > roll_clip.bottom() {
                    continue;
                }
                paint_example_illustration(&roll_painter, art_rect, card.art);
                roll_painter.text(
                    Pos2::new(art_rect.right() + 18.0, y + 26.0),
                    Align2::LEFT_CENTER,
                    card.title,
                    FontId::proportional(15.5),
                    p.on_light,
                );
                roll_painter.text(
                    Pos2::new(art_rect.right() + 18.0, y + 48.0),
                    Align2::LEFT_CENTER,
                    card.text,
                    FontId::proportional(13.0),
                    p.on_light_2,
                );
            }
            let phrase = say_quoted(scroll_phrase(&state.prefs));
            let (title, sub) = if state.voice.scroll_matched {
                (
                    "It heard you".to_owned(),
                    fmt_tpl(
                        "That happened on {computer}. The sound was never saved or sent.",
                        &[("computer", state.here())],
                    ),
                )
            } else if let Some(err) = &state.voice.error_message {
                (fmt_tpl("Say {phrase}", &[("phrase", &phrase)]), err.clone())
            } else if let Some(heard) = &state.voice.heard_text {
                (
                    fmt_tpl("Say {phrase}", &[("phrase", &phrase)]),
                    fmt_tpl(
                        "Heard {words}. Now try {phrase}.",
                        &[("words", &say_quoted(heard)), ("phrase", &phrase)],
                    ),
                )
            } else if state.voice.timed_out {
                (
                    fmt_tpl("Say {phrase}", &[("phrase", &phrase)]),
                    "Nothing yet. Check that the right microphone is selected, or skip this."
                        .to_owned(),
                )
            } else {
                (
                    fmt_tpl("Say {phrase}", &[("phrase", &phrase)]),
                    "Go ahead. It’s listening.".to_owned(),
                )
            };
            state.announce_copy(&title, &sub);
            paint_copy(ui, copy_bottom_rect, &title, &sub, false, &p);
            if state.voice.scroll_matched {
                foot_primary = Some(("Continue", true));
            } else {
                foot_link = Some(("Skip", false));
            }
        }

        SetupStep::Ai => {
            let title = "Choose your AI";
            let sub = "It reads your screen and works out the steps. You can switch any time.";
            state.announce_copy(title, sub);
            paint_copy(ui, copy_top_rect, title, sub, false, &p);
            let ways = card_rect;
            let left_w = (ways.width() - 12.0) * 0.528;
            let big = Rect::from_min_size(ways.min, Vec2::new(left_w, ways.height()));
            let big_resp = ui.interact(big, Id::new("os_way_chatgpt"), Sense::click());
            painter.rect_filled(big, CornerRadius::same(radii.card), p.accent);
            painter.text(
                Pos2::new(big.right() - 16.0, big.top() + 26.0),
                Align2::RIGHT_CENTER,
                "Best for most people",
                FontId::proportional(12.5),
                p.text,
            );
            painter.text(
                Pos2::new(big.left() + 22.0, big.bottom() - 62.0),
                Align2::LEFT_CENTER,
                "Use ChatGPT",
                FontId::proportional(24.0),
                p.text,
            );
            painter.text(
                Pos2::new(big.left() + 22.0, big.bottom() - 32.0),
                Align2::LEFT_CENTER,
                "Sign in with the account you have.",
                FontId::proportional(14.0),
                p.text,
            );
            if big_resp.clicked() {
                actions.extend(state.go(SetupStep::Chatgpt, ""));
            }

            let right_x = big.right() + 12.0;
            let right_w = ways.right() - right_x;
            let row_h = (ways.height() - 24.0) / 3.0;
            let others = [
                (
                    SetupStep::Local,
                    fmt_tpl("Keep it on {computer}", &[("computer", state.here())]),
                    "Private and free. One 1.9 GB download.",
                ),
                (
                    SetupStep::Key,
                    "Use an API key".to_owned(),
                    "OpenAI, Google, OpenRouter, Vercel and more.",
                ),
                (
                    SetupStep::Server,
                    "Connect your own server".to_owned(),
                    "On your network or online, if it’s OpenAI compatible.",
                ),
            ];
            for (i, (target, label, desc)) in others.iter().enumerate() {
                let r = Rect::from_min_size(
                    Pos2::new(right_x, ways.top() + i as f32 * (row_h + 12.0)),
                    Vec2::new(right_w, row_h),
                );
                let resp = ui.interact(r, Id::new(("os_way", i)), Sense::click());
                painter.rect(
                    r,
                    CornerRadius::same(radii.card),
                    Color32::from_rgba_unmultiplied(
                        p.surface_solid.r(),
                        p.surface_solid.g(),
                        p.surface_solid.b(),
                        if resp.hovered() { 225 } else { 194 },
                    ),
                    Stroke::new(
                        if resp.hovered() { 1.5 } else { 1.0 },
                        if resp.hovered() { p.ice } else { p.line },
                    ),
                    StrokeKind::Inside,
                );
                painter.text(
                    Pos2::new(r.left() + 18.0, r.center().y - 11.0),
                    Align2::LEFT_CENTER,
                    label,
                    FontId::proportional(16.0),
                    p.text,
                );
                painter.text(
                    Pos2::new(r.left() + 18.0, r.center().y + 13.0),
                    Align2::LEFT_CENTER,
                    *desc,
                    FontId::proportional(12.5),
                    p.text_2,
                );
                if resp.clicked() {
                    actions.extend(state.go(*target, ""));
                }
            }
            if state.prefs.configured {
                let svc = service_name(&state.prefs.provider);
                foot_primary = Some((
                    match svc {
                        "ChatGPT" => "Keep ChatGPT",
                        "OpenAI" => "Keep OpenAI",
                        "Google" => "Keep Google",
                        "OpenRouter" => "Keep OpenRouter",
                        "Vercel" => "Keep Vercel",
                        "DeepSeek" => "Keep DeepSeek",
                        "TrustedRouter" => "Keep TrustedRouter",
                        "Your server" => "Keep Your server",
                        "Ollama" => "Keep Ollama",
                        "On-device AI" => "Keep On-device AI",
                        _ => "Keep AI",
                    },
                    true,
                ));
            } else {
                foot_link = Some(("Decide later", false));
            }
        }

        SetupStep::Chatgpt => {
            if matches!(state.chatgpt.stage, ChatGptStage::Failed(_)) {
                let title = "ChatGPT isn’t connected yet";
                let sub = "Nothing has changed. You can try again or choose another way.";
                state.announce_copy(title, sub);
                paint_copy(ui, copy_top_rect, title, sub, false, &p);
                if let ChatGptStage::Failed(err) = &state.chatgpt.stage {
                    ui.scope_builder(egui::UiBuilder::new().max_rect(card_rect), |ui| {
                        card_frame(&p, radii).show(ui, |ui| {
                            status_line(ui, StatusKind::No, "Sign in", err, "", &p);
                        });
                    });
                }
                foot_link = Some(("Choose another way", false));
                foot_primary = Some(("Try again", true));
            } else {
                let (title, sub) = if state.chatgpt.stage == ChatGptStage::Ready {
                    let m = state
                        .chatgpt
                        .selected_model_id
                        .as_deref()
                        .map(model_name)
                        .unwrap_or("GPT-6.1 Terra");
                    (
                        "ChatGPT is ready".to_owned(),
                        fmt_tpl(
                            "Opensky picked {model}. You can change it in Settings.",
                            &[("model", m)],
                        ),
                    )
                } else {
                    (
                        "Connecting ChatGPT".to_owned(),
                        "Opensky handles each of these for you.".to_owned(),
                    )
                };
                state.announce_copy(&title, &sub);
                paint_copy(ui, copy_top_rect, &title, &sub, false, &p);
                ui.scope_builder(egui::UiBuilder::new().max_rect(card_rect), |ui| {
                    card_frame(&p, radii).show(ui, |ui| {
                        let add_kind = match state.chatgpt.stage {
                            ChatGptStage::AddingConnector => StatusKind::Go,
                            _ => StatusKind::Ok,
                        };
                        let add_right = if let Some(prog) = state.chatgpt.progress {
                            format!("{} of {} MB", format_mb(prog.done), format_mb(prog.total))
                        } else if add_kind == StatusKind::Ok {
                            "Added".to_owned()
                        } else {
                            String::new()
                        };
                        status_line(
                            ui,
                            add_kind,
                            "Add the ChatGPT connector",
                            "A small helper from OpenAI",
                            &add_right,
                            &p,
                        );
                        if let Some(prog) = state.chatgpt.progress {
                            ui.add(egui::ProgressBar::new(prog.fraction()).fill(p.ice));
                        }
                        let sign_kind = match state.chatgpt.stage {
                            ChatGptStage::AddingConnector => StatusKind::Idle,
                            ChatGptStage::WaitingSignIn => StatusKind::Go,
                            _ => StatusKind::Ok,
                        };
                        let sign_right = match state.chatgpt.stage {
                            ChatGptStage::WaitingSignIn => "Waiting for you",
                            ChatGptStage::PickingModel
                            | ChatGptStage::Ready
                            | ChatGptStage::Saving => "Signed in",
                            _ => "",
                        };
                        status_line(
                            ui,
                            sign_kind,
                            "Sign in",
                            "Opens in your browser",
                            sign_right,
                            &p,
                        );
                        let pick_kind = match state.chatgpt.stage {
                            ChatGptStage::PickingModel => StatusKind::Go,
                            ChatGptStage::Ready | ChatGptStage::Saving => StatusKind::Ok,
                            _ => StatusKind::Idle,
                        };
                        let pick_right = state
                            .chatgpt
                            .selected_model_id
                            .as_deref()
                            .map(model_name)
                            .unwrap_or("");
                        status_line(
                            ui,
                            pick_kind,
                            "Pick the best model on your plan",
                            "Needs to see the screen and answer quickly",
                            pick_right,
                            &p,
                        );
                    });
                });
                let label = if state.chatgpt.stage == ChatGptStage::Saving {
                    "Checking…"
                } else {
                    "Use ChatGPT"
                };
                foot_primary = Some((label, state.chatgpt.stage == ChatGptStage::Ready));
            }
        }

        SetupStep::Local => {
            let vm = state.local.view_model(state.here());
            let title = fmt_tpl("Private on {computer}", &[("computer", state.here())]);
            state.announce_copy(&title, &vm.subtitle);
            paint_copy(ui, copy_top_rect, &title, &vm.subtitle, false, &p);
            ui.scope_builder(egui::UiBuilder::new().max_rect(card_rect), |ui| {
                card_frame(&p, radii).show(ui, |ui| {
                    status_line(
                        ui,
                        if vm.memory_ok {
                            StatusKind::Ok
                        } else {
                            StatusKind::No
                        },
                        "Enough memory",
                        &vm.memory_detail,
                        &vm.memory_right,
                        &p,
                    );
                    status_line(
                        ui,
                        if vm.storage_ok {
                            StatusKind::Ok
                        } else {
                            StatusKind::No
                        },
                        "Enough storage",
                        &vm.storage_detail,
                        &vm.storage_right,
                        &p,
                    );
                    status_line(
                        ui,
                        vm.model_status_kind,
                        "Qwen3-VL 2B",
                        "Good at questions and simple steps. ChatGPT does better at longer tasks.",
                        &vm.model_right,
                        &p,
                    );
                    ui.add_space(6.0);
                    ui.add(egui::ProgressBar::new(vm.progress_fraction).fill(p.ice));
                });
            });
            if vm.show_cancel {
                foot_link = Some(("Cancel", false));
            }
            foot_primary = Some((vm.primary_label, !state.local.busy));
        }

        SetupStep::Key => {
            let title = "Paste your API key";
            let sub = "Opensky works out who it’s from and suggests a model. You’ll find more in Settings.";
            state.announce_copy(title, sub);
            paint_copy(ui, copy_top_rect, title, sub, false, &p);
            let recognition = state.api_key.recognition();
            let privacy = state.api_key.privacy_note(state.here());
            ui.scope_builder(egui::UiBuilder::new().max_rect(card_rect), |ui| {
                card_frame(&p, radii).show(ui, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let masked = state.api_key.is_masked();
                            let resp = ui.add(
                                egui::TextEdit::singleline(&mut state.api_key.raw_input)
                                    .password(masked)
                                    .hint_text("Paste a key")
                                    .desired_width((ui.available_width() - 150.0).max(160.0)),
                            );
                            if resp.changed() {
                                state.api_key.on_input_changed();
                            }
                            if let Some(svc) = state.api_key.selected_service {
                                status_line(ui, StatusKind::Ok, svc, "", "", &p);
                            } else if state.api_key.error_message.is_some() {
                                status_line(ui, StatusKind::No, "Not accepted", "", "", &p);
                            }
                        });
                        ui.add_space(6.0);
                        if let Some(err) = &state.api_key.error_message {
                            ui.label(RichText::new(err).size(13.0).color(p.stop));
                        } else {
                            ui.label(RichText::new(privacy).size(13.0).color(p.text_2));
                        }
                        ui.add_space(8.0);
                        if let Some(svc) = state.api_key.active_service() {
                            ui.label(RichText::new("Model").size(13.0).strong().color(p.text_2));
                            for (i, m) in svc.models.iter().enumerate() {
                                let selected = state.api_key.selected_model_index == i;
                                let label = if i == 0 && svc.models.len() > 1 {
                                    format!("{} (Suggested) — {}", m.name, m.detail)
                                } else {
                                    format!("{} — {}", m.name, m.detail)
                                };
                                if ui.selectable_label(selected, label).clicked() {
                                    state.api_key.selected_model_index = i;
                                }
                            }
                        } else if let KeyRecognition::Ask(names) = recognition {
                            ui.label(
                                RichText::new(
                                    "A few services use keys like this. Which one is yours from?",
                                )
                                .size(13.0)
                                .color(p.text_2),
                            );
                            ui.horizontal_wrapped(|ui| {
                                for &name in names {
                                    if secondary_btn(ui, name, &p, radii.control).clicked() {
                                        state.api_key.pick_service(name);
                                    }
                                }
                            });
                        } else {
                            let msg = match recognition {
                                KeyRecognition::Unknown(true) => {
                                    "Opensky doesn’t recognize this key. It works with keys from"
                                }
                                _ => "Works with keys from these. Choose one to get a key.",
                            };
                            ui.label(RichText::new(msg).size(13.0).color(p.text_2));
                            ui.horizontal_wrapped(|ui| {
                                for svc in AI_SERVICES {
                                    if secondary_btn(ui, svc.name, &p, radii.control).clicked() {
                                        actions.push(OsSetupAction::OpenKeyPage(
                                            svc.key_page.to_owned(),
                                        ));
                                    }
                                }
                            });
                        }
                    });
                });
            });
            let label = if state.api_key.checking {
                "Checking…"
            } else if state.api_key.error_message.is_some() {
                "Try again"
            } else {
                "Continue"
            };
            foot_primary = Some((
                label,
                state.api_key.selected_model().is_some() && !state.api_key.checking,
            ));
        }

        SetupStep::Server => {
            let title = "Connect your own server";
            let sub = "Anything that speaks the OpenAI API works, like Ollama, LM Studio or vLLM.";
            state.announce_copy(title, sub);
            paint_copy(ui, copy_top_rect, title, sub, false, &p);
            let (note_text, note_warn) = state.server.note(state.here());
            ui.scope_builder(egui::UiBuilder::new().max_rect(card_rect), |ui| {
                card_frame(&p, radii).show(ui, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let resp = ui.add(
                                egui::TextEdit::singleline(&mut state.server.address)
                                    .hint_text("http://192.168.1.20:11434/v1")
                                    .desired_width((ui.available_width() - 140.0).max(160.0)),
                            );
                            if resp.changed() {
                                state.server.on_address_changed();
                            }
                            match &state.server.tag {
                                ServerTag::None => {}
                                ServerTag::Going(s) => {
                                    status_line(ui, StatusKind::Go, s, "", "", &p)
                                }
                                ServerTag::Connected => {
                                    status_line(ui, StatusKind::Ok, "Connected", "", "", &p)
                                }
                                ServerTag::Failed(s) => {
                                    status_line(ui, StatusKind::No, s, "", "", &p)
                                }
                            }
                        });
                        if state.server.key_visible {
                            ui.add_space(6.0);
                            let resp = ui.add(
                                egui::TextEdit::singleline(&mut state.server.api_key)
                                    .password(true)
                                    .hint_text("Key, only if your server needs one")
                                    .desired_width(ui.available_width()),
                            );
                            if resp.changed() {
                                state.server.forget();
                            }
                        }
                        if state.server.named_visible {
                            ui.add_space(6.0);
                            let resp = ui.add(
                                egui::TextEdit::singleline(&mut state.server.custom_model_name)
                                    .hint_text("Model name, if it isn’t listed")
                                    .desired_width(ui.available_width()),
                            );
                            if resp.changed() {
                                state.server.on_named_changed();
                            }
                        }
                        ui.add_space(6.0);
                        ui.label(RichText::new(note_text).size(13.0).color(if note_warn {
                            p.warn
                        } else {
                            p.text_2
                        }));
                        if let Some(err) = &state.server.error_message {
                            ui.add_space(6.0);
                            ui.label(RichText::new(err).size(13.0).color(p.stop));
                        }
                        if !state.server.models.is_empty() {
                            ui.add_space(8.0);
                            ui.label(RichText::new("Model").size(13.0).strong().color(p.text_2));
                            let first_ok = state
                                .server
                                .models
                                .iter()
                                .find(|m| m.sees != Some(false))
                                .map(|m| m.id.as_str());
                            let mut clicked_model: Option<String> = None;
                            for m in &state.server.models {
                                let disabled = m.sees == Some(false);
                                let selected =
                                    state.server.chosen_model_id.as_deref() == Some(m.id.as_str());
                                let suggested = first_ok == Some(m.id.as_str())
                                    && (state.server.deferred || m.sees == Some(true))
                                    && !m.named;
                                let label = if suggested {
                                    format!("{} (Suggested) — {}", m.id, m.detail())
                                } else {
                                    format!("{} — {}", m.id, m.detail())
                                };
                                if ui
                                    .add_enabled_ui(!disabled, |ui| {
                                        ui.selectable_label(selected, label)
                                    })
                                    .inner
                                    .clicked()
                                {
                                    clicked_model = Some(m.id.clone());
                                }
                            }
                            if let Some(id) = clicked_model {
                                state.server.select_model(&id);
                            }
                        }
                    });
                });
            });
            foot_primary = Some((state.server.primary_label(), state.server.primary_enabled()));
        }

        SetupStep::Access => {
            let perms = state.prefs.permissions;
            let ctl_ok = access_is_fine(perms.input, state.access_checked);
            let scr_ok = access_is_fine(perms.screen, state.access_checked);
            let all = ctl_ok && scr_ok;
            let next_kind = if ctl_ok {
                AccessKind::Scr
            } else {
                AccessKind::Ctl
            };
            let help = (if ctl_ok { perms.screen } else { perms.input }) == PermissionStatus::Help;
            let (title, sub) = if all {
                (
                    "You’re in control",
                    "Say or press Stop at any time to end what Opensky is doing.",
                )
            } else if state.trouble == "later" {
                (
                    "Some access is still off",
                    "You can turn it on now, or carry on and do it later.",
                )
            } else {
                (
                    "Let Opensky help on screen",
                    if state.prefs.platform.is_mac() {
                        "macOS asks you to allow two things. Drag Opensky into each list and you’re done."
                    } else if state.prefs.gnome {
                        "Your desktop asks once. Pick a screen, turn on remote interaction, then press Share."
                    } else {
                        "Opensky checks one picture of your screen on this computer, then discards it."
                    },
                )
            };
            state.announce_copy(title, sub);
            paint_copy(ui, copy_top_rect, title, sub, false, &p);
            ui.scope_builder(egui::UiBuilder::new().max_rect(card_rect), |ui| {
                card_frame(&p, radii).show(ui, |ui| {
                    let rows = [
                        (
                            AccessKind::Ctl,
                            "Click and type",
                            "Only when you ask for something",
                            perms.input,
                            ctl_ok,
                            "Off. Opensky can explain and point, but can’t click.",
                        ),
                        (
                            AccessKind::Scr,
                            "See your screen",
                            "To find the right button, and to check its work",
                            perms.screen,
                            scr_ok,
                            "Off. Opensky can’t find things on your screen.",
                        ),
                    ];
                    for (kind, r_title, r_text, st, fine, off_text) in rows {
                        if fine {
                            status_line(ui, StatusKind::Ok, r_title, r_text, "On", &p);
                        } else {
                            let skipped = state.trouble == "later" || st == PermissionStatus::Help;
                            ui.horizontal(|ui| {
                                let (dot, _) =
                                    ui.allocate_exact_size(Vec2::new(26.0, 26.0), Sense::hover());
                                paint_status_dot(
                                    ui.painter(),
                                    dot.center(),
                                    11.0,
                                    if skipped {
                                        StatusKind::No
                                    } else {
                                        StatusKind::Idle
                                    },
                                    &p,
                                );
                                ui.vertical(|ui| {
                                    ui.label(
                                        RichText::new(r_title).size(16.0).strong().color(p.text),
                                    );
                                    ui.label(
                                        RichText::new(if skipped { off_text } else { r_text })
                                            .size(13.0)
                                            .color(p.text_2),
                                    );
                                });
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let btn_lbl = if st == PermissionStatus::Help {
                                        "Help"
                                    } else {
                                        "Turn on"
                                    };
                                    if secondary_btn(ui, btn_lbl, &p, radii.control).clicked() {
                                        actions.push(OsSetupAction::OpenAccess(kind));
                                        if state.prefs.platform.is_mac() {
                                            state.helper_kind = kind;
                                            actions.push(OsSetupAction::ShowHelper(kind));
                                        }
                                    }
                                });
                            });
                        }
                        ui.add_space(10.0);
                    }
                });
            });
            if all {
                foot_primary = Some(("Continue", true));
            } else if state.trouble == "later" {
                foot_secondary_only = Some("Continue for now");
            } else {
                foot_link = Some(("Not now", false));
                let primary_lbl = if state.prefs.platform.is_mac() {
                    "Open System Settings"
                } else if help {
                    "Open the guide"
                } else if state.prefs.gnome {
                    "Choose a screen"
                } else {
                    "Check screen"
                };
                foot_primary = Some((primary_lbl, true));
                let _ = next_kind;
            }
        }

        SetupStep::Shortcut => {
            if state.prefs.shortcut_keys.is_empty() {
                let title = if state.prefs.platform.is_mac() {
                    "Open it from the menu bar"
                } else {
                    "Open it from the tray"
                };
                let sub = "Other apps already use the usual shortcuts. You can choose your own keys in Settings.";
                state.announce_copy(title, sub);
                paint_copy(ui, copy_bottom_rect, title, sub, false, &p);
                foot_primary = Some(("Continue", true));
            } else {
                let down = state.shortcut.keys_down();
                let is_mac = state.prefs.platform.is_mac();
                let cap_area = Rect::from_min_max(
                    Pos2::new(stage_rect.left(), stage_rect.top() + 50.0),
                    Pos2::new(stage_rect.right(), stage_rect.top() + 220.0),
                );
                let total_weight: f32 = state
                    .prefs
                    .shortcut_keys
                    .iter()
                    .map(|k| if k == "Space" { 2.7 } else { 1.0 })
                    .sum();
                let gap = 18.0;
                let avail_w = (cap_area.width()
                    - gap * (state.prefs.shortcut_keys.len().saturating_sub(1) as f32))
                    .max(120.0);
                let mut x = cap_area.left();
                let mut shortcut_clicked = false;
                for (i, key) in state.prefs.shortcut_keys.iter().enumerate() {
                    let weight = if key == "Space" { 2.7 } else { 1.0 };
                    let w = (avail_w * (weight / total_weight)).min(if key == "Space" {
                        avail_w
                    } else {
                        170.0
                    });
                    let y_off = if down { 11.0 } else { 0.0 };
                    let cap = Rect::from_min_size(
                        Pos2::new(x, cap_area.top() + 24.0 + y_off),
                        Vec2::new(w, 132.0),
                    );
                    let side = Rect::from_min_size(
                        Pos2::new(cap.left(), cap.top() + if down { 3.0 } else { 14.0 }),
                        cap.size(),
                    );
                    painter.rect_filled(side, CornerRadius::same(radii.sheet), p.key_side);
                    painter.rect_filled(cap, CornerRadius::same(radii.sheet), p.primary);
                    let (sign, label) = key_cap_parts(key, is_mac);
                    if !sign.is_empty() {
                        painter.text(
                            Pos2::new(cap.left() + 20.0, cap.top() + 30.0),
                            Align2::LEFT_CENTER,
                            sign,
                            FontId::proportional(26.0),
                            p.on_light,
                        );
                    }
                    painter.text(
                        Pos2::new(cap.left() + 20.0, cap.bottom() - 28.0),
                        Align2::LEFT_CENTER,
                        label,
                        FontId::proportional(17.0),
                        p.on_light,
                    );
                    if ui
                        .interact(cap, Id::new(("os_kc", i)), Sense::click())
                        .clicked()
                    {
                        shortcut_clicked = true;
                    }
                    x += w + gap;
                }
                if shortcut_clicked {
                    actions.extend(state.on_shortcut_pressed());
                }
                let (title, sub) = if state.shortcut.pressed_once {
                    (
                        "There it is".to_owned(),
                        "Same keys to hide it. You can pick a different shortcut in Settings."
                            .to_owned(),
                    )
                } else {
                    (
                        "Call it from anywhere".to_owned(),
                        fmt_tpl(
                            "Press {keys} together.",
                            &[("keys", &spelled_keys(&state.prefs.shortcut_keys))],
                        ),
                    )
                };
                state.announce_copy(&title, &sub);
                paint_copy(ui, copy_bottom_rect, &title, &sub, false, &p);
                if state.shortcut.pressed_once {
                    foot_primary = Some(("Continue", true));
                } else {
                    foot_link = Some(("Skip", false));
                }
            }
        }

        SetupStep::Practice => {
            let title = "Try it for real";
            let sub = "Follow the panel on your desktop.";
            state.announce_copy(title, sub);
            paint_copy(ui, copy_bottom_rect, title, sub, false, &p);
            foot_primary = Some(("Continue", true));
        }

        SetupStep::Ready => {
            let logo = Rect::from_min_size(
                Pos2::new(win_rect.left() + 68.0, win_rect.top() + 74.0),
                Vec2::splat(104.0),
            );
            painter.rect_filled(logo, CornerRadius::same(26), p.accent);
            painter.text(
                logo.center(),
                Align2::CENTER_CENTER,
                "OS",
                FontId::proportional(38.0),
                p.text,
            );

            let items = state.ready_summary();
            let sum_rect = Rect::from_min_max(
                Pos2::new(win_rect.left() + 72.0, win_rect.top() + 196.0),
                Pos2::new(win_rect.right() - 40.0, win_rect.top() + 340.0),
            );
            ui.scope_builder(egui::UiBuilder::new().max_rect(sum_rect), |ui| {
                ui.horizontal_wrapped(|ui| {
                    for item in items {
                        let bg = if item.ok {
                            Color32::from_rgba_unmultiplied(255, 255, 255, 194)
                        } else {
                            Color32::from_rgba_unmultiplied(0xFF, 0xE6, 0xA8, 225)
                        };
                        let text = if item.ok {
                            item.label
                        } else {
                            format!("{} Turn on", item.label)
                        };
                        let resp = ui.add(
                            egui::Button::new(RichText::new(text).size(14.0).color(p.on_light))
                                .fill(bg)
                                .stroke(Stroke::NONE)
                                .corner_radius(CornerRadius::same(radii.card)),
                        );
                        if !item.ok
                            && resp.clicked()
                            && let Some(target) = item.fix_step
                        {
                            actions.extend(state.go(target, ""));
                        }
                    }
                });
            });

            let title = "Opensky is ready";
            let sub = if state.prefs.shortcut_keys.is_empty() {
                if state.prefs.platform.is_mac() {
                    "Open it from the menu bar whenever you need it.".to_owned()
                } else {
                    "Open it from the tray whenever you need it.".to_owned()
                }
            } else {
                let tpl = if state.prefs.platform.is_mac() {
                    "Press {keys} whenever you need it. It’s also in your menu bar and Dock."
                } else {
                    "Press {keys} whenever you need it. It’s also in your tray and taskbar."
                };
                fmt_tpl(tpl, &[("keys", &spelled_keys(&state.prefs.shortcut_keys))])
            };
            state.announce_copy(title, &sub);
            paint_copy(ui, copy_bottom_rect, title, &sub, true, &p);
            foot_primary = Some(("Start using Opensky", true));
        }
    }

    // Shared footer row.
    ui.scope_builder(egui::UiBuilder::new().max_rect(foot_rect), |ui| {
        ui.horizontal(|ui| {
            if state.show_back_button() && back_btn(ui, &p, radii, bright).clicked() {
                actions.extend(state.go_back());
            }
            if state.step == SetupStep::Ready && state.prefs.start_at_login_available {
                ui.add_space(12.0);
                let mut login = state.prefs.start_at_login;
                if ui
                    .checkbox(
                        &mut login,
                        RichText::new("Open at login").size(14.0).color(p.on_light),
                    )
                    .changed()
                {
                    state.prefs.start_at_login = login;
                    actions.push(OsSetupAction::SetStartAtLogin(login));
                }
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if let Some((label, enabled)) = foot_primary
                    && primary_btn(ui, label, &p, radii.pill.min(21), enabled).clicked()
                {
                    clicked_primary = true;
                } else if let Some(label) = foot_secondary_only
                    && secondary_btn(ui, label, &p, radii.pill.min(21)).clicked()
                {
                    clicked_primary = true;
                }
                if let Some((label, is_bright)) = foot_link
                    && link_btn(ui, label, &p, is_bright).clicked()
                {
                    clicked_link = true;
                }
            });
        });
    });

    // Keyboard Enter triggers the enabled primary action on non-input screens.
    if !clicked_primary
        && ui.input(|i| i.key_pressed(Key::Enter))
        && foot_primary.is_some_and(|(_, enabled)| enabled)
        && !matches!(state.step, SetupStep::Key | SetupStep::Server)
    {
        clicked_primary = true;
    }

    // Dispatch footer button intents.
    if clicked_link {
        match state.step {
            SetupStep::Mic => {
                if state.prefs.platform.is_linux() && !state.prefs.packaged_voice {
                    state.guide_visit = Some(state.token);
                    actions.push(OsSetupAction::OpenVoiceGuide);
                } else {
                    state.prefs.voice = false;
                    actions.push(OsSetupAction::SetVoice(false));
                    actions.extend(state.go(SetupStep::Ai, ""));
                }
            }
            SetupStep::Voice | SetupStep::Ai | SetupStep::Shortcut => {
                actions.extend(state.after());
            }
            SetupStep::Chatgpt => actions.extend(state.go(SetupStep::Ai, "")),
            SetupStep::Local => actions.push(OsSetupAction::OnDevice(OnDeviceAction::Cancel)),
            SetupStep::Access => actions.extend(state.go(SetupStep::Access, "later")),
            _ => {}
        }
    }

    if clicked_primary {
        match state.step {
            SetupStep::Welcome => actions.extend(state.after()),
            SetupStep::Mic => {
                if state.prefs.platform.is_linux()
                    && !state.prefs.packaged_voice
                    && state.linux_voice != LinuxVoiceCheckState::Available
                {
                    state.prefs.voice = false;
                    actions.push(OsSetupAction::SetVoice(false));
                    actions.extend(state.go(SetupStep::Ai, ""));
                } else {
                    let linux_retry = state.prefs.platform.is_linux() && state.trouble == "mic";
                    let off = (state.trouble == "mic" && !linux_retry)
                        || (state.prefs.platform.is_mac()
                            && matches!(
                                state.prefs.permissions.mic,
                                PermissionStatus::Settings | PermissionStatus::Restricted
                            ));
                    if !state.prefs.voice {
                        state.prefs.voice = true;
                        actions.push(OsSetupAction::SetVoice(true));
                    }
                    if state.prefs.platform.is_linux() && !state.prefs.packaged_voice {
                        actions.push(OsSetupAction::SetLocalVoice(true));
                    }
                    actions.push(if off {
                        OsSetupAction::OpenMicSettings
                    } else {
                        OsSetupAction::AskMicPermission
                    });
                }
            }
            SetupStep::Voice => {
                actions.push(OsSetupAction::QuietVoice);
                actions.extend(state.after());
            }
            SetupStep::Ai => actions.extend(state.after()),
            SetupStep::Chatgpt => {
                if matches!(state.chatgpt.stage, ChatGptStage::Failed(_)) {
                    actions.extend(state.go(SetupStep::Chatgpt, ""));
                } else if let Some(model) = state.chatgpt.selected_model_id.clone() {
                    state.chatgpt.stage = ChatGptStage::Saving;
                    actions.push(OsSetupAction::ConnectAi {
                        connection: "chatgpt".to_owned(),
                        model,
                        key: None,
                        address: None,
                    });
                }
            }
            SetupStep::Local => {
                let vm = state.local.view_model(state.here());
                match vm.primary_kind {
                    LocalPrimaryKind::ChooseAnotherWay => {
                        actions.extend(state.go(SetupStep::Ai, ""));
                    }
                    LocalPrimaryKind::Check => {
                        state.local.busy = true;
                        actions.push(OsSetupAction::OnDevice(OnDeviceAction::Check));
                    }
                    LocalPrimaryKind::Download => {
                        state.local.busy = true;
                        actions.push(OsSetupAction::OnDevice(OnDeviceAction::Download));
                    }
                    LocalPrimaryKind::UseLocal => {
                        state.local.busy = true;
                        actions.push(OsSetupAction::ConnectAi {
                            connection: "here".to_owned(),
                            model: "qwen3-vl-2b".to_owned(),
                            key: None,
                            address: None,
                        });
                    }
                }
            }
            SetupStep::Key => {
                if let Some((_attempt, conn, model, key)) = state.api_key.begin_check() {
                    actions.push(OsSetupAction::ConnectAi {
                        connection: conn.to_owned(),
                        model: model.to_owned(),
                        key: Some(key),
                        address: None,
                    });
                }
            }
            SetupStep::Server => {
                if state.server.is_testing_action() {
                    let attempt = state.server.begin_inspect();
                    actions.push(OsSetupAction::InspectServer {
                        address: state.server.address.trim().to_owned(),
                        key: state.server.api_key.clone(),
                        model_name: state.server.custom_model_name.trim().to_owned(),
                        attempt,
                    });
                } else if let Some(model) = state.server.chosen_model_id.clone() {
                    if state.server.chosen_needs_retest() {
                        let attempt = state.server.begin_inspect();
                        let root = state
                            .server
                            .root_url
                            .clone()
                            .unwrap_or_else(|| state.server.address.trim().to_owned());
                        actions.push(OsSetupAction::InspectServer {
                            address: root,
                            key: state.server.api_key.clone(),
                            model_name: model,
                            attempt,
                        });
                    } else {
                        actions.push(OsSetupAction::ConnectAi {
                            connection: "custom".to_owned(),
                            model,
                            key: Some(state.server.api_key.clone()),
                            address: state.server.root_url.clone(),
                        });
                    }
                }
            }
            SetupStep::Access => {
                let perms = state.prefs.permissions;
                let ctl_ok = access_is_fine(perms.input, state.access_checked);
                let scr_ok = access_is_fine(perms.screen, state.access_checked);
                if (ctl_ok && scr_ok) || state.trouble == "later" {
                    actions.extend(state.after());
                } else {
                    let kind = if ctl_ok {
                        AccessKind::Scr
                    } else {
                        AccessKind::Ctl
                    };
                    actions.push(OsSetupAction::OpenAccess(kind));
                    if state.prefs.platform.is_mac() {
                        state.helper_kind = kind;
                        actions.push(OsSetupAction::ShowHelper(kind));
                    }
                }
            }
            SetupStep::Shortcut => actions.extend(state.after()),
            SetupStep::Practice => actions.extend(state.go(SetupStep::Ready, "")),
            SetupStep::Ready => actions.push(OsSetupAction::Finish),
        }
    }

    actions
}

/// Renders the `500 x 112` macOS drag-into-System-Settings helper (`app/helper.js`).
pub fn show_helper_window(ui: &mut Ui, state: &mut OsSetupState) -> Vec<OsSetupAction> {
    let mut actions = Vec::new();
    let p = state.palette;
    let radii = state.radii();
    let (rect, _) = ui.allocate_exact_size(
        Vec2::new(
            ui.available_width().clamp(280.0, HELPER_WINDOW_WIDTH),
            HELPER_WINDOW_HEIGHT,
        ),
        Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    painter.rect(
        rect,
        CornerRadius::same(radii.window),
        p.surface_solid,
        Stroke::new(1.0, p.line),
        StrokeKind::Inside,
    );

    let tile_rect = Rect::from_min_size(
        Pos2::new(rect.left() + 18.0, rect.top() + 19.0),
        Vec2::splat(74.0),
    );
    let tile_resp = ui.interact(
        tile_rect,
        Id::new("os_helper_tile"),
        Sense::click_and_drag(),
    );
    painter.rect_filled(tile_rect, CornerRadius::same(radii.card), p.accent);
    painter.text(
        tile_rect.center(),
        Align2::CENTER_CENTER,
        "OS",
        FontId::proportional(26.0),
        p.text,
    );
    if tile_resp.drag_started() {
        actions.push(OsSetupAction::DragBundle);
    }
    if tile_resp.clicked() {
        state.helper_revealed = true;
        actions.push(OsSetupAction::RevealBundle);
    }

    let text = if state.helper_revealed {
        "Press + below the list, then choose Opensky. Finder shows where it is."
    } else if state.helper_kind == AccessKind::Ctl {
        "This turns on “Click and type”. Your Mac may ask for Touch ID."
    } else {
        "This turns on “See your screen”. If your Mac offers “Quit & Reopen”, choose it."
    };
    let copy_rect = Rect::from_min_max(
        Pos2::new(tile_rect.right() + 18.0, rect.top() + 18.0),
        Pos2::new(rect.right() - 88.0, rect.bottom() - 18.0),
    );
    ui.scope_builder(egui::UiBuilder::new().max_rect(copy_rect), |ui| {
        ui.label(
            RichText::new("Drag Opensky into the list")
                .size(16.5)
                .strong()
                .color(p.text),
        );
        ui.label(RichText::new(text).size(12.5).color(p.text_2));
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            for ready in [
                state.prefs.permissions.input == PermissionStatus::Ready,
                state.prefs.permissions.screen == PermissionStatus::Ready,
            ] {
                let (pip, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                ui.painter().circle_filled(
                    pip.center(),
                    3.5,
                    if ready { p.primary } else { p.fill_hover },
                );
            }
        });
    });

    let later_rect = Rect::from_min_max(
        Pos2::new(rect.right() - 84.0, rect.top() + 36.0),
        Pos2::new(rect.right() - 16.0, rect.bottom() - 36.0),
    );
    ui.scope_builder(egui::UiBuilder::new().max_rect(later_rect), |ui| {
        if link_btn(ui, "Not now", &p, false).clicked() {
            actions.push(OsSetupAction::EndHelper);
        }
    });

    actions
}

/// Renders the floating practice coach panel (`app/coach.js`).
pub fn show_coach_window(ui: &mut Ui, state: &mut OsSetupState) -> Vec<OsSetupAction> {
    let mut actions = Vec::new();
    let card = match &state.coach_card {
        Some(c) => Cow::Borrowed(c),
        None => Cow::Owned(state.build_coach_card(state.task_done)),
    };
    let p = state.palette;
    let radii = state.radii();
    let width = coach_panel_width(ui.available_width());

    let frame = egui::Frame::new()
        .fill(p.surface_solid)
        .stroke(Stroke::new(1.0, p.line))
        .corner_radius(CornerRadius::same(radii.window))
        .inner_margin(Margin::symmetric(24, 18));

    let mut clicked_action: Option<CoachAction> = None;
    frame.show(ui, |ui| {
        ui.set_max_width(width);
        ui.label(RichText::new(&card.title).size(24.0).strong().color(p.text));
        ui.add_space(4.0);
        ui.label(RichText::new(&card.text).size(14.5).color(p.text_2));
        ui.add_space(12.0);
        ui.horizontal(|ui| {
            if back_btn(ui, &p, radii, false).clicked() {
                clicked_action = Some(CoachAction::Back);
            }
            ui.add_space(10.0);
            for i in 0..PRACTICE_TASKS.len() {
                let (pip, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                let col = if i == card.at {
                    p.primary
                } else {
                    p.fill_hover
                };
                ui.painter().circle_filled(pip.center(), 3.5, col);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let pressed = if card.done {
                    primary_btn(ui, &card.next, &p, radii.pill.min(21), true).clicked()
                } else {
                    link_btn(ui, &card.skip, &p, false).clicked()
                };
                if pressed {
                    clicked_action = Some(CoachAction::Next);
                }
            });
        });
    });
    drop(card);
    if let Some(action) = clicked_action {
        actions.push(OsSetupAction::CoachAction(action));
        actions.extend(state.on_coach_action(action));
    }

    if state.coach_focused {
        let (tab, shift) = ui.input(|i| (i.key_pressed(Key::Tab), i.modifiers.shift));
        if tab {
            actions.push(OsSetupAction::CoachAction(if shift {
                CoachAction::FocusBarLast
            } else {
                CoachAction::FocusBar
            }));
        }
    }

    actions
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_heights_and_rail_match_platform_rules() {
        let mac_path = setup_path(SetupPlatform::Darwin);
        let win_path = setup_path(SetupPlatform::Win32);
        let linux_path = setup_path(SetupPlatform::Linux);
        assert_eq!(mac_path.len(), 7);
        assert_eq!(linux_path.len(), 7);
        assert_eq!(win_path.len(), 6);
        assert!(mac_path.contains(&SetupStep::Access));
        assert!(!win_path.contains(&SetupStep::Access));

        assert_eq!(SetupStep::Welcome.height(), 0.0);
        assert_eq!(SetupStep::Voice.height(), 0.12);
        assert_eq!(SetupStep::Server.height(), 0.24);
        assert_eq!(SetupStep::Ready.height(), 1.0);
        assert_eq!(step_index(SetupStep::Voice, SetupPlatform::Darwin), 1);
        assert_eq!(step_index(SetupStep::Local, SetupPlatform::Win32), 2);
        assert_eq!(rail_progress(SetupStep::Ready, SetupPlatform::Win32), 1.0);
        assert!((needle_top_px(0.0) - (RAIL_HEIGHT_PX - 0.7)).abs() < 1e-4);
        assert!((needle_top_px(1.0) + 0.7).abs() < 1e-4);

        let ticks = rail_ticks(SetupStep::Ai, SetupPlatform::Darwin);
        assert_eq!(ticks.len(), 6 * 4 + 1);
        assert!(ticks[0].tall && ticks[0].done);
        assert!(!ticks.last().unwrap().done);
    }

    #[test]
    fn back_navigation_and_single_mode_follow_setup_js() {
        let prefs = SetupPrefs {
            platform: SetupPlatform::Darwin,
            onboarded: true,
            ..Default::default()
        };
        let mut state = OsSetupState::new(prefs, Some(SetupStep::Ai));
        assert!(state.single);
        assert!(!state.show_back_button());
        assert_eq!(state.after(), vec![OsSetupAction::Close]);

        let _ = state.go(SetupStep::Chatgpt, "Sign in failed");
        assert!(state.show_back_button());
        let _ = state.go_back();
        // Sub-step with trouble returns to itself (retry) except `voice`.
        assert_eq!(state.step, SetupStep::Chatgpt);

        state.trouble.clear();
        let _ = state.go_back();
        assert_eq!(state.step, SetupStep::Ai);

        let _ = state.go(SetupStep::Voice, "mic");
        let _ = state.go_back();
        assert_eq!(state.step, SetupStep::Mic);
    }

    #[test]
    fn key_formatting_languages_and_number_helpers() {
        let mac_keys = vec!["⌥".to_owned(), "Space".to_owned()];
        assert_eq!(spelled_keys(&mac_keys), "Option + Space");
        assert_eq!(key_cap_parts("⌘", true), ("⌘", "command".to_owned()));
        assert_eq!(key_cap_parts("Space", false), ("", "Space".to_owned()));
        assert_eq!(join_shortcut_summary(&mac_keys, true), "⌥ Space");
        assert_eq!(join_shortcut_summary(&mac_keys, false), "⌥ + Space");
        assert_eq!(say_quoted("Scroll down"), "“Scroll down”");
        assert_eq!(format_gb(1_900_000_000), "1.9");
        assert_eq!(format_mb(12_600_000), 13);

        let prefs = SetupPrefs {
            language: "auto".to_owned(),
            locale: "es-MX".to_owned(),
            languages: vec![
                SpokenLanguage {
                    id: "en".to_owned(),
                    examples: vec!["Scroll down".to_owned()],
                },
                SpokenLanguage {
                    id: "es".to_owned(),
                    examples: vec!["Desplaza hacia abajo".to_owned()],
                },
            ],
            ..Default::default()
        };
        assert_eq!(scroll_phrase(&prefs), "Desplaza hacia abajo");
    }

    #[test]
    fn api_key_recognition_and_catalog_helpers() {
        assert_eq!(
            recognize_api_key("sk-proj-123456"),
            KeyRecognition::Service("OpenAI")
        );
        assert_eq!(
            recognize_api_key("sk-svcacct-abc"),
            KeyRecognition::Service("OpenAI")
        );
        assert_eq!(
            recognize_api_key("sk-admin-xyz"),
            KeyRecognition::Service("OpenAI")
        );
        assert_eq!(
            recognize_api_key("AIzaSyABC123"),
            KeyRecognition::Service("Google")
        );
        assert_eq!(
            recognize_api_key("AQ.token123"),
            KeyRecognition::Service("Google")
        );
        assert_eq!(
            recognize_api_key("sk-or-v1-abc"),
            KeyRecognition::Service("OpenRouter")
        );
        assert_eq!(
            recognize_api_key("vck_12345"),
            KeyRecognition::Service("Vercel")
        );
        assert_eq!(
            recognize_api_key("vck-12345"),
            KeyRecognition::Service("Vercel")
        );
        assert_eq!(
            recognize_api_key("sk-tr-v1-abc"),
            KeyRecognition::Service("TrustedRouter")
        );
        assert_eq!(
            recognize_api_key("sk-123456789"),
            KeyRecognition::Ask(&["OpenAI", "DeepSeek"])
        );
        assert_eq!(recognize_api_key("sk-12"), KeyRecognition::Unknown(false));
        assert_eq!(
            recognize_api_key("totally-unknown-key"),
            KeyRecognition::Unknown(true)
        );

        assert_eq!(service_name("here"), "On-device AI");
        assert_eq!(service_name("openai"), "OpenAI");
        assert_eq!(service_name("unknown-conn"), "ChatGPT");
        assert_eq!(model_name("qwen3-vl-2b"), "Qwen3-VL 2B");
        assert!(is_live_connection("gemini"));
        assert!(!is_live_connection("google"));
        assert!(live_pair("google").is_some());
        assert!(live_pair("deepseek").is_none());

        let ids = vec!["gpt-6.3-astra".to_owned(), "gpt-6.2-sol".to_owned()];
        assert_eq!(pick_best_chat_model(&ids), Some("gpt-6.2-sol"));
        assert_eq!(pick_best_chat_model(&[]), None);
    }

    #[test]
    fn welcome_demo_and_voice_screen_transitions() {
        let mut demo = WelcomeDemoState::default();
        assert_eq!(demo.display_text(false), "Put");
        assert_eq!(demo.display_text(true), "Put my screenshots in a folder");
        assert!(demo.advance(200.0, false));
        assert_eq!(demo.display_text(false), "Put my");
        assert!(demo.advance(2000.0, false));
        assert_eq!(demo.phase, WelcomeDemoPhase::Work);
        assert!(demo.advance(1400.0, false));
        assert_eq!(demo.phase, WelcomeDemoPhase::Done);
        assert_eq!(demo.display_text(false), "Moved 9 screenshots");
        assert!(demo.advance(1800.0, false));
        assert_eq!(demo.index, 1);

        let mut state = OsSetupState::default();
        let _ = state.go(SetupStep::Voice, "");
        let _ = state.on_heard(VoiceHeardEvent {
            text: "hello".to_owned(),
            scroll: false,
            failed: false,
            reason: String::new(),
        });
        assert!(!state.voice.scroll_matched);
        let _ = state.on_heard(VoiceHeardEvent {
            text: "Scroll down".to_owned(),
            scroll: true,
            failed: false,
            reason: String::new(),
        });
        assert!(state.voice.scroll_matched);
        assert_eq!(state.voice.roll_target_px, EXAMPLE_ROLL_STEP_PX);

        let _ = state.on_heard(VoiceHeardEvent {
            text: String::new(),
            scroll: false,
            failed: true,
            reason: "No microphone found".to_owned(),
        });
        assert_eq!(state.step, SetupStep::Mic);
        assert_eq!(state.trouble, "mic");
    }

    #[test]
    fn local_model_api_key_and_custom_server_state_machines() {
        let mut local = OnDeviceState {
            supported: false,
            ..Default::default()
        };
        assert_eq!(
            local.view_model("this PC").primary_kind,
            LocalPrimaryKind::ChooseAnotherWay
        );

        local.supported = true;
        local.memory_gb = 4.0;
        assert_eq!(
            local.view_model("this PC").primary_kind,
            LocalPrimaryKind::ChooseAnotherWay
        );

        local.memory_gb = 16.0;
        local.storage_gb = 1.0;
        assert_eq!(local.view_model("this PC").primary_label, "Check again");

        local.storage_gb = 10.0;
        local.phase = OnDevicePhase::Certificate;
        assert!(local.view_model("this PC").subtitle.contains("certificate"));
        local.phase = OnDevicePhase::Getting;
        local.done_bytes = 500_000_000;
        assert!(local.view_model("this PC").show_cancel);
        local.phase = OnDevicePhase::Ready;
        assert_eq!(local.view_model("this PC").progress_fraction, 1.0);

        let mut key = ApiKeyState {
            raw_input: "AIzaTestKey123".to_owned(),
            ..Default::default()
        };
        key.on_input_changed();
        assert!(key.is_masked());
        assert_eq!(key.selected_service, Some("Google"));
        assert!(key.privacy_note("this Mac").contains("free plan"));

        assert!(is_valid_server_url("http://192.168.1.20:11434/v1"));
        assert!(!is_valid_server_url("192.168.1.20:11434"));
        assert!(is_unencrypted_remote_http("http://192.168.1.20:11434/v1"));
        assert!(!is_unencrypted_remote_http("http://localhost:11434/v1"));
        assert!(!is_unencrypted_remote_http("http://127.0.0.1:11434/v1"));
        assert!(!is_unencrypted_remote_http("http://[::1]:11434/v1"));
        assert!(!is_unencrypted_remote_http("https://example.com/v1"));

        let mut srv = CustomServerState {
            address: "http://192.168.1.20:11434/v1".to_owned(),
            ..Default::default()
        };
        let a1 = srv.begin_inspect();
        let models = (0..50)
            .map(|i| ServerModelInfo {
                id: format!("m-{i}"),
                sees: Some(i != 0),
                named: false,
                busy: false,
            })
            .collect();
        srv.apply_inspect_result(a1, "http://192.168.1.20:11434".to_owned(), models, true);
        assert_eq!(srv.models.len(), SERVER_VISIBLE_MODEL_LIMIT);
        assert_eq!(srv.chosen_model_id.as_deref(), Some("m-1"));
        assert!(srv.chosen_needs_retest());
        // Stale attempt result is ignored.
        srv.apply_error(a1.wrapping_sub(1), "No answer from this address.");
        assert_eq!(srv.tag, ServerTag::Connected);
        srv.apply_error(a1, "No answer from this address.");
        assert_eq!(srv.tag, ServerTag::Failed("No answer".to_owned()));
        assert!(srv.error_is_silent);
    }

    #[test]
    fn access_shortcut_practice_and_ready_flows() {
        let mut prefs = SetupPrefs {
            platform: SetupPlatform::Darwin,
            ..Default::default()
        };
        let mut state = OsSetupState::new(prefs.clone(), Some(SetupStep::Access));
        prefs.permissions.input = PermissionStatus::Ready;
        let actions = state.on_access_granted(AccessKind::Ctl, prefs);
        assert!(actions.contains(&OsSetupAction::OpenAccess(AccessKind::Scr)));
        assert!(actions.contains(&OsSetupAction::ShowHelper(AccessKind::Scr)));

        let _ = state.go(SetupStep::Shortcut, "");
        assert!(!state.on_shortcut_pressed().is_empty());
        assert!(state.shortcut.keys_down());
        assert!(state.shortcut.advance(SHORTCUT_FLASH_MS as f32));
        assert!(state.shortcut.pressed_once);

        let _ = state.go(SetupStep::Practice, "");
        assert_eq!(state.task_index, 0);
        assert!(!state.task_done);
        let _ = state.on_practice_ended(PracticeEndedKind::Done);
        assert!(state.task_done);
        let _ = state.on_coach_action(CoachAction::Back);
        assert!(!state.task_done);
        assert_eq!(state.task_index, 0);
        let _ = state.on_coach_action(CoachAction::Next);
        let _ = state.on_coach_action(CoachAction::Next);
        let _ = state.on_coach_action(CoachAction::Next);
        assert_eq!(state.step, SetupStep::Ready);
        assert!(!state.ready_summary().is_empty());
    }

    #[test]
    fn window_coordinator_bounds_gates_and_ownership() {
        let small = WorkArea {
            x: 0,
            y: 0,
            width: 640,
            height: 480,
        };
        let (bounds, scale) = compute_setup_window_bounds(small);
        assert_eq!(scale, SETUP_WINDOW_MIN_SCALE);
        assert_eq!(bounds.width, (720.0 * 0.8_f32).round() as i32);

        let helper = compute_helper_window_bounds(WorkArea::default());
        assert_eq!((helper.width, helper.height), (500, 112));
        let coach = compute_coach_window_bounds(WorkArea::default(), 999.0);
        assert_eq!(coach.width, 660);
        assert_eq!(coach.height, 320);

        assert_eq!(
            bundle_path_from_exe("/Applications/Opensky.app/Contents/MacOS/Opensky"),
            "/Applications/Opensky.app"
        );
        assert_eq!(
            bundle_path_from_exe("C:\\Opensky\\Opensky.exe"),
            "C:\\Opensky\\Opensky.exe"
        );

        let mut gate = WhenDrawnGate::default();
        gate.on_did_finish_load();
        assert!(!gate.advance_ms(999));
        assert!(gate.advance_ms(1));
        assert!(!gate.on_ready_to_show());

        let mut coord = SetupWindowCoordinator::default();
        assert!(!coord.owns(SetupChannelSender::SetupWindowMainFrame));
        let _ = coord.open(Some(SetupStep::Voice), WorkArea::default());
        assert!(coord.owns(SetupChannelSender::SetupWindowMainFrame));
        assert!(!coord.owns(SetupChannelSender::SubFrame));
        assert!(!coord.owns(SetupChannelSender::ExternalWindow));

        let _ = coord.moved(SetupStep::Voice);
        assert!(coord.start_trial_prepare());
        let cmds = coord.mark_trial_ready();
        assert!(matches!(
            cmds[0],
            SetupWindowCommand::StartTrialListen { .. }
        ));
        let stop = coord.moved(SetupStep::Ai);
        assert_eq!(
            stop,
            vec![
                SetupWindowCommand::StopTrialListening,
                SetupWindowCommand::RememberStep(SetupStep::Ai)
            ]
        );

        let _ = coord.show_helper(AccessKind::Ctl, WorkArea::default());
        assert!(coord.helper_active);
        assert!(
            coord
                .drag_from(SetupChannelSender::SetupWindowMainFrame)
                .is_empty()
        );
        assert_eq!(
            coord.drag_from(SetupChannelSender::HelperWindowMainFrame),
            vec![SetupWindowCommand::StartDragBundle]
        );
        let granted = coord.poll_helper(
            500,
            SetupPermissions {
                input: PermissionStatus::Ready,
                ..Default::default()
            },
        );
        assert!(granted.contains(&SetupWindowCommand::SendGranted(AccessKind::Ctl)));
        assert!(!coord.helper_active);

        let _ = coord.moved(SetupStep::Practice);
        assert!(coord.coach_active);
        let _ = coord.on_coach_ready_to_show();
        assert!(coord.coach_visible);
        assert_eq!(
            coord.coach_ipc(
                CoachAction::FocusBarLast,
                SetupChannelSender::CoachWindowMainFrame,
                true
            ),
            vec![SetupWindowCommand::FocusBar { last: true }]
        );
        let _ = coord.close();
        assert!(!coord.window_active && !coord.coach_active && !coord.helper_active);
    }

    #[test]
    fn audio_loudness_and_ridge_math() {
        let silence = vec![0_u8; 64];
        assert_eq!(measure_audio_pcm16_le(&silence), (0.0, 0.0));
        let mut loud = Vec::new();
        for _ in 0..32 {
            loud.extend_from_slice(&12_000_i16.to_le_bytes());
        }
        assert!(audio_loudness(&loud) > 0.8);
        let r = ridge_noise(1.23, 5.0);
        assert!((0.0..=1.2).contains(&r));
    }

    #[test]
    fn renders_all_12_setup_screens_helper_and_coach_headless() {
        let ctx = egui::Context::default();
        for platform in [
            SetupPlatform::Darwin,
            SetupPlatform::Win32,
            SetupPlatform::Linux,
        ] {
            for &step in SetupStep::ALL {
                let prefs = SetupPrefs {
                    platform,
                    packaged_voice: platform != SetupPlatform::Linux,
                    ..Default::default()
                };
                let mut state = OsSetupState::new(prefs, Some(step));
                if step == SetupStep::Server {
                    state.server.address = "http://192.168.1.20:11434/v1".to_owned();
                    state.server.models = vec![ServerModelInfo {
                        id: "qwen3-vl".to_owned(),
                        sees: Some(true),
                        named: false,
                        busy: false,
                    }];
                }
                if step == SetupStep::Key {
                    state.api_key.raw_input = "sk-proj-test12345".to_owned();
                    state.api_key.on_input_changed();
                }
                let input = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, SETUP_WINDOW_SIZE)),
                    ..Default::default()
                };
                let mut out = ctx.run_ui(input, |ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let _ = show_setup_window(ui, &mut state);
                    });
                });
                out.textures_delta.clear();
            }
        }

        let mut helper_state = OsSetupState::default();
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, HELPER_WINDOW_SIZE)),
                ..Default::default()
            },
            |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    let _ = show_helper_window(ui, &mut helper_state);
                });
            },
        );
        out.textures_delta.clear();

        let mut coach_state = OsSetupState::default();
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(
                    Pos2::ZERO,
                    Vec2::new(COACH_MAX_WIDTH, COACH_DEFAULT_HEIGHT),
                )),
                ..Default::default()
            },
            |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    let _ = show_coach_window(ui, &mut coach_state);
                });
            },
        );
        out.textures_delta.clear();
    }
}
