//! Clean-room pure-Rust port of Freefall's offscreen screenshot & fixture harness
//! (`FreefallApp/Shots.swift` + `FreefallClient/UI/DrawShots.swift`).
//!
//! Provides two tightly coupled capabilities with zero live screen capture, zero
//! brain/microphone dependency, and zero mutation of user settings:
//! - **App sample shots (`Shots.swift`)**: isolated throwaway settings store
//!   ([`SHOTS_SUITE`]), CLI flag & target parsing (`--shot`, `--theme`, `--frame-file`),
//!   sample 5-task mock history state with 6-clock telemetry, window chrome metadata,
//!   display-coordinate frame formatting, and translucent visual-effect material tokens.
//! - **Offscreen drawing-layer shots (`DrawShots.swift`)**: pure-Rust `tiny-skia`
//!   offscreen software compositor rendering a macOS-style `FixtureApp` window frame,
//!   desktop backdrop gradients (light & dark), timed screen-drawing annotations with
//!   optional hover-close affordance and reduced-motion mode, companion Drop flight
//!   trails and resting poses, arbitrary background compositing, and PNG encode/decode I/O.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tiny_skia::{
    BlendMode, Color, FillRule, FilterQuality, GradientStop, LineCap, LineJoin, LinearGradient,
    Mask, Paint, PathBuilder, Pixmap, PixmapPaint, Point, Rect, SpreadMode, Stroke, Transform,
};

use crate::buddy::{BuddyFlight, BuddyMode, BuddyState, render_buddy};
use crate::draw_layer::{
    ANNOTATION_DRAW_IN_S, TimedAnnotation, draw_vector_text, measure_vector_text, paint_scaled,
    render_timed_annotations, rounded_rect_path,
};
use crate::ff_history::{
    HistoryStep, HistoryStepStatus, HistoryTaskRecord, HistoryTaskState, SixClocks,
};
use crate::ff_onboarding::{OnboardingFlow, OnboardingStep};
use crate::overlay::OverlayShape;
use crate::theme::companion;

// ============================================================================
// Constants (Shots.swift + DrawShots.swift)
// ============================================================================

/// Throwaway settings suite identifier used for `--shot` runs so user settings are
/// never read or overwritten (`Shots.swift` `Shots.suite`).
pub const SHOTS_SUITE: &str = "ai.freefall.app.shots";

/// Default live-mode missing-key error string exercised by `--shot popover-live-error`
/// (public #119).
pub const LIVE_KEY_ERROR_MESSAGE: &str = "Live needs a Gemini API key: add one in Settings > Models (GEMINI_API_KEY), then turn Live on again";

/// Synthetic brain session identifier attached to the active task in [`build_sample_state`].
pub const SHOT_BRAIN_SESSION: &str = "s_shots";

/// Delay (seconds) before reporting the rendered shot window's frame & ID.
pub const SHOT_CAPTURE_DELAY_S: f64 = 0.8;

/// Auto-exit deadline (seconds) for headless `--shot` runs.
pub const SHOT_AUTO_EXIT_S: f64 = 4.0;

/// Rounded corner radius of popover shots (`Theme.Radius.popover`).
pub const POPOVER_CORNER_RADIUS: f32 = 14.0;

/// Hairline stroke width around popover shots.
pub const POPOVER_BORDER_WIDTH: f32 = 0.5;

/// Logical content width of the `FixtureApp` window in `DrawShots`.
pub const FIXTURE_CONTENT_WIDTH: f32 = 420.0;

/// Logical content height of the `FixtureApp` window in `DrawShots`.
pub const FIXTURE_CONTENT_HEIGHT: f32 = 340.0;

/// Logical titlebar height of the `FixtureApp` window in `DrawShots`.
pub const FIXTURE_TITLEBAR_HEIGHT: f32 = 28.0;

/// Total logical height of the `FixtureApp` window (`titlebar + content`).
pub const FIXTURE_WINDOW_HEIGHT: f32 = FIXTURE_TITLEBAR_HEIGHT + FIXTURE_CONTENT_HEIGHT;

/// Corner radius of the `FixtureApp` rounded window frame.
pub const FIXTURE_CORNER_RADIUS: f32 = 10.0;

/// Default backing scale factor (`2x` HiDPI) matching `DrawShots.swift`.
pub const DEFAULT_SHOT_SCALE: f32 = 2.0;

/// Canonical `DrawShotsCommand` scene dimensions (`960 x 600` logical points).
pub const DEFAULT_SCENE_SIZE: ShotSize = ShotSize::new(960.0, 600.0);

/// Canonical top-left placement of `FixtureWindow` inside a `960 x 600` scene.
pub const DEFAULT_FIXTURE_ORIGIN: ShotPoint = ShotPoint::new(270.0, 120.0);

/// Freefall canopy orange in light mode (`#FF6233`).
const CANOPY_LIGHT: [u8; 4] = [0xFF, 0x62, 0x33, 0xFF];

/// Freefall canopy orange in dark mode (`#FF7246`).
const CANOPY_DARK: [u8; 4] = [0xFF, 0x72, 0x46, 0xFF];

/// Freefall stratos deep navy (`#0E1222`) used at the bottom-trailing corner of dark scenes.
const STRATOS_DARK: [u8; 4] = [0x0E, 0x12, 0x22, 0xFF];

/// macOS traffic-light button RGB colors from `FixtureWindow`.
const TRAFFIC_LIGHTS: [[u8; 4]; 3] = [
    [255, 94, 87, 255],  // close  (1.00, 0.37, 0.34)
    [255, 189, 46, 255], // min    (1.00, 0.74, 0.18)
    [41, 201, 64, 255],  // zoom   (0.16, 0.79, 0.25)
];

// ============================================================================
// Errors & Basic Geometry
// ============================================================================

/// Errors produced by offscreen shot rendering, frame reporting, or PNG I/O.
#[derive(Debug, Error)]
pub enum DrawShotsError {
    #[error("invalid offscreen canvas dimensions: {width}x{height} at scale {scale}")]
    InvalidDimensions { width: u32, height: u32, scale: f32 },
    #[error("failed to encode PNG: {0}")]
    PngEncode(String),
    #[error("failed to decode PNG: {0}")]
    PngDecode(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// 2D point in logical scene coordinates (origin top-left, Y downward).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ShotPoint {
    pub x: f32,
    pub y: f32,
}

impl ShotPoint {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    pub const fn as_tuple(self) -> (f32, f32) {
        (self.x, self.y)
    }
}

impl From<(f32, f32)> for ShotPoint {
    fn from((x, y): (f32, f32)) -> Self {
        Self { x, y }
    }
}

/// 2D logical dimensions (width, height).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ShotSize {
    pub width: f32,
    pub height: f32,
}

impl ShotSize {
    pub const fn new(width: f32, height: f32) -> Self {
        Self { width, height }
    }

    /// Computes raster pixel dimensions `(w, h)` for a backing `scale`, returning `None`
    /// if dimensions or scale are non-finite or non-positive.
    pub fn pixel_dimensions(self, scale: f32) -> Option<(u32, u32)> {
        if !self.width.is_finite()
            || !self.height.is_finite()
            || !scale.is_finite()
            || self.width <= 0.0
            || self.height <= 0.0
            || scale <= 0.0
        {
            return None;
        }
        let pw = (self.width * scale).round();
        let ph = (self.height * scale).round();
        if pw < 1.0 || ph < 1.0 || pw > 16_384.0 || ph > 16_384.0 {
            return None;
        }
        Some((pw as u32, ph as u32))
    }
}

impl From<(f32, f32)> for ShotSize {
    fn from((width, height): (f32, f32)) -> Self {
        Self { width, height }
    }
}

/// Axis-aligned rectangle in logical coordinates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ShotRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl ShotRect {
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub fn max_x(self) -> f32 {
        self.x + self.width
    }

    pub fn max_y(self) -> f32 {
        self.y + self.height
    }

    pub fn mid_x(self) -> f32 {
        self.x + self.width * 0.5
    }

    pub fn mid_y(self) -> f32 {
        self.y + self.height * 0.5
    }
}

/// Converts a content-local `(x, y)` inside `FixtureApp` into scene coordinates,
/// accounting for `window_origin` and the `28 pt` titlebar offset.
pub fn fixture_point(window_origin: ShotPoint, x: f32, y: f32) -> ShotPoint {
    ShotPoint::new(
        window_origin.x + x,
        window_origin.y + FIXTURE_TITLEBAR_HEIGHT + y,
    )
}

/// Converts a content-local rectangle inside `FixtureApp` into scene coordinates.
pub fn fixture_rect(window_origin: ShotPoint, x: f32, y: f32, width: f32, height: f32) -> ShotRect {
    let origin = fixture_point(window_origin, x, y);
    ShotRect::new(origin.x, origin.y, width, height)
}

// ============================================================================
// Part 1: Shots.swift — Isolation, CLI Routing, Sample State, Visual Effects
// ============================================================================

/// In-memory throwaway key-value store matching `UserDefaults(suiteName:)` isolation in
/// `Shots.swift` and `MemoryDefaults` in `ShotsSettingsTests.swift`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemorySettingsStore {
    suite: String,
    values: BTreeMap<String, String>,
}

impl MemorySettingsStore {
    /// Creates an empty in-memory store bound to `suite`.
    pub fn new(suite: impl Into<String>) -> Self {
        Self {
            suite: suite.into(),
            values: BTreeMap::new(),
        }
    }

    /// Returns the suite name identifying this store.
    pub fn suite(&self) -> &str {
        &self.suite
    }

    /// Reads a stored value for `key`.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(String::as_str)
    }

    /// Writes `value` under `key` strictly inside this store.
    pub fn set(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.values.insert(key.into(), value.into());
    }

    /// Removes `key` from this store.
    pub fn remove(&mut self, key: &str) -> Option<String> {
        self.values.remove(key)
    }

    /// Clears all entries (equivalent to `removePersistentDomain(forName:)`).
    pub fn clear(&mut self) {
        self.values.clear();
    }

    /// Returns `true` when no keys are stored.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Number of stored keys.
    pub fn len(&self) -> usize {
        self.values.len()
    }
}

/// Active isolation state produced by [`isolate_settings`].
///
/// Ensures `--shot` runs never touch the user's real settings store and never write
/// sample tasks to persisted history (`history_enabled == false`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShotSettingsIsolation {
    pub store: MemorySettingsStore,
    pub history_enabled: bool,
}

impl ShotSettingsIsolation {
    /// Verifies that this isolated store uses a throwaway suite distinct from `app_bundle_id`
    /// and has history persistence disabled.
    pub fn is_isolated_from(&self, app_bundle_id: &str) -> bool {
        self.store.suite() != app_bundle_id && !self.history_enabled
    }
}

/// Redirects shot settings to a throwaway store and disables history persistence
/// (`Shots.isolateSettings(store:)`).
///
/// When `given` is `None`, creates a fresh cleared store under [`SHOTS_SUITE`].
/// When `given` is `Some(store)`, uses that caller-provided in-memory store directly
/// without wiping its existing values (mirroring `if given == nil { removePersistentDomain }`).
pub fn isolate_settings(given: Option<MemorySettingsStore>) -> ShotSettingsIsolation {
    let store = match given {
        Some(custom) => custom,
        None => {
            let mut default_store = MemorySettingsStore::new(SHOTS_SUITE);
            default_store.clear();
            default_store
        }
    };
    ShotSettingsIsolation {
        store,
        history_enabled: false,
    }
}

/// Appearance theme parsed from `--theme light|dark`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShotTheme {
    #[default]
    Light,
    Dark,
}

impl ShotTheme {
    /// Parses a CLI `--theme` value (`"dark"` -> [`Self::Dark`], anything else -> [`Self::Light`]).
    pub fn parse(raw: &str) -> Self {
        if raw.trim().eq_ignore_ascii_case("dark") {
            Self::Dark
        } else {
            Self::Light
        }
    }

    pub const fn is_dark(self) -> bool {
        matches!(self, Self::Dark)
    }
}

/// Maps a `--shot onboarding-<name>` suffix to its [`OnboardingStep`], preserving legacy
/// aliases (`"modes"`, `"try"`, `"model"`) from `OnboardingRender.step(named:)`.
pub fn resolve_onboarding_shot_step(suffix: &str) -> OnboardingStep {
    match suffix.trim() {
        "share" => OnboardingStep::Share,
        "permissions" => OnboardingStep::Permissions,
        "voice" => OnboardingStep::Voice,
        "modes" | "try" | "practice" => OnboardingStep::Practice,
        _ => OnboardingStep::Agent, // "", "agent", "model", or unknown
    }
}

/// Logical window target selected by `--shot <NAME>`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ShotTarget {
    Popover,
    PopoverDemo,
    PopoverLiveError,
    Onboarding(OnboardingStep),
    Settings,
    History,
    Disclosure,
    Custom(String),
}

impl ShotTarget {
    /// Parses a `--shot` window name matching `Shots.run(name:argv:)`.
    pub fn parse(name: &str) -> Self {
        match name {
            "popover" => Self::Popover,
            "popover-demo" => Self::PopoverDemo,
            "popover-live-error" => Self::PopoverLiveError,
            "settings" => Self::Settings,
            "history" => Self::History,
            "disclosure" => Self::Disclosure,
            _ if name == "onboarding" => Self::Onboarding(OnboardingStep::Agent),
            _ if name.starts_with("onboarding-") => {
                let suffix = name["onboarding".len()..].trim_start_matches('-');
                Self::Onboarding(resolve_onboarding_shot_step(suffix))
            }
            other => Self::Custom(other.to_owned()),
        }
    }

    /// Returns `true` for any popover variant (`popover`, `popover-demo`, `popover-live-error`).
    pub const fn is_popover(&self) -> bool {
        matches!(
            self,
            Self::Popover | Self::PopoverDemo | Self::PopoverLiveError
        )
    }
}

/// Parsed CLI parameters for a `--shot` invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShotCliArgs {
    pub name: String,
    pub target: ShotTarget,
    pub theme: ShotTheme,
    pub frame_file: Option<PathBuf>,
}

impl ShotCliArgs {
    /// Parses `--shot <NAME> [--theme light|dark] [--frame-file PATH]` from a full argv slice.
    pub fn parse_argv(argv: &[String]) -> Option<Self> {
        let shot_idx = argv.iter().position(|arg| arg == "--shot")?;
        let name = argv.get(shot_idx + 1)?;
        Some(Self::from_name_and_argv(name, argv))
    }

    /// Builds [`ShotCliArgs`] given an already-extracted `name` and optional flags in `argv`.
    pub fn from_name_and_argv(name: &str, argv: &[String]) -> Self {
        let mut theme = None;
        let mut frame_file = None;
        for (i, arg) in argv.iter().enumerate() {
            if theme.is_none() && arg == "--theme" {
                theme = argv.get(i + 1).map(|v| ShotTheme::parse(v));
            } else if frame_file.is_none() && arg == "--frame-file" {
                frame_file = argv.get(i + 1).map(PathBuf::from);
            }
            if theme.is_some() && frame_file.is_some() {
                break;
            }
        }

        Self {
            name: name.to_owned(),
            target: ShotTarget::parse(name),
            theme: theme.unwrap_or(ShotTheme::Light),
            frame_file,
        }
    }
}

/// Window presentation chrome metadata matching `Shots.run` + `AppWindows.make`.
#[derive(Debug, Clone, PartialEq)]
pub struct ShotWindowChrome {
    pub title: String,
    pub borderless: bool,
    pub opaque: bool,
    pub corner_radius: f32,
    pub border_width: f32,
    pub transparent_titlebar: bool,
    pub title_hidden: bool,
    pub full_size_content_view: bool,
    pub floating: bool,
    pub joins_all_spaces: bool,
    pub fullscreen_auxiliary: bool,
}

/// Returns the canonical window chrome for `target` matching `Shots.swift` & `AppWindows`.
pub fn chrome_for_target(target: &ShotTarget) -> ShotWindowChrome {
    match target {
        ShotTarget::Popover | ShotTarget::PopoverDemo | ShotTarget::PopoverLiveError => {
            ShotWindowChrome {
                title: "Freefall".to_owned(),
                borderless: true,
                opaque: false,
                corner_radius: POPOVER_CORNER_RADIUS,
                border_width: POPOVER_BORDER_WIDTH,
                transparent_titlebar: true,
                title_hidden: true,
                full_size_content_view: false,
                floating: true,
                joins_all_spaces: true,
                fullscreen_auxiliary: true,
            }
        }
        ShotTarget::Onboarding(_) => ShotWindowChrome {
            title: "Freefall".to_owned(),
            borderless: false,
            opaque: true,
            corner_radius: 12.0,
            border_width: 0.0,
            transparent_titlebar: true,
            title_hidden: true,
            full_size_content_view: true,
            floating: true,
            joins_all_spaces: true,
            fullscreen_auxiliary: true,
        },
        ShotTarget::Settings => ShotWindowChrome {
            title: "Settings".to_owned(),
            borderless: false,
            opaque: true,
            corner_radius: 12.0,
            border_width: 0.0,
            transparent_titlebar: true,
            title_hidden: true,
            full_size_content_view: true,
            floating: true,
            joins_all_spaces: true,
            fullscreen_auxiliary: true,
        },
        ShotTarget::History => ShotWindowChrome {
            title: "History".to_owned(),
            borderless: false,
            opaque: true,
            corner_radius: 12.0,
            border_width: 0.0,
            transparent_titlebar: true,
            title_hidden: true,
            full_size_content_view: true,
            floating: true,
            joins_all_spaces: true,
            fullscreen_auxiliary: true,
        },
        ShotTarget::Disclosure => ShotWindowChrome {
            title: "What Freefall sends".to_owned(),
            borderless: false,
            opaque: true,
            corner_radius: 12.0,
            border_width: 0.0,
            transparent_titlebar: false,
            title_hidden: false,
            full_size_content_view: false,
            floating: true,
            joins_all_spaces: true,
            fullscreen_auxiliary: true,
        },
        ShotTarget::Custom(_) => ShotWindowChrome {
            title: "Freefall".to_owned(),
            borderless: false,
            opaque: true,
            corner_radius: 12.0,
            border_width: 0.0,
            transparent_titlebar: false,
            title_hidden: false,
            full_size_content_view: false,
            floating: true,
            joins_all_spaces: true,
            fullscreen_auxiliary: true,
        },
    }
}

/// Formats a shot window report line (`"window <id> <x>,<y>,<w>,<h>"`) converting from
/// AppKit bottom-left origin to top-left display coordinates (`mainH - f.maxY`),
/// matching `Shots.swift` lines 69-76.
pub fn format_window_frame_appkit(
    window_number: u64,
    frame: ShotRect,
    main_display_height: f32,
) -> String {
    let top_y = main_display_height - frame.max_y();
    format!(
        "window {} {:.0},{:.0},{:.0},{:.0}",
        window_number, frame.x, top_y, frame.width, frame.height
    )
}

/// Formats a shot window report line directly from top-left screen coordinates (Win32 / Quartz).
pub fn format_window_frame_top_left(window_number: u64, frame: ShotRect) -> String {
    format!(
        "window {} {:.0},{:.0},{:.0},{:.0}",
        window_number, frame.x, frame.y, frame.width, frame.height
    )
}

/// Writes the shot window identifier to `--frame-file` in UTF-8 (`Shots.swift` line 74).
pub fn write_frame_file(path: &Path, window_number: u64) -> Result<(), DrawShotsError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, window_number.to_string())?;
    Ok(())
}

/// Connection status represented in [`SampleShotState`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleConnectionStatus {
    #[default]
    Connected,
    Off,
}

/// Companion idle/waiting label represented in [`SampleShotState`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleBuddyLabel {
    #[default]
    Waiting,
    Working,
    Idle,
}

/// Sign-in state for ChatGPT/Codex CLI represented in [`SampleShotState`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleChatGptSignIn {
    #[default]
    Missing,
    ChatGpt,
}

/// In-memory sample application state mirroring `Shots.sample()` (never persisted to disk).
#[derive(Debug, Clone, PartialEq)]
pub struct SampleShotState {
    pub provider: String,
    pub model: String,
    pub status: SampleConnectionStatus,
    pub label: SampleBuddyLabel,
    pub mode: String,
    pub brain_session: String,
    pub key_is_saved: bool,
    pub chatgpt_sign_in: SampleChatGptSignIn,
    pub live_error: Option<String>,
    pub tasks: Vec<HistoryTaskRecord>,
    pub onboarding_flow: Option<OnboardingFlow>,
}

impl SampleShotState {
    /// Applies target-specific mutations from `Shots.run(name:argv:)` (`popover-demo`,
    /// `popover-live-error`, `onboarding-*`).
    pub fn apply_target(&mut self, target: &ShotTarget) {
        match target {
            ShotTarget::PopoverLiveError => {
                self.live_error = Some(LIVE_KEY_ERROR_MESSAGE.to_owned());
            }
            ShotTarget::PopoverDemo => {
                self.provider = "Demo".to_owned();
                self.model = "demo".to_owned();
                self.status = SampleConnectionStatus::Off;
                self.tasks.clear();
                self.chatgpt_sign_in = SampleChatGptSignIn::ChatGpt;
                self.key_is_saved = false;
            }
            ShotTarget::Onboarding(step) => {
                self.onboarding_flow = Some(OnboardingFlow::walked(*step));
            }
            _ => {}
        }
    }
}

/// Helper matching `Shots.sample()`'s local `step(...)` constructor.
fn sample_step(
    id: &str,
    line: &str,
    text: &str,
    status: HistoryStepStatus,
    clocks: Option<[f64; 6]>,
    waited_ms: Option<f64>,
) -> HistoryStep {
    let six = match clocks {
        Some([see, send, think, act, app, check]) => SixClocks {
            see_ms: Some(see),
            send_ms: Some(send),
            think_ms: Some(think),
            act_ms: Some(act),
            app_ms: Some(app),
            check_ms: Some(check),
            waited_ms,
        },
        None => SixClocks {
            waited_ms,
            ..SixClocks::default()
        },
    };
    HistoryStep {
        id: id.to_owned(),
        line: line.to_owned(),
        text: text.to_owned(),
        status,
        ok: true,
        via: String::new(),
        clocks: six,
    }
}

/// Builds the canonical 5-task design-mock sample state (`Shots.sample()`),
/// anchored to `now_unix_ms` so relative timestamps are deterministic in tests.
pub fn build_sample_state(now_unix_ms: i64) -> SampleShotState {
    let ms = |delta_secs: f64| -> i64 {
        now_unix_ms.saturating_add((delta_secs * 1000.0).round() as i64)
    };

    let current = HistoryTaskRecord {
        id: "9".to_owned(),
        run: Some(format!("{SHOT_BRAIN_SESSION}/9")),
        title: "Search for Jev".to_owned(),
        state: HistoryTaskState::Active,
        started_unix_ms: ms(-6.0),
        ended_unix_ms: None,
        mode: "background".to_owned(),
        notes: Vec::new(),
        steps: vec![
            sample_step(
                "c1",
                "say \"search for Jev\"",
                "Heard \"search for Jev\"",
                HistoryStepStatus::Done,
                Some([120.0, 60.0, 520.0, 40.0, 80.0, 80.0]),
                None,
            ),
            sample_step(
                "c2",
                "click 712 116",
                "Clicked the search field",
                HistoryStepStatus::Done,
                Some([90.0, 40.0, 610.0, 60.0, 210.0, 130.0]),
                None,
            ),
            sample_step(
                "c3",
                "type \"Jev\"",
                "Typed \"Jev\"",
                HistoryStepStatus::Done,
                Some([80.0, 40.0, 430.0, 90.0, 120.0, 80.0]),
                None,
            ),
            sample_step(
                "c4",
                "click 852 116",
                "Press Search",
                HistoryStepStatus::Waiting,
                None,
                None,
            ),
            sample_step(
                "c5",
                "done \"Check the results\"",
                "Check the results",
                HistoryStepStatus::Todo,
                None,
                None,
            ),
        ],
    };

    let t1 = HistoryTaskRecord {
        id: "8".to_owned(),
        run: None,
        title: "Search for Jev".to_owned(),
        state: HistoryTaskState::Done,
        started_unix_ms: ms(-600.0),
        ended_unix_ms: Some(ms(-591.6)),
        mode: "background".to_owned(),
        notes: vec![
            "Typed Jev in Directory and pressed Search after the 3 s confirm. One result, Jev Lindqvist."
                .to_owned(),
        ],
        steps: vec![
            sample_step(
                "a1",
                "click 712 116",
                "Clicked the search field",
                HistoryStepStatus::Done,
                Some([90.0, 40.0, 610.0, 120.0, 180.0, 100.0]),
                None,
            ),
            sample_step(
                "a2",
                "type \"Jev\"",
                "Typed into the field",
                HistoryStepStatus::Done,
                Some([80.0, 40.0, 430.0, 90.0, 120.0, 80.0]),
                None,
            ),
            sample_step(
                "a3",
                "click 852 116",
                "Pressed Search",
                HistoryStepStatus::Done,
                Some([90.0, 40.0, 410.0, 3260.0, 120.0, 100.0]),
                Some(3000.0),
            ),
            sample_step(
                "a4",
                "check \"Results for Jev\"",
                "Confirmed one result",
                HistoryStepStatus::Done,
                Some([60.0, 30.0, 300.0, 0.0, 0.0, 70.0]),
                None,
            ),
        ],
    };

    let t2 = HistoryTaskRecord {
        id: "7".to_owned(),
        run: None,
        title: "Rename the Q4 deck in Finder".to_owned(),
        state: HistoryTaskState::Done,
        started_unix_ms: ms(-7200.0),
        ended_unix_ms: Some(ms(-7186.0)),
        mode: "background".to_owned(),
        notes: Vec::new(),
        steps: Vec::new(),
    };

    let t3 = HistoryTaskRecord {
        id: "6".to_owned(),
        run: None,
        title: "Find the Kitehouse invoice in Mail".to_owned(),
        state: HistoryTaskState::Done,
        started_unix_ms: ms(-14400.0),
        ended_unix_ms: Some(ms(-14378.0)),
        mode: "dry-run".to_owned(),
        notes: Vec::new(),
        steps: Vec::new(),
    };

    let t4 = HistoryTaskRecord {
        id: "5".to_owned(),
        run: None,
        title: "Book Thursday 3 pm with Sam".to_owned(),
        state: HistoryTaskState::Stopped,
        started_unix_ms: ms(-90000.0),
        ended_unix_ms: Some(ms(-89991.0)),
        mode: "background".to_owned(),
        notes: Vec::new(),
        steps: Vec::new(),
    };

    SampleShotState {
        provider: "OpenAI".to_owned(),
        model: "gpt-6-luna".to_owned(),
        status: SampleConnectionStatus::Connected,
        label: SampleBuddyLabel::Waiting,
        mode: "background".to_owned(),
        brain_session: SHOT_BRAIN_SESSION.to_owned(),
        key_is_saved: true,
        chatgpt_sign_in: SampleChatGptSignIn::Missing,
        live_error: None,
        tasks: vec![current, t1, t2, t3, t4],
        onboarding_flow: None,
    }
}

/// Complete prepared shot session ready to be rendered into a window or offscreen buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedShotSession {
    pub cli: ShotCliArgs,
    pub isolation: ShotSettingsIsolation,
    pub state: SampleShotState,
    pub chrome: ShotWindowChrome,
}

/// Runs the pure setup portion of `Shots.run(name:argv:)`: isolates settings, builds
/// sample state, applies target-specific overrides, and resolves window chrome.
pub fn prepare_shot_session(
    cli: ShotCliArgs,
    now_unix_ms: i64,
    store: Option<MemorySettingsStore>,
) -> PreparedShotSession {
    let isolation = isolate_settings(store);
    let mut state = build_sample_state(now_unix_ms);
    state.apply_target(&cli.target);
    let chrome = chrome_for_target(&cli.target);
    PreparedShotSession {
        cli,
        isolation,
        state,
        chrome,
    }
}

/// Platform-neutral translucent material tokens matching `VisualEffect` in `Shots.swift`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisualEffectMaterial {
    Popover,
    HudWindow,
    Sidebar,
    WindowBackground,
    Sheet,
    Menu,
}

/// Backdrop blending scope matching `NSVisualEffectView.BlendingMode`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisualEffectBlending {
    #[default]
    BehindWindow,
    WithinWindow,
}

/// Material activation state matching `NSVisualEffectView.State`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisualEffectState {
    #[default]
    Active,
    Inactive,
    FollowsWindowActiveState,
}

/// Clean-room representation of `struct VisualEffect: NSViewRepresentable` from `Shots.swift`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VisualEffectSpec {
    pub material: VisualEffectMaterial,
    pub blending: VisualEffectBlending,
    pub state: VisualEffectState,
}

impl VisualEffectSpec {
    /// Mirrors `Shots.swift`'s `VisualEffect(material:)` defaults (`behindWindow`, `active`).
    pub const fn behind_window_active(material: VisualEffectMaterial) -> Self {
        Self {
            material,
            blending: VisualEffectBlending::BehindWindow,
            state: VisualEffectState::Active,
        }
    }

    /// Resolves a translucent RGBA8 backdrop tint suitable for `tiny-skia` / `egui`
    /// software compositing in light or dark mode.
    pub const fn tint_rgba(self, dark: bool) -> [u8; 4] {
        let inactive_alpha_scale = matches!(self.state, VisualEffectState::Inactive);
        let [r, g, b, base_a] = match (self.material, dark) {
            (VisualEffectMaterial::Popover, true) => [0x1D, 0x1F, 0x26, 0xE6],
            (VisualEffectMaterial::Popover, false) => [0xFF, 0xFF, 0xFF, 0xEB],
            (VisualEffectMaterial::HudWindow, true) => [0x0D, 0x10, 0x17, 0xEC],
            (VisualEffectMaterial::HudWindow, false) => [0xF6, 0xF7, 0xF9, 0xEC],
            (VisualEffectMaterial::Sidebar, true) => [0x15, 0x18, 0x21, 0xE0],
            (VisualEffectMaterial::Sidebar, false) => [0xF2, 0xF3, 0xF5, 0xE6],
            (VisualEffectMaterial::WindowBackground, true) => [0x17, 0x19, 0x1F, 0xF2],
            (VisualEffectMaterial::WindowBackground, false) => [0xFF, 0xFF, 0xFF, 0xF5],
            (VisualEffectMaterial::Sheet, true) => [0x1C, 0x20, 0x29, 0xEE],
            (VisualEffectMaterial::Sheet, false) => [0xFC, 0xFC, 0xFD, 0xF0],
            (VisualEffectMaterial::Menu, true) => [0x1E, 0x21, 0x2A, 0xEA],
            (VisualEffectMaterial::Menu, false) => [0xFA, 0xFA, 0xFC, 0xEE],
        };
        let a = if inactive_alpha_scale {
            (base_a as u16 * 85 / 100) as u8
        } else {
            base_a
        };
        [r, g, b, a]
    }
}

// ============================================================================
// Part 2: DrawShots.swift — FixtureWindow, Scene, Offscreen Render & PNG I/O
// ============================================================================

/// Configuration for the plain macOS-style `FixtureApp` window frame (`FixtureWindow`).
#[derive(Debug, Clone, PartialEq)]
pub struct FixtureWindowSpec {
    pub title: String,
    pub dark: bool,
    pub content_width: f32,
    pub content_height: f32,
    pub titlebar_height: f32,
    pub corner_radius: f32,
}

impl Default for FixtureWindowSpec {
    fn default() -> Self {
        Self {
            title: "FixtureApp".to_owned(),
            dark: false,
            content_width: FIXTURE_CONTENT_WIDTH,
            content_height: FIXTURE_CONTENT_HEIGHT,
            titlebar_height: FIXTURE_TITLEBAR_HEIGHT,
            corner_radius: FIXTURE_CORNER_RADIUS,
        }
    }
}

impl FixtureWindowSpec {
    pub fn new(dark: bool) -> Self {
        Self {
            dark,
            ..Self::default()
        }
    }

    pub fn total_height(&self) -> f32 {
        self.titlebar_height + self.content_height
    }
}

/// Companion flight snapshot used inside [`DrawShotScene`] (`flight: (from, to, progress)`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DrawShotFlight {
    pub from: ShotPoint,
    pub to: ShotPoint,
    pub progress: f64,
}

/// Evaluated companion flight snapshot: `(tip_point, trail_samples, flight, sample_time_s)`.
pub type EvaluatedDrawShotFlight = (ShotPoint, Vec<(f32, f32, f32, f32)>, BuddyFlight, f64);

impl DrawShotFlight {
    pub const fn new(from: ShotPoint, to: ShotPoint, progress: f64) -> Self {
        Self { from, to, progress }
    }

    /// Plans the quadratic Bezier flight and evaluates `(tip_point, trail_samples, flight, sample_time_s)`.
    pub fn evaluate(&self) -> EvaluatedDrawShotFlight {
        let flight = BuddyFlight::plan(self.from.as_tuple(), self.to.as_tuple(), 0.0);
        let t = self.progress.clamp(0.0, 1.0) * flight.duration_s;
        let (px, py, _, _) = flight.pose(t);
        let trail = flight.trail(t);
        (ShotPoint::new(px, py), trail, flight, t)
    }
}

/// One offscreen drawing-layer screenshot specification (`DrawShots.Scene`).
#[derive(Debug, Clone, PartialEq)]
pub struct DrawShotScene {
    pub items: Vec<TimedAnnotation>,
    pub time: f64,
    pub hover: Option<String>,
    pub flight: Option<DrawShotFlight>,
    pub companion: Option<ShotPoint>,
    pub dark: bool,
    pub reduce_motion: bool,
    /// Optional caption on the rendered companion Drop (`Some("")` hides the pill,
    /// matching `DrawShots.swift`'s bare `BuddyView`).
    pub companion_caption: Option<String>,
}

impl Default for DrawShotScene {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            time: 3.0,
            hover: None,
            flight: None,
            companion: None,
            dark: false,
            reduce_motion: false,
            companion_caption: Some(String::new()),
        }
    }
}

impl DrawShotScene {
    /// Creates a new scene at default `time = 3.0` (fully drawn in).
    pub fn new(items: Vec<TimedAnnotation>) -> Self {
        Self {
            items,
            ..Self::default()
        }
    }

    pub fn with_time(mut self, time: f64) -> Self {
        self.time = time;
        self
    }

    pub fn with_hover(mut self, id: impl Into<String>) -> Self {
        self.hover = Some(id.into());
        self
    }

    pub fn with_flight(mut self, from: ShotPoint, to: ShotPoint, progress: f64) -> Self {
        self.flight = Some(DrawShotFlight::new(from, to, progress));
        self
    }

    pub fn with_companion(mut self, point: ShotPoint) -> Self {
        self.companion = Some(point);
        self
    }

    pub fn with_dark(mut self, dark: bool) -> Self {
        self.dark = dark;
        self
    }

    pub fn with_reduce_motion(mut self, reduce_motion: bool) -> Self {
        self.reduce_motion = reduce_motion;
        self
    }
}

/// Allocates a transparent offscreen `tiny-skia` pixmap at `size * scale` and invokes `draw`,
/// mirroring `DrawShots.render(_:size:scale:)`.
pub fn render_canvas<F>(size: ShotSize, scale: f32, draw: F) -> Result<Pixmap, DrawShotsError>
where
    F: FnOnce(&mut Pixmap, f32),
{
    let Some((pw, ph)) = size.pixel_dimensions(scale) else {
        return Err(DrawShotsError::InvalidDimensions {
            width: size.width.max(0.0).round() as u32,
            height: size.height.max(0.0).round() as u32,
            scale,
        });
    };
    let mut pixmap = Pixmap::new(pw, ph).ok_or(DrawShotsError::InvalidDimensions {
        width: pw,
        height: ph,
        scale,
    })?;
    draw(&mut pixmap, scale);
    Ok(pixmap)
}

/// Encodes `pixmap` as PNG bytes.
pub fn encode_png(pixmap: &Pixmap) -> Result<Vec<u8>, DrawShotsError> {
    pixmap
        .encode_png()
        .map_err(|err| DrawShotsError::PngEncode(err.to_string()))
}

/// Decodes PNG bytes into a premultiplied `tiny-skia` `Pixmap`.
pub fn decode_png(bytes: &[u8]) -> Result<Pixmap, DrawShotsError> {
    Pixmap::decode_png(bytes).map_err(|err| DrawShotsError::PngDecode(err.to_string()))
}

/// Writes `pixmap` as a PNG file to `path`, creating parent directories when missing
/// (`DrawShots.writePNG(_:to:)`).
pub fn write_png(pixmap: &Pixmap, path: &Path) -> Result<(), DrawShotsError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = encode_png(pixmap)?;
    std::fs::write(path, bytes)?;
    Ok(())
}

/// Loads a PNG file from `path`, returning `None` if missing or unreadable
/// (`DrawShots.loadPNG(_:)`).
pub fn load_png(path: &Path) -> Option<Pixmap> {
    try_load_png(path).ok()
}

/// Fallible PNG loader returning detailed I/O or decode errors.
pub fn try_load_png(path: &Path) -> Result<Pixmap, DrawShotsError> {
    let bytes = std::fs::read(path)?;
    decode_png(&bytes)
}

/// Renders a complete offscreen screenshot: diagonal desktop gradient, `FixtureApp` window
/// at `window_origin`, screen drawings at `scene.time`, and optional companion Drop / flight
/// trail (`DrawShots.scene(_:fixture:size:windowOrigin:scale:)`).
pub fn render_scene(
    scene: &DrawShotScene,
    fixture: Option<&Pixmap>,
    size: ShotSize,
    window_origin: ShotPoint,
    scale: f32,
) -> Result<Pixmap, DrawShotsError> {
    render_canvas(size, scale, |pixmap, s| {
        fill_desktop_gradient(pixmap, scene.dark);

        let fixture_spec = FixtureWindowSpec::new(scene.dark);
        render_fixture_window(pixmap, window_origin, &fixture_spec, fixture, s);

        let scene_ref = OverlaySceneRef::from_scene(scene);
        render_overlay_and_companion(pixmap, scene_ref, size, s);
    })
}

/// Renders screen drawings at `time` over `background` (or a neutral solid backdrop when
/// `background` is `None`), matching `DrawShots.composite(...)`.
#[allow(clippy::too_many_arguments)]
pub fn composite(
    items: &[TimedAnnotation],
    background: Option<&Pixmap>,
    size: ShotSize,
    time: f64,
    scale: f32,
    hover: Option<&str>,
    dark: bool,
    reduce_motion: bool,
) -> Result<Pixmap, DrawShotsError> {
    render_canvas(size, scale, |pixmap, s| {
        if let Some(bg) = background {
            let sx = pixmap.width() as f32 / bg.width().max(1) as f32;
            let sy = pixmap.height() as f32 / bg.height().max(1) as f32;
            let paint = PixmapPaint {
                opacity: 1.0,
                blend_mode: BlendMode::SourceOver,
                quality: FilterQuality::Bilinear,
            };
            pixmap.draw_pixmap(
                0,
                0,
                bg.as_ref(),
                &paint,
                Transform::from_scale(sx, sy),
                None,
            );
        } else {
            let v = if dark { 31 } else { 245 }; // white(0.12) vs white(0.96)
            pixmap.fill(Color::from_rgba8(v, v, v, 255));
        }

        let scene_ref = OverlaySceneRef {
            items,
            time,
            hover,
            flight: None,
            companion: None,
            dark,
            reduce_motion,
            companion_caption: Some(""),
        };
        render_overlay_and_companion(pixmap, scene_ref, size, s);
    })
}

/// Draws the macOS-style `FixtureApp` window frame (drop shadow, clipped rounded body,
/// titlebar with 3 traffic lights and centered title, optional fixture screenshot or
/// solid placeholder, and hairline stroke) at logical `origin` scaled by `render_scale`.
pub fn render_fixture_window(
    pixmap: &mut Pixmap,
    origin: ShotPoint,
    spec: &FixtureWindowSpec,
    content: Option<&Pixmap>,
    render_scale: f32,
) {
    let s = render_scale.max(0.25);
    let wx = origin.x * s;
    let wy = origin.y * s;
    let ww = spec.content_width * s;
    let title_h = spec.titlebar_height * s;
    let content_h = spec.content_height * s;
    let total_h = title_h + content_h;
    let radius = spec.corner_radius * s;

    // 1. Layered soft drop shadow approximating `.shadow(color: .black.opacity(0.28), radius: 18, y: 10)`
    for (spread, dy, alpha) in [
        (14.0_f32, 12.0_f32, 0.05_f32),
        (9.0_f32, 10.0_f32, 0.08_f32),
        (4.5_f32, 8.0_f32, 0.11_f32),
        (1.5_f32, 5.0_f32, 0.10_f32),
    ] {
        let sp = spread * s;
        if let Some(shadow) = rounded_rect_path(
            wx - sp,
            wy + dy * s - sp * 0.5,
            ww + sp * 2.0,
            total_h + sp * 1.5,
            radius + sp * 0.65,
        ) {
            let paint = paint_scaled([0, 0, 0, 255], alpha);
            pixmap.fill_path(
                &shadow,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }
    }

    // 2. Rounded-rect clip mask matching `.clipShape(RoundedRectangle(cornerRadius: 10))`
    let Some(frame_path) = rounded_rect_path(wx, wy, ww, total_h, radius) else {
        return;
    };
    let mut clip_mask = Mask::new(pixmap.width(), pixmap.height());
    if let Some(mask) = clip_mask.as_mut() {
        mask.fill_path(&frame_path, FillRule::Winding, true, Transform::identity());
    }

    // 3. Titlebar fill: dark white(0.20) = 51, light white(0.93) = 237
    if let Some(tb_rect) = Rect::from_xywh(wx, wy, ww, title_h) {
        let tb_v = if spec.dark { 51 } else { 237 };
        let tb_paint = solid_paint([tb_v, tb_v, tb_v, 255]);
        pixmap.fill_rect(
            tb_rect,
            &tb_paint,
            Transform::identity(),
            clip_mask.as_ref(),
        );
    }

    // 4. Traffic-light circles: 12 pt diameter, 8 pt spacing, 12 pt leading inset
    let dot_r = 6.0 * s;
    let dot_cy = wy + title_h * 0.5;
    for (idx, col) in TRAFFIC_LIGHTS.iter().enumerate() {
        let dot_cx = wx + (12.0 + 6.0 + idx as f32 * 20.0) * s;
        if let Some(circle) = PathBuilder::from_circle(dot_cx, dot_cy, dot_r) {
            let paint = solid_paint(*col);
            pixmap.fill_path(
                &circle,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                clip_mask.as_ref(),
            );
        }
    }

    // 5. Centered window title ("FixtureApp", 13 pt, dark white(0.85) vs light white(0.25))
    let title_fs = 13.0 * s;
    let title_w = measure_vector_text(&spec.title, title_fs);
    let title_v = if spec.dark { 217 } else { 64 };
    draw_vector_text(
        pixmap,
        &spec.title,
        wx + (ww - title_w) * 0.5,
        wy + (title_h - title_fs) * 0.5,
        title_fs,
        [title_v, title_v, title_v, 255],
    );

    // 6. Content area (420 x 340): scaled fixture image or solid placeholder
    let content_y = wy + title_h;
    if let Some(img) = content {
        let sx = ww / img.width().max(1) as f32;
        let sy = content_h / img.height().max(1) as f32;
        let xform = Transform::from_translate(wx, content_y).pre_scale(sx, sy);
        let paint = PixmapPaint {
            opacity: 1.0,
            blend_mode: BlendMode::SourceOver,
            quality: FilterQuality::Bilinear,
        };
        pixmap.draw_pixmap(0, 0, img.as_ref(), &paint, xform, clip_mask.as_ref());
    } else if let Some(body_rect) = Rect::from_xywh(wx, content_y, ww, content_h) {
        let body_v = if spec.dark { 38 } else { 255 }; // white(0.15) vs white
        let body_paint = solid_paint([body_v, body_v, body_v, 255]);
        pixmap.fill_rect(
            body_rect,
            &body_paint,
            Transform::identity(),
            clip_mask.as_ref(),
        );
    }

    // 7. Outer rounded hairline border (`Color.black.opacity(0.18), lineWidth: 0.5`)
    let border_paint = paint_scaled([0, 0, 0, 255], 0.18);
    let border_stroke = Stroke {
        width: (0.5 * s).max(0.5),
        ..Default::default()
    };
    pixmap.stroke_path(
        &frame_path,
        &border_paint,
        &border_stroke,
        Transform::identity(),
        None,
    );
}

// ============================================================================
// Internal Rendering Helpers
// ============================================================================

fn fill_desktop_gradient(pixmap: &mut Pixmap, dark: bool) {
    let (start_rgba, end_rgba) = if dark {
        // [Color(white: 0.16), Theme.Palette.stratos]
        ([41, 41, 41, 255], STRATOS_DARK)
    } else {
        // [Color(red: 0.80, green: 0.86, blue: 0.95), Color(red: 0.97, green: 0.84, blue: 0.75)]
        ([204, 219, 242, 255], [247, 214, 191, 255])
    };
    let w = pixmap.width() as f32;
    let h = pixmap.height() as f32;
    let stops = vec![
        GradientStop::new(
            0.0,
            Color::from_rgba8(start_rgba[0], start_rgba[1], start_rgba[2], start_rgba[3]),
        ),
        GradientStop::new(
            1.0,
            Color::from_rgba8(end_rgba[0], end_rgba[1], end_rgba[2], end_rgba[3]),
        ),
    ];
    let mut paint = Paint::default();
    if let Some(shader) = LinearGradient::new(
        Point::from_xy(0.0, 0.0),
        Point::from_xy(w, h),
        stops,
        SpreadMode::Pad,
        Transform::identity(),
    ) {
        paint.shader = shader;
    } else {
        paint.set_color_rgba8(start_rgba[0], start_rgba[1], start_rgba[2], start_rgba[3]);
    }
    if let Some(full) = Rect::from_xywh(0.0, 0.0, w, h) {
        pixmap.fill_rect(full, &paint, Transform::identity(), None);
    }
}

struct OverlaySceneRef<'a> {
    items: &'a [TimedAnnotation],
    time: f64,
    hover: Option<&'a str>,
    flight: Option<DrawShotFlight>,
    companion: Option<ShotPoint>,
    dark: bool,
    reduce_motion: bool,
    companion_caption: Option<&'a str>,
}

impl<'a> OverlaySceneRef<'a> {
    fn from_scene(scene: &'a DrawShotScene) -> Self {
        Self {
            items: &scene.items,
            time: scene.time,
            hover: scene.hover.as_deref(),
            flight: scene.flight,
            companion: scene.companion,
            dark: scene.dark,
            reduce_motion: scene.reduce_motion,
            companion_caption: scene.companion_caption.as_deref(),
        }
    }
}

fn render_overlay_and_companion(
    target: &mut Pixmap,
    scene: OverlaySceneRef<'_>,
    logical_size: ShotSize,
    scale: f32,
) {
    let has_content =
        !scene.items.is_empty() || scene.flight.is_some() || scene.companion.is_some();
    if !has_content {
        return;
    }

    if (scale - 1.0).abs() < 1e-3 {
        draw_logical_overlay(target, scene);
        return;
    }

    let Some((lw, lh)) = logical_size.pixel_dimensions(1.0) else {
        return;
    };
    let Some(mut overlay) = Pixmap::new(lw, lh) else {
        return;
    };
    draw_logical_overlay(&mut overlay, scene);

    let sx = target.width() as f32 / lw as f32;
    let sy = target.height() as f32 / lh as f32;
    let paint = PixmapPaint {
        opacity: 1.0,
        blend_mode: BlendMode::SourceOver,
        quality: FilterQuality::Bilinear,
    };
    target.draw_pixmap(
        0,
        0,
        overlay.as_ref(),
        &paint,
        Transform::from_scale(sx, sy),
        None,
    );
}

fn draw_logical_overlay(pixmap: &mut Pixmap, scene: OverlaySceneRef<'_>) {
    // 1. Timed screen-drawing annotations (honoring reduce_motion by completing draw-in)
    let needs_adjust = scene.reduce_motion
        && scene.items.iter().any(|item| {
            !item.is_expired(scene.time)
                && scene.time >= item.created_s
                && scene.time - item.created_s < ANNOTATION_DRAW_IN_S
        });
    if needs_adjust {
        let adjusted: Vec<TimedAnnotation> = scene
            .items
            .iter()
            .cloned()
            .map(|mut item| {
                if !item.is_expired(scene.time)
                    && scene.time >= item.created_s
                    && scene.time - item.created_s < ANNOTATION_DRAW_IN_S
                {
                    let shift = ANNOTATION_DRAW_IN_S + 0.05;
                    item.created_s -= shift;
                    item.duration_s += shift;
                }
                item
            })
            .collect();
        render_timed_annotations(pixmap, &adjusted, (0, 0), scene.time);
    } else {
        render_timed_annotations(pixmap, scene.items, (0, 0), scene.time);
    }

    // 2. Hover close affordance (`hover: String?` in DrawShots.Scene)
    if let Some(hovered_id) = scene.hover
        && let Some(item) = scene
            .items
            .iter()
            .find(|item| item.annotation.id == hovered_id && item.opacity(scene.time) > 0.01)
    {
        draw_hover_close_button(pixmap, &item.annotation.shape, scene.dark);
    }

    // 3. Companion flight trail + Drop (`flight` or `companion` in DrawShots.Scene)
    let canopy = if scene.dark {
        CANOPY_DARK
    } else {
        CANOPY_LIGHT
    };

    if let Some(flight_spec) = scene.flight {
        let (tip, trail, _flight, _t) = flight_spec.evaluate();
        for (px, py, diameter, alpha) in trail {
            let r = (diameter * 0.5).max(0.75);
            if let Some(dot) = PathBuilder::from_circle(px, py, r) {
                let paint = paint_scaled(canopy, alpha);
                pixmap.fill_path(&dot, &paint, FillRule::Winding, Transform::identity(), None);
            }
        }
        let mut buddy = BuddyState::new(tip.x, tip.y, 0.0);
        buddy.mode = BuddyMode::Working;
        buddy.caption = scene.companion_caption.map(str::to_owned);
        render_buddy(pixmap, &buddy, (0, 0), scene.time);
    } else if let Some(pos) = scene.companion {
        let mut buddy = BuddyState::new(pos.x, pos.y, 0.0);
        buddy.mode = BuddyMode::Working;
        buddy.caption = scene.companion_caption.map(str::to_owned);
        render_buddy(pixmap, &buddy, (0, 0), scene.time);
    }
}

fn draw_hover_close_button(pixmap: &mut Pixmap, shape: &OverlayShape, dark: bool) {
    let (raw_x, raw_y) = match shape {
        OverlayShape::Box { x, y, width, .. } => (*x + *width, *y),
        OverlayShape::Circle { cx, cy, radius } => (*cx + *radius * 0.707, *cy - *radius * 0.707),
        OverlayShape::Ellipse { cx, cy, rx, ry } => (*cx + *rx * 0.707, *cy - *ry * 0.707),
        OverlayShape::Arrow {
            from_x,
            from_y,
            to_x,
            to_y,
        } => (from_x.max(*to_x), from_y.min(*to_y)),
        OverlayShape::Step { x, y, .. } => (*x + 12.0, *y - 12.0),
    };

    let w = pixmap.width() as f32;
    let h = pixmap.height() as f32;
    let cx = raw_x.clamp(12.0, (w - 12.0).max(12.0));
    let cy = raw_y.clamp(12.0, (h - 12.0).max(12.0));
    let r = 9.0_f32;

    if let Some(bg) = PathBuilder::from_circle(cx, cy, r) {
        let fill = if dark {
            solid_paint([0x24, 0x28, 0x34, 0xF5])
        } else {
            solid_paint([0xFF, 0xFF, 0xFF, 0xF5])
        };
        pixmap.fill_path(&bg, &fill, FillRule::Winding, Transform::identity(), None);

        let rim = paint_scaled(companion::STRIKE_ORANGE, 0.9);
        let rim_stroke = Stroke {
            width: 1.2,
            ..Default::default()
        };
        pixmap.stroke_path(&bg, &rim, &rim_stroke, Transform::identity(), None);
    }

    let arm = 3.2_f32;
    let mut pb = PathBuilder::new();
    pb.move_to(cx - arm, cy - arm);
    pb.line_to(cx + arm, cy + arm);
    pb.move_to(cx + arm, cy - arm);
    pb.line_to(cx - arm, cy + arm);
    if let Some(cross) = pb.finish() {
        let fg = if dark {
            solid_paint([0xF3, 0xF5, 0xF8, 0xFF])
        } else {
            solid_paint([0x15, 0x17, 0x1C, 0xFF])
        };
        let stroke = Stroke {
            width: 1.6,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            ..Default::default()
        };
        pixmap.stroke_path(&cross, &fg, &stroke, Transform::identity(), None);
    }
}

fn solid_paint(rgba: [u8; 4]) -> Paint<'static> {
    let mut paint = Paint::default();
    paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
    paint.anti_alias = true;
    paint
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overlay::OverlayAnnotation;

    fn sample_box_item(id: &str) -> TimedAnnotation {
        let ann =
            OverlayAnnotation::strike_box(id, 604.0, 206.0, 66.0, 24.0).with_label("Click Search");
        TimedAnnotation::with_default_duration(ann, 0.0)
    }

    fn count_diff_pixels(a: &Pixmap, b: &Pixmap) -> usize {
        assert_eq!(a.width(), b.width());
        assert_eq!(a.height(), b.height());
        a.data()
            .as_chunks::<4>()
            .0
            .iter()
            .zip(b.data().as_chunks::<4>().0.iter())
            .filter(|(pa, pb)| pa != pb)
            .count()
    }

    // --- Shots.swift regression & behavior tests ---

    #[test]
    fn shots_never_write_the_users_settings() {
        let app_bundle_id = "ai.freefall.app";
        assert_eq!(SHOTS_SUITE, "ai.freefall.app.shots");
        assert_ne!(SHOTS_SUITE, app_bundle_id);

        let user_store = MemorySettingsStore::new(app_bundle_id);
        let mut isolated =
            isolate_settings(Some(MemorySettingsStore::new("freefall.tests.memory")));
        assert!(isolated.is_isolated_from(app_bundle_id));
        assert!(!isolated.history_enabled);

        isolated.store.set("provider", "Demo");
        assert_eq!(isolated.store.get("provider"), Some("Demo"));
        assert_eq!(user_store.get("provider"), None);
    }

    #[test]
    fn isolate_settings_default_uses_clean_shots_suite() {
        let isolated = isolate_settings(None);
        assert_eq!(isolated.store.suite(), SHOTS_SUITE);
        assert!(isolated.store.is_empty());
        assert!(!isolated.history_enabled);
    }

    #[test]
    fn cli_parsing_handles_theme_frame_file_and_targets() {
        let argv: Vec<String> = [
            "FreefallApp",
            "--shot",
            "popover-live-error",
            "--theme",
            "dark",
            "--frame-file",
            "out/win.id",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();

        let cli = ShotCliArgs::parse_argv(&argv).expect("should parse --shot");
        assert_eq!(cli.name, "popover-live-error");
        assert_eq!(cli.target, ShotTarget::PopoverLiveError);
        assert_eq!(cli.theme, ShotTheme::Dark);
        assert_eq!(cli.frame_file, Some(PathBuf::from("out/win.id")));
        assert!(cli.target.is_popover());
    }

    #[test]
    fn onboarding_shot_target_supports_legacy_and_current_step_names() {
        assert_eq!(
            ShotTarget::parse("onboarding"),
            ShotTarget::Onboarding(OnboardingStep::Agent)
        );
        assert_eq!(
            ShotTarget::parse("onboarding-model"),
            ShotTarget::Onboarding(OnboardingStep::Agent)
        );
        assert_eq!(
            ShotTarget::parse("onboarding-share"),
            ShotTarget::Onboarding(OnboardingStep::Share)
        );
        assert_eq!(
            ShotTarget::parse("onboarding-permissions"),
            ShotTarget::Onboarding(OnboardingStep::Permissions)
        );
        assert_eq!(
            ShotTarget::parse("onboarding-voice"),
            ShotTarget::Onboarding(OnboardingStep::Voice)
        );
        assert_eq!(
            ShotTarget::parse("onboarding-practice"),
            ShotTarget::Onboarding(OnboardingStep::Practice)
        );
        assert_eq!(
            ShotTarget::parse("onboarding-try"),
            ShotTarget::Onboarding(OnboardingStep::Practice)
        );
        assert_eq!(
            ShotTarget::parse("onboarding-modes"),
            ShotTarget::Onboarding(OnboardingStep::Practice)
        );
    }

    #[test]
    fn sample_state_matches_shots_mock_structure_and_six_clocks() {
        let now_ms = 1_700_000_000_000_i64;
        let state = build_sample_state(now_ms);
        assert_eq!(state.status, SampleConnectionStatus::Connected);
        assert_eq!(state.label, SampleBuddyLabel::Waiting);
        assert_eq!(state.mode, "background");
        assert_eq!(state.brain_session, "s_shots");
        assert!(state.key_is_saved);
        assert_eq!(state.chatgpt_sign_in, SampleChatGptSignIn::Missing);
        assert_eq!(state.tasks.len(), 5);

        let active = &state.tasks[0];
        assert_eq!(active.id, "9");
        assert_eq!(active.run.as_deref(), Some("s_shots/9"));
        assert_eq!(active.state, HistoryTaskState::Active);
        assert_eq!(active.steps.len(), 5);
        assert_eq!(
            active.steps[0].clocks.values(),
            [120.0, 60.0, 520.0, 40.0, 80.0, 80.0]
        );
        assert_eq!(active.steps[3].status, HistoryStepStatus::Waiting);
        assert_eq!(active.steps[4].status, HistoryStepStatus::Todo);

        let done = &state.tasks[1];
        assert_eq!(done.id, "8");
        assert_eq!(done.state, HistoryTaskState::Done);
        assert_eq!(done.steps.len(), 4);
        assert_eq!(done.steps[2].clocks.waited_ms(), 3000.0);
        assert_eq!(done.notes.len(), 1);

        assert_eq!(state.tasks[3].mode, "dry-run");
        assert_eq!(state.tasks[4].state, HistoryTaskState::Stopped);
    }

    #[test]
    fn popover_demo_and_live_error_variants_mutate_state_accurately() {
        let now_ms = 1_700_000_000_000_i64;

        let demo_cli = ShotCliArgs::from_name_and_argv("popover-demo", &[]);
        let demo = prepare_shot_session(demo_cli, now_ms, None);
        assert_eq!(demo.state.provider, "Demo");
        assert_eq!(demo.state.model, "demo");
        assert_eq!(demo.state.status, SampleConnectionStatus::Off);
        assert!(demo.state.tasks.is_empty());
        assert_eq!(demo.state.chatgpt_sign_in, SampleChatGptSignIn::ChatGpt);
        assert!(!demo.state.key_is_saved);
        assert!(demo.chrome.borderless);
        assert!(!demo.chrome.opaque);

        let err_cli = ShotCliArgs::from_name_and_argv("popover-live-error", &[]);
        let err = prepare_shot_session(err_cli, now_ms, None);
        assert_eq!(
            err.state.live_error.as_deref(),
            Some(LIVE_KEY_ERROR_MESSAGE)
        );

        let ob_cli = ShotCliArgs::from_name_and_argv("onboarding-voice", &[]);
        let ob = prepare_shot_session(ob_cli, now_ms, None);
        let flow = ob.state.onboarding_flow.expect("onboarding flow present");
        assert_eq!(flow.step(), OnboardingStep::Voice);
        assert!(ob.chrome.transparent_titlebar);
        assert!(ob.chrome.title_hidden);
    }

    #[test]
    fn window_frame_formatting_flips_appkit_y_and_writes_frame_file() {
        let frame = ShotRect::new(100.0, 200.0, 420.0, 368.0);
        assert_eq!(
            format_window_frame_appkit(42, frame, 900.0),
            "window 42 100,332,420,368"
        );
        assert_eq!(
            format_window_frame_top_left(42, frame),
            "window 42 100,200,420,368"
        );

        let tmp = std::env::temp_dir().join(format!(
            "skystrike_ff_draw_shots_frame_{}.txt",
            std::process::id()
        ));
        write_frame_file(&tmp, 9876).expect("write_frame_file should succeed");
        let content = std::fs::read_to_string(&tmp).expect("frame file readable");
        assert_eq!(content, "9876");
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn visual_effect_spec_produces_distinct_light_and_dark_tints() {
        let spec = VisualEffectSpec::behind_window_active(VisualEffectMaterial::Popover);
        assert_eq!(spec.blending, VisualEffectBlending::BehindWindow);
        assert_eq!(spec.state, VisualEffectState::Active);
        assert_ne!(spec.tint_rgba(false), spec.tint_rgba(true));

        let inactive = VisualEffectSpec {
            state: VisualEffectState::Inactive,
            ..spec
        };
        assert!(inactive.tint_rgba(true)[3] < spec.tint_rgba(true)[3]);
    }

    // --- DrawShots.swift rendering & PNG round-trip tests ---

    #[test]
    fn render_scene_produces_expected_scaled_dimensions_for_light_and_dark() {
        let scene_light = DrawShotScene::new(vec![sample_box_item("search")]).with_dark(false);
        let scene_dark = DrawShotScene::new(vec![sample_box_item("search")]).with_dark(true);
        let size = ShotSize::new(480.0, 300.0);
        let origin = ShotPoint::new(30.0, 20.0);

        let light =
            render_scene(&scene_light, None, size, origin, 2.0).expect("light scene should render");
        let dark =
            render_scene(&scene_dark, None, size, origin, 2.0).expect("dark scene should render");

        assert_eq!((light.width(), light.height()), (960, 600));
        assert_eq!((dark.width(), dark.height()), (960, 600));
        assert!(count_diff_pixels(&light, &dark) > 100_000);
    }

    #[test]
    fn render_scene_draws_fixture_image_flight_trail_and_hover_close() {
        let mut fixture = Pixmap::new(120, 96).expect("fixture pixmap");
        fixture.fill(Color::from_rgba8(20, 120, 220, 255));

        let size = ShotSize::new(640.0, 440.0);
        let origin = ShotPoint::new(110.0, 40.0);

        let base_scene = DrawShotScene::new(vec![sample_box_item("search")]);
        let base_img = render_scene(&base_scene, Some(&fixture), size, origin, 1.0)
            .expect("base scene renders");

        let hovered_scene =
            DrawShotScene::new(vec![sample_box_item("search")]).with_hover("search");
        let hovered_img = render_scene(&hovered_scene, Some(&fixture), size, origin, 1.0)
            .expect("hovered scene renders");
        assert!(
            count_diff_pixels(&base_img, &hovered_img) > 40,
            "hover close button should alter pixels"
        );

        let flight_scene = DrawShotScene::new(vec![sample_box_item("search")]).with_flight(
            ShotPoint::new(80.0, 360.0),
            ShotPoint::new(420.0, 160.0),
            0.62,
        );
        let flight_img = render_scene(&flight_scene, Some(&fixture), size, origin, 1.0)
            .expect("flight scene renders");
        assert!(
            count_diff_pixels(&base_img, &flight_img) > 200,
            "companion flight & trail should alter pixels"
        );
    }

    #[test]
    fn composite_respects_reduce_motion_and_custom_background() {
        let mut bg = Pixmap::new(320, 200).expect("bg pixmap");
        bg.fill(Color::from_rgba8(30, 40, 55, 255));

        let ann =
            OverlayAnnotation::strike_arrow("a1", 40.0, 150.0, 260.0, 60.0).with_label("Send it");
        let item = TimedAnnotation::with_default_duration(ann, 0.0);
        let size = ShotSize::new(320.0, 200.0);

        let mid_draw = composite(
            std::slice::from_ref(&item),
            Some(&bg),
            size,
            0.08,
            1.0,
            None,
            true,
            false,
        )
        .expect("mid-draw composite");
        let instant = composite(
            std::slice::from_ref(&item),
            Some(&bg),
            size,
            0.08,
            1.0,
            None,
            true,
            true,
        )
        .expect("reduce-motion composite");

        assert!(
            count_diff_pixels(&mid_draw, &instant) > 100,
            "reduce_motion should render fully drawn annotation immediately"
        );
    }

    #[test]
    fn png_round_trip_memory_and_disk() {
        let scene = DrawShotScene::new(vec![sample_box_item("box-1")])
            .with_companion(ShotPoint::new(180.0, 120.0));
        let rendered = render_scene(
            &scene,
            None,
            ShotSize::new(320.0, 200.0),
            ShotPoint::new(10.0, 10.0),
            1.0,
        )
        .expect("render scene");

        let bytes = encode_png(&rendered).expect("encode_png");
        assert!(bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]));
        let decoded = decode_png(&bytes).expect("decode_png");
        assert_eq!((decoded.width(), decoded.height()), (320, 200));

        let tmp = std::env::temp_dir().join(format!(
            "skystrike_ff_draw_shots_roundtrip_{}.png",
            std::process::id()
        ));
        write_png(&rendered, &tmp).expect("write_png");
        let loaded = load_png(&tmp).expect("load_png");
        assert_eq!((loaded.width(), loaded.height()), (320, 200));
        assert_eq!(count_diff_pixels(&rendered, &loaded), 0);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn invalid_canvas_dimensions_return_error() {
        let err = render_canvas(ShotSize::new(0.0, 100.0), 2.0, |_, _| {})
            .expect_err("zero width should fail");
        assert!(matches!(err, DrawShotsError::InvalidDimensions { .. }));

        let err2 = render_canvas(ShotSize::new(100.0, 100.0), -1.0, |_, _| {})
            .expect_err("negative scale should fail");
        assert!(matches!(err2, DrawShotsError::InvalidDimensions { .. }));
    }

    #[test]
    fn fixture_coordinate_helpers_include_titlebar_offset() {
        let origin = DEFAULT_FIXTURE_ORIGIN;
        let pt = fixture_point(origin, 20.0, 58.0);
        assert_eq!(pt, ShotPoint::new(290.0, 206.0));
        let rect = fixture_rect(origin, 334.0, 58.0, 66.0, 24.0);
        assert_eq!(rect, ShotRect::new(604.0, 206.0, 66.0, 24.0));
    }
}
