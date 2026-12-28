//! Freefall animated live activity indicators rewritten in pure Rust `egui`
//! for SkyStrike's PWDS 2026 Dark-Studio design language.
//!
//! Ports and extends `FreefallClient/UI/ActivityIndicator.swift` along with the
//! live thinking shimmer bar, live microphone waveform pill, status pill / fixed
//! escape capsule, and active task step-progress trail:
//! - Pure visibility & placement rules (`ActivityIndicator`, `IndicatorSeen`,
//!   `IndicatorWatch`) ensuring an active task always shows a visible status
//!   surface with an unmistakable 24 pt `"Stop"` target, whether the companion
//!   drop is visible or hidden.
//! - Diagonal 115-degree thinking shimmer bar painted via smooth GPU vertex
//!   meshes (`1.1 s` sweep cycle) over obsidian `#0d1017` / `#131722` glass.
//! - Symmetrical live microphone waveform pill driven by live RMS level or
//!   recent sample ring buffers, with dual listening pulse rings and Stop.
//! - Active task step-progress trail with a live vertical progress spine,
//!   custom-painted 16 pt step glyphs (`Todo`, `Active`, `Waiting`, `Done`,
//!   `Failed`), elapsed clock, and per-step timing / countdown badges.

use std::time::Duration;

use egui::{
    Align, Color32, CornerRadius, FontId, Layout, Margin, Mesh, Pos2, Rect, Sense, Shadow, Shape,
    Stroke, StrokeKind, Vec2,
};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::theme::Palette;
use crate::theme::{font_body, font_mono, font_semibold, palette};

/// Period (seconds) of the 115-degree diagonal thinking shimmer sweep.
pub const SHIMMER_PERIOD_SECS: f64 = 1.1;

/// Shear tilt (degrees from vertical, i.e. 115 degrees from horizontal) of the
/// thinking shimmer band, matching Freefall's `ShimmerBand`.
pub const SHIMMER_TILT_DEG: f32 = 25.0;

/// Period (seconds) of the listening indicator dot cosine pulse.
pub const LISTENING_DOT_PERIOD_SECS: f64 = 1.2;

/// Angular frequency (rad/s) of the active step dot pulse.
pub const ACTIVE_STEP_PULSE_RAD_PER_SEC: f64 = 4.0;

/// Default number of vertical bars rendered in the live mic waveform pill.
pub const MIC_WAVEFORM_DEFAULT_BARS: usize = 13;

/// Grace window (seconds) a new task gets for its indicator pill to appear
/// before `IndicatorWatch` counts brain frames or commands as misses.
pub const INDICATOR_WATCH_GRACE_SECS: f64 = 0.3;

/// Companion activity states, mirroring Freefall's `BuddyState`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivityBuddyState {
    #[default]
    Idle,
    Listening,
    Thinking,
    Working,
    Waiting,
    Paused,
    Error,
    Done,
}

impl ActivityBuddyState {
    /// Every companion activity state in canonical order.
    pub const ALL: &'static [Self] = &[
        Self::Idle,
        Self::Listening,
        Self::Thinking,
        Self::Working,
        Self::Waiting,
        Self::Paused,
        Self::Error,
        Self::Done,
    ];

    /// Maps wire protocol labels exactly as Freefall's `BuddyState(label:)` does.
    pub fn from_protocol_label(label: &str) -> Self {
        match label {
            "Listening" => Self::Listening,
            "Thinking" => Self::Thinking,
            "Working" => Self::Working,
            "Paused" => Self::Paused,
            "Waiting for you" => Self::Waiting,
            _ => Self::Idle,
        }
    }

    /// Friendly case-insensitive label parser covering all 8 activity states.
    pub fn from_label(label: &str) -> Self {
        let trimmed = label.trim();
        if trimmed.eq_ignore_ascii_case("listening") {
            Self::Listening
        } else if trimmed.eq_ignore_ascii_case("thinking") {
            Self::Thinking
        } else if trimmed.eq_ignore_ascii_case("working") {
            Self::Working
        } else if trimmed.eq_ignore_ascii_case("paused") {
            Self::Paused
        } else if trimmed.eq_ignore_ascii_case("waiting")
            || trimmed.eq_ignore_ascii_case("waiting for you")
        {
            Self::Waiting
        } else if trimmed.eq_ignore_ascii_case("error") || trimmed.eq_ignore_ascii_case("failed") {
            Self::Error
        } else if trimmed.eq_ignore_ascii_case("done")
            || trimmed.eq_ignore_ascii_case("complete")
            || trimmed.eq_ignore_ascii_case("completed")
        {
            Self::Done
        } else {
            Self::Idle
        }
    }

    /// Plain-English word shown in the pill or capsule.
    pub const fn word(self) -> &'static str {
        match self {
            Self::Idle => "",
            Self::Listening => "Listening",
            Self::Thinking => "Thinking",
            Self::Working => "Working",
            Self::Waiting => "Waiting for you",
            Self::Paused => "Paused",
            Self::Error => "Error",
            Self::Done => "Done",
        }
    }

    /// Returns `true` while a task is in progress (from request until done,
    /// stopped, or failed).
    pub const fn is_acting(self) -> bool {
        matches!(
            self,
            Self::Thinking | Self::Working | Self::Waiting | Self::Paused
        )
    }

    /// Returns `true` when the pill shows a state worth a word: an active task,
    /// or the brief `Done` / `Error` completion mark.
    pub const fn has_word(self) -> bool {
        self.is_acting() || matches!(self, Self::Done | Self::Error)
    }

    /// Accent color for this state's status dot in the given PWDS palette.
    pub const fn dot_color(self, pal: &Palette) -> Color32 {
        match self {
            Self::Waiting | Self::Paused => pal.warn_text,
            Self::Error => pal.error_text,
            Self::Done => pal.ok_dot,
            Self::Listening => pal.sky_accent,
            Self::Idle | Self::Thinking | Self::Working => pal.accent,
        }
    }

    /// Formats the label text shown in a pill, matching Freefall's 28-character
    /// cap on `Working` details.
    pub fn format_label(self, detail: Option<&str>) -> String {
        match self {
            Self::Idle => String::new(),
            Self::Working => {
                let raw = detail
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(self.word());
                truncate_chars(raw, ActivityIndicator::WORKING_DETAIL_MAX_CHARS)
            }
            _ => detail
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(self.word())
                .to_owned(),
        }
    }
}

/// Which indicator surface is on screen for the current activity state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndicatorKind {
    #[default]
    None,
    /// The label pill under the companion drop (companion on).
    Pill,
    /// The fixed capsule parked next to the front window (companion off).
    Capsule,
}

/// What the user can see of one indicator window right now.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct IndicatorSeen {
    pub ordered_in: bool,
    pub alpha: f64,
    /// Equivalent to platform occlusion check (`visible` and not covered).
    pub occlusion_visible: bool,
    /// The indicator view (pill or capsule) was actually drawn in the frame.
    pub drawn: bool,
}

impl IndicatorSeen {
    pub const fn new(ordered_in: bool, alpha: f64, occlusion_visible: bool, drawn: bool) -> Self {
        Self {
            ordered_in,
            alpha,
            occlusion_visible,
            drawn,
        }
    }
}

/// Pure rules for Freefall's activity indicator visibility, placement, and
/// click-through routing.
pub struct ActivityIndicator;

impl ActivityIndicator {
    /// Below this opacity a fading pill no longer counts as seen.
    pub const MIN_ALPHA: f64 = 0.5;

    /// Points kept between the fixed capsule and the front window or screen edge.
    pub const CAPSULE_GAP: f32 = 8.0;

    /// Minimum hit target height/width (points) of the explicit `"Stop"` button.
    pub const STOP_HIT_PT: f32 = 24.0;

    /// Character cap applied to `Working` detail text in the activity pill.
    pub const WORKING_DETAIL_MAX_CHARS: usize = 28;

    /// A task is in progress: from request until done, stopped, or failed.
    pub const fn acting(state: ActivityBuddyState) -> bool {
        state.is_acting()
    }

    /// Whether the state warrants displaying a status word.
    pub const fn has_word(state: ActivityBuddyState) -> bool {
        state.has_word()
    }

    /// Selects whether to show the companion pill, fixed capsule, or nothing.
    ///
    /// A pending confirmation always shows (even when `state == Idle` and the
    /// companion is off) so a confirmation never times out invisibly.
    pub const fn kind(
        state: ActivityBuddyState,
        companion_on: bool,
        confirm_pending: bool,
    ) -> IndicatorKind {
        if confirm_pending {
            return if companion_on {
                IndicatorKind::Pill
            } else {
                IndicatorKind::Capsule
            };
        }
        if !Self::has_word(state) {
            return IndicatorKind::None;
        }
        if companion_on {
            IndicatorKind::Pill
        } else {
            IndicatorKind::Capsule
        }
    }

    /// Returns `true` when the indicator is genuinely visible to the user, not
    /// merely instantiated in memory.
    pub fn seen(s: &IndicatorSeen) -> bool {
        s.ordered_in && s.alpha >= Self::MIN_ALPHA && s.occlusion_visible && s.drawn
    }

    /// Computes the top-left origin (screen points, Y-down) for the fixed
    /// capsule when the companion is hidden.
    ///
    /// Tries four positions outside `front_window` in order:
    /// 1. Below the window's bottom-left
    /// 2. Above its top-left
    /// 3. Left of it (bottom-aligned)
    /// 4. Right of it (bottom-aligned)
    ///
    /// Each candidate slides along the window edge to stay inside `visible`,
    /// never overlapping `front_window`. When no edge has room (e.g. a
    /// maximized or full-screen window), falls back to the bottom-left corner
    /// of `visible` — never the top-right where window controls and
    /// notifications live.
    pub fn capsule_origin(size: Vec2, front_window: Option<Rect>, visible: Rect) -> Pos2 {
        let gap = Self::CAPSULE_GAP;
        let fallback = Pos2::new(visible.min.x + gap, visible.max.y - gap - size.y);
        let Some(w) = front_window else {
            return fallback;
        };
        if !w.is_finite() || w.width() <= 0.0 || w.height() <= 0.0 {
            return fallback;
        }

        let candidates = [
            Pos2::new(w.min.x, w.max.y + gap),
            Pos2::new(w.min.x, w.min.y - gap - size.y),
            Pos2::new(w.min.x - gap - size.x, w.max.y - size.y),
            Pos2::new(w.max.x + gap, w.max.y - size.y),
        ];

        let inside = visible.shrink(gap - 0.5);
        for c in candidates {
            let x =
                c.x.max(visible.min.x + gap)
                    .min(visible.max.x - gap - size.x);
            let y =
                c.y.max(visible.min.y + gap)
                    .min(visible.max.y - gap - size.y);
            let r = Rect::from_min_size(Pos2::new(x, y), size);
            if rect_contains_rect(inside, r) && !rects_overlap_strict(r, w) {
                return r.min;
            }
        }
        fallback
    }

    /// Computes the clickable screen rectangle for click-through routing.
    ///
    /// - With companion on: the whole pill takes clicks.
    /// - With companion off: only the capsule's `"Stop"` button takes clicks so
    ///   agent clicks next to the label pass through cleanly.
    /// - A confirmation always takes its entire capsule and never yields.
    /// - A status pill yields briefly (`None`) while the agent injects a click.
    pub fn click_rect(
        companion_on: bool,
        confirm_pending: bool,
        yields: bool,
        pill: Option<Rect>,
        capsule: Option<Rect>,
        stop: Option<Rect>,
    ) -> Option<Rect> {
        if yields && !confirm_pending {
            return None;
        }
        let rect = if companion_on {
            pill
        } else if confirm_pending {
            capsule
        } else {
            stop
        };
        rect.map(|r| r.expand(2.0))
    }
}

/// Event audited by [`IndicatorWatch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndicatorWatchEvent {
    Frame,
    Command,
}

/// Diagnostic counters reported by [`IndicatorWatch`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndicatorWatchCounts {
    pub frames: u64,
    pub frame_misses: u64,
    pub commands: u64,
    pub command_misses: u64,
}

impl IndicatorWatchCounts {
    /// Total frames + commands sent while acting with no visible indicator.
    pub const fn misses(&self) -> u64 {
        self.frame_misses + self.command_misses
    }
}

#[derive(Debug, Default)]
struct IndicatorWatchInner {
    acting: bool,
    shown: bool,
    acting_since: Option<f64>,
    counts: IndicatorWatchCounts,
}

/// Thread-safe watchdog counting frames sent to the brain and commands run
/// during an active task when nothing on screen indicated Freefall was acting.
///
/// The overlay publishes at 60 Hz (`publish`); the session checks before
/// dispatching frames or commands (`check`). Diagnostics expect zero misses.
#[derive(Debug, Default)]
pub struct IndicatorWatch {
    inner: Mutex<IndicatorWatchInner>,
}

impl IndicatorWatch {
    pub const GRACE_SECS: f64 = INDICATOR_WATCH_GRACE_SECS;

    pub fn new() -> Self {
        Self::default()
    }

    /// Publishes the overlay's current acting + visibility snapshot at `at_sec`.
    pub fn publish(&self, acting: bool, shown: bool, at_sec: f64) {
        let mut guard = self.inner.lock();
        if acting && !guard.acting {
            guard.acting_since = Some(at_sec);
        }
        if !acting {
            guard.acting_since = None;
        }
        guard.acting = acting;
        guard.shown = shown;
    }

    /// Audits an outgoing frame or command at `at_sec`.
    ///
    /// Returns `true` if this was a miss: a task was active past the grace
    /// window and no indicator was visible on screen.
    pub fn check(&self, event: IndicatorWatchEvent, at_sec: f64) -> bool {
        let mut guard = self.inner.lock();
        if !guard.acting {
            return false;
        }
        match event {
            IndicatorWatchEvent::Frame => guard.counts.frames += 1,
            IndicatorWatchEvent::Command => guard.counts.commands += 1,
        }
        let Some(since) = guard.acting_since else {
            return false;
        };
        if guard.shown || (at_sec - since) <= Self::GRACE_SECS {
            return false;
        }
        match event {
            IndicatorWatchEvent::Frame => guard.counts.frame_misses += 1,
            IndicatorWatchEvent::Command => guard.counts.command_misses += 1,
        }
        true
    }

    pub fn counts(&self) -> IndicatorWatchCounts {
        self.inner.lock().counts
    }

    pub fn is_acting(&self) -> bool {
        self.inner.lock().acting
    }

    pub fn is_shown(&self) -> bool {
        self.inner.lock().shown
    }

    /// Resets acting state and diagnostic counters to zero.
    pub fn reset(&self) {
        let mut guard = self.inner.lock();
        *guard = IndicatorWatchInner::default();
    }
}

/// Visual and accessibility options shared across Freefall activity indicators.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ActivityStyle {
    /// Disables sweeping shimmer and rapid pulse animations for accessibility.
    pub reduced_motion: bool,
    /// Boosts hairline border contrast on translucent obsidian glass surfaces.
    pub high_contrast: bool,
    /// Forces opaque studio surfaces instead of translucent glass fills.
    pub solid_surface: bool,
    /// Optional explicit dark/light mode override (`None` follows `ui.visuals()`).
    pub dark_override: Option<bool>,
}

/// Internal PWDS 2026 obsidian glass surface tokens derived from `Palette`.
#[derive(Debug, Clone, Copy)]
struct GlassTokens {
    pill_fill: Color32,
    card_fill: Color32,
    track_fill: Color32,
    border: Color32,
    border_strong: Color32,
    stop_fill: Color32,
    stop_hover: Color32,
    stop_active: Color32,
    shadow: Color32,
    shimmer_core: Color32,
    shimmer_specular: Color32,
    shimmer_sky: Color32,
}

impl GlassTokens {
    fn resolve(pal: &Palette, dark: bool, style: &ActivityStyle) -> Self {
        let glass_alpha = if style.solid_surface { 255 } else { 234 };
        let card_alpha = if style.solid_surface { 255 } else { 238 };
        if dark {
            Self {
                // Obsidian #0d1017 pill and #131722 elevated card glass
                pill_fill: Color32::from_rgba_unmultiplied(0x0D, 0x10, 0x17, glass_alpha),
                card_fill: Color32::from_rgba_unmultiplied(0x13, 0x17, 0x22, card_alpha),
                track_fill: Color32::from_rgba_unmultiplied(0x0D, 0x10, 0x17, 245),
                border: if style.high_contrast {
                    Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 72)
                } else {
                    Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 28)
                },
                border_strong: Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 48),
                stop_fill: Color32::from_rgba_unmultiplied(0x20, 0x24, 0x2E, 215),
                stop_hover: Color32::from_rgba_unmultiplied(0x2C, 0x33, 0x44, 240),
                stop_active: Color32::from_rgba_unmultiplied(0x34, 0x3D, 0x52, 250),
                shadow: Color32::from_rgba_unmultiplied(0x00, 0x00, 0x00, 96),
                shimmer_core: Color32::from_rgba_unmultiplied(
                    pal.accent.r(),
                    pal.accent.g(),
                    pal.accent.b(),
                    175,
                ),
                shimmer_specular: Color32::from_rgba_unmultiplied(0xFF, 0xF7, 0xED, 235),
                shimmer_sky: Color32::from_rgba_unmultiplied(
                    pal.sky_accent.r(),
                    pal.sky_accent.g(),
                    pal.sky_accent.b(),
                    160,
                ),
            }
        } else {
            Self {
                pill_fill: Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, glass_alpha),
                card_fill: Color32::from_rgba_unmultiplied(0xF8, 0xFA, 0xFC, card_alpha),
                track_fill: Color32::from_rgba_unmultiplied(0xE5, 0xE7, 0xEB, 245),
                border: if style.high_contrast {
                    Color32::from_rgba_unmultiplied(0x11, 0x18, 0x27, 92)
                } else {
                    Color32::from_rgba_unmultiplied(0x11, 0x18, 0x27, 34)
                },
                border_strong: Color32::from_rgba_unmultiplied(0x11, 0x18, 0x27, 56),
                stop_fill: Color32::from_rgba_unmultiplied(0x11, 0x18, 0x27, 18),
                stop_hover: Color32::from_rgba_unmultiplied(0x11, 0x18, 0x27, 34),
                stop_active: Color32::from_rgba_unmultiplied(0x11, 0x18, 0x27, 52),
                shadow: Color32::from_rgba_unmultiplied(0x00, 0x00, 0x00, 34),
                shimmer_core: Color32::from_rgba_unmultiplied(
                    pal.accent.r(),
                    pal.accent.g(),
                    pal.accent.b(),
                    170,
                ),
                shimmer_specular: Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 235),
                shimmer_sky: Color32::from_rgba_unmultiplied(
                    pal.sky_accent.r(),
                    pal.sky_accent.g(),
                    pal.sky_accent.b(),
                    155,
                ),
            }
        }
    }
}

/// Computes the normalized shimmer sweep phase in `[0.0, 1.0)` for `time_sec`.
pub fn shimmer_phase(time_sec: f64) -> f32 {
    if !time_sec.is_finite() {
        return 0.0;
    }
    let wrapped = time_sec.rem_euclid(SHIMMER_PERIOD_SECS);
    ((wrapped / SHIMMER_PERIOD_SECS) as f32).clamp(0.0, 1.0 - f32::EPSILON)
}

/// Computes the 4 corner vertices (top-left, top-right, bottom-right,
/// bottom-left) of the 115-degree diagonal shimmer parallelogram across `rect`.
pub fn shimmer_band_quad(rect: Rect, phase: f32, band_width: f32) -> [Pos2; 4] {
    let clamped_phase = phase.clamp(0.0, 1.0);
    let bw = band_width.max(4.0);
    let shear = rect.height() * SHIMMER_TILT_DEG.to_radians().tan();
    let travel = rect.width() + bw + shear * 2.0;
    let cx = rect.min.x - bw * 0.5 - shear + travel * clamped_phase;
    let half_w = bw * 0.5;
    let half_s = shear * 0.5;
    [
        Pos2::new(cx - half_w + half_s, rect.min.y),
        Pos2::new(cx + half_w + half_s, rect.min.y),
        Pos2::new(cx + half_w - half_s, rect.max.y),
        Pos2::new(cx - half_w - half_s, rect.max.y),
    ]
}

/// Cosine opacity pulse for the listening dot (`[0.10, 1.0]`, constant `1.0`
/// under reduced motion).
pub fn listening_dot_alpha(time_sec: f64, reduced_motion: bool) -> f32 {
    if reduced_motion || !time_sec.is_finite() {
        return 1.0;
    }
    let angle = std::f64::consts::TAU * time_sec / LISTENING_DOT_PERIOD_SECS;
    (0.55 + 0.45 * angle.cos()).clamp(0.1, 1.0) as f32
}

/// Cosine opacity pulse for an active step dot (`[0.0, 1.0]`, constant `1.0`
/// under reduced motion).
pub fn active_step_pulse_alpha(time_sec: f64, reduced_motion: bool) -> f32 {
    if reduced_motion || !time_sec.is_finite() {
        return 1.0;
    }
    (0.5 + 0.5 * (time_sec * ACTIVE_STEP_PULSE_RAD_PER_SEC).cos()).clamp(0.0, 1.0) as f32
}

fn fill_waveform_bar_heights(
    out: &mut [f32],
    mic_level: f32,
    recent_samples: &[f32],
    time_sec: f64,
    reduced_motion: bool,
) {
    const FLOOR: f32 = 0.14;
    let bar_count = out.len();
    if bar_count == 0 {
        return;
    }
    let level = sanitize_unit(mic_level);
    let t = if time_sec.is_finite() { time_sec } else { 0.0 };
    let mid = (bar_count.saturating_sub(1)) as f32 * 0.5;
    let denom = mid.max(1.0);

    for (i, slot) in out.iter_mut().enumerate() {
        let dist = ((i as f32) - mid).abs() / denom;
        // Smooth Hann-like studio envelope: strongest in center, tapered at edges.
        let envelope = 0.36 + 0.64 * (dist * std::f32::consts::FRAC_PI_2).cos().powi(2);

        let energy = if !recent_samples.is_empty() {
            let idx = ((i * recent_samples.len()) / bar_count).min(recent_samples.len() - 1);
            let sample = sanitize_unit(recent_samples[idx]);
            sample.max(level * 0.45)
        } else if reduced_motion {
            level
        } else {
            let f1 = (t * 7.4 + (i as f64) * 0.72).sin();
            let f2 = (t * 4.1 - (i as f64) * 1.13).cos();
            let harmonic = (0.62 + 0.24 * f1 + 0.14 * f2) as f32;
            let idle_breath = 0.05 * (0.5 + 0.5 * (t * 2.2 + (i as f64) * 0.5).sin()) as f32;
            (level * harmonic + idle_breath).clamp(0.0, 1.0)
        };

        *slot = (FLOOR + (1.0 - FLOOR) * energy * envelope).clamp(0.12, 1.0);
    }
}

/// Computes normalized bar heights in `[0.12, 1.0]` for the live mic waveform
/// pill, combining a smooth center-weighted studio voice envelope with either
/// recent RMS samples or organic multi-harmonic modulation of `mic_level`.
pub fn waveform_bar_heights(
    mic_level: f32,
    recent_samples: &[f32],
    time_sec: f64,
    bar_count: usize,
    reduced_motion: bool,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; bar_count];
    fill_waveform_bar_heights(
        &mut out,
        mic_level,
        recent_samples,
        time_sec,
        reduced_motion,
    );
    out
}

/// Formats elapsed task seconds into a compact studio clock (`0:00`, `1:05`).
pub fn format_elapsed_clock(secs: f64) -> String {
    let clamped = if secs.is_finite() && secs > 0.0 {
        secs as u64
    } else {
        0
    };
    format!("{}:{:02}", clamped / 60, clamped % 60)
}

/// Formats a step duration in milliseconds into compact monospace text
/// (`0.8 s`, `12.4 s`, `1:05`).
pub fn format_step_duration_ms(ms: u64) -> String {
    if ms >= 60_000 {
        let secs = ms / 1000;
        format!("{}:{:02}", secs / 60, secs % 60)
    } else {
        let tenths = (ms + 50) / 100;
        format!("{}.{} s", tenths / 10, tenths % 10)
    }
}

/// Paints the 115-degree diagonal thinking shimmer bar inside `rect`.
///
/// Uses a smooth GPU-interpolated 4-stop vertex mesh (transparent -> Strike
/// Orange `#f97316` -> bright warm specular -> Telemetry Sky `#38bdf8` ->
/// transparent) clipped cleanly to `rect`. Under `reduced_motion`, paints a
/// calm static Strike Orange indicator segment instead of sweeping motion.
pub fn paint_thinking_shimmer_bar(
    painter: &egui::Painter,
    rect: Rect,
    time_sec: f64,
    pal: &Palette,
    dark: bool,
    style: &ActivityStyle,
) {
    if rect.width() <= 1.0 || rect.height() <= 1.0 {
        return;
    }
    let tokens = GlassTokens::resolve(pal, dark, style);
    let radius = (rect.height() * 0.5).min(8.0);

    // Obsidian track with subtle hairline border
    painter.rect(
        rect,
        radius,
        tokens.track_fill,
        Stroke::new(0.75, tokens.border),
        StrokeKind::Inside,
    );

    let inner = rect.shrink(1.0);
    if inner.width() <= 1.0 || inner.height() <= 1.0 {
        return;
    }

    if style.reduced_motion {
        let seg_w = (inner.width() * 0.38).max(16.0).min(inner.width());
        let seg = Rect::from_center_size(inner.center(), Vec2::new(seg_w, inner.height()));
        painter.rect_filled(seg, (inner.height() * 0.5).min(6.0), pal.accent);
        return;
    }

    let phase = shimmer_phase(time_sec);
    let band_width = (inner.width() * 0.42).clamp(36.0, 140.0);
    let quad = shimmer_band_quad(inner, phase, band_width);

    // 5-column sheared mesh for smooth zero-banding gradient sweep across the bar.
    let stops: &[(f32, Color32)] = &[
        (0.00, Color32::TRANSPARENT),
        (0.26, tokens.shimmer_core),
        (0.50, tokens.shimmer_specular),
        (0.74, tokens.shimmer_sky),
        (1.00, Color32::TRANSPARENT),
    ];

    let clipped = painter.with_clip_rect(inner.intersect(painter.clip_rect()));
    let mut mesh = Mesh::default();
    mesh.vertices.reserve(stops.len() * 2);
    mesh.indices.reserve((stops.len() - 1) * 6);
    for &(t, color) in stops {
        let top = lerp_pos2(quad[0], quad[1], t);
        let bot = lerp_pos2(quad[3], quad[2], t);
        mesh.colored_vertex(top, color);
        mesh.colored_vertex(bot, color);
    }
    for col in 0..(stops.len() - 1) {
        let base = (col * 2) as u32;
        mesh.add_triangle(base, base + 1, base + 2);
        mesh.add_triangle(base + 1, base + 3, base + 2);
    }
    clipped.add(mesh);

    // Subtle Strike Orange outer glow rim over the track
    painter.rect_stroke(
        rect,
        radius,
        Stroke::new(0.75, with_alpha(pal.accent, if dark { 72 } else { 58 })),
        StrokeKind::Inside,
    );
}

/// Renders a standalone animated thinking diagonal shimmer bar of the given
/// width and height, returning its screen rect.
pub fn show_thinking_shimmer_bar(
    ui: &mut egui::Ui,
    width: f32,
    height: f32,
    time_sec: f64,
    style: &ActivityStyle,
) -> Rect {
    let dark = resolve_dark(ui, style);
    let pal = palette::for_dark(dark);
    let size = Vec2::new(width.max(24.0), height.max(4.0));
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    if ui.is_rect_visible(rect) {
        let painter = ui.painter_at(rect);
        paint_thinking_shimmer_bar(&painter, rect, time_sec, pal, dark, style);
    }
    if !style.reduced_motion {
        ui.ctx().request_repaint_after(Duration::from_millis(16));
    }
    rect
}

/// Configuration for [`show_mic_waveform_pill`].
#[derive(Debug, Clone)]
pub struct MicWaveformConfig<'a> {
    /// Whether the microphone is actively capturing speech.
    pub active: bool,
    /// Instantaneous normalized RMS level in `0.0..=1.0`.
    pub mic_level: f32,
    /// Optional recent RMS ring buffer (oldest-to-newest) for richer bar motion.
    pub recent_samples: &'a [f32],
    /// Monotonic animation time in seconds.
    pub time_sec: f64,
    /// Optional short status or live partial transcript label.
    pub caption: Option<&'a str>,
    /// Number of vertical bars in the waveform (defaults to `13`).
    pub bar_count: usize,
    /// Whether to include the 24 pt `"Stop"` button inside the pill.
    pub show_stop: bool,
    /// Uses Telemetry Sky `#38bdf8` instead of Strike Orange `#f97316` when true.
    pub telemetry_sky: bool,
}

impl Default for MicWaveformConfig<'_> {
    fn default() -> Self {
        Self {
            active: true,
            mic_level: 0.0,
            recent_samples: &[],
            time_sec: 0.0,
            caption: Some("Listening"),
            bar_count: MIC_WAVEFORM_DEFAULT_BARS,
            show_stop: true,
            telemetry_sky: false,
        }
    }
}

/// Result returned by [`show_mic_waveform_pill`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MicWaveformResponse {
    pub stop_clicked: bool,
    pub pill_rect: Rect,
    pub stop_rect: Option<Rect>,
    pub peak_level: f32,
}

/// Renders Freefall's live microphone waveform pill in PWDS 2026 Dark-Studio
/// obsidian glass.
pub fn show_mic_waveform_pill(
    ui: &mut egui::Ui,
    cfg: &MicWaveformConfig<'_>,
    style: &ActivityStyle,
) -> MicWaveformResponse {
    let dark = resolve_dark(ui, style);
    let pal = palette::for_dark(dark);
    let tokens = GlassTokens::resolve(pal, dark, style);
    let level = sanitize_unit(cfg.mic_level);
    let accent = if cfg.telemetry_sky {
        pal.sky_accent
    } else {
        pal.accent
    };
    let bar_count = cfg.bar_count.clamp(5, 31);
    let mut heights_buf = [0.0_f32; 31];
    let heights = &mut heights_buf[..bar_count];
    fill_waveform_bar_heights(
        heights,
        level,
        cfg.recent_samples,
        cfg.time_sec,
        style.reduced_motion,
    );
    let peak_level = heights.iter().copied().fold(0.0_f32, f32::max);

    let rim_alpha = if cfg.active {
        (88.0 + 110.0 * level).round() as u8
    } else {
        tokens.border.a()
    };
    let border_color = if cfg.active {
        with_alpha(accent, rim_alpha)
    } else {
        tokens.border
    };

    let mut stop_clicked = false;
    let mut stop_rect = None;

    let frame_resp = egui::Frame::new()
        .fill(tokens.pill_fill)
        .stroke(Stroke::new(1.0, border_color))
        .corner_radius(CornerRadius::same(18))
        .shadow(Shadow {
            offset: [0, 4],
            blur: 10,
            spread: 0,
            color: tokens.shadow,
        })
        .inner_margin(Margin {
            left: 10,
            right: if cfg.show_stop { 4 } else { 12 },
            top: 4,
            bottom: 4,
        })
        .show(ui, |ui| {
            ui.set_min_height(ActivityIndicator::STOP_HIT_PT + 4.0);
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;

                // Dual concentric listening indicator rings (Freefall BuddyView cue)
                let (ring_rect, _) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::hover());
                if ui.is_rect_visible(ring_rect) {
                    let p = ui.painter_at(ring_rect);
                    let c = ring_rect.center();
                    if cfg.active {
                        let outer_r = if style.reduced_motion {
                            6.5
                        } else {
                            4.5 + 3.2 * level
                        };
                        let outer_a = if style.reduced_motion {
                            (60.0 + 120.0 * level) as u8
                        } else {
                            115
                        };
                        p.circle_stroke(c, outer_r, Stroke::new(1.25, with_alpha(accent, outer_a)));
                    }
                    let dot_alpha = if cfg.active {
                        listening_dot_alpha(cfg.time_sec, style.reduced_motion)
                    } else {
                        0.45
                    };
                    p.circle_filled(
                        c,
                        3.2,
                        with_alpha(accent, (dot_alpha * 255.0).round() as u8),
                    );
                }

                // Multi-bar symmetrical waveform visualizer
                let bar_w = 2.6_f32;
                let bar_gap = 2.4_f32;
                let wave_w =
                    (bar_count as f32) * bar_w + (bar_count.saturating_sub(1) as f32) * bar_gap;
                let wave_h = 20.0_f32;
                let (wave_rect, _) =
                    ui.allocate_exact_size(Vec2::new(wave_w, wave_h), Sense::hover());
                if ui.is_rect_visible(wave_rect) {
                    let p = ui.painter_at(wave_rect);
                    let mid_y = wave_rect.center().y;
                    let high_color = if cfg.telemetry_sky {
                        pal.sky_accent
                    } else {
                        pal.accent_text
                    };
                    for (idx, &h_norm) in heights.iter().enumerate() {
                        let x = wave_rect.min.x + (idx as f32) * (bar_w + bar_gap);
                        let bar_h = (wave_h * h_norm).clamp(3.0, wave_h);
                        let bar_rect = Rect::from_min_size(
                            Pos2::new(x, mid_y - bar_h * 0.5),
                            Vec2::new(bar_w, bar_h),
                        );
                        let bar_color = if !cfg.active {
                            with_alpha(pal.weak_text, 130)
                        } else {
                            let blend = ((h_norm - 0.14) / 0.86).clamp(0.0, 1.0);
                            lerp_color32(with_alpha(accent, 145), high_color, blend)
                        };
                        p.rect_filled(bar_rect, bar_w * 0.5, bar_color);
                    }
                }

                if let Some(caption) = cfg.caption.map(str::trim).filter(|s| !s.is_empty()) {
                    let truncated = truncate_chars(caption, 28);
                    ui.label(
                        egui::RichText::new(truncated)
                            .font(font_semibold(12.5))
                            .color(pal.text),
                    );
                }

                if cfg.show_stop {
                    let (clicked, rect) = paint_stop_capsule(
                        ui,
                        pal,
                        &tokens,
                        if cfg.telemetry_sky {
                            pal.sky_accent
                        } else {
                            pal.danger_fill
                        },
                        "Stop",
                    );
                    stop_clicked = clicked;
                    stop_rect = Some(rect);
                }
            });
        });

    if cfg.active && !style.reduced_motion {
        ui.ctx().request_repaint_after(Duration::from_millis(16));
    }

    MicWaveformResponse {
        stop_clicked,
        pill_rect: frame_resp.response.rect,
        stop_rect,
        peak_level,
    }
}

/// Configuration for [`show_activity_pill`].
#[derive(Debug, Clone)]
pub struct ActivityPillConfig<'a> {
    pub state: ActivityBuddyState,
    pub detail: Option<&'a str>,
    pub companion_on: bool,
    pub confirm_pending: bool,
    pub time_sec: f64,
    pub mic_level: f32,
    pub mode_badge: Option<&'a str>,
    pub show_stop: bool,
}

impl Default for ActivityPillConfig<'_> {
    fn default() -> Self {
        Self {
            state: ActivityBuddyState::Thinking,
            detail: None,
            companion_on: true,
            confirm_pending: false,
            time_sec: 0.0,
            mic_level: 0.0,
            mode_badge: None,
            show_stop: true,
        }
    }
}

/// Result returned by [`show_activity_pill`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActivityPillResponse {
    pub stop_clicked: bool,
    pub pill_rect: Rect,
    pub stop_rect: Option<Rect>,
    pub kind: IndicatorKind,
}

/// Renders Freefall's status pill (companion on) or fixed escape capsule
/// (companion off) with state dot, label, inline thinking diagonal shimmer bar,
/// optional listening micro-bars, and an explicit 24 pt `"Stop"` button.
pub fn show_activity_pill(
    ui: &mut egui::Ui,
    cfg: &ActivityPillConfig<'_>,
    style: &ActivityStyle,
) -> ActivityPillResponse {
    let kind = ActivityIndicator::kind(cfg.state, cfg.companion_on, cfg.confirm_pending);
    if kind == IndicatorKind::None && cfg.state != ActivityBuddyState::Listening {
        return ActivityPillResponse {
            stop_clicked: false,
            pill_rect: Rect::NOTHING,
            stop_rect: None,
            kind,
        };
    }

    let dark = resolve_dark(ui, style);
    let pal = palette::for_dark(dark);
    let tokens = GlassTokens::resolve(pal, dark, style);
    let label = cfg.state.format_label(cfg.detail);
    let dot_color = cfg.state.dot_color(pal);

    let border_color = match cfg.state {
        ActivityBuddyState::Thinking | ActivityBuddyState::Working => {
            with_alpha(pal.accent, if dark { 112 } else { 96 })
        }
        ActivityBuddyState::Waiting | ActivityBuddyState::Paused => {
            with_alpha(pal.warn_text, if dark { 128 } else { 110 })
        }
        ActivityBuddyState::Error => with_alpha(pal.error_text, 140),
        ActivityBuddyState::Done => with_alpha(pal.ok_dot, 128),
        ActivityBuddyState::Listening => with_alpha(pal.sky_accent, 120),
        ActivityBuddyState::Idle => tokens.border,
    };

    let mut stop_clicked = false;
    let mut stop_rect = None;

    let frame_resp = egui::Frame::new()
        .fill(tokens.pill_fill)
        .stroke(Stroke::new(1.0, border_color))
        .corner_radius(CornerRadius::same(16))
        .shadow(Shadow {
            offset: [0, 4],
            blur: 10,
            spread: 0,
            color: tokens.shadow,
        })
        .inner_margin(Margin {
            left: 10,
            right: if cfg.show_stop { 3 } else { 10 },
            top: 3,
            bottom: 3,
        })
        .show(ui, |ui| {
            ui.set_min_height(ActivityIndicator::STOP_HIT_PT + 4.0);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 3.0;
                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().item_spacing.x = 7.0;

                    // 6 pt state dot (pulsing during Listening)
                    let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                    if ui.is_rect_visible(dot_rect) {
                        let alpha = if cfg.state == ActivityBuddyState::Listening {
                            listening_dot_alpha(cfg.time_sec, style.reduced_motion)
                        } else {
                            1.0
                        };
                        ui.painter().circle_filled(
                            dot_rect.center(),
                            3.0,
                            with_alpha(dot_color, (alpha * 255.0).round() as u8),
                        );
                    }

                    // Status label text
                    let display_text = if label.is_empty() && cfg.confirm_pending {
                        "Waiting for you".to_owned()
                    } else {
                        label
                    };
                    ui.label(
                        egui::RichText::new(display_text)
                            .font(font_semibold(12.5))
                            .color(pal.text),
                    );

                    // Compact 5-bar inline live mic meter when Listening
                    if cfg.state == ActivityBuddyState::Listening {
                        let (mini_rect, _) =
                            ui.allocate_exact_size(Vec2::new(22.0, 14.0), Sense::hover());
                        if ui.is_rect_visible(mini_rect) {
                            let mut mini = [0.0_f32; 5];
                            fill_waveform_bar_heights(
                                &mut mini,
                                cfg.mic_level,
                                &[],
                                cfg.time_sec,
                                style.reduced_motion,
                            );
                            let p = ui.painter_at(mini_rect);
                            let mid_y = mini_rect.center().y;
                            for (i, &h_norm) in mini.iter().enumerate() {
                                let x = mini_rect.min.x + (i as f32) * 4.5;
                                let bh = (14.0 * h_norm).clamp(3.0, 14.0);
                                let r = Rect::from_min_size(
                                    Pos2::new(x, mid_y - bh * 0.5),
                                    Vec2::new(2.4, bh),
                                );
                                p.rect_filled(r, 1.2, pal.sky_accent);
                            }
                        }
                    }

                    // Optional compact mode badge ("Guide", "Drive", "Background")
                    if let Some(badge) = cfg.mode_badge.map(str::trim).filter(|s| !s.is_empty()) {
                        let badge_galley = ui.painter().layout_no_wrap(
                            badge.to_owned(),
                            font_mono(10.5),
                            pal.weak_text,
                        );
                        let bsize = badge_galley.size() + Vec2::new(10.0, 4.0);
                        let (brect, _) = ui.allocate_exact_size(bsize, Sense::hover());
                        if ui.is_rect_visible(brect) {
                            ui.painter().rect(
                                brect,
                                5.0,
                                tokens.track_fill,
                                Stroke::new(0.5, tokens.border),
                                StrokeKind::Inside,
                            );
                            let text_pos = brect.center() - badge_galley.size() * 0.5;
                            ui.painter().galley(text_pos, badge_galley, pal.weak_text);
                        }
                    }

                    // Explicit 24 pt "Stop" capsule button
                    if cfg.show_stop {
                        let (clicked, rect) = paint_stop_capsule(
                            ui,
                            pal,
                            &tokens,
                            if cfg.state == ActivityBuddyState::Error {
                                pal.error_text
                            } else {
                                pal.text
                            },
                            "Stop",
                        );
                        stop_clicked = clicked;
                        stop_rect = Some(rect);
                    }
                });

                // Embedded slim diagonal thinking shimmer rail during Thinking
                if cfg.state == ActivityBuddyState::Thinking {
                    let shimmer_w = ui.available_width().clamp(96.0, 260.0);
                    let (srect, _) =
                        ui.allocate_exact_size(Vec2::new(shimmer_w, 4.0), Sense::hover());
                    if ui.is_rect_visible(srect) {
                        let p = ui.painter_at(srect);
                        paint_thinking_shimmer_bar(&p, srect, cfg.time_sec, pal, dark, style);
                    }
                }
            });
        });

    if !style.reduced_motion
        && matches!(
            cfg.state,
            ActivityBuddyState::Thinking | ActivityBuddyState::Listening
        )
    {
        ui.ctx().request_repaint_after(Duration::from_millis(16));
    }

    ActivityPillResponse {
        stop_clicked,
        pill_rect: frame_resp.response.rect,
        stop_rect,
        kind,
    }
}

/// Lifecycle state of a single step in [`ActivityTaskTrail`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivityStepStatus {
    #[default]
    Todo,
    Active,
    Waiting,
    Done,
    Failed,
}

impl ActivityStepStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Todo => "todo",
            Self::Active => "active",
            Self::Waiting => "waiting",
            Self::Done => "done",
            Self::Failed => "failed",
        }
    }
}

/// One step item in the live step-progress trail.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActivityStep {
    pub id: String,
    pub label: String,
    pub status: ActivityStepStatus,
    pub duration_ms: u64,
    pub countdown_secs: Option<u32>,
}

impl ActivityStep {
    pub fn new(
        id: impl Into<String>,
        label: impl Into<String>,
        status: ActivityStepStatus,
    ) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            status,
            duration_ms: 0,
            countdown_secs: None,
        }
    }

    pub fn with_duration_ms(mut self, duration_ms: u64) -> Self {
        self.duration_ms = duration_ms;
        self
    }

    pub fn with_countdown_secs(mut self, countdown_secs: u32) -> Self {
        self.countdown_secs = Some(countdown_secs);
        self
    }
}

/// Active task record rendered by [`show_step_progress_trail`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActivityTaskTrail {
    pub title: String,
    pub elapsed_secs: f64,
    pub active_state: ActivityBuddyState,
    pub steps: Vec<ActivityStep>,
}

impl ActivityTaskTrail {
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            elapsed_secs: 0.0,
            active_state: ActivityBuddyState::Working,
            steps: Vec::new(),
        }
    }

    /// Returns `true` if any step is currently active or the task is thinking.
    pub fn is_animating(&self) -> bool {
        self.active_state == ActivityBuddyState::Thinking
            || self
                .steps
                .iter()
                .any(|s| s.status == ActivityStepStatus::Active)
    }

    /// Counts completed (`Done`) steps and total steps.
    pub fn progress_counts(&self) -> (usize, usize) {
        let done = self
            .steps
            .iter()
            .filter(|s| s.status == ActivityStepStatus::Done)
            .count();
        (done, self.steps.len())
    }
}

/// Result returned by [`show_step_progress_trail`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepTrailResponse {
    pub stop_clicked: bool,
    pub clicked_step_index: Option<usize>,
    pub card_rect: Rect,
    pub stop_rect: Option<Rect>,
}

/// Paints Freefall's 16 pt step status glyph centered at `center`.
pub fn paint_step_glyph(
    painter: &egui::Painter,
    center: Pos2,
    status: ActivityStepStatus,
    time_sec: f64,
    pal: &Palette,
    dark: bool,
    reduced_motion: bool,
) {
    let r = 7.5_f32;
    match status {
        ActivityStepStatus::Done => {
            painter.circle_filled(center, r, pal.accent_soft);
            let pts = vec![
                center + Vec2::new(-3.2, 0.2),
                center + Vec2::new(-0.8, 2.7),
                center + Vec2::new(3.5, -2.5),
            ];
            painter.add(Shape::line(pts, Stroke::new(1.8, pal.accent)));
        }
        ActivityStepStatus::Active => {
            painter.circle_filled(center, r, pal.accent_soft);
            let pulse = active_step_pulse_alpha(time_sec, reduced_motion);
            painter.circle_filled(
                center,
                3.2,
                with_alpha(pal.accent, (pulse * 255.0).round() as u8),
            );
        }
        ActivityStepStatus::Waiting => {
            painter.circle_filled(
                center,
                r,
                with_alpha(pal.warn_text, if dark { 28 } else { 22 }),
            );
            painter.circle_stroke(center, r - 2.0, Stroke::new(1.8, pal.warn_text));
        }
        ActivityStepStatus::Todo => {
            painter.circle_stroke(center, r - 1.5, Stroke::new(1.2, pal.weak_text));
        }
        ActivityStepStatus::Failed => {
            painter.circle_filled(
                center,
                r,
                with_alpha(pal.error_text, if dark { 38 } else { 28 }),
            );
            let s = 2.8_f32;
            let stroke = Stroke::new(1.7, pal.error_text);
            painter.line_segment(
                [center + Vec2::new(-s, -s), center + Vec2::new(s, s)],
                stroke,
            );
            painter.line_segment(
                [center + Vec2::new(s, -s), center + Vec2::new(-s, s)],
                stroke,
            );
        }
    }
}

/// Renders Freefall's active task step-progress trail inside a translucent
/// obsidian `#131722` studio card with a header bar, elapsed clock, `"Stop"`
/// escape pill, embedded thinking diagonal shimmer bar, and connected vertical
/// step spine.
pub fn show_step_progress_trail(
    ui: &mut egui::Ui,
    trail: &ActivityTaskTrail,
    time_sec: f64,
    style: &ActivityStyle,
) -> StepTrailResponse {
    let dark = resolve_dark(ui, style);
    let pal = palette::for_dark(dark);
    let tokens = GlassTokens::resolve(pal, dark, style);
    let animating = trail.is_animating();

    let mut stop_clicked = false;
    let mut stop_rect = None;
    let mut clicked_step_index = None;

    let frame_resp = egui::Frame::new()
        .fill(tokens.card_fill)
        .stroke(Stroke::new(1.0, tokens.border))
        .corner_radius(CornerRadius::same(10))
        .shadow(Shadow {
            offset: [0, 4],
            blur: 12,
            spread: 0,
            color: tokens.shadow,
        })
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_min_width(240.0);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 8.0;

                // Header row: task title + elapsed clock + Stop pill
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(truncate_chars(&trail.title, 44))
                            .font(font_semibold(13.5))
                            .color(pal.text),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let (clicked, rect) =
                            paint_stop_capsule(ui, pal, &tokens, pal.danger_fill, "Stop");
                        stop_clicked = clicked;
                        stop_rect = Some(rect);

                        ui.label(
                            egui::RichText::new(format_elapsed_clock(trail.elapsed_secs))
                                .font(font_mono(11.5))
                                .color(pal.text_secondary),
                        );
                    });
                });

                // Slim thinking diagonal shimmer rail while thinking or active
                if animating {
                    let bar_w = ui.available_width().max(120.0);
                    show_thinking_shimmer_bar(ui, bar_w, 5.0, time_sec, style);
                }

                // Vertical step spine + rows
                if !trail.steps.is_empty() {
                    let row_h = 26.0_f32;
                    let total_h = (trail.steps.len() as f32) * row_h;
                    let card_w = ui.available_width().max(200.0);
                    let (trail_rect, _) =
                        ui.allocate_exact_size(Vec2::new(card_w, total_h), Sense::hover());

                    let spine_x = trail_rect.min.x + 8.0;
                    let painter = ui.painter_at(trail_rect);

                    // Draw vertical connecting spine segments between consecutive glyphs
                    for (idx, step) in trail
                        .steps
                        .iter()
                        .take(trail.steps.len().saturating_sub(1))
                        .enumerate()
                    {
                        let y0 = trail_rect.min.y + (idx as f32) * row_h + row_h * 0.5 + 8.5;
                        let y1 = trail_rect.min.y + ((idx + 1) as f32) * row_h + row_h * 0.5 - 8.5;
                        if y1 > y0 {
                            let seg_color = match step.status {
                                ActivityStepStatus::Done => with_alpha(pal.accent, 180),
                                ActivityStepStatus::Active | ActivityStepStatus::Waiting => {
                                    with_alpha(pal.accent, 110)
                                }
                                ActivityStepStatus::Failed => with_alpha(pal.error_text, 130),
                                ActivityStepStatus::Todo => tokens.border_strong,
                            };
                            painter.line_segment(
                                [Pos2::new(spine_x, y0), Pos2::new(spine_x, y1)],
                                Stroke::new(1.5, seg_color),
                            );
                        }
                    }

                    // Draw each step row with glyph, label, and right-aligned duration/countdown
                    for (idx, step) in trail.steps.iter().enumerate() {
                        let row_rect = Rect::from_min_size(
                            Pos2::new(trail_rect.min.x, trail_rect.min.y + (idx as f32) * row_h),
                            Vec2::new(trail_rect.width(), row_h),
                        );
                        let row_id = ui.id().with(("ff_activity_step", idx, &step.id));
                        let row_resp = ui.interact(row_rect, row_id, Sense::click());
                        if row_resp.hovered() {
                            painter.rect_filled(
                                row_rect,
                                6.0,
                                with_alpha(pal.control_hover, if dark { 110 } else { 90 }),
                            );
                        }
                        if row_resp.clicked() {
                            clicked_step_index = Some(idx);
                        }

                        let glyph_center = Pos2::new(spine_x, row_rect.center().y);
                        // Subtle mask circle behind glyph so spine never bleeds through
                        painter.circle_filled(glyph_center, 8.5, tokens.card_fill);
                        paint_step_glyph(
                            &painter,
                            glyph_center,
                            step.status,
                            time_sec,
                            pal,
                            dark,
                            style.reduced_motion,
                        );

                        // Right-aligned timing or waiting countdown
                        let right_text = if step.status == ActivityStepStatus::Waiting {
                            step.countdown_secs
                                .map(|s| (format!("in {s} s"), pal.warn_text))
                        } else if step.duration_ms > 0 {
                            Some((format_step_duration_ms(step.duration_ms), pal.weak_text))
                        } else {
                            None
                        };

                        let mut right_reserved = 6.0_f32;
                        if let Some((meta, meta_color)) = right_text {
                            let meta_galley =
                                painter.layout_no_wrap(meta, font_mono(11.0), meta_color);
                            let meta_size = meta_galley.size();
                            right_reserved = meta_size.x + 12.0;
                            let meta_pos = Pos2::new(
                                row_rect.max.x - meta_size.x - 4.0,
                                row_rect.center().y - meta_size.y * 0.5,
                            );
                            painter.galley(meta_pos, meta_galley, meta_color);
                        }

                        let text_font = match step.status {
                            ActivityStepStatus::Active | ActivityStepStatus::Waiting => {
                                font_semibold(12.5)
                            }
                            _ => font_body(12.5),
                        };
                        let text_color = match step.status {
                            ActivityStepStatus::Todo => pal.weak_text,
                            ActivityStepStatus::Failed => pal.error_text,
                            _ => pal.text,
                        };
                        let text_left = row_rect.min.x + 24.0;
                        let text_max_w = (row_rect.max.x - right_reserved - text_left).max(24.0);
                        let label_clip = Rect::from_min_max(
                            Pos2::new(text_left, row_rect.min.y),
                            Pos2::new(text_left + text_max_w, row_rect.max.y),
                        );
                        let label_galley =
                            painter.layout_no_wrap(step.label.clone(), text_font, text_color);
                        let label_pos =
                            Pos2::new(text_left, row_rect.center().y - label_galley.size().y * 0.5);
                        painter
                            .with_clip_rect(label_clip.intersect(painter.clip_rect()))
                            .galley(label_pos, label_galley, text_color);
                    }
                }
            });
        });

    if animating && !style.reduced_motion {
        ui.ctx().request_repaint_after(Duration::from_millis(16));
    }

    StepTrailResponse {
        stop_clicked,
        clicked_step_index,
        card_rect: frame_resp.response.rect,
        stop_rect,
    }
}

/// Complete live activity snapshot rendered by [`show_live_activity_strip`].
#[derive(Debug, Clone)]
pub struct LiveActivitySnapshot<'a> {
    pub state: ActivityBuddyState,
    pub detail: Option<&'a str>,
    pub companion_on: bool,
    pub confirm_pending: bool,
    pub mic_level: f32,
    pub recent_mic_samples: &'a [f32],
    pub time_sec: f64,
    pub mode_badge: Option<&'a str>,
    pub trail: Option<&'a ActivityTaskTrail>,
}

impl Default for LiveActivitySnapshot<'_> {
    fn default() -> Self {
        Self {
            state: ActivityBuddyState::Idle,
            detail: None,
            companion_on: true,
            confirm_pending: false,
            mic_level: 0.0,
            recent_mic_samples: &[],
            time_sec: 0.0,
            mode_badge: None,
            trail: None,
        }
    }
}

/// Combined interaction and geometry response from [`show_live_activity_strip`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveActivityResponse {
    pub indicator_kind: IndicatorKind,
    pub stop_clicked: bool,
    pub clicked_step_index: Option<usize>,
    pub pill_rect: Option<Rect>,
    pub stop_rect: Option<Rect>,
    pub trail_rect: Option<Rect>,
}

/// Composite entry point that renders the appropriate Freefall live activity
/// indicators (live mic waveform pill when listening, status pill/capsule with
/// diagonal thinking shimmer when acting/done/error, and optional step-progress
/// trail card).
pub fn show_live_activity_strip(
    ui: &mut egui::Ui,
    snapshot: &LiveActivitySnapshot<'_>,
    style: &ActivityStyle,
) -> LiveActivityResponse {
    let indicator_kind = ActivityIndicator::kind(
        snapshot.state,
        snapshot.companion_on,
        snapshot.confirm_pending,
    );
    let mut stop_clicked = false;
    let mut clicked_step_index = None;
    let mut pill_rect = None;
    let mut stop_rect = None;
    let mut trail_rect = None;

    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 8.0;

        if snapshot.state == ActivityBuddyState::Listening {
            let mic_cfg = MicWaveformConfig {
                active: true,
                mic_level: snapshot.mic_level,
                recent_samples: snapshot.recent_mic_samples,
                time_sec: snapshot.time_sec,
                caption: snapshot.detail.or(Some("Listening")),
                bar_count: MIC_WAVEFORM_DEFAULT_BARS,
                show_stop: true,
                telemetry_sky: false,
            };
            let resp = show_mic_waveform_pill(ui, &mic_cfg, style);
            stop_clicked |= resp.stop_clicked;
            pill_rect = Some(resp.pill_rect);
            stop_rect = resp.stop_rect;
        } else if indicator_kind != IndicatorKind::None {
            let pill_cfg = ActivityPillConfig {
                state: snapshot.state,
                detail: snapshot.detail,
                companion_on: snapshot.companion_on,
                confirm_pending: snapshot.confirm_pending,
                time_sec: snapshot.time_sec,
                mic_level: snapshot.mic_level,
                mode_badge: snapshot.mode_badge,
                show_stop: true,
            };
            let resp = show_activity_pill(ui, &pill_cfg, style);
            stop_clicked |= resp.stop_clicked;
            pill_rect = Some(resp.pill_rect);
            stop_rect = resp.stop_rect;
        }

        if let Some(trail) = snapshot.trail
            && (!trail.steps.is_empty() || trail.active_state.is_acting())
        {
            let resp = show_step_progress_trail(ui, trail, snapshot.time_sec, style);
            stop_clicked |= resp.stop_clicked;
            clicked_step_index = resp.clicked_step_index;
            trail_rect = Some(resp.card_rect);
            if stop_rect.is_none() {
                stop_rect = resp.stop_rect;
            }
        }
    });

    LiveActivityResponse {
        indicator_kind,
        stop_clicked,
        clicked_step_index,
        pill_rect,
        stop_rect,
        trail_rect,
    }
}

/// Paints an unmistakable >= 24 pt `"Stop"` capsule button with a crisp 7x7
/// rounded square stop icon and word label.
fn paint_stop_capsule(
    ui: &mut egui::Ui,
    pal: &Palette,
    tokens: &GlassTokens,
    glyph_color: Color32,
    label: &str,
) -> (bool, Rect) {
    let font: FontId = font_semibold(12.0);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font, pal.text);
    let content_w = 7.0 + 5.0 + galley.size().x;
    let width = (content_w + 16.0).max(ActivityIndicator::STOP_HIT_PT);
    let height = ActivityIndicator::STOP_HIT_PT;

    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click());
    if ui.is_rect_visible(rect) {
        let fill = if response.is_pointer_button_down_on() {
            tokens.stop_active
        } else if response.hovered() {
            tokens.stop_hover
        } else {
            tokens.stop_fill
        };
        let stroke = if response.hovered() {
            Stroke::new(1.0, pal.accent)
        } else {
            Stroke::new(0.75, tokens.border_strong)
        };
        let p = ui.painter();
        p.rect(rect, height * 0.5, fill, stroke, StrokeKind::Inside);

        let icon_rect = Rect::from_min_size(
            Pos2::new(rect.min.x + 8.0, rect.center().y - 3.5),
            Vec2::splat(7.0),
        );
        p.rect_filled(icon_rect, 1.5, glyph_color);

        let text_pos = Pos2::new(
            icon_rect.max.x + 5.0,
            rect.center().y - galley.size().y * 0.5,
        );
        p.galley(text_pos, galley, pal.text);
    }

    (response.clicked(), rect)
}

fn resolve_dark(ui: &egui::Ui, style: &ActivityStyle) -> bool {
    style.dark_override.unwrap_or(ui.visuals().dark_mode)
}

fn sanitize_unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    match text.char_indices().nth(max_chars) {
        Some((idx, _)) => text[..idx].to_owned(),
        None => text.to_owned(),
    }
}

fn with_alpha(c: Color32, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), alpha)
}

fn lerp_pos2(a: Pos2, b: Pos2, t: f32) -> Pos2 {
    Pos2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
}

fn lerp_color32(a: Color32, b: Color32, t: f32) -> Color32 {
    let k = t.clamp(0.0, 1.0);
    let mix =
        |x: u8, y: u8| -> u8 { (f32::from(x) + (f32::from(y) - f32::from(x)) * k).round() as u8 };
    Color32::from_rgba_unmultiplied(
        mix(a.r(), b.r()),
        mix(a.g(), b.g()),
        mix(a.b(), b.b()),
        mix(a.a(), b.a()),
    )
}

fn rect_contains_rect(outer: Rect, inner: Rect) -> bool {
    outer.min.x <= inner.min.x
        && inner.max.x <= outer.max.x
        && outer.min.y <= inner.min.y
        && inner.max.y <= outer.max.y
}

fn rects_overlap_strict(a: Rect, b: Rect) -> bool {
    a.min.x < b.max.x && b.min.x < a.max.x && a.min.y < b.max.y && b.min.y < a.max.y
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::apply_studio_visuals;

    /// 1440 x 900 main screen: 25 pt top bar, 70 pt bottom taskbar/dock.
    fn sample_visible() -> Rect {
        Rect::from_min_size(Pos2::new(0.0, 25.0), Vec2::new(1440.0, 805.0))
    }

    fn sample_capsule_size() -> Vec2 {
        Vec2::new(200.0, 28.0)
    }

    #[test]
    fn every_task_state_shows_indicator_with_companion_on_or_off() {
        for state in [
            ActivityBuddyState::Thinking,
            ActivityBuddyState::Working,
            ActivityBuddyState::Waiting,
            ActivityBuddyState::Paused,
        ] {
            assert!(ActivityIndicator::acting(state));
            assert_eq!(
                ActivityIndicator::kind(state, true, false),
                IndicatorKind::Pill
            );
            assert_eq!(
                ActivityIndicator::kind(state, false, false),
                IndicatorKind::Capsule
            );
        }
        // Done and Error terminate the task in the same place.
        assert_eq!(
            ActivityIndicator::kind(ActivityBuddyState::Done, false, false),
            IndicatorKind::Capsule
        );
        assert_eq!(
            ActivityIndicator::kind(ActivityBuddyState::Error, false, false),
            IndicatorKind::Capsule
        );
        assert_eq!(
            ActivityIndicator::kind(ActivityBuddyState::Idle, false, false),
            IndicatorKind::None
        );
        // A pending confirmation always shows, even when companion is off and state is Idle.
        assert_eq!(
            ActivityIndicator::kind(ActivityBuddyState::Idle, false, true),
            IndicatorKind::Capsule
        );
        assert_eq!(
            ActivityIndicator::kind(ActivityBuddyState::Idle, true, true),
            IndicatorKind::Pill
        );
    }

    #[test]
    fn seen_means_ordered_in_opaque_uncovered_and_drawn() {
        let on = IndicatorSeen::new(true, 1.0, true, true);
        assert!(ActivityIndicator::seen(&on));

        let mut s = on;
        s.ordered_in = false;
        assert!(!ActivityIndicator::seen(&s));

        s = on;
        s.alpha = 0.2;
        assert!(!ActivityIndicator::seen(&s));

        s = on;
        s.alpha = ActivityIndicator::MIN_ALPHA;
        assert!(ActivityIndicator::seen(&s));

        s = on;
        s.occlusion_visible = false;
        assert!(!ActivityIndicator::seen(&s));

        s = on;
        s.drawn = false;
        assert!(!ActivityIndicator::seen(&s));
    }

    #[test]
    fn capsule_sits_outside_the_front_window() {
        let visible = sample_visible();
        let size = sample_capsule_size();
        let window = Rect::from_min_size(Pos2::new(300.0, 100.0), Vec2::new(800.0, 500.0));
        let origin = ActivityIndicator::capsule_origin(size, Some(window), visible);
        let placed = Rect::from_min_size(origin, size);
        assert!(!rects_overlap_strict(placed, window));
        assert!(rect_contains_rect(visible, placed));
        assert_eq!(origin, Pos2::new(300.0, 608.0));
    }

    #[test]
    fn capsule_tries_other_edges_and_never_takes_top_right() {
        let visible = sample_visible();
        let size = sample_capsule_size();

        // No room below -> goes above the window's top-left.
        let bottom_hugging = Rect::from_min_size(Pos2::new(300.0, 200.0), Vec2::new(800.0, 620.0));
        let above = ActivityIndicator::capsule_origin(size, Some(bottom_hugging), visible);
        assert_eq!(above, Pos2::new(300.0, 200.0 - 8.0 - 28.0));

        // Full visible or fullscreen window -> bottom-left corner fallback, never top-right.
        for window in [
            visible,
            Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 900.0)),
        ] {
            let origin = ActivityIndicator::capsule_origin(size, Some(window), visible);
            assert_eq!(origin, Pos2::new(8.0, visible.max.y - 8.0 - size.y));
        }

        // No front window -> bottom-left quadrant.
        let none_origin = ActivityIndicator::capsule_origin(size, None, visible);
        assert!(none_origin.x < visible.center().x);
        assert!(none_origin.y > visible.center().y);
    }

    #[test]
    fn capsule_only_takes_clicks_on_its_stop_button() {
        let capsule = Rect::from_min_size(Pos2::new(300.0, 608.0), Vec2::new(200.0, 28.0));
        let stop = Rect::from_min_size(Pos2::new(440.0, 610.0), Vec2::new(56.0, 24.0));
        let pill = Rect::from_min_size(Pos2::new(700.0, 400.0), Vec2::new(220.0, 28.0));

        let off =
            ActivityIndicator::click_rect(false, false, false, None, Some(capsule), Some(stop));
        assert_eq!(off, Some(stop.expand(2.0)));
        assert!(!off.unwrap().contains(Pos2::new(310.0, 620.0)));

        // Pending confirmation takes whole capsule and ignores yields.
        assert_eq!(
            ActivityIndicator::click_rect(false, true, true, None, Some(capsule), Some(stop)),
            Some(capsule.expand(2.0))
        );
        // Companion on takes the whole pill.
        assert_eq!(
            ActivityIndicator::click_rect(true, false, false, Some(pill), None, Some(stop)),
            Some(pill.expand(2.0))
        );
        // Non-confirm status pill yields while agent clicks.
        assert_eq!(
            ActivityIndicator::click_rect(false, false, true, None, Some(capsule), Some(stop)),
            None
        );
    }

    #[test]
    fn watch_counts_what_the_brain_got_with_nothing_on_screen() {
        let watch = IndicatorWatch::new();
        assert!(!watch.check(IndicatorWatchEvent::Frame, 1.0)); // idle: ignored

        watch.publish(true, false, 10.0);
        assert!(!watch.check(IndicatorWatchEvent::Frame, 10.1)); // within 0.3 s grace

        watch.publish(true, true, 10.2);
        assert!(!watch.check(IndicatorWatchEvent::Command, 10.3)); // visible

        watch.publish(true, false, 11.0); // hidden mid-task past grace
        assert!(watch.check(IndicatorWatchEvent::Frame, 11.0));
        assert!(watch.check(IndicatorWatchEvent::Command, 11.0));

        assert_eq!(
            watch.counts(),
            IndicatorWatchCounts {
                frames: 2,
                frame_misses: 1,
                commands: 2,
                command_misses: 1,
            }
        );

        watch.publish(false, false, 12.0);
        assert!(!watch.check(IndicatorWatchEvent::Frame, 12.0));
        assert_eq!(watch.counts().misses(), 2);

        watch.reset();
        assert_eq!(watch.counts(), IndicatorWatchCounts::default());
        assert!(!watch.is_acting());
        assert!(!watch.is_shown());
    }

    #[test]
    fn stop_has_24_point_target_and_protocol_labels_map_cleanly() {
        assert_eq!(ActivityIndicator::STOP_HIT_PT, 24.0);
        assert_eq!(
            ActivityBuddyState::from_protocol_label("Listening"),
            ActivityBuddyState::Listening
        );
        assert_eq!(
            ActivityBuddyState::from_protocol_label("Waiting for you"),
            ActivityBuddyState::Waiting
        );
        assert_eq!(
            ActivityBuddyState::from_protocol_label("Unknown"),
            ActivityBuddyState::Idle
        );

        let long_detail = "Clicking the Save Changes button in Settings";
        let formatted = ActivityBuddyState::Working.format_label(Some(long_detail));
        assert_eq!(
            formatted.chars().count(),
            ActivityIndicator::WORKING_DETAIL_MAX_CHARS
        );
        assert_eq!(ActivityBuddyState::Idle.format_label(Some("ignored")), "");
    }

    #[test]
    fn shimmer_phase_and_diagonal_quad_sweep_cleanly() {
        assert!((shimmer_phase(0.0) - 0.0).abs() < 1e-5);
        assert!((shimmer_phase(0.55) - 0.5).abs() < 1e-4);
        assert!((shimmer_phase(1.1) - 0.0).abs() < 1e-5);
        assert!(shimmer_phase(-0.275) > 0.7);
        assert_eq!(shimmer_phase(f64::NAN), 0.0);

        let rect = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(200.0, 12.0));
        let q0 = shimmer_band_quad(rect, 0.0, 40.0);
        let q1 = shimmer_band_quad(rect, 1.0, 40.0);
        assert!(q1[0].x > q0[0].x);
        // Diagonal shear: top edge leads bottom edge to the right (25 deg tilt).
        assert!(q0[0].x > q0[3].x);
        assert!((q0[0].y - rect.min.y).abs() < 1e-5);
        assert!((q0[3].y - rect.max.y).abs() < 1e-5);
    }

    #[test]
    fn waveform_bar_heights_clamped_symmetric_and_nan_safe() {
        let silent = waveform_bar_heights(0.0, &[], 0.0, 13, true);
        assert_eq!(silent.len(), 13);
        for &h in &silent {
            assert!((0.12..=1.0).contains(&h));
        }

        // Reduced motion produces perfectly symmetric center-weighted bars.
        let loud = waveform_bar_heights(0.85, &[], 1.25, 13, true);
        assert!(loud[6] > loud[0]);
        assert!((loud[0] - loud[12]).abs() < 1e-5);
        assert!((loud[3] - loud[9]).abs() < 1e-5);

        // NaN / infinite inputs never panic or emit NaN.
        let nan_bars = waveform_bar_heights(f32::NAN, &[f32::INFINITY, -5.0], f64::NAN, 7, false);
        assert_eq!(nan_bars.len(), 7);
        let all_valid = nan_bars
            .iter()
            .all(|v| v.is_finite() && *v >= 0.12 && *v <= 1.0);
        assert!(all_valid);
    }

    #[test]
    fn clock_and_step_duration_formatting() {
        assert_eq!(format_elapsed_clock(-3.0), "0:00");
        assert_eq!(format_elapsed_clock(0.0), "0:00");
        assert_eq!(format_elapsed_clock(65.9), "1:05");
        assert_eq!(format_step_duration_ms(850), "0.9 s");
        assert_eq!(format_step_duration_ms(12_400), "12.4 s");
        assert_eq!(format_step_duration_ms(65_000), "1:05");
    }

    #[test]
    fn headless_egui_renders_all_activity_indicators_dark_and_light() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let mut trail = ActivityTaskTrail::new("Export monthly revenue sheet");
        trail.elapsed_secs = 14.0;
        trail.active_state = ActivityBuddyState::Thinking;
        trail.steps = vec![
            ActivityStep::new("1", "Focus Excel workbook", ActivityStepStatus::Done)
                .with_duration_ms(920),
            ActivityStep::new("2", "Filter Q4 rows", ActivityStepStatus::Active)
                .with_duration_ms(2_100),
            ActivityStep::new("3", "Confirm overwrite", ActivityStepStatus::Waiting)
                .with_countdown_secs(4),
            ActivityStep::new("4", "Save PDF report", ActivityStepStatus::Todo),
            ActivityStep::new("5", "Upload fallback", ActivityStepStatus::Failed)
                .with_duration_ms(400),
        ];

        for dark in [true, false] {
            for reduced_motion in [false, true] {
                let style = ActivityStyle {
                    reduced_motion,
                    high_contrast: !dark,
                    solid_surface: false,
                    dark_override: Some(dark),
                };
                for &state in ActivityBuddyState::ALL {
                    let mut strip_resp = None;
                    let mut out = ctx.run_ui(
                        egui::RawInput {
                            screen_rect: Some(Rect::from_min_size(
                                Pos2::ZERO,
                                Vec2::new(640.0, 480.0),
                            )),
                            ..Default::default()
                        },
                        |ui| {
                            let snap = LiveActivitySnapshot {
                                state,
                                detail: Some("Running studio step"),
                                companion_on: true,
                                confirm_pending: state == ActivityBuddyState::Waiting,
                                mic_level: 0.62,
                                recent_mic_samples: &[0.2, 0.5, 0.8, 0.4, 0.6],
                                time_sec: 0.44,
                                mode_badge: Some("Guide"),
                                trail: Some(&trail),
                            };
                            strip_resp = Some(show_live_activity_strip(ui, &snap, &style));
                        },
                    );
                    out.textures_delta.clear();
                    let resp = strip_resp.expect("strip rendered");
                    assert!(resp.trail_rect.is_some());
                    if state == ActivityBuddyState::Listening || state.has_word() {
                        assert!(resp.pill_rect.is_some());
                        let stop = resp.stop_rect.expect("stop rect present");
                        assert!(stop.height() >= ActivityIndicator::STOP_HIT_PT);
                    }
                }
            }
        }
    }

    #[test]
    fn headless_egui_mic_waveform_pill_stop_button_responds_to_click() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let style = ActivityStyle {
            dark_override: Some(true),
            ..Default::default()
        };
        let cfg = MicWaveformConfig {
            active: true,
            mic_level: 0.72,
            recent_samples: &[0.1, 0.4, 0.9, 0.6, 0.3],
            time_sec: 1.35,
            caption: Some("Listening"),
            bar_count: 13,
            show_stop: true,
            telemetry_sky: false,
        };

        // Pass 1: measure layout and locate Stop button center.
        let mut stop_center = Pos2::ZERO;
        let mut out1 = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(480.0, 200.0))),
                ..Default::default()
            },
            |ui| {
                let r = show_mic_waveform_pill(ui, &cfg, &style);
                assert!(r.peak_level > 0.2);
                let sr = r.stop_rect.expect("stop rect");
                assert!(sr.height() >= ActivityIndicator::STOP_HIT_PT);
                stop_center = sr.center();
            },
        );
        out1.textures_delta.clear();

        // Pass 2: press + release pointer on Stop button.
        let mut clicked = false;
        let mut out2 = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(480.0, 200.0))),
                events: vec![
                    egui::Event::PointerMoved(stop_center),
                    egui::Event::PointerButton {
                        pos: stop_center,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::NONE,
                    },
                    egui::Event::PointerButton {
                        pos: stop_center,
                        button: egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            },
            |ui| {
                let r = show_mic_waveform_pill(ui, &cfg, &style);
                clicked = r.stop_clicked;
            },
        );
        out2.textures_delta.clear();
        assert!(
            clicked,
            "clicking Stop button inside mic waveform pill should fire stop_clicked"
        );
    }

    #[test]
    fn headless_egui_capsule_shimmer_and_step_trail_progress() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let style = ActivityStyle {
            dark_override: Some(true),
            ..Default::default()
        };

        let mut trail = ActivityTaskTrail::new("Rename screenshots");
        trail.elapsed_secs = 5.0;
        trail.active_state = ActivityBuddyState::Working;
        trail.steps = vec![
            ActivityStep::new("s1", "Open folder", ActivityStepStatus::Done).with_duration_ms(450),
            ActivityStep::new("s2", "Apply date prefix", ActivityStepStatus::Active),
            ActivityStep::new("s3", "Verify count", ActivityStepStatus::Todo),
        ];
        assert_eq!(trail.progress_counts(), (1, 3));
        assert!(trail.is_animating());

        let mut shimmer_rect = Rect::NOTHING;
        let mut pill_resp = None;
        let mut trail_resp = None;
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(500.0, 400.0))),
                ..Default::default()
            },
            |ui| {
                shimmer_rect = show_thinking_shimmer_bar(ui, 220.0, 6.0, 0.33, &style);
                let pill_cfg = ActivityPillConfig {
                    state: ActivityBuddyState::Thinking,
                    detail: None,
                    companion_on: false,
                    confirm_pending: false,
                    time_sec: 0.33,
                    mic_level: 0.0,
                    mode_badge: Some("Background"),
                    show_stop: true,
                };
                pill_resp = Some(show_activity_pill(ui, &pill_cfg, &style));
                trail_resp = Some(show_step_progress_trail(ui, &trail, 0.33, &style));
            },
        );
        out.textures_delta.clear();

        assert_eq!(shimmer_rect.width(), 220.0);
        assert_eq!(shimmer_rect.height(), 6.0);
        let pr = pill_resp.expect("pill rendered");
        assert_eq!(pr.kind, IndicatorKind::Capsule);
        assert!(pr.stop_rect.expect("stop rect").height() >= ActivityIndicator::STOP_HIT_PT);
        let tr = trail_resp.expect("trail rendered");
        assert!(tr.card_rect.height() > 80.0);
        assert!(tr.stop_rect.is_some());
    }
}
