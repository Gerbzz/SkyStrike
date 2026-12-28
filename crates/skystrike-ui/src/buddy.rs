//! SkyStrike's living companion cursor ("The Drop" + 5 selectable OG-style silhouettes) in 100%
//! pure Rust `tiny-skia`: quadratic Bezier flight with upward arc lift, travel-tangent tilt
//! clamping, 6-dot fading flight trail, breathing idle animation, mic-reactive listening rings,
//! local 64x64 thinking diagonal shimmer band, click ripple shockwave, done landing burst,
//! embedded white inner state glyphs across all active modes, and an auto-flipping translucent
//! obsidian caption pill.

use std::f32::consts::PI;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use tiny_skia::{
    Color, FillRule, GradientStop, LineCap, LineJoin, LinearGradient, Mask, Paint, Path,
    PathBuilder, Pixmap, PixmapPaint, Point, SpreadMode, Stroke, Transform,
};

use crate::draw_layer::{
    draw_obsidian_callout_pill, measure_vector_text, paint_scaled, scale_alpha,
};
use crate::theme::companion;

/// Snappy flight duration bounds (`0.12..=0.28 s`) so Paint strokes and rapid multi-step UI
/// actions stay responsive without lagging behind real cursor movements.
pub const SNAPPY_MIN_FLIGHT_S: f64 = 0.12;
pub const SNAPPY_MAX_FLIGHT_S: f64 = 0.28;

/// Local bounding-box edge length (in pixels) for the Thinking diagonal shimmer mask & buffer,
/// avoiding full-desktop multi-MB `Mask` allocations on every Thinking frame.
pub const SHIMMER_MASK_SIZE: u32 = 64;

/// Selectable OG-style companion cursor silhouettes, all rendered with SkyStrike's signature
/// glossy gradient body, specular crescent highlight, crisp `1.8px` bright white outer rim, and
/// centered embedded white state glyph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CursorStyle {
    OgDrop,
    BadgePin,
    ShieldCrest,
    AeroGem,
    #[default]
    OrbitalBadge,
    CometCore,
}

impl CursorStyle {
    /// All 6 selectable cursor silhouettes in UI picker order.
    pub const ALL: [CursorStyle; 6] = [
        Self::OgDrop,
        Self::BadgePin,
        Self::ShieldCrest,
        Self::AeroGem,
        Self::OrbitalBadge,
        Self::CometCore,
    ];

    /// Human-readable display label shown in Settings -> Appearance.
    pub fn label(self) -> &'static str {
        match self {
            Self::OgDrop => "OG Drop",
            Self::BadgePin => "Badge Pin",
            Self::ShieldCrest => "Shield Crest",
            Self::AeroGem => "Aero Gem",
            Self::OrbitalBadge => "Orbital Badge",
            Self::CometCore => "Comet Core",
        }
    }
}

/// Visual & behavioral mode of the living SkyStrike companion cursor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BuddyMode {
    Hidden,
    Idle,
    Listening { mic_level: f32 },
    Thinking,
    Flying,
    Working,
    Done,
    Paused,
    Error,
}

impl BuddyMode {
    /// Returns `true` for every visible mode except [`BuddyMode::Hidden`].
    pub fn is_visible(self) -> bool {
        !matches!(self, Self::Hidden)
    }

    /// Default caption shown on the floating obsidian pill when no custom caption is provided.
    pub fn default_caption(self) -> Option<&'static str> {
        match self {
            Self::Hidden => None,
            Self::Idle => Some("SkyStrike"),
            Self::Listening { .. } => Some("Listening..."),
            Self::Thinking => Some("Thinking..."),
            Self::Flying => Some("Moving..."),
            Self::Working => Some("Working..."),
            Self::Done => Some("Done"),
            Self::Paused => Some("Paused"),
            Self::Error => Some("Error"),
        }
    }

    /// Accent color for the status dot and drop shadow halo.
    pub fn accent_color(self) -> [u8; 4] {
        match self {
            Self::Paused => companion::HOLD,
            Self::Error => companion::ERROR,
            Self::Done => companion::LANDED_EMERALD,
            _ => companion::STRIKE_ORANGE,
        }
    }

    /// Top-left -> mid -> bottom-right linear gradient colors for the cursor body.
    fn body_gradient(self) -> ([u8; 4], [u8; 4], [u8; 4]) {
        match self {
            Self::Paused => (companion::HOLD_HI, companion::HOLD, companion::HOLD_DEEP),
            Self::Error => (companion::ERROR_HI, companion::ERROR, companion::ERROR_DEEP),
            Self::Done => (
                [0x4A, 0xDE, 0x80, 0xFF],
                companion::LANDED_EMERALD,
                [0x15, 0x80, 0x3D, 0xFF],
            ),
            _ => (
                companion::STRIKE_ORANGE_HI,
                companion::STRIKE_ORANGE,
                companion::STRIKE_ORANGE_DEEP,
            ),
        }
    }
}

/// Quadratic Bezier flight plan for The Drop, clean-room ported from Freefall's `Flight.swift`.
/// Always arcs UP the screen (`-Y` normal) toward the target with smooth cubic ease-in-out timing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuddyFlight {
    pub start: (f32, f32),
    pub control: (f32, f32),
    pub end: (f32, f32),
    pub duration_s: f64,
    pub start_s: f64,
}

impl BuddyFlight {
    /// Arc height lifting the midpoint along the upward `-Y` unit normal.
    pub fn arc_lift(dist: f32) -> f32 {
        (dist * 0.22).min(110.0)
    }

    /// Distance-scaled snappy flight duration clamped smoothly to `0.12..=0.28 s`.
    pub fn flight_duration(dist: f32) -> f64 {
        (f64::from(dist) / 2800.0).clamp(SNAPPY_MIN_FLIGHT_S, SNAPPY_MAX_FLIGHT_S)
    }

    /// Plans a quadratic Bezier flight from `from` to `to` starting at `start_s`.
    pub fn plan(from: (f32, f32), to: (f32, f32), start_s: f64) -> Self {
        let dx = to.0 - from.0;
        let dy = to.1 - from.1;
        let d = dx.hypot(dy).max(0.001);
        let mid = ((from.0 + to.0) * 0.5, (from.1 + to.1) * 0.5);
        // Two unit normals of from->to; always choose the one pointing UP the screen (-Y).
        let (mut nx, mut ny) = (-dy / d, dx / d);
        if ny > 0.0 || (ny == 0.0 && nx > 0.0) {
            nx = -nx;
            ny = -ny;
        }
        let lift = Self::arc_lift(d);
        let control = (mid.0 + nx * lift, mid.1 + ny * lift);
        Self {
            start: from,
            control,
            end: to,
            duration_s: Self::flight_duration(d),
            start_s,
        }
    }

    /// Cubic ease-in-out curve mapping `0.0..=1.0` -> `0.0..=1.0`.
    pub fn ease_in_out_cubic(u: f64) -> f64 {
        let u = u.clamp(0.0, 1.0);
        if u < 0.5 {
            4.0 * u * u * u
        } else {
            1.0 - (-2.0 * u + 2.0).powi(3) / 2.0
        }
    }

    /// Linear progress `0.0..=1.0` at `now_s`.
    pub fn progress(&self, now_s: f64) -> f64 {
        ((now_s - self.start_s) / self.duration_s.max(1e-6)).clamp(0.0, 1.0)
    }

    /// Returns `true` when the flight has reached its target.
    pub fn finished(&self, now_s: f64) -> bool {
        now_s >= self.start_s + self.duration_s
    }

    /// Evaluates the quadratic Bezier position at eased parameter `e in 0..=1`.
    pub fn point(&self, e: f64) -> (f32, f32) {
        let e = e.clamp(0.0, 1.0) as f32;
        let omt = 1.0 - e;
        let a = omt * omt;
        let b = 2.0 * omt * e;
        let c = e * e;
        (
            a * self.start.0 + b * self.control.0 + c * self.end.0,
            a * self.start.1 + b * self.control.1 + c * self.end.1,
        )
    }

    /// Evaluates the quadratic Bezier first derivative (velocity tangent) at eased parameter `e`.
    pub fn tangent(&self, e: f64) -> (f32, f32) {
        let e = e.clamp(0.0, 1.0) as f32;
        let omt = 1.0 - e;
        (
            2.0 * omt * (self.control.0 - self.start.0) + 2.0 * e * (self.end.0 - self.control.0),
            2.0 * omt * (self.control.1 - self.start.1) + 2.0 * e * (self.end.1 - self.control.1),
        )
    }

    /// Returns `(x, y, tilt_deg, scale)` of the Drop at `now_s`:
    /// rotates into travel tangent clamped to `±28°` and scales `1.0 + 0.12 * sin(pi * u)`.
    pub fn pose(&self, now_s: f64) -> (f32, f32, f32, f32) {
        let u = self.progress(now_s);
        let e = Self::ease_in_out_cubic(u);
        let (tx, ty) = self.tangent(e);
        // The Drop's pointer tip points up-left (-135°) at rest.
        let mut angle = ty.atan2(tx).to_degrees() + 135.0;
        while angle > 180.0 {
            angle -= 360.0;
        }
        while angle < -180.0 {
            angle += 360.0;
        }
        let w = (std::f64::consts::PI * u).sin() as f32;
        let tilt_deg = (angle * w).clamp(-companion::MAX_TILT_DEG, companion::MAX_TILT_DEG);
        let scale = 1.0 + 0.12 * w;
        let (px, py) = self.point(e);
        (px, py, tilt_deg, scale)
    }

    /// Returns up to 6 fading glowing dot samples behind the flying cursor:
    /// `(x, y, diameter, opacity)`, newest first.
    pub fn trail(&self, now_s: f64) -> Vec<(f32, f32, f32, f32)> {
        let mut out = Vec::with_capacity(companion::TRAIL_SAMPLES);
        self.for_each_trail_sample(now_s, |x, y, d, a| out.push((x, y, d, a)));
        out
    }

    /// Zero-allocation iterator over up to 6 fading glowing dot samples behind the flying cursor.
    fn for_each_trail_sample(&self, now_s: f64, mut f: impl FnMut(f32, f32, f32, f32)) {
        if self.finished(now_s) {
            return;
        }
        let n = companion::TRAIL_SAMPLES;
        let step_s = (self.duration_s * 0.085).clamp(0.010, companion::TRAIL_STEP_S);
        for i in 1..=n {
            let t = now_s - (i as f64) * step_s;
            if t <= self.start_s {
                break;
            }
            let k = (i - 1) as f32 / (n - 1).max(1) as f32;
            let e = Self::ease_in_out_cubic(self.progress(t));
            let (px, py) = self.point(e);
            let diameter = 7.5 - 5.3 * k;
            let opacity = 0.55 * (1.0 - k * 0.85);
            f(px, py, diameter, opacity);
        }
    }
}

/// Complete live state for SkyStrike's companion cursor ("The Drop").
#[derive(Debug, Clone, PartialEq)]
pub struct BuddyState {
    pub x: f32,
    pub y: f32,
    pub mode: BuddyMode,
    pub style: CursorStyle,
    pub flight: Option<BuddyFlight>,
    pub caption: Option<String>,
    pub burst_start_s: Option<f64>,
    pub click_ripple_start_s: Option<f64>,
    pub click_ripple_pos: Option<(f32, f32)>,
    pub born_s: f64,
}

impl Default for BuddyState {
    fn default() -> Self {
        Self {
            x: 160.0,
            y: 140.0,
            mode: BuddyMode::Hidden,
            style: CursorStyle::default(),
            flight: None,
            caption: None,
            burst_start_s: None,
            click_ripple_start_s: None,
            click_ripple_pos: None,
            born_s: 0.0,
        }
    }
}

impl BuddyState {
    /// Creates a new companion state at `(x, y)` in [`BuddyMode::Idle`].
    pub fn new(x: f32, y: f32, born_s: f64) -> Self {
        Self {
            x,
            y,
            mode: BuddyMode::Idle,
            style: CursorStyle::default(),
            flight: None,
            caption: None,
            burst_start_s: None,
            click_ripple_start_s: None,
            click_ripple_pos: None,
            born_s,
        }
    }

    /// Updates the selectable cursor silhouette style.
    pub fn set_style(&mut self, style: CursorStyle) {
        self.style = style;
    }

    /// Updates the mode and optional caption; triggers the Done landing burst when entering `Done`.
    pub fn set_mode(&mut self, mode: BuddyMode, caption: Option<String>, now_s: f64) {
        let was_done = matches!(self.mode, BuddyMode::Done);
        self.mode = mode;
        self.caption = caption;
        if matches!(mode, BuddyMode::Hidden) {
            self.flight = None;
            self.burst_start_s = None;
            self.click_ripple_start_s = None;
            self.click_ripple_pos = None;
        } else if matches!(mode, BuddyMode::Done) && !was_done {
            self.burst_start_s = Some(now_s);
        }
    }

    /// Launches a smooth quadratic Bezier flight from the current position to `(to_x, to_y)`.
    pub fn fly_to(&mut self, to_x: f32, to_y: f32, caption: Option<String>, now_s: f64) {
        let (cur_x, cur_y) = self.current_tip(now_s);
        self.x = cur_x;
        self.y = cur_y;
        self.flight = Some(BuddyFlight::plan((cur_x, cur_y), (to_x, to_y), now_s));
        self.mode = BuddyMode::Flying;
        if caption.is_some() {
            self.caption = caption;
        }
    }

    /// Triggers an expanding Strike Orange click shockwave ripple at `(x, y)`.
    pub fn trigger_click(&mut self, x: f32, y: f32, now_s: f64) {
        if self.flight.is_none() {
            self.x = x;
            self.y = y;
        }
        self.click_ripple_start_s = Some(now_s);
        self.click_ripple_pos = Some((x, y));
    }

    /// Advances flight completion and expires completed ripples/bursts.
    pub fn advance(&mut self, now_s: f64) {
        if let Some(flight) = self.flight
            && flight.finished(now_s)
        {
            self.x = flight.end.0;
            self.y = flight.end.1;
            self.flight = None;
            if matches!(self.mode, BuddyMode::Flying) {
                self.mode = BuddyMode::Working;
            }
        }
        if let Some(start) = self.click_ripple_start_s
            && now_s - start >= companion::CLICK_RIPPLE_DURATION_S
        {
            self.click_ripple_start_s = None;
            self.click_ripple_pos = None;
        }
        if let Some(start) = self.burst_start_s
            && now_s - start >= companion::DONE_BURST_DURATION_S
        {
            self.burst_start_s = None;
        }
    }

    /// Returns the active tip position `(x, y)` in global screen coordinates at `now_s`.
    pub fn current_tip(&self, now_s: f64) -> (f32, f32) {
        if let Some(flight) = self.flight {
            let (px, py, _, _) = flight.pose(now_s);
            (px, py)
        } else {
            (self.x, self.y)
        }
    }

    /// Returns `true` if the buddy requires frame updates (visible or animating ripple/burst).
    pub fn is_animating(&self, now_s: f64) -> bool {
        self.desired_tick_ms(now_s).is_some()
    }

    /// Computes the optimal animation timer cadence (ms): `16 ms` (60 FPS) during active motion,
    /// listening, thinking, working, click ripples, or landing bursts; `50 ms` (20 FPS) for the
    /// gentle settled breathing wave (`Idle`/`Paused`/`Error`/settled `Done`); `None` when hidden.
    pub fn desired_tick_ms(&self, now_s: f64) -> Option<u32> {
        let active_ripple = self
            .click_ripple_start_s
            .is_some_and(|start| now_s - start < companion::CLICK_RIPPLE_DURATION_S);
        let active_burst = self
            .burst_start_s
            .is_some_and(|start| now_s - start < companion::DONE_BURST_DURATION_S);
        if self.flight.is_some() || active_ripple || active_burst {
            return Some(16);
        }
        match self.mode {
            BuddyMode::Hidden => None,
            BuddyMode::Listening { .. }
            | BuddyMode::Thinking
            | BuddyMode::Flying
            | BuddyMode::Working => Some(16),
            BuddyMode::Idle | BuddyMode::Done | BuddyMode::Paused | BuddyMode::Error => Some(50),
        }
    }

    /// Resolves the caption string to display on the obsidian pill (`Some("")` hides the pill).
    pub fn resolved_caption(&self) -> Option<&str> {
        match self.caption.as_deref() {
            Some("") => None,
            Some(custom) => Some(custom),
            None => self.mode.default_caption(),
        }
    }
}

/// Builds the exact tangent DropShape path: circle `r = 11` centered at `(18, 18)` tangent
/// to the razor-sharp pointer tip at `(3, 3)`. Uses a cached static path internally.
pub fn drop_shape_path() -> Option<Path> {
    Some(cached_style_path(CursorStyle::OgDrop).clone())
}

/// Returns a reference to the cached static silhouette [`Path`] for `style`, eliminating per-frame
/// trigonometric path construction on the render hot path.
pub fn cursor_style_path(style: CursorStyle) -> &'static Path {
    cached_style_path(style)
}

fn cached_style_path(style: CursorStyle) -> &'static Path {
    match style {
        CursorStyle::OgDrop => {
            static PATH: OnceLock<Path> = OnceLock::new();
            PATH.get_or_init(build_og_drop_path)
        }
        CursorStyle::BadgePin => {
            static PATH: OnceLock<Path> = OnceLock::new();
            PATH.get_or_init(build_badge_pin_path)
        }
        CursorStyle::ShieldCrest => {
            static PATH: OnceLock<Path> = OnceLock::new();
            PATH.get_or_init(build_shield_crest_path)
        }
        CursorStyle::AeroGem => {
            static PATH: OnceLock<Path> = OnceLock::new();
            PATH.get_or_init(build_aero_gem_path)
        }
        CursorStyle::OrbitalBadge => {
            static PATH: OnceLock<Path> = OnceLock::new();
            PATH.get_or_init(build_orbital_badge_path)
        }
        CursorStyle::CometCore => {
            static PATH: OnceLock<Path> = OnceLock::new();
            PATH.get_or_init(build_comet_core_path)
        }
    }
}

fn build_og_drop_path() -> Path {
    let (tip_x, tip_y) = companion::DROP_TIP;
    let (cx, cy) = companion::DROP_CENTER;
    let r = companion::DROP_RADIUS;

    let dx = tip_x - cx;
    let dy = tip_y - cy;
    let dist = dx.hypot(dy);
    let theta_ct = dy.atan2(dx); // -135° in Y-down coordinates
    let alpha = (r / dist).clamp(-1.0, 1.0).acos();

    // Tangent angles on the circle: sweep clockwise (increasing angle in Y-down) around the belly
    let a_start = theta_ct + alpha;
    let a_end = theta_ct - alpha + 2.0 * PI;
    let steps = 48usize;

    let mut pb = PathBuilder::new();
    pb.move_to(tip_x, tip_y);
    for i in 0..=steps {
        let f = i as f32 / steps as f32;
        let a = a_start + (a_end - a_start) * f;
        pb.line_to(cx + r * a.cos(), cy + r * a.sin());
    }
    pb.close();
    pb.finish().expect("valid OgDrop path")
}

/// Sculpted circular medallion badge centered at `(18, 18)` (`r = 11.4`) with a crisp concave
/// pointer pin beak tapering cleanly to `(3, 3)`.
fn build_badge_pin_path() -> Path {
    let (tip_x, tip_y) = companion::DROP_TIP;
    let (cx, cy) = companion::DROP_CENTER;
    let r = 11.4_f32;
    let theta_ct = (tip_y - cy).atan2(tip_x - cx); // -135°
    let neck_half = 38.0_f32.to_radians();
    let a_start = theta_ct + neck_half;
    let a_end = theta_ct - neck_half + 2.0 * PI;
    let steps = 48usize;

    let mut pb = PathBuilder::new();
    pb.move_to(tip_x, tip_y);
    let join_top_x = cx + r * a_start.cos();
    let join_top_y = cy + r * a_start.sin();
    pb.quad_to(10.6, 7.0, join_top_x, join_top_y);
    for i in 1..=steps {
        let f = i as f32 / steps as f32;
        let a = a_start + (a_end - a_start) * f;
        pb.line_to(cx + r * a.cos(), cy + r * a.sin());
    }
    pb.quad_to(7.0, 10.6, tip_x, tip_y);
    pb.close();
    pb.finish().expect("valid BadgePin path")
}

/// Heroic angled heraldic kite-shield crest with armored shoulders and beveled flanks centered
/// around `(18, 18)` with pointer tip at `(3, 3)`.
fn build_shield_crest_path() -> Path {
    let mut pb = PathBuilder::new();
    pb.move_to(3.0, 3.0);
    pb.quad_to(13.0, 4.6, 22.2, 6.2);
    pb.quad_to(27.8, 7.6, 29.4, 13.8);
    pb.quad_to(30.4, 22.4, 27.4, 27.4);
    pb.quad_to(22.4, 30.4, 13.8, 29.4);
    pb.quad_to(7.6, 27.8, 6.2, 22.2);
    pb.quad_to(4.6, 13.0, 3.0, 3.0);
    pb.close();
    pb.finish().expect("valid ShieldCrest path")
}

/// Crisp faceted aerodynamic diamond / crystal gem cursor pointing to `(3, 3)`.
fn build_aero_gem_path() -> Path {
    let mut pb = PathBuilder::new();
    pb.move_to(3.0, 3.0);
    pb.line_to(20.2, 5.4);
    pb.line_to(30.4, 15.6);
    pb.line_to(27.6, 27.6);
    pb.line_to(15.6, 30.4);
    pb.line_to(5.4, 20.2);
    pb.close();
    pb.finish().expect("valid AeroGem path")
}

/// Signature glossy squircle-pointer badge centered at `(18, 18)` (`22.4 x 22.4` superellipse
/// body with continuous-curvature squircle corners) tapering smoothly into a razor-sharp cursor
/// pointer tip at `(3, 3)`, paired with an orbital accent arc around the outer crest.
fn build_orbital_badge_path() -> Path {
    let mut pb = PathBuilder::new();
    // Razor-sharp pointer tip at (3, 3) flowing cleanly into the top edge of the squircle
    pb.move_to(3.0, 3.0);
    pb.cubic_to(10.5, 4.2, 16.5, 6.8, 21.2, 6.8);
    // Top-right superellipse squircle corner
    pb.cubic_to(26.8, 6.8, 29.2, 9.2, 29.2, 14.8);
    pb.line_to(29.2, 21.2);
    // Bottom-right superellipse squircle corner
    pb.cubic_to(29.2, 26.8, 26.8, 29.2, 21.2, 29.2);
    pb.line_to(14.8, 29.2);
    // Bottom-left superellipse squircle corner
    pb.cubic_to(9.2, 29.2, 6.8, 26.8, 6.8, 21.2);
    // Symmetric left pointer taper back to (3, 3)
    pb.cubic_to(6.8, 16.5, 4.2, 10.5, 3.0, 3.0);
    pb.close();
    pb.finish().expect("valid OrbitalBadge path")
}

/// Swept high-velocity comet silhouette: needle nose at `(3, 3)`, luminous rounded core belly
/// around `(18, 18)`, and a trailing swept plasma tail point at `(32, 32)`.
fn build_comet_core_path() -> Path {
    let mut pb = PathBuilder::new();
    pb.move_to(3.0, 3.0);
    pb.cubic_to(11.0, 4.5, 22.0, 5.0, 27.2, 11.2);
    pb.cubic_to(30.4, 15.8, 29.4, 24.8, 32.0, 32.0);
    pb.cubic_to(24.8, 29.4, 15.8, 30.4, 11.2, 27.2);
    pb.cubic_to(5.0, 22.0, 4.5, 11.0, 3.0, 3.0);
    pb.close();
    pb.finish().expect("valid CometCore path")
}

fn cached_orbital_arc_path() -> &'static Path {
    static PATH: OnceLock<Path> = OnceLock::new();
    PATH.get_or_init(|| {
        let (cx, cy) = companion::DROP_CENTER;
        let r = 14.8_f32;
        let start = -24.0_f32.to_radians();
        let end = 114.0_f32.to_radians();
        let steps = 28usize;
        let mut pb = PathBuilder::new();
        for i in 0..=steps {
            let a = start + (end - start) * (i as f32 / steps as f32);
            let px = cx + r * a.cos();
            let py = cy + r * a.sin();
            if i == 0 {
                pb.move_to(px, py);
            } else {
                pb.line_to(px, py);
            }
        }
        pb.finish().expect("valid orbital arc path")
    })
}

fn cached_aero_facet_path() -> &'static Path {
    static PATH: OnceLock<Path> = OnceLock::new();
    PATH.get_or_init(|| {
        let mut pb = PathBuilder::new();
        pb.move_to(3.0, 3.0);
        pb.line_to(11.8, 11.8);
        pb.move_to(20.2, 5.4);
        pb.line_to(16.0, 9.6);
        pb.move_to(5.4, 20.2);
        pb.line_to(9.6, 16.0);
        pb.finish().expect("valid aero facet path")
    })
}

fn cached_comet_core_ring_path() -> &'static Path {
    static PATH: OnceLock<Path> = OnceLock::new();
    PATH.get_or_init(|| {
        PathBuilder::from_circle(companion::DROP_CENTER.0, companion::DROP_CENTER.1, 8.2)
            .expect("valid comet core ring path")
    })
}

fn cached_shimmer_band_path() -> &'static Path {
    static PATH: OnceLock<Path> = OnceLock::new();
    PATH.get_or_init(|| {
        let mut pb = PathBuilder::new();
        pb.move_to(-8.0, -28.0);
        pb.line_to(8.0, -28.0);
        pb.line_to(8.0, 28.0);
        pb.line_to(-8.0, 28.0);
        pb.close();
        pb.finish().expect("valid shimmer band path")
    })
}

/// Computes the clamped floating obsidian caption pill rect `(x, y, w, h)` beside the Drop,
/// automatically flipping to the left when near the right screen edge and clamping vertically.
pub fn compute_buddy_pill_rect(
    center_x: f32,
    center_y: f32,
    caption: &str,
    frame_w: f32,
    frame_h: f32,
) -> (f32, f32, f32, f32) {
    let font_size = 12.0_f32;
    let text_w = measure_vector_text(caption, font_size);
    let pill_w = (text_w + 34.0).clamp(58.0, (frame_w - 16.0).max(58.0));
    let pill_h = 25.0_f32;
    let gap = 18.0_f32;

    let raw_x = if center_x + gap + pill_w <= frame_w - 8.0 {
        center_x + gap
    } else {
        center_x - gap - pill_w
    };
    let raw_y = if center_y + pill_h * 0.5 <= frame_h - 8.0 {
        center_y - pill_h * 0.5
    } else {
        center_y - gap - pill_h
    };

    let margin = 8.0_f32;
    let max_x = (frame_w - pill_w - margin).max(margin);
    let max_y = (frame_h - pill_h - margin).max(margin);
    (
        raw_x.clamp(margin, max_x),
        raw_y.clamp(margin, max_y),
        pill_w,
        pill_h,
    )
}

/// Renders the living SkyStrike companion cursor ("The Drop"), its flight trail, mic rings,
/// thinking shimmer band, click ripple, done burst, state glyph, and floating obsidian caption
/// pill into `pixmap` in 100% pure Rust `tiny-skia`.
pub fn render_buddy(pixmap: &mut Pixmap, buddy: &BuddyState, origin: (i32, i32), now_s: f64) {
    let ox = origin.0 as f32;
    let oy = origin.1 as f32;

    // 1. Click ripple shockwave (renders even if buddy just transitioned to Hidden)
    if let Some(ripple_start) = buddy.click_ripple_start_s {
        let elapsed = now_s - ripple_start;
        if (0.0..companion::CLICK_RIPPLE_DURATION_S).contains(&elapsed) {
            let k = (elapsed / companion::CLICK_RIPPLE_DURATION_S) as f32;
            let ease = 1.0 - (1.0 - k).powi(2);
            let (rx, ry) = buddy.click_ripple_pos.unwrap_or((buddy.x, buddy.y));
            let lrx = rx - ox;
            let lry = ry - oy;
            let radius = 7.0 + 27.0 * ease;
            let alpha = (1.0 - k).powf(1.25) * 0.85;
            if let Some(ring) = PathBuilder::from_circle(lrx, lry, radius) {
                let paint = paint_scaled(companion::STRIKE_ORANGE, alpha);
                let stroke = Stroke {
                    width: 2.5 - 1.2 * k,
                    ..Default::default()
                };
                pixmap.stroke_path(&ring, &paint, &stroke, Transform::identity(), None);
            }
            // Faint secondary inner shockwave echo
            let inner_r = (radius * 0.62).max(3.0);
            if let Some(inner) = PathBuilder::from_circle(lrx, lry, inner_r) {
                let paint = paint_scaled(companion::STRIKE_ORANGE_HI, alpha * 0.45);
                let stroke = Stroke {
                    width: 1.4,
                    ..Default::default()
                };
                pixmap.stroke_path(&inner, &paint, &stroke, Transform::identity(), None);
            }
        }
    }

    if !buddy.mode.is_visible() {
        return;
    }

    let (tip_x, tip_y, tilt_deg, fly_scale, is_flying) = match buddy.flight {
        Some(f) if !f.finished(now_s) => {
            let (px, py, tilt, sc) = f.pose(now_s);
            (px, py, tilt, sc, true)
        }
        Some(f) => (f.end.0, f.end.1, 0.0, 1.0, false),
        None => (buddy.x, buddy.y, 0.0, 1.0, false),
    };

    // Gentle living breathing sine wave (visible whenever not actively flying)
    let breath = if is_flying {
        0.0_f32
    } else {
        let phase = 2.0 * std::f64::consts::PI * (now_s - buddy.born_s).max(0.0)
            / companion::BREATH_PERIOD_S;
        ((1.0 - phase.cos()) * 0.5) as f32
    };
    let total_scale = fly_scale * (1.0 + 0.035 * breath);
    let float_y = if is_flying { 0.0 } else { -1.8 * breath };

    let local_tip_x = tip_x - ox;
    let local_tip_y = tip_y - oy + float_y;
    let tip_to_center_x = companion::DROP_CENTER.0 - companion::DROP_TIP.0;
    let tip_to_center_y = companion::DROP_CENTER.1 - companion::DROP_TIP.1;
    let center_x = local_tip_x + tip_to_center_x;
    let center_y = local_tip_y + tip_to_center_y;

    // 2. Flight trail (6 fading glowing Strike Orange dot samples behind the flying cursor)
    if let Some(flight) = buddy.flight
        && !flight.finished(now_s)
    {
        flight.for_each_trail_sample(now_s, |tx, ty, diam, alpha| {
            let lx = tx - ox + tip_to_center_x * 0.55;
            let ly = ty - oy + tip_to_center_y * 0.55;
            let r = (diam * 0.5).max(1.0);
            if let Some(glow) = PathBuilder::from_circle(lx, ly, r + 2.8) {
                let gp = paint_scaled(companion::STRIKE_ORANGE, alpha * 0.32);
                pixmap.fill_path(&glow, &gp, FillRule::Winding, Transform::identity(), None);
            }
            if let Some(dot) = PathBuilder::from_circle(lx, ly, r) {
                let dp = paint_scaled(companion::STRIKE_ORANGE_HI, alpha);
                pixmap.fill_path(&dot, &dp, FillRule::Winding, Transform::identity(), None);
            }
        });
    }

    // 3. Listening dual expanding live mic-reactive Strike Orange concentric rings
    if let BuddyMode::Listening { mic_level } = buddy.mode {
        let lv = mic_level.clamp(0.0, 1.0);
        let pulse = (0.5 + 0.5 * (now_s * 5.0).sin()) as f32;
        let r1 = 13.5 + lv * 11.0 + pulse * 2.2;
        let r2 = 18.5 + lv * 18.0 + pulse * 3.8;
        if let Some(c1) = PathBuilder::from_circle(center_x, center_y, r1) {
            let p1 = paint_scaled(companion::STRIKE_ORANGE, 0.58 + lv * 0.25);
            let s1 = Stroke {
                width: 1.8,
                ..Default::default()
            };
            pixmap.stroke_path(&c1, &p1, &s1, Transform::identity(), None);
        }
        if let Some(c2) = PathBuilder::from_circle(center_x, center_y, r2) {
            let p2 = paint_scaled(companion::STRIKE_ORANGE_HI, 0.24 + lv * 0.20);
            let s2 = Stroke {
                width: 1.3,
                ..Default::default()
            };
            pixmap.stroke_path(&c2, &p2, &s2, Transform::identity(), None);
        }
    }

    // 4. Done landing burst: expanding emerald + Strike Orange ring
    if let Some(burst_start) = buddy.burst_start_s {
        let elapsed = now_s - burst_start;
        if (0.0..companion::DONE_BURST_DURATION_S).contains(&elapsed) {
            let k = (elapsed / companion::DONE_BURST_DURATION_S) as f32;
            let ease = 1.0 - (1.0 - k).powi(2);
            let r_outer = 12.0 + 24.0 * ease;
            let r_inner = 10.0 + 16.0 * ease;
            let alpha = (1.0 - k) * 0.78;
            if let Some(ring) = PathBuilder::from_circle(center_x, center_y, r_outer) {
                let paint = paint_scaled(companion::LANDED_EMERALD, alpha);
                let stroke = Stroke {
                    width: 2.2 - 1.0 * k,
                    ..Default::default()
                };
                pixmap.stroke_path(&ring, &paint, &stroke, Transform::identity(), None);
            }
            if let Some(ring2) = PathBuilder::from_circle(center_x, center_y, r_inner) {
                let paint = paint_scaled(companion::STRIKE_ORANGE_HI, alpha * 0.55);
                let stroke = Stroke {
                    width: 1.4,
                    ..Default::default()
                };
                pixmap.stroke_path(&ring2, &paint, &stroke, Transform::identity(), None);
            }
        }
    }

    // Transform placing Drop local space (0..36, tip at (3,3), center at (18,18)) onto canvas:
    // Pivot around Drop center (18, 18) for scale & tilt, then translate so tip lands at local_tip.
    let drop_xform = Transform::from_translate(
        local_tip_x - companion::DROP_TIP.0,
        local_tip_y - companion::DROP_TIP.1,
    )
    .pre_translate(companion::DROP_CENTER.0, companion::DROP_CENTER.1)
    .pre_rotate(tilt_deg)
    .pre_scale(total_scale, total_scale)
    .pre_translate(-companion::DROP_CENTER.0, -companion::DROP_CENTER.1);

    let shape_path = cached_style_path(buddy.style);

    // 5. Warm accent drop shadow halo + dark ambient contact shadow behind the silhouette
    let halo_col = buddy.mode.accent_color();
    for (extra_r, dy, halo_a) in [(7.5_f32, 4.0_f32, 0.11_f32), (4.0_f32, 2.8_f32, 0.19_f32)] {
        let shadow_xform = Transform::from_translate(0.0, dy).pre_concat(drop_xform);
        let paint = paint_scaled(halo_col, halo_a);
        let stroke = Stroke {
            width: extra_r,
            line_join: LineJoin::Round,
            line_cap: LineCap::Round,
            ..Default::default()
        };
        pixmap.stroke_path(shape_path, &paint, &stroke, shadow_xform, None);
    }
    let dark_shadow_xform = Transform::from_translate(0.0, 2.8).pre_concat(drop_xform);
    let dp = paint_scaled([0x04, 0x06, 0x0A, 0x45], 1.0);
    pixmap.fill_path(shape_path, &dp, FillRule::Winding, dark_shadow_xform, None);

    // 5b. Style-specific ambient orbital arc behind OrbitalBadge
    if buddy.style == CursorStyle::OrbitalBadge {
        let arc_glow = paint_scaled(halo_col, 0.45);
        let arc_glow_stroke = Stroke {
            width: 3.2,
            line_cap: LineCap::Round,
            ..Default::default()
        };
        pixmap.stroke_path(
            cached_orbital_arc_path(),
            &arc_glow,
            &arc_glow_stroke,
            drop_xform,
            None,
        );
        let arc_core = paint_scaled([0xFF, 0xFF, 0xFF, 0xCC], 1.0);
        let arc_core_stroke = Stroke {
            width: 1.4,
            line_cap: LineCap::Round,
            ..Default::default()
        };
        pixmap.stroke_path(
            cached_orbital_arc_path(),
            &arc_core,
            &arc_core_stroke,
            drop_xform,
            None,
        );
    }

    // 6. Glossy PWDS Strike Orange / Hold Amber / Emerald Done / Crimson Error gradient body fill
    let (hi, mid, deep) = buddy.mode.body_gradient();
    let grad_stops = vec![
        GradientStop::new(0.0, rgba8_to_color(hi)),
        GradientStop::new(0.52, rgba8_to_color(mid)),
        GradientStop::new(1.0, rgba8_to_color(deep)),
    ];
    let mut body_paint = Paint {
        anti_alias: true,
        ..Default::default()
    };
    if let Some(shader) = LinearGradient::new(
        Point::from_xy(4.0, 4.0),
        Point::from_xy(29.0, 29.0),
        grad_stops,
        SpreadMode::Pad,
        Transform::identity(),
    ) {
        body_paint.shader = shader;
    } else {
        body_paint.set_color_rgba8(mid[0], mid[1], mid[2], mid[3]);
    }
    pixmap.fill_path(shape_path, &body_paint, FillRule::Winding, drop_xform, None);

    // 7. Thinking ShimmerBand: diagonal white/gold light band sweeping across every 1.1 s,
    // masked strictly to the silhouette via a tiny local 64x64 Mask!
    if matches!(buddy.mode, BuddyMode::Thinking) {
        render_shimmer_band(pixmap, shape_path, drop_xform, center_x, center_y, now_s);
    }

    // 8. Soft white specular crescent highlight + subtle style accents
    let spec_paint = paint_scaled([0xFF, 0xFF, 0xFF, 0x66], 1.0);
    pixmap.fill_path(
        cached_specular_crescent_path(),
        &spec_paint,
        FillRule::Winding,
        drop_xform,
        None,
    );
    match buddy.style {
        CursorStyle::AeroGem => {
            let facet_paint = paint_scaled([0xFF, 0xFF, 0xFF, 0x40], 1.0);
            let facet_stroke = Stroke {
                width: 1.1,
                line_cap: LineCap::Round,
                ..Default::default()
            };
            pixmap.stroke_path(
                cached_aero_facet_path(),
                &facet_paint,
                &facet_stroke,
                drop_xform,
                None,
            );
        }
        CursorStyle::CometCore => {
            let core_paint = paint_scaled([0xFF, 0xFF, 0xFF, 0x3D], 1.0);
            let core_stroke = Stroke {
                width: 1.1,
                ..Default::default()
            };
            pixmap.stroke_path(
                cached_comet_core_ring_path(),
                &core_paint,
                &core_stroke,
                drop_xform,
                None,
            );
        }
        _ => {}
    }

    // 9. Crisp bright white 1.8px outer rim (#FFFFFFF5)
    let rim_paint = paint_scaled([0xFF, 0xFF, 0xFF, 0xF5], 1.0);
    let rim_stroke = Stroke {
        width: 1.8,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Default::default()
    };
    pixmap.stroke_path(shape_path, &rim_paint, &rim_stroke, drop_xform, None);

    // 10. Embedded crisp white inner state glyph centered at (18, 18) across ALL active states
    render_inner_glyph(pixmap, buddy.mode, drop_xform, now_s);

    // 11. Floating Obsidian Caption Pill right beside the Drop (auto-flipped near edges)
    if let Some(caption) = buddy.resolved_caption() {
        let (px, py, pw, ph) = compute_buddy_pill_rect(
            center_x,
            center_y,
            caption,
            pixmap.width() as f32,
            pixmap.height() as f32,
        );
        let dot_pulse = match buddy.mode {
            BuddyMode::Listening { .. } | BuddyMode::Thinking | BuddyMode::Working => {
                (0.55 + 0.45 * (2.0 * std::f64::consts::PI * now_s / 1.2).cos()) as f32
            }
            _ => 1.0,
        };
        draw_obsidian_callout_pill(
            pixmap,
            px,
            py,
            pw,
            ph,
            caption,
            buddy.mode.accent_color(),
            1.0,
            matches!(
                buddy.mode,
                BuddyMode::Paused | BuddyMode::Error | BuddyMode::Done
            ),
            dot_pulse,
        );
    }
}

/// Renders the diagonal white/gold ShimmerBand sweeping across the cursor every `1.1 s`,
/// clipped cleanly to `shape_path` via a tiny local `64x64` [`tiny_skia::Mask`] and composited
/// back onto `pixmap` (eliminating multi-MB full-desktop `Mask` allocations per frame).
fn render_shimmer_band(
    pixmap: &mut Pixmap,
    shape_path: &Path,
    drop_xform: Transform,
    center_x: f32,
    center_y: f32,
    now_s: f64,
) {
    let half = (SHIMMER_MASK_SIZE / 2) as i32;
    let origin_x = center_x.floor() as i32 - half;
    let origin_y = center_y.floor() as i32 - half;
    let local_drop_xform =
        Transform::from_translate(-(origin_x as f32), -(origin_y as f32)).pre_concat(drop_xform);

    let Some(local_pix) = render_shimmer_local(shape_path, local_drop_xform, now_s) else {
        return;
    };
    pixmap.draw_pixmap(
        origin_x,
        origin_y,
        local_pix.as_ref(),
        &PixmapPaint::default(),
        Transform::identity(),
        None,
    );
}

/// Renders the diagonal Thinking shimmer strictly into a tiny local `64x64` pixmap using a
/// matching `64x64` [`Mask`].
fn render_shimmer_local(
    shape_path: &Path,
    local_drop_xform: Transform,
    now_s: f64,
) -> Option<Pixmap> {
    let mut mask = Mask::new(SHIMMER_MASK_SIZE, SHIMMER_MASK_SIZE)?;
    mask.fill_path(shape_path, FillRule::Winding, true, local_drop_xform);

    let mut local_pix = Pixmap::new(SHIMMER_MASK_SIZE, SHIMMER_MASK_SIZE)?;
    let phase =
        ((now_s.rem_euclid(companion::SHIMMER_PERIOD_S)) / companion::SHIMMER_PERIOD_S) as f32;
    let sweep_x = -22.0 + 62.0 * phase;
    let band_xform = local_drop_xform
        .pre_translate(sweep_x, companion::DROP_CENTER.1)
        .pre_rotate(25.0);

    let stops = vec![
        GradientStop::new(0.0, Color::from_rgba8(0xFF, 0xFF, 0xFF, 0x00)),
        GradientStop::new(0.38, Color::from_rgba8(0xFF, 0xFF, 0xFF, 0xD8)),
        GradientStop::new(0.66, rgba8_to_color(companion::SHIMMER_GOLD)),
        GradientStop::new(1.0, Color::from_rgba8(0xFF, 0xFF, 0xFF, 0x00)),
    ];
    let mut paint = Paint {
        anti_alias: true,
        ..Default::default()
    };
    if let Some(shader) = LinearGradient::new(
        Point::from_xy(-8.0, 0.0),
        Point::from_xy(8.0, 0.0),
        stops,
        SpreadMode::Pad,
        Transform::identity(),
    ) {
        paint.shader = shader;
    }
    local_pix.fill_path(
        cached_shimmer_band_path(),
        &paint,
        FillRule::Winding,
        band_xform,
        Some(&mask),
    );
    Some(local_pix)
}

/// Cached soft top-left specular crescent highlight inside the cursor belly.
fn cached_specular_crescent_path() -> &'static Path {
    static PATH: OnceLock<Path> = OnceLock::new();
    PATH.get_or_init(|| {
        let cx = 13.8_f32;
        let cy = 13.4_f32;
        let rx = 4.6_f32;
        let ry = 2.6_f32;
        let rot = -PI * 0.25;
        let cos_r = rot.cos();
        let sin_r = rot.sin();
        let steps = 24usize;
        let mut pb = PathBuilder::new();
        for i in 0..=steps {
            let a = 2.0 * PI * (i as f32 / steps as f32);
            let lx = rx * a.cos();
            let ly = ry * a.sin();
            let px = cx + lx * cos_r - ly * sin_r;
            let py = cy + lx * sin_r + ly * cos_r;
            if i == 0 {
                pb.move_to(px, py);
            } else {
                pb.line_to(px, py);
            }
        }
        pb.close();
        pb.finish().expect("valid specular crescent path")
    })
}

/// Draws crisp white inner state glyphs centered inside the cursor belly `(18, 18)` across all
/// active states: `Paused` (`||`), `Done` (`✓`), `Error` (`!`), `Listening` (3-bar mic equalizer),
/// `Thinking` (4-point AI sparkle), and `Flying`/`Working` (Strike lightning bolt).
fn render_inner_glyph(pixmap: &mut Pixmap, mode: BuddyMode, drop_xform: Transform, now_s: f64) {
    let (cx, cy) = companion::DROP_CENTER;
    let white = paint_scaled(scale_alpha([0xFF, 0xFF, 0xFF, 0xFF], 1.0), 1.0);
    match mode {
        BuddyMode::Done => {
            let mut pb = PathBuilder::new();
            pb.move_to(cx - 4.2, cy + 0.3);
            pb.line_to(cx - 1.1, cy + 3.4);
            pb.line_to(cx + 4.6, cy - 3.0);
            if let Some(check) = pb.finish() {
                let stroke = Stroke {
                    width: 2.2,
                    line_cap: LineCap::Round,
                    line_join: LineJoin::Round,
                    ..Default::default()
                };
                pixmap.stroke_path(&check, &white, &stroke, drop_xform, None);
            }
        }
        BuddyMode::Paused => {
            let mut pb = PathBuilder::new();
            pb.move_to(cx - 2.6, cy - 3.6);
            pb.line_to(cx - 2.6, cy + 3.6);
            pb.move_to(cx + 2.6, cy - 3.6);
            pb.line_to(cx + 2.6, cy + 3.6);
            if let Some(bars) = pb.finish() {
                let stroke = Stroke {
                    width: 2.4,
                    line_cap: LineCap::Round,
                    ..Default::default()
                };
                pixmap.stroke_path(&bars, &white, &stroke, drop_xform, None);
            }
        }
        BuddyMode::Error => {
            let mut pb = PathBuilder::new();
            pb.move_to(cx, cy - 4.4);
            pb.line_to(cx, cy + 0.8);
            if let Some(stem) = pb.finish() {
                let stroke = Stroke {
                    width: 2.4,
                    line_cap: LineCap::Round,
                    ..Default::default()
                };
                pixmap.stroke_path(&stem, &white, &stroke, drop_xform, None);
            }
            if let Some(dot) = PathBuilder::from_circle(cx, cy + 4.0, 1.35) {
                pixmap.fill_path(&dot, &white, FillRule::Winding, drop_xform, None);
            }
        }
        BuddyMode::Listening { mic_level } => {
            // Crisp white 3-bar equalizer / mic bars pulsing gently with mic_level
            let lv = mic_level.clamp(0.0, 1.0);
            let w1 = (0.5 + 0.5 * (now_s * 7.0).sin()) as f32;
            let w2 = (0.5 + 0.5 * (now_s * 7.0 + 1.4).sin()) as f32;
            let w3 = (0.5 + 0.5 * (now_s * 7.0 + 2.8).sin()) as f32;
            let h_l = (1.8 + lv * 2.0 + w1 * (0.65 + lv * 0.85)).clamp(1.6, 4.4);
            let h_c = (2.8 + lv * 2.2 + w2 * (0.75 + lv * 0.95)).clamp(2.4, 5.4);
            let h_r = (1.8 + lv * 2.0 + w3 * (0.65 + lv * 0.85)).clamp(1.6, 4.4);

            let mut pb = PathBuilder::new();
            pb.move_to(cx - 3.6, cy - h_l);
            pb.line_to(cx - 3.6, cy + h_l);
            pb.move_to(cx, cy - h_c);
            pb.line_to(cx, cy + h_c);
            pb.move_to(cx + 3.6, cy - h_r);
            pb.line_to(cx + 3.6, cy + h_r);
            if let Some(eq) = pb.finish() {
                let stroke = Stroke {
                    width: 2.0,
                    line_cap: LineCap::Round,
                    ..Default::default()
                };
                pixmap.stroke_path(&eq, &white, &stroke, drop_xform, None);
            }
        }
        BuddyMode::Thinking => {
            // Crisp white 4-point AI sparkle + subtle companion mini-spark dot
            let r_out = 5.4_f32;
            let pinch = 0.35_f32;
            let mut pb = PathBuilder::new();
            pb.move_to(cx, cy - r_out);
            pb.quad_to(cx + pinch, cy - pinch, cx + r_out, cy);
            pb.quad_to(cx + pinch, cy + pinch, cx, cy + r_out);
            pb.quad_to(cx - pinch, cy + pinch, cx - r_out, cy);
            pb.quad_to(cx - pinch, cy - pinch, cx, cy - r_out);
            pb.close();
            if let Some(star) = pb.finish() {
                pixmap.fill_path(&star, &white, FillRule::Winding, drop_xform, None);
            }
            if let Some(mini) = PathBuilder::from_circle(cx + 4.0, cy - 3.8, 0.95) {
                pixmap.fill_path(&mini, &white, FillRule::Winding, drop_xform, None);
            }
        }
        BuddyMode::Flying | BuddyMode::Working => {
            // Crisp white Strike lightning bolt
            let mut pb = PathBuilder::new();
            pb.move_to(cx + 1.4, cy - 5.5);
            pb.line_to(cx - 3.6, cy + 0.5);
            pb.line_to(cx - 0.3, cy + 0.5);
            pb.line_to(cx - 1.5, cy + 5.5);
            pb.line_to(cx + 3.6, cy - 0.7);
            pb.line_to(cx + 0.3, cy - 0.7);
            pb.close();
            if let Some(bolt) = pb.finish() {
                pixmap.fill_path(&bolt, &white, FillRule::Winding, drop_xform, None);
            }
        }
        BuddyMode::Hidden | BuddyMode::Idle => {}
    }
}

fn rgba8_to_color(c: [u8; 4]) -> Color {
    Color::from_rgba8(c[0], c[1], c[2], c[3])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit_pixels(pixmap: &Pixmap) -> usize {
        pixmap
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 0)
            .count()
    }

    #[test]
    fn bezier_flight_lifts_upward_and_clamps_duration() {
        // Horizontal flight left->right and right->left must both arc UP (-Y).
        let f_lr = BuddyFlight::plan((100.0, 300.0), (700.0, 300.0), 1.0);
        assert!(
            f_lr.control.1 < 300.0,
            "control point must lift up (-Y), got {:?}",
            f_lr.control
        );
        let f_rl = BuddyFlight::plan((700.0, 300.0), (100.0, 300.0), 1.0);
        assert!(
            f_rl.control.1 < 300.0,
            "reverse flight must also lift up (-Y), got {:?}",
            f_rl.control
        );

        // Short and very long hops clamp within snappy 0.12..=0.28 s.
        let short = BuddyFlight::plan((10.0, 10.0), (20.0, 10.0), 0.0);
        assert!((short.duration_s - SNAPPY_MIN_FLIGHT_S).abs() < 1e-6);
        let long = BuddyFlight::plan((0.0, 0.0), (2500.0, 1400.0), 0.0);
        assert!((long.duration_s - SNAPPY_MAX_FLIGHT_S).abs() < 1e-6);

        // Endpoints match exact start and end.
        let p0 = f_lr.point(0.0);
        let p1 = f_lr.point(1.0);
        assert!((p0.0 - 100.0).abs() < 1e-3 && (p0.1 - 300.0).abs() < 1e-3);
        assert!((p1.0 - 700.0).abs() < 1e-3 && (p1.1 - 300.0).abs() < 1e-3);
    }

    #[test]
    fn flight_pose_clamps_tilt_and_scales_mid_flight() {
        let flight = BuddyFlight::plan((50.0, 50.0), (950.0, 650.0), 0.0);
        for step in 0..=20 {
            let t = flight.duration_s * (step as f64 / 20.0);
            let (_, _, tilt, scale) = flight.pose(t);
            assert!(
                (-28.0..=28.0).contains(&tilt),
                "tilt {tilt} exceeded ±28° clamp"
            );
            assert!(
                (1.0..=1.121).contains(&scale),
                "scale {scale} out of expected 1.0..=1.12 range"
            );
        }
        let (_, _, _, mid_scale) = flight.pose(flight.duration_s * 0.5);
        assert!(
            (mid_scale - 1.12).abs() < 0.01,
            "mid-flight scale should peak near 1.12, got {mid_scale}"
        );
    }

    #[test]
    fn flight_trail_has_up_to_six_monotonically_fading_samples() {
        let flight = BuddyFlight::plan((100.0, 400.0), (900.0, 200.0), 0.0);
        let mid_t = flight.duration_s * 0.6;
        let trail = flight.trail(mid_t);
        assert_eq!(trail.len(), 6, "expected 6 trail samples mid-flight");
        for pair in trail.windows(2) {
            assert!(
                pair[0].2 > pair[1].2,
                "trail dot diameter must shrink: {} vs {}",
                pair[0].2,
                pair[1].2
            );
            assert!(
                pair[0].3 > pair[1].3,
                "trail dot opacity must fade: {} vs {}",
                pair[0].3,
                pair[1].3
            );
        }
        // Finished flight emits no trail.
        assert!(flight.trail(flight.duration_s + 0.01).is_empty());
    }

    #[test]
    fn render_buddy_draws_visible_pixels_for_all_active_modes_and_flips_pill_near_edge() {
        let modes = [
            BuddyMode::Idle,
            BuddyMode::Listening { mic_level: 0.7 },
            BuddyMode::Thinking,
            BuddyMode::Working,
            BuddyMode::Done,
            BuddyMode::Paused,
            BuddyMode::Error,
        ];
        for mode in modes {
            let mut state = BuddyState::new(220.0, 180.0, 0.0);
            state.set_mode(mode, None, 1.0);
            let mut pix = Pixmap::new(640, 360).unwrap();
            render_buddy(&mut pix, &state, (0, 0), 1.15);
            assert!(
                lit_pixels(&pix) > 250,
                "mode {mode:?} rendered too few pixels"
            );
        }

        // Hidden mode with no ripple renders zero pixels.
        let hidden = BuddyState::default();
        let mut empty = Pixmap::new(640, 360).unwrap();
        render_buddy(&mut empty, &hidden, (0, 0), 2.0);
        assert_eq!(lit_pixels(&empty), 0);

        // Caption pill auto-flips to the left when Drop is near the right edge.
        let (px, py, pw, ph) = compute_buddy_pill_rect(615.0, 340.0, "Thinking...", 640.0, 360.0);
        assert!(px + pw <= 632.01, "pill escaped right edge: {}", px + pw);
        assert!(px < 615.0, "pill should flip left of Drop near right edge");
        assert!(py >= 8.0 && py + ph <= 352.01);
    }

    #[test]
    fn flying_and_click_ripple_render_non_empty_pixels() {
        let mut state = BuddyState::new(80.0, 260.0, 0.0);
        state.fly_to(480.0, 160.0, Some("Clicking...".into()), 1.0);
        state.trigger_click(480.0, 160.0, 1.2);
        let mut pix = Pixmap::new(640, 360).unwrap();
        render_buddy(&mut pix, &state, (0, 0), 1.25);
        assert!(lit_pixels(&pix) > 400);
    }

    #[test]
    fn cursor_style_all_labels_and_serde_roundtrip() {
        let expected = [
            (CursorStyle::OgDrop, "OG Drop", "\"og_drop\""),
            (CursorStyle::BadgePin, "Badge Pin", "\"badge_pin\""),
            (CursorStyle::ShieldCrest, "Shield Crest", "\"shield_crest\""),
            (CursorStyle::AeroGem, "Aero Gem", "\"aero_gem\""),
            (
                CursorStyle::OrbitalBadge,
                "Orbital Badge",
                "\"orbital_badge\"",
            ),
            (CursorStyle::CometCore, "Comet Core", "\"comet_core\""),
        ];
        assert_eq!(CursorStyle::ALL.len(), 6);
        assert_eq!(CursorStyle::default(), CursorStyle::OrbitalBadge);
        for (idx, (style, label, json)) in expected.iter().enumerate() {
            assert_eq!(CursorStyle::ALL[idx], *style);
            assert_eq!(style.label(), *label);
            let encoded = serde_json::to_string(style).expect("serialize cursor style");
            assert_eq!(encoded, *json);
            let decoded: CursorStyle =
                serde_json::from_str(&encoded).expect("deserialize cursor style");
            assert_eq!(decoded, *style);
        }
    }

    #[test]
    fn all_six_cursor_styles_render_distinct_silhouettes_and_white_inner_glyphs_for_all_six_modes()
    {
        let active_modes = [
            BuddyMode::Paused,
            BuddyMode::Done,
            BuddyMode::Error,
            BuddyMode::Listening { mic_level: 0.75 },
            BuddyMode::Thinking,
            BuddyMode::Working,
        ];

        let mut idle_snapshots: Vec<Vec<u8>> = Vec::new();
        for style in CursorStyle::ALL {
            // Render pure silhouette (caption hidden via Some("")) so pixel comparisons reflect
            // the cursor geometry & inner glyphs themselves.
            let mut idle_state = BuddyState::new(100.0, 100.0, 0.0);
            idle_state.set_style(style);
            idle_state.set_mode(BuddyMode::Idle, Some(String::new()), 1.0);
            let mut idle_pix = Pixmap::new(200, 200).unwrap();
            render_buddy(&mut idle_pix, &idle_state, (0, 0), 1.0);
            let idle_lit = lit_pixels(&idle_pix);
            assert!(
                idle_lit > 300,
                "style {style:?} rendered too few idle pixels ({idle_lit})"
            );
            idle_snapshots.push(idle_pix.data().to_vec());

            for mode in active_modes {
                let mut state = BuddyState::new(100.0, 100.0, 0.0);
                state.set_style(style);
                state.set_mode(mode, Some(String::new()), 1.0);
                let mut pix = Pixmap::new(200, 200).unwrap();
                render_buddy(&mut pix, &state, (0, 0), 1.35);
                assert!(
                    lit_pixels(&pix) > 300,
                    "style {style:?} mode {mode:?} rendered too few pixels"
                );
                // Center belly region around (115, 115) must contain crisp bright white pixels
                // from the embedded inner state glyph (not just the outer rim!).
                let mut white_core_pixels = 0usize;
                for y in 108..122 {
                    for x in 108..122 {
                        let idx = (y * 200 + x) * 4;
                        let px = &pix.data()[idx..idx + 4];
                        if px[0] >= 240 && px[1] >= 240 && px[2] >= 240 && px[3] >= 240 {
                            white_core_pixels += 1;
                        }
                    }
                }
                assert!(
                    white_core_pixels >= 8,
                    "style {style:?} mode {mode:?} missing crisp white inner glyph in belly (found {white_core_pixels} white pixels)"
                );
            }

            // Flying mode also renders the Strike lightning bolt inner glyph!
            let mut flying = BuddyState::new(60.0, 100.0, 0.0);
            flying.set_style(style);
            flying.fly_to(140.0, 100.0, Some(String::new()), 1.0);
            let mut fly_pix = Pixmap::new(240, 200).unwrap();
            render_buddy(&mut fly_pix, &flying, (0, 0), 1.06);
            assert!(
                lit_pixels(&fly_pix) > 350,
                "style {style:?} flying rendered too few pixels"
            );
        }

        // All 6 cursor silhouettes must produce visually distinct rasters.
        for i in 0..idle_snapshots.len() {
            for j in (i + 1)..idle_snapshots.len() {
                let diff = idle_snapshots[i]
                    .iter()
                    .zip(&idle_snapshots[j])
                    .filter(|(a, b)| a != b)
                    .count();
                assert!(
                    diff > 40,
                    "styles {:?} and {:?} rendered nearly identical pixels (diff={diff})",
                    CursorStyle::ALL[i],
                    CursorStyle::ALL[j]
                );
            }
        }
    }

    #[test]
    fn shimmer_band_uses_local_64x64_mask_and_clips_cleanly_to_all_styles() {
        assert_eq!(SHIMMER_MASK_SIZE, 64);
        // Center cursor at (32, 32) inside the local 64x64 shimmer buffer.
        let local_xform = Transform::from_translate(
            32.0 - companion::DROP_CENTER.0,
            32.0 - companion::DROP_CENTER.1,
        );
        for style in CursorStyle::ALL {
            let path = cursor_style_path(style);
            // At phase ~0.55 (now_s = 0.60), the diagonal band sweeps right across the belly.
            let shimmer =
                render_shimmer_local(path, local_xform, 0.60).expect("64x64 local shimmer pixmap");
            assert_eq!(shimmer.width(), SHIMMER_MASK_SIZE);
            assert_eq!(shimmer.height(), SHIMMER_MASK_SIZE);
            let lit = lit_pixels(&shimmer);
            assert!(
                lit > 40,
                "style {style:?} local shimmer should illuminate belly pixels, got {lit}"
            );
            // Outer corners of the 64x64 buffer must remain 100% transparent (strictly masked!).
            for (cx, cy) in [(0usize, 0usize), (63, 0), (0, 63), (63, 63)] {
                let idx = (cy * 64 + cx) * 4;
                assert_eq!(
                    shimmer.data()[idx + 3],
                    0,
                    "style {style:?} shimmer leaked outside mask at corner ({cx}, {cy})"
                );
            }
        }
    }

    #[test]
    fn listening_equalizer_glyph_reacts_to_mic_level() {
        let mut quiet = BuddyState::new(100.0, 100.0, 0.0);
        quiet.set_mode(
            BuddyMode::Listening { mic_level: 0.0 },
            Some(String::new()),
            1.0,
        );
        let mut loud = BuddyState::new(100.0, 100.0, 0.0);
        loud.set_mode(
            BuddyMode::Listening { mic_level: 1.0 },
            Some(String::new()),
            1.0,
        );
        let mut p_quiet = Pixmap::new(200, 200).unwrap();
        let mut p_loud = Pixmap::new(200, 200).unwrap();
        render_buddy(&mut p_quiet, &quiet, (0, 0), 1.0);
        render_buddy(&mut p_loud, &loud, (0, 0), 1.0);
        let white_count = |pix: &Pixmap| {
            let mut count = 0usize;
            for y in 106..124 {
                for x in 106..124 {
                    let idx = (y * 200 + x) * 4;
                    let px = &pix.data()[idx..idx + 4];
                    if px[0] >= 240 && px[1] >= 240 && px[2] >= 240 && px[3] >= 240 {
                        count += 1;
                    }
                }
            }
            count
        };
        assert!(
            white_count(&p_loud) > white_count(&p_quiet),
            "higher mic_level should expand equalizer bars: loud={} vs quiet={}",
            white_count(&p_loud),
            white_count(&p_quiet)
        );
    }
}
