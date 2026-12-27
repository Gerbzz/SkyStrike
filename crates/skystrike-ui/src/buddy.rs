//! Freefall's living companion cursor ("The Drop") in 100% pure Rust `tiny-skia`:
//! quadratic Bezier flight with upward arc lift, travel-tangent tilt clamping, 6-dot fading
//! flight trail, breathing idle animation, mic-reactive listening rings, thinking diagonal
//! shimmer band, click ripple shockwave, done landing burst & inner glyphs, and an auto-flipping
//! translucent obsidian caption pill.

use std::f32::consts::PI;

use tiny_skia::{
    Color, FillRule, GradientStop, LineCap, LineJoin, LinearGradient, Mask, Paint, Path,
    PathBuilder, Pixmap, Point, SpreadMode, Stroke, Transform,
};

use crate::draw_layer::{
    draw_obsidian_callout_pill, measure_vector_text, paint_scaled, scale_alpha,
};
use crate::theme::companion;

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

    /// Top-left -> mid -> bottom-right linear gradient colors for the Drop body.
    fn body_gradient(self) -> ([u8; 4], [u8; 4], [u8; 4]) {
        match self {
            Self::Paused => (companion::HOLD_HI, companion::HOLD, companion::HOLD_DEEP),
            Self::Error => (companion::ERROR_HI, companion::ERROR, companion::ERROR_DEEP),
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

    /// Distance-scaled flight duration clamped smoothly to `0.22..=0.55 s`.
    pub fn flight_duration(dist: f32) -> f64 {
        (f64::from(dist) / 1400.0).clamp(companion::MIN_FLIGHT_S, companion::MAX_FLIGHT_S)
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

    /// Returns up to 6 fading glowing dot samples behind the flying Drop:
    /// `(x, y, diameter, opacity)`, newest first.
    pub fn trail(&self, now_s: f64) -> Vec<(f32, f32, f32, f32)> {
        if self.finished(now_s) {
            return Vec::new();
        }
        let n = companion::TRAIL_SAMPLES;
        let mut out = Vec::with_capacity(n);
        for i in 1..=n {
            let t = now_s - (i as f64) * companion::TRAIL_STEP_S;
            if t <= self.start_s {
                break;
            }
            let k = (i - 1) as f32 / (n - 1).max(1) as f32;
            let e = Self::ease_in_out_cubic(self.progress(t));
            let (px, py) = self.point(e);
            let diameter = 7.5 - 5.3 * k;
            let opacity = 0.55 * (1.0 - k * 0.85);
            out.push((px, py, diameter, opacity));
        }
        out
    }
}

/// Complete live state for SkyStrike's companion cursor ("The Drop").
#[derive(Debug, Clone, PartialEq)]
pub struct BuddyState {
    pub x: f32,
    pub y: f32,
    pub mode: BuddyMode,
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
            flight: None,
            caption: None,
            burst_start_s: None,
            click_ripple_start_s: None,
            click_ripple_pos: None,
            born_s,
        }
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
        if self.mode.is_visible() || self.flight.is_some() {
            return true;
        }
        if let Some(start) = self.click_ripple_start_s
            && now_s - start < companion::CLICK_RIPPLE_DURATION_S
        {
            return true;
        }
        if let Some(start) = self.burst_start_s
            && now_s - start < companion::DONE_BURST_DURATION_S
        {
            return true;
        }
        false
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
/// to the razor-sharp pointer tip at `(3, 3)`.
pub fn drop_shape_path() -> Option<Path> {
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
    pb.finish()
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

    // 2. Flight trail (6 fading glowing Strike Orange dot samples behind the flying Drop)
    if let Some(flight) = buddy.flight
        && !flight.finished(now_s)
    {
        for (tx, ty, diam, alpha) in flight.trail(now_s) {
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
        }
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

    let Some(drop_path) = drop_shape_path() else {
        return;
    };

    // 5. Warm orange drop shadow halo behind the Drop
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
        pixmap.stroke_path(&drop_path, &paint, &stroke, shadow_xform, None);
    }
    if let Some(dark_shadow) = PathBuilder::from_circle(
        companion::DROP_CENTER.0,
        companion::DROP_CENTER.1 + 3.0,
        companion::DROP_RADIUS + 1.5,
    ) {
        let dp = paint_scaled([0x04, 0x06, 0x0A, 0x45], 1.0);
        pixmap.fill_path(&dark_shadow, &dp, FillRule::Winding, drop_xform, None);
    }

    // 6. Glossy PWDS Strike Orange gradient body fill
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
    pixmap.fill_path(&drop_path, &body_paint, FillRule::Winding, drop_xform, None);

    // 7. Thinking ShimmerBand: diagonal white/gold light band sweeping across every 1.1 s,
    // masked strictly to the DropShape!
    if matches!(buddy.mode, BuddyMode::Thinking) {
        render_shimmer_band(pixmap, &drop_path, drop_xform, now_s);
    }

    // 8. Soft white specular crescent highlight at top-left of the Drop belly
    if let Some(spec_path) = specular_crescent_path() {
        let spec_paint = paint_scaled([0xFF, 0xFF, 0xFF, 0x66], 1.0);
        pixmap.fill_path(&spec_path, &spec_paint, FillRule::Winding, drop_xform, None);
    }

    // 9. Crisp white 1.8px outer rim
    let rim_paint = paint_scaled([0xFF, 0xFF, 0xFF, 0xF5], 1.0);
    let rim_stroke = Stroke {
        width: 1.8,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Default::default()
    };
    pixmap.stroke_path(&drop_path, &rim_paint, &rim_stroke, drop_xform, None);

    // 10. Inner state glyph centered at (18, 18): Checkmark (Done), Pause bars (Paused), "!" (Error)
    render_inner_glyph(pixmap, buddy.mode, drop_xform);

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

/// Renders the diagonal white/gold ShimmerBand sweeping across the Drop every `1.1 s`,
/// clipped cleanly to `drop_path` via a local `tiny_skia::Mask`.
fn render_shimmer_band(pixmap: &mut Pixmap, drop_path: &Path, drop_xform: Transform, now_s: f64) {
    let Some(mut mask) = Mask::new(pixmap.width(), pixmap.height()) else {
        return;
    };
    mask.fill_path(drop_path, FillRule::Winding, true, drop_xform);

    let phase =
        ((now_s.rem_euclid(companion::SHIMMER_PERIOD_S)) / companion::SHIMMER_PERIOD_S) as f32;
    let sweep_x = -22.0 + 62.0 * phase;
    let band_xform = drop_xform
        .pre_translate(sweep_x, companion::DROP_CENTER.1)
        .pre_rotate(25.0);

    let mut pb = PathBuilder::new();
    pb.move_to(-8.0, -28.0);
    pb.line_to(8.0, -28.0);
    pb.line_to(8.0, 28.0);
    pb.line_to(-8.0, 28.0);
    pb.close();
    let Some(band_path) = pb.finish() else {
        return;
    };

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
    pixmap.fill_path(
        &band_path,
        &paint,
        FillRule::Winding,
        band_xform,
        Some(&mask),
    );
}

/// Soft top-left specular crescent highlight inside the Drop belly.
fn specular_crescent_path() -> Option<Path> {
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
    pb.finish()
}

/// Draws crisp white inner state glyphs centered inside the Drop belly `(18, 18)`.
fn render_inner_glyph(pixmap: &mut Pixmap, mode: BuddyMode, drop_xform: Transform) {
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
        _ => {}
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

        // Short and very long hops clamp within 0.22..=0.55 s.
        let short = BuddyFlight::plan((10.0, 10.0), (20.0, 10.0), 0.0);
        assert!((short.duration_s - 0.22).abs() < 1e-6);
        let long = BuddyFlight::plan((0.0, 0.0), (2500.0, 1400.0), 0.0);
        assert!((long.duration_s - 0.55).abs() < 1e-6);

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
}
