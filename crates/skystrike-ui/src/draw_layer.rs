//! Animated screen-drawing overlay layer (Skydive / Freefall clean-room port in pure Rust
//! `tiny-skia`): progressive draw-in curved glowing arrows with obsidian-glass callout pills,
//! clockwise hand-drawn circles/ellipses, rounded highlight boxes, step badges, and an
//! anti-aliased vector sans-serif glyph renderer.

use std::f32::consts::PI;

use tiny_skia::{FillRule, LineCap, LineJoin, Paint, Path, PathBuilder, Pixmap, Stroke, Transform};

use crate::overlay::{OverlayAnnotation, OverlayShape};
use crate::theme::companion;

/// Default visible lifetime for timed screen-drawing annotations (`14.0 s`).
pub const DEFAULT_ANNOTATION_DURATION_S: f64 = companion::DEFAULT_ANNOTATION_DURATION_S;

/// Duration of the progressive `0.0..=1.0` stroke draw-in animation (`0.35 s`).
pub const ANNOTATION_DRAW_IN_S: f64 = companion::ANNOTATION_DRAW_IN_S;

/// Duration of the trailing soft fade-out (`0.40 s`).
pub const ANNOTATION_FADE_OUT_S: f64 = companion::ANNOTATION_FADE_OUT_S;

/// An [`OverlayAnnotation`] equipped with creation timestamp and visible lifetime so it draws in
/// progressively over `0.35 s`, holds cleanly on screen, and fades out softly over its last `0.40 s`.
#[derive(Debug, Clone, PartialEq)]
pub struct TimedAnnotation {
    pub annotation: OverlayAnnotation,
    pub created_s: f64,
    pub duration_s: f64,
}

impl TimedAnnotation {
    /// Creates a new timed annotation starting at `created_s` for `duration_s` seconds.
    pub fn new(annotation: OverlayAnnotation, created_s: f64, duration_s: f64) -> Self {
        Self {
            annotation,
            created_s,
            duration_s: duration_s.max(ANNOTATION_DRAW_IN_S + ANNOTATION_FADE_OUT_S),
        }
    }

    /// Creates a timed annotation with the default `14.0 s` display duration.
    pub fn with_default_duration(annotation: OverlayAnnotation, created_s: f64) -> Self {
        Self::new(annotation, created_s, DEFAULT_ANNOTATION_DURATION_S)
    }

    /// Progressive draw-in fraction `0.0..=1.0` over [`ANNOTATION_DRAW_IN_S`] (`0.35 s`) using
    /// cubic ease-out (`1 - (1 - u)^3`).
    pub fn draw_progress(&self, now_s: f64) -> f32 {
        let u = ((now_s - self.created_s) / ANNOTATION_DRAW_IN_S).clamp(0.0, 1.0);
        (1.0 - (1.0 - u).powi(3)) as f32
    }

    /// Combined opacity `0.0..=1.0`: quick `0.10 s` fade-in, steady hold, then soft fade-out over
    /// the final [`ANNOTATION_FADE_OUT_S`] (`0.40 s`).
    pub fn opacity(&self, now_s: f64) -> f32 {
        let elapsed = now_s - self.created_s;
        if elapsed < 0.0 || elapsed >= self.duration_s {
            return 0.0;
        }
        let fade_in = (elapsed / 0.10).clamp(0.0, 1.0);
        let remaining = self.duration_s - elapsed;
        let fade_out = (remaining / ANNOTATION_FADE_OUT_S).clamp(0.0, 1.0);
        (fade_in * fade_out) as f32
    }

    /// Returns `true` once the annotation's lifetime has fully elapsed.
    pub fn is_expired(&self, now_s: f64) -> bool {
        now_s >= self.created_s + self.duration_s
    }

    /// Returns `true` when this annotation needs 60 FPS ticks (drawing in or fading out).
    pub fn needs_fast_tick(&self, now_s: f64) -> bool {
        if self.is_expired(now_s) {
            return false;
        }
        let elapsed = now_s - self.created_s;
        let in_draw = elapsed <= ANNOTATION_DRAW_IN_S + 0.04;
        let in_fade = elapsed >= (self.duration_s - ANNOTATION_FADE_OUT_S - 0.04).max(0.0);
        in_draw || in_fade
    }

    /// Seconds until the fade-out animation begins (or `0.0` if already fading/expired).
    pub fn seconds_until_fade_start(&self, now_s: f64) -> f64 {
        let fade_start = self.created_s + (self.duration_s - ANNOTATION_FADE_OUT_S).max(0.0);
        (fade_start - now_s).max(0.0)
    }
}

/// Computes the quadratic Bezier control point for a curved arrow (`DrawGeometry::arrowControl`),
/// always arcing gently upward (`-Y`) so it reads cleanly above target controls. Returns `None`
/// when `straight` is true or endpoints coincide.
pub fn arrow_control(from: (f32, f32), to: (f32, f32), straight: bool) -> Option<(f32, f32)> {
    if straight {
        return None;
    }
    let dx = to.0 - from.0;
    let dy = to.1 - from.1;
    let d = dx.hypot(dy);
    if d <= 1.0 {
        return None;
    }
    let (mut nx, mut ny) = (-dy / d, dx / d);
    if ny > 0.0 || (ny == 0.0 && nx > 0.0) {
        nx = -nx;
        ny = -ny;
    }
    let bend = (d * 0.2).min(80.0);
    Some((
        (from.0 + to.0) * 0.5 + nx * bend,
        (from.1 + to.1) * 0.5 + ny * bend,
    ))
}

/// Tangent arrival angle (radians) at the tip `to` of a curved or straight arrow.
pub fn head_angle(from: (f32, f32), to: (f32, f32), control: Option<(f32, f32)>) -> f32 {
    let origin = control.unwrap_or(from);
    (to.1 - origin.1).atan2(to.0 - origin.0)
}

/// Computes the two rear corners of a sharp arrowhead landing at `tip` along `angle`.
pub fn head_corners(tip: (f32, f32), angle: f32, size: f32) -> ((f32, f32), (f32, f32)) {
    let spread = PI / 7.0;
    let left = (
        tip.0 - (angle - spread).cos() * size,
        tip.1 - (angle - spread).sin() * size,
    );
    let right = (
        tip.0 - (angle + spread).cos() * size,
        tip.1 - (angle + spread).sin() * size,
    );
    (left, right)
}

/// Computes the clamped screen-local `(x, y, width, height)` bounding rectangle for a callout
/// pill anchored cleanly to `shape` (`DrawMetrics::labelAnchor` port).
pub fn compute_callout_rect(
    shape: &OverlayShape,
    label: &str,
    origin: (i32, i32),
    frame_w: f32,
    frame_h: f32,
) -> (f32, f32, f32, f32) {
    let font_size = 12.5_f32;
    let text_w = measure_vector_text(label, font_size);
    let dot_span = 14.0_f32;
    let pad_x = 11.0_f32;
    let w = (text_w + dot_span + pad_x * 2.0).clamp(56.0, (frame_w - 16.0).max(56.0));
    let h = 26.0_f32;
    let ox = origin.0 as f32;
    let oy = origin.1 as f32;

    let (raw_x, raw_y) = match shape {
        OverlayShape::Arrow {
            from_x,
            from_y,
            to_x: _,
            to_y,
        } => {
            let ax = *from_x - ox;
            let ay = *from_y - oy;
            let by = *to_y - oy;
            let y = if ay <= by { ay - h - 8.0 } else { ay + 8.0 };
            (ax - w * 0.5, y)
        }
        OverlayShape::Step { x, y, .. } => {
            let lx = *x - ox;
            let ly = *y - oy;
            let left_x = lx - 14.0 - 8.0 - w;
            if left_x >= 8.0 {
                (left_x, ly - h * 0.5)
            } else {
                (lx + 14.0 + 8.0, ly - h * 0.5)
            }
        }
        OverlayShape::Box {
            x,
            y,
            width,
            height,
        } => place_beside_rect(*x - ox, *y - oy, *width, *height, w, h, frame_w, frame_h),
        OverlayShape::Circle { cx, cy, radius } => place_beside_rect(
            *cx - ox - *radius,
            *cy - oy - *radius,
            *radius * 2.0,
            *radius * 2.0,
            w,
            h,
            frame_w,
            frame_h,
        ),
        OverlayShape::Ellipse { cx, cy, rx, ry } => place_beside_rect(
            *cx - ox - *rx,
            *cy - oy - *ry,
            *rx * 2.0,
            *ry * 2.0,
            w,
            h,
            frame_w,
            frame_h,
        ),
    };

    let margin = 8.0_f32;
    let max_x = (frame_w - w - margin).max(margin);
    let max_y = (frame_h - h - margin).max(margin);
    (raw_x.clamp(margin, max_x), raw_y.clamp(margin, max_y), w, h)
}

#[allow(clippy::too_many_arguments)]
fn place_beside_rect(
    rx: f32,
    ry: f32,
    rw: f32,
    rh: f32,
    pill_w: f32,
    pill_h: f32,
    frame_w: f32,
    frame_h: f32,
) -> (f32, f32) {
    let side_x = rx + rw + 10.0;
    let side_y = ry + rh * 0.5 - pill_h * 0.5;
    if side_x + pill_w <= frame_w - 8.0 {
        return (side_x, side_y);
    }
    let below_x = rx + rw * 0.5 - pill_w * 0.5;
    let below_y = ry + rh + 8.0;
    if below_y + pill_h <= frame_h - 8.0 {
        return (below_x, below_y);
    }
    (below_x, ry - pill_h - 8.0)
}

/// Renders a slice of [`TimedAnnotation`]s into `pixmap` at timestamp `now_s`.
pub fn render_timed_annotations(
    pixmap: &mut Pixmap,
    annotations: &[TimedAnnotation],
    origin: (i32, i32),
    now_s: f64,
) {
    for item in annotations {
        render_timed_annotation(pixmap, item, origin, now_s);
    }
}

/// Renders a single [`TimedAnnotation`] with progressive draw-in, soft glow halo, contrast halo,
/// crisp PWDS Strike Orange stroke, and obsidian-glass SkyStrike callout pill.
pub fn render_timed_annotation(
    pixmap: &mut Pixmap,
    item: &TimedAnnotation,
    origin: (i32, i32),
    now_s: f64,
) {
    let alpha = item.opacity(now_s);
    if alpha <= 0.002 {
        return;
    }
    let progress = item.draw_progress(now_s);
    if progress <= 0.001 {
        return;
    }

    let ann = &item.annotation;
    let ox = origin.0 as f32;
    let oy = origin.1 as f32;
    let base_color = ann.color;
    let frame_w = pixmap.width() as f32;
    let frame_h = pixmap.height() as f32;

    match &ann.shape {
        OverlayShape::Arrow {
            from_x,
            from_y,
            to_x,
            to_y,
        } => {
            let a = (*from_x - ox, *from_y - oy);
            let b = (*to_x - ox, *to_y - oy);
            let w = ann.stroke_width.max(3.5);
            let ctrl = arrow_control(a, b, false);
            if let Some(shaft) = partial_quad_or_line_path(a, ctrl, b, progress) {
                stroke_glowing_path(pixmap, &shaft, base_color, w, alpha);
            }

            if progress > 0.78 {
                let head_alpha = alpha * ((progress - 0.78) / 0.22).clamp(0.0, 1.0);
                let angle = head_angle(a, b, ctrl);
                let head_size = 11.0 + w * 1.65;
                let (left, right) = head_corners(b, angle, head_size);
                let mut pb = PathBuilder::new();
                pb.move_to(b.0, b.1);
                pb.line_to(left.0, left.1);
                pb.line_to(right.0, right.1);
                pb.close();
                if let Some(tri) = pb.finish() {
                    let dark_halo = paint_scaled(companion::DARK_HALO, head_alpha * 0.75);
                    let halo_stroke = Stroke {
                        width: 2.6,
                        line_cap: LineCap::Round,
                        line_join: LineJoin::Round,
                        ..Default::default()
                    };
                    pixmap.stroke_path(&tri, &dark_halo, &halo_stroke, Transform::identity(), None);
                    let fill_paint = paint_scaled(base_color, head_alpha);
                    pixmap.fill_path(
                        &tri,
                        &fill_paint,
                        FillRule::Winding,
                        Transform::identity(),
                        None,
                    );
                }
            }
        }
        OverlayShape::Circle { cx, cy, radius } => {
            if *radius <= 1.0 {
                return;
            }
            let lcx = *cx - ox;
            let lcy = *cy - oy;
            let w = ann.stroke_width.max(3.0);
            if let Some(arc) = clockwise_ellipse_arc_path(lcx, lcy, *radius, *radius, progress) {
                stroke_glowing_path(pixmap, &arc, base_color, w, alpha);
            }
            if progress >= 0.96
                && let Some(full) = PathBuilder::from_circle(lcx, lcy, *radius)
            {
                let tint = paint_scaled(base_color, alpha * 0.08);
                pixmap.fill_path(&full, &tint, FillRule::Winding, Transform::identity(), None);
            }
        }
        OverlayShape::Ellipse { cx, cy, rx, ry } => {
            if *rx <= 1.0 || *ry <= 1.0 {
                return;
            }
            let lcx = *cx - ox;
            let lcy = *cy - oy;
            let w = ann.stroke_width.max(3.0);
            if let Some(arc) = clockwise_ellipse_arc_path(lcx, lcy, *rx, *ry, progress) {
                stroke_glowing_path(pixmap, &arc, base_color, w, alpha);
            }
            if progress >= 0.96
                && let Some(full) = clockwise_ellipse_arc_path(lcx, lcy, *rx, *ry, 1.0)
            {
                let tint = paint_scaled(base_color, alpha * 0.08);
                pixmap.fill_path(&full, &tint, FillRule::Winding, Transform::identity(), None);
            }
        }
        OverlayShape::Box {
            x,
            y,
            width,
            height,
        } => {
            if *width <= 1.0 || *height <= 1.0 {
                return;
            }
            let lx = *x - ox;
            let ly = *y - oy;
            let w = ann.stroke_width.max(3.0);
            let corner_r = 8.0_f32.min(width.min(*height) / 3.0);
            if progress >= 0.9
                && let Some(full) = rounded_rect_path(lx, ly, *width, *height, corner_r)
            {
                let tint_k = ((progress - 0.9) / 0.1).clamp(0.0, 1.0);
                let tint = paint_scaled(base_color, alpha * 0.10 * tint_k);
                pixmap.fill_path(&full, &tint, FillRule::Winding, Transform::identity(), None);
            }
            if let Some(outline) =
                progressive_rounded_rect_path(lx, ly, *width, *height, corner_r, progress)
            {
                stroke_glowing_path(pixmap, &outline, base_color, w, alpha);
            }
        }
        OverlayShape::Step { x, y, label } => {
            let lx = *x - ox;
            let ly = *y - oy;
            // Small pop: 0.6 -> 1.08 -> 1.0
            let s = if progress < 0.7 {
                0.6 + 0.48 * (progress / 0.7)
            } else {
                1.08 - 0.08 * ((progress - 0.7) / 0.3)
            };
            let r = 13.0 * s;
            if let Some(shadow) = PathBuilder::from_circle(lx, ly + 2.0, r + 2.0) {
                let sp = paint_scaled(companion::DARK_HALO, alpha * 0.45);
                pixmap.fill_path(&shadow, &sp, FillRule::Winding, Transform::identity(), None);
            }
            if let Some(circle) = PathBuilder::from_circle(lx, ly, r) {
                let fill = paint_scaled(base_color, alpha);
                pixmap.fill_path(
                    &circle,
                    &fill,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
                let rim = paint_scaled([0xFF, 0xFF, 0xFF, 0xF5], alpha);
                let rim_stroke = Stroke {
                    width: 2.0,
                    ..Default::default()
                };
                pixmap.stroke_path(&circle, &rim, &rim_stroke, Transform::identity(), None);
            }
            let fs = 12.0 * s;
            let tw = measure_vector_text(label, fs);
            draw_vector_text(
                pixmap,
                label,
                lx - tw * 0.5,
                ly - fs * 0.5,
                fs,
                scale_alpha([0xFF, 0xFF, 0xFF, 0xFF], alpha),
            );
        }
    }

    if let Some(label) = ann.label.as_deref().filter(|s| !s.trim().is_empty())
        && progress > 0.55
    {
        let pill_alpha = alpha * ((progress - 0.55) / 0.45).clamp(0.0, 1.0);
        let (px, py, pw, ph) = compute_callout_rect(&ann.shape, label, origin, frame_w, frame_h);
        draw_obsidian_callout_pill(
            pixmap, px, py, pw, ph, label, base_color, pill_alpha, false, 1.0,
        );
    }
}

/// Draws a sleek translucent matte-neutral SkyStrike callout pill (`#181818`, Strike Orange
/// border, glowing dot, crisp anti-aliased vector text). Shared by `draw_layer` and `buddy`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_obsidian_callout_pill(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    text: &str,
    dot_color: [u8; 4],
    alpha: f32,
    border_matches_dot: bool,
    dot_pulse: f32,
) {
    if alpha <= 0.002 || w <= 4.0 || h <= 4.0 {
        return;
    }
    let radius = h * 0.5;

    // Soft drop shadow behind pill
    if let Some(shadow) = rounded_rect_path(x - 1.0, y + 2.5, w + 2.0, h + 1.0, radius + 1.0) {
        let shadow_paint = paint_scaled([0x00, 0x00, 0x00, 0x70], alpha);
        pixmap.fill_path(
            &shadow,
            &shadow_paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }

    if let Some(pill) = rounded_rect_path(x, y, w, h, radius) {
        let bg = paint_scaled(companion::OBSIDIAN_GLASS, alpha);
        pixmap.fill_path(&pill, &bg, FillRule::Winding, Transform::identity(), None);

        // Top subtle specular rim
        let border_col = if border_matches_dot {
            [dot_color[0], dot_color[1], dot_color[2], 0x99]
        } else {
            companion::OBSIDIAN_BORDER
        };
        let border = paint_scaled(border_col, alpha);
        let stroke = Stroke {
            width: 1.25,
            ..Default::default()
        };
        pixmap.stroke_path(&pill, &border, &stroke, Transform::identity(), None);
    }

    // Glowing SkyStrike accent dot on the left
    let dot_cx = x + 12.5;
    let dot_cy = y + h * 0.5;
    let dot_a = (alpha * dot_pulse.clamp(0.25, 1.0)).clamp(0.0, 1.0);
    if let Some(glow) = PathBuilder::from_circle(dot_cx, dot_cy, 5.5) {
        let glow_paint = paint_scaled([dot_color[0], dot_color[1], dot_color[2], 0x48], dot_a);
        pixmap.fill_path(
            &glow,
            &glow_paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }
    if let Some(dot) = PathBuilder::from_circle(dot_cx, dot_cy, 3.2) {
        let dot_paint = paint_scaled(dot_color, dot_a);
        pixmap.fill_path(
            &dot,
            &dot_paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }

    // Crisp anti-aliased vector text
    let font_size = (h * 0.48).clamp(11.0, 14.0);
    let text_x = x + 22.0;
    let text_y = y + (h - font_size) * 0.5 + 0.5;
    draw_vector_text(
        pixmap,
        text,
        text_x,
        text_y,
        font_size,
        scale_alpha(companion::OBSIDIAN_TEXT, alpha),
    );
}

fn stroke_glowing_path(
    pixmap: &mut Pixmap,
    path: &Path,
    color: [u8; 4],
    core_width: f32,
    alpha: f32,
) {
    // Pass 1 & 2: Layered soft Strike Orange glow halo (pure tiny-skia approximation of blur)
    for (extra_w, glow_a) in [(9.0_f32, 0.14_f32), (5.0_f32, 0.28_f32)] {
        let paint = paint_scaled(color, alpha * glow_a);
        let stroke = Stroke {
            width: core_width + extra_w,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            ..Default::default()
        };
        pixmap.stroke_path(path, &paint, &stroke, Transform::identity(), None);
    }

    // Pass 3: Dark contrast halo so ink reads cleanly on bright white apps
    let dark_paint = paint_scaled(companion::DARK_HALO, alpha * 0.65);
    let dark_stroke = Stroke {
        width: core_width + 2.4,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Default::default()
    };
    pixmap.stroke_path(path, &dark_paint, &dark_stroke, Transform::identity(), None);

    // Pass 4: Crisp core ink stroke
    let core_paint = paint_scaled(color, alpha);
    let core_stroke = Stroke {
        width: core_width,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Default::default()
    };
    pixmap.stroke_path(path, &core_paint, &core_stroke, Transform::identity(), None);
}

/// Exact De Casteljau progressive subdivision for a quadratic Bezier (or straight line) over `[0, t]`.
fn partial_quad_or_line_path(
    a: (f32, f32),
    control: Option<(f32, f32)>,
    b: (f32, f32),
    t: f32,
) -> Option<Path> {
    let t = t.clamp(0.0, 1.0);
    if t <= 0.001 {
        return None;
    }
    let mut pb = PathBuilder::new();
    pb.move_to(a.0, a.1);
    if let Some(c) = control {
        let q1 = (a.0 + (c.0 - a.0) * t, a.1 + (c.1 - a.1) * t);
        let r1 = (c.0 + (b.0 - c.0) * t, c.1 + (b.1 - c.1) * t);
        let q2 = (q1.0 + (r1.0 - q1.0) * t, q1.1 + (r1.1 - q1.1) * t);
        pb.quad_to(q1.0, q1.1, q2.0, q2.1);
    } else {
        pb.line_to(a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
    }
    pb.finish()
}

/// Clockwise hand-drawn ellipse/circle arc starting at 12 o'clock (`-PI / 2`), sweeping
/// `2 * PI * progress`.
fn clockwise_ellipse_arc_path(cx: f32, cy: f32, rx: f32, ry: f32, progress: f32) -> Option<Path> {
    let progress = progress.clamp(0.0, 1.0);
    if progress <= 0.001 || rx <= 0.5 || ry <= 0.5 {
        return None;
    }
    let total_steps = 72usize;
    let sweep = 2.0 * PI * progress;
    let steps = ((total_steps as f32 * progress).ceil() as usize).max(2);
    let mut pb = PathBuilder::new();
    for i in 0..=steps {
        let f = i as f32 / steps as f32;
        let angle = -PI * 0.5 + sweep * f;
        // Subtle organic hand-drawn wobble (+/- 1.2%) that closes cleanly at 0 and 2*PI
        let wobble = 1.0 + 0.012 * (angle * 3.0).sin() * (PI * f).sin();
        let px = cx + rx * wobble * angle.cos();
        let py = cy + ry * wobble * angle.sin();
        if i == 0 {
            pb.move_to(px, py);
        } else {
            pb.line_to(px, py);
        }
    }
    if progress >= 0.999 {
        pb.close();
    }
    pb.finish()
}

/// Progressive perimeter path around a rounded rectangle starting at top-left.
fn progressive_rounded_rect_path(
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    progress: f32,
) -> Option<Path> {
    let progress = progress.clamp(0.0, 1.0);
    if progress >= 0.999 {
        return rounded_rect_path(x, y, w, h, radius);
    }
    if progress <= 0.001 || w <= 0.5 || h <= 0.5 {
        return None;
    }
    let r = radius.clamp(0.0, (w * 0.5).min(h * 0.5));
    let mut pts: Vec<(f32, f32)> = Vec::with_capacity(48);
    let push_arc = |pts: &mut Vec<(f32, f32)>, cx: f32, cy: f32, start_a: f32, end_a: f32| {
        let arc_steps = 6usize;
        for i in 0..=arc_steps {
            let a = start_a + (end_a - start_a) * (i as f32 / arc_steps as f32);
            pts.push((cx + r * a.cos(), cy + r * a.sin()));
        }
    };
    pts.push((x + r, y));
    pts.push((x + w - r, y));
    push_arc(&mut pts, x + w - r, y + r, -PI * 0.5, 0.0);
    pts.push((x + w, y + h - r));
    push_arc(&mut pts, x + w - r, y + h - r, 0.0, PI * 0.5);
    pts.push((x + r, y + h));
    push_arc(&mut pts, x + r, y + h - r, PI * 0.5, PI);
    pts.push((x, y + r));
    push_arc(&mut pts, x + r, y + r, PI, PI * 1.5);

    let mut total_len = 0.0_f32;
    for pair in pts.windows(2) {
        total_len += (pair[1].0 - pair[0].0).hypot(pair[1].1 - pair[0].1);
    }
    if total_len <= 0.5 {
        return None;
    }
    let mut remain = total_len * progress;
    let mut pb = PathBuilder::new();
    pb.move_to(pts[0].0, pts[0].1);
    for pair in pts.windows(2) {
        let seg = (pair[1].0 - pair[0].0).hypot(pair[1].1 - pair[0].1);
        if seg <= 1e-4 {
            continue;
        }
        if remain >= seg {
            pb.line_to(pair[1].0, pair[1].1);
            remain -= seg;
        } else {
            let k = (remain / seg).clamp(0.0, 1.0);
            pb.line_to(
                pair[0].0 + (pair[1].0 - pair[0].0) * k,
                pair[0].1 + (pair[1].1 - pair[0].1) * k,
            );
            break;
        }
    }
    pb.finish()
}

pub(crate) fn rounded_rect_path(x: f32, y: f32, w: f32, h: f32, radius: f32) -> Option<Path> {
    if w <= 0.5 || h <= 0.5 {
        return None;
    }
    let r = radius.clamp(0.0, (w * 0.5).min(h * 0.5));
    let k = 0.552_284_8 * r;
    let right = x + w;
    let bottom = y + h;
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(right - r, y);
    pb.cubic_to(right - r + k, y, right, y + r - k, right, y + r);
    pb.line_to(right, bottom - r);
    pb.cubic_to(
        right,
        bottom - r + k,
        right - r + k,
        bottom,
        right - r,
        bottom,
    );
    pb.line_to(x + r, bottom);
    pb.cubic_to(x + r - k, bottom, x, bottom - r + k, x, bottom - r);
    pb.line_to(x, y + r);
    pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
    pb.close();
    pb.finish()
}

pub(crate) fn scale_alpha(color: [u8; 4], alpha: f32) -> [u8; 4] {
    let a = ((color[3] as f32) * alpha.clamp(0.0, 1.0)).round() as u8;
    [color[0], color[1], color[2], a]
}

pub(crate) fn paint_scaled(color: [u8; 4], alpha: f32) -> Paint<'static> {
    let c = scale_alpha(color, alpha);
    let mut paint = Paint::default();
    paint.set_color_rgba8(c[0], c[1], c[2], c[3]);
    paint.anti_alias = true;
    paint
}

// ---------------------------------------------------------------------------
// Crisp Pure-Rust Anti-Aliased Geometric Sans-Serif Vector Text Renderer
// ---------------------------------------------------------------------------

/// Measures the horizontal advance width (in pixels) of `text` rendered at `font_size` px.
pub(crate) fn measure_vector_text(text: &str, font_size: f32) -> f32 {
    if text.is_empty() {
        return 0.0;
    }
    if let Some(width) = crate::text_measure::measure(text, font_size) {
        return width;
    }
    let tracking = font_size * 0.08;
    let mut total = 0.0_f32;
    let mut count = 0usize;
    for ch in text.chars() {
        total += glyph_advance(ch) * font_size;
        count += 1;
    }
    if count > 1 {
        total += tracking * (count - 1) as f32;
    }
    total
}

/// Renders crisp anti-aliased vector sans-serif text into `pixmap` using `tiny-skia` strokes
/// and filled dots. Top-left of cap box is `(x, y)`, em height is `font_size`.
pub(crate) fn draw_vector_text(
    pixmap: &mut Pixmap,
    text: &str,
    x: f32,
    y: f32,
    font_size: f32,
    color: [u8; 4],
) {
    if text.is_empty() || color[3] == 0 || font_size <= 2.0 {
        return;
    }
    if crate::text_measure::draw(pixmap, text, x, y, font_size, color) {
        return;
    }
    let mut paint = Paint::default();
    paint.set_color_rgba8(color[0], color[1], color[2], color[3]);
    paint.anti_alias = true;

    let stroke = Stroke {
        width: (font_size * 0.135).clamp(1.25, 2.6),
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Default::default()
    };
    let dot_r = (stroke.width * 0.62).max(0.85);
    let tracking = font_size * 0.08;
    let mut cursor_x = x;

    let mut pb = PathBuilder::new();
    let mut dots: Vec<(f32, f32)> = Vec::new();

    for ch in text.chars() {
        let adv = glyph_advance(ch) * font_size;
        append_glyph(&mut pb, &mut dots, ch, cursor_x, y, font_size);
        cursor_x += adv + tracking;
    }

    if let Some(path) = pb.finish() {
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
    for (dx, dy) in dots {
        if let Some(dot) = PathBuilder::from_circle(dx, dy, dot_r) {
            pixmap.fill_path(&dot, &paint, FillRule::Winding, Transform::identity(), None);
        }
    }
}

fn glyph_advance(ch: char) -> f32 {
    match ch {
        ' ' => 0.34,
        'i' | 'l' | '!' | '.' | ',' | ':' | ';' | '\'' | '|' => 0.24,
        'I' | 'j' | 't' | 'f' | '(' | ')' | '[' | ']' | '"' => 0.36,
        'r' | '1' | '-' | '/' | '\\' => 0.42,
        'm' | 'w' | 'M' | 'W' => 0.76,
        'A'..='Z' | '0'..='9' | '&' | '@' | '%' | '#' => 0.58,
        _ => 0.52,
    }
}

/// Appends anti-aliased vector strokes for a single character inside `(ox, oy)` scaled by `s`.
/// Vertical metric: cap top `0.06`, x-height `0.34`, baseline `0.84`, descender `1.04`.
fn append_glyph(
    pb: &mut PathBuilder,
    dots: &mut Vec<(f32, f32)>,
    ch: char,
    ox: f32,
    oy: f32,
    s: f32,
) {
    let w = glyph_advance(ch);
    let m = |pb: &mut PathBuilder, x: f32, y: f32| pb.move_to(ox + x * s, oy + y * s);
    let l = |pb: &mut PathBuilder, x: f32, y: f32| pb.line_to(ox + x * s, oy + y * s);
    let q = |pb: &mut PathBuilder, cx: f32, cy: f32, x: f32, y: f32| {
        pb.quad_to(ox + cx * s, oy + cy * s, ox + x * s, oy + y * s)
    };
    let dot = |dots: &mut Vec<(f32, f32)>, x: f32, y: f32| dots.push((ox + x * s, oy + y * s));

    let cap = 0.08_f32;
    let xh = 0.36_f32;
    let mid = 0.48_f32;
    let base = 0.84_f32;
    let desc = 1.04_f32;

    match ch {
        ' ' => {}
        // Uppercase
        'A' => {
            m(pb, 0.04, base);
            l(pb, w * 0.5, cap);
            l(pb, w - 0.04, base);
            m(pb, 0.15, 0.60);
            l(pb, w - 0.15, 0.60);
        }
        'B' => {
            m(pb, 0.06, base);
            l(pb, 0.06, cap);
            l(pb, w * 0.64, cap);
            q(pb, w * 0.96, cap, w * 0.96, 0.27);
            q(pb, w * 0.96, 0.45, w * 0.64, 0.45);
            l(pb, 0.06, 0.45);
            m(pb, w * 0.64, 0.45);
            q(pb, w, 0.45, w, 0.65);
            q(pb, w, base, w * 0.64, base);
            l(pb, 0.06, base);
        }
        'C' => {
            m(pb, w * 0.92, 0.21);
            q(pb, w * 0.78, cap, w * 0.50, cap);
            q(pb, 0.04, cap, 0.04, mid);
            q(pb, 0.04, base, w * 0.50, base);
            q(pb, w * 0.78, base, w * 0.92, 0.71);
        }
        'D' => {
            m(pb, 0.06, cap);
            l(pb, 0.06, base);
            l(pb, w * 0.50, base);
            q(pb, w * 0.96, base, w * 0.96, mid);
            q(pb, w * 0.96, cap, w * 0.50, cap);
            l(pb, 0.06, cap);
        }
        'E' => {
            m(pb, w * 0.90, cap);
            l(pb, 0.08, cap);
            l(pb, 0.08, base);
            l(pb, w * 0.90, base);
            m(pb, 0.08, 0.46);
            l(pb, w * 0.76, 0.46);
        }
        'F' => {
            m(pb, w * 0.90, cap);
            l(pb, 0.08, cap);
            l(pb, 0.08, base);
            m(pb, 0.08, 0.47);
            l(pb, w * 0.74, 0.47);
        }
        'G' => {
            m(pb, w * 0.90, 0.20);
            q(pb, w * 0.76, cap, w * 0.50, cap);
            q(pb, 0.04, cap, 0.04, mid);
            q(pb, 0.04, base, w * 0.50, base);
            q(pb, w * 0.94, base, w * 0.94, 0.54);
            l(pb, w * 0.54, 0.54);
        }
        'H' => {
            m(pb, 0.08, cap);
            l(pb, 0.08, base);
            m(pb, w - 0.08, cap);
            l(pb, w - 0.08, base);
            m(pb, 0.08, 0.46);
            l(pb, w - 0.08, 0.46);
        }
        'I' => {
            m(pb, w * 0.5, cap);
            l(pb, w * 0.5, base);
            m(pb, 0.08, cap);
            l(pb, w - 0.08, cap);
            m(pb, 0.08, base);
            l(pb, w - 0.08, base);
        }
        'J' => {
            m(pb, w * 0.80, cap);
            l(pb, w * 0.80, 0.64);
            q(pb, w * 0.80, base, w * 0.42, base);
            q(pb, 0.06, base, 0.06, 0.68);
        }
        'K' => {
            m(pb, 0.08, cap);
            l(pb, 0.08, base);
            m(pb, w * 0.92, cap);
            l(pb, 0.12, 0.50);
            l(pb, w * 0.94, base);
        }
        'L' => {
            m(pb, 0.08, cap);
            l(pb, 0.08, base);
            l(pb, w * 0.90, base);
        }
        'M' => {
            m(pb, 0.06, base);
            l(pb, 0.06, cap);
            l(pb, w * 0.50, 0.58);
            l(pb, w - 0.06, cap);
            l(pb, w - 0.06, base);
        }
        'N' => {
            m(pb, 0.08, base);
            l(pb, 0.08, cap);
            l(pb, w - 0.08, base);
            l(pb, w - 0.08, cap);
        }
        'O' => {
            append_oval(pb, ox + w * 0.5 * s, oy + 0.46 * s, w * 0.44 * s, 0.38 * s);
        }
        'P' => {
            m(pb, 0.08, base);
            l(pb, 0.08, cap);
            l(pb, w * 0.62, cap);
            q(pb, w * 0.96, cap, w * 0.96, 0.29);
            q(pb, w * 0.96, 0.50, w * 0.62, 0.50);
            l(pb, 0.08, 0.50);
        }
        'Q' => {
            append_oval(pb, ox + w * 0.5 * s, oy + 0.46 * s, w * 0.44 * s, 0.38 * s);
            m(pb, w * 0.60, 0.62);
            l(pb, w * 0.96, 0.92);
        }
        'R' => {
            m(pb, 0.08, base);
            l(pb, 0.08, cap);
            l(pb, w * 0.62, cap);
            q(pb, w * 0.96, cap, w * 0.96, 0.28);
            q(pb, w * 0.96, 0.49, w * 0.62, 0.49);
            l(pb, 0.08, 0.49);
            m(pb, w * 0.56, 0.49);
            l(pb, w * 0.94, base);
        }
        'S' => {
            m(pb, w * 0.90, 0.21);
            q(pb, w * 0.80, cap, w * 0.48, cap);
            q(pb, 0.06, cap, 0.06, 0.26);
            q(pb, 0.06, 0.42, w * 0.48, 0.47);
            q(pb, w * 0.96, 0.52, w * 0.96, 0.67);
            q(pb, w * 0.96, base, w * 0.48, base);
            q(pb, 0.14, base, 0.06, 0.71);
        }
        'T' => {
            m(pb, 0.04, cap);
            l(pb, w - 0.04, cap);
            m(pb, w * 0.5, cap);
            l(pb, w * 0.5, base);
        }
        'U' => {
            m(pb, 0.08, cap);
            l(pb, 0.08, 0.58);
            q(pb, 0.08, base, w * 0.5, base);
            q(pb, w - 0.08, base, w - 0.08, 0.58);
            l(pb, w - 0.08, cap);
        }
        'V' => {
            m(pb, 0.04, cap);
            l(pb, w * 0.5, base);
            l(pb, w - 0.04, cap);
        }
        'W' => {
            m(pb, 0.04, cap);
            l(pb, w * 0.26, base);
            l(pb, w * 0.50, 0.34);
            l(pb, w * 0.74, base);
            l(pb, w - 0.04, cap);
        }
        'X' => {
            m(pb, 0.06, cap);
            l(pb, w - 0.06, base);
            m(pb, w - 0.06, cap);
            l(pb, 0.06, base);
        }
        'Y' => {
            m(pb, 0.04, cap);
            l(pb, w * 0.5, 0.48);
            l(pb, w - 0.04, cap);
            m(pb, w * 0.5, 0.48);
            l(pb, w * 0.5, base);
        }
        'Z' => {
            m(pb, 0.06, cap);
            l(pb, w - 0.06, cap);
            l(pb, 0.06, base);
            l(pb, w - 0.06, base);
        }
        // Lowercase
        'a' => {
            m(pb, 0.10, 0.43);
            q(pb, w * 0.46, 0.31, w * 0.86, 0.43);
            l(pb, w * 0.86, base);
            m(pb, w * 0.86, 0.56);
            q(pb, w * 0.10, 0.54, 0.08, 0.71);
            q(pb, 0.08, base, w * 0.48, base);
            q(pb, w * 0.74, base, w * 0.86, 0.74);
        }
        'b' => {
            m(pb, 0.08, cap);
            l(pb, 0.08, base);
            m(pb, 0.08, 0.54);
            q(pb, 0.08, xh, w * 0.54, xh);
            q(pb, w * 0.94, xh, w * 0.94, 0.60);
            q(pb, w * 0.94, base, w * 0.54, base);
            q(pb, 0.08, base, 0.08, 0.68);
        }
        'c' => {
            m(pb, w * 0.90, 0.46);
            q(pb, w * 0.76, xh, w * 0.50, xh);
            q(pb, 0.06, xh, 0.06, 0.60);
            q(pb, 0.06, base, w * 0.50, base);
            q(pb, w * 0.78, base, w * 0.90, 0.74);
        }
        'd' => {
            m(pb, w - 0.08, cap);
            l(pb, w - 0.08, base);
            m(pb, w - 0.08, 0.54);
            q(pb, w - 0.08, xh, w * 0.46, xh);
            q(pb, 0.06, xh, 0.06, 0.60);
            q(pb, 0.06, base, w * 0.46, base);
            q(pb, w - 0.08, base, w - 0.08, 0.68);
        }
        'e' => {
            m(pb, 0.08, 0.58);
            l(pb, w * 0.92, 0.58);
            q(pb, w * 0.92, xh, w * 0.50, xh);
            q(pb, 0.06, xh, 0.06, 0.60);
            q(pb, 0.06, base, w * 0.52, base);
            q(pb, w * 0.78, base, w * 0.88, 0.76);
        }
        'f' => {
            m(pb, w * 0.86, 0.12);
            q(pb, w * 0.42, 0.06, w * 0.42, 0.30);
            l(pb, w * 0.42, base);
            m(pb, 0.10, xh + 0.04);
            l(pb, w * 0.84, xh + 0.04);
        }
        'g' => {
            append_oval(pb, ox + w * 0.48 * s, oy + 0.59 * s, w * 0.40 * s, 0.23 * s);
            m(pb, w * 0.88, xh);
            l(pb, w * 0.88, 0.86);
            q(pb, w * 0.88, desc, w * 0.48, desc);
            q(pb, 0.14, desc, 0.10, 0.94);
        }
        'h' => {
            m(pb, 0.08, cap);
            l(pb, 0.08, base);
            m(pb, 0.08, 0.54);
            q(pb, 0.08, xh, w * 0.54, xh);
            q(pb, w - 0.08, xh, w - 0.08, 0.56);
            l(pb, w - 0.08, base);
        }
        'i' => {
            m(pb, w * 0.5, xh);
            l(pb, w * 0.5, base);
            dot(dots, w * 0.5, 0.15);
        }
        'j' => {
            m(pb, w * 0.62, xh);
            l(pb, w * 0.62, 0.86);
            q(pb, w * 0.62, desc, w * 0.24, desc);
            dot(dots, w * 0.62, 0.15);
        }
        'k' => {
            m(pb, 0.08, cap);
            l(pb, 0.08, base);
            m(pb, w * 0.88, xh);
            l(pb, 0.12, 0.62);
            l(pb, w * 0.90, base);
        }
        'l' => {
            m(pb, w * 0.5, cap);
            l(pb, w * 0.5, base);
        }
        'm' => {
            m(pb, 0.06, xh);
            l(pb, 0.06, base);
            m(pb, 0.06, 0.52);
            q(pb, 0.06, xh, w * 0.28, xh);
            q(pb, w * 0.50, xh, w * 0.50, 0.54);
            l(pb, w * 0.50, base);
            m(pb, w * 0.50, 0.52);
            q(pb, w * 0.50, xh, w * 0.72, xh);
            q(pb, w - 0.06, xh, w - 0.06, 0.54);
            l(pb, w - 0.06, base);
        }
        'n' => {
            m(pb, 0.08, xh);
            l(pb, 0.08, base);
            m(pb, 0.08, 0.54);
            q(pb, 0.08, xh, w * 0.54, xh);
            q(pb, w - 0.08, xh, w - 0.08, 0.56);
            l(pb, w - 0.08, base);
        }
        'o' => {
            append_oval(pb, ox + w * 0.50 * s, oy + 0.60 * s, w * 0.42 * s, 0.24 * s);
        }
        'p' => {
            m(pb, 0.08, xh);
            l(pb, 0.08, desc);
            m(pb, 0.08, 0.54);
            q(pb, 0.08, xh, w * 0.54, xh);
            q(pb, w * 0.94, xh, w * 0.94, 0.60);
            q(pb, w * 0.94, base, w * 0.54, base);
            q(pb, 0.08, base, 0.08, 0.68);
        }
        'q' => {
            m(pb, w - 0.08, xh);
            l(pb, w - 0.08, desc);
            m(pb, w - 0.08, 0.54);
            q(pb, w - 0.08, xh, w * 0.46, xh);
            q(pb, 0.06, xh, 0.06, 0.60);
            q(pb, 0.06, base, w * 0.46, base);
            q(pb, w - 0.08, base, w - 0.08, 0.68);
        }
        'r' => {
            m(pb, 0.12, xh);
            l(pb, 0.12, base);
            m(pb, 0.12, 0.54);
            q(pb, 0.16, xh, w * 0.86, xh + 0.02);
        }
        's' => {
            m(pb, w * 0.88, 0.44);
            q(pb, w * 0.74, xh, w * 0.48, xh);
            q(pb, 0.08, xh, 0.08, 0.48);
            q(pb, 0.08, 0.58, w * 0.50, 0.60);
            q(pb, w * 0.92, 0.62, w * 0.92, 0.72);
            q(pb, w * 0.92, base, w * 0.48, base);
            q(pb, 0.16, base, 0.08, 0.76);
        }
        't' => {
            m(pb, w * 0.44, 0.16);
            l(pb, w * 0.44, 0.74);
            q(pb, w * 0.44, base, w * 0.84, base);
            m(pb, 0.10, xh + 0.02);
            l(pb, w * 0.84, xh + 0.02);
        }
        'u' => {
            m(pb, 0.08, xh);
            l(pb, 0.08, 0.64);
            q(pb, 0.08, base, w * 0.48, base);
            q(pb, w - 0.08, base, w - 0.08, 0.64);
            m(pb, w - 0.08, xh);
            l(pb, w - 0.08, base);
        }
        'v' => {
            m(pb, 0.06, xh);
            l(pb, w * 0.5, base);
            l(pb, w - 0.06, xh);
        }
        'w' => {
            m(pb, 0.04, xh);
            l(pb, w * 0.26, base);
            l(pb, w * 0.50, 0.48);
            l(pb, w * 0.74, base);
            l(pb, w - 0.04, xh);
        }
        'x' => {
            m(pb, 0.08, xh);
            l(pb, w - 0.08, base);
            m(pb, w - 0.08, xh);
            l(pb, 0.08, base);
        }
        'y' => {
            m(pb, 0.06, xh);
            l(pb, w * 0.48, base);
            m(pb, w - 0.06, xh);
            l(pb, w * 0.36, desc);
        }
        'z' => {
            m(pb, 0.08, xh);
            l(pb, w - 0.08, xh);
            l(pb, 0.08, base);
            l(pb, w - 0.08, base);
        }
        // Digits
        '0' => {
            append_oval(pb, ox + w * 0.5 * s, oy + 0.46 * s, w * 0.40 * s, 0.38 * s);
        }
        '1' => {
            m(pb, w * 0.22, 0.22);
            l(pb, w * 0.54, cap);
            l(pb, w * 0.54, base);
            m(pb, 0.16, base);
            l(pb, w * 0.88, base);
        }
        '2' => {
            m(pb, 0.08, 0.24);
            q(pb, 0.12, cap, w * 0.50, cap);
            q(pb, w * 0.92, cap, w * 0.92, 0.28);
            q(pb, w * 0.92, 0.44, 0.08, base);
            l(pb, w * 0.94, base);
        }
        '3' => {
            m(pb, 0.10, 0.20);
            q(pb, 0.20, cap, w * 0.50, cap);
            q(pb, w * 0.92, cap, w * 0.92, 0.27);
            q(pb, w * 0.92, 0.45, w * 0.46, 0.45);
            q(pb, w * 0.94, 0.45, w * 0.94, 0.66);
            q(pb, w * 0.94, base, w * 0.50, base);
            q(pb, 0.16, base, 0.08, 0.72);
        }
        '4' => {
            m(pb, w * 0.72, base);
            l(pb, w * 0.72, cap);
            l(pb, 0.06, 0.62);
            l(pb, w * 0.94, 0.62);
        }
        '5' => {
            m(pb, w * 0.88, cap);
            l(pb, 0.12, cap);
            l(pb, 0.10, 0.44);
            q(pb, w * 0.30, 0.36, w * 0.54, 0.36);
            q(pb, w * 0.94, 0.36, w * 0.94, 0.61);
            q(pb, w * 0.94, base, w * 0.50, base);
            q(pb, 0.16, base, 0.08, 0.74);
        }
        '6' => {
            m(pb, w * 0.84, 0.18);
            q(pb, w * 0.68, cap, w * 0.48, cap);
            q(pb, 0.08, cap, 0.08, 0.54);
            q(pb, 0.08, base, w * 0.50, base);
            q(pb, w * 0.94, base, w * 0.94, 0.61);
            q(pb, w * 0.94, 0.40, w * 0.50, 0.40);
            q(pb, 0.14, 0.40, 0.08, 0.56);
        }
        '7' => {
            m(pb, 0.08, cap);
            l(pb, w * 0.92, cap);
            l(pb, w * 0.36, base);
        }
        '8' => {
            append_oval(pb, ox + w * 0.5 * s, oy + 0.26 * s, w * 0.36 * s, 0.18 * s);
            append_oval(pb, ox + w * 0.5 * s, oy + 0.64 * s, w * 0.42 * s, 0.20 * s);
        }
        '9' => {
            append_oval(pb, ox + w * 0.5 * s, oy + 0.31 * s, w * 0.40 * s, 0.22 * s);
            m(pb, w * 0.90, 0.31);
            l(pb, w * 0.90, 0.56);
            q(pb, w * 0.90, base, w * 0.44, base);
            q(pb, 0.20, base, 0.12, 0.74);
        }
        // Punctuation
        '?' => {
            m(pb, 0.10, 0.24);
            q(pb, 0.14, cap, w * 0.50, cap);
            q(pb, w * 0.92, cap, w * 0.92, 0.27);
            q(pb, w * 0.92, 0.43, w * 0.52, 0.48);
            l(pb, w * 0.52, 0.62);
            dot(dots, w * 0.52, base);
        }
        '!' => {
            m(pb, w * 0.5, cap);
            l(pb, w * 0.5, 0.60);
            dot(dots, w * 0.5, base);
        }
        '.' => {
            dot(dots, w * 0.5, base);
        }
        ',' => {
            m(pb, w * 0.56, 0.80);
            q(pb, w * 0.56, 0.94, w * 0.30, 0.99);
        }
        ':' => {
            dot(dots, w * 0.5, 0.42);
            dot(dots, w * 0.5, base);
        }
        ';' => {
            dot(dots, w * 0.5, 0.42);
            m(pb, w * 0.54, 0.80);
            q(pb, w * 0.54, 0.94, w * 0.30, 0.99);
        }
        '-' | '–' | '—' => {
            m(pb, 0.08, 0.54);
            l(pb, w - 0.08, 0.54);
        }
        '_' => {
            m(pb, 0.04, 0.92);
            l(pb, w - 0.04, 0.92);
        }
        '/' => {
            m(pb, w * 0.84, cap);
            l(pb, 0.16, base);
        }
        '\\' => {
            m(pb, 0.16, cap);
            l(pb, w * 0.84, base);
        }
        '\'' | '‘' | '’' => {
            m(pb, w * 0.5, cap);
            l(pb, w * 0.42, 0.28);
        }
        '"' | '“' | '”' => {
            m(pb, w * 0.32, cap);
            l(pb, w * 0.28, 0.28);
            m(pb, w * 0.70, cap);
            l(pb, w * 0.66, 0.28);
        }
        '(' => {
            m(pb, w * 0.78, cap);
            q(pb, 0.16, 0.46, w * 0.78, 0.90);
        }
        ')' => {
            m(pb, w * 0.22, cap);
            q(pb, w * 0.84, 0.46, w * 0.22, 0.90);
        }
        '[' => {
            m(pb, w * 0.78, cap);
            l(pb, w * 0.28, cap);
            l(pb, w * 0.28, 0.90);
            l(pb, w * 0.78, 0.90);
        }
        ']' => {
            m(pb, w * 0.22, cap);
            l(pb, w * 0.72, cap);
            l(pb, w * 0.72, 0.90);
            l(pb, w * 0.22, 0.90);
        }
        '+' => {
            m(pb, w * 0.5, 0.28);
            l(pb, w * 0.5, 0.74);
            m(pb, 0.10, 0.51);
            l(pb, w - 0.10, 0.51);
        }
        '=' => {
            m(pb, 0.08, 0.42);
            l(pb, w - 0.08, 0.42);
            m(pb, 0.08, 0.62);
            l(pb, w - 0.08, 0.62);
        }
        '#' => {
            m(pb, w * 0.34, 0.14);
            l(pb, w * 0.24, base);
            m(pb, w * 0.76, 0.14);
            l(pb, w * 0.66, base);
            m(pb, 0.08, 0.38);
            l(pb, w * 0.92, 0.38);
            m(pb, 0.06, 0.62);
            l(pb, w * 0.90, 0.62);
        }
        '·' | '•' => {
            dot(dots, w * 0.5, 0.52);
        }
        '…' => {
            dot(dots, 0.14, base);
            dot(dots, w * 0.5, base);
            dot(dots, w - 0.14, base);
        }
        '>' => {
            m(pb, 0.12, 0.26);
            l(pb, w - 0.12, 0.52);
            l(pb, 0.12, 0.78);
        }
        '<' => {
            m(pb, w - 0.12, 0.26);
            l(pb, 0.12, 0.52);
            l(pb, w - 0.12, 0.78);
        }
        '|' => {
            m(pb, w * 0.5, cap);
            l(pb, w * 0.5, 0.92);
        }
        _ => {
            // Clean fallback box for uncommon characters
            m(pb, 0.12, 0.20);
            l(pb, w - 0.12, 0.20);
            l(pb, w - 0.12, base);
            l(pb, 0.12, base);
            l(pb, 0.12, 0.20);
        }
    }
}

fn append_oval(pb: &mut PathBuilder, cx: f32, cy: f32, rx: f32, ry: f32) {
    let kx = rx * 0.552_284_8;
    let ky = ry * 0.552_284_8;
    pb.move_to(cx, cy - ry);
    pb.cubic_to(cx + kx, cy - ry, cx + rx, cy - ky, cx + rx, cy);
    pb.cubic_to(cx + rx, cy + ky, cx + kx, cy + ry, cx, cy + ry);
    pb.cubic_to(cx - kx, cy + ry, cx - rx, cy + ky, cx - rx, cy);
    pb.cubic_to(cx - rx, cy - ky, cx - kx, cy - ry, cx, cy - ry);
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
    fn arrow_control_always_arcs_upward_and_respects_straight_flag() {
        assert_eq!(arrow_control((100.0, 200.0), (400.0, 200.0), true), None);
        assert_eq!(arrow_control((100.0, 200.0), (100.0, 200.0), false), None);

        // Left-to-right horizontal arrow lifts upward (-Y)
        let c1 = arrow_control((100.0, 200.0), (400.0, 200.0), false).unwrap();
        assert!((c1.0 - 250.0).abs() < 1e-3);
        assert!(c1.1 < 200.0, "expected control y < 200, got {}", c1.1);

        // Right-to-left horizontal arrow ALSO lifts upward (-Y)
        let c2 = arrow_control((400.0, 200.0), (100.0, 200.0), false).unwrap();
        assert!((c2.0 - 250.0).abs() < 1e-3);
        assert!(c2.1 < 200.0, "expected control y < 200, got {}", c2.1);
    }

    #[test]
    fn progressive_arrow_draws_increasing_non_empty_pixels_and_callout_pill() {
        let ann = OverlayAnnotation::strike_arrow("a1", 120.0, 120.0, 380.0, 220.0)
            .with_label("You mean this?");
        let timed = TimedAnnotation::with_default_duration(ann, 10.0);

        let mut early = Pixmap::new(640, 360).unwrap();
        render_timed_annotation(&mut early, &timed, (0, 0), 10.08);
        let early_lit = lit_pixels(&early);
        assert!(
            early_lit > 20,
            "early arrow should render pixels: {early_lit}"
        );

        let mut full = Pixmap::new(640, 360).unwrap();
        render_timed_annotation(&mut full, &timed, (0, 0), 10.45);
        let full_lit = lit_pixels(&full);
        assert!(
            full_lit > early_lit,
            "completed arrow+pill ({full_lit}) should have more pixels than early ({early_lit})"
        );

        // After full 14.0s duration, expired arrow renders zero pixels.
        let mut expired = Pixmap::new(640, 360).unwrap();
        render_timed_annotation(&mut expired, &timed, (0, 0), 24.1);
        assert_eq!(lit_pixels(&expired), 0);
        assert!(timed.is_expired(24.1));
    }

    #[test]
    fn progressive_circle_and_ellipse_render_cleanly() {
        let circle = TimedAnnotation::with_default_duration(
            OverlayAnnotation::strike_circle("c1", 200.0, 180.0, 48.0).with_label("Target"),
            0.0,
        );
        let ellipse = TimedAnnotation::with_default_duration(
            OverlayAnnotation::strike_ellipse("e1", 420.0, 180.0, 64.0, 34.0),
            0.0,
        );
        let mut pix = Pixmap::new(640, 360).unwrap();
        render_timed_annotations(&mut pix, &[circle, ellipse], (0, 0), 0.5);
        assert!(lit_pixels(&pix) > 400);
    }

    #[test]
    fn callout_pill_clamps_within_screen_bounds_near_edges() {
        // Box near right and bottom edges must clamp its pill inside [8, frame - 8].
        let shape = OverlayShape::Box {
            x: 600.0,
            y: 330.0,
            width: 36.0,
            height: 24.0,
        };
        let (x, y, w, h) = compute_callout_rect(&shape, "You mean this?", (0, 0), 640.0, 360.0);
        assert!(x >= 8.0, "x={x}");
        assert!(y >= 8.0, "y={y}");
        assert!(x + w <= 632.0 + 0.01, "right edge {} > 632", x + w);
        assert!(y + h <= 352.0 + 0.01, "bottom edge {} > 352", y + h);

        // Arrow near top-left edge also stays strictly on screen.
        let arrow = OverlayShape::Arrow {
            from_x: 6.0,
            from_y: 4.0,
            to_x: 120.0,
            to_y: 80.0,
        };
        let (ax, ay, aw, ah) = compute_callout_rect(&arrow, "You mean this?", (0, 0), 640.0, 360.0);
        assert!(ax >= 8.0 && ay >= 8.0 && ax + aw <= 632.0 + 0.01 && ay + ah <= 352.0 + 0.01);
    }
}
