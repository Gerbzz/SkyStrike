//! Win32 per-monitor `tiny-skia` layered HUD overlay (`UpdateLayeredWindowIndirect`) with
//! dirty vertical-band rasterization, `WDA_EXCLUDEFROMCAPTURE` self-exclusion readback,
//! clickable Stop / Confirm floating pill (`WM_NCHITTEST` `HTCLIENT` vs `HTTRANSPARENT`), and
//! `show numbers` UIA badge rendering.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use parking_lot::Mutex;
use skystrike_core::numbers::NumberBadge;
use tiny_skia::{FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Rect, Stroke, Transform};

/// Visual shape rendered onto the layered ink overlay.
#[derive(Debug, Clone, PartialEq)]
pub enum OverlayShape {
    Box {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
    },
    Circle {
        cx: f32,
        cy: f32,
        radius: f32,
    },
    Arrow {
        from_x: f32,
        from_y: f32,
        to_x: f32,
        to_y: f32,
    },
    Step {
        x: f32,
        y: f32,
        label: String,
    },
}

/// Overlay vector annotation with RGBA8 color and stroke thickness.
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayAnnotation {
    pub id: String,
    pub shape: OverlayShape,
    pub color: [u8; 4],
    pub stroke_width: f32,
    pub label: Option<String>,
}

impl OverlayAnnotation {
    /// Creates an annotation using PWDS Strike Orange (`#f97316`).
    pub fn strike_box(id: impl Into<String>, x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            id: id.into(),
            shape: OverlayShape::Box {
                x,
                y,
                width,
                height,
            },
            color: [0xf9, 0x73, 0x16, 0xe8],
            stroke_width: 2.5,
            label: None,
        }
    }

    pub fn strike_arrow(
        id: impl Into<String>,
        from_x: f32,
        from_y: f32,
        to_x: f32,
        to_y: f32,
    ) -> Self {
        Self {
            id: id.into(),
            shape: OverlayShape::Arrow {
                from_x,
                from_y,
                to_x,
                to_y,
            },
            color: [0xf9, 0x73, 0x16, 0xf2],
            stroke_width: 3.0,
            label: None,
        }
    }

    pub fn strike_circle(id: impl Into<String>, cx: f32, cy: f32, radius: f32) -> Self {
        Self {
            id: id.into(),
            shape: OverlayShape::Circle { cx, cy, radius },
            color: [0xf9, 0x73, 0x16, 0xf2],
            stroke_width: 2.5,
            label: None,
        }
    }
}

/// User interaction emitted by clickable overlay controls (`WM_LBUTTONDOWN` inside `HTCLIENT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayAction {
    None,
    StopClicked,
    ConfirmClicked,
    BadgeClicked(usize),
}

/// Axis-aligned rectangle in overlay-local coordinates for hit-testing clickable regions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HitRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl HitRect {
    pub fn contains(self, x: i32, y: i32) -> bool {
        x >= self.left && x < self.right && y >= self.top && y < self.bottom
    }
}

/// Layout geometry for the floating Stop / Confirm HUD pill near the top center of an output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PillLayout {
    pub container: HitRect,
    pub stop_button: HitRect,
    pub confirm_button: Option<HitRect>,
}

impl PillLayout {
    pub fn compute(frame_width: u32, show_confirm: bool) -> Option<Self> {
        if frame_width < 220 {
            return None;
        }
        let total_w = if show_confirm { 236 } else { 132 };
        let left = (frame_width as i32 - total_w) / 2;
        let top = 14;
        let height = 34;
        let container = HitRect {
            left,
            top,
            right: left + total_w,
            bottom: top + height,
        };
        let stop_button = HitRect {
            left: left + 6,
            top: top + 4,
            right: left + 124,
            bottom: top + height - 4,
        };
        let confirm_button = if show_confirm {
            Some(HitRect {
                left: left + 130,
                top: top + 4,
                right: left + total_w - 6,
                bottom: top + height - 4,
            })
        } else {
            None
        };
        Some(Self {
            container,
            stop_button,
            confirm_button,
        })
    }

    pub fn hit_test(self, x: i32, y: i32) -> OverlayAction {
        if self.stop_button.contains(x, y) {
            return OverlayAction::StopClicked;
        }
        if let Some(confirm) = self.confirm_button
            && confirm.contains(x, y)
        {
            return OverlayAction::ConfirmClicked;
        }
        OverlayAction::None
    }
}

/// Hit-tests clickable regions (`WM_NCHITTEST` `HTCLIENT` vs `HTTRANSPARENT`).
pub fn hit_test_overlay(
    frame_width: u32,
    show_pill: bool,
    show_confirm: bool,
    badges: &[NumberBadge],
    x: i32,
    y: i32,
) -> OverlayAction {
    if show_pill && let Some(pill) = PillLayout::compute(frame_width, show_confirm) {
        let action = pill.hit_test(x, y);
        if action != OverlayAction::None {
            return action;
        }
    }
    for badge in badges {
        let [bx, by, bw, bh] = badge_rect(badge);
        let rect = HitRect {
            left: bx,
            top: by,
            right: bx + bw,
            bottom: by + bh,
        };
        if rect.contains(x, y) {
            return OverlayAction::BadgeClicked(badge.index);
        }
    }
    OverlayAction::None
}

fn badge_rect(badge: &NumberBadge) -> [i32; 4] {
    let label = badge.index.to_string();
    let width = (label.len() as i32 * 8 + 10).max(24);
    let height = 20;
    let x = (badge.badge_x - width / 2).max(2);
    let y = (badge.badge_y - height / 2).max(2);
    [x, y, width, height]
}

/// Dirty row range determined between previous and current overlay pixmap frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirtyBand {
    Identical,
    Rows { top: u32, bottom: u32 },
    Full,
}

/// Computes the smallest contiguous vertical row band `[top, bottom)` differing between `prev`
/// and `next` RGBA frames (both `width * height * 4` bytes).
pub fn compute_dirty_band(prev: Option<&[u8]>, next: &[u8], width: u32, height: u32) -> DirtyBand {
    let expected = width as usize * height as usize * 4;
    if expected == 0 || next.len() != expected {
        return DirtyBand::Identical;
    }
    let Some(prev_bytes) = prev else {
        return DirtyBand::Full;
    };
    if prev_bytes.len() != expected {
        return DirtyBand::Full;
    }
    if prev_bytes == next {
        return DirtyBand::Identical;
    }

    let stride = width as usize * 4;
    let mut top = height;
    let mut bottom = 0u32;
    for row in 0..height {
        let start = row as usize * stride;
        let end = start + stride;
        if prev_bytes[start..end] != next[start..end] {
            if row < top {
                top = row;
            }
            bottom = row + 1;
        }
    }
    if top >= bottom {
        DirtyBand::Identical
    } else if top == 0 && bottom == height {
        DirtyBand::Full
    } else {
        DirtyBand::Rows { top, bottom }
    }
}

/// Converts premultiplied RGBA bytes (`tiny-skia`) into top-down Win32 premultiplied BGRA DIB
/// bytes over rows `[top_row..bottom_row)`.
pub fn rgba_to_bgra_band(
    rgba: &[u8],
    bgra_out: &mut [u8],
    width: u32,
    top_row: u32,
    bottom_row: u32,
) {
    let stride = width as usize * 4;
    let start_row = top_row as usize;
    let end_row = bottom_row as usize;
    for row in start_row..end_row {
        let row_off = row * stride;
        if row_off + stride > rgba.len() || row_off + stride > bgra_out.len() {
            break;
        }
        let src = &rgba[row_off..row_off + stride];
        let dst = &mut bgra_out[row_off..row_off + stride];
        for (s, d) in src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<4>().0.iter_mut())
        {
            d[0] = s[2];
            d[1] = s[1];
            d[2] = s[0];
            d[3] = s[3];
        }
    }
}

/// Renders all overlay shapes, optional `show numbers` badges, and the floating Stop/Confirm
/// pill into a fresh premultiplied RGBA `tiny_skia::Pixmap`.
pub fn render_annotations_pixmap(
    width: u32,
    height: u32,
    annotations: &[OverlayAnnotation],
    badges: &[NumberBadge],
    show_pill: bool,
    show_confirm: bool,
    active_status: &str,
) -> Option<Pixmap> {
    if width == 0 || height == 0 {
        return None;
    }
    let mut pixmap = Pixmap::new(width, height)?;

    for ann in annotations {
        draw_annotation(&mut pixmap, ann);
    }

    for badge in badges {
        draw_number_badge(&mut pixmap, badge);
    }

    if show_pill && let Some(pill) = PillLayout::compute(width, show_confirm) {
        draw_control_pill(&mut pixmap, pill, active_status);
    }

    Some(pixmap)
}

fn paint_rgba(color: [u8; 4]) -> Paint<'static> {
    let mut paint = Paint::default();
    paint.set_color_rgba8(color[0], color[1], color[2], color[3]);
    paint.anti_alias = true;
    paint
}

fn rounded_rect_path(
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    radius: f32,
) -> Option<tiny_skia::Path> {
    if width <= 0.5 || height <= 0.5 {
        return None;
    }
    let r = radius.clamp(0.0, (width * 0.5).min(height * 0.5));
    if r <= 0.25 {
        return Rect::from_xywh(x, y, width, height).map(PathBuilder::from_rect);
    }
    let k = 0.552_284_8 * r;
    let right = x + width;
    let bottom = y + height;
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

fn draw_annotation(pixmap: &mut Pixmap, ann: &OverlayAnnotation) {
    let stroke = Stroke {
        width: ann.stroke_width.max(1.5),
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Default::default()
    };
    let halo_stroke = Stroke {
        width: ann.stroke_width.max(1.5) + 2.5,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Default::default()
    };
    let halo_paint = paint_rgba([0x0b, 0x0d, 0x11, 0xb8]);
    let edge_paint = paint_rgba(ann.color);
    let fill_color = [
        ann.color[0],
        ann.color[1],
        ann.color[2],
        (ann.color[3] / 12).max(14),
    ];
    let fill_paint = paint_rgba(fill_color);

    match &ann.shape {
        OverlayShape::Box {
            x,
            y,
            width,
            height,
        } => {
            if *width <= 1.0 || *height <= 1.0 {
                return;
            }
            if let Some(fill_path) = rounded_rect_path(*x, *y, *width, *height, 8.0) {
                pixmap.fill_path(
                    &fill_path,
                    &fill_paint,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
            }
            if *width >= 32.0 && *height >= 24.0 {
                let leg = 14.0_f32.min(*width * 0.3).min(*height * 0.35);
                let mut pb = PathBuilder::new();
                let r = *x + *width;
                let b = *y + *height;
                // Top-left bracket
                pb.move_to(*x, *y + leg);
                pb.line_to(*x, *y);
                pb.line_to(*x + leg, *y);
                // Top-right bracket
                pb.move_to(r - leg, *y);
                pb.line_to(r, *y);
                pb.line_to(r, *y + leg);
                // Bottom-right bracket
                pb.move_to(r, b - leg);
                pb.line_to(r, b);
                pb.line_to(r - leg, b);
                // Bottom-left bracket
                pb.move_to(*x + leg, b);
                pb.line_to(*x, b);
                pb.line_to(*x, b - leg);
                if let Some(brackets) = pb.finish() {
                    pixmap.stroke_path(
                        &brackets,
                        &halo_paint,
                        &halo_stroke,
                        Transform::identity(),
                        None,
                    );
                    pixmap.stroke_path(
                        &brackets,
                        &edge_paint,
                        &stroke,
                        Transform::identity(),
                        None,
                    );
                }
            } else if let Some(path) = rounded_rect_path(*x, *y, *width, *height, 6.0) {
                pixmap.stroke_path(
                    &path,
                    &halo_paint,
                    &halo_stroke,
                    Transform::identity(),
                    None,
                );
                pixmap.stroke_path(&path, &edge_paint, &stroke, Transform::identity(), None);
            }
        }
        OverlayShape::Circle { cx, cy, radius } => {
            if *radius <= 1.0 {
                return;
            }
            if let Some(path) = PathBuilder::from_circle(*cx, *cy, *radius) {
                pixmap.fill_path(
                    &path,
                    &fill_paint,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
                pixmap.stroke_path(
                    &path,
                    &halo_paint,
                    &halo_stroke,
                    Transform::identity(),
                    None,
                );
                pixmap.stroke_path(&path, &edge_paint, &stroke, Transform::identity(), None);
            }
            if let Some(dot) = PathBuilder::from_circle(*cx, *cy, 3.0) {
                pixmap.fill_path(
                    &dot,
                    &edge_paint,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
            }
        }
        OverlayShape::Arrow {
            from_x,
            from_y,
            to_x,
            to_y,
        } => {
            let mut pb = PathBuilder::new();
            pb.move_to(*from_x, *from_y);
            pb.line_to(*to_x, *to_y);
            if let Some(shaft) = pb.finish() {
                pixmap.stroke_path(
                    &shaft,
                    &halo_paint,
                    &halo_stroke,
                    Transform::identity(),
                    None,
                );
                pixmap.stroke_path(&shaft, &edge_paint, &stroke, Transform::identity(), None);
            }

            let dx = to_x - from_x;
            let dy = to_y - from_y;
            let len = (dx * dx + dy * dy).sqrt();
            if len > 2.0 {
                let ux = dx / len;
                let uy = dy / len;
                let px = -uy;
                let py = ux;
                let head_len = 13.0;
                let head_half = 6.0;
                let bx = to_x - ux * head_len;
                let by = to_y - uy * head_len;
                let mut head = PathBuilder::new();
                head.move_to(*to_x, *to_y);
                head.line_to(bx + px * head_half, by + py * head_half);
                head.line_to(bx - px * head_half, by - py * head_half);
                head.close();
                if let Some(tri) = head.finish() {
                    pixmap.fill_path(
                        &tri,
                        &edge_paint,
                        FillRule::Winding,
                        Transform::identity(),
                        None,
                    );
                }
            }
        }
        OverlayShape::Step { x, y, label } => {
            if let Some(circle) = PathBuilder::from_circle(*x, *y, 12.0) {
                pixmap.fill_path(
                    &circle,
                    &edge_paint,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
            }
            draw_bitmap_text(
                pixmap,
                label,
                (*x as i32) - (label.len() as i32 * 3),
                (*y as i32) - 4,
                [0x0b, 0x0d, 0x11, 0xff],
            );
        }
    }
}

fn draw_number_badge(pixmap: &mut Pixmap, badge: &NumberBadge) {
    let [x, y, w, h] = badge_rect(badge);
    let Some(path) = rounded_rect_path(x as f32, y as f32, w as f32, h as f32, 6.0) else {
        return;
    };
    let bg = paint_rgba([0x11, 0x13, 0x18, 0xf2]);
    let border = paint_rgba([0xf9, 0x73, 0x16, 0xff]);
    pixmap.fill_path(&path, &bg, FillRule::Winding, Transform::identity(), None);
    let stroke = Stroke {
        width: 1.5,
        ..Default::default()
    };
    pixmap.stroke_path(&path, &border, &stroke, Transform::identity(), None);
    draw_bitmap_text(
        pixmap,
        &badge.index.to_string(),
        x + 6,
        y + 6,
        [0xf5, 0xf7, 0xfa, 0xff],
    );
}

fn draw_control_pill(pixmap: &mut Pixmap, pill: PillLayout, _status: &str) {
    let container_w = (pill.container.right - pill.container.left) as f32;
    let container_h = (pill.container.bottom - pill.container.top) as f32;
    if let Some(bg_path) = rounded_rect_path(
        pill.container.left as f32,
        pill.container.top as f32,
        container_w,
        container_h,
        container_h * 0.5,
    ) {
        let shell_paint = paint_rgba([0x18, 0x1b, 0x22, 0xf2]);
        let border_paint = paint_rgba([0x33, 0x3b, 0x4c, 0xff]);
        pixmap.fill_path(
            &bg_path,
            &shell_paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
        let stroke = Stroke {
            width: 1.2,
            ..Default::default()
        };
        pixmap.stroke_path(
            &bg_path,
            &border_paint,
            &stroke,
            Transform::identity(),
            None,
        );
    }

    let stop_h = (pill.stop_button.bottom - pill.stop_button.top) as f32;
    if let Some(stop_path) = rounded_rect_path(
        pill.stop_button.left as f32,
        pill.stop_button.top as f32,
        (pill.stop_button.right - pill.stop_button.left) as f32,
        stop_h,
        stop_h * 0.5,
    ) {
        let stop_paint = paint_rgba([0xdc, 0x26, 0x26, 0xf5]);
        pixmap.fill_path(
            &stop_path,
            &stop_paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
        draw_bitmap_text(
            pixmap,
            "STOP ESCx2",
            pill.stop_button.left + 12,
            pill.stop_button.top + 9,
            [0xff, 0xff, 0xff, 0xff],
        );
    }

    if let Some(confirm) = pill.confirm_button {
        let c_h = (confirm.bottom - confirm.top) as f32;
        if let Some(c_path) = rounded_rect_path(
            confirm.left as f32,
            confirm.top as f32,
            (confirm.right - confirm.left) as f32,
            c_h,
            c_h * 0.5,
        ) {
            let c_paint = paint_rgba([0xf9, 0x73, 0x16, 0xf8]);
            pixmap.fill_path(
                &c_path,
                &c_paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
            draw_bitmap_text(
                pixmap,
                "CONFIRM F8",
                confirm.left + 10,
                confirm.top + 9,
                [0x0b, 0x0d, 0x11, 0xff],
            );
        }
    }
}

/// Compact 5x7 crisp bitmap font renderer for overlay badges and pill labels without runtime
/// font loading dependencies.
fn glyph_rows(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
        '1' => [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
        '2' => [0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f],
        '3' => [0x1f, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0e],
        '4' => [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02],
        '5' => [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e],
        '6' => [0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e],
        '7' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e],
        '9' => [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c],
        'C' => [0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e],
        'E' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f],
        'F' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10],
        'I' => [0x0e, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e],
        'M' => [0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'P' => [0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10],
        'R' => [0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11],
        'S' => [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e],
        'T' => [0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'X' => [0x11, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x11],
        ' ' => [0; 7],
        _ => [0x0e, 0x11, 0x02, 0x04, 0x04, 0x00, 0x04],
    }
}

fn draw_bitmap_text(pixmap: &mut Pixmap, text: &str, x: i32, y: i32, color: [u8; 4]) {
    let paint = paint_rgba(color);
    let mut cursor_x = x;
    for ch in text.chars() {
        let rows = glyph_rows(ch);
        for (ry, bits) in rows.iter().enumerate() {
            for col in 0..5 {
                if (bits >> (4 - col)) & 1 == 1
                    && let Some(rect) =
                        Rect::from_xywh((cursor_x + col) as f32, (y + ry as i32) as f32, 1.0, 1.0)
                {
                    pixmap.fill_rect(rect, &paint, Transform::identity(), None);
                }
            }
        }
        cursor_x += 7;
    }
}

/// Shared overlay scene state replicated to the native Win32 layered window thread.
#[derive(Debug, Clone)]
pub struct OverlaySceneState {
    pub width: u32,
    pub height: u32,
    pub annotations: Vec<OverlayAnnotation>,
    pub badges: Vec<NumberBadge>,
    pub show_pill: bool,
    pub show_confirm: bool,
    pub status_label: String,
    pub capture_excluded: bool,
}

impl Default for OverlaySceneState {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            annotations: Vec::new(),
            badges: Vec::new(),
            show_pill: false,
            show_confirm: false,
            status_label: String::from("READY"),
            capture_excluded: false,
        }
    }
}

/// Handle to a running or headless SkyStrike per-monitor click-through layered overlay session.
pub struct OverlaySession {
    state: Arc<Mutex<OverlaySceneState>>,
    actions: Arc<Mutex<Vec<OverlayAction>>>,
    shutdown: Arc<AtomicBool>,
    #[cfg(windows)]
    worker_done: Arc<AtomicBool>,
    #[cfg(windows)]
    redraw_hwnd: Arc<Mutex<Option<isize>>>,
    #[cfg(windows)]
    thread: Option<std::thread::JoinHandle<()>>,
}

impl OverlaySession {
    /// Starts an overlay session. If `spawn_native_window` is true on Windows, creates a real
    /// click-through `WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE`
    /// window backed by `UpdateLayeredWindowIndirect` and verified `WDA_EXCLUDEFROMCAPTURE`.
    pub fn start(width: u32, height: u32, spawn_native_window: bool) -> Self {
        let state = Arc::new(Mutex::new(OverlaySceneState {
            width: width.max(1),
            height: height.max(1),
            ..Default::default()
        }));
        let actions = Arc::new(Mutex::new(Vec::new()));
        let shutdown = Arc::new(AtomicBool::new(false));

        #[cfg(windows)]
        {
            let redraw_hwnd = Arc::new(Mutex::new(None));
            let worker_done = Arc::new(AtomicBool::new(!spawn_native_window));
            let thread = if spawn_native_window {
                let s = Arc::clone(&state);
                let a = Arc::clone(&actions);
                let stop = Arc::clone(&shutdown);
                let h = Arc::clone(&redraw_hwnd);
                let done = Arc::clone(&worker_done);
                Some(std::thread::spawn(move || {
                    win_layered::run_layered_overlay_thread(s, a, stop, h);
                    done.store(true, Ordering::Release);
                }))
            } else {
                None
            };
            Self {
                state,
                actions,
                shutdown,
                worker_done,
                redraw_hwnd,
                thread,
            }
        }

        #[cfg(not(windows))]
        {
            let _ = spawn_native_window;
            Self {
                state,
                actions,
                shutdown,
            }
        }
    }

    /// Update all visible layers together, without rasterizing an unchanged desktop.
    pub fn sync_scene(
        &self,
        annotations: &[OverlayAnnotation],
        badges: &[NumberBadge],
        show_pill: bool,
        show_confirm: bool,
    ) {
        let mut state = self.state.lock();
        if state.annotations == annotations
            && state.badges == badges
            && state.show_pill == show_pill
            && state.show_confirm == show_confirm
        {
            return;
        }
        state.annotations = annotations.to_vec();
        state.badges = badges.to_vec();
        state.show_confirm = show_confirm;
        state.show_pill = show_pill;
        drop(state);
        self.notify_redraw();
    }

    pub fn set_annotations(&self, annotations: Vec<OverlayAnnotation>) {
        self.state.lock().annotations = annotations;
        self.notify_redraw();
    }

    pub fn set_badges(&self, badges: Vec<NumberBadge>) {
        self.state.lock().badges = badges;
        self.notify_redraw();
    }

    pub fn set_confirm_visible(&self, visible: bool) {
        self.state.lock().show_confirm = visible;
        self.notify_redraw();
    }

    pub fn drain_actions(&self) -> Vec<OverlayAction> {
        let mut guard = self.actions.lock();
        std::mem::take(&mut *guard)
    }

    pub fn is_capture_excluded(&self) -> bool {
        self.state.lock().capture_excluded
    }

    /// Renders a local snapshot pixmap for previewing or offline verification.
    pub fn render_snapshot(&self) -> Option<Pixmap> {
        let st = self.state.lock();
        render_annotations_pixmap(
            st.width,
            st.height,
            &st.annotations,
            &st.badges,
            st.show_pill,
            st.show_confirm,
            &st.status_label,
        )
    }

    fn notify_redraw(&self) {
        #[cfg(windows)]
        if let Some(raw_hwnd) = *self.redraw_hwnd.lock() {
            use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
            use windows::Win32::UI::WindowsAndMessaging::PostMessageW;
            unsafe {
                let _ = PostMessageW(
                    Some(HWND(raw_hwnd as *mut core::ffi::c_void)),
                    win_layered::WM_SKY_REDRAW,
                    WPARAM(0),
                    LPARAM(0),
                );
            }
        }
    }
}

impl Drop for OverlaySession {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        #[cfg(windows)]
        {
            use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
            use windows::Win32::UI::WindowsAndMessaging::{PostMessageW, WM_CLOSE};

            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(250);
            while !self.worker_done.load(Ordering::Acquire) && std::time::Instant::now() < deadline
            {
                if let Some(raw_hwnd) = *self.redraw_hwnd.lock() {
                    unsafe {
                        let _ = PostMessageW(
                            Some(HWND(raw_hwnd as *mut core::ffi::c_void)),
                            WM_CLOSE,
                            WPARAM(0),
                            LPARAM(0),
                        );
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            if self.worker_done.load(Ordering::Acquire)
                && let Some(handle) = self.thread.take()
            {
                let _ = handle.join();
            }
        }
    }
}

#[cfg(windows)]
mod win_layered {
    use super::*;
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM};
    use windows::Win32::Graphics::Gdi::{
        AC_SRC_ALPHA, AC_SRC_OVER, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION,
        CreateCompatibleDC, CreateDIBSection, DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC,
        HBITMAP, HDC, HGDIOBJ, ReleaseDC, SelectObject,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GWLP_USERDATA,
        GetMessageW, GetSystemMetrics, GetWindowLongPtrW, HTCLIENT, HTTRANSPARENT, HWND_TOPMOST,
        MSG, PostMessageW, PostQuitMessage, RegisterClassExW, SM_CXVIRTUALSCREEN,
        SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN, SW_SHOWNOACTIVATE,
        SWP_NOACTIVATE, SWP_SHOWWINDOW, SetWindowLongPtrW, SetWindowPos, ShowWindow,
        TranslateMessage, ULW_ALPHA, UPDATELAYEREDWINDOWINFO, UpdateLayeredWindow,
        UpdateLayeredWindowIndirect, WM_APP, WM_CLOSE, WM_DESTROY, WM_DISPLAYCHANGE, WM_DPICHANGED,
        WM_LBUTTONDOWN, WM_NCHITTEST, WNDCLASSEXW, WS_EX_LAYERED, WS_EX_NOACTIVATE,
        WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP,
    };
    use windows::core::PCWSTR;

    pub const WM_SKY_REDRAW: u32 = WM_APP + 11;

    struct HostContext {
        state: Arc<Mutex<OverlaySceneState>>,
        actions: Arc<Mutex<Vec<OverlayAction>>>,
        offset_x: i32,
        offset_y: i32,
    }

    struct DibSurface {
        mem_dc: HDC,
        dib: HBITMAP,
        prev_obj: HGDIOBJ,
        bits: *mut u8,
        byte_len: usize,
        width: u32,
        height: u32,
    }

    impl DibSurface {
        fn new(width: u32, height: u32) -> Result<Self, String> {
            let byte_len = width as usize * height as usize * 4;
            unsafe {
                let screen_dc = GetDC(None);
                let mem_dc = CreateCompatibleDC(Some(screen_dc));
                let _ = ReleaseDC(None, screen_dc);
                if mem_dc.0.is_null() {
                    return Err("CreateCompatibleDC failed".into());
                }
                let bmi = BITMAPINFO {
                    bmiHeader: BITMAPINFOHEADER {
                        biSize: size_of::<BITMAPINFOHEADER>() as u32,
                        biWidth: width as i32,
                        biHeight: -(height as i32),
                        biPlanes: 1,
                        biBitCount: 32,
                        biCompression: BI_RGB.0,
                        ..zeroed()
                    },
                    bmiColors: [zeroed()],
                };
                let mut raw_bits: *mut c_void = std::ptr::null_mut();
                let dib =
                    CreateDIBSection(Some(mem_dc), &bmi, DIB_RGB_COLORS, &mut raw_bits, None, 0)
                        .map_err(|e| {
                            let _ = DeleteDC(mem_dc);
                            format!("CreateDIBSection failed: {e}")
                        })?;
                if raw_bits.is_null() {
                    let _ = DeleteObject(dib.into());
                    let _ = DeleteDC(mem_dc);
                    return Err("CreateDIBSection returned null pixel buffer".into());
                }
                let prev_obj = SelectObject(mem_dc, dib.into());
                let bits = raw_bits.cast::<u8>();
                std::ptr::write_bytes(bits, 0, byte_len);
                Ok(Self {
                    mem_dc,
                    dib,
                    prev_obj,
                    bits,
                    byte_len,
                    width,
                    height,
                })
            }
        }

        fn as_bytes_mut(&mut self) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.bits, self.byte_len) }
        }
    }

    impl Drop for DibSurface {
        fn drop(&mut self) {
            unsafe {
                if !self.mem_dc.0.is_null() {
                    if !self.prev_obj.0.is_null() {
                        let _ = SelectObject(self.mem_dc, self.prev_obj);
                    }
                    let _ = DeleteDC(self.mem_dc);
                }
                if !self.dib.0.is_null() {
                    let _ = DeleteObject(self.dib.into());
                }
            }
        }
    }

    fn signed_lo_word(val: usize) -> i32 {
        ((val & 0xffff) as u16) as i16 as i32
    }

    fn signed_hi_word(val: usize) -> i32 {
        (((val >> 16) & 0xffff) as u16) as i16 as i32
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        let ctx_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const HostContext };
        match msg {
            WM_NCHITTEST => {
                if !ctx_ptr.is_null() {
                    let ctx = unsafe { &*ctx_ptr };
                    let screen_x = signed_lo_word(lparam.0 as usize) - ctx.offset_x;
                    let screen_y = signed_hi_word(lparam.0 as usize) - ctx.offset_y;
                    let st = ctx.state.lock();
                    if hit_test_overlay(
                        st.width,
                        st.show_pill,
                        st.show_confirm,
                        &st.badges,
                        screen_x,
                        screen_y,
                    ) != OverlayAction::None
                    {
                        return LRESULT(HTCLIENT as isize);
                    }
                }
                LRESULT(HTTRANSPARENT as isize)
            }
            WM_LBUTTONDOWN => {
                if !ctx_ptr.is_null() {
                    let ctx = unsafe { &*ctx_ptr };
                    let local_x = signed_lo_word(lparam.0 as usize);
                    let local_y = signed_hi_word(lparam.0 as usize);
                    let action = {
                        let st = ctx.state.lock();
                        hit_test_overlay(
                            st.width,
                            st.show_pill,
                            st.show_confirm,
                            &st.badges,
                            local_x,
                            local_y,
                        )
                    };
                    if action != OverlayAction::None {
                        ctx.actions.lock().push(action);
                        return LRESULT(0);
                    }
                }
                LRESULT(0)
            }
            WM_DISPLAYCHANGE | WM_DPICHANGED => {
                unsafe {
                    let _ = PostMessageW(Some(hwnd), WM_SKY_REDRAW, WPARAM(0), LPARAM(0));
                }
                LRESULT(0)
            }
            WM_CLOSE => {
                unsafe {
                    let _ = DestroyWindow(hwnd);
                }
                LRESULT(0)
            }
            WM_DESTROY => {
                unsafe {
                    PostQuitMessage(0);
                }
                LRESULT(0)
            }
            _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
        }
    }

    pub fn run_layered_overlay_thread(
        state: Arc<Mutex<OverlaySceneState>>,
        actions: Arc<Mutex<Vec<OverlayAction>>>,
        shutdown: Arc<AtomicBool>,
        redraw_hwnd: Arc<Mutex<Option<isize>>>,
    ) {
        let vx = unsafe { GetSystemMetrics(SM_XVIRTUALSCREEN) };
        let vy = unsafe { GetSystemMetrics(SM_YVIRTUALSCREEN) };
        let vw = unsafe { GetSystemMetrics(SM_CXVIRTUALSCREEN) }.max(640) as u32;
        let vh = unsafe { GetSystemMetrics(SM_CYVIRTUALSCREEN) }.max(480) as u32;

        {
            let mut st = state.lock();
            st.width = vw;
            st.height = vh;
        }

        let class_name: Vec<u16> = "SkyStrikeInkOverlayClass\0".encode_utf16().collect();
        let window_name: Vec<u16> = "SkyStrike Overlay\0".encode_utf16().collect();
        let hmodule = match unsafe { GetModuleHandleW(None) } {
            Ok(h) => h,
            Err(_) => return,
        };
        let wc = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(wnd_proc),
            hInstance: HINSTANCE(hmodule.0),
            lpszClassName: PCWSTR(class_name.as_ptr()),
            ..unsafe { zeroed() }
        };
        let _ = unsafe { RegisterClassExW(&wc) };

        let hwnd = match unsafe {
            CreateWindowExW(
                WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                PCWSTR(class_name.as_ptr()),
                PCWSTR(window_name.as_ptr()),
                WS_POPUP,
                vx,
                vy,
                vw as i32,
                vh as i32,
                None,
                None,
                Some(HINSTANCE(hmodule.0)),
                None,
            )
        } {
            Ok(h) => h,
            Err(_) => return,
        };

        let host = Box::new(HostContext {
            state: Arc::clone(&state),
            actions,
            offset_x: vx,
            offset_y: vy,
        });
        let host_ptr = Box::into_raw(host);
        unsafe {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, host_ptr as isize);
            let _ = SetWindowPos(
                hwnd,
                Some(HWND_TOPMOST),
                vx,
                vy,
                vw as i32,
                vh as i32,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            );
            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
        }

        let excluded = skystrike_win::capture::apply_and_verify_capture_exclusion(hwnd.0 as isize);
        state.lock().capture_excluded = excluded;
        *redraw_hwnd.lock() = Some(hwnd.0 as isize);

        let mut dib = match DibSurface::new(vw, vh) {
            Ok(d) => d,
            Err(_) => {
                unsafe {
                    let _ = DestroyWindow(hwnd);
                    drop(Box::from_raw(host_ptr));
                }
                return;
            }
        };
        let mut prev_rgba: Option<Vec<u8>> = None;
        present_scene(hwnd, &state, &mut dib, &mut prev_rgba, vx, vy);

        let mut msg: MSG = unsafe { zeroed() };
        while !shutdown.load(Ordering::Relaxed) {
            let r = unsafe { GetMessageW(&mut msg, None, 0, 0) };
            if r.0 <= 0 {
                break;
            }
            if msg.message == WM_SKY_REDRAW {
                present_scene(hwnd, &state, &mut dib, &mut prev_rgba, vx, vy);
                continue;
            }
            unsafe {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }

        *redraw_hwnd.lock() = None;
        unsafe {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            drop(Box::from_raw(host_ptr));
        }
    }

    fn present_scene(
        hwnd: HWND,
        state: &Arc<Mutex<OverlaySceneState>>,
        dib: &mut DibSurface,
        prev_rgba: &mut Option<Vec<u8>>,
        offset_x: i32,
        offset_y: i32,
    ) {
        let st = state.lock().clone();
        let Some(pixmap) = render_annotations_pixmap(
            dib.width,
            dib.height,
            &st.annotations,
            &st.badges,
            st.show_pill,
            st.show_confirm,
            &st.status_label,
        ) else {
            return;
        };

        let rgba = pixmap.data();
        let band = compute_dirty_band(prev_rgba.as_deref(), rgba, dib.width, dib.height);
        let (top_row, bottom_row, dirty_rect) = match band {
            DirtyBand::Identical => return,
            DirtyBand::Full => (0, dib.height, None),
            DirtyBand::Rows { top, bottom } => (
                top,
                bottom,
                Some(RECT {
                    left: 0,
                    top: top as i32,
                    right: dib.width as i32,
                    bottom: bottom as i32,
                }),
            ),
        };

        let dib_width = dib.width;
        rgba_to_bgra_band(rgba, dib.as_bytes_mut(), dib_width, top_row, bottom_row);
        *prev_rgba = Some(rgba.to_vec());

        let pt_dst = POINT {
            x: offset_x,
            y: offset_y,
        };
        let size = SIZE {
            cx: dib.width as i32,
            cy: dib.height as i32,
        };
        let pt_src = POINT { x: 0, y: 0 };
        let blend = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };

        unsafe {
            if let Some(dirty) = dirty_rect {
                let info = UPDATELAYEREDWINDOWINFO {
                    cbSize: size_of::<UPDATELAYEREDWINDOWINFO>() as u32,
                    hdcDst: HDC::default(),
                    pptDst: &pt_dst,
                    psize: &size,
                    hdcSrc: dib.mem_dc,
                    pptSrc: &pt_src,
                    crKey: windows::Win32::Foundation::COLORREF(0),
                    pblend: &blend,
                    dwFlags: ULW_ALPHA,
                    prcDirty: &dirty,
                };
                if UpdateLayeredWindowIndirect(hwnd, &info).as_bool() {
                    return;
                }
            }
            let _ = UpdateLayeredWindow(
                hwnd,
                None,
                Some(&pt_dst),
                Some(&size),
                Some(dib.mem_dc),
                Some(&pt_src),
                windows::Win32::Foundation::COLORREF(0),
                Some(&blend),
                ULW_ALPHA,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirty_band_skips_identical_and_detects_changed_rows() {
        let mut a = vec![0u8; 40 * 20 * 4];
        let b = a.clone();
        assert_eq!(
            compute_dirty_band(Some(&a), &b, 40, 20),
            DirtyBand::Identical
        );

        // Mutate rows 5..8 only
        a[5 * 40 * 4] = 255;
        a[7 * 40 * 4 + 12] = 128;
        assert_eq!(
            compute_dirty_band(Some(&b), &a, 40, 20),
            DirtyBand::Rows { top: 5, bottom: 8 }
        );
    }

    #[test]
    fn rgba_to_bgra_swaps_red_and_blue_within_band() {
        let rgba = vec![
            10, 20, 30, 255, 40, 50, 60, 200, // row 0
            70, 80, 90, 255, 11, 22, 33, 255, // row 1
        ];
        let mut bgra = vec![0u8; rgba.len()];
        rgba_to_bgra_band(&rgba, &mut bgra, 2, 1, 2);
        assert_eq!(&bgra[..8], &[0; 8]);
        assert_eq!(&bgra[8..12], &[90, 80, 70, 255]);
        assert_eq!(&bgra[12..16], &[33, 22, 11, 255]);
    }

    #[test]
    fn pill_hit_test_is_click_through_outside_and_handles_buttons() {
        let pill = PillLayout::compute(1280, true).unwrap();
        let stop_x = (pill.stop_button.left + pill.stop_button.right) / 2;
        let stop_y = (pill.stop_button.top + pill.stop_button.bottom) / 2;
        assert_eq!(
            hit_test_overlay(1280, true, true, &[], stop_x, stop_y),
            OverlayAction::StopClicked
        );

        let confirm = pill.confirm_button.unwrap();
        let cx = (confirm.left + confirm.right) / 2;
        let cy = (confirm.top + confirm.bottom) / 2;
        assert_eq!(
            hit_test_overlay(1280, true, true, &[], cx, cy),
            OverlayAction::ConfirmClicked
        );

        // Anywhere outside pill or badges is click-through (`None` -> `HTTRANSPARENT`).
        assert_eq!(
            hit_test_overlay(1280, true, true, &[], 50, 500),
            OverlayAction::None
        );
    }

    #[test]
    fn tiny_skia_renders_annotations_and_badges() {
        let annotations = vec![
            OverlayAnnotation::strike_box("b1", 24.0, 40.0, 120.0, 44.0),
            OverlayAnnotation::strike_arrow("a1", 200.0, 200.0, 320.0, 260.0),
            OverlayAnnotation::strike_circle("c1", 400.0, 180.0, 24.0),
        ];
        let badges = vec![NumberBadge {
            index: 1,
            element_id: 1,
            badge_x: 125,
            badge_y: 132,
            target_x: 125,
            target_y: 154,
            label: "Submit".into(),
        }];
        let pixmap = render_annotations_pixmap(640, 360, &annotations, &badges, true, true, "RUN")
            .expect("pixmap");
        let non_zero_pixels = pixmap
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[3] > 0)
            .count();
        assert!(
            non_zero_pixels > 500,
            "rendered pixel count was {non_zero_pixels}"
        );
    }
}
