//! Shared OpenSky `egui` UI builders and System Settings drag-helper panel.
//!
//! Pure-Rust clean-room port of OpenSky's `app/ui.js` (paired with `ui.css` and
//! `tokens.css` corner-radius rules) and `app/helper.js` (paired with `helper.html`
//! and `setup.css`):
//! - [`UiPlatform`] and [`UiRadii`]: macOS rounded shapes vs crisp Windows/Linux corners.
//! - [`UiIcon`] and [`paint_icon`]: all 12 vector icons from `ui.js` on a 24×24 viewBox.
//! - Builders: [`btn`], [`two`], [`round`], [`words`], [`opens`], [`row`], [`toggles`],
//!   [`choices`], [`segments`], [`tip`], [`safe`], [`caps`], and [`paint_status_mark`].
//! - Optimistic async helpers: [`OptimisticToggle`], [`OptimisticChoice`], and
//!   [`move_radio_index`] wrapping arrow-key navigation.
//! - [`clean_ipc_error`]: strips Electron remote-method error prefixes.
//! - [`HelperState`] and [`show_helper_panel`]: draggable/clickable permission helper
//!   tile with fallback reveal instructions and dual readiness pips.
//!
//! Styled exclusively with [`crate::theme::Palette`] tokens (PWDS 2026 Dark & Light).
//! Zero `unsafe`, zero extra dependencies.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use egui::{
    Align, Align2, Color32, CornerRadius, CursorIcon, Id, Key, Layout, Margin, Painter, Pos2, Rect,
    Response, RichText, Sense, Shape, Stroke, StrokeKind, Ui, Vec2, WidgetInfo, WidgetType,
};
use serde::{Deserialize, Serialize};

use crate::theme::{Palette, font_body, font_semibold};

/// Default display name shown inside the permission helper copy.
pub const DEFAULT_HELPER_APP_NAME: &str = "SkyStrike";

/// Logical square size of the draggable icon tile in [`show_helper_panel`] (`74x74`).
pub const HELPER_TILE_SIZE: f32 = 74.0;

/// Logical width of the toggle switch track (`36x21` in `ui.css`).
pub const SWITCH_TRACK_WIDTH: f32 = 36.0;

/// Logical height of the toggle switch track (`36x21` in `ui.css`).
pub const SWITCH_TRACK_HEIGHT: f32 = 21.0;

/// Logical diameter of the toggle switch thumb (`17px` in `ui.css`).
pub const SWITCH_THUMB_SIZE: f32 = 17.0;

/// Logical diameter of the round icon button (`30x30` in `ui.css`).
pub const ROUND_BUTTON_SIZE: f32 = 30.0;

/// Logical horizontal gap between the two buttons in [`two`] (`9px` in `ui.css`).
pub const TWO_BUTTON_GAP: f32 = 9.0;

/// Prefix stripped by [`clean_ipc_error`] (`Error invoking remote method '<name>': Error: `).
const IPC_PREFIX_HEAD: &str = "Error invoking remote method '";
const IPC_PREFIX_TAIL: &str = "': Error: ";

// ============================================================================
// Platform & Corner Radii (ui.js: platformName / setPlatform, tokens.css)
// ============================================================================

/// Target platform controlling corner-radius tokens (only macOS uses rounded pills).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UiPlatform {
    Mac,
    #[default]
    Windows,
    Linux,
}

impl UiPlatform {
    /// Returns the compile-time host platform.
    #[must_use]
    pub const fn current() -> Self {
        if cfg!(target_os = "macos") {
            Self::Mac
        } else if cfg!(target_os = "windows") {
            Self::Windows
        } else {
            Self::Linux
        }
    }

    /// Returns the CSS platform class matching `platformName()` in OpenSky's `ui.js`.
    #[must_use]
    pub const fn css_class(self) -> &'static str {
        match self {
            Self::Mac => "mac",
            Self::Windows => "win",
            Self::Linux => "linux",
        }
    }

    /// Returns `true` for macOS.
    #[must_use]
    pub const fn is_mac(self) -> bool {
        matches!(self, Self::Mac)
    }

    /// Returns `true` when the platform uses crisp `.win` corners (Windows and Linux).
    #[must_use]
    pub const fn uses_win_radii(self) -> bool {
        !matches!(self, Self::Mac)
    }

    /// Returns the corner-radius token set for this platform.
    #[must_use]
    pub const fn radii(self) -> UiRadii {
        UiRadii::for_platform(self)
    }
}

/// Maps Node/Electron `process.platform` strings (`"darwin"`, `"win32"`, etc.) to [`UiPlatform`].
///
/// Exact port of `platformName(platform)` in OpenSky's `app/ui.js`.
#[must_use]
pub fn platform_name(platform: &str) -> UiPlatform {
    match platform {
        "darwin" => UiPlatform::Mac,
        "win32" => UiPlatform::Windows,
        _ => UiPlatform::Linux,
    }
}

/// Platform-aware corner radii matching `tokens.css` (`:root` for macOS, `.win` otherwise).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UiRadii {
    pub window: u8,
    pub sheet: u8,
    pub card: u8,
    pub tile: u8,
    pub control: u8,
    pub small: u8,
    /// Explicit pill radius for non-macOS (`8`), or full capsule (`u8::MAX`) on macOS.
    pub pill: u8,
}

impl UiRadii {
    /// macOS rounded corner tokens (`:root` in `tokens.css`).
    pub const MAC: Self = Self {
        window: 24,
        sheet: 22,
        card: 20,
        tile: 14,
        control: 10,
        small: 6,
        pill: u8::MAX,
    };

    /// Windows/Linux crisp corner tokens (`.win` in `tokens.css`).
    pub const WIN: Self = Self {
        window: 8,
        sheet: 12,
        card: 8,
        tile: 8,
        control: 6,
        small: 4,
        pill: 8,
    };

    /// Selects the token set for `platform`.
    #[must_use]
    pub const fn for_platform(platform: UiPlatform) -> Self {
        if platform.is_mac() {
            Self::MAC
        } else {
            Self::WIN
        }
    }

    /// Computes a [`CornerRadius`] for a pill control of the given `height`.
    #[must_use]
    pub fn pill_for_height(self, height: f32) -> CornerRadius {
        if self.pill == u8::MAX {
            let r = (height * 0.5).ceil().clamp(0.0, f32::from(u8::MAX)) as u8;
            CornerRadius::same(r)
        } else {
            CornerRadius::same(self.pill)
        }
    }
}

// ============================================================================
// Vector Icons (ui.js: icons / draw)
// ============================================================================

/// All 12 vector icons defined in OpenSky's `app/ui.js`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UiIcon {
    Go,
    Mic,
    Back,
    Stop,
    Gear,
    Send,
    Close,
    Chat,
    Here,
    Server,
    Lock,
    Key,
}

impl UiIcon {
    /// Every icon variant in definition order.
    pub const ALL: &'static [Self] = &[
        Self::Go,
        Self::Mic,
        Self::Back,
        Self::Stop,
        Self::Gear,
        Self::Send,
        Self::Close,
        Self::Chat,
        Self::Here,
        Self::Server,
        Self::Lock,
        Self::Key,
    ];

    /// Canonical OpenSky icon key string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Go => "go",
            Self::Mic => "mic",
            Self::Back => "back",
            Self::Stop => "stop",
            Self::Gear => "gear",
            Self::Send => "send",
            Self::Close => "close",
            Self::Chat => "chat",
            Self::Here => "here",
            Self::Server => "server",
            Self::Lock => "lock",
            Self::Key => "key",
        }
    }

    /// Parses an OpenSky icon key string.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "go" => Some(Self::Go),
            "mic" => Some(Self::Mic),
            "back" => Some(Self::Back),
            "stop" => Some(Self::Stop),
            "gear" => Some(Self::Gear),
            "send" => Some(Self::Send),
            "close" => Some(Self::Close),
            "chat" => Some(Self::Chat),
            "here" => Some(Self::Here),
            "server" => Some(Self::Server),
            "lock" => Some(Self::Lock),
            "key" => Some(Self::Key),
            _ => None,
        }
    }
}

/// Maps 24×24 SVG viewBox coordinates into `rect`.
fn map_vb(rect: Rect, x: f32, y: f32) -> Pos2 {
    Pos2::new(
        rect.min.x + (x / 24.0) * rect.width(),
        rect.min.y + (y / 24.0) * rect.height(),
    )
}

/// Appends a circular arc in 24×24 viewBox space into `out`.
#[allow(clippy::too_many_arguments)]
fn push_arc_points(
    out: &mut Vec<Pos2>,
    rect: Rect,
    cx: f32,
    cy: f32,
    r: f32,
    start: f32,
    end: f32,
    steps: usize,
) {
    let denom = steps.max(1) as f32;
    let delta = end - start;
    out.reserve(steps + 1);
    for i in 0..=steps {
        let t = i as f32 / denom;
        let a = start + delta * t;
        out.push(map_vb(rect, cx + a.cos() * r, cy + a.sin() * r));
    }
}

/// Samples a circular arc in 24×24 viewBox space into screen points.
fn arc_points(
    rect: Rect,
    cx: f32,
    cy: f32,
    r: f32,
    start: f32,
    end: f32,
    steps: usize,
) -> Vec<Pos2> {
    let mut pts = Vec::with_capacity(steps + 1);
    push_arc_points(&mut pts, rect, cx, cy, r, start, end, steps);
    pts
}

/// Paints an OpenSky [`UiIcon`] inside `rect` matching the 24×24 SVG paths from `ui.js`.
pub fn paint_icon(painter: &Painter, rect: Rect, icon: UiIcon, color: Color32, stroke_width: f32) {
    let scale = (rect.width().min(rect.height()) / 24.0).max(0.01);
    let sw = (stroke_width * scale).max(1.0);
    let stroke = Stroke::new(sw, color);
    let pt = |x: f32, y: f32| map_vb(rect, x, y);
    let vb_rect = |x: f32, y: f32, w: f32, h: f32| Rect::from_min_max(pt(x, y), pt(x + w, y + h));
    let cr = |r: f32| CornerRadius::same((r * scale).round().clamp(0.0, f32::from(u8::MAX)) as u8);

    match icon {
        UiIcon::Go => {
            painter.add(Shape::line(
                vec![pt(9.5, 6.0), pt(15.5, 12.0), pt(9.5, 18.0)],
                stroke,
            ));
        }
        UiIcon::Back => {
            painter.add(Shape::line(
                vec![pt(14.5, 6.0), pt(8.5, 12.0), pt(14.5, 18.0)],
                stroke,
            ));
        }
        UiIcon::Mic => {
            painter.rect_stroke(
                vb_rect(9.0, 3.0, 6.0, 12.0),
                cr(3.0),
                stroke,
                StrokeKind::Middle,
            );
            painter.add(Shape::line(
                arc_points(rect, 12.0, 11.0, 7.0, PI, 0.0, 16),
                stroke,
            ));
            painter.line_segment([pt(12.0, 18.0), pt(12.0, 21.0)], stroke);
        }
        UiIcon::Stop => {
            painter.rect_filled(vb_rect(7.0, 7.0, 10.0, 10.0), cr(2.5), color);
        }
        UiIcon::Gear => {
            painter.line_segment([pt(4.0, 7.0), pt(10.8, 7.0)], stroke);
            painter.line_segment([pt(15.2, 7.0), pt(20.0, 7.0)], stroke);
            painter.circle_stroke(pt(13.0, 7.0), 2.2 * scale, stroke);
            painter.line_segment([pt(4.0, 17.0), pt(6.8, 17.0)], stroke);
            painter.line_segment([pt(11.2, 17.0), pt(20.0, 17.0)], stroke);
            painter.circle_stroke(pt(9.0, 17.0), 2.2 * scale, stroke);
        }
        UiIcon::Send => {
            painter.line_segment([pt(12.0, 19.0), pt(12.0, 5.0)], stroke);
            painter.add(Shape::line(
                vec![pt(6.0, 11.0), pt(12.0, 5.0), pt(18.0, 11.0)],
                stroke,
            ));
        }
        UiIcon::Close => {
            painter.line_segment([pt(7.0, 7.0), pt(17.0, 17.0)], stroke);
            painter.line_segment([pt(17.0, 7.0), pt(7.0, 17.0)], stroke);
        }
        UiIcon::Chat => {
            let mut pts = Vec::with_capacity(28);
            push_arc_points(&mut pts, rect, 6.5, 6.5, 2.5, PI, PI * 1.5, 5);
            push_arc_points(&mut pts, rect, 17.5, 6.5, 2.5, PI * 1.5, TAU, 5);
            push_arc_points(&mut pts, rect, 17.5, 13.5, 2.5, 0.0, FRAC_PI_2, 5);
            pts.push(pt(11.0, 16.0));
            pts.push(pt(6.5, 20.0));
            pts.push(pt(6.5, 16.0));
            push_arc_points(&mut pts, rect, 6.5, 13.5, 2.5, FRAC_PI_2, PI, 5);
            pts.push(pt(4.0, 6.5));
            painter.add(Shape::line(pts, stroke));
            painter.line_segment([pt(8.5, 10.0), pt(15.5, 10.0)], stroke);
        }
        UiIcon::Here => {
            painter.rect_stroke(
                vb_rect(3.0, 5.0, 18.0, 11.0),
                cr(2.0),
                stroke,
                StrokeKind::Middle,
            );
            painter.line_segment([pt(1.5, 19.5), pt(22.5, 19.5)], stroke);
            let mut shackle = Vec::with_capacity(13);
            shackle.push(pt(10.0, 10.5));
            push_arc_points(&mut shackle, rect, 12.0, 9.5, 2.0, PI, TAU, 10);
            shackle.push(pt(14.0, 10.5));
            painter.add(Shape::line(shackle, stroke));
            painter.rect_stroke(
                vb_rect(9.5, 10.5, 5.0, 3.0),
                CornerRadius::ZERO,
                stroke,
                StrokeKind::Middle,
            );
        }
        UiIcon::Server => {
            painter.rect_stroke(
                vb_rect(3.5, 4.0, 17.0, 6.5),
                cr(2.0),
                stroke,
                StrokeKind::Middle,
            );
            painter.rect_stroke(
                vb_rect(3.5, 13.5, 17.0, 6.5),
                cr(2.0),
                stroke,
                StrokeKind::Middle,
            );
            painter.circle_filled(pt(7.0, 7.25), (sw * 0.55).max(0.8), color);
            painter.circle_filled(pt(7.0, 16.75), (sw * 0.55).max(0.8), color);
            painter.line_segment([pt(11.0, 7.25), pt(17.0, 7.25)], stroke);
            painter.line_segment([pt(11.0, 16.75), pt(17.0, 16.75)], stroke);
        }
        UiIcon::Lock => {
            painter.rect_stroke(
                vb_rect(5.0, 10.5, 14.0, 9.5),
                cr(2.5),
                stroke,
                StrokeKind::Middle,
            );
            let mut shackle = Vec::with_capacity(15);
            shackle.push(pt(8.0, 10.5));
            push_arc_points(&mut shackle, rect, 12.0, 8.0, 4.0, PI, TAU, 12);
            shackle.push(pt(16.0, 10.5));
            painter.add(Shape::line(shackle, stroke));
        }
        UiIcon::Key => {
            painter.circle_stroke(pt(8.0, 15.0), 4.5 * scale, stroke);
            painter.line_segment([pt(11.5, 11.5), pt(19.5, 3.5)], stroke);
            painter.line_segment([pt(16.0, 7.0), pt(19.0, 10.0)], stroke);
        }
    }
}

/// Allocates a `size x size` non-interactive region and paints `icon`.
pub fn icon_widget(ui: &mut Ui, icon: UiIcon, size: f32, color: Color32) -> Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    if ui.is_rect_visible(rect) {
        paint_icon(ui.painter(), rect, icon, color, 1.8);
    }
    resp
}

// ============================================================================
// Buttons & Round Controls (ui.js: btn, two, round)
// ============================================================================

/// Visual button variants mirroring `.btn.*` and `.link` in OpenSky's `ui.css`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ButtonKind {
    Primary,
    Secondary,
    SmallPrimary,
    SmallSecondary,
    Link,
}

/// Renders an OpenSky-styled button (`btn(kind, text, onclick, props)` in `ui.js`).
pub fn btn(
    ui: &mut Ui,
    kind: ButtonKind,
    text: &str,
    enabled: bool,
    radii: UiRadii,
    p: &Palette,
) -> Response {
    if kind == ButtonKind::Link {
        let sense = if enabled {
            Sense::click()
        } else {
            Sense::hover()
        };
        let galley = ui.painter().layout_no_wrap(
            text.to_owned(),
            font_body(13.5),
            if enabled {
                p.text_secondary
            } else {
                p.weak_text
            },
        );
        let size = galley.size() + Vec2::new(2.0, 4.0);
        let (rect, resp) = ui.allocate_exact_size(size, sense);
        resp.widget_info(|| WidgetInfo::labeled(WidgetType::Button, enabled, text));
        let resp = if enabled {
            resp.on_hover_cursor(CursorIcon::PointingHand)
        } else {
            resp
        };
        if ui.is_rect_visible(rect) {
            let color = if !enabled {
                p.weak_text
            } else if resp.hovered() {
                p.text
            } else {
                p.text_secondary
            };
            let pos = Pos2::new(rect.min.x + 1.0, rect.center().y - galley.size().y * 0.5);
            ui.painter().text(
                Pos2::new(pos.x, rect.center().y),
                Align2::LEFT_CENTER,
                text,
                font_body(13.5),
                color,
            );
            let ul_y = rect.center().y + galley.size().y * 0.5 + 1.0;
            let ul_color = if resp.hovered() && enabled {
                p.text
            } else {
                p.border
            };
            ui.painter().line_segment(
                [
                    Pos2::new(pos.x, ul_y),
                    Pos2::new(pos.x + galley.size().x, ul_y),
                ],
                Stroke::new(1.0, ul_color),
            );
        }
        return resp;
    }

    let (min_h, pad_x, primary) = match kind {
        ButtonKind::Primary => (36.0, 14.0, true),
        ButtonKind::Secondary => (36.0, 14.0, false),
        ButtonKind::SmallPrimary => (30.0, 14.0, true),
        ButtonKind::SmallSecondary => (30.0, 14.0, false),
        ButtonKind::Link => unreachable!(),
    };
    let font = font_semibold(13.5);
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_owned(), font.clone(), p.text);
    let width = (galley.size().x + pad_x * 2.0).max(min_h);
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, min_h), sense);
    resp.widget_info(|| WidgetInfo::labeled(WidgetType::Button, enabled, text));
    let resp = if enabled {
        resp.on_hover_cursor(CursorIcon::PointingHand)
    } else {
        resp
    };

    if ui.is_rect_visible(rect) {
        let visual_rect = if enabled && resp.is_pointer_button_down_on() {
            rect.shrink(0.8)
        } else {
            rect
        };
        let (fill, fg) = if !enabled {
            (p.control, p.weak_text)
        } else if primary {
            let bg = if resp.hovered() {
                p.accent.gamma_multiply(0.92)
            } else {
                p.accent
            };
            (bg, p.accent_ink)
        } else {
            let bg = if resp.is_pointer_button_down_on() {
                p.control_active
            } else if resp.hovered() {
                p.control_hover
            } else {
                p.control
            };
            (bg, p.text)
        };
        let corner = radii.pill_for_height(visual_rect.height());
        ui.painter().rect_filled(visual_rect, corner, fill);
        if !primary && enabled {
            ui.painter().rect_stroke(
                visual_rect,
                corner,
                Stroke::new(1.0, p.border),
                StrokeKind::Inside,
            );
        }
        ui.painter()
            .text(visual_rect.center(), Align2::CENTER_CENTER, text, font, fg);
    }
    resp
}

/// Renders two equal-width buttons side by side with a 9px gap (`two(...)` in `ui.js`).
pub fn two<R1, R2>(
    ui: &mut Ui,
    left: impl FnOnce(&mut Ui, f32) -> R1,
    right: impl FnOnce(&mut Ui, f32) -> R2,
) -> (R1, R2) {
    let total = ui.available_width();
    let each = ((total - TWO_BUTTON_GAP) * 0.5).max(48.0);
    let mut r1 = None;
    let mut r2 = None;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = TWO_BUTTON_GAP;
        ui.allocate_ui(Vec2::new(each, 36.0), |ui| {
            ui.set_min_width(each);
            r1 = Some(left(ui, each));
        });
        ui.allocate_ui(Vec2::new(each, 36.0), |ui| {
            ui.set_min_width(each);
            r2 = Some(right(ui, each));
        });
    });
    (
        r1.expect("left closure always executes"),
        r2.expect("right closure always executes"),
    )
}

/// Visual variants for circular icon buttons (`.rnd`, `.rnd.mic`, `.rnd.stop`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoundKind {
    Default,
    Mic,
    Stop,
}

/// Renders a 30×30 circular icon button (`round(kind, label, name, onclick)` in `ui.js`).
pub fn round(ui: &mut Ui, kind: RoundKind, label: &str, icon: UiIcon, p: &Palette) -> Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(ROUND_BUTTON_SIZE), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(WidgetType::Button, ui.is_enabled(), label));
    let resp = resp
        .on_hover_cursor(CursorIcon::PointingHand)
        .on_hover_text(label);

    if ui.is_rect_visible(rect) {
        let (fill, fg) = match kind {
            RoundKind::Default => {
                let bg = if resp.is_pointer_button_down_on() {
                    p.control_active
                } else if resp.hovered() {
                    p.control_hover
                } else {
                    p.control
                };
                (bg, p.text)
            }
            RoundKind::Mic => {
                let bg = if resp.hovered() {
                    p.sky_accent.gamma_multiply(0.92)
                } else {
                    p.sky_accent
                };
                (bg, p.accent_ink)
            }
            RoundKind::Stop => {
                let bg = if resp.hovered() {
                    p.accent.gamma_multiply(0.92)
                } else {
                    p.accent
                };
                (bg, p.accent_ink)
            }
        };
        let r = rect.height() * 0.5;
        ui.painter().circle_filled(rect.center(), r, fill);
        let icon_rect = Rect::from_center_size(rect.center(), Vec2::splat(16.0));
        paint_icon(ui.painter(), icon_rect, icon, fg, 1.8);
    }
    resp
}

// ============================================================================
// Status Mark (ui.css: .st, .st.go, .st.ok, .st.no)
// ============================================================================

/// Row status mark where shape—not just color—conveys state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StatusMark {
    #[default]
    Idle,
    Go,
    Ok,
    No,
}

/// Paints a status circle matching `.st`, `.st.go`, `.st.ok`, and `.st.no` in `ui.css`.
pub fn paint_status_mark(
    painter: &Painter,
    rect: Rect,
    status: StatusMark,
    time_secs: f64,
    p: &Palette,
) {
    let center = rect.center();
    let radius = (rect.width().min(rect.height()) * 0.5).max(3.0);

    match status {
        StatusMark::Idle => {
            painter.circle_stroke(center, radius - 0.75, Stroke::new(1.5, p.border));
        }
        StatusMark::Go => {
            let r = radius - 1.5;
            let base = (time_secs as f32) * (TAU / 0.9);
            let steps = 18usize;
            let pts: Vec<Pos2> = (0..=steps)
                .map(|i| {
                    let a = base + (i as f32 / steps as f32) * (PI * 1.45);
                    Pos2::new(center.x + a.cos() * r, center.y + a.sin() * r)
                })
                .collect();
            painter.circle_stroke(center, r, Stroke::new(2.0, p.control));
            painter.add(Shape::line(pts, Stroke::new(2.2, p.accent)));
        }
        StatusMark::Ok => {
            painter.circle_filled(center, radius, p.ok_dot);
            let s = radius / 10.0;
            painter.add(Shape::line(
                vec![
                    Pos2::new(center.x - 4.2 * s, center.y + 0.2 * s),
                    Pos2::new(center.x - 1.2 * s, center.y + 3.2 * s),
                    Pos2::new(center.x + 4.4 * s, center.y - 3.0 * s),
                ],
                Stroke::new((2.2 * s).max(1.5), p.accent_ink),
            ));
        }
        StatusMark::No => {
            painter.circle_filled(center, radius, p.warn_text);
            let s = radius / 10.0;
            painter.line_segment(
                [
                    Pos2::new(center.x - 4.5 * s, center.y),
                    Pos2::new(center.x + 4.5 * s, center.y),
                ],
                Stroke::new((2.4 * s).max(1.5), p.accent_ink),
            );
        }
    }
}

/// Allocates a `size x size` status circle widget and paints it.
pub fn status_mark_widget(ui: &mut Ui, status: StatusMark, size: f32, p: &Palette) -> Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    if ui.is_rect_visible(rect) {
        let time = ui.ctx().input(|i| i.time);
        paint_status_mark(ui.painter(), rect, status, time, p);
        if status == StatusMark::Go {
            ui.ctx().request_repaint();
        }
    }
    resp
}

// ============================================================================
// Rows (ui.js: words, opens, row, toggles)
// ============================================================================

/// Vertical title + optional secondary/warning detail block (`words()` in `ui.js`).
pub fn words(ui: &mut Ui, title: &str, detail: Option<&str>, warn: bool, p: &Palette) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 2.0;
        ui.label(RichText::new(title).font(font_body(14.0)).color(p.text));
        if let Some(d) = detail
            && !d.is_empty()
        {
            let color = if warn { p.warn_text } else { p.text_secondary };
            ui.label(RichText::new(d).font(font_body(12.5)).color(color));
        }
    });
}

/// Clickable row that opens a detail view, displaying an optional current value and chevron
/// (`opens()` in `ui.js`).
#[allow(clippy::too_many_arguments)]
pub fn opens(
    ui: &mut Ui,
    id: Id,
    title: &str,
    detail: Option<&str>,
    value: Option<&str>,
    warn: bool,
    radii: UiRadii,
    p: &Palette,
) -> Response {
    let row_h = if detail.is_some_and(|d| !d.is_empty()) {
        50.0
    } else {
        38.0
    };
    let width = ui.available_width().max(120.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, row_h), Sense::hover());
    let resp = ui.interact(rect, id, Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(WidgetType::Button, ui.is_enabled(), title));
    let resp = resp.on_hover_cursor(CursorIcon::PointingHand);

    if ui.is_rect_visible(rect) {
        if resp.hovered() {
            ui.painter()
                .rect_filled(rect, CornerRadius::same(radii.control), p.control);
        }
        let inner = rect.shrink2(Vec2::new(8.0, 6.0));
        let chevron_rect = Rect::from_center_size(
            Pos2::new(inner.max.x - 8.0, inner.center().y),
            Vec2::splat(15.0),
        );
        paint_icon(
            ui.painter(),
            chevron_rect,
            UiIcon::Go,
            p.text_secondary.gamma_multiply(0.8),
            1.8,
        );

        let mut right_edge = chevron_rect.min.x - 7.0;
        if let Some(val) = value
            && !val.is_empty()
        {
            let galley =
                ui.painter()
                    .layout_no_wrap(val.to_owned(), font_body(12.5), p.text_secondary);
            ui.painter().text(
                Pos2::new(right_edge, inner.center().y),
                Align2::RIGHT_CENTER,
                val,
                font_body(12.5),
                p.text_secondary,
            );
            right_edge -= galley.size().x + 10.0;
        }

        let text_rect = Rect::from_min_max(
            inner.min,
            Pos2::new(right_edge.max(inner.min.x + 24.0), inner.max.y),
        );
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(text_rect)
                .layout(Layout::left_to_right(Align::Center)),
        );
        words(&mut child, title, detail, warn, p);
    }
    resp
}

/// Non-interactive status/info row (`row()` in `ui.js`).
pub fn row(
    ui: &mut Ui,
    title: &str,
    detail: Option<&str>,
    right: Option<&str>,
    status: Option<StatusMark>,
    p: &Palette,
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        if let Some(st) = status {
            status_mark_widget(ui, st, 20.0, p);
        }
        words(ui, title, detail, false, p);
        if let Some(r) = right
            && !r.is_empty()
        {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new(r)
                        .font(font_body(12.5))
                        .color(p.text_secondary),
                );
            });
        }
    });
}

/// Optimistic toggle state mirroring `toggles()` in OpenSky's `app/ui.js`.
///
/// Clicking flips the switch immediately and disables it while async persistence
/// runs; if persistence fails, [`Self::rollback`] flips it back and preserves the
/// cleaned error message from [`clean_ipc_error`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptimisticToggle {
    pub checked: bool,
    pub pending: bool,
    pub last_error: Option<String>,
}

impl OptimisticToggle {
    #[must_use]
    pub const fn new(checked: bool) -> Self {
        Self {
            checked,
            pending: false,
            last_error: None,
        }
    }

    /// Initiates an optimistic flip, returning the candidate value or `None` if already pending.
    pub fn begin_toggle(&mut self) -> Option<bool> {
        if self.pending {
            return None;
        }
        self.checked = !self.checked;
        self.pending = true;
        self.last_error = None;
        Some(self.checked)
    }

    /// Confirms the in-flight toggle succeeded.
    pub fn commit(&mut self) {
        self.pending = false;
        self.last_error = None;
    }

    /// Reverts the in-flight toggle after failure and stores the user-facing error reason.
    pub fn rollback(&mut self, error: &str) {
        if self.pending {
            self.checked = !self.checked;
            self.pending = false;
        }
        let cleaned = clean_ipc_error(error);
        self.last_error = if cleaned.is_empty() {
            None
        } else {
            Some(cleaned)
        };
    }
}

/// Renders a full-row pill toggle switch (`toggles()` in `ui.js`).
///
/// Clicking anywhere on the row flips `*on` when `enabled` is `true`.
#[allow(clippy::too_many_arguments)]
pub fn toggles(
    ui: &mut Ui,
    id: Id,
    title: &str,
    detail: Option<&str>,
    on: &mut bool,
    enabled: bool,
    radii: UiRadii,
    p: &Palette,
) -> Response {
    let row_h = if detail.is_some_and(|d| !d.is_empty()) {
        50.0
    } else {
        38.0
    };
    let width = ui.available_width().max(120.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, row_h), Sense::hover());
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let mut resp = ui.interact(rect, id, sense);
    if enabled && resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    resp.widget_info(|| WidgetInfo::labeled(WidgetType::Button, enabled, title));
    let resp = if enabled {
        resp.on_hover_cursor(CursorIcon::PointingHand)
    } else {
        resp
    };

    if ui.is_rect_visible(rect) {
        if enabled && resp.hovered() {
            ui.painter()
                .rect_filled(rect, CornerRadius::same(radii.control), p.control);
        }
        let inner = rect.shrink2(Vec2::new(8.0, 6.0));
        let track_rect = Rect::from_center_size(
            Pos2::new(inner.max.x - SWITCH_TRACK_WIDTH * 0.5, inner.center().y),
            Vec2::new(SWITCH_TRACK_WIDTH, SWITCH_TRACK_HEIGHT),
        );
        let t = ui.ctx().animate_bool_with_time(id.with("sw"), *on, 0.18);
        let track_fill = if *on {
            if enabled {
                p.accent
            } else {
                p.accent.gamma_multiply(0.55)
            }
        } else if enabled {
            p.control_active
        } else {
            p.control
        };
        let track_radius = CornerRadius::same((SWITCH_TRACK_HEIGHT * 0.5).ceil() as u8);
        ui.painter()
            .rect_filled(track_rect, track_radius, track_fill);

        let pad = (SWITCH_TRACK_HEIGHT - SWITCH_THUMB_SIZE) * 0.5;
        let min_x = track_rect.min.x + pad + SWITCH_THUMB_SIZE * 0.5;
        let max_x = track_rect.max.x - pad - SWITCH_THUMB_SIZE * 0.5;
        let thumb_x = min_x + (max_x - min_x) * t;
        let thumb_color = if enabled {
            Color32::WHITE
        } else {
            Color32::WHITE.gamma_multiply(0.65)
        };
        ui.painter().circle_filled(
            Pos2::new(thumb_x, track_rect.center().y),
            SWITCH_THUMB_SIZE * 0.5,
            thumb_color,
        );

        let text_rect = Rect::from_min_max(
            inner.min,
            Pos2::new(
                (track_rect.min.x - 10.0).max(inner.min.x + 24.0),
                inner.max.y,
            ),
        );
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(text_rect)
                .layout(Layout::left_to_right(Align::Center)),
        );
        if !enabled {
            child.disable();
        }
        words(&mut child, title, detail, false, p);
    }
    resp
}

/// Renders a full-row toggle wired to [`OptimisticToggle`], returning `Some(next)` when clicked.
pub fn toggles_optimistic(
    ui: &mut Ui,
    id: Id,
    title: &str,
    detail: Option<&str>,
    state: &mut OptimisticToggle,
    radii: UiRadii,
    p: &Palette,
) -> Option<bool> {
    let mut temp = state.checked;
    let enabled = !state.pending;
    let resp = toggles(ui, id, title, detail, &mut temp, enabled, radii, p);
    if resp.changed() {
        return state.begin_toggle();
    }
    None
}

// ============================================================================
// Radio Choices & Segments (ui.js: choose, choices, segments)
// ============================================================================

fn move_radio_index_by(
    len: usize,
    is_enabled: impl Fn(usize) -> bool,
    current: usize,
    step: isize,
) -> Option<usize> {
    if step == 0 || current >= len || !is_enabled(current) {
        return None;
    }
    let mut enabled_count = 0usize;
    let mut at = 0usize;
    for i in 0..len {
        if is_enabled(i) {
            if i == current {
                at = enabled_count;
            }
            enabled_count += 1;
        }
    }
    let target = (at as isize + step).rem_euclid(enabled_count as isize) as usize;
    (0..len).filter(|&i| is_enabled(i)).nth(target)
}

/// Computes the next enabled radio index when pressing an arrow key (`step` = `+1` or `-1`).
///
/// Matches OpenSky's `choose()` keyboard handler exactly: returns `None` if `current`
/// is missing or points to a disabled item, otherwise wraps modulo the enabled list.
#[must_use]
pub fn move_radio_index(enabled: &[bool], current: Option<usize>, step: isize) -> Option<usize> {
    let current = current?;
    move_radio_index_by(enabled.len(), |i| enabled[i], current, step)
}

/// Computes the roving `tabIndex` (`0` or `-1`) matching `mark()` in OpenSky's `choose()`.
#[must_use]
pub const fn radio_tab_index(has_selection: bool, is_selected: bool, index: usize) -> i32 {
    let active = if has_selection {
        is_selected
    } else {
        index == 0
    };
    if active { 0 } else { -1 }
}

/// Optimistic radio/segment selection state mirroring `choose()` in OpenSky's `app/ui.js`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptimisticChoice<T> {
    pub value: Option<T>,
    previous: Option<T>,
    pub pending: bool,
    pub last_error: Option<String>,
}

impl<T: Clone + PartialEq> OptimisticChoice<T> {
    #[must_use]
    pub const fn new(value: Option<T>) -> Self {
        Self {
            value,
            previous: None,
            pending: false,
            last_error: None,
        }
    }

    /// Selects `next` optimistically, remembering the previous selection for rollback.
    pub fn begin_pick(&mut self, next: T) -> bool {
        if self.pending {
            return false;
        }
        self.previous = self.value.clone();
        self.value = Some(next);
        self.pending = true;
        self.last_error = None;
        true
    }

    /// Confirms the in-flight choice succeeded.
    pub fn commit(&mut self) {
        self.previous = None;
        self.pending = false;
        self.last_error = None;
    }

    /// Restores the previous choice after an error and stores the cleaned message.
    pub fn rollback(&mut self, error: &str) {
        if self.pending {
            self.value = self.previous.take();
            self.pending = false;
        }
        let cleaned = clean_ipc_error(error);
        self.last_error = if cleaned.is_empty() {
            None
        } else {
            Some(cleaned)
        };
    }
}

/// Single option descriptor for [`choices`].
#[derive(Debug, Clone, Copy)]
pub struct ChoiceOption<'a, T> {
    pub value: T,
    pub title: &'a str,
    pub detail: Option<&'a str>,
    pub badge: Option<&'a str>,
    pub disabled: bool,
}

impl<'a, T> ChoiceOption<'a, T> {
    #[must_use]
    pub const fn new(value: T, title: &'a str) -> Self {
        Self {
            value,
            title,
            detail: None,
            badge: None,
            disabled: false,
        }
    }

    #[must_use]
    pub const fn detail(mut self, detail: &'a str) -> Self {
        self.detail = Some(detail);
        self
    }

    #[must_use]
    pub const fn badge(mut self, badge: &'a str) -> Self {
        self.badge = Some(badge);
        self
    }

    #[must_use]
    pub const fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }
}

/// Reads directional arrow-key delta (`+1` for Down/Right, `-1` for Up/Left).
fn arrow_step(ui: &Ui) -> isize {
    ui.input(|i| {
        if i.key_pressed(Key::ArrowDown) || i.key_pressed(Key::ArrowRight) {
            1
        } else if i.key_pressed(Key::ArrowUp) || i.key_pressed(Key::ArrowLeft) {
            -1
        } else {
            0
        }
    })
}

/// Renders a vertical radio choice list (`choices()` in `ui.js` / `.mds` & `.md` in `ui.css`).
///
/// Returns `Some(new_value)` when the user clicks an option or navigates with arrow keys.
pub fn choices<T: Clone + PartialEq>(
    ui: &mut Ui,
    id: Id,
    label: &str,
    list: &[ChoiceOption<'_, T>],
    current: &T,
    radii: UiRadii,
    p: &Palette,
) -> Option<T> {
    let mut picked = None;
    let mut focused_idx = None;

    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 4.0;
        let width = ui.available_width().max(140.0);

        for (idx, opt) in list.iter().enumerate() {
            let selected = &opt.value == current;
            let row_h = if opt.detail.is_some_and(|d| !d.is_empty()) {
                54.0
            } else {
                44.0
            };
            let (rect, _) = ui.allocate_exact_size(Vec2::new(width, row_h), Sense::hover());
            let sense = if opt.disabled {
                Sense::hover()
            } else {
                Sense::click()
            };
            let resp = ui.interact(rect, id.with(("opt", idx)), sense);
            resp.widget_info(|| {
                WidgetInfo::labeled(
                    WidgetType::Button,
                    !opt.disabled,
                    format!("{label}: {}", opt.title),
                )
            });
            if resp.has_focus() {
                focused_idx = Some(idx);
            }
            let resp = if opt.disabled {
                resp
            } else {
                resp.on_hover_cursor(CursorIcon::PointingHand)
            };

            if !opt.disabled && resp.clicked() {
                picked = Some(opt.value.clone());
                resp.request_focus();
            }

            if ui.is_rect_visible(rect) {
                if !opt.disabled && resp.hovered() {
                    ui.painter()
                        .rect_filled(rect, CornerRadius::same(radii.control), p.control);
                }
                let inner = rect.shrink2(Vec2::new(8.0, 7.0));
                let radio_center = Pos2::new(inner.min.x + 10.0, inner.center().y);
                let alpha = if opt.disabled { 0.55 } else { 1.0 };
                if selected {
                    ui.painter().circle_stroke(
                        radio_center,
                        7.0,
                        Stroke::new(6.0, p.accent.gamma_multiply(alpha)),
                    );
                } else {
                    ui.painter().circle_stroke(
                        radio_center,
                        9.25,
                        Stroke::new(1.5, p.border.gamma_multiply(alpha)),
                    );
                }

                let mut right_edge = inner.max.x;
                if let Some(badge) = opt.badge
                    && !badge.is_empty()
                {
                    let galley =
                        ui.painter()
                            .layout_no_wrap(badge.to_owned(), font_semibold(12.0), p.text);
                    let badge_size = Vec2::new(galley.size().x + 20.0, 24.0);
                    let badge_rect = Rect::from_center_size(
                        Pos2::new(right_edge - badge_size.x * 0.5, inner.center().y),
                        badge_size,
                    );
                    ui.painter().rect_filled(
                        badge_rect,
                        CornerRadius::same(radii.control),
                        p.control,
                    );
                    ui.painter().text(
                        badge_rect.center(),
                        Align2::CENTER_CENTER,
                        badge,
                        font_semibold(12.0),
                        p.text.gamma_multiply(alpha),
                    );
                    right_edge = badge_rect.min.x - 10.0;
                }

                let text_rect = Rect::from_min_max(
                    Pos2::new(radio_center.x + 23.0, inner.min.y),
                    Pos2::new(right_edge.max(radio_center.x + 48.0), inner.max.y),
                );
                let mut child = ui.new_child(
                    egui::UiBuilder::new()
                        .max_rect(text_rect)
                        .layout(Layout::left_to_right(Align::Center)),
                );
                if opt.disabled {
                    child.disable();
                }
                words(&mut child, opt.title, opt.detail, false, p);
            }
        }
    });

    if picked.is_none()
        && let Some(cur) = focused_idx
    {
        let step = arrow_step(ui);
        if let Some(next_idx) = move_radio_index_by(list.len(), |i| !list[i].disabled, cur, step) {
            ui.ctx()
                .memory_mut(|m| m.request_focus(id.with(("opt", next_idx))));
            picked = Some(list[next_idx].value.clone());
        }
    }

    picked
}

/// Renders a horizontal segmented radio control (`segments()` in `ui.js` / `.seg` in `ui.css`).
///
/// Returns `Some(new_value)` when the user clicks a segment or navigates with arrow keys.
pub fn segments<T: Clone + PartialEq>(
    ui: &mut Ui,
    id: Id,
    label: &str,
    list: &[(T, &str)],
    current: &T,
    radii: UiRadii,
    p: &Palette,
) -> Option<T> {
    if list.is_empty() {
        return None;
    }
    let mut picked = None;
    let mut focused_idx = None;

    egui::Frame::new()
        .fill(p.viewport)
        .stroke(Stroke::new(1.0, p.border))
        .corner_radius(CornerRadius::same(radii.control))
        .inner_margin(Margin::same(2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for (idx, (value, text)) in list.iter().enumerate() {
                    let selected = value == current;
                    let font = if selected {
                        font_semibold(12.5)
                    } else {
                        font_body(12.5)
                    };
                    let galley =
                        ui.painter()
                            .layout_no_wrap((*text).to_owned(), font.clone(), p.text);
                    let size = Vec2::new((galley.size().x + 20.0).max(40.0), 26.0);
                    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
                    resp.widget_info(|| {
                        WidgetInfo::labeled(
                            WidgetType::Button,
                            ui.is_enabled(),
                            format!("{label}: {text}"),
                        )
                    });
                    if resp.has_focus() {
                        focused_idx = Some(idx);
                    }
                    let resp = resp.on_hover_cursor(CursorIcon::PointingHand);
                    if resp.clicked() {
                        picked = Some(value.clone());
                        resp.request_focus();
                    }
                    if ui.is_rect_visible(rect) {
                        if selected {
                            ui.painter().rect_filled(
                                rect,
                                CornerRadius::same(radii.small),
                                p.control_hover,
                            );
                        } else if resp.hovered() {
                            ui.painter().rect_filled(
                                rect,
                                CornerRadius::same(radii.small),
                                p.control,
                            );
                        }
                        let fg = if selected { p.text } else { p.text_secondary };
                        ui.painter()
                            .text(rect.center(), Align2::CENTER_CENTER, *text, font, fg);
                    }
                }
            });
        });

    if picked.is_none()
        && let Some(cur) = focused_idx
    {
        let step = arrow_step(ui);
        if step != 0 {
            let next_idx = ((cur as isize + step).rem_euclid(list.len() as isize)) as usize;
            ui.ctx()
                .memory_mut(|m| m.request_focus(id.with(("seg", next_idx))));
            picked = Some(list[next_idx].0.clone());
        }
    }

    picked
}

// ============================================================================
// Notes, Safety Line & Key Caps (ui.js: tip, safe, caps)
// ============================================================================

/// Semantic tone for [`tip`] notes (`.tip`, `.tip.warn`, `.tip.ok`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum TipKind {
    #[default]
    Neutral,
    Warn,
    Ok,
}

/// Renders a muted, warning, or success caption note (`tip(text, kind)` in `ui.js`).
pub fn tip(ui: &mut Ui, text: &str, kind: TipKind, p: &Palette) {
    let color = match kind {
        TipKind::Neutral => p.text_secondary,
        TipKind::Warn => p.warn_text,
        TipKind::Ok => p.ok_dot,
    };
    ui.label(RichText::new(text).font(font_body(12.5)).color(color));
}

/// Renders a lock icon paired with a privacy/safety statement (`safe(text, warn)` in `ui.js`).
pub fn safe(ui: &mut Ui, text: &str, warn: bool, p: &Palette) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 9.0;
        let icon_color = if warn { p.warn_text } else { p.ok_dot };
        icon_widget(ui, UiIcon::Lock, 17.0, icon_color);
        ui.label(
            RichText::new(text)
                .font(font_body(12.5))
                .color(p.text_secondary),
        );
    });
}

/// Renders a well containing raised keycap badges (`caps(keys, kind)` in `ui.js`).
pub fn caps(ui: &mut Ui, keys: &[&str], recording: bool, radii: UiRadii, p: &Palette) {
    let border_stroke = if recording {
        Stroke::new(2.0, p.sky_accent)
    } else {
        Stroke::new(1.0, p.border)
    };
    let width = ui.available_width().max(120.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 92.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }

    ui.painter()
        .rect_filled(rect, CornerRadius::same(radii.tile), p.viewport);
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(radii.tile),
        border_stroke,
        StrokeKind::Inside,
    );

    if keys.is_empty() {
        return;
    }

    let gap = 8.0;
    let font = font_semibold(15.0);
    let cap_h = 42.0;
    let widths: Vec<f32> = keys
        .iter()
        .map(|k| {
            let g = ui
                .painter()
                .layout_no_wrap((*k).to_owned(), font.clone(), p.text);
            (g.size().x + 26.0).max(44.0)
        })
        .collect();
    let total_w: f32 = widths.iter().sum::<f32>() + gap * (keys.len().saturating_sub(1) as f32);
    let mut x = rect.center().x - total_w * 0.5;
    let top_y = rect.center().y - cap_h * 0.5 - 2.0;

    for (k, w) in keys.iter().zip(widths) {
        let cap_rect = Rect::from_min_size(Pos2::new(x, top_y), Vec2::new(w, cap_h));
        let shadow_rect = cap_rect.translate(Vec2::new(0.0, 4.0));
        let cr = CornerRadius::same(radii.control);
        ui.painter().rect_filled(shadow_rect, cr, p.control_active);
        ui.painter().rect_filled(cap_rect, cr, p.text);
        ui.painter().text(
            cap_rect.center(),
            Align2::CENTER_CENTER,
            *k,
            font.clone(),
            p.canvas,
        );
        x += w + gap;
    }
}

// ============================================================================
// IPC Error Normalization (ui.js: reason)
// ============================================================================

/// Strips Electron's remote-invocation prefix from an error message.
///
/// Exact port of `reason(error)` in OpenSky's `app/ui.js`:
/// `/^Error invoking remote method '[^']+': Error: /`.
#[must_use]
pub fn clean_ipc_error(message: &str) -> String {
    if let Some(rest) = message.strip_prefix(IPC_PREFIX_HEAD)
        && let Some(end) = rest.find(IPC_PREFIX_TAIL)
        && end > 0
        && !rest[..end].contains('\'')
    {
        return rest[end + IPC_PREFIX_TAIL.len()..].to_owned();
    }
    message.to_owned()
}

// ============================================================================
// Readiness Pips (setup.css: .pips)
// ============================================================================

/// Draws a row of small status pips (`.pips` in `setup.css`).
pub fn paint_pips(
    ui: &mut Ui,
    states: &[bool],
    active_color: Color32,
    inactive_color: Color32,
) -> Response {
    let dot = 7.0;
    let gap = 6.0;
    let count = states.len();
    let width = if count == 0 {
        0.0
    } else {
        count as f32 * dot + (count - 1) as f32 * gap
    };
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, dot), Sense::hover());
    if ui.is_rect_visible(rect) {
        let cy = rect.center().y;
        for (i, &active) in states.iter().enumerate() {
            let cx = rect.min.x + i as f32 * (dot + gap) + dot * 0.5;
            let color = if active { active_color } else { inactive_color };
            ui.painter()
                .circle_filled(Pos2::new(cx, cy), dot * 0.5, color);
        }
    }
    resp
}

// ============================================================================
// Permission Drag Helper (helper.js + helper.html + setup.css)
// ============================================================================

/// Which OS permission the drag helper is currently guiding the user to grant.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HelperKind {
    /// Accessibility / input control (`"ctl"`).
    #[default]
    Ctl,
    /// Screen recording / capture (`"screen"`).
    Screen,
}

impl HelperKind {
    /// Parses the wire string from OpenSky (`"screen"` -> `Screen`, otherwise `Ctl`).
    #[must_use]
    pub fn from_wire(raw: &str) -> Self {
        if raw == "screen" {
            Self::Screen
        } else {
            Self::Ctl
        }
    }

    /// Wire string matching OpenSky's `helperKind`.
    #[must_use]
    pub const fn as_wire(self) -> &'static str {
        match self {
            Self::Ctl => "ctl",
            Self::Screen => "screen",
        }
    }

    /// Instruction body copy matching `helper.js`.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Ctl => {
                "This turns on \u{201C}Click and type\u{201D}. Your Mac may ask for Touch ID."
            }
            Self::Screen => {
                "This turns on \u{201C}See your screen\u{201D}. If your Mac offers \u{201C}Quit & Reopen\u{201D}, choose it."
            }
        }
    }
}

/// Readiness state of a single permission pip (`"ready"` vs pending).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AccessReadiness {
    #[default]
    Pending,
    Ready,
}

impl AccessReadiness {
    /// Parses the wire string (`"ready"` -> [`Self::Ready`], otherwise [`Self::Pending`]).
    #[must_use]
    pub fn from_wire(raw: &str) -> Self {
        if raw == "ready" {
            Self::Ready
        } else {
            Self::Pending
        }
    }

    /// Returns `true` when the permission is granted and ready.
    #[must_use]
    pub const fn is_ready(self) -> bool {
        matches!(self, Self::Ready)
    }
}

/// Access readiness snapshot delivered to the helper window (`"access"` event).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HelperAccessState {
    pub input: AccessReadiness,
    pub screen: AccessReadiness,
}

impl HelperAccessState {
    /// Returns `true` when both input control and screen permissions are ready.
    #[must_use]
    pub const fn all_ready(self) -> bool {
        self.input.is_ready() && self.screen.is_ready()
    }
}

/// Events emitted by the permission drag-helper tile (`sky.send(...)` in `helper.js`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HelperEvent {
    /// User started dragging the app icon tile toward System Settings.
    Drag,
    /// User clicked the tile as the keyboard/no-drag fallback to reveal the app binary.
    Reveal,
    /// User clicked `"Not now"` to defer granting permission.
    Later,
}

/// Pure state model for OpenSky's `app/helper.js` permission drag-helper window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HelperState {
    pub kind: HelperKind,
    pub platform: UiPlatform,
    pub app_name: String,
    pub access: HelperAccessState,
    pub revealed: bool,
    pub custom_text: Option<String>,
}

impl Default for HelperState {
    fn default() -> Self {
        Self::new(HelperKind::Ctl, UiPlatform::current())
    }
}

impl HelperState {
    /// Creates a new helper state for `kind` and `platform`.
    #[must_use]
    pub fn new(kind: HelperKind, platform: UiPlatform) -> Self {
        Self {
            kind,
            platform,
            app_name: DEFAULT_HELPER_APP_NAME.to_owned(),
            access: HelperAccessState::default(),
            revealed: false,
            custom_text: None,
        }
    }

    /// Overrides the displayed application name (defaults to [`DEFAULT_HELPER_APP_NAME`]).
    #[must_use]
    pub fn with_app_name(mut self, name: impl Into<String>) -> Self {
        self.app_name = name.into();
        self
    }

    /// Switches the active permission prompt kind and resets any reveal hint text.
    pub fn set_kind(&mut self, kind: HelperKind) {
        self.kind = kind;
        self.revealed = false;
        self.custom_text = None;
    }

    /// Applies an `"access"` readiness update.
    pub fn on_access_update(&mut self, access: HelperAccessState) {
        self.access = access;
    }

    /// Records a drag start on the app tile.
    #[must_use]
    pub fn on_drag(&mut self) -> HelperEvent {
        HelperEvent::Drag
    }

    /// Records a click on the app tile, updating the hint text to the manual `+` fallback.
    #[must_use]
    pub fn on_tile_click(&mut self) -> HelperEvent {
        self.revealed = true;
        self.custom_text = Some(format!(
            "Press + below the list, then choose {}. Finder shows where it is.",
            self.app_name
        ));
        HelperEvent::Reveal
    }

    /// Records a click on `"Not now"`.
    #[must_use]
    pub fn on_later(&mut self) -> HelperEvent {
        HelperEvent::Later
    }

    /// Primary heading text (`"Drag <App> into the list"`).
    #[must_use]
    pub fn title(&self) -> String {
        format!("Drag {} into the list", self.app_name)
    }

    /// Current body instruction text.
    #[must_use]
    pub fn text(&self) -> String {
        self.custom_text
            .clone()
            .unwrap_or_else(|| self.kind.description().to_owned())
    }

    /// Secondary dismiss button label.
    #[must_use]
    pub const fn later_label(&self) -> &'static str {
        "Not now"
    }

    /// Accessible label for the draggable icon tile.
    #[must_use]
    pub fn tile_aria_label(&self) -> String {
        format!("Add {} to the list", self.app_name)
    }

    /// Readiness pip states `[input_ready, screen_ready]`.
    #[must_use]
    pub const fn pips(&self) -> [bool; 2] {
        [self.access.input.is_ready(), self.access.screen.is_ready()]
    }
}

/// Paints the stylized app icon inside the draggable helper tile.
fn paint_helper_tile_icon(
    painter: &Painter,
    rect: Rect,
    hovered: bool,
    radii: UiRadii,
    p: &Palette,
) {
    let drawn = if hovered {
        rect.expand(rect.width() * 0.02)
    } else {
        rect
    };
    let cr = CornerRadius::same(radii.card.min(18));
    painter.rect_filled(drawn, cr, p.accent);
    let inner = drawn.shrink(drawn.width() * 0.22);
    paint_icon(painter, inner, UiIcon::Send, p.accent_ink, 2.2);
}

/// Renders OpenSky's `helper.html` / `helper.js` permission drag-helper surface in `egui`.
///
/// Returns any [`HelperEvent`]s triggered this frame (`Drag`, `Reveal`, and/or `Later`).
pub fn show_helper_panel(ui: &mut Ui, state: &mut HelperState, p: &Palette) -> Vec<HelperEvent> {
    let mut events = Vec::new();
    let radii = state.platform.radii();

    egui::Frame::new()
        .fill(p.surface)
        .stroke(Stroke::new(1.0, p.border))
        .corner_radius(CornerRadius::same(radii.window))
        .inner_margin(Margin::symmetric(18, 16))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 18.0;

                // Draggable & clickable app icon tile (#tile)
                let (tile_rect, tile_resp) =
                    ui.allocate_exact_size(Vec2::splat(HELPER_TILE_SIZE), Sense::click_and_drag());
                let tile_label = state.tile_aria_label();
                tile_resp.widget_info(|| {
                    WidgetInfo::labeled(WidgetType::Button, ui.is_enabled(), tile_label.clone())
                });
                let tile_resp = tile_resp
                    .on_hover_cursor(CursorIcon::Grab)
                    .on_hover_text(&tile_label);
                if ui.is_rect_visible(tile_rect) {
                    paint_helper_tile_icon(ui.painter(), tile_rect, tile_resp.hovered(), radii, p);
                }
                if tile_resp.drag_started() {
                    events.push(state.on_drag());
                } else if tile_resp.clicked() {
                    events.push(state.on_tile_click());
                }

                // Title & body copy (#title, #text)
                let text_w = (ui.available_width() - 128.0).max(120.0);
                ui.allocate_ui(Vec2::new(text_w, HELPER_TILE_SIZE), |ui| {
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 3.0;
                            ui.label(
                                RichText::new(state.title())
                                    .font(font_semibold(17.0))
                                    .color(p.text),
                            );
                            ui.label(
                                RichText::new(state.text())
                                    .font(font_body(13.0))
                                    .color(p.text_secondary),
                            );
                        });
                    });
                });

                // "Not now" link button + dual readiness pips (#later, #pips)
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 14.0;
                    let pip_states = state.pips();
                    paint_pips(ui, &pip_states, p.accent, p.control_active);
                    if btn(ui, ButtonKind::Link, state.later_label(), true, radii, p).clicked() {
                        events.push(state.on_later());
                    }
                });
            });
        });

    events
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::{DARK, LIGHT, apply_studio_visuals};

    #[test]
    fn platform_name_and_corner_radii_match_opensky() {
        assert_eq!(platform_name("darwin"), UiPlatform::Mac);
        assert_eq!(platform_name("win32"), UiPlatform::Windows);
        assert_eq!(platform_name("linux"), UiPlatform::Linux);
        assert_eq!(platform_name("freebsd"), UiPlatform::Linux);

        assert!(UiPlatform::Mac.is_mac());
        assert!(!UiPlatform::Mac.uses_win_radii());
        assert!(UiPlatform::Windows.uses_win_radii());
        assert!(UiPlatform::Linux.uses_win_radii());

        assert_eq!(UiRadii::MAC.window, 24);
        assert_eq!(UiRadii::WIN.window, 8);
        assert_eq!(UiRadii::MAC.pill_for_height(36.0), CornerRadius::same(18));
        assert_eq!(UiRadii::WIN.pill_for_height(36.0), CornerRadius::same(8));
    }

    #[test]
    fn all_twelve_icons_round_trip_names() {
        assert_eq!(UiIcon::ALL.len(), 12);
        for &icon in UiIcon::ALL {
            assert_eq!(UiIcon::from_name(icon.as_str()), Some(icon));
        }
        assert_eq!(UiIcon::from_name("missing"), None);
    }

    #[test]
    fn clean_ipc_error_strips_remote_method_prefix_only() {
        assert_eq!(
            clean_ipc_error("Error invoking remote method 'settings:save': Error: Disk full"),
            "Disk full"
        );
        assert_eq!(
            clean_ipc_error("Error invoking remote method 'x': Error: "),
            ""
        );
        assert_eq!(clean_ipc_error("Plain failure"), "Plain failure");
        assert_eq!(
            clean_ipc_error("Error invoking remote method '': Error: Nope"),
            "Error invoking remote method '': Error: Nope"
        );
        assert_eq!(
            clean_ipc_error("Error invoking remote method 'a'b': Error: Nope"),
            "Error invoking remote method 'a'b': Error: Nope"
        );
    }

    #[test]
    fn optimistic_toggle_commits_and_rolls_back() {
        let mut t = OptimisticToggle::new(false);
        assert_eq!(t.begin_toggle(), Some(true));
        assert!(t.checked);
        assert!(t.pending);
        assert_eq!(t.begin_toggle(), None);

        t.rollback("Error invoking remote method 'toggle': Error: Denied");
        assert!(!t.checked);
        assert!(!t.pending);
        assert_eq!(t.last_error.as_deref(), Some("Denied"));

        assert_eq!(t.begin_toggle(), Some(true));
        t.commit();
        assert!(t.checked);
        assert!(!t.pending);
        assert_eq!(t.last_error, None);
    }

    #[test]
    fn optimistic_choice_commits_and_rolls_back() {
        let mut c = OptimisticChoice::new(Some("a"));
        assert!(c.begin_pick("b"));
        assert_eq!(c.value, Some("b"));
        assert!(c.pending);
        assert!(!c.begin_pick("c"));

        c.rollback("Error invoking remote method 'pick': Error: Offline");
        assert_eq!(c.value, Some("a"));
        assert!(!c.pending);
        assert_eq!(c.last_error.as_deref(), Some("Offline"));

        assert!(c.begin_pick("c"));
        c.commit();
        assert_eq!(c.value, Some("c"));
        assert!(!c.pending);
    }

    #[test]
    fn radio_navigation_wraps_and_skips_disabled() {
        let enabled = [true, false, true, true];
        assert_eq!(move_radio_index(&enabled, Some(0), 1), Some(2));
        assert_eq!(move_radio_index(&enabled, Some(2), 1), Some(3));
        assert_eq!(move_radio_index(&enabled, Some(3), 1), Some(0));
        assert_eq!(move_radio_index(&enabled, Some(0), -1), Some(3));
        assert_eq!(move_radio_index(&enabled, Some(2), -1), Some(0));
        assert_eq!(move_radio_index(&enabled, Some(1), 1), None);
        assert_eq!(move_radio_index(&enabled, None, 1), None);
        assert_eq!(move_radio_index(&enabled, Some(0), 0), None);

        assert_eq!(radio_tab_index(true, false, 0), -1);
        assert_eq!(radio_tab_index(true, true, 2), 0);
        assert_eq!(radio_tab_index(false, false, 0), 0);
        assert_eq!(radio_tab_index(false, false, 1), -1);
    }

    #[test]
    fn helper_state_transitions_and_copy() {
        let mut s = HelperState::new(HelperKind::from_wire("ctl"), UiPlatform::Mac);
        assert_eq!(s.title(), "Drag SkyStrike into the list");
        assert!(s.text().contains("Click and type"));
        assert_eq!(s.later_label(), "Not now");
        assert_eq!(s.tile_aria_label(), "Add SkyStrike to the list");
        assert_eq!(s.pips(), [false, false]);

        assert_eq!(s.on_drag(), HelperEvent::Drag);
        assert!(!s.revealed);

        assert_eq!(s.on_tile_click(), HelperEvent::Reveal);
        assert!(s.revealed);
        assert_eq!(
            s.text(),
            "Press + below the list, then choose SkyStrike. Finder shows where it is."
        );

        s.set_kind(HelperKind::from_wire("screen"));
        assert!(!s.revealed);
        assert!(s.text().contains("See your screen"));

        s.on_access_update(HelperAccessState {
            input: AccessReadiness::from_wire("ready"),
            screen: AccessReadiness::from_wire("pending"),
        });
        assert_eq!(s.pips(), [true, false]);
        assert!(!s.access.all_ready());

        s.on_access_update(HelperAccessState {
            input: AccessReadiness::Ready,
            screen: AccessReadiness::Ready,
        });
        assert_eq!(s.pips(), [true, true]);
        assert!(s.access.all_ready());

        assert_eq!(s.on_later(), HelperEvent::Later);
    }

    #[test]
    fn helper_panel_and_ui_builders_render_headlessly() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let mut helper = HelperState::new(HelperKind::Ctl, UiPlatform::Mac);
        let mut toggle_on = true;
        let mut picked_choice = "local";
        let mut picked_seg = 1;

        for p in [&DARK, &LIGHT] {
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
                let radii = UiPlatform::Mac.radii();
                let events = show_helper_panel(ui, &mut helper, p);
                assert!(events.is_empty());

                for &icon in UiIcon::ALL {
                    icon_widget(ui, icon, 18.0, p.text);
                }
                let _ = btn(ui, ButtonKind::Primary, "Continue", true, radii, p);
                let _ = btn(ui, ButtonKind::Secondary, "Cancel", false, radii, p);
                let _ = btn(ui, ButtonKind::SmallPrimary, "OK", true, radii, p);
                let _ = btn(ui, ButtonKind::Link, "Skip", true, radii, p);
                let _ = two(
                    ui,
                    |ui, _| btn(ui, ButtonKind::Secondary, "Back", true, radii, p),
                    |ui, _| btn(ui, ButtonKind::Primary, "Next", true, radii, p),
                );
                let _ = round(ui, RoundKind::Default, "Settings", UiIcon::Gear, p);
                let _ = round(ui, RoundKind::Mic, "Talk", UiIcon::Mic, p);
                let _ = round(ui, RoundKind::Stop, "Stop", UiIcon::Stop, p);
                for st in [
                    StatusMark::Idle,
                    StatusMark::Go,
                    StatusMark::Ok,
                    StatusMark::No,
                ] {
                    status_mark_widget(ui, st, 20.0, p);
                }
                let _ = opens(
                    ui,
                    Id::new("test-opens"),
                    "Model",
                    Some("Default provider"),
                    Some("Auto"),
                    false,
                    radii,
                    p,
                );
                row(
                    ui,
                    "Status",
                    Some("Connected"),
                    Some("12 ms"),
                    Some(StatusMark::Ok),
                    p,
                );
                let _ = toggles(
                    ui,
                    Id::new("test-toggle"),
                    "Voice",
                    Some("Listen for wake word"),
                    &mut toggle_on,
                    true,
                    radii,
                    p,
                );
                let opts = [
                    ChoiceOption::new("local", "On this device")
                        .detail("Private")
                        .badge("Fast"),
                    ChoiceOption::new("cloud", "Cloud").disabled(true),
                ];
                if let Some(next) = choices(
                    ui,
                    Id::new("test-choices"),
                    "Mode",
                    &opts,
                    &picked_choice,
                    radii,
                    p,
                ) {
                    picked_choice = next;
                }
                if let Some(next) = segments(
                    ui,
                    Id::new("test-seg"),
                    "Placement",
                    &[(0, "Bar"), (1, "Dock"), (2, "Both")],
                    &picked_seg,
                    radii,
                    p,
                ) {
                    picked_seg = next;
                }
                tip(ui, "Saved locally", TipKind::Ok, p);
                safe(ui, "Never leaves your PC", false, p);
                caps(ui, &["Ctrl", "Shift", "Space"], true, radii, p);
            });
            out.textures_delta.clear();
        }
    }
}
