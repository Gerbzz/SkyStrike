//! Shared Freefall UI components rewritten in pure Rust `egui`.
//!
//! Clean-room port of `freefall/app/Sources/FreefallApp/Components.swift` with
//! design tokens from `FreefallClient/UI/Theme.swift` and `DropShape` geometry
//! from `FreefallClient/UI/BuddyViews.swift`:
//! - [`DropMark`]: The Drop brand mark (`DropShape` filled with the idle Canopy
//!   gradient and a 1 pt 90% white rim).
//! - [`Keycap`]: Monospaced 20 pt keycap badge with optional Canopy highlight.
//! - [`ModeSegments`] & [`InputModeExt`]: 4-way segmented control (`Dry-run`,
//!   `Background`, `Drive`, `Guide`) with white/surface active segment on a
//!   sunken track and Drive-mode gating tooltip.
//! - [`StepGlyph`] & [`StepStatus`]: 16 pt status indicator (`Done`, `Active`
//!   cosine-pulsing dot, `Waiting`, `Todo`, `Failed`).
//! - [`SectionHeader`] & [`FormHeader`]: Caption-styled headers with optional
//!   right-aligned trailing content.
//! - [`PrimaryButton`], [`SecondaryButton`], and [`LinkButton`]: Styled button
//!   widgets matching Freefall's heights, gradients, hairlines, and press states.
//! - [`CanopySwitch`]: Always-Canopy-tinted `32 × 19` capsule switch that stays
//!   vivid even in unfocused windows.
//! - [`format_duration`]: Compact duration formatter (`s`, `min`, `h`).

use std::f32::consts::FRAC_PI_2;

use egui::{
    Align, Align2, Color32, CornerRadius, CursorIcon, FontId, Id, Layout, Mesh, Pos2, Rect,
    Response, RichText, Sense, Shadow, Shape, Stroke, StrokeKind, Ui, Vec2, Widget, WidgetInfo,
    WidgetType,
};
use serde::{Deserialize, Serialize};
use skystrike_core::AgentMode;

use crate::theme::{Palette, font_body, font_mono, font_semibold, palette};

/// Default square size (pt) of [`DropMark`].
pub const DROP_MARK_DEFAULT_SIZE: f32 = 16.0;

/// Reference viewBox extent (pt) for Freefall's `DropShape` geometry.
pub const DROP_VIEWBOX_SIZE: f32 = 28.0;

/// Default number of arc segments used to tessellate `DropShape`'s circular lobe.
pub const DROP_SHAPE_ARC_SEGMENTS: usize = 24;

/// Fixed height (pt) of [`Keycap`].
pub const KEYCAP_HEIGHT: f32 = 20.0;

/// Horizontal inner padding (pt) of [`Keycap`].
pub const KEYCAP_PADDING_X: f32 = 6.0;

/// Corner radius (pt) of [`Keycap`].
pub const KEYCAP_CORNER_RADIUS: f32 = 5.0;

/// Border stroke width (pt) of a lit [`Keycap`].
pub const KEYCAP_STROKE_LIT: f32 = 1.5;

/// Border stroke width (pt) of an unlit [`Keycap`].
pub const KEYCAP_STROKE_DEFAULT: f32 = 0.5;

/// Fixed segment height (pt) inside [`ModeSegments`].
pub const MODE_SEGMENTS_HEIGHT: f32 = 24.0;

/// Spacing (pt) between adjacent segments in [`ModeSegments`].
pub const MODE_SEGMENTS_SPACING: f32 = 2.0;

/// Outer padding (pt) inside the sunken track of [`ModeSegments`].
pub const MODE_SEGMENTS_TRACK_PADDING: f32 = 2.0;

/// Corner radius (pt) of the sunken track in [`ModeSegments`].
pub const MODE_SEGMENTS_TRACK_RADIUS: f32 = 9.0;

/// Corner radius (pt) of the selected pill in [`ModeSegments`] (`Theme.Radius.segment`).
pub const MODE_SEGMENTS_SEGMENT_RADIUS: f32 = 7.0;

/// Help tooltip shown on the `Drive` segment when Drive mode is not allowed in Settings.
pub const DRIVE_DISABLED_HELP: &str = "Turn on Allow Drive mode in Settings first";

/// Square frame size (pt) of [`StepGlyph`].
pub const STEP_GLYPH_SIZE: f32 = 16.0;

/// Inner dot diameter (pt) for [`StepStatus::Active`].
pub const STEP_ACTIVE_DOT_DIAMETER: f32 = 6.0;

/// Angular frequency (rad/s) for the active step dot pulse (`0.5 + 0.5 * cos(time * 4)`).
pub const STEP_ACTIVE_PULSE_RAD_PER_SEC: f64 = 4.0;

/// Fixed height (pt) of [`PrimaryButton`] and [`SecondaryButton`].
pub const BUTTON_HEIGHT: f32 = 28.0;

/// Horizontal padding (pt) of [`PrimaryButton`] and [`SecondaryButton`].
pub const BUTTON_PADDING_X: f32 = 12.0;

/// Corner radius (pt) of [`PrimaryButton`] and [`SecondaryButton`] (`Theme.Radius.button`).
pub const BUTTON_CORNER_RADIUS: f32 = 7.0;

/// Pressed opacity multiplier for [`SecondaryButton`].
pub const SECONDARY_BUTTON_PRESSED_OPACITY: f32 = 0.7;

/// Pressed opacity multiplier for [`LinkButton`].
pub const LINK_BUTTON_PRESSED_OPACITY: f32 = 0.6;

/// Capsule width (pt) of [`CanopySwitch`].
pub const CANOPY_SWITCH_WIDTH: f32 = 32.0;

/// Capsule height (pt) of [`CanopySwitch`].
pub const CANOPY_SWITCH_HEIGHT: f32 = 19.0;

/// Knob diameter (pt) of [`CanopySwitch`].
pub const CANOPY_SWITCH_KNOB_SIZE: f32 = 17.0;

/// Inset padding (pt) between the capsule edge and the knob in [`CanopySwitch`].
pub const CANOPY_SWITCH_INSET: f32 = 1.0;

/// Animation duration (seconds) approximating Freefall's `Theme.Motion.snappy`.
pub const SNAPPY_ANIMATION_SECS: f32 = 0.22;

/// Canonical left-to-right order of execution modes in [`ModeSegments`].
pub const INPUT_MODE_ORDER: [AgentMode; 4] = [
    AgentMode::DryRun,
    AgentMode::Background,
    AgentMode::Drive,
    AgentMode::Guide,
];

/// Color tokens backing the Freefall shared components.
///
/// Use [`ComponentTokens::for_ui`] to harmonize automatically with SkyStrike's
/// active PWDS 2026 Dark-Studio / Light theme, or [`ComponentTokens::freefall`]
/// to use the literal hex tokens from Freefall's `Theme.Palette`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComponentTokens {
    pub canopy: Color32,
    pub canopy_hi: Color32,
    pub canopy_deep: Color32,
    pub canopy_soft: Color32,
    pub hold: Color32,
    pub cutaway: Color32,
    pub cutaway_soft: Color32,
    pub ink: Color32,
    pub ink2: Color32,
    pub ink3: Color32,
    pub hairline_strong: Color32,
    pub surface: Color32,
    pub surface_sunken: Color32,
    pub switch_off: Color32,
    pub drop_rim: Color32,
    pub button_shadow: Color32,
    pub segment_shadow: Color32,
    pub knob_shadow: Color32,
}

impl ComponentTokens {
    /// Exact light/dark color tokens ported from Freefall's `Theme.Palette`.
    pub const fn freefall(dark: bool) -> Self {
        if dark {
            Self {
                canopy: Color32::from_rgb(0xFF, 0x72, 0x46),
                canopy_hi: Color32::from_rgb(0xFF, 0x9C, 0x73),
                canopy_deep: Color32::from_rgb(0xF0, 0x58, 0x2B),
                canopy_soft: Color32::from_rgba_unmultiplied_const(0xFF, 0x72, 0x46, 41),
                hold: Color32::from_rgb(0xFF, 0xBB, 0x2E),
                cutaway: Color32::from_rgb(0xFF, 0x55, 0x77),
                cutaway_soft: Color32::from_rgba_unmultiplied_const(0xFF, 0x55, 0x77, 36),
                ink: Color32::from_rgb(0xF3, 0xF4, 0xF7),
                ink2: Color32::from_rgb(0xA4, 0xA9, 0xB5),
                ink3: Color32::from_rgb(0x6D, 0x73, 0x80),
                hairline_strong: Color32::from_rgba_unmultiplied_const(0xFF, 0xFF, 0xFF, 41),
                surface: Color32::from_rgb(0x1D, 0x1F, 0x26),
                surface_sunken: Color32::from_rgb(0x15, 0x17, 0x1C),
                switch_off: Color32::from_rgba_unmultiplied_const(0xF3, 0xF4, 0xF7, 31),
                drop_rim: Color32::from_rgba_unmultiplied_const(0xFF, 0xFF, 0xFF, 230),
                button_shadow: Color32::from_rgba_unmultiplied_const(0xFF, 0x72, 0x46, 89),
                segment_shadow: Color32::from_rgba_unmultiplied_const(0x00, 0x00, 0x00, 20),
                knob_shadow: Color32::from_rgba_unmultiplied_const(0x00, 0x00, 0x00, 51),
            }
        } else {
            Self {
                canopy: Color32::from_rgb(0xFF, 0x62, 0x33),
                canopy_hi: Color32::from_rgb(0xFF, 0x8F, 0x61),
                canopy_deep: Color32::from_rgb(0xE3, 0x4A, 0x1C),
                canopy_soft: Color32::from_rgba_unmultiplied_const(0xFF, 0x62, 0x33, 31),
                hold: Color32::from_rgb(0xF2, 0xA6, 0x00),
                cutaway: Color32::from_rgb(0xE3, 0x36, 0x5A),
                cutaway_soft: Color32::from_rgba_unmultiplied_const(0xE3, 0x36, 0x5A, 36),
                ink: Color32::from_rgb(0x15, 0x17, 0x1C),
                ink2: Color32::from_rgb(0x5A, 0x60, 0x6C),
                ink3: Color32::from_rgb(0x8C, 0x91, 0x9C),
                hairline_strong: Color32::from_rgba_unmultiplied_const(0x15, 0x17, 0x1C, 41),
                surface: Color32::WHITE,
                surface_sunken: Color32::from_rgb(0xF2, 0xF3, 0xF5),
                switch_off: Color32::from_rgba_unmultiplied_const(0x15, 0x17, 0x1C, 31),
                drop_rim: Color32::from_rgba_unmultiplied_const(0xFF, 0xFF, 0xFF, 230),
                button_shadow: Color32::from_rgba_unmultiplied_const(0xFF, 0x62, 0x33, 89),
                segment_shadow: Color32::from_rgba_unmultiplied_const(0x00, 0x00, 0x00, 20),
                knob_shadow: Color32::from_rgba_unmultiplied_const(0x00, 0x00, 0x00, 51),
            }
        }
    }

    /// Harmonized PWDS 2026 Strike Studio component tokens built from [`Palette`].
    pub const fn from_studio(pal: &Palette, dark: bool) -> Self {
        if dark {
            Self {
                canopy: pal.accent,
                canopy_hi: Color32::from_rgb(0xFF, 0x7E, 0x29),
                canopy_deep: Color32::from_rgb(0xC2, 0x41, 0x0C),
                canopy_soft: pal.accent_soft,
                hold: pal.warn_text,
                cutaway: pal.error_text,
                cutaway_soft: Color32::from_rgba_unmultiplied_const(0xF8, 0x71, 0x71, 36),
                ink: pal.text,
                ink2: pal.text_secondary,
                ink3: pal.weak_text,
                hairline_strong: Color32::from_rgba_unmultiplied_const(0xFF, 0xFF, 0xFF, 41),
                surface: pal.surface,
                surface_sunken: pal.canvas,
                switch_off: Color32::from_rgba_unmultiplied_const(0xF3, 0xF5, 0xF8, 31),
                drop_rim: Color32::from_rgba_unmultiplied_const(0xFF, 0xFF, 0xFF, 230),
                button_shadow: Color32::from_rgba_unmultiplied_const(0xF9, 0x73, 0x16, 89),
                segment_shadow: Color32::from_rgba_unmultiplied_const(0x00, 0x00, 0x00, 48),
                knob_shadow: Color32::from_rgba_unmultiplied_const(0x00, 0x00, 0x00, 56),
            }
        } else {
            Self {
                canopy: Color32::from_rgb(0xEA, 0x58, 0x0C),
                canopy_hi: Color32::from_rgb(0xF9, 0x73, 0x16),
                canopy_deep: pal.accent,
                canopy_soft: pal.accent_soft,
                hold: Color32::from_rgb(0xD9, 0x77, 0x06),
                cutaway: pal.error_text,
                cutaway_soft: Color32::from_rgba_unmultiplied_const(0xB9, 0x1C, 0x1C, 36),
                ink: pal.text,
                ink2: pal.text_secondary,
                ink3: pal.weak_text,
                hairline_strong: Color32::from_rgba_unmultiplied_const(0x11, 0x18, 0x27, 41),
                surface: pal.surface,
                surface_sunken: pal.panel,
                switch_off: Color32::from_rgba_unmultiplied_const(0x11, 0x18, 0x27, 31),
                drop_rim: Color32::from_rgba_unmultiplied_const(0xFF, 0xFF, 0xFF, 230),
                button_shadow: Color32::from_rgba_unmultiplied_const(0xEA, 0x58, 0x0C, 89),
                segment_shadow: Color32::from_rgba_unmultiplied_const(0x00, 0x00, 0x00, 20),
                knob_shadow: Color32::from_rgba_unmultiplied_const(0x00, 0x00, 0x00, 51),
            }
        }
    }

    /// Resolves studio tokens from the active `egui::Ui` dark/light visuals.
    pub fn for_ui(ui: &Ui) -> Self {
        let dark = ui.visuals().dark_mode;
        Self::from_studio(palette::for_dark(dark), dark)
    }
}

/// Linearly interpolates between two `Color32` colors in channel space.
pub fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let inv = 1.0 - t;
    Color32::from_rgba_premultiplied(
        (f32::from(a.r()) * inv + f32::from(b.r()) * t).round() as u8,
        (f32::from(a.g()) * inv + f32::from(b.g()) * t).round() as u8,
        (f32::from(a.b()) * inv + f32::from(b.b()) * t).round() as u8,
        (f32::from(a.a()) * inv + f32::from(b.a()) * t).round() as u8,
    )
}

/// Evaluates a 3-stop linear gradient (`c0` at `0.0`, `c1` at `0.5`, `c2` at `1.0`).
fn sample_gradient_3(c0: Color32, c1: Color32, c2: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    if t <= 0.5 {
        lerp_color(c0, c1, t * 2.0)
    } else {
        lerp_color(c1, c2, (t - 0.5) * 2.0)
    }
}

/// Computes the exact Freefall `DropShape` outline vertices inside `rect`.
///
/// In Freefall's `28 × 28` reference box, the Drop is a circle of radius `9`
/// centered at `(16, 16)` with two tangent lines meeting at the top-left hotspot
/// `(3, 3)`. The returned polygon is strictly convex and winds clockwise in
/// screen (`+X` right, `+Y` down) coordinates.
pub fn drop_shape_points(rect: Rect, arc_segments: usize) -> Vec<Pos2> {
    let steps = arc_segments.max(4);
    let k = rect.width().min(rect.height()) / DROP_VIEWBOX_SIZE;
    let origin_x = rect.min.x + (rect.width() - DROP_VIEWBOX_SIZE * k) * 0.5;
    let origin_y = rect.min.y + (rect.height() - DROP_VIEWBOX_SIZE * k) * 0.5;
    let pt = |x: f32, y: f32| Pos2::new(origin_x + x * k, origin_y + y * k);

    let center = pt(16.0, 16.0);
    let radius = 9.0 * k;
    let a0 = (7.34_f32 - 16.0).atan2(18.43 - 16.0);
    let a1 = (18.43_f32 - 16.0).atan2(7.34 - 16.0);

    let mut points = Vec::with_capacity(steps + 2);
    points.push(pt(3.0, 3.0));
    for i in 0..=steps {
        let frac = i as f32 / steps as f32;
        let angle = a0 + (a1 - a0) * frac;
        points.push(Pos2::new(
            center.x + radius * angle.cos(),
            center.y + radius * angle.sin(),
        ));
    }
    points
}

/// Paints [`DropMark`] directly onto `painter` inside `rect`.
///
/// Mirrors Swift's `DropMark`: `DropShape` filled with `Theme.Gradient.body(for: .idle)`
/// (top-leading `canopy_hi` -> `canopy` -> bottom-trailing `canopy_deep`) and
/// overlaid with a `1 pt` white stroke at `90%` opacity.
pub fn paint_drop_mark(painter: &egui::Painter, rect: Rect, tokens: &ComponentTokens) {
    if rect.width() <= 0.5 || rect.height() <= 0.5 {
        return;
    }
    let points = drop_shape_points(rect, DROP_SHAPE_ARC_SEGMENTS);
    if points.len() < 3 {
        return;
    }

    let w = rect.width().max(1.0);
    let h = rect.height().max(1.0);
    let grad_color = |p: Pos2| {
        let tx = ((p.x - rect.min.x) / w).clamp(0.0, 1.0);
        let ty = ((p.y - rect.min.y) / h).clamp(0.0, 1.0);
        sample_gradient_3(
            tokens.canopy_hi,
            tokens.canopy,
            tokens.canopy_deep,
            0.5 * (tx + ty),
        )
    };

    // DropShape is strictly convex; a triangle fan from its interior centroid
    // fills the exact teardrop with a smooth top-leading -> bottom-trailing gradient.
    let mut sum_x = 0.0_f32;
    let mut sum_y = 0.0_f32;
    for &p in &points {
        sum_x += p.x;
        sum_y += p.y;
    }
    let inv_n = 1.0 / points.len() as f32;
    let centroid = Pos2::new(sum_x * inv_n, sum_y * inv_n);

    let mut mesh = Mesh::default();
    mesh.vertices.reserve(points.len() + 1);
    mesh.indices.reserve(points.len() * 3);
    mesh.colored_vertex(centroid, grad_color(centroid));
    for &p in &points {
        mesh.colored_vertex(p, grad_color(p));
    }
    let n = points.len() as u32;
    for i in 0..n {
        let next = (i + 1) % n;
        mesh.add_triangle(0, 1 + i, 1 + next);
    }
    painter.add(mesh);
    painter.add(Shape::closed_line(
        points,
        Stroke::new(1.0, tokens.drop_rim),
    ));
}

/// The Drop as a brand mark (port of `DropMark`).
#[derive(Debug, Clone, Copy)]
pub struct DropMark {
    pub size: f32,
    pub tokens: Option<ComponentTokens>,
}

impl Default for DropMark {
    fn default() -> Self {
        Self::new(DROP_MARK_DEFAULT_SIZE)
    }
}

impl DropMark {
    /// Creates a Drop brand mark of `size × size` points.
    pub const fn new(size: f32) -> Self {
        Self { size, tokens: None }
    }

    /// Overrides the resolved [`ComponentTokens`].
    pub const fn tokens(mut self, tokens: ComponentTokens) -> Self {
        self.tokens = Some(tokens);
        self
    }

    /// Renders the brand mark and returns its layout response.
    pub fn show(self, ui: &mut Ui) -> Response {
        let size = if self.size.is_finite() && self.size > 0.0 {
            self.size
        } else {
            DROP_MARK_DEFAULT_SIZE
        };
        let (rect, response) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
        if ui.is_rect_visible(rect) {
            let tokens = self.tokens.unwrap_or_else(|| ComponentTokens::for_ui(ui));
            paint_drop_mark(ui.painter(), rect, &tokens);
        }
        response
    }
}

impl Widget for DropMark {
    fn ui(self, ui: &mut Ui) -> Response {
        self.show(ui)
    }
}

/// Convenience helper rendering a [`DropMark`] of `size × size` points.
pub fn drop_mark(ui: &mut Ui, size: f32) -> Response {
    DropMark::new(size).show(ui)
}

/// Compact monospaced keycap badge (port of `Keycap`).
#[derive(Debug, Clone, Copy)]
pub struct Keycap<'a> {
    pub text: &'a str,
    pub lit: bool,
    pub tokens: Option<ComponentTokens>,
}

impl<'a> Keycap<'a> {
    /// Creates an unlit keycap showing `text`.
    pub const fn new(text: &'a str) -> Self {
        Self {
            text,
            lit: false,
            tokens: None,
        }
    }

    /// Highlights the keycap border with Canopy (`1.5 pt`) when `lit` is `true`.
    pub const fn lit(mut self, lit: bool) -> Self {
        self.lit = lit;
        self
    }

    /// Overrides the resolved [`ComponentTokens`].
    pub const fn tokens(mut self, tokens: ComponentTokens) -> Self {
        self.tokens = Some(tokens);
        self
    }

    /// Renders the keycap (`20 pt` height, `6 pt` horizontal padding, `5 pt` radius).
    pub fn show(self, ui: &mut Ui) -> Response {
        let tokens = self.tokens.unwrap_or_else(|| ComponentTokens::for_ui(ui));
        let font = font_mono(11.0);
        let galley = ui
            .painter()
            .layout_no_wrap(self.text.to_owned(), font, tokens.ink2);
        let width = (galley.size().x + KEYCAP_PADDING_X * 2.0).max(KEYCAP_HEIGHT);
        let (rect, response) =
            ui.allocate_exact_size(Vec2::new(width, KEYCAP_HEIGHT), Sense::hover());

        if ui.is_rect_visible(rect) {
            let radius = CornerRadius::same(KEYCAP_CORNER_RADIUS as u8);
            let stroke = if self.lit {
                Stroke::new(KEYCAP_STROKE_LIT, tokens.canopy)
            } else {
                Stroke::new(KEYCAP_STROKE_DEFAULT, tokens.hairline_strong)
            };
            ui.painter()
                .rect(rect, radius, tokens.surface, stroke, StrokeKind::Inside);
            let text_pos = Pos2::new(
                rect.center().x - galley.size().x * 0.5,
                rect.center().y - galley.size().y * 0.5,
            );
            ui.painter().galley(text_pos, galley, tokens.ink2);
        }

        response
    }
}

impl Widget for Keycap<'_> {
    fn ui(self, ui: &mut Ui) -> Response {
        self.show(ui)
    }
}

/// Convenience helper rendering a [`Keycap`].
pub fn keycap(ui: &mut Ui, text: &str, lit: bool) -> Response {
    Keycap::new(text).lit(lit).show(ui)
}

/// Short UI label for an [`AgentMode`] (port of `extension InputMode { var title }`).
pub const fn input_mode_title(mode: AgentMode) -> &'static str {
    match mode {
        AgentMode::DryRun => "Dry-run",
        AgentMode::Background => "Background",
        AgentMode::Drive => "Drive",
        AgentMode::Guide => "Guide",
    }
}

/// Explanatory tooltip copy for an [`AgentMode`] (port of `extension InputMode { var note }`).
pub const fn input_mode_note(mode: AgentMode) -> &'static str {
    match mode {
        AgentMode::DryRun => "Shows what it would do. Nothing is clicked.",
        AgentMode::Background => {
            "Acts in your apps while you keep working. Your pointer stays put."
        }
        AgentMode::Drive => "Uses your real mouse and keyboard. Move to take over.",
        AgentMode::Guide => "Explains, points and draws. You do the clicking; it never acts.",
    }
}

/// Returns `true` when `mode` is disabled in [`ModeSegments`] (`Drive` while `!drive_allowed`).
pub const fn input_mode_is_disabled(mode: AgentMode, drive_allowed: bool) -> bool {
    matches!(mode, AgentMode::Drive) && !drive_allowed
}

/// Tooltip text for a segment in [`ModeSegments`], accounting for Drive-mode gating.
pub const fn input_mode_help(mode: AgentMode, drive_allowed: bool) -> &'static str {
    if input_mode_is_disabled(mode, drive_allowed) {
        DRIVE_DISABLED_HELP
    } else {
        input_mode_note(mode)
    }
}

/// Extension trait mirroring Freefall's `extension InputMode` directly on [`AgentMode`].
pub trait InputModeExt: Copy {
    /// All modes in canonical UI display order.
    fn all_modes() -> &'static [AgentMode];
    /// Short segmented-control title.
    fn title(self) -> &'static str;
    /// Explanatory description shown in tooltips.
    fn note(self) -> &'static str;
    /// Returns `true` when this mode cannot be selected under `drive_allowed`.
    fn is_disabled(self, drive_allowed: bool) -> bool;
    /// Context-aware help tooltip text.
    fn help_text(self, drive_allowed: bool) -> &'static str;
}

impl InputModeExt for AgentMode {
    fn all_modes() -> &'static [AgentMode] {
        &INPUT_MODE_ORDER
    }

    fn title(self) -> &'static str {
        input_mode_title(self)
    }

    fn note(self) -> &'static str {
        input_mode_note(self)
    }

    fn is_disabled(self, drive_allowed: bool) -> bool {
        input_mode_is_disabled(self, drive_allowed)
    }

    fn help_text(self, drive_allowed: bool) -> &'static str {
        input_mode_help(self, drive_allowed)
    }
}

/// Result returned by [`ModeSegments::show`].
#[derive(Debug)]
pub struct ModeSegmentsResponse {
    /// Combined response covering the full segmented track.
    pub response: Response,
    /// `true` if the user clicked an enabled segment different from the prior selection.
    pub changed: bool,
    /// Active mode after handling interaction.
    pub selected: AgentMode,
    /// Screen rectangles for `[DryRun, Background, Drive, Guide]`.
    pub segment_rects: [Rect; 4],
}

/// `Dry-run | Background | Drive | Guide` segmented control on a sunken track
/// (port of `ModeSegments`).
pub struct ModeSegments<'a> {
    pub mode: &'a mut AgentMode,
    pub drive_allowed: bool,
    pub id_salt: Option<Id>,
    pub reduce_motion: bool,
    pub tokens: Option<ComponentTokens>,
}

impl<'a> ModeSegments<'a> {
    /// Creates a 4-way mode segmented control bound to `mode`.
    pub fn new(mode: &'a mut AgentMode, drive_allowed: bool) -> Self {
        Self {
            mode,
            drive_allowed,
            id_salt: None,
            reduce_motion: false,
            tokens: None,
        }
    }

    /// Sets an explicit animation/state salt for multiple controls in the same panel.
    pub fn id_salt(mut self, id_salt: impl std::hash::Hash + std::fmt::Debug) -> Self {
        self.id_salt = Some(Id::new(id_salt));
        self
    }

    /// Disables sliding pill animation when Reduce Motion is enabled.
    pub const fn reduce_motion(mut self, reduce_motion: bool) -> Self {
        self.reduce_motion = reduce_motion;
        self
    }

    /// Overrides the resolved [`ComponentTokens`].
    pub const fn tokens(mut self, tokens: ComponentTokens) -> Self {
        self.tokens = Some(tokens);
        self
    }

    /// Renders the segmented control across the available width.
    pub fn show(self, ui: &mut Ui) -> ModeSegmentsResponse {
        let tokens = self.tokens.unwrap_or_else(|| ComponentTokens::for_ui(ui));
        let total_height = MODE_SEGMENTS_HEIGHT + MODE_SEGMENTS_TRACK_PADDING * 2.0;
        let total_width = ui.available_width().max(220.0);
        let (track_rect, mut track_resp) =
            ui.allocate_exact_size(Vec2::new(total_width, total_height), Sense::hover());

        let inner = track_rect.shrink(MODE_SEGMENTS_TRACK_PADDING);
        let count = INPUT_MODE_ORDER.len();
        let seg_w =
            ((inner.width() - MODE_SEGMENTS_SPACING * (count - 1) as f32) / count as f32).max(1.0);

        let mut segment_rects = [Rect::NOTHING; 4];
        for (idx, rect_slot) in segment_rects.iter_mut().enumerate() {
            let x = inner.min.x + idx as f32 * (seg_w + MODE_SEGMENTS_SPACING);
            *rect_slot = Rect::from_min_size(
                Pos2::new(x, inner.min.y),
                Vec2::new(seg_w, MODE_SEGMENTS_HEIGHT),
            );
        }

        let base_id = self
            .id_salt
            .unwrap_or_else(|| track_resp.id.with("mode_segments"));
        let mut changed = false;

        // First pass: register interactions so the selection updates immediately on click.
        let mut hovered_idx = None;
        for (idx, &candidate) in INPUT_MODE_ORDER.iter().enumerate() {
            let disabled = input_mode_is_disabled(candidate, self.drive_allowed);
            let sense = if disabled {
                Sense::hover()
            } else {
                Sense::click()
            };
            let seg_id = base_id.with(idx);
            let mut resp = ui.interact(segment_rects[idx], seg_id, sense);
            let selected = *self.mode == candidate;
            resp.widget_info(|| {
                WidgetInfo::selected(
                    WidgetType::SelectableLabel,
                    !disabled,
                    selected,
                    input_mode_title(candidate),
                )
            });
            if !disabled {
                resp = resp.on_hover_cursor(CursorIcon::PointingHand);
            }
            if !disabled && resp.clicked() && *self.mode != candidate {
                *self.mode = candidate;
                changed = true;
                track_resp.mark_changed();
            }
            if resp.hovered() {
                hovered_idx = Some(idx);
            }
            let _ = resp.on_hover_text(input_mode_help(candidate, self.drive_allowed));
        }

        let active_idx = INPUT_MODE_ORDER
            .iter()
            .position(|&m| m == *self.mode)
            .unwrap_or(0);
        let animated_pos = if self.reduce_motion {
            active_idx as f32
        } else {
            ui.ctx().animate_value_with_time(
                base_id.with("pill_pos"),
                active_idx as f32,
                SNAPPY_ANIMATION_SECS,
            )
        };

        if ui.is_rect_visible(track_rect) {
            let painter = ui.painter();
            painter.rect_filled(
                track_rect,
                CornerRadius::same(MODE_SEGMENTS_TRACK_RADIUS as u8),
                tokens.surface_sunken,
            );

            // Paint the sliding selected segment pill with subtle 1 pt downward shadow.
            let pill_x = inner.min.x + animated_pos * (seg_w + MODE_SEGMENTS_SPACING);
            let pill_rect = Rect::from_min_size(
                Pos2::new(pill_x, inner.min.y),
                Vec2::new(seg_w, MODE_SEGMENTS_HEIGHT),
            );
            let pill_radius = CornerRadius::same(MODE_SEGMENTS_SEGMENT_RADIUS as u8);
            let shadow = Shadow {
                offset: [0, 1],
                blur: 2,
                spread: 0,
                color: tokens.segment_shadow,
            };
            painter.add(shadow.as_shape(pill_rect, pill_radius));
            painter.rect_filled(pill_rect, pill_radius, tokens.surface);

            for (idx, &candidate) in INPUT_MODE_ORDER.iter().enumerate() {
                let seg_rect = segment_rects[idx];
                let disabled = input_mode_is_disabled(candidate, self.drive_allowed);
                let selected = *self.mode == candidate;
                if hovered_idx == Some(idx) && !selected && !disabled {
                    painter.rect_filled(
                        seg_rect,
                        pill_radius,
                        Color32::from_rgba_unmultiplied(
                            tokens.ink.r(),
                            tokens.ink.g(),
                            tokens.ink.b(),
                            14,
                        ),
                    );
                }
                let font = if selected {
                    font_semibold(12.0)
                } else {
                    font_body(12.0)
                };
                let color = if disabled { tokens.ink3 } else { tokens.ink };
                painter.text(
                    seg_rect.center(),
                    Align2::CENTER_CENTER,
                    input_mode_title(candidate),
                    font,
                    color,
                );
            }
        }

        ModeSegmentsResponse {
            response: track_resp,
            changed,
            selected: *self.mode,
            segment_rects,
        }
    }
}

/// Convenience helper rendering [`ModeSegments`].
pub fn mode_segments(
    ui: &mut Ui,
    mode: &mut AgentMode,
    drive_allowed: bool,
) -> ModeSegmentsResponse {
    ModeSegments::new(mode, drive_allowed).show(ui)
}

/// Execution status of a single step or task (port of `Step.Status`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    Done,
    Active,
    Waiting,
    #[default]
    Todo,
    Failed,
}

impl StepStatus {
    /// All five step statuses in Freefall's canonical declaration order.
    pub const ALL: [Self; 5] = [
        Self::Done,
        Self::Active,
        Self::Waiting,
        Self::Todo,
        Self::Failed,
    ];

    /// Returns `true` when this status pulses continuously over time.
    pub const fn is_animated(self) -> bool {
        matches!(self, Self::Active)
    }
}

/// Computes the cosine pulse opacity (`0.5 + 0.5 * cos(time * 4)`) for [`StepStatus::Active`].
///
/// Returns `1.0` when `reduce_motion` is `true` or `time_sec` is non-finite.
pub fn active_pulse_opacity(time_sec: f64, reduce_motion: bool) -> f32 {
    if reduce_motion || !time_sec.is_finite() {
        return 1.0;
    }
    (0.5 + 0.5 * (time_sec * STEP_ACTIVE_PULSE_RAD_PER_SEC).cos()).clamp(0.0, 1.0) as f32
}

/// Paints Freefall's `16 pt` [`StepGlyph`] centered inside `rect`.
pub fn paint_step_glyph(
    painter: &egui::Painter,
    rect: Rect,
    status: StepStatus,
    time_sec: f64,
    reduce_motion: bool,
    tokens: &ComponentTokens,
) {
    let side = rect.width().min(rect.height());
    if side <= 0.5 {
        return;
    }
    let scale = side / STEP_GLYPH_SIZE;
    let center = rect.center();
    let outer_r = 8.0 * scale;

    match status {
        StepStatus::Done => {
            painter.circle_filled(center, outer_r, tokens.canopy_soft);
            let pts = vec![
                center + Vec2::new(-3.0 * scale, 0.2 * scale),
                center + Vec2::new(-0.8 * scale, 2.5 * scale),
                center + Vec2::new(3.3 * scale, -2.3 * scale),
            ];
            painter.add(Shape::line(pts, Stroke::new(1.7 * scale, tokens.canopy)));
        }
        StepStatus::Active => {
            painter.circle_filled(center, outer_r, tokens.canopy_soft);
            let opacity = active_pulse_opacity(time_sec, reduce_motion);
            let dot_r = (STEP_ACTIVE_DOT_DIAMETER * 0.5) * scale;
            painter.circle_filled(center, dot_r, tokens.canopy.gamma_multiply(opacity));
        }
        StepStatus::Waiting => {
            // `Circle().stroke(P.hold, lineWidth: 2).padding(2)` in a 16 pt box.
            let stroke_w = 2.0 * scale;
            let ring_r = (outer_r - 2.0 * scale - stroke_w * 0.5).max(1.0);
            painter.circle_stroke(center, ring_r, Stroke::new(stroke_w, tokens.hold));
        }
        StepStatus::Todo => {
            // `Circle().stroke(P.ink3, lineWidth: 1).padding(1.5)` in a 16 pt box.
            let stroke_w = 1.0 * scale;
            let ring_r = (outer_r - 1.5 * scale - stroke_w * 0.5).max(1.0);
            painter.circle_stroke(center, ring_r, Stroke::new(stroke_w, tokens.ink3));
        }
        StepStatus::Failed => {
            painter.circle_filled(center, outer_r, tokens.cutaway_soft);
            let arm = 2.5 * scale;
            let stroke = Stroke::new(1.6 * scale, tokens.cutaway);
            painter.line_segment(
                [center + Vec2::new(-arm, -arm), center + Vec2::new(arm, arm)],
                stroke,
            );
            painter.line_segment(
                [center + Vec2::new(arm, -arm), center + Vec2::new(-arm, arm)],
                stroke,
            );
        }
    }
}

/// `16 pt` status glyph for a step or task (port of `StepGlyph`).
#[derive(Debug, Clone, Copy)]
pub struct StepGlyph {
    pub status: StepStatus,
    pub time_sec: f64,
    pub reduce_motion: bool,
    pub tokens: Option<ComponentTokens>,
}

impl StepGlyph {
    /// Creates a `16 pt` status glyph at `time_sec = 0.0`.
    pub const fn new(status: StepStatus) -> Self {
        Self {
            status,
            time_sec: 0.0,
            reduce_motion: false,
            tokens: None,
        }
    }

    /// Sets the animation timestamp (seconds) driving [`StepStatus::Active`]'s pulse.
    pub const fn time(mut self, time_sec: f64) -> Self {
        self.time_sec = time_sec;
        self
    }

    /// Disables pulsing when Reduce Motion is enabled.
    pub const fn reduce_motion(mut self, reduce_motion: bool) -> Self {
        self.reduce_motion = reduce_motion;
        self
    }

    /// Overrides the resolved [`ComponentTokens`].
    pub const fn tokens(mut self, tokens: ComponentTokens) -> Self {
        self.tokens = Some(tokens);
        self
    }

    /// Renders the `16 × 16` status glyph.
    pub fn show(self, ui: &mut Ui) -> Response {
        let (rect, response) = ui.allocate_exact_size(Vec2::splat(STEP_GLYPH_SIZE), Sense::hover());
        if ui.is_rect_visible(rect) {
            let tokens = self.tokens.unwrap_or_else(|| ComponentTokens::for_ui(ui));
            paint_step_glyph(
                ui.painter(),
                rect,
                self.status,
                self.time_sec,
                self.reduce_motion,
                &tokens,
            );
        }
        response
    }
}

impl Widget for StepGlyph {
    fn ui(self, ui: &mut Ui) -> Response {
        self.show(ui)
    }
}

/// Convenience helper rendering a [`StepGlyph`].
pub fn step_glyph(ui: &mut Ui, status: StepStatus, time_sec: f64) -> Response {
    StepGlyph::new(status).time(time_sec).show(ui)
}

/// Caption font (`11 pt` medium/semibold) matching `Theme.Typography.caption`.
fn caption_font() -> FontId {
    font_semibold(11.0)
}

/// Section header row with muted caption label (port of `SectionHeader`).
#[derive(Debug, Clone, Copy)]
pub struct SectionHeader<'a> {
    pub text: &'a str,
    pub tokens: Option<ComponentTokens>,
}

impl<'a> SectionHeader<'a> {
    /// Creates a section header showing `text`.
    pub const fn new(text: &'a str) -> Self {
        Self { text, tokens: None }
    }

    /// Overrides the resolved [`ComponentTokens`].
    pub const fn tokens(mut self, tokens: ComponentTokens) -> Self {
        self.tokens = Some(tokens);
        self
    }

    /// Renders the header without trailing content.
    pub fn show(self, ui: &mut Ui) -> Response {
        let (response, ()) = self.show_with_trailing(ui, |_| {});
        response
    }

    /// Renders the header with a right-aligned trailing slot (`HStack { Text; Spacer; trailing }`).
    pub fn show_with_trailing<R>(
        self,
        ui: &mut Ui,
        add_trailing: impl FnOnce(&mut Ui) -> R,
    ) -> (Response, R) {
        let tokens = self.tokens.unwrap_or_else(|| ComponentTokens::for_ui(ui));
        let mut trailing_out = None;
        let inner = ui.horizontal(|ui| {
            ui.label(
                RichText::new(self.text)
                    .font(caption_font())
                    .color(tokens.ink3),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                trailing_out = Some(add_trailing(ui));
            });
        });
        (
            inner.response,
            trailing_out.expect("trailing closure always runs"),
        )
    }
}

impl Widget for SectionHeader<'_> {
    fn ui(self, ui: &mut Ui) -> Response {
        self.show(ui)
    }
}

/// Convenience helper rendering a [`SectionHeader`].
pub fn section_header(ui: &mut Ui, text: &str) -> Response {
    SectionHeader::new(text).show(ui)
}

/// Convenience helper rendering a [`SectionHeader`] with a right-aligned trailing slot.
pub fn section_header_with_trailing<R>(
    ui: &mut Ui,
    text: &str,
    add_trailing: impl FnOnce(&mut Ui) -> R,
) -> (Response, R) {
    SectionHeader::new(text).show_with_trailing(ui, add_trailing)
}

/// Tessellates a rounded rectangle perimeter (clockwise in screen coordinates)
/// and fills it with a smooth top-to-bottom linear gradient mesh.
fn paint_rounded_rect_vgradient(
    painter: &egui::Painter,
    rect: Rect,
    radius: f32,
    top_color: Color32,
    bottom_color: Color32,
) {
    if rect.width() <= 0.5 || rect.height() <= 0.5 {
        return;
    }
    let r = radius.clamp(0.0, rect.width().min(rect.height()) * 0.5);
    const CORNER_STEPS: usize = 6;
    const RING_LEN: usize = 4 * (CORNER_STEPS + 1);
    let corners = [
        (Pos2::new(rect.max.x - r, rect.min.y + r), -FRAC_PI_2, 0.0),
        (Pos2::new(rect.max.x - r, rect.max.y - r), 0.0, FRAC_PI_2),
        (
            Pos2::new(rect.min.x + r, rect.max.y - r),
            FRAC_PI_2,
            std::f32::consts::PI,
        ),
        (
            Pos2::new(rect.min.x + r, rect.min.y + r),
            std::f32::consts::PI,
            std::f32::consts::PI + FRAC_PI_2,
        ),
    ];

    let mut ring = [Pos2::ZERO; RING_LEN];
    let mut ring_idx = 0;
    for (center, start_a, end_a) in corners {
        for i in 0..=CORNER_STEPS {
            let frac = i as f32 / CORNER_STEPS as f32;
            let a = start_a + (end_a - start_a) * frac;
            ring[ring_idx] = Pos2::new(center.x + r * a.cos(), center.y + r * a.sin());
            ring_idx += 1;
        }
    }

    let h = rect.height().max(1.0);
    let color_at_y = |y: f32| {
        let t = ((y - rect.min.y) / h).clamp(0.0, 1.0);
        lerp_color(top_color, bottom_color, t)
    };

    let center = rect.center();
    let mut mesh = Mesh::default();
    mesh.vertices.reserve(RING_LEN + 1);
    mesh.indices.reserve(RING_LEN * 3);
    mesh.colored_vertex(center, color_at_y(center.y));
    for &p in &ring {
        mesh.colored_vertex(p, color_at_y(p.y));
    }
    let n = RING_LEN as u32;
    for i in 0..n {
        let next = (i + 1) % n;
        mesh.add_triangle(0, 1 + i, 1 + next);
    }
    painter.add(mesh);
}

/// Primary Canopy gradient CTA button (port of `PrimaryButton`).
#[derive(Debug, Clone, Copy)]
pub struct PrimaryButton<'a> {
    pub label: &'a str,
    pub tokens: Option<ComponentTokens>,
}

impl<'a> PrimaryButton<'a> {
    /// Creates a primary button with `label`.
    pub const fn new(label: &'a str) -> Self {
        Self {
            label,
            tokens: None,
        }
    }

    /// Overrides the resolved [`ComponentTokens`].
    pub const fn tokens(mut self, tokens: ComponentTokens) -> Self {
        self.tokens = Some(tokens);
        self
    }

    /// Renders the `28 pt` Canopy gradient button with drop shadow.
    pub fn show(self, ui: &mut Ui) -> Response {
        let tokens = self.tokens.unwrap_or_else(|| ComponentTokens::for_ui(ui));
        let font = font_semibold(12.5);
        let galley = ui
            .painter()
            .layout_no_wrap(self.label.to_owned(), font, Color32::WHITE);
        let width = (galley.size().x + BUTTON_PADDING_X * 2.0).max(BUTTON_HEIGHT);
        let (rect, response) =
            ui.allocate_exact_size(Vec2::new(width, BUTTON_HEIGHT), Sense::click());
        response
            .widget_info(|| WidgetInfo::labeled(WidgetType::Button, ui.is_enabled(), self.label));
        let response = response.on_hover_cursor(CursorIcon::PointingHand);

        if ui.is_rect_visible(rect) {
            let pressed = response.is_pointer_button_down_on();
            let radius = CornerRadius::same(BUTTON_CORNER_RADIUS as u8);
            let shadow = Shadow {
                offset: [0, 2],
                blur: 4,
                spread: 0,
                color: tokens.button_shadow,
            };
            ui.painter().add(shadow.as_shape(rect, radius));

            let bottom = if pressed {
                tokens.canopy_deep
            } else {
                tokens.canopy
            };
            paint_rounded_rect_vgradient(
                ui.painter(),
                rect,
                BUTTON_CORNER_RADIUS,
                tokens.canopy_hi,
                bottom,
            );

            let text_pos = Pos2::new(
                rect.center().x - galley.size().x * 0.5,
                rect.center().y - galley.size().y * 0.5,
            );
            ui.painter().galley(text_pos, galley, Color32::WHITE);
        }

        response
    }
}

impl Widget for PrimaryButton<'_> {
    fn ui(self, ui: &mut Ui) -> Response {
        self.show(ui)
    }
}

/// Convenience helper rendering a [`PrimaryButton`].
pub fn primary_button(ui: &mut Ui, label: &str) -> Response {
    PrimaryButton::new(label).show(ui)
}

/// Secondary hairline surface button (port of `SecondaryButton`).
#[derive(Debug, Clone, Copy)]
pub struct SecondaryButton<'a> {
    pub label: &'a str,
    pub tokens: Option<ComponentTokens>,
}

impl<'a> SecondaryButton<'a> {
    /// Creates a secondary button with `label`.
    pub const fn new(label: &'a str) -> Self {
        Self {
            label,
            tokens: None,
        }
    }

    /// Overrides the resolved [`ComponentTokens`].
    pub const fn tokens(mut self, tokens: ComponentTokens) -> Self {
        self.tokens = Some(tokens);
        self
    }

    /// Renders the `28 pt` surface button with `0.5 pt` hairline border and `0.7` press opacity.
    pub fn show(self, ui: &mut Ui) -> Response {
        let tokens = self.tokens.unwrap_or_else(|| ComponentTokens::for_ui(ui));
        let font = font_body(12.5);
        let measured = ui
            .painter()
            .layout_no_wrap(self.label.to_owned(), font.clone(), tokens.ink);
        let width = (measured.size().x + BUTTON_PADDING_X * 2.0).max(BUTTON_HEIGHT);
        let (rect, response) =
            ui.allocate_exact_size(Vec2::new(width, BUTTON_HEIGHT), Sense::click());
        response
            .widget_info(|| WidgetInfo::labeled(WidgetType::Button, ui.is_enabled(), self.label));
        let response = response.on_hover_cursor(CursorIcon::PointingHand);

        if ui.is_rect_visible(rect) {
            let pressed = response.is_pointer_button_down_on();
            let opacity = if pressed {
                SECONDARY_BUTTON_PRESSED_OPACITY
            } else {
                1.0
            };
            let fill = tokens.surface.gamma_multiply(opacity);
            let border = tokens.hairline_strong.gamma_multiply(opacity);
            let fg = tokens.ink.gamma_multiply(opacity);

            ui.painter().rect(
                rect,
                CornerRadius::same(BUTTON_CORNER_RADIUS as u8),
                fill,
                Stroke::new(0.5, border),
                StrokeKind::Inside,
            );
            let galley = if pressed {
                ui.painter().layout_no_wrap(self.label.to_owned(), font, fg)
            } else {
                measured
            };
            let text_pos = Pos2::new(
                rect.center().x - galley.size().x * 0.5,
                rect.center().y - galley.size().y * 0.5,
            );
            ui.painter().galley(text_pos, galley, fg);
        }

        response
    }
}

impl Widget for SecondaryButton<'_> {
    fn ui(self, ui: &mut Ui) -> Response {
        self.show(ui)
    }
}

/// Convenience helper rendering a [`SecondaryButton`].
pub fn secondary_button(ui: &mut Ui, label: &str) -> Response {
    SecondaryButton::new(label).show(ui)
}

/// Frameless text link button (port of `LinkButton`).
#[derive(Debug, Clone, Copy)]
pub struct LinkButton<'a> {
    pub label: &'a str,
    pub color: Option<Color32>,
    pub tokens: Option<ComponentTokens>,
}

impl<'a> LinkButton<'a> {
    /// Creates a frameless link button defaulting to `tokens.ink2`.
    pub const fn new(label: &'a str) -> Self {
        Self {
            label,
            color: None,
            tokens: None,
        }
    }

    /// Sets an explicit foreground color (mirroring `LinkButton(color:)`).
    pub const fn color(mut self, color: Color32) -> Self {
        self.color = Some(color);
        self
    }

    /// Overrides the resolved [`ComponentTokens`].
    pub const fn tokens(mut self, tokens: ComponentTokens) -> Self {
        self.tokens = Some(tokens);
        self
    }

    /// Renders the callout-sized (`12 pt`) link button with `0.6` press opacity.
    pub fn show(self, ui: &mut Ui) -> Response {
        let tokens = self.tokens.unwrap_or_else(|| ComponentTokens::for_ui(ui));
        let base_color = self.color.unwrap_or(tokens.ink2);
        let font = font_body(12.0);
        let measured = ui
            .painter()
            .layout_no_wrap(self.label.to_owned(), font.clone(), base_color);
        let (rect, response) = ui.allocate_exact_size(measured.size(), Sense::click());
        response.widget_info(|| WidgetInfo::labeled(WidgetType::Link, ui.is_enabled(), self.label));
        let response = response.on_hover_cursor(CursorIcon::PointingHand);

        if ui.is_rect_visible(rect) {
            let (fg, galley) = if response.is_pointer_button_down_on() {
                let fg = base_color.gamma_multiply(LINK_BUTTON_PRESSED_OPACITY);
                let galley = ui.painter().layout_no_wrap(self.label.to_owned(), font, fg);
                (fg, galley)
            } else {
                (base_color, measured)
            };
            ui.painter().galley(rect.min, galley, fg);
        }

        response
    }
}

impl Widget for LinkButton<'_> {
    fn ui(self, ui: &mut Ui) -> Response {
        self.show(ui)
    }
}

/// Convenience helper rendering a [`LinkButton`].
pub fn link_button(ui: &mut Ui, label: &str, color: Option<Color32>) -> Response {
    let mut btn = LinkButton::new(label);
    if let Some(c) = color {
        btn = btn.color(c);
    }
    btn.show(ui)
}

/// Capsule switch tinted Canopy in every window state (port of `CanopySwitch`).
///
/// Unlike native OS switches that desaturate in inactive windows, `CanopySwitch`
/// always renders its active track in `tokens.canopy` so "on" never reads as "off".
pub struct CanopySwitch<'a> {
    pub on: &'a mut bool,
    pub label: Option<&'a str>,
    pub reduce_motion: bool,
    pub tokens: Option<ComponentTokens>,
}

impl<'a> CanopySwitch<'a> {
    /// Creates a standalone `32 × 19` Canopy switch bound to `on`.
    pub fn new(on: &'a mut bool) -> Self {
        Self {
            on,
            label: None,
            reduce_motion: false,
            tokens: None,
        }
    }

    /// Pairs the switch with a left-aligned label (`HStack { label; Spacer; switch }`).
    pub fn with_label(mut self, label: &'a str) -> Self {
        self.label = Some(label);
        self
    }

    /// Disables the knob glide animation when Reduce Motion is enabled.
    pub const fn reduce_motion(mut self, reduce_motion: bool) -> Self {
        self.reduce_motion = reduce_motion;
        self
    }

    /// Overrides the resolved [`ComponentTokens`].
    pub const fn tokens(mut self, tokens: ComponentTokens) -> Self {
        self.tokens = Some(tokens);
        self
    }

    /// Renders the switch (or labeled row) and returns the toggle's [`Response`].
    pub fn show(self, ui: &mut Ui) -> Response {
        let tokens = self.tokens.unwrap_or_else(|| ComponentTokens::for_ui(ui));
        if let Some(label_text) = self.label {
            let mut toggle_resp = None;
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(label_text)
                        .font(font_body(13.0))
                        .color(tokens.ink),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    toggle_resp = Some(show_canopy_switch_capsule(
                        ui,
                        self.on,
                        label_text,
                        self.reduce_motion,
                        &tokens,
                    ));
                });
            });
            toggle_resp.expect("switch capsule always rendered")
        } else {
            show_canopy_switch_capsule(ui, self.on, "", self.reduce_motion, &tokens)
        }
    }
}

impl Widget for CanopySwitch<'_> {
    fn ui(self, ui: &mut Ui) -> Response {
        self.show(ui)
    }
}

fn show_canopy_switch_capsule(
    ui: &mut Ui,
    on: &mut bool,
    accessible_label: &str,
    reduce_motion: bool,
    tokens: &ComponentTokens,
) -> Response {
    let (rect, mut response) = ui.allocate_exact_size(
        Vec2::new(CANOPY_SWITCH_WIDTH, CANOPY_SWITCH_HEIGHT),
        Sense::click(),
    );
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    response.widget_info(|| {
        WidgetInfo::selected(WidgetType::Checkbox, ui.is_enabled(), *on, accessible_label)
    });
    let response = response.on_hover_cursor(CursorIcon::PointingHand);

    let how_on = if reduce_motion {
        if *on { 1.0 } else { 0.0 }
    } else {
        ui.ctx()
            .animate_bool_with_time(response.id, *on, SNAPPY_ANIMATION_SECS)
    };

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let capsule_r = CornerRadius::same((CANOPY_SWITCH_HEIGHT * 0.5).ceil() as u8);
        let track_color = lerp_color(tokens.switch_off, tokens.canopy, how_on);
        painter.rect_filled(rect, capsule_r, track_color);

        let knob_r = CANOPY_SWITCH_KNOB_SIZE * 0.5;
        let min_x = rect.min.x + CANOPY_SWITCH_INSET + knob_r;
        let max_x = rect.max.x - CANOPY_SWITCH_INSET - knob_r;
        let knob_center = Pos2::new(min_x + (max_x - min_x) * how_on, rect.center().y);

        // Subtle drop shadow matching `.shadow(color: .black.opacity(0.2), radius: 1, y: 0.5)`.
        painter.circle_filled(
            knob_center + Vec2::new(0.0, 0.5),
            knob_r + 0.5,
            tokens.knob_shadow,
        );
        painter.circle_filled(knob_center, knob_r, Color32::WHITE);
    }

    response
}

/// Convenience helper rendering a standalone [`CanopySwitch`].
pub fn canopy_switch(ui: &mut Ui, on: &mut bool) -> Response {
    CanopySwitch::new(on).show(ui)
}

/// Convenience helper rendering a labeled [`CanopySwitch`] row (`label` + spacer + switch).
pub fn canopy_switch_row(ui: &mut Ui, label: &str, on: &mut bool) -> Response {
    CanopySwitch::new(on).with_label(label).show(ui)
}

/// Muted caption form section header (port of `FormHeader`).
#[derive(Debug, Clone, Copy)]
pub struct FormHeader<'a> {
    pub text: &'a str,
    pub tokens: Option<ComponentTokens>,
}

impl<'a> FormHeader<'a> {
    /// Creates a form header showing `text`.
    pub const fn new(text: &'a str) -> Self {
        Self { text, tokens: None }
    }

    /// Overrides the resolved [`ComponentTokens`].
    pub const fn tokens(mut self, tokens: ComponentTokens) -> Self {
        self.tokens = Some(tokens);
        self
    }

    /// Renders the caption-styled form header.
    pub fn show(self, ui: &mut Ui) -> Response {
        let tokens = self.tokens.unwrap_or_else(|| ComponentTokens::for_ui(ui));
        ui.label(
            RichText::new(self.text)
                .font(caption_font())
                .color(tokens.ink3),
        )
    }
}

impl Widget for FormHeader<'_> {
    fn ui(self, ui: &mut Ui) -> Response {
        self.show(ui)
    }
}

/// Convenience helper rendering a [`FormHeader`].
pub fn form_header(ui: &mut Ui, text: &str) -> Response {
    FormHeader::new(text).show(ui)
}

/// Formats an elapsed duration in seconds into compact human copy (port of `formatDuration`).
///
/// - `< 10 s` -> `"%.1f s"` (e.g. `"0.0 s"`, `"4.2 s"`)
/// - `10 ..< 60 s` -> `"%.0f s"` (e.g. `"10 s"`, `"45 s"`)
/// - `60 ..< 3600 s` -> `"%.0f min"` (e.g. `"1 min"`, `"12 min"`)
/// - `>= 3600 s` -> `"%.0f h"` (e.g. `"1 h"`, `"3 h"`)
///
/// Negative or non-finite values clamp safely to `"0.0 s"`.
pub fn format_duration(seconds: f64) -> String {
    if !seconds.is_finite() || seconds <= 0.0 {
        return "0.0 s".to_owned();
    }
    if seconds < 10.0 {
        format!("{seconds:.1} s")
    } else if seconds < 60.0 {
        format!("{seconds:.0} s")
    } else if seconds < 3600.0 {
        format!("{:.0} min", seconds / 60.0)
    } else {
        format!("{:.0} h", seconds / 3600.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::apply_studio_visuals;

    fn run_pass(ctx: &egui::Context, events: Vec<egui::Event>, f: impl FnMut(&mut Ui)) {
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(480.0, 640.0))),
                events,
                ..Default::default()
            },
            f,
        );
        out.textures_delta.clear();
    }

    fn click_events(pos: Pos2) -> Vec<egui::Event> {
        vec![
            egui::Event::PointerMoved(pos),
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            },
        ]
    }

    #[test]
    fn format_duration_matches_freefall_bands_and_guards_non_finite() {
        assert_eq!(format_duration(0.0), "0.0 s");
        assert_eq!(format_duration(-2.5), "0.0 s");
        assert_eq!(format_duration(f64::NAN), "0.0 s");
        assert_eq!(format_duration(f64::INFINITY), "0.0 s");
        assert_eq!(format_duration(f64::NEG_INFINITY), "0.0 s");
        assert_eq!(format_duration(0.45), "0.5 s");
        assert_eq!(format_duration(9.94), "9.9 s");
        assert_eq!(format_duration(10.0), "10 s");
        assert_eq!(format_duration(59.4), "59 s");
        assert_eq!(format_duration(60.0), "1 min");
        assert_eq!(format_duration(90.0), "2 min");
        assert_eq!(format_duration(3599.0), "60 min");
        assert_eq!(format_duration(3600.0), "1 h");
        assert_eq!(format_duration(7200.0), "2 h");
    }

    #[test]
    fn input_mode_metadata_and_drive_gating_match_swift() {
        assert_eq!(
            AgentMode::all_modes(),
            &[
                AgentMode::DryRun,
                AgentMode::Background,
                AgentMode::Drive,
                AgentMode::Guide,
            ]
        );
        assert_eq!(AgentMode::DryRun.title(), "Dry-run");
        assert_eq!(AgentMode::Background.title(), "Background");
        assert_eq!(AgentMode::Drive.title(), "Drive");
        assert_eq!(AgentMode::Guide.title(), "Guide");

        assert_eq!(
            AgentMode::DryRun.note(),
            "Shows what it would do. Nothing is clicked."
        );
        assert_eq!(
            AgentMode::Background.note(),
            "Acts in your apps while you keep working. Your pointer stays put."
        );
        assert_eq!(
            AgentMode::Drive.note(),
            "Uses your real mouse and keyboard. Move to take over."
        );
        assert_eq!(
            AgentMode::Guide.note(),
            "Explains, points and draws. You do the clicking; it never acts."
        );

        assert!(AgentMode::Drive.is_disabled(false));
        assert!(!AgentMode::Drive.is_disabled(true));
        assert!(!AgentMode::DryRun.is_disabled(false));
        assert!(!AgentMode::Background.is_disabled(false));
        assert!(!AgentMode::Guide.is_disabled(false));

        assert_eq!(AgentMode::Drive.help_text(false), DRIVE_DISABLED_HELP);
        assert_eq!(AgentMode::Drive.help_text(true), AgentMode::Drive.note());
        assert_eq!(AgentMode::Guide.help_text(false), AgentMode::Guide.note());
    }

    #[test]
    fn drop_shape_points_are_convex_bounded_and_symmetric() {
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::splat(28.0));
        let pts = drop_shape_points(rect, 24);
        assert_eq!(pts.len(), 26);
        assert!((pts[0].x - 3.0).abs() < 1e-4);
        assert!((pts[0].y - 3.0).abs() < 1e-4);

        // First and last arc endpoints are mirror images across x == y.
        let first_arc = pts[1];
        let last_arc = *pts.last().expect("non-empty polygon");
        assert!((first_arc.x - 18.43).abs() < 0.02);
        assert!((first_arc.y - 7.34).abs() < 0.02);
        assert!((last_arc.x - 7.34).abs() < 0.02);
        assert!((last_arc.y - 18.43).abs() < 0.02);

        // Every vertex stays inside the 28 x 28 box and turns consistently clockwise.
        for &p in &pts {
            assert!(rect.contains(p), "point {p:?} escaped drop rect {rect:?}");
        }
        let n = pts.len();
        for i in 0..n {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            let c = pts[(i + 2) % n];
            let cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
            assert!(
                cross >= -1e-4,
                "non-convex turn at vertex {i}: cross={cross}"
            );
        }

        // Minimum segment clamping protects callers passing 0.
        assert_eq!(drop_shape_points(rect, 0).len(), 6);
    }

    #[test]
    fn active_pulse_opacity_respects_cosine_and_reduce_motion() {
        assert!((active_pulse_opacity(0.0, false) - 1.0).abs() < 1e-6);
        assert!(active_pulse_opacity(std::f64::consts::PI / 4.0, false).abs() < 1e-6);
        assert!((active_pulse_opacity(std::f64::consts::PI / 2.0, false) - 1.0).abs() < 1e-6);
        assert!((active_pulse_opacity(std::f64::consts::PI / 4.0, true) - 1.0).abs() < 1e-6);
        assert!((active_pulse_opacity(f64::NAN, false) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn step_status_metadata_and_serde_round_trip() {
        assert_eq!(StepStatus::ALL.len(), 5);
        assert!(StepStatus::Active.is_animated());
        assert!(!StepStatus::Done.is_animated());
        assert!(!StepStatus::Waiting.is_animated());
        assert!(!StepStatus::Todo.is_animated());
        assert!(!StepStatus::Failed.is_animated());

        for status in StepStatus::ALL {
            let json = serde_json::to_string(&status).expect("serialize StepStatus");
            let decoded: StepStatus = serde_json::from_str(&json).expect("deserialize StepStatus");
            assert_eq!(decoded, status);
        }
    }

    #[test]
    fn component_tokens_resolve_freefall_and_studio_palettes() {
        let ff_light = ComponentTokens::freefall(false);
        let ff_dark = ComponentTokens::freefall(true);
        assert_eq!(ff_light.canopy, Color32::from_rgb(0xFF, 0x62, 0x33));
        assert_eq!(ff_dark.canopy, Color32::from_rgb(0xFF, 0x72, 0x46));
        assert_eq!(ff_light.surface, Color32::WHITE);
        assert_eq!(ff_dark.surface, Color32::from_rgb(0x1D, 0x1F, 0x26));

        let studio_dark = ComponentTokens::from_studio(palette::for_dark(true), true);
        let studio_light = ComponentTokens::from_studio(palette::for_dark(false), false);
        assert_ne!(studio_dark.surface, studio_light.surface);
        assert_ne!(studio_dark.ink, studio_light.ink);
    }

    #[test]
    fn headless_egui_mode_segments_gates_drive_and_switches_modes() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let mut mode = AgentMode::DryRun;
        let mut rects = [Rect::NOTHING; 4];

        // Pass 1: measure segment rects with Drive disabled.
        run_pass(&ctx, Vec::new(), |ui| {
            let out = ModeSegments::new(&mut mode, false)
                .reduce_motion(true)
                .show(ui);
            rects = out.segment_rects;
            assert!(!out.changed);
            assert_eq!(out.selected, AgentMode::DryRun);
        });

        // Pass 2: clicking disabled Drive (index 2) must not change mode.
        run_pass(&ctx, click_events(rects[2].center()), |ui| {
            let out = ModeSegments::new(&mut mode, false)
                .reduce_motion(true)
                .show(ui);
            assert!(!out.changed);
            assert_eq!(out.selected, AgentMode::DryRun);
        });
        assert_eq!(mode, AgentMode::DryRun);

        // Pass 3: clicking Guide (index 3) succeeds.
        run_pass(&ctx, click_events(rects[3].center()), |ui| {
            let out = ModeSegments::new(&mut mode, false)
                .reduce_motion(true)
                .show(ui);
            assert!(out.changed);
            assert_eq!(out.selected, AgentMode::Guide);
        });
        assert_eq!(mode, AgentMode::Guide);

        // Pass 4: enabling Drive registers its click sense before interaction.
        run_pass(&ctx, Vec::new(), |ui| {
            let out = ModeSegments::new(&mut mode, true)
                .reduce_motion(true)
                .show(ui);
            rects = out.segment_rects;
            assert!(!out.changed);
            assert_eq!(out.selected, AgentMode::Guide);
        });

        // Pass 5: clicking enabled Drive (index 2) switches mode.
        run_pass(&ctx, click_events(rects[2].center()), |ui| {
            let out = ModeSegments::new(&mut mode, true)
                .reduce_motion(true)
                .show(ui);
            assert!(out.changed);
            assert_eq!(out.selected, AgentMode::Drive);
        });
        assert_eq!(mode, AgentMode::Drive);
    }

    #[test]
    fn headless_egui_canopy_switch_toggles_and_allocates_exact_capsule() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let mut enabled = false;
        let mut switch_rect = Rect::NOTHING;

        run_pass(&ctx, Vec::new(), |ui| {
            let resp = CanopySwitch::new(&mut enabled).reduce_motion(true).show(ui);
            switch_rect = resp.rect;
        });
        assert!((switch_rect.width() - CANOPY_SWITCH_WIDTH).abs() < 0.01);
        assert!((switch_rect.height() - CANOPY_SWITCH_HEIGHT).abs() < 0.01);
        assert!(!enabled);

        let mut toggled_changed = false;
        run_pass(&ctx, click_events(switch_rect.center()), |ui| {
            let resp = CanopySwitch::new(&mut enabled).reduce_motion(true).show(ui);
            toggled_changed = resp.changed();
        });
        assert!(toggled_changed);
        assert!(enabled);

        run_pass(&ctx, click_events(switch_rect.center()), |ui| {
            let resp = CanopySwitch::new(&mut enabled).reduce_motion(true).show(ui);
            toggled_changed = resp.changed();
        });
        assert!(toggled_changed);
        assert!(!enabled);
    }

    #[test]
    fn headless_egui_all_components_render_and_buttons_fire_clicks() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let mut primary_rect = Rect::NOTHING;
        let mut secondary_rect = Rect::NOTHING;
        let mut link_rect = Rect::NOTHING;
        let mut row_toggle = true;

        run_pass(&ctx, Vec::new(), |ui| {
            let dm = drop_mark(ui, DROP_MARK_DEFAULT_SIZE);
            assert!((dm.rect.width() - DROP_MARK_DEFAULT_SIZE).abs() < 0.01);
            assert!((dm.rect.height() - DROP_MARK_DEFAULT_SIZE).abs() < 0.01);

            let kc_unlit = keycap(ui, "Ctrl", false);
            let kc_lit = keycap(ui, "Space", true);
            assert!((kc_unlit.rect.height() - KEYCAP_HEIGHT).abs() < 0.01);
            assert!((kc_lit.rect.height() - KEYCAP_HEIGHT).abs() < 0.01);

            for status in StepStatus::ALL {
                let sg = step_glyph(ui, status, 0.75);
                assert!((sg.rect.width() - STEP_GLYPH_SIZE).abs() < 0.01);
                assert!((sg.rect.height() - STEP_GLYPH_SIZE).abs() < 0.01);
            }

            let (_hdr_resp, trailing_ran) = section_header_with_trailing(ui, "RECENT", |ui| {
                let _ = link_button(ui, "Clear", None);
                true
            });
            assert!(trailing_ran);
            let _ = section_header(ui, "GENERAL");
            let _ = form_header(ui, "PERMISSION");

            let p = primary_button(ui, "Continue");
            assert!((p.rect.height() - BUTTON_HEIGHT).abs() < 0.01);
            primary_rect = p.rect;

            let s = secondary_button(ui, "Cancel");
            assert!((s.rect.height() - BUTTON_HEIGHT).abs() < 0.01);
            secondary_rect = s.rect;

            let l = link_button(ui, "Learn more", Some(Color32::from_rgb(0x38, 0xBD, 0xF8)));
            link_rect = l.rect;

            let _ = canopy_switch_row(ui, "Allow Drive mode", &mut row_toggle);
        });

        let mut primary_clicked = false;
        run_pass(&ctx, click_events(primary_rect.center()), |ui| {
            let _ = drop_mark(ui, DROP_MARK_DEFAULT_SIZE);
            let _ = keycap(ui, "Ctrl", false);
            let _ = keycap(ui, "Space", true);
            for status in StepStatus::ALL {
                let _ = step_glyph(ui, status, 0.75);
            }
            let _ = section_header_with_trailing(ui, "RECENT", |ui| {
                let _ = link_button(ui, "Clear", None);
            });
            let _ = section_header(ui, "GENERAL");
            let _ = form_header(ui, "PERMISSION");
            primary_clicked = primary_button(ui, "Continue").clicked();
            let _ = secondary_button(ui, "Cancel");
            let _ = link_button(ui, "Learn more", Some(Color32::from_rgb(0x38, 0xBD, 0xF8)));
            let _ = canopy_switch_row(ui, "Allow Drive mode", &mut row_toggle);
        });
        assert!(primary_clicked);

        let mut secondary_clicked = false;
        run_pass(&ctx, click_events(secondary_rect.center()), |ui| {
            let _ = drop_mark(ui, DROP_MARK_DEFAULT_SIZE);
            let _ = keycap(ui, "Ctrl", false);
            let _ = keycap(ui, "Space", true);
            for status in StepStatus::ALL {
                let _ = step_glyph(ui, status, 0.75);
            }
            let _ = section_header_with_trailing(ui, "RECENT", |ui| {
                let _ = link_button(ui, "Clear", None);
            });
            let _ = section_header(ui, "GENERAL");
            let _ = form_header(ui, "PERMISSION");
            let _ = primary_button(ui, "Continue");
            secondary_clicked = secondary_button(ui, "Cancel").clicked();
            let _ = link_button(ui, "Learn more", Some(Color32::from_rgb(0x38, 0xBD, 0xF8)));
            let _ = canopy_switch_row(ui, "Allow Drive mode", &mut row_toggle);
        });
        assert!(secondary_clicked);

        let mut link_clicked = false;
        run_pass(&ctx, click_events(link_rect.center()), |ui| {
            let _ = drop_mark(ui, DROP_MARK_DEFAULT_SIZE);
            let _ = keycap(ui, "Ctrl", false);
            let _ = keycap(ui, "Space", true);
            for status in StepStatus::ALL {
                let _ = step_glyph(ui, status, 0.75);
            }
            let _ = section_header_with_trailing(ui, "RECENT", |ui| {
                let _ = link_button(ui, "Clear", None);
            });
            let _ = section_header(ui, "GENERAL");
            let _ = form_header(ui, "PERMISSION");
            let _ = primary_button(ui, "Continue");
            let _ = secondary_button(ui, "Cancel");
            link_clicked =
                link_button(ui, "Learn more", Some(Color32::from_rgb(0x38, 0xBD, 0xF8))).clicked();
            let _ = canopy_switch_row(ui, "Allow Drive mode", &mut row_toggle);
        });
        assert!(link_clicked);
    }
}
