//! Self-contained overlay demo stage and buddy state design-strip views in pure Rust `egui`.
//!
//! Clean-room Rust port of Freefall's `FreefallClient/UI/DemoStage.swift` (with supporting
//! `DropShape`, `BuddyView`, `ShimmerBand`, and `LabelPill` visual primitives from
//! `BuddyViews.swift` and tokens from `Theme.swift`):
//! - [`DemoCard`]: mutable state model for the demo Directory search card (`query` and `result`).
//! - [`DemoStageView`] & [`DemoStageLayout`]: self-contained Altitude sky backdrop with a
//!   forced-light Directory search card so overlay demos and screenshots never include the
//!   user's own desktop windows.
//! - [`BuddySheetView`] & [`BUDDY_SHEET_ENTRIES`]: side-by-side 7-state companion design strip
//!   (`Idle`, `Listening`, `Thinking`, `Working`, `Paused`, `Error`, `Done`) showing each live
//!   Drop body, its state effects (mic rings, diagonal thinking shimmer, inner glyphs), its
//!   floating `LabelPill` with a 24 pt `"Stop"` target, and its title/description footer.

use std::f32::consts::PI;
use std::time::Duration;

use egui::{
    Align2, Color32, CornerRadius, Id, Mesh, Painter, Pos2, Rect, Response, Sense, Shape, Stroke,
    StrokeKind, Ui, Vec2,
};
use serde::{Deserialize, Serialize};

use crate::theme::{font_body, font_mono, font_semibold};

// ============================================================================
// Constants & Design Tokens (mirrors DemoStage.swift & Theme.swift)
// ============================================================================

/// Default search card result text before any search is run (`DemoCard.result`).
pub const DEFAULT_DEMO_RESULT: &str = "No search yet";

/// Placeholder shown inside the Directory search box when [`DemoCard::query`] is empty.
pub const SEARCH_PLACEHOLDER: &str = "Search";

/// Title displayed at the top of the Directory demo card.
pub const DEMO_CARD_TITLE: &str = "Directory";

/// Default logical canvas size of the demo stage window (`600 x 360` in `OverlayDemo.swift`).
pub const DEMO_STAGE_DEFAULT_SIZE: Vec2 = Vec2::new(600.0, 360.0);

/// Dimensions of the floating Directory search card inside [`DemoStageView`].
pub const DEMO_CARD_SIZE: Vec2 = Vec2::new(360.0, 190.0);

/// Center offset applied to the Directory card inside [`DemoStageView`] (`offset(x: -60, y: -20)`).
pub const DEMO_CARD_OFFSET: Vec2 = Vec2::new(-60.0, -20.0);

/// Inner padding of the Directory card (points).
pub const DEMO_CARD_PADDING: f32 = 16.0;

/// Vertical spacing between rows inside the Directory card (points).
pub const DEMO_CARD_ROW_SPACING: f32 = 12.0;

/// Corner radius of the Directory card (points).
pub const DEMO_CARD_CORNER_RADIUS: f32 = 12.0;

/// Width of the search text box inside the Directory card (points).
pub const DEMO_FIELD_WIDTH: f32 = 220.0;

/// Height of the search text box and Search button (points).
pub const DEMO_CONTROL_HEIGHT: f32 = 26.0;

/// Corner radius of the search text box and Search button (points).
pub const DEMO_CONTROL_CORNER_RADIUS: f32 = 7.0;

/// Diameter of each macOS-style window traffic-light dot (points).
pub const TRAFFIC_DOT_DIAMETER: f32 = 11.0;

/// Horizontal spacing between traffic-light dots (points).
pub const TRAFFIC_DOT_SPACING: f32 = 6.0;

/// Traffic-light dot fills (`#FF5F57`, `#FEBC2E`, `#28C840`).
pub const TRAFFIC_DOT_COLORS: [Color32; 3] = [
    Color32::from_rgb(0xFF, 0x5F, 0x57),
    Color32::from_rgb(0xFE, 0xBC, 0x2E),
    Color32::from_rgb(0x28, 0xC8, 0x40),
];

/// Four-stop vertical Altitude sky gradient (`Theme.Gradient.altitude`):
/// `#8DB3EC` -> `#C9D3EA` -> `#F6C9A8` -> `#F4A27C`.
pub const ALTITUDE_GRADIENT_STOPS: [Color32; 4] = [
    Color32::from_rgb(0x8D, 0xB3, 0xEC),
    Color32::from_rgb(0xC9, 0xD3, 0xEA),
    Color32::from_rgb(0xF6, 0xC9, 0xA8),
    Color32::from_rgb(0xF4, 0xA2, 0x7C),
];

/// Width of each state card in [`BuddySheetView`] (points).
pub const BUDDY_SHEET_CARD_WIDTH: f32 = 150.0;

/// Height of the top preview well in each [`BuddySheetView`] card (points).
pub const BUDDY_SHEET_PREVIEW_HEIGHT: f32 = 120.0;

/// Minimum height of the bottom text block inside each [`BuddySheetView`] card (points).
pub const BUDDY_SHEET_FOOTER_TEXT_HEIGHT: f32 = 40.0;

/// Inner padding around the footer text block in each [`BuddySheetView`] card (points).
pub const BUDDY_SHEET_FOOTER_PADDING: f32 = 10.0;

/// Horizontal spacing between cards in [`BuddySheetView`] (points).
pub const BUDDY_SHEET_CARD_SPACING: f32 = 12.0;

/// Outer padding around the entire [`BuddySheetView`] strip (points).
pub const BUDDY_SHEET_OUTER_PADDING: f32 = 16.0;

/// Corner radius of each card in [`BuddySheetView`] (`Theme.Radius.card = 10`).
pub const BUDDY_SHEET_CARD_RADIUS: f32 = 10.0;

/// Frame size allotted to the scaled Drop inside each [`BuddySheetView`] preview (points).
pub const BUDDY_SHEET_DROP_BOX: f32 = 48.0;

/// Scale factor applied to the 28 pt `BuddyView` inside [`BuddySheetView`].
pub const BUDDY_SHEET_DROP_SCALE: f32 = 1.6;

/// Base side length of `BuddyView` before scaling (`Theme.Buddy.size = 28`).
pub const BUDDY_BASE_SIZE: f32 = 28.0;

/// Vertical spacing between the Drop preview and its [`LabelPill`] inside [`BuddySheetView`].
pub const BUDDY_SHEET_PREVIEW_SPACING: f32 = 14.0;

/// Minimum hit target size of the `"Stop"` button inside `LabelPill` (`LabelPill.stopHit = 24`).
pub const LABEL_PILL_STOP_HIT: f32 = 24.0;

/// Total capsule height of `LabelPill` (`stopHit + 4 = 28`).
pub const LABEL_PILL_HEIGHT: f32 = LABEL_PILL_STOP_HIT + 4.0;

/// Period of the diagonal Thinking shimmer sweep in seconds (`1.1 s`).
pub const SHIMMER_PERIOD_SECS: f64 = 1.1;

/// Period of the Listening pill dot cosine pulse in seconds (`1.2 s`).
pub const LISTENING_DOT_PERIOD_SECS: f64 = 1.2;

/// Target animation cadence for [`BuddySheetView`] (~30 FPS).
pub const SHEET_ANIMATION_INTERVAL_MS: u64 = 33;

// Forced-light Directory card inks matching DemoStage.swift.
const LIGHT_INK: Color32 = Color32::from_rgb(0x15, 0x17, 0x1C);
const LIGHT_INK2: Color32 = Color32::from_rgb(0x5A, 0x60, 0x6C);
const LIGHT_GRAY: Color32 = Color32::from_rgb(0x8E, 0x8E, 0x93);
const LIGHT_BUTTON_BG: Color32 = Color32::from_rgb(0xF2, 0xF3, 0xF5);

// ============================================================================
// DemoCard (observable model for DemoStageView)
// ============================================================================

/// Mutable state for the Directory search card rendered inside [`DemoStageView`].
///
/// Mirrors `DemoCard` (`ObservableObject`) from `DemoStage.swift`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DemoCard {
    /// Current query displayed inside the mock Search field (empty shows `"Search"` placeholder).
    pub query: String,
    /// Monospace result line displayed beneath the search bar.
    pub result: String,
}

impl Default for DemoCard {
    fn default() -> Self {
        Self::new()
    }
}

impl DemoCard {
    /// Creates a fresh card with an empty query and `"No search yet"` result.
    pub fn new() -> Self {
        Self {
            query: String::new(),
            result: DEFAULT_DEMO_RESULT.to_owned(),
        }
    }

    /// Builder helper setting the initial search query.
    pub fn with_query(mut self, query: impl Into<String>) -> Self {
        self.query = query.into();
        self
    }

    /// Builder helper setting the initial result text.
    pub fn with_result(mut self, result: impl Into<String>) -> Self {
        self.result = result.into();
        self
    }

    /// Replaces the search query.
    pub fn set_query(&mut self, query: impl Into<String>) {
        self.query = query.into();
    }

    /// Replaces the monospace result line.
    pub fn set_result(&mut self, result: impl Into<String>) {
        self.result = result.into();
    }

    /// Clears the query back to empty without altering `result`.
    pub fn clear_query(&mut self) {
        self.query.clear();
    }

    /// Resets both `query` and `result` to their initial defaults.
    pub fn reset(&mut self) {
        self.query.clear();
        self.result.clear();
        self.result.push_str(DEFAULT_DEMO_RESULT);
    }

    /// Returns `true` when `query` is empty (showing placeholder and light border).
    pub fn is_query_empty(&self) -> bool {
        self.query.is_empty()
    }

    /// Text rendered inside the search input box: `"Search"` when empty, otherwise [`Self::query`].
    pub fn display_query(&self) -> &str {
        if self.query.is_empty() {
            SEARCH_PLACEHOLDER
        } else {
            &self.query
        }
    }

    /// Foreground text color inside the search input box (gray placeholder vs `#15171C` ink).
    pub fn query_text_color(&self) -> Color32 {
        if self.query.is_empty() {
            LIGHT_GRAY
        } else {
            LIGHT_INK
        }
    }

    /// Border stroke of the search input box (`0.5 pt @ 12%` when empty, `1.5 pt @ 35%` when non-empty).
    pub fn search_field_stroke(&self) -> Stroke {
        if self.query.is_empty() {
            Stroke::new(0.5, Color32::from_rgba_unmultiplied(0, 0, 0, 31))
        } else {
            Stroke::new(1.5, Color32::from_rgba_unmultiplied(0, 0, 0, 89))
        }
    }
}

// ============================================================================
// DemoStageLayout & DemoStageView
// ============================================================================

/// Computed logical geometry for every interactive/visible landmark in [`DemoStageView`].
///
/// Useful both for deterministic rendering and for overlay demo choreographies targeting the
/// mock Search field or Search button.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemoStageLayout {
    /// Outer stage rectangle filled with the Altitude sky gradient.
    pub stage_rect: Rect,
    /// Bounding rectangle of the `360 x 190` white Directory card (`offset(-60, -20)`).
    pub card_rect: Rect,
    /// Centers of the three traffic-light window dots (`red`, `yellow`, `green`).
    pub traffic_dot_centers: [Pos2; 3],
    /// Top-left anchor of the `"Directory"` heading.
    pub title_pos: Pos2,
    /// Bounding rectangle of the `220 x 26` search input box.
    pub search_field_rect: Rect,
    /// Bounding rectangle of the `"Search"` button.
    pub search_button_rect: Rect,
    /// Top-left anchor of the monospace result text.
    pub result_pos: Pos2,
}

impl DemoStageLayout {
    /// Center point of the mock Search field (canonical pointer/Drop target).
    pub fn field_target_center(&self) -> Pos2 {
        self.search_field_rect.center()
    }

    /// Center point of the mock `"Search"` button (canonical pointer/Drop target).
    pub fn button_target_center(&self) -> Pos2 {
        self.search_button_rect.center()
    }
}

/// Computes the deterministic layout of [`DemoStageView`] inside `stage_rect`.
///
/// `search_button_width` is the measured width of the `"Search"` button (`text_width + 20.0`,
/// defaulting to `64.0` when computed purely without a font context).
pub fn compute_demo_stage_layout(stage_rect: Rect, search_button_width: f32) -> DemoStageLayout {
    let card_center = stage_rect.center() + DEMO_CARD_OFFSET;
    let card_rect = Rect::from_center_size(card_center, DEMO_CARD_SIZE);

    let content_left = card_rect.left() + DEMO_CARD_PADDING;
    let mut cursor_y = card_rect.top() + DEMO_CARD_PADDING;

    // Row 1: 3 traffic-light dots (11x11 circles, 6 pt spacing).
    let dot_r = TRAFFIC_DOT_DIAMETER * 0.5;
    let dot_y = cursor_y + dot_r;
    let dot_step = TRAFFIC_DOT_DIAMETER + TRAFFIC_DOT_SPACING;
    let traffic_dot_centers = [
        Pos2::new(content_left + dot_r, dot_y),
        Pos2::new(content_left + dot_r + dot_step, dot_y),
        Pos2::new(content_left + dot_r + dot_step * 2.0, dot_y),
    ];
    cursor_y += TRAFFIC_DOT_DIAMETER + DEMO_CARD_ROW_SPACING;

    // Row 2: "Directory" title (15 pt semibold, ~18 pt line height).
    let title_pos = Pos2::new(content_left, cursor_y);
    cursor_y += 18.0 + DEMO_CARD_ROW_SPACING;

    // Row 3: Search input box (220 x 26) + 8 pt gap + Search button (h = 26).
    let search_field_rect = Rect::from_min_size(
        Pos2::new(content_left, cursor_y),
        Vec2::new(DEMO_FIELD_WIDTH, DEMO_CONTROL_HEIGHT),
    );
    let btn_w = search_button_width.max(48.0);
    let search_button_rect = Rect::from_min_size(
        Pos2::new(search_field_rect.right() + 8.0, cursor_y),
        Vec2::new(btn_w, DEMO_CONTROL_HEIGHT),
    );
    cursor_y += DEMO_CONTROL_HEIGHT + DEMO_CARD_ROW_SPACING;

    // Row 4: Monospace result caption.
    let result_pos = Pos2::new(content_left, cursor_y);

    DemoStageLayout {
        stage_rect,
        card_rect,
        traffic_dot_centers,
        title_pos,
        search_field_rect,
        search_button_rect,
        result_pos,
    }
}

/// Samples the 4-stop vertical Altitude sky gradient (`Theme.Gradient.altitude`) at `t in [0, 1]`.
pub fn altitude_gradient_color(t: f32) -> Color32 {
    let t = if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let segments = (ALTITUDE_GRADIENT_STOPS.len() - 1) as f32;
    let scaled = t * segments;
    let idx = (scaled.floor() as usize).min(ALTITUDE_GRADIENT_STOPS.len() - 2);
    let frac = scaled - idx as f32;
    lerp_color32(
        ALTITUDE_GRADIENT_STOPS[idx],
        ALTITUDE_GRADIENT_STOPS[idx + 1],
        frac,
    )
}

/// Self-contained backdrop for overlay demos and screenshots: an Altitude sky with a small
/// forced-light Directory search card, so captures never include the user's own windows.
///
/// Mirrors `DemoStageView` from `DemoStage.swift`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DemoStageView {
    pub card: DemoCard,
}

impl DemoStageView {
    /// Creates a demo stage bound to `card`.
    pub fn new(card: DemoCard) -> Self {
        Self { card }
    }

    /// Returns a shared reference to the card model.
    pub fn card(&self) -> &DemoCard {
        &self.card
    }

    /// Returns a mutable reference to the card model.
    pub fn card_mut(&mut self) -> &mut DemoCard {
        &mut self.card
    }

    /// Computes layout geometry inside `stage_rect` using the canonical Search button width.
    pub fn layout_in(&self, stage_rect: Rect) -> DemoStageLayout {
        compute_demo_stage_layout(stage_rect, 64.0)
    }

    /// Allocates an exact-size canvas of [`DEMO_STAGE_DEFAULT_SIZE`] and paints the stage.
    pub fn show_default(&self, ui: &mut Ui) -> (Response, DemoStageLayout) {
        self.show(ui, DEMO_STAGE_DEFAULT_SIZE)
    }

    /// Allocates an exact-size canvas of `size` in `ui` and paints the Altitude sky and card.
    pub fn show(&self, ui: &mut Ui, size: Vec2) -> (Response, DemoStageLayout) {
        let (rect, response) = ui.allocate_exact_size(size, Sense::hover());
        let painter = ui.painter_at(rect);
        let layout = self.paint(&painter, rect);
        (response, layout)
    }

    /// Paints the complete Altitude sky backdrop and Directory search card into `stage_rect`.
    pub fn paint(&self, painter: &Painter, stage_rect: Rect) -> DemoStageLayout {
        let search_btn_galley = painter.layout_no_wrap(
            SEARCH_PLACEHOLDER.to_owned(),
            font_semibold(13.0),
            LIGHT_INK,
        );
        let btn_width = search_btn_galley.size().x + 20.0;
        let layout = compute_demo_stage_layout(stage_rect, btn_width);

        if stage_rect.width() <= 0.5 || stage_rect.height() <= 0.5 {
            return layout;
        }

        // 1. 4-stop vertical Altitude sky gradient.
        paint_altitude_gradient(painter, stage_rect);

        // 2. Soft elevated card drop shadow (Color(white: 0, opacity: 0.18), radius: 20, y: 12).
        paint_soft_shadow(
            painter,
            layout.card_rect,
            DEMO_CARD_CORNER_RADIUS,
            Vec2::new(0.0, 12.0),
            20.0,
            0.18,
        );

        // 3. Forced-light white card surface (corner radius 12).
        let card_radius = CornerRadius::same(DEMO_CARD_CORNER_RADIUS as u8);
        painter.rect_filled(layout.card_rect, card_radius, Color32::WHITE);

        // 4. Three traffic-light window dots.
        let dot_r = TRAFFIC_DOT_DIAMETER * 0.5;
        for (center, color) in layout
            .traffic_dot_centers
            .into_iter()
            .zip(TRAFFIC_DOT_COLORS)
        {
            painter.circle_filled(center, dot_r, color);
        }

        // 5. "Directory" title (Theme.Typography.title = 15 pt semibold, #15171C).
        painter.text(
            layout.title_pos,
            Align2::LEFT_TOP,
            DEMO_CARD_TITLE,
            font_semibold(15.0),
            LIGHT_INK,
        );

        // 6. Search input box (220 x 26, white fill, radius 7, dynamic border).
        let control_radius = CornerRadius::same(DEMO_CONTROL_CORNER_RADIUS as u8);
        painter.rect(
            layout.search_field_rect,
            control_radius,
            Color32::WHITE,
            self.card.search_field_stroke(),
            StrokeKind::Inside,
        );

        // Magnifying glass vector icon (11 pt, gray) at horizontal padding 8.
        let glass_center = Pos2::new(
            layout.search_field_rect.left() + 8.0 + 4.5,
            layout.search_field_rect.center().y - 0.8,
        );
        paint_magnifying_glass(painter, glass_center, 3.6, LIGHT_GRAY);

        // Query / placeholder text clipped neatly inside the search field.
        let field_text_rect = Rect::from_min_max(
            Pos2::new(
                layout.search_field_rect.left() + 8.0 + 11.0 + 6.0,
                layout.search_field_rect.top(),
            ),
            Pos2::new(
                layout.search_field_rect.right() - 8.0,
                layout.search_field_rect.bottom(),
            ),
        );
        let field_painter = painter.with_clip_rect(painter.clip_rect().intersect(field_text_rect));
        field_painter.text(
            Pos2::new(field_text_rect.left(), field_text_rect.center().y),
            Align2::LEFT_CENTER,
            self.card.display_query(),
            font_body(13.0),
            self.card.query_text_color(),
        );

        // 7. "Search" button (#F2F3F5 fill, radius 7, 0.5 pt 12% black border).
        painter.rect(
            layout.search_button_rect,
            control_radius,
            LIGHT_BUTTON_BG,
            Stroke::new(0.5, Color32::from_rgba_unmultiplied(0, 0, 0, 31)),
            StrokeKind::Inside,
        );
        painter.galley(
            Pos2::new(
                layout.search_button_rect.center().x - search_btn_galley.size().x * 0.5,
                layout.search_button_rect.center().y - search_btn_galley.size().y * 0.5,
            ),
            search_btn_galley,
            LIGHT_INK,
        );

        // 8. Monospace result line (Theme.Typography.mono = 11 pt, #5A606C).
        let result_clip = Rect::from_min_max(
            layout.result_pos,
            Pos2::new(
                layout.card_rect.right() - DEMO_CARD_PADDING,
                layout.card_rect.bottom() - DEMO_CARD_PADDING,
            ),
        );
        let result_painter = painter.with_clip_rect(painter.clip_rect().intersect(result_clip));
        result_painter.text(
            layout.result_pos,
            Align2::LEFT_TOP,
            &self.card.result,
            font_mono(11.0),
            LIGHT_INK2,
        );

        layout
    }
}

/// Paints the 4-stop vertical `Theme.Gradient.altitude` mesh across `rect`.
fn paint_altitude_gradient(painter: &Painter, rect: Rect) {
    let mut mesh = Mesh::default();
    let count = ALTITUDE_GRADIENT_STOPS.len();
    mesh.reserve_vertices(count * 2);
    mesh.reserve_triangles((count - 1) * 2);

    let span = rect.height();
    for (i, &color) in ALTITUDE_GRADIENT_STOPS.iter().enumerate() {
        let frac = (i as f32) / ((count - 1) as f32);
        let y = rect.top() + span * frac;
        mesh.colored_vertex(Pos2::new(rect.left(), y), color);
        mesh.colored_vertex(Pos2::new(rect.right(), y), color);
        if i > 0 {
            let base = ((i - 1) * 2) as u32;
            mesh.add_triangle(base, base + 1, base + 2);
            mesh.add_triangle(base + 1, base + 3, base + 2);
        }
    }
    painter.add(Shape::from(mesh));
}

/// Paints a lightweight layered soft shadow approximating SwiftUI `.shadow(radius:y:)`.
fn paint_soft_shadow(
    painter: &Painter,
    rect: Rect,
    corner_radius: f32,
    offset: Vec2,
    radius: f32,
    peak_opacity: f32,
) {
    let layers = [(1.0_f32, 0.22_f32), (0.62, 0.34), (0.30, 0.44)];
    for (spread_frac, weight) in layers {
        let expand = radius * 0.55 * spread_frac;
        let alpha = (peak_opacity * weight).clamp(0.0, 1.0);
        let shadow_rect = rect.translate(offset).expand(expand);
        let r = (corner_radius + expand * 0.65).round().clamp(0.0, 255.0) as u8;
        painter.rect_filled(
            shadow_rect,
            CornerRadius::same(r),
            Color32::from_rgba_unmultiplied(0, 0, 0, (alpha * 255.0).round() as u8),
        );
    }
}

/// Minimal vector magnifying-glass icon matching SF Symbol `"magnifyingglass"`.
fn paint_magnifying_glass(painter: &Painter, lens_center: Pos2, lens_radius: f32, color: Color32) {
    painter.circle_stroke(lens_center, lens_radius, Stroke::new(1.25, color));
    let dir = Vec2::splat(std::f32::consts::FRAC_1_SQRT_2);
    let handle_start = lens_center + dir * lens_radius;
    let handle_end = lens_center + dir * (lens_radius + 3.2);
    painter.line_segment([handle_start, handle_end], Stroke::new(1.4, color));
}

// ============================================================================
// BuddySheetView (7-state design strip)
// ============================================================================

/// Companion states displayed across [`BuddySheetView`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DemoBuddyState {
    Idle,
    Listening,
    Thinking,
    Working,
    Paused,
    Error,
    Done,
}

impl DemoBuddyState {
    /// All seven states in the exact order shown in `BuddySheetView`.
    pub const ALL: [Self; 7] = [
        Self::Idle,
        Self::Listening,
        Self::Thinking,
        Self::Working,
        Self::Paused,
        Self::Error,
        Self::Done,
    ];

    /// Whether this state displays a [`LabelPill`] beneath the Drop (`state != .idle`).
    pub const fn shows_pill(self) -> bool {
        !matches!(self, Self::Idle)
    }

    /// Whether the Drop body uses the primary Canopy orange gradient (`BuddyState.usesCanopy`).
    pub const fn uses_canopy(self) -> bool {
        !matches!(self, Self::Paused | Self::Error)
    }

    /// Card heading title shown in the footer (`Error` overrides `"Can't find Search"`).
    pub const fn card_title(self, pill_label: &'static str) -> &'static str {
        match self {
            Self::Error => "Error",
            _ => pill_label,
        }
    }

    /// Status dot color inside `LabelPill` (`BuddyState.dot` from `Theme.swift`).
    pub const fn dot_color(self, dark: bool) -> Color32 {
        match self {
            Self::Paused => sheet_palette(dark).hold,
            Self::Error => sheet_palette(dark).cutaway,
            Self::Done => sheet_palette(dark).landed,
            _ => sheet_palette(dark).canopy,
        }
    }

    /// Three-stop diagonal body gradient `[top_leading, mid, bottom_trailing]` (`Theme.Gradient.colors`).
    pub fn body_gradient_stops(self, dark: bool) -> [Color32; 3] {
        let p = sheet_palette(dark);
        match self {
            Self::Paused => [with_alpha(p.hold, 217), p.hold, p.hold_deep],
            Self::Error => [with_alpha(p.cutaway, 217), p.cutaway, p.cutaway],
            _ => [p.canopy_hi, p.canopy, p.canopy_deep],
        }
    }

    /// Drop shadow halo `(color, radius, y_offset)` (`BuddyView.glow` from `BuddyViews.swift`).
    pub fn glow_spec(self, dark: bool) -> (Color32, f32, f32) {
        let p = sheet_palette(dark);
        match self {
            Self::Paused => (with_alpha(p.hold, 115), 7.0, 4.0),
            Self::Error => (with_alpha(p.cutaway, 102), 6.0, 4.0),
            Self::Working => (with_alpha(p.canopy, 140), 10.0, 6.0),
            _ => (with_alpha(p.canopy, 102), 6.0, 4.0),
        }
    }
}

/// One column descriptor in [`BuddySheetView`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuddySheetEntry {
    /// Companion state rendered in this column.
    pub state: DemoBuddyState,
    /// Label rendered in the floating `LabelPill` (and card title unless `state == Error`).
    pub pill_label: &'static str,
    /// Short caption describing the state's visual/behavioral cue.
    pub description: &'static str,
}

impl BuddySheetEntry {
    /// Heading displayed in the card footer (`s.0 == .error ? "Error" : s.1`).
    pub const fn card_title(&self) -> &'static str {
        self.state.card_title(self.pill_label)
    }

    /// Whether this column renders a `LabelPill` or a matching clear spacer.
    pub const fn shows_pill(&self) -> bool {
        self.state.shows_pill()
    }
}

/// Canonical 7-state strip matching `BuddySheetView.states` in `DemoStage.swift`.
pub const BUDDY_SHEET_ENTRIES: [BuddySheetEntry; 7] = [
    BuddySheetEntry {
        state: DemoBuddyState::Idle,
        pill_label: "Idle",
        description: "Follows your cursor",
    },
    BuddySheetEntry {
        state: DemoBuddyState::Listening,
        pill_label: "Listening",
        description: "Rings follow your voice",
    },
    BuddySheetEntry {
        state: DemoBuddyState::Thinking,
        pill_label: "Thinking",
        description: "A light shimmer",
    },
    BuddySheetEntry {
        state: DemoBuddyState::Working,
        pill_label: "Working",
        description: "Flies, leaves a trail",
    },
    BuddySheetEntry {
        state: DemoBuddyState::Paused,
        pill_label: "Paused",
        description: "Amber and still",
    },
    BuddySheetEntry {
        state: DemoBuddyState::Error,
        pill_label: "Can't find Search",
        description: "One shake, plain words",
    },
    BuddySheetEntry {
        state: DemoBuddyState::Done,
        pill_label: "Done",
        description: "Landed, verified",
    },
];

/// Palette tokens matching Freefall's `Theme.Palette` in light and dark modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuddySheetPalette {
    pub canopy: Color32,
    pub canopy_hi: Color32,
    pub canopy_deep: Color32,
    pub sky: Color32,
    pub hold: Color32,
    pub hold_deep: Color32,
    pub cutaway: Color32,
    pub landed: Color32,
    pub ink: Color32,
    pub ink2: Color32,
    pub hairline: Color32,
    pub surface: Color32,
    pub surface_sunken: Color32,
    pub material_tint: Color32,
}

const SHEET_PALETTE_LIGHT: BuddySheetPalette = BuddySheetPalette {
    canopy: Color32::from_rgb(0xFF, 0x62, 0x33),
    canopy_hi: Color32::from_rgb(0xFF, 0x8F, 0x61),
    canopy_deep: Color32::from_rgb(0xE3, 0x4A, 0x1C),
    sky: Color32::from_rgb(0x5E, 0x9B, 0xFF),
    hold: Color32::from_rgb(0xF2, 0xA6, 0x00),
    hold_deep: Color32::from_rgb(0xD4, 0x8A, 0x00),
    cutaway: Color32::from_rgb(0xE3, 0x36, 0x5A),
    landed: Color32::from_rgb(0x1F, 0xA9, 0x71),
    ink: Color32::from_rgb(0x15, 0x17, 0x1C),
    ink2: Color32::from_rgb(0x5A, 0x60, 0x6C),
    hairline: Color32::from_rgba_unmultiplied_const(0x15, 0x17, 0x1C, 26),
    surface: Color32::from_rgb(0xFF, 0xFF, 0xFF),
    surface_sunken: Color32::from_rgb(0xF2, 0xF3, 0xF5),
    material_tint: Color32::from_rgba_unmultiplied_const(0xFF, 0xFF, 0xFF, 228),
};

const SHEET_PALETTE_DARK: BuddySheetPalette = BuddySheetPalette {
    canopy: Color32::from_rgb(0xFF, 0x72, 0x46),
    canopy_hi: Color32::from_rgb(0xFF, 0x9C, 0x73),
    canopy_deep: Color32::from_rgb(0xF0, 0x58, 0x2B),
    sky: Color32::from_rgb(0x7E, 0xAF, 0xFF),
    hold: Color32::from_rgb(0xFF, 0xBB, 0x2E),
    hold_deep: Color32::from_rgb(0xE8, 0xA0, 0x10),
    cutaway: Color32::from_rgb(0xFF, 0x55, 0x77),
    landed: Color32::from_rgb(0x38, 0xC9, 0x8B),
    ink: Color32::from_rgb(0xF3, 0xF4, 0xF7),
    ink2: Color32::from_rgb(0xA4, 0xA9, 0xB5),
    hairline: Color32::from_rgba_unmultiplied_const(0xFF, 0xFF, 0xFF, 23),
    surface: Color32::from_rgb(0x1D, 0x1F, 0x26),
    surface_sunken: Color32::from_rgb(0x15, 0x17, 0x1C),
    material_tint: Color32::from_rgba_unmultiplied_const(0x1E, 0x20, 0x28, 224),
};

/// Returns the light or dark palette matching `Theme.Palette` from `Theme.swift`.
pub const fn sheet_palette(dark: bool) -> BuddySheetPalette {
    if dark {
        SHEET_PALETTE_DARK
    } else {
        SHEET_PALETTE_LIGHT
    }
}

/// Synthetic microphone level curve used by `BuddySheetView`: `0.45 + 0.35 * sin(t * 5)`.
pub fn sheet_mic_level(time_s: f64) -> f32 {
    if !time_s.is_finite() {
        return 0.45;
    }
    (0.45 + 0.35 * (time_s * 5.0).sin()).clamp(0.0, 1.0) as f32
}

/// Normalized Thinking shimmer sweep phase in `[0.0, 1.0)` over [`SHIMMER_PERIOD_SECS`].
pub fn shimmer_phase(time_s: f64) -> f32 {
    if !time_s.is_finite() {
        return 0.0;
    }
    let wrapped = time_s.rem_euclid(SHIMMER_PERIOD_SECS);
    ((wrapped / SHIMMER_PERIOD_SECS) as f32).clamp(0.0, 1.0 - f32::EPSILON)
}

/// Cosine opacity pulse for the Listening state dot (`0.55 + 0.45 * cos(2 * pi * t / 1.2)`).
pub fn listening_dot_opacity(time_s: f64, reduced_motion: bool) -> f32 {
    if reduced_motion || !time_s.is_finite() {
        return 1.0;
    }
    let angle = std::f64::consts::TAU * time_s / LISTENING_DOT_PERIOD_SECS;
    (0.55 + 0.45 * angle.cos()).clamp(0.1, 1.0) as f32
}

/// Generates the perimeter points of Freefall's `DropShape` inside `rect`:
/// a circle of radius `9` centered at `(16, 16)` in a `28 x 28` box with a tangent tip at `(3, 3)`.
///
/// Points are ordered starting at the tip `(3, 3)` and sweeping smoothly around the belly arc
/// from `(18.43, 7.34)` to `(7.34, 18.43)` in increasing screen-angle order.
pub fn drop_shape_points(rect: Rect, arc_segments: usize) -> Vec<Pos2> {
    let steps = arc_segments.max(8);
    let k = rect.width().min(rect.height()) / BUDDY_BASE_SIZE;
    let map = |x: f32, y: f32| Pos2::new(rect.left() + x * k, rect.top() + y * k);

    let tip = map(3.0, 3.0);
    let center = map(16.0, 16.0);
    let radius = 9.0 * k;
    let a0 = (7.34_f32 - 16.0).atan2(18.43 - 16.0);
    let a1 = (18.43_f32 - 16.0).atan2(7.34 - 16.0);

    let mut pts = Vec::with_capacity(steps + 2);
    pts.push(tip);
    for i in 0..=steps {
        let frac = (i as f32) / (steps as f32);
        let a = a0 + (a1 - a0) * frac;
        pts.push(Pos2::new(
            center.x + radius * a.cos(),
            center.y + radius * a.sin(),
        ));
    }
    pts
}

/// Configuration options for [`BuddySheetView`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuddySheetConfig {
    /// Explicit dark/light override (`None` follows `ui.visuals().dark_mode`).
    pub dark_override: Option<bool>,
    /// Freezes shimmer/listening animations when `true`.
    pub reduced_motion: bool,
    /// Draws a high-contrast outer outline around the Drop and pill borders.
    pub increase_contrast: bool,
    /// Uses opaque surface fills on floating pills instead of translucent glass tint.
    pub solid_surface: bool,
    /// Requests ~30 FPS repaints when rendering in an active `egui::Ui` (`true` by default).
    pub animate: bool,
    /// Optional explicit timestamp (seconds) overriding `ui.input(|i| i.time)` for deterministic
    /// frames or screenshot captures.
    pub time_override_s: Option<f64>,
}

impl Default for BuddySheetConfig {
    fn default() -> Self {
        Self {
            dark_override: None,
            reduced_motion: false,
            increase_contrast: false,
            solid_surface: false,
            animate: true,
            time_override_s: None,
        }
    }
}

/// Render and interaction output from [`BuddySheetView::show`].
pub struct BuddySheetOutput {
    /// Overall allocated response for the design strip.
    pub response: Response,
    /// Set if the user clicked the `"Stop"` capsule on a card's `LabelPill` during this frame.
    pub stopped_state: Option<DemoBuddyState>,
    /// Bounding rectangles of the 7 state cards in [`BUDDY_SHEET_ENTRIES`] order.
    pub card_rects: [Rect; 7],
    /// Interactive bounding rectangles of each card's `"Stop"` button (`None` for `Idle`).
    pub stop_button_rects: [Option<Rect>; 7],
}

/// Every buddy state side by side, with its pill, like Freefall's design strip.
///
/// Mirrors `BuddySheetView` from `DemoStage.swift`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BuddySheetView {
    pub config: BuddySheetConfig,
}

impl BuddySheetView {
    /// Creates a `BuddySheetView` with default animation and accessibility settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a `BuddySheetView` with custom [`BuddySheetConfig`].
    pub fn with_config(config: BuddySheetConfig) -> Self {
        Self { config }
    }

    /// Returns a shared reference to the active configuration.
    pub const fn config(&self) -> &BuddySheetConfig {
        &self.config
    }

    /// Returns a mutable reference to the active configuration.
    pub fn config_mut(&mut self) -> &mut BuddySheetConfig {
        &mut self.config
    }

    /// Returns the canonical 7-state strip descriptors.
    pub const fn entries(&self) -> &'static [BuddySheetEntry; 7] {
        &BUDDY_SHEET_ENTRIES
    }

    /// Exact fitting size of the 7-card strip including outer padding (`1154 x 212`).
    pub const fn preferred_size() -> Vec2 {
        let count = BUDDY_SHEET_ENTRIES.len() as f32;
        let width = count * BUDDY_SHEET_CARD_WIDTH
            + (count - 1.0) * BUDDY_SHEET_CARD_SPACING
            + 2.0 * BUDDY_SHEET_OUTER_PADDING;
        let card_height = BUDDY_SHEET_PREVIEW_HEIGHT
            + BUDDY_SHEET_FOOTER_TEXT_HEIGHT
            + 2.0 * BUDDY_SHEET_FOOTER_PADDING;
        let height = card_height + 2.0 * BUDDY_SHEET_OUTER_PADDING;
        Vec2::new(width, height)
    }

    /// Allocates and renders the complete 7-card buddy strip in `ui`, handling `"Stop"` clicks
    /// and scheduling live animation repaints when enabled.
    pub fn show(&self, ui: &mut Ui) -> BuddySheetOutput {
        let size = Self::preferred_size();
        let (outer_rect, response) = ui.allocate_exact_size(size, Sense::hover());

        let dark = self
            .config
            .dark_override
            .unwrap_or_else(|| ui.visuals().dark_mode);
        let time_s = self
            .config
            .time_override_s
            .unwrap_or_else(|| ui.input(|i| i.time));

        let painter = ui.painter_at(outer_rect);
        let (card_rects, stop_button_rects) = self.paint_at(&painter, outer_rect.min, dark, time_s);

        let mut stopped_state = None;
        for (idx, entry) in BUDDY_SHEET_ENTRIES.iter().enumerate() {
            if let Some(stop_rect) = stop_button_rects[idx] {
                let id = ui.make_persistent_id(Id::new(("ff_buddy_sheet_stop", idx)));
                let btn_resp = ui.interact(stop_rect, id, Sense::click());
                if btn_resp.clicked() {
                    stopped_state = Some(entry.state);
                }
            }
        }

        if self.config.animate && !self.config.reduced_motion {
            ui.ctx()
                .request_repaint_after(Duration::from_millis(SHEET_ANIMATION_INTERVAL_MS));
        }

        BuddySheetOutput {
            response,
            stopped_state,
            card_rects,
            stop_button_rects,
        }
    }

    /// Stateless painter entry point drawing the full 7-card strip with its top-left at `origin`.
    pub fn paint_at(
        &self,
        painter: &Painter,
        origin: Pos2,
        dark: bool,
        time_s: f64,
    ) -> ([Rect; 7], [Option<Rect>; 7]) {
        let pal = sheet_palette(dark);
        let total_size = Self::preferred_size();
        let outer_rect = Rect::from_min_size(origin, total_size);

        // Outer sunken backdrop (.padding(16).background(Theme.Palette.surfaceSunken)).
        painter.rect_filled(outer_rect, CornerRadius::ZERO, pal.surface_sunken);

        let mic_level = if self.config.reduced_motion {
            0.45
        } else {
            sheet_mic_level(time_s)
        };

        let card_h = BUDDY_SHEET_PREVIEW_HEIGHT
            + BUDDY_SHEET_FOOTER_TEXT_HEIGHT
            + 2.0 * BUDDY_SHEET_FOOTER_PADDING;
        let card_radius = CornerRadius::same(BUDDY_SHEET_CARD_RADIUS as u8);
        let preview_radius = CornerRadius {
            nw: BUDDY_SHEET_CARD_RADIUS as u8,
            ne: BUDDY_SHEET_CARD_RADIUS as u8,
            sw: 0,
            se: 0,
        };

        let mut card_rects = [Rect::NOTHING; 7];
        let mut stop_button_rects = [None; 7];

        for (i, entry) in BUDDY_SHEET_ENTRIES.iter().enumerate() {
            let card_x = outer_rect.left()
                + BUDDY_SHEET_OUTER_PADDING
                + (i as f32) * (BUDDY_SHEET_CARD_WIDTH + BUDDY_SHEET_CARD_SPACING);
            let card_y = outer_rect.top() + BUDDY_SHEET_OUTER_PADDING;
            let card_rect = Rect::from_min_size(
                Pos2::new(card_x, card_y),
                Vec2::new(BUDDY_SHEET_CARD_WIDTH, card_h),
            );
            card_rects[i] = card_rect;

            // Card surface fill.
            painter.rect_filled(card_rect, card_radius, pal.surface);

            // Top sunken preview well (height 120).
            let preview_rect = Rect::from_min_size(
                card_rect.min,
                Vec2::new(BUDDY_SHEET_CARD_WIDTH, BUDDY_SHEET_PREVIEW_HEIGHT),
            );
            painter.rect_filled(preview_rect, preview_radius, pal.surface_sunken);

            // Clip preview artwork to the card's preview well (matching SwiftUI `.clipShape`).
            let preview_painter =
                painter.with_clip_rect(painter.clip_rect().intersect(preview_rect));

            // VStack(spacing: 14): 48x48 Drop box + 28 pt pill/spacer, vertically centered in 120 pt.
            let stack_h = BUDDY_SHEET_DROP_BOX + BUDDY_SHEET_PREVIEW_SPACING + LABEL_PILL_HEIGHT;
            let stack_top = preview_rect.center().y - stack_h * 0.5;
            let drop_box = Rect::from_center_size(
                Pos2::new(
                    preview_rect.center().x,
                    stack_top + BUDDY_SHEET_DROP_BOX * 0.5,
                ),
                Vec2::splat(BUDDY_SHEET_DROP_BOX),
            );
            let drop_draw_size = BUDDY_BASE_SIZE * BUDDY_SHEET_DROP_SCALE;
            let drop_rect = Rect::from_center_size(drop_box.center(), Vec2::splat(drop_draw_size));

            paint_sheet_buddy(
                &preview_painter,
                drop_rect,
                entry.state,
                mic_level,
                time_s,
                dark,
                &self.config,
            );

            if entry.shows_pill() {
                let pill_center = Pos2::new(
                    preview_rect.center().x,
                    stack_top
                        + BUDDY_SHEET_DROP_BOX
                        + BUDDY_SHEET_PREVIEW_SPACING
                        + LABEL_PILL_HEIGHT * 0.5,
                );
                let stop_rect = paint_sheet_label_pill(
                    &preview_painter,
                    pill_center,
                    entry.state,
                    entry.pill_label,
                    time_s,
                    dark,
                    &self.config,
                );
                let clipped_stop = stop_rect.intersect(preview_rect);
                if clipped_stop.width() > 1.0 && clipped_stop.height() > 1.0 {
                    stop_button_rects[i] = Some(clipped_stop);
                }
            }

            // Bottom footer text area: title (headline 13 pt semibold) + description (callout 12 pt).
            let footer_rect = Rect::from_min_max(
                Pos2::new(
                    card_rect.left() + BUDDY_SHEET_FOOTER_PADDING,
                    preview_rect.bottom() + BUDDY_SHEET_FOOTER_PADDING,
                ),
                Pos2::new(
                    card_rect.right() - BUDDY_SHEET_FOOTER_PADDING,
                    card_rect.bottom() - BUDDY_SHEET_FOOTER_PADDING,
                ),
            );
            let footer_painter = painter.with_clip_rect(painter.clip_rect().intersect(footer_rect));
            let title_galley = footer_painter.layout_no_wrap(
                entry.card_title().to_owned(),
                font_semibold(13.0),
                pal.ink,
            );
            let title_h = title_galley.size().y;
            footer_painter.galley(footer_rect.min, title_galley, pal.ink);

            let desc_pos = Pos2::new(footer_rect.left(), footer_rect.top() + title_h + 3.0);
            let desc_galley = footer_painter.layout(
                entry.description.to_owned(),
                font_body(12.0),
                pal.ink2,
                footer_rect.width(),
            );
            footer_painter.galley(desc_pos, desc_galley, pal.ink2);

            // Card hairline border (0.5 pt).
            let border_color = if self.config.increase_contrast {
                with_alpha(pal.ink, 89)
            } else {
                pal.hairline
            };
            let border_width = if self.config.increase_contrast {
                1.0
            } else {
                0.5
            };
            painter.rect_stroke(
                card_rect,
                card_radius,
                Stroke::new(border_width, border_color),
                StrokeKind::Inside,
            );
        }

        (card_rects, stop_button_rects)
    }
}

/// Paints Freefall's `BuddyView` inside `drop_rect` (scaled from `28 x 28` local coordinates).
fn paint_sheet_buddy(
    painter: &Painter,
    drop_rect: Rect,
    state: DemoBuddyState,
    mic_level: f32,
    time_s: f64,
    dark: bool,
    config: &BuddySheetConfig,
) {
    let pal = sheet_palette(dark);
    let k = drop_rect.width() / BUDDY_BASE_SIZE;
    let map = |x: f32, y: f32| Pos2::new(drop_rect.left() + x * k, drop_rect.top() + y * k);
    let belly_center = map(16.0, 16.0);

    // 1. Listening concentric canopy rings centered at (16, 16).
    if state == DemoBuddyState::Listening {
        let lv = mic_level.clamp(0.0, 1.0);
        let base_r = 11.0 * k;
        let inner_scale = if config.reduced_motion {
            1.3
        } else {
            1.0 + lv * 0.9
        };
        let inner_alpha = if config.reduced_motion {
            0.2 + lv * 0.5
        } else {
            0.55
        };
        painter.circle_stroke(
            belly_center,
            base_r * inner_scale,
            Stroke::new(
                1.6 * k.clamp(0.8, 1.5),
                with_alpha_f32(pal.canopy, inner_alpha),
            ),
        );
        if !config.reduced_motion {
            let outer_scale = 1.3 + lv * 1.3;
            painter.circle_stroke(
                belly_center,
                base_r * outer_scale,
                Stroke::new(1.2 * k.clamp(0.8, 1.5), with_alpha_f32(pal.canopy, 0.22)),
            );
        }
    }

    // 2. Drop glow shadow matching `BuddyView.glow`.
    let (glow_color, glow_radius, glow_y) = state.glow_spec(dark);
    let glow_center = belly_center + Vec2::new(0.0, glow_y * k * 0.55);
    painter.circle_filled(
        glow_center,
        (9.0 + glow_radius * 0.55) * k,
        glow_color.gamma_multiply(0.45),
    );
    painter.circle_filled(
        glow_center,
        (9.0 + glow_radius * 0.25) * k,
        glow_color.gamma_multiply(0.75),
    );

    // 3. Exact DropShape filled with a multi-stop diagonal linear gradient mesh.
    let perimeter = drop_shape_points(drop_rect, 36);
    let stops = state.body_gradient_stops(dark);
    paint_drop_gradient_mesh(painter, drop_rect, belly_center, &perimeter, stops);

    // 4. Thinking diagonal ShimmerBand strictly masked to the DropShape silhouette.
    if state == DemoBuddyState::Thinking && !config.reduced_motion {
        paint_drop_shimmer_mesh(
            painter,
            drop_rect,
            belly_center,
            &perimeter,
            shimmer_phase(time_s),
            pal.sky,
        );
    }

    // 5. Specular highlight ellipse at (12.5, 12.5), size 9 x 6, rotated -45 degrees.
    let spec_pts = rotated_ellipse_points(map(12.5, 12.5), 4.5 * k, 3.0 * k, -PI * 0.25, 20);
    painter.add(Shape::convex_polygon(
        spec_pts,
        Color32::from_rgba_unmultiplied(255, 255, 255, 89),
        Stroke::NONE,
    ));

    // 6. Optional high-contrast outer outline + crisp white 1.6 pt rim.
    if config.increase_contrast {
        painter.add(Shape::closed_line(
            perimeter.clone(),
            Stroke::new(2.6 * k.clamp(0.8, 1.5), with_alpha_f32(pal.ink, 0.6)),
        ));
    }
    painter.add(Shape::closed_line(
        perimeter,
        Stroke::new(
            1.6 * k.clamp(0.8, 1.5),
            Color32::from_rgba_unmultiplied(255, 255, 255, 242),
        ),
    ));

    // 7. Inner white state glyph centered at (16, 16).
    paint_buddy_inner_glyph(painter, belly_center, k, state);
}

/// Fills the star-shaped `DropShape` with a top-leading -> bottom-trailing 3-stop gradient mesh.
fn paint_drop_gradient_mesh(
    painter: &Painter,
    drop_rect: Rect,
    center: Pos2,
    perimeter: &[Pos2],
    stops: [Color32; 3],
) {
    let n = perimeter.len();
    if n < 3 {
        return;
    }

    let sample_grad = |p: Pos2| {
        let u = ((p.x - drop_rect.left()) / drop_rect.width().max(1.0)).clamp(0.0, 1.0);
        let v = ((p.y - drop_rect.top()) / drop_rect.height().max(1.0)).clamp(0.0, 1.0);
        let t = ((u + v) * 0.5).clamp(0.0, 1.0);
        if t < 0.5 {
            lerp_color32(stops[0], stops[1], t * 2.0)
        } else {
            lerp_color32(stops[1], stops[2], (t - 0.5) * 2.0)
        }
    };

    let mut mesh = Mesh::default();
    mesh.reserve_vertices(1 + n);
    mesh.reserve_triangles(n);

    mesh.colored_vertex(center, sample_grad(center));
    for &pt in perimeter {
        mesh.colored_vertex(pt, sample_grad(pt));
    }
    for i in 0..n {
        let a = (1 + i) as u32;
        let b = (1 + (i + 1) % n) as u32;
        mesh.add_triangle(0, a, b);
    }
    painter.add(Shape::from(mesh));
}

/// Renders the diagonal 25-degree Thinking `ShimmerBand` strictly inside `DropShape` by evaluating
/// the sweeping band across concentric radial rings of the Drop silhouette.
fn paint_drop_shimmer_mesh(
    painter: &Painter,
    drop_rect: Rect,
    center: Pos2,
    perimeter: &[Pos2],
    phase: f32,
    sky: Color32,
) {
    let n = perimeter.len();
    if n < 3 {
        return;
    }
    let k = drop_rect.width() / BUDDY_BASE_SIZE;
    let band_x = -24.0 + 48.0 * phase;
    let angle = 25.0_f32.to_radians();
    let cos_a = angle.cos();
    let sin_a = angle.sin();
    let half_w = 7.0_f32;

    let sample_shimmer = |p: Pos2| -> Color32 {
        // Transform into centered 28x28 local space where the band sweeps across x.
        let lx = (p.x - drop_rect.center().x) / k.max(0.01) - band_x;
        let ly = (p.y - drop_rect.center().y) / k.max(0.01);
        let across = lx * cos_a + ly * sin_a;
        let t = (across + half_w) / (2.0 * half_w);
        if !(0.0..=1.0).contains(&t) {
            return Color32::TRANSPARENT;
        }
        // 4-stop ramp matching SwiftUI ShimmerBand: clear -> white(0.8) -> sky(0.5) -> clear.
        let c0 = Color32::TRANSPARENT;
        let c1 = Color32::from_rgba_unmultiplied(255, 255, 255, 204);
        let c2 = with_alpha_f32(sky, 0.5);
        let c3 = Color32::TRANSPARENT;
        let s = t * 3.0;
        if s < 1.0 {
            lerp_color32(c0, c1, s)
        } else if s < 2.0 {
            lerp_color32(c1, c2, s - 1.0)
        } else {
            lerp_color32(c2, c3, s - 2.0)
        }
    };

    const RINGS: [f32; 4] = [0.25, 0.50, 0.75, 1.0];
    let mut mesh = Mesh::default();
    mesh.reserve_vertices(1 + RINGS.len() * n);
    mesh.reserve_triangles(n + (RINGS.len() - 1) * n * 2);

    mesh.colored_vertex(center, sample_shimmer(center));
    for (ring_idx, &frac) in RINGS.iter().enumerate() {
        let ring_start = (1 + ring_idx * n) as u32;
        for &pt in perimeter {
            let p = Pos2::new(
                center.x + (pt.x - center.x) * frac,
                center.y + (pt.y - center.y) * frac,
            );
            mesh.colored_vertex(p, sample_shimmer(p));
        }
        if ring_idx == 0 {
            for i in 0..n {
                let a = ring_start + i as u32;
                let b = ring_start + ((i + 1) % n) as u32;
                mesh.add_triangle(0, a, b);
            }
        } else {
            let prev_start = (1 + (ring_idx - 1) * n) as u32;
            for i in 0..n {
                let next_i = ((i + 1) % n) as u32;
                let p0 = prev_start + i as u32;
                let p1 = prev_start + next_i;
                let c0 = ring_start + i as u32;
                let c1 = ring_start + next_i;
                mesh.add_triangle(p0, p1, c0);
                mesh.add_triangle(p1, c1, c0);
            }
        }
    }
    painter.add(Shape::from(mesh));
}

/// Paints the white inner state glyph (`BuddyGlyph`): pause bars, `!`, or checkmark.
fn paint_buddy_inner_glyph(painter: &Painter, center: Pos2, k: f32, state: DemoBuddyState) {
    match state {
        DemoBuddyState::Paused => {
            let bar_w = 2.2 * k;
            let bar_h = 7.0 * k;
            let gap = 2.2 * k;
            let r = CornerRadius::same((0.8 * k).round().max(1.0) as u8);
            let left_bar = Rect::from_center_size(
                Pos2::new(center.x - (bar_w + gap) * 0.5, center.y),
                Vec2::new(bar_w, bar_h),
            );
            let right_bar = Rect::from_center_size(
                Pos2::new(center.x + (bar_w + gap) * 0.5, center.y),
                Vec2::new(bar_w, bar_h),
            );
            painter.rect_filled(left_bar, r, Color32::WHITE);
            painter.rect_filled(right_bar, r, Color32::WHITE);
        }
        DemoBuddyState::Error => {
            painter.text(
                center,
                Align2::CENTER_CENTER,
                "!",
                font_semibold(10.5 * k),
                Color32::WHITE,
            );
        }
        DemoBuddyState::Done => {
            let stroke = Stroke::new((1.9 * k).max(1.5), Color32::WHITE);
            let p0 = Pos2::new(center.x - 3.3 * k, center.y + 0.2 * k);
            let p1 = Pos2::new(center.x - 0.8 * k, center.y + 2.7 * k);
            let p2 = Pos2::new(center.x + 3.6 * k, center.y - 2.4 * k);
            painter.line_segment([p0, p1], stroke);
            painter.line_segment([p1, p2], stroke);
        }
        _ => {}
    }
}

/// Paints Freefall's `LabelPill` capsule centered at `center` and returns the `"Stop"` button rect.
fn paint_sheet_label_pill(
    painter: &Painter,
    center: Pos2,
    state: DemoBuddyState,
    text: &str,
    time_s: f64,
    dark: bool,
    config: &BuddySheetConfig,
) -> Rect {
    let pal = sheet_palette(dark);
    let label_color = if state == DemoBuddyState::Thinking && !config.reduced_motion {
        let glow = (0.5 - 0.5 * (shimmer_phase(time_s) * std::f32::consts::TAU).cos()) * 0.45;
        lerp_color32(pal.ink, pal.sky, glow)
    } else {
        pal.ink
    };

    let label_galley = painter.layout_no_wrap(text.to_owned(), font_semibold(12.0), label_color);
    let stop_galley = painter.layout_no_wrap("Stop".to_owned(), font_semibold(12.0), pal.ink);

    let dot_diam = 6.0_f32;
    let gap = 7.0_f32;
    let leading_pad = 10.0_f32;
    let trailing_pad = 2.0_f32;
    let stop_square = 7.0_f32;
    let stop_inner_gap = 4.0_f32;
    let stop_pad_x = 8.0_f32;

    let stop_w = (stop_pad_x * 2.0 + stop_square + stop_inner_gap + stop_galley.size().x)
        .max(LABEL_PILL_STOP_HIT);
    let pill_w = leading_pad + dot_diam + gap + label_galley.size().x + gap + stop_w + trailing_pad;
    let pill_rect = Rect::from_center_size(center, Vec2::new(pill_w, LABEL_PILL_HEIGHT));
    let pill_r = CornerRadius::same((LABEL_PILL_HEIGHT * 0.5).round() as u8);

    // Subtle floating capsule shadow (FloatingSurface).
    painter.rect_filled(
        pill_rect.translate(Vec2::new(0.0, 4.0)),
        pill_r,
        Color32::from_rgba_unmultiplied(0, 0, 0, if dark { 48 } else { 26 }),
    );
    painter.rect_filled(
        pill_rect.translate(Vec2::new(0.0, 1.0)),
        pill_r,
        Color32::from_rgba_unmultiplied(0, 0, 0, 22),
    );

    let fill = if config.solid_surface || config.increase_contrast {
        pal.surface
    } else {
        pal.material_tint
    };
    let stroke = if config.increase_contrast {
        Stroke::new(1.0, with_alpha_f32(pal.ink, 0.35))
    } else {
        Stroke::new(0.5, pal.hairline)
    };
    painter.rect(pill_rect, pill_r, fill, stroke, StrokeKind::Inside);

    // State dot (pulses opacity while Listening).
    let dot_alpha = if state == DemoBuddyState::Listening {
        listening_dot_opacity(time_s, config.reduced_motion)
    } else {
        1.0
    };
    let dot_center = Pos2::new(pill_rect.left() + leading_pad + dot_diam * 0.5, center.y);
    painter.circle_filled(
        dot_center,
        dot_diam * 0.5,
        with_alpha_f32(state.dot_color(dark), dot_alpha),
    );

    // State label text.
    let text_x = dot_center.x + dot_diam * 0.5 + gap;
    painter.galley(
        Pos2::new(text_x, center.y - label_galley.size().y * 0.5),
        label_galley,
        label_color,
    );

    // "Stop" capsule button (min height = 24 pt).
    let stop_rect = Rect::from_min_size(
        Pos2::new(
            pill_rect.right() - trailing_pad - stop_w,
            center.y - LABEL_PILL_STOP_HIT * 0.5,
        ),
        Vec2::new(stop_w, LABEL_PILL_STOP_HIT),
    );
    let stop_r = CornerRadius::same((LABEL_PILL_STOP_HIT * 0.5).round() as u8);
    painter.rect_filled(stop_rect, stop_r, with_alpha_f32(pal.ink, 0.10));

    let sq_rect = Rect::from_center_size(
        Pos2::new(stop_rect.left() + stop_pad_x + stop_square * 0.5, center.y),
        Vec2::splat(stop_square),
    );
    painter.rect_filled(sq_rect, CornerRadius::same(2), pal.ink);
    painter.galley(
        Pos2::new(
            sq_rect.right() + stop_inner_gap,
            center.y - stop_galley.size().y * 0.5,
        ),
        stop_galley,
        pal.ink,
    );

    stop_rect
}

// ============================================================================
// Color & Geometry Helpers
// ============================================================================

fn with_alpha(color: Color32, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha)
}

fn with_alpha_f32(color: Color32, alpha: f32) -> Color32 {
    let a = (alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), a)
}

fn lerp_color32(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let lerp = |x: u8, y: u8| -> u8 {
        (f32::from(x) + (f32::from(y) - f32::from(x)) * t)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    let alpha = lerp(a.a(), b.a());
    let r = lerp(a.r(), b.r()).min(alpha);
    let g = lerp(a.g(), b.g()).min(alpha);
    let b_ch = lerp(a.b(), b.b()).min(alpha);
    Color32::from_rgba_premultiplied(r, g, b_ch, alpha)
}

fn rotated_ellipse_points(
    center: Pos2,
    rx: f32,
    ry: f32,
    angle_rad: f32,
    segments: usize,
) -> Vec<Pos2> {
    let cos_r = angle_rad.cos();
    let sin_r = angle_rad.sin();
    let mut pts = Vec::with_capacity(segments);
    for i in 0..segments {
        let a = std::f32::consts::TAU * (i as f32) / (segments as f32);
        let lx = rx * a.cos();
        let ly = ry * a.sin();
        pts.push(Pos2::new(
            center.x + lx * cos_r - ly * sin_r,
            center.y + lx * sin_r + ly * cos_r,
        ));
    }
    pts
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_card_defaults_and_mutations_match_swift_reference() {
        let mut card = DemoCard::new();
        assert!(card.is_query_empty());
        assert_eq!(card.query, "");
        assert_eq!(card.result, "No search yet");
        assert_eq!(card.display_query(), "Search");
        assert_eq!(card.query_text_color(), LIGHT_GRAY);
        assert!((card.search_field_stroke().width - 0.5).abs() < 1e-6);

        card.set_query("Jev");
        assert!(!card.is_query_empty());
        assert_eq!(card.display_query(), "Jev");
        assert_eq!(card.query_text_color(), LIGHT_INK);
        assert!((card.search_field_stroke().width - 1.5).abs() < 1e-6);

        card.set_result("Results for Jev");
        assert_eq!(card.result, "Results for Jev");

        card.clear_query();
        assert!(card.is_query_empty());
        assert_eq!(card.result, "Results for Jev");

        card.reset();
        assert!(card.is_query_empty());
        assert_eq!(card.result, DEFAULT_DEMO_RESULT);
    }

    #[test]
    fn demo_stage_layout_matches_offset_and_dimensions() {
        let stage_rect = Rect::from_min_size(Pos2::ZERO, DEMO_STAGE_DEFAULT_SIZE);
        let layout = compute_demo_stage_layout(stage_rect, 64.0);

        assert_eq!(layout.card_rect.size(), DEMO_CARD_SIZE);
        assert_eq!(
            layout.card_rect.center(),
            stage_rect.center() + DEMO_CARD_OFFSET
        );
        // Card center at (300 - 60, 180 - 20) = (240, 160), so card spans x=60..420, y=65..255.
        assert!((layout.card_rect.left() - 60.0).abs() < 1e-4);
        assert!((layout.card_rect.top() - 65.0).abs() < 1e-4);

        // Search field is 220 x 26 and button sits 8 pt to its right.
        assert_eq!(layout.search_field_rect.size(), Vec2::new(220.0, 26.0));
        assert_eq!(layout.search_button_rect.height(), 26.0);
        assert!(
            (layout.search_button_rect.left() - (layout.search_field_rect.right() + 8.0)).abs()
                < 1e-4
        );
        assert!(layout.card_rect.contains_rect(layout.search_field_rect));
        assert!(layout.card_rect.contains_rect(layout.search_button_rect));

        // Traffic dots are strictly ordered left-to-right at equal spacing.
        let step = TRAFFIC_DOT_DIAMETER + TRAFFIC_DOT_SPACING;
        assert!(
            (layout.traffic_dot_centers[1].x - layout.traffic_dot_centers[0].x - step).abs() < 1e-4
        );
        assert!(
            (layout.traffic_dot_centers[2].x - layout.traffic_dot_centers[1].x - step).abs() < 1e-4
        );
    }

    #[test]
    fn altitude_gradient_samples_exact_stops_and_clamps() {
        assert_eq!(altitude_gradient_color(-1.0), ALTITUDE_GRADIENT_STOPS[0]);
        assert_eq!(altitude_gradient_color(0.0), ALTITUDE_GRADIENT_STOPS[0]);
        assert_eq!(
            altitude_gradient_color(1.0 / 3.0),
            ALTITUDE_GRADIENT_STOPS[1]
        );
        assert_eq!(
            altitude_gradient_color(2.0 / 3.0),
            ALTITUDE_GRADIENT_STOPS[2]
        );
        assert_eq!(altitude_gradient_color(1.0), ALTITUDE_GRADIENT_STOPS[3]);
        assert_eq!(altitude_gradient_color(2.0), ALTITUDE_GRADIENT_STOPS[3]);
        assert_eq!(
            altitude_gradient_color(f32::NAN),
            ALTITUDE_GRADIENT_STOPS[0]
        );
    }

    #[test]
    fn buddy_sheet_entries_match_swift_design_strip() {
        assert_eq!(BUDDY_SHEET_ENTRIES.len(), 7);
        assert_eq!(BUDDY_SHEET_ENTRIES[0].state, DemoBuddyState::Idle);
        assert!(!BUDDY_SHEET_ENTRIES[0].shows_pill());
        assert_eq!(BUDDY_SHEET_ENTRIES[0].card_title(), "Idle");

        for entry in &BUDDY_SHEET_ENTRIES[1..] {
            assert!(entry.shows_pill());
        }

        // Error card shows "Can't find Search" in the pill, but "Error" as the card title.
        let err = BUDDY_SHEET_ENTRIES[5];
        assert_eq!(err.state, DemoBuddyState::Error);
        assert_eq!(err.pill_label, "Can't find Search");
        assert_eq!(err.card_title(), "Error");
        assert_eq!(err.description, "One shake, plain words");

        // Preferred size: 7*150 + 6*12 + 32 = 1154, height: 120 + 40 + 20 + 32 = 212.
        assert_eq!(BuddySheetView::preferred_size(), Vec2::new(1154.0, 212.0));
    }

    #[test]
    fn animation_curves_and_drop_geometry_stay_within_bounds() {
        for i in 0..100 {
            let t = f64::from(i) * 0.13;
            let mic = sheet_mic_level(t);
            assert!((0.09..=0.81).contains(&mic), "mic({t}) = {mic}");

            let phase = shimmer_phase(t);
            assert!((0.0..1.0).contains(&phase), "phase({t}) = {phase}");

            let alpha = listening_dot_opacity(t, false);
            assert!((0.10..=1.0).contains(&alpha), "alpha({t}) = {alpha}");
        }
        assert_eq!(listening_dot_opacity(0.6, true), 1.0);
        assert_eq!(sheet_mic_level(f64::NAN), 0.45);
        assert_eq!(shimmer_phase(f64::INFINITY), 0.0);

        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::splat(28.0));
        let pts = drop_shape_points(rect, 32);
        assert_eq!(pts.len(), 34);
        assert_eq!(pts[0], Pos2::new(3.0, 3.0));
        // Every belly point sits at radius ~9 from (16, 16).
        for &p in &pts[1..] {
            let d = p.distance(Pos2::new(16.0, 16.0));
            assert!((d - 9.0).abs() < 1e-3, "expected r=9, got {d}");
        }
    }

    #[test]
    fn headless_egui_renders_demo_stage_and_valid_meshes() {
        let ctx = egui::Context::default();
        crate::theme::apply_studio_visuals(&ctx);
        let stage = DemoStageView::new(
            DemoCard::new()
                .with_query("Jev")
                .with_result("Results for Jev"),
        );

        let mut layout_out = None;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let (resp, layout) = stage.show_default(ui);
            assert_eq!(resp.rect.size(), DEMO_STAGE_DEFAULT_SIZE);
            layout_out = Some(layout);
        });
        out.textures_delta.clear();

        assert!(layout_out.is_some());
        assert!(!out.shapes.is_empty());
        for clipped in &out.shapes {
            if let Shape::Mesh(mesh) = &clipped.shape {
                assert!(mesh.is_valid(), "demo stage emitted invalid mesh");
            }
        }
    }

    #[test]
    fn headless_egui_renders_buddy_sheet_and_handles_stop_click() {
        let ctx = egui::Context::default();
        crate::theme::apply_studio_visuals(&ctx);
        let sheet = BuddySheetView::with_config(BuddySheetConfig {
            dark_override: Some(true),
            reduced_motion: false,
            increase_contrast: true,
            solid_surface: false,
            animate: false,
            time_override_s: Some(1.25),
        });

        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 320.0));
        let base_input = egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        };

        // First pass: render full strip and locate the Working pill's Stop button.
        let mut working_stop = None;
        let mut out = ctx.run_ui(base_input.clone(), |ui| {
            let res = sheet.show(ui);
            assert_eq!(res.response.rect.size(), BuddySheetView::preferred_size());
            assert!(res.stop_button_rects[0].is_none()); // Idle has no pill
            for (idx, rect) in res.stop_button_rects.iter().enumerate().skip(1) {
                assert!(
                    rect.is_some(),
                    "state idx {idx} should expose Stop button rect"
                );
            }
            working_stop = res.stop_button_rects[3];
        });
        out.textures_delta.clear();
        for clipped in &out.shapes {
            if let Shape::Mesh(mesh) = &clipped.shape {
                assert!(mesh.is_valid(), "buddy sheet emitted invalid mesh");
            }
        }

        let stop_center = working_stop.expect("working stop rect").center();
        let press = egui::RawInput {
            screen_rect: Some(screen),
            events: vec![
                egui::Event::PointerMoved(stop_center),
                egui::Event::PointerButton {
                    pos: stop_center,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let mut out = ctx.run_ui(press, |ui| {
            let _ = sheet.show(ui);
        });
        out.textures_delta.clear();

        let release = egui::RawInput {
            screen_rect: Some(screen),
            events: vec![
                egui::Event::PointerMoved(stop_center),
                egui::Event::PointerButton {
                    pos: stop_center,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let mut clicked_state = None;
        let mut out = ctx.run_ui(release, |ui| {
            clicked_state = sheet.show(ui).stopped_state;
        });
        out.textures_delta.clear();

        assert_eq!(clicked_state, Some(DemoBuddyState::Working));
    }
}
