//! Pure-Rust port of OpenSky's non-clipping overlay callout label placement math
//! (`opensky/app/label.js` + pointer layout constants from `opensky/app/label.css`).
//!
//! Computes viewport-clamped bounding rectangles and anchor-relative offsets for:
//! - Point callout labels (`place_label`, `place_label_normalized`) with an auto-flipping
//!   pointer peak that stays clear of the target coordinate and viewport edges.
//! - Box/line mark captions (`place_caption`, `place_caption_with_insets`) positioned
//!   underneath a mark by default, or flipped above near the bottom edge of the viewport.

/// Minimum clearance in logical pixels from any viewport edge (`inside`).
pub const EDGE_MARGIN: f32 = 8.0;

/// Vertical distance in logical pixels from a point anchor to its callout label bubble.
pub const LABEL_OFFSET: f32 = 38.0;

/// Vertical gap in logical pixels between a box/line mark and its caption bubble.
pub const CAPTION_GAP: f32 = 12.0;

/// OpenSky normalized coordinate space denominator (`0..=1000`).
pub const COORD_SCALE: f32 = 1000.0;

/// Maximum bubble width in logical pixels from OpenSky's `label.css`.
pub const LABEL_MAX_WIDTH: f32 = 280.0;

/// Width of the callout pointer chevron in logical pixels (`label.css`: `.label svg`).
pub const POINTER_WIDTH: f32 = 40.0;

/// Height of the callout pointer chevron in logical pixels (`label.css`: `.label svg`).
pub const POINTER_HEIGHT: f32 = 31.0;

/// Horizontal offset centering the pointer peak on the anchor `x` coordinate.
pub const POINTER_LEFT_OFFSET: f32 = -20.0;

/// SVG path data for OpenSky's pointer peak (`label.js`: `pointer()`).
pub const POINTER_SVG_PATH: &str = "M18 87 65 29q4-5 7 1l37 57-38-24z";

/// Windows-specific SVG viewBox centering the outer edge of the stroked peak on the target.
pub const POINTER_VIEWBOX_WINDOWS: ViewBox = ViewBox {
    min_x: 14.43,
    min_y: 22.727,
    width: 108.0,
    height: 84.0,
};

/// Non-Windows SVG viewBox for the callout pointer peak.
pub const POINTER_VIEWBOX_DEFAULT: ViewBox = ViewBox {
    min_x: 14.5,
    min_y: 22.0,
    width: 108.0,
    height: 84.0,
};

/// 2D point or offset in logical pixels.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Point2 {
    pub x: f32,
    pub y: f32,
}

impl Point2 {
    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

/// 2D dimensions in logical pixels.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Size2 {
    pub width: f32,
    pub height: f32,
}

impl Size2 {
    #[inline]
    pub const fn new(width: f32, height: f32) -> Self {
        Self { width, height }
    }

    /// Maximum bubble height allowed inside this viewport (`calc(100vh - 16px)`).
    #[inline]
    pub fn max_label_height(self) -> f32 {
        (self.height - 2.0 * EDGE_MARGIN).max(0.0)
    }
}

/// Axis-aligned rectangle in logical viewport coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rect2 {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl Rect2 {
    #[inline]
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[inline]
    pub fn right(self) -> f32 {
        self.x + self.width
    }

    #[inline]
    pub fn bottom(self) -> f32 {
        self.y + self.height
    }

    #[inline]
    pub fn center_x(self) -> f32 {
        self.x + self.width / 2.0
    }

    #[inline]
    pub fn center_y(self) -> f32 {
        self.y + self.height / 2.0
    }

    /// Returns `true` when this rectangle lies fully inside `viewport` with at least `margin`
    /// logical pixels of clearance on every edge.
    #[inline]
    pub fn fits_within_margin(self, viewport: Size2, margin: f32) -> bool {
        self.x >= margin
            && self.y >= margin
            && self.right() <= viewport.width - margin
            && self.bottom() <= viewport.height - margin
    }
}

/// Inner border offsets corresponding to DOM `el.clientLeft` and `el.clientTop`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BorderInsets {
    pub left: f32,
    pub top: f32,
}

impl BorderInsets {
    pub const ZERO: Self = Self {
        left: 0.0,
        top: 0.0,
    };

    #[inline]
    pub const fn new(left: f32, top: f32) -> Self {
        Self { left, top }
    }
}

/// SVG `viewBox` rectangle for the callout pointer chevron.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewBox {
    pub min_x: f32,
    pub min_y: f32,
    pub width: f32,
    pub height: f32,
}

impl ViewBox {
    /// Returns the platform-calibrated pointer `viewBox` matching `label.js`.
    #[inline]
    pub const fn for_platform(is_windows: bool) -> Self {
        if is_windows {
            POINTER_VIEWBOX_WINDOWS
        } else {
            POINTER_VIEWBOX_DEFAULT
        }
    }

    /// Returns the pointer `viewBox` for the current compilation target.
    #[inline]
    pub const fn for_current_platform() -> Self {
        Self::for_platform(cfg!(target_os = "windows"))
    }
}

/// Which vertical side of the anchor or mark a bubble was placed on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VerticalSide {
    Above,
    Below,
}

impl VerticalSide {
    #[inline]
    pub const fn is_below(self) -> bool {
        matches!(self, Self::Below)
    }
}

/// Positioned geometry for the pointer chevron attached to a point callout label.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointerGeometry {
    /// Bounding rectangle in logical viewport coordinates.
    pub bounds: Rect2,
    /// Rotation in degrees (`180.0` pointing down when label is above, `0.0` pointing up when below).
    pub rotation_deg: f32,
    /// Platform-calibrated SVG `viewBox`.
    pub view_box: ViewBox,
}

/// Result of placing a point callout label (`placeLabel` in `label.js`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LabelPlacement {
    /// Exact target coordinate in logical viewport pixels.
    pub anchor: Point2,
    /// Whether the label was placed above (default) or flipped below the target.
    pub side: VerticalSide,
    /// Clamped non-clipping label rectangle in logical viewport coordinates.
    pub bubble: Rect2,
    /// Label `(left, top)` offset relative to `anchor` (`label.style.left` / `label.style.top`).
    pub relative_offset: Point2,
    /// Pointer chevron geometry whose tip lands on `anchor`.
    pub pointer: PointerGeometry,
}

/// Result of placing a caption bubble next to a box or line mark (`placeCaption` in `label.js`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaptionPlacement {
    /// Whether the caption was placed below (default) or flipped above the mark.
    pub side: VerticalSide,
    /// Clamped non-clipping caption rectangle in logical viewport coordinates.
    pub bubble: Rect2,
    /// Caption `(left, top)` offset relative to the mark's inner content origin
    /// (`mark.x + border_insets.left`, `mark.y + border_insets.top`).
    pub relative_offset: Point2,
}

/// Tunable geometry parameters for callout and caption placement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlacementConfig {
    pub margin: f32,
    pub label_offset: f32,
    pub caption_gap: f32,
    pub is_windows: bool,
}

impl Default for PlacementConfig {
    #[inline]
    fn default() -> Self {
        Self {
            margin: EDGE_MARGIN,
            label_offset: LABEL_OFFSET,
            caption_gap: CAPTION_GAP,
            is_windows: cfg!(target_os = "windows"),
        }
    }
}

/// Clamps `value` to `[EDGE_MARGIN, max - EDGE_MARGIN]`, preferring `EDGE_MARGIN` if
/// `max < 2.0 * EDGE_MARGIN`.
///
/// Exact Rust equivalent of `const inside = (value, max) => Math.max(8, Math.min(value, max - 8));`.
#[inline]
pub fn inside(value: f32, max: f32) -> f32 {
    inside_with_margin(value, max, EDGE_MARGIN)
}

/// Clamps `value` to `[margin, max - margin]` without panicking when `max < 2.0 * margin`.
///
/// Order matches JavaScript `Math.max(margin, Math.min(value, max - margin))`: when the
/// available span is smaller than `2 * margin`, the result pins cleanly to `margin`.
#[inline]
pub fn inside_with_margin(value: f32, max: f32, margin: f32) -> f32 {
    value.min(max - margin).max(margin)
}

/// Converts OpenSky's `0..=1000` normalized screen coordinates into logical viewport pixels.
#[inline]
pub fn normalized_to_viewport(norm_x: f32, norm_y: f32, viewport: Size2) -> Point2 {
    Point2 {
        x: (norm_x * viewport.width) / COORD_SCALE,
        y: (norm_y * viewport.height) / COORD_SCALE,
    }
}

/// Returns the platform-calibrated pointer `viewBox` (`label.js`: `pointer()`).
#[inline]
pub const fn pointer_view_box(is_windows: bool) -> ViewBox {
    ViewBox::for_platform(is_windows)
}

/// Places a point callout label around `anchor` using OpenSky's default geometry constants.
///
/// Equivalent to `placeLabel(el, step, x, y)` in `opensky/app/label.js`.
#[inline]
pub fn place_label(anchor: Point2, label_size: Size2, viewport: Size2) -> LabelPlacement {
    place_label_with_config(anchor, label_size, viewport, PlacementConfig::default())
}

/// Places a point callout label from OpenSky's `0..=1000` normalized coordinates.
///
/// Equivalent to calling `placeLabel(el, step)` with default `x`/`y` arguments in `label.js`.
#[inline]
pub fn place_label_normalized(
    norm_x: f32,
    norm_y: f32,
    label_size: Size2,
    viewport: Size2,
) -> LabelPlacement {
    let anchor = normalized_to_viewport(norm_x, norm_y, viewport);
    place_label(anchor, label_size, viewport)
}

/// Places a point callout label around `anchor` with custom [`PlacementConfig`].
pub fn place_label_with_config(
    anchor: Point2,
    label_size: Size2,
    viewport: Size2,
    config: PlacementConfig,
) -> LabelPlacement {
    let below = anchor.y < label_size.height + config.label_offset + config.margin
        && anchor.y < viewport.height / 2.0;

    let abs_left = inside_with_margin(
        anchor.x - label_size.width / 2.0,
        viewport.width - label_size.width,
        config.margin,
    );
    let raw_top = if below {
        anchor.y + config.label_offset
    } else {
        anchor.y - config.label_offset - label_size.height
    };
    let abs_top = inside_with_margin(raw_top, viewport.height - label_size.height, config.margin);

    let bubble = Rect2::new(abs_left, abs_top, label_size.width, label_size.height);
    let relative_offset = Point2::new(abs_left - anchor.x, abs_top - anchor.y);

    let pointer_top = if below {
        anchor.y
    } else {
        anchor.y - POINTER_HEIGHT
    };
    let pointer = PointerGeometry {
        bounds: Rect2::new(
            anchor.x + POINTER_LEFT_OFFSET,
            pointer_top,
            POINTER_WIDTH,
            POINTER_HEIGHT,
        ),
        rotation_deg: if below { 0.0 } else { 180.0 },
        view_box: ViewBox::for_platform(config.is_windows),
    };

    LabelPlacement {
        anchor,
        side: if below {
            VerticalSide::Below
        } else {
            VerticalSide::Above
        },
        bubble,
        relative_offset,
        pointer,
    }
}

/// Places a caption bubble underneath (or above, near the bottom edge) a box or line mark
/// using default [`PlacementConfig`] and zero border insets.
///
/// Equivalent to `placeCaption(el, text)` in `opensky/app/label.js`.
#[inline]
pub fn place_caption(mark: Rect2, label_size: Size2, viewport: Size2) -> CaptionPlacement {
    place_caption_with_insets(
        mark,
        BorderInsets::ZERO,
        label_size,
        viewport,
        PlacementConfig::default(),
    )
}

/// Places a caption bubble next to a box or line mark, subtracting `border_insets`
/// (`el.clientLeft` / `el.clientTop`) from the returned `relative_offset`.
pub fn place_caption_with_insets(
    mark: Rect2,
    border_insets: BorderInsets,
    label_size: Size2,
    viewport: Size2,
    config: PlacementConfig,
) -> CaptionPlacement {
    let under = mark.y + mark.height + config.caption_gap;
    let fits_under = under + label_size.height <= viewport.height - config.margin;
    let raw_top = if fits_under {
        under
    } else {
        mark.y - config.caption_gap - label_size.height
    };
    let raw_left = mark.x + (mark.width - label_size.width) / 2.0;

    let abs_left = inside_with_margin(raw_left, viewport.width - label_size.width, config.margin);
    let abs_top = inside_with_margin(raw_top, viewport.height - label_size.height, config.margin);

    CaptionPlacement {
        side: if fits_under {
            VerticalSide::Below
        } else {
            VerticalSide::Above
        },
        bubble: Rect2::new(abs_left, abs_top, label_size.width, label_size.height),
        relative_offset: Point2::new(
            abs_left - mark.x - border_insets.left,
            abs_top - mark.y - border_insets.top,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VIEWPORT_1080P: Size2 = Size2::new(1920.0, 1080.0);

    fn assert_approx(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() <= 1e-4,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn inside_clamps_within_default_margin() {
        assert_approx(inside(500.0, 1000.0), 500.0);
        assert_approx(inside(2.0, 1000.0), 8.0);
        assert_approx(inside(-50.0, 1000.0), 8.0);
        assert_approx(inside(995.0, 1000.0), 992.0);
        assert_approx(inside(1500.0, 1000.0), 992.0);
    }

    #[test]
    fn inside_pins_to_margin_when_span_is_collapsed() {
        // Matches JS Math.max(8, Math.min(value, max - 8)) without panicking.
        assert_approx(inside(50.0, 10.0), 8.0);
        assert_approx(inside(-10.0, 0.0), 8.0);
        assert_approx(inside(0.0, -20.0), 8.0);
    }

    #[test]
    fn normalized_coordinates_scale_to_viewport() {
        let p = normalized_to_viewport(500.0, 250.0, VIEWPORT_1080P);
        assert_approx(p.x, 960.0);
        assert_approx(p.y, 270.0);
    }

    #[test]
    fn place_label_centered_above_target_in_open_space() {
        let anchor = Point2::new(960.0, 540.0);
        let label = Size2::new(160.0, 36.0);
        let res = place_label(anchor, label, VIEWPORT_1080P);

        assert_eq!(res.side, VerticalSide::Above);
        assert!(!res.side.is_below());
        assert_approx(res.bubble.x, 880.0);
        assert_approx(res.bubble.y, 540.0 - 38.0 - 36.0);
        assert_approx(res.relative_offset.x, -80.0);
        assert_approx(res.relative_offset.y, -74.0);
        assert!(res.bubble.fits_within_margin(VIEWPORT_1080P, EDGE_MARGIN));

        // Pointer sits above anchor, rotated 180 deg to point down at (960, 540).
        assert_approx(res.pointer.bounds.x, 940.0);
        assert_approx(res.pointer.bounds.y, 509.0);
        assert_approx(res.pointer.bounds.width, 40.0);
        assert_approx(res.pointer.bounds.height, 31.0);
        assert_approx(res.pointer.rotation_deg, 180.0);
    }

    #[test]
    fn place_label_flips_below_near_top_edge() {
        let anchor = Point2::new(400.0, 40.0);
        let label = Size2::new(120.0, 32.0);
        // 40 < 32 + 38 + 8 (78) && 40 < 540 => below = true
        let res = place_label(anchor, label, VIEWPORT_1080P);

        assert_eq!(res.side, VerticalSide::Below);
        assert!(res.side.is_below());
        assert_approx(res.bubble.x, 340.0);
        assert_approx(res.bubble.y, 40.0 + 38.0);
        assert_approx(res.relative_offset.x, -60.0);
        assert_approx(res.relative_offset.y, 38.0);
        assert!(res.bubble.fits_within_margin(VIEWPORT_1080P, EDGE_MARGIN));

        // Pointer sits below anchor, unrotated to point up at (400, 40).
        assert_approx(res.pointer.bounds.x, 380.0);
        assert_approx(res.pointer.bounds.y, 40.0);
        assert_approx(res.pointer.rotation_deg, 0.0);
    }

    #[test]
    fn place_label_does_not_flip_below_when_in_bottom_half_with_tall_bubble() {
        // Tall bubble (h = 600) in a 1080px viewport: anchor at y = 600 satisfies
        // y < h + offset + 8 (600 < 646), but NOT y < innerHeight / 2 (600 < 540).
        let anchor = Point2::new(500.0, 600.0);
        let label = Size2::new(200.0, 600.0);
        let res = place_label(anchor, label, VIEWPORT_1080P);

        assert_eq!(res.side, VerticalSide::Above);
        // raw_top = 600 - 38 - 600 = -38, clamped to EDGE_MARGIN = 8.
        assert_approx(res.bubble.y, 8.0);
        assert!(res.bubble.fits_within_margin(VIEWPORT_1080P, EDGE_MARGIN));
    }

    #[test]
    fn place_label_clamps_horizontally_at_left_and_right_edges() {
        let label = Size2::new(200.0, 40.0);

        let left = place_label(Point2::new(10.0, 500.0), label, VIEWPORT_1080P);
        assert_approx(left.bubble.x, 8.0);
        assert_approx(left.relative_offset.x, -2.0);
        assert!(left.bubble.fits_within_margin(VIEWPORT_1080P, EDGE_MARGIN));

        let right = place_label(Point2::new(1910.0, 500.0), label, VIEWPORT_1080P);
        assert_approx(right.bubble.x, 1920.0 - 200.0 - 8.0);
        assert_approx(right.bubble.right(), 1912.0);
        assert_approx(right.relative_offset.x, 1712.0 - 1910.0);
        assert!(right.bubble.fits_within_margin(VIEWPORT_1080P, EDGE_MARGIN));
    }

    #[test]
    fn place_label_normalized_matches_explicit_viewport_anchor() {
        let label = Size2::new(150.0, 34.0);
        let from_norm = place_label_normalized(250.0, 500.0, label, VIEWPORT_1080P);
        let from_px = place_label(Point2::new(480.0, 540.0), label, VIEWPORT_1080P);
        assert_eq!(from_norm, from_px);
    }

    #[test]
    fn place_caption_under_mark_by_default() {
        let mark = Rect2::new(300.0, 200.0, 120.0, 50.0);
        let label = Size2::new(180.0, 34.0);
        let res = place_caption(mark, label, VIEWPORT_1080P);

        assert_eq!(res.side, VerticalSide::Below);
        // left = 300 + (120 - 180) / 2 = 270
        assert_approx(res.bubble.x, 270.0);
        // under = 200 + 50 + 12 = 262
        assert_approx(res.bubble.y, 262.0);
        assert_approx(res.relative_offset.x, -30.0);
        assert_approx(res.relative_offset.y, 62.0);
        assert!(res.bubble.fits_within_margin(VIEWPORT_1080P, EDGE_MARGIN));
    }

    #[test]
    fn place_caption_flips_above_near_bottom_edge() {
        let mark = Rect2::new(800.0, 1000.0, 100.0, 50.0);
        let label = Size2::new(140.0, 40.0);
        // under = 1000 + 50 + 12 = 1062; under + 40 = 1102 > 1080 - 8 (1072) => flip above.
        let res = place_caption(mark, label, VIEWPORT_1080P);

        assert_eq!(res.side, VerticalSide::Above);
        // top = 1000 - 12 - 40 = 948
        assert_approx(res.bubble.y, 948.0);
        assert_approx(res.bubble.x, 780.0);
        assert!(res.bubble.fits_within_margin(VIEWPORT_1080P, EDGE_MARGIN));
    }

    #[test]
    fn place_caption_subtracts_border_insets_and_clamps_edges() {
        // Simulates a `.box` with `border: 3px solid` near the right edge.
        let mark = Rect2::new(1820.0, 400.0, 80.0, 40.0);
        let label = Size2::new(200.0, 36.0);
        let insets = BorderInsets::new(3.0, 3.0);
        let res = place_caption_with_insets(
            mark,
            insets,
            label,
            VIEWPORT_1080P,
            PlacementConfig::default(),
        );

        assert_eq!(res.side, VerticalSide::Below);
        assert_approx(res.bubble.x, 1920.0 - 200.0 - 8.0);
        assert_approx(res.bubble.y, 452.0);
        assert_approx(res.relative_offset.x, 1712.0 - 1820.0 - 3.0);
        assert_approx(res.relative_offset.y, 452.0 - 400.0 - 3.0);
        assert!(res.bubble.fits_within_margin(VIEWPORT_1080P, EDGE_MARGIN));
    }

    #[test]
    fn place_caption_exact_bottom_boundary_stays_below() {
        // under = 1000 + 20 + 12 = 1032; under + 40 = 1072 == 1080 - 8 => stays below (`<=`).
        let mark = Rect2::new(500.0, 1000.0, 100.0, 20.0);
        let label = Size2::new(100.0, 40.0);
        let res = place_caption(mark, label, VIEWPORT_1080P);

        assert_eq!(res.side, VerticalSide::Below);
        assert_approx(res.bubble.y, 1032.0);
        assert_approx(res.bubble.bottom(), 1072.0);
    }

    #[test]
    fn pointer_viewbox_matches_platform_calibration() {
        let win = pointer_view_box(true);
        assert_approx(win.min_x, 14.43);
        assert_approx(win.min_y, 22.727);
        assert_approx(win.width, 108.0);
        assert_approx(win.height, 84.0);

        let other = pointer_view_box(false);
        assert_approx(other.min_x, 14.5);
        assert_approx(other.min_y, 22.0);
        assert_approx(other.width, 108.0);
        assert_approx(other.height, 84.0);
    }

    #[test]
    fn tiny_viewport_never_panics_and_pins_to_margin() {
        let tiny = Size2::new(100.0, 40.0);
        let label = Size2::new(280.0, 60.0);

        let pt = place_label(Point2::new(50.0, 10.0), label, tiny);
        assert_approx(pt.bubble.x, EDGE_MARGIN);
        assert_approx(pt.bubble.y, EDGE_MARGIN);

        let cap = place_caption(Rect2::new(20.0, 10.0, 60.0, 20.0), label, tiny);
        assert_approx(cap.bubble.x, EDGE_MARGIN);
        assert_approx(cap.bubble.y, EDGE_MARGIN);
    }

    #[test]
    fn max_label_height_clamps_at_zero() {
        assert_approx(VIEWPORT_1080P.max_label_height(), 1064.0);
        assert_approx(Size2::new(100.0, 10.0).max_label_height(), 0.0);
    }
}
