//! Pure-Rust port of Freefall's `DrawGeometry.swift` (and companion geometry helpers
//! from `DrawLayer.swift` / `Mapping.swift` / `Draw.swift`).
//!
//! Global coordinates follow Quartz/desktop screen points: origin at the main
//! display's top-left, Y increasing downward, and secondary displays positioned at
//! their virtual-desktop bounds origin (which may be negative).

use std::borrow::Cow;
use std::f64::consts::PI;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Limits and timing defaults mirrored from Freefall `DrawLimits` / `DrawGeometry`.
pub mod draw_limits {
    /// Maximum number of drawings on screen simultaneously before non-kept eviction.
    pub const MAX_ON_SCREEN: usize = 24;
    /// Maximum number of `keep` (pinned) drawings allowed at once.
    pub const MAX_KEPT: usize = 8;
    /// Default visible hold time in seconds before fade-out (unless kept).
    pub const LIFE_SECS: f64 = 6.0;
    /// Default stroke draw-on duration in seconds.
    pub const DEFAULT_DRAW_TIME_SECS: f64 = 0.45;
    /// Minimum allowed alpha byte for `#RRGGBBAA` colors (floor = `0x40`).
    pub const MIN_ALPHA: u8 = 0x40;
    /// Default reach distance in points for `arrow_to_element`.
    pub const DEFAULT_ARROW_REACH: f64 = 90.0;
    /// Default arrowhead wing length in points.
    pub const DEFAULT_HEAD_SIZE: f64 = 14.0;
    /// Default polygon segment count when tessellating circles and ellipses.
    pub const DEFAULT_ELLIPSE_SEGMENTS: usize = 72;
    /// Default margin in points when placing cards/callouts on a display.
    pub const DEFAULT_CARD_MARGIN: f64 = 16.0;
    /// Default top inset (menu bar clearance) in points for display card placement.
    pub const DEFAULT_CARD_TOP_INSET: f64 = 40.0;
    /// Horizontal/vertical gap in points between a card/callout and its anchor.
    pub const CARD_ANCHOR_GAP: f64 = 14.0;
    /// Diameter of a step badge disc in points (`DrawMetrics.badge`).
    pub const STEP_BADGE_DIAMETER: f64 = 26.0;
}

// ---------------------------------------------------------------------------
// Core 2D geometry primitives (CoreGraphics-compatible semantics)
// ---------------------------------------------------------------------------

/// A 2D point in global or local display points (Y increases downward).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Point2D {
    pub x: f64,
    pub y: f64,
}

impl Point2D {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn offset_by(self, dx: f64, dy: f64) -> Self {
        Self {
            x: self.x + dx,
            y: self.y + dy,
        }
    }

    #[inline]
    pub fn distance_to(self, other: Self) -> f64 {
        (other.x - self.x).hypot(other.y - self.y)
    }
}

/// A 2D extent in points.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Size2D {
    pub width: f64,
    pub height: f64,
}

impl Size2D {
    pub const ZERO: Self = Self {
        width: 0.0,
        height: 0.0,
    };

    #[inline]
    pub const fn new(width: f64, height: f64) -> Self {
        Self { width, height }
    }
}

/// An axis-aligned rectangle matching CoreGraphics `CGRect` conventions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Rect2D {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Rect2D {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        width: 0.0,
        height: 0.0,
    };

    /// Sentinel null rectangle (equivalent to `CGRect.null`).
    pub const NULL: Self = Self {
        x: f64::INFINITY,
        y: f64::INFINITY,
        width: 0.0,
        height: 0.0,
    };

    #[inline]
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[inline]
    pub const fn from_origin_size(origin: Point2D, size: Size2D) -> Self {
        Self {
            x: origin.x,
            y: origin.y,
            width: size.width,
            height: size.height,
        }
    }

    #[inline]
    pub fn is_null(self) -> bool {
        self.x.is_infinite() || self.y.is_infinite() || self.x.is_nan() || self.y.is_nan()
    }

    /// Returns a rectangle with non-negative `width` and `height`.
    #[inline]
    pub fn standardized(self) -> Self {
        if self.is_null() {
            return Self::NULL;
        }
        let (x, width) = if self.width < 0.0 {
            (self.x + self.width, -self.width)
        } else {
            (self.x, self.width)
        };
        let (y, height) = if self.height < 0.0 {
            (self.y + self.height, -self.height)
        } else {
            (self.y, self.height)
        };
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[inline]
    pub fn origin(self) -> Point2D {
        Point2D::new(self.x, self.y)
    }

    #[inline]
    pub fn size(self) -> Size2D {
        Size2D::new(self.width, self.height)
    }

    #[inline]
    pub fn min_x(self) -> f64 {
        let s = self.standardized();
        s.x
    }

    #[inline]
    pub fn mid_x(self) -> f64 {
        let s = self.standardized();
        s.x + s.width / 2.0
    }

    #[inline]
    pub fn max_x(self) -> f64 {
        let s = self.standardized();
        s.x + s.width
    }

    #[inline]
    pub fn min_y(self) -> f64 {
        let s = self.standardized();
        s.y
    }

    #[inline]
    pub fn mid_y(self) -> f64 {
        let s = self.standardized();
        s.y + s.height / 2.0
    }

    #[inline]
    pub fn max_y(self) -> f64 {
        let s = self.standardized();
        s.y + s.height
    }

    #[inline]
    pub fn center(self) -> Point2D {
        Point2D::new(self.mid_x(), self.mid_y())
    }

    #[inline]
    pub fn offset_by(self, dx: f64, dy: f64) -> Self {
        if self.is_null() {
            return Self::NULL;
        }
        Self {
            x: self.x + dx,
            y: self.y + dy,
            width: self.width,
            height: self.height,
        }
    }

    /// Shrinks (`dx > 0`) or expands (`dx < 0`) each edge by `dx` and `dy`.
    /// Matches CoreGraphics `CGRect.insetBy(dx:dy:)`, returning `Rect2D::NULL` if inverted.
    #[inline]
    pub fn inset_by(self, dx: f64, dy: f64) -> Self {
        if self.is_null() {
            return Self::NULL;
        }
        let s = self.standardized();
        let w = s.width - 2.0 * dx;
        let h = s.height - 2.0 * dy;
        if w < 0.0 || h < 0.0 {
            return Self::NULL;
        }
        Self {
            x: s.x + dx,
            y: s.y + dy,
            width: w,
            height: h,
        }
    }

    /// Half-open point containment matching `CGRect.contains(CGPoint)`:
    /// `min_x <= p.x < max_x && min_y <= p.y < max_y`.
    #[inline]
    pub fn contains_point(self, p: Point2D) -> bool {
        if self.is_null() {
            return false;
        }
        let s = self.standardized();
        p.x >= s.x && p.x < s.x + s.width && p.y >= s.y && p.y < s.y + s.height
    }

    /// Inclusive rectangle containment matching `CGRect.contains(CGRect)`.
    #[inline]
    pub fn contains_rect(self, other: Self) -> bool {
        if self.is_null() || other.is_null() {
            return false;
        }
        let a = self.standardized();
        let b = other.standardized();
        b.x >= a.x
            && (b.x + b.width) <= (a.x + a.width)
            && b.y >= a.y
            && (b.y + b.height) <= (a.y + a.height)
    }

    /// True when the standardized rectangles share a non-empty intersection,
    /// matching CoreGraphics `CGRect.intersects(_:)`.
    #[inline]
    pub fn intersects(self, other: Self) -> bool {
        if self.is_null() || other.is_null() {
            return false;
        }
        let a = self.standardized();
        let b = other.standardized();
        a.x < (b.x + b.width)
            && (a.x + a.width) > b.x
            && a.y < (b.y + b.height)
            && (a.y + a.height) > b.y
    }

    /// Area of overlap between two rectangles (`0.0` when disjoint or null).
    #[inline]
    pub fn intersection_area(self, other: Self) -> f64 {
        if self.is_null() || other.is_null() {
            return 0.0;
        }
        let a = self.standardized();
        let b = other.standardized();
        let ix = (a.x + a.width).min(b.x + b.width) - a.x.max(b.x);
        let iy = (a.y + a.height).min(b.y + b.height) - a.y.max(b.y);
        if ix > 0.0 && iy > 0.0 { ix * iy } else { 0.0 }
    }
}

// ---------------------------------------------------------------------------
// Display & screenshot coordinate mapping (mirrors Mapping.swift)
// ---------------------------------------------------------------------------

/// A display in global desktop points: origin at the main display's top-left,
/// Y down, secondary displays offset by their bounds origin (may be negative).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DisplayGeometry {
    pub id: u32,
    pub x: f64,
    pub y: f64,
    pub width_pt: f64,
    pub height_pt: f64,
    pub scale: f64,
}

impl DisplayGeometry {
    pub const fn new(id: u32, x: f64, y: f64, width_pt: f64, height_pt: f64, scale: f64) -> Self {
        Self {
            id,
            x,
            y,
            width_pt,
            height_pt,
            scale,
        }
    }

    #[inline]
    pub fn contains(&self, gx: f64, gy: f64) -> bool {
        gx >= self.x && gx < self.x + self.width_pt && gy >= self.y && gy < self.y + self.height_pt
    }

    /// Converts a top-left global point to bottom-left AppKit screen coordinates.
    #[inline]
    pub fn quartz_to_appkit(gx: f64, gy: f64, main_height: f64) -> (f64, f64) {
        (gx, main_height - gy)
    }
}

/// Pure mapping between screenshot pixels and global display points.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrameMapping {
    pub shot_w: i32,
    pub shot_h: i32,
    pub display: DisplayGeometry,
}

impl FrameMapping {
    pub fn new(shot_w: i32, shot_h: i32, display: DisplayGeometry) -> Self {
        Self {
            shot_w: shot_w.max(1),
            shot_h: shot_h.max(1),
            display,
        }
    }

    /// Computes frame dimensions whose long edge is capped at `max_edge` pixels (default `1280`).
    pub fn frame_size(width_pt: f64, height_pt: f64, scale: f64, max_edge: i32) -> (i32, i32) {
        let pw = width_pt * scale;
        let ph = height_pt * scale;
        let long = pw.max(ph);
        let k = if long > f64::from(max_edge) {
            f64::from(max_edge) / long
        } else {
            1.0
        };
        (
            ((pw * k).round() as i32).max(1),
            ((ph * k).round() as i32).max(1),
        )
    }

    /// Maps screenshot pixel `(x, y)` to the global point of its pixel center, rounded to `0.1` pt.
    pub fn to_global(&self, x: f64, y: f64) -> Point2D {
        let cx = x.max(0.0).min(f64::from(self.shot_w - 1));
        let cy = y.max(0.0).min(f64::from(self.shot_h - 1));
        let gx = self.display.x + (cx + 0.5) * self.display.width_pt / f64::from(self.shot_w);
        let gy = self.display.y + (cy + 0.5) * self.display.height_pt / f64::from(self.shot_h);
        Point2D::new((gx * 10.0).round() / 10.0, (gy * 10.0).round() / 10.0)
    }

    /// Maps a global point back into screenshot pixel coordinates, or `None` if off this display.
    pub fn to_shot(&self, gx: f64, gy: f64) -> Option<(i32, i32)> {
        let lx = gx - self.display.x;
        let ly = gy - self.display.y;
        if lx < 0.0 || lx >= self.display.width_pt || ly < 0.0 || ly >= self.display.height_pt {
            return None;
        }
        Some((
            (lx * f64::from(self.shot_w) / self.display.width_pt) as i32,
            (ly * f64::from(self.shot_h) / self.display.height_pt) as i32,
        ))
    }

    /// Scales a screenshot-pixel delta `(dx, dy)` into global points.
    pub fn scale_delta(&self, dx: f64, dy: f64) -> Size2D {
        Size2D::new(
            dx * self.display.width_pt / f64::from(self.shot_w),
            dy * self.display.height_pt / f64::from(self.shot_h),
        )
    }
}

// ---------------------------------------------------------------------------
// Draw shape & specification types (mirrors Draw.swift)
// ---------------------------------------------------------------------------

/// Overlay drawing primitive supported by Freefall's `draw` grammar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DrawShape {
    Box,
    Highlight,
    Circle,
    Ellipse,
    Line,
    Arrow,
    Stroke,
    Step,
    Label,
    Card,
    Text,
    Pen,
    Marker,
    Erase,
    Answer,
}

impl DrawShape {
    /// Shapes that accept `#N` element references.
    pub const fn takes_element(self) -> bool {
        matches!(
            self,
            Self::Box
                | Self::Highlight
                | Self::Circle
                | Self::Ellipse
                | Self::Arrow
                | Self::Step
                | Self::Label
                | Self::Card
                | Self::Answer
        )
    }

    /// Shapes that accept an optional attached label pill.
    pub const fn takes_label(self) -> bool {
        matches!(
            self,
            Self::Box | Self::Highlight | Self::Circle | Self::Ellipse | Self::Arrow | Self::Step
        )
    }

    /// Shapes that require a text body.
    pub const fn needs_text(self) -> bool {
        matches!(self, Self::Label | Self::Card | Self::Text | Self::Answer)
    }

    /// Shapes that support `width=N`.
    pub const fn takes_width(self) -> bool {
        matches!(
            self,
            Self::Line
                | Self::Arrow
                | Self::Stroke
                | Self::Pen
                | Self::Marker
                | Self::Box
                | Self::Highlight
                | Self::Circle
                | Self::Ellipse
        )
    }

    /// Shapes that support `icon=NAME`.
    pub const fn takes_icon(self) -> bool {
        matches!(self, Self::Label | Self::Card | Self::Step | Self::Answer)
    }

    /// Shapes drawn at a speed in points per second.
    pub const fn is_paced(self) -> bool {
        matches!(self, Self::Stroke | Self::Pen | Self::Marker)
    }

    /// Ink strokes traced by the companion at linear progress.
    pub const fn is_ink(self) -> bool {
        matches!(self, Self::Pen | Self::Marker)
    }

    /// Floating glass cards (`card` and `answer`).
    pub const fn is_card(self) -> bool {
        matches!(self, Self::Card | Self::Answer)
    }

    /// Default stroke width in points (mirrors `DrawItem.lineWidth`).
    pub const fn default_line_width(self) -> f64 {
        match self {
            Self::Marker => 16.0,
            Self::Arrow | Self::Stroke | Self::Pen => 3.5,
            _ => 3.0,
        }
    }
}

/// Parsed drawing command specification consumed by `DrawGeometry` and `DrawBoard`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrawSpec {
    pub shape: DrawShape,
    /// Frame pixels as written: box/ellipse/erase `X Y W H`, circle `X Y R`,
    /// line/arrow `X1 Y1 X2 Y2`, stroke `X1 Y1 ...`, pen/marker `X Y DX DY ...`,
    /// step/label/card/text/answer `X Y`.
    #[serde(default)]
    pub nums: Vec<i32>,
    #[serde(default)]
    pub element: Option<i32>,
    /// Step number `K` for `step K ...`.
    #[serde(default)]
    pub step: Option<i32>,
    /// Label or body text for label, card, text, answer, or shape callouts.
    #[serde(default)]
    pub text: Option<String>,
    /// Optional `@id` identifier for replacement or targeted erase.
    #[serde(default)]
    pub id: Option<String>,
    /// Optional named color or `#RRGGBB[AA]`.
    #[serde(default)]
    pub color: Option<String>,
    #[serde(default)]
    pub keep: bool,
    #[serde(default)]
    pub icon: Option<String>,
    #[serde(default)]
    pub width: Option<i32>,
    #[serde(default)]
    pub speed: Option<i32>,
    #[serde(default)]
    pub straight: bool,
}

impl DrawSpec {
    /// Creates a minimal specification for `shape` with default options.
    pub fn new(shape: DrawShape) -> Self {
        Self {
            shape,
            nums: Vec::new(),
            element: None,
            step: None,
            text: None,
            id: None,
            color: None,
            keep: false,
            icon: None,
            width: None,
            speed: None,
            straight: false,
        }
    }
}

// ---------------------------------------------------------------------------
// DrawPlacement & DrawGeometry
// ---------------------------------------------------------------------------

/// Where a drawing lands, in global desktop points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawPlacement {
    /// Bounds of the shape (a box, the circle's square, the path's bounds).
    pub rect: Rect2D,
    /// Line and arrow ends, stroke and ink points (absolute global points).
    #[serde(default)]
    pub points: Vec<Point2D>,
    /// Where text, badges, and cards attach.
    pub anchor: Point2D,
}

impl DrawPlacement {
    /// Creates a placement with empty `points` and anchor at `(rect.mid_x(), rect.max_y())`.
    pub fn new(rect: Rect2D) -> Self {
        Self {
            anchor: Point2D::new(rect.mid_x(), rect.max_y()),
            rect,
            points: Vec::new(),
        }
    }

    /// Creates a placement with explicit `points` and default bottom-center anchor.
    pub fn with_points(rect: Rect2D, points: Vec<Point2D>) -> Self {
        Self {
            anchor: Point2D::new(rect.mid_x(), rect.max_y()),
            rect,
            points,
        }
    }

    /// Creates a placement with explicit `points` and `anchor`.
    pub fn with_points_and_anchor(rect: Rect2D, points: Vec<Point2D>, anchor: Point2D) -> Self {
        Self {
            rect,
            points,
            anchor,
        }
    }

    /// Translates the placement's rect, points, and anchor by `(dx, dy)`.
    pub fn offset_by(&self, dx: f64, dy: f64) -> Self {
        Self {
            rect: self.rect.offset_by(dx, dy),
            points: self.points.iter().map(|p| p.offset_by(dx, dy)).collect(),
            anchor: self.anchor.offset_by(dx, dy),
        }
    }
}

/// Pure drawing geometry: placement, curved arrows, arrowheads, circle/ellipse points,
/// edge intersections, connectors, and label anchors.
pub struct DrawGeometry;

impl DrawGeometry {
    /// Computes where `spec` lands in global points.
    ///
    /// - `mapping`: the frame mapping the draw line was written against.
    /// - `element`: the live element bounds in global points for `#N` lines.
    /// - `bounds`: the display bounds the drawing sits on (used so element arrows start inside it).
    pub fn place(
        spec: &DrawSpec,
        mapping: Option<&FrameMapping>,
        element: Option<Rect2D>,
        bounds: Option<Rect2D>,
    ) -> Option<DrawPlacement> {
        if let Some(el) = element {
            return Self::place_on_element(spec, el, bounds);
        }
        let n = &spec.nums;
        if spec.shape == DrawShape::Answer && n.is_empty() {
            return None; // client picks the place
        }
        let m = mapping?;
        let g = |x: i32, y: i32| m.to_global(f64::from(x), f64::from(y));
        let len = |dx: i32, dy: i32| m.scale_delta(f64::from(dx), f64::from(dy));

        match spec.shape {
            DrawShape::Box | DrawShape::Highlight | DrawShape::Ellipse | DrawShape::Erase => {
                if n.len() != 4 {
                    return None;
                }
                let a = g(n[0], n[1]);
                let s = len(n[2], n[3]);
                // to_global maps a pixel to its center; the box starts at its top-left corner.
                let half = len(1, 1);
                let r = Rect2D::new(
                    a.x - half.width / 2.0,
                    a.y - half.height / 2.0,
                    s.width,
                    s.height,
                );
                Some(DrawPlacement::new(r))
            }
            DrawShape::Circle => {
                if n.len() != 3 {
                    return None;
                }
                let c = g(n[0], n[1]);
                let r = f64::from(n[2]) * m.display.width_pt / f64::from(m.shot_w);
                Some(DrawPlacement::new(Rect2D::new(
                    c.x - r,
                    c.y - r,
                    2.0 * r,
                    2.0 * r,
                )))
            }
            DrawShape::Line | DrawShape::Arrow => {
                if n.len() != 4 {
                    return None;
                }
                let a = g(n[0], n[1]);
                let b = g(n[2], n[3]);
                Some(DrawPlacement::with_points_and_anchor(
                    Self::bounding(&[a, b]),
                    vec![a, b],
                    Self::label_for_arrow(a, b),
                ))
            }
            DrawShape::Stroke => {
                let pts: Vec<Point2D> = n
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| g(pair[0], pair[1]))
                    .collect();
                Some(DrawPlacement::with_points(Self::bounding(&pts), pts))
            }
            DrawShape::Pen | DrawShape::Marker => {
                if n.len() < 4 {
                    return None;
                }
                let mut x = n[0];
                let mut y = n[1];
                let mut pts = Vec::with_capacity(n.len() / 2);
                pts.push(g(x, y));
                for pair in n[2..].as_chunks::<2>().0 {
                    x = x.saturating_add(pair[0]);
                    y = y.saturating_add(pair[1]);
                    pts.push(g(x, y));
                }
                Some(DrawPlacement::with_points(Self::bounding(&pts), pts))
            }
            DrawShape::Step
            | DrawShape::Label
            | DrawShape::Card
            | DrawShape::Text
            | DrawShape::Answer => {
                if n.len() != 2 {
                    return None;
                }
                let p = g(n[0], n[1]);
                Some(DrawPlacement::with_points_and_anchor(
                    Rect2D::new(p.x - 13.0, p.y - 13.0, 26.0, 26.0),
                    Vec::new(),
                    p,
                ))
            }
        }
    }

    /// Places an element-targeted (`#N`) drawing relative to `el`.
    pub fn place_on_element(
        spec: &DrawSpec,
        el: Rect2D,
        bounds: Option<Rect2D>,
    ) -> Option<DrawPlacement> {
        let c = el.center();
        match spec.shape {
            DrawShape::Box | DrawShape::Highlight => {
                Some(DrawPlacement::new(el.inset_by(-4.0, -4.0)))
            }
            DrawShape::Ellipse => Some(DrawPlacement::new(el.inset_by(-10.0, -8.0))),
            DrawShape::Circle => {
                let s = el.standardized();
                let r = s.width.hypot(s.height) / 2.0 + 4.0;
                Some(DrawPlacement::new(Rect2D::new(
                    c.x - r,
                    c.y - r,
                    2.0 * r,
                    2.0 * r,
                )))
            }
            DrawShape::Arrow => {
                let (a, b) = Self::arrow_to_element(el, bounds, draw_limits::DEFAULT_ARROW_REACH);
                Some(DrawPlacement::with_points_and_anchor(
                    Self::bounding(&[a, b]),
                    vec![a, b],
                    a,
                ))
            }
            DrawShape::Step => {
                // Pinned to the element's left edge, like a margin number.
                let p = Point2D::new(el.min_x() - 4.0, el.mid_y());
                Some(DrawPlacement::with_points_and_anchor(
                    Rect2D::new(p.x - 13.0, p.y - 13.0, 26.0, 26.0),
                    Vec::new(),
                    p,
                ))
            }
            DrawShape::Label => Some(DrawPlacement::with_points_and_anchor(
                el,
                Vec::new(),
                Point2D::new(el.mid_x(), el.max_y() + 6.0),
            )),
            DrawShape::Card | DrawShape::Answer => Some(DrawPlacement::with_points_and_anchor(
                el,
                Vec::new(),
                Point2D::new(el.max_x() + 12.0, el.min_y()),
            )),
            _ => None,
        }
    }

    /// Computes an arrow starting outside `el` (up-left first, then up-right, down-left,
    /// down-right) inside `bounds` (inset by 12 pt) and stopping 6 pt short of `el`'s edge.
    pub fn arrow_to_element(el: Rect2D, bounds: Option<Rect2D>, reach: f64) -> (Point2D, Point2D) {
        let c = el.center();
        let dirs: [(f64, f64); 4] = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)];
        let mut start = Point2D::new(el.min_x() - reach, el.min_y() - reach * 0.6);
        for (dx, dy) in dirs {
            let sx = if dx < 0.0 { el.min_x() } else { el.max_x() } + dx * reach;
            let sy = if dy < 0.0 { el.min_y() } else { el.max_y() } + dy * reach * 0.6;
            let s = Point2D::new(sx, sy);
            let fits = bounds
                .map(|b| b.inset_by(12.0, 12.0).contains_point(s))
                .unwrap_or(true);
            if fits {
                start = s;
                break;
            }
        }
        let end = Self::edge_point(el.inset_by(-6.0, -6.0), start, c);
        (start, end)
    }

    /// Computes the point where the segment from `p` to `center` enters rectangle `r`.
    pub fn edge_point(r: Rect2D, from: Point2D, center: Point2D) -> Point2D {
        let dx = from.x - center.x;
        let dy = from.y - center.y;
        if dx == 0.0 && dy == 0.0 {
            return center;
        }
        let s = r.standardized();
        let tx = if dx == 0.0 {
            f64::INFINITY
        } else {
            (s.width / 2.0) / dx.abs()
        };
        let ty = if dy == 0.0 {
            f64::INFINITY
        } else {
            (s.height / 2.0) / dy.abs()
        };
        let t = tx.min(ty).min(1.0);
        Point2D::new(center.x + dx * t, center.y + dy * t)
    }

    /// Default label attachment point for an arrow from `a` to `b` (the tail `a`).
    #[inline]
    pub const fn label_for_arrow(a: Point2D, _b: Point2D) -> Point2D {
        a
    }

    /// Tight axis-aligned bounding box of `pts`, or `Rect2D::NULL` when empty.
    pub fn bounding(pts: &[Point2D]) -> Rect2D {
        let Some(&first) = pts.first() else {
            return Rect2D::NULL;
        };
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (first.x, first.y, first.x, first.y);
        for &p in &pts[1..] {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
        Rect2D::new(min_x, min_y, max_x - min_x, max_y - min_y)
    }

    /// Quadratic Bezier control point for a curved arrow from `a` to `b`.
    ///
    /// Bends perpendicular to the chord toward the side that points up the screen
    /// (`n.y < 0`), or left (`n.x < 0`) for strictly vertical arrows, with
    /// `bend = min(d * 0.2, 80.0)`. Returns `None` when `straight` is true or `d <= 1.0`.
    pub fn arrow_control(from: Point2D, to: Point2D, straight: bool) -> Option<Point2D> {
        if straight {
            return None;
        }
        let dx = to.x - from.x;
        let dy = to.y - from.y;
        let d = dx.hypot(dy);
        if !d.is_finite() || d <= 1.0 {
            return None;
        }
        let mut nx = -dy / d;
        let mut ny = dx / d;
        if ny > 0.0 || (ny == 0.0 && nx > 0.0) {
            nx = -nx;
            ny = -ny;
        }
        let bend = (d * 0.2).min(80.0);
        Some(Point2D::new(
            (from.x + to.x) / 2.0 + nx * bend,
            (from.y + to.y) / 2.0 + ny * bend,
        ))
    }

    /// Evaluates a quadratic Bezier curve `(a, control, b)` at parameter `t` in `[0, 1]`.
    #[inline]
    pub fn quad_bezier_point(a: Point2D, control: Point2D, b: Point2D, t: f64) -> Point2D {
        let u = 1.0 - t;
        let uu = u * u;
        let two_ut = 2.0 * u * t;
        let tt = t * t;
        Point2D::new(
            uu * a.x + two_ut * control.x + tt * b.x,
            uu * a.y + two_ut * control.y + tt * b.y,
        )
    }

    /// Samples an arrow path (straight or quadratic Bezier) into polyline points.
    pub fn sample_arrow(a: Point2D, b: Point2D, straight: bool, segments: usize) -> Vec<Point2D> {
        let Some(c) = Self::arrow_control(a, b, straight) else {
            return vec![a, b];
        };
        let steps = segments.max(1);
        let mut pts = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let t = (i as f64) / (steps as f64);
            pts.push(Self::quad_bezier_point(a, c, b, t));
        }
        pts
    }

    /// Direction in radians the arrowhead points along the curve tangent at `to`.
    ///
    /// For a quadratic Bezier `(from, control, to)`, the tangent at `t = 1` is `to - control`.
    #[inline]
    pub fn head_angle(from: Point2D, to: Point2D, control: Option<Point2D>) -> f64 {
        let origin = control.unwrap_or(from);
        (to.y - origin.y).atan2(to.x - origin.x)
    }

    /// Arrowhead wing length scaled to `stroke_width` (mirrors `DrawRenderer.head`: `11 + 1.6 * w`).
    #[inline]
    pub fn head_size_for_width(stroke_width: f64) -> f64 {
        11.0 + stroke_width * 1.6
    }

    /// Computes the two back wing corners of an arrowhead at `tip` pointing along `angle`
    /// with half-angle `PI / 7` and wing length `size` (Freefall default: `14.0`).
    #[inline]
    pub fn head_corners(tip: Point2D, angle: f64, size: f64) -> (Point2D, Point2D) {
        let spread = PI / 7.0;
        let (sin_l, cos_l) = (angle - spread).sin_cos();
        let (sin_r, cos_r) = (angle + spread).sin_cos();
        let left = Point2D::new(tip.x - cos_l * size, tip.y - sin_l * size);
        let right = Point2D::new(tip.x - cos_r * size, tip.y - sin_r * size);
        (left, right)
    }

    /// Tessellates an ellipse inscribed in `rect` starting at the 12-o'clock top point (`-PI / 2`),
    /// matching Freefall's `DrawLayer.swift` hand-drawn stroke direction (`segments + 1` closed points;
    /// Freefall uses `72` segments).
    pub fn ellipse_points(rect: Rect2D, segments: usize) -> Vec<Point2D> {
        let s = rect.standardized();
        let n = segments.max(3);
        let cx = s.x + s.width / 2.0;
        let cy = s.y + s.height / 2.0;
        let rx = s.width / 2.0;
        let ry = s.height / 2.0;
        let step = 2.0 * PI / (n as f64);
        let mut pts = Vec::with_capacity(n + 1);
        for i in 0..=n {
            let a = -PI / 2.0 + step * (i as f64);
            let (sin_a, cos_a) = a.sin_cos();
            pts.push(Point2D::new(cx + rx * cos_a, cy + ry * sin_a));
        }
        pts
    }

    /// Tessellates a circle centered at `center` with `radius`, starting at 12 o'clock (`-PI / 2`).
    pub fn circle_points(center: Point2D, radius: f64, segments: usize) -> Vec<Point2D> {
        let r = radius.abs();
        Self::ellipse_points(
            Rect2D::new(center.x - r, center.y - r, 2.0 * r, 2.0 * r),
            segments,
        )
    }

    /// Computes endpoints for a dashed connector line from `card` to `target`
    /// (mirrors `DrawRenderer.connector`). Returns `None` when the gap is `<= 12` pt.
    pub fn connector_endpoints(card: Rect2D, target: Rect2D) -> Option<(Point2D, Point2D)> {
        let target_center = target.center();
        let from = Self::edge_point(card, target_center, card.center());
        let to = Self::edge_point(target.inset_by(-4.0, -4.0), from, target_center);
        if from.distance_to(to) > 12.0 {
            Some((from, to))
        } else {
            None
        }
    }

    /// Computes the top-center anchor for a shape's label pill (mirrors `DrawMetrics.labelAnchor`):
    ///
    /// - `Arrow` / `Line`: at the tail, away from the head.
    /// - `Step`: left of the 26 pt badge when there is room on `bounds`, else right of it.
    /// - Other shapes: to the right of the shape when there is room, else below, else above.
    pub fn label_anchor(
        shape: DrawShape,
        place: &DrawPlacement,
        label_size: Size2D,
        bounds: Option<Rect2D>,
    ) -> Point2D {
        match shape {
            DrawShape::Arrow | DrawShape::Line => {
                let a = place.points.first().copied().unwrap_or(place.anchor);
                let b = place.points.last().copied().unwrap_or(place.anchor);
                let up = a.y <= b.y;
                Point2D::new(
                    a.x,
                    if up {
                        a.y - label_size.height - 8.0
                    } else {
                        a.y + 8.0
                    },
                )
            }
            DrawShape::Step => {
                let half_badge = draw_limits::STEP_BADGE_DIAMETER / 2.0;
                let left = Point2D::new(
                    place.anchor.x - half_badge - 6.0 - label_size.width / 2.0,
                    place.anchor.y - label_size.height / 2.0,
                );
                let fits_left = bounds
                    .map(|b| left.x - label_size.width / 2.0 >= b.min_x() + 8.0)
                    .unwrap_or(true);
                if fits_left {
                    left
                } else {
                    Point2D::new(
                        place.anchor.x + half_badge + 6.0 + label_size.width / 2.0,
                        place.anchor.y - label_size.height / 2.0,
                    )
                }
            }
            _ => {
                let side = Point2D::new(
                    place.rect.max_x() + 10.0 + label_size.width / 2.0,
                    place.rect.mid_y() - label_size.height / 2.0,
                );
                let fits_side = bounds
                    .map(|b| side.x + label_size.width / 2.0 <= b.max_x() - 8.0)
                    .unwrap_or(true);
                if fits_side {
                    return side;
                }
                let below = Point2D::new(place.rect.mid_x(), place.rect.max_y() + 8.0);
                if let Some(b) = bounds
                    && below.y + label_size.height + 8.0 > b.max_y()
                {
                    return Point2D::new(
                        place.rect.mid_x(),
                        place.rect.min_y() - label_size.height - 8.0,
                    );
                }
                below
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Catmull-Rom smoothing (Smooth) & length-parameterized Polylines
// ---------------------------------------------------------------------------

/// One cubic Bezier segment produced by Catmull-Rom smoothing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CubicSegment {
    pub c1: Point2D,
    pub c2: Point2D,
    pub end: Point2D,
}

/// Catmull-Rom smoothing: emits one cubic Bezier per segment passing through every point.
pub struct Smooth;

impl Smooth {
    pub fn segments(pts: &[Point2D]) -> Vec<CubicSegment> {
        if pts.len() < 2 {
            return Vec::new();
        }
        let last = pts.len() - 1;
        let mut out = Vec::with_capacity(last);
        for i in 0..last {
            let p0 = pts[i.saturating_sub(1)];
            let p1 = pts[i];
            let p2 = pts[i + 1];
            let p3 = pts[(i + 2).min(last)];
            let c1 = Point2D::new(p1.x + (p2.x - p0.x) / 6.0, p1.y + (p2.y - p0.y) / 6.0);
            let c2 = Point2D::new(p2.x - (p3.x - p1.x) / 6.0, p2.y - (p3.y - p1.y) / 6.0);
            out.push(CubicSegment { c1, c2, end: p2 });
        }
        out
    }

    /// Evaluates a cubic Bezier segment `(p0, c1, c2, p3)` at `t` in `[0, 1]`.
    #[inline]
    pub fn cubic_bezier_point(
        p0: Point2D,
        c1: Point2D,
        c2: Point2D,
        p3: Point2D,
        t: f64,
    ) -> Point2D {
        let u = 1.0 - t;
        let u2 = u * u;
        let u3 = u2 * u;
        let t2 = t * t;
        let t3 = t2 * t;
        Point2D::new(
            u3 * p0.x + 3.0 * u2 * t * c1.x + 3.0 * u * t2 * c2.x + t3 * p3.x,
            u3 * p0.y + 3.0 * u2 * t * c1.y + 3.0 * u * t2 * c2.y + t3 * p3.y,
        )
    }
}

/// A polyline walked by arc length: ink pacing and companion pen tracing.
pub struct Polyline;

impl Polyline {
    pub fn length(pts: &[Point2D]) -> f64 {
        pts.windows(2)
            .map(|w| (w[1].x - w[0].x).hypot(w[1].y - w[0].y))
            .sum()
    }

    /// Returns the point `fraction` (`0..=1`) of the total arc length along `pts`.
    pub fn point_at(pts: &[Point2D], fraction: f64) -> Option<Point2D> {
        let &first = pts.first()?;
        let total = Self::length(pts);
        if total <= 0.0 {
            return Some(first);
        }
        let mut left = fraction.clamp(0.0, 1.0) * total;
        for w in pts.windows(2) {
            let (a, b) = (w[0], w[1]);
            let d = (b.x - a.x).hypot(b.y - a.y);
            if left <= d {
                let k = if d == 0.0 { 0.0 } else { left / d };
                return Some(Point2D::new(a.x + (b.x - a.x) * k, a.y + (b.y - a.y) * k));
            }
            left -= d;
        }
        pts.last().copied()
    }

    /// Computes how long ink takes to draw at `speed` points per second, clamped to `0.2..=6.0` s.
    pub fn duration(pts: &[Point2D], speed: f64) -> f64 {
        (Self::length(pts) / speed.max(1.0)).clamp(0.2, 6.0)
    }
}

// ---------------------------------------------------------------------------
// Colors & human-readable history descriptions
// ---------------------------------------------------------------------------

/// sRGB color components in `0.0..=1.0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rgba {
    pub r: f64,
    pub g: f64,
    pub b: f64,
    pub a: f64,
}

/// Named colors and `#RRGGBB[AA]` hex parsing with the `0x40` minimum alpha floor.
pub struct DrawColor;

impl DrawColor {
    /// Looks up one of Freefall's 15 named palette colors (case-insensitive) as `0xRRGGBB`.
    pub fn named(name: &str) -> Option<u32> {
        match name.len() {
            3 if name.eq_ignore_ascii_case("red") => Some(0xFF3B30),
            4 => {
                if name.eq_ignore_ascii_case("mint") {
                    Some(0x00C7BE)
                } else if name.eq_ignore_ascii_case("teal") {
                    Some(0x30B0C7)
                } else if name.eq_ignore_ascii_case("cyan") {
                    Some(0x32ADE6)
                } else if name.eq_ignore_ascii_case("blue") {
                    Some(0x007AFF)
                } else if name.eq_ignore_ascii_case("pink") {
                    Some(0xFF2D55)
                } else if name.eq_ignore_ascii_case("gray") {
                    Some(0x8E8E93)
                } else {
                    None
                }
            }
            5 => {
                if name.eq_ignore_ascii_case("green") {
                    Some(0x34C759)
                } else if name.eq_ignore_ascii_case("brown") {
                    Some(0xA2845E)
                } else if name.eq_ignore_ascii_case("white") {
                    Some(0xFFFFFF)
                } else if name.eq_ignore_ascii_case("black") {
                    Some(0x000000)
                } else {
                    None
                }
            }
            6 => {
                if name.eq_ignore_ascii_case("orange") {
                    Some(0xFF9500)
                } else if name.eq_ignore_ascii_case("yellow") {
                    Some(0xFFCC00)
                } else if name.eq_ignore_ascii_case("indigo") {
                    Some(0x5856D6)
                } else if name.eq_ignore_ascii_case("purple") {
                    Some(0xAF52DE)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Parses a named color or `#RRGGBB` / `#RRGGBBAA` into normalized sRGB components.
    ///
    /// Alpha is floored at `draw_limits::MIN_ALPHA` (`0x40`) so overlays are never invisible.
    pub fn rgba(input: Option<&str>) -> Option<Rgba> {
        let raw = input?;
        if let Some(rgb) = Self::named(raw) {
            return Some(Self::comps(rgb, 1.0));
        }
        let hex = raw.strip_prefix('#')?;
        if hex.len() != 6 && hex.len() != 8 {
            return None;
        }
        if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let v = u64::from_str_radix(hex, 16).ok()?;
        if hex.len() == 6 {
            Some(Self::comps(v as u32, 1.0))
        } else {
            let alpha = ((v & 0xFF) as u8).max(draw_limits::MIN_ALPHA);
            Some(Self::comps((v >> 8) as u32, f64::from(alpha) / 255.0))
        }
    }

    #[inline]
    fn comps(v: u32, a: f64) -> Rgba {
        Rgba {
            r: f64::from((v >> 16) & 0xFF) / 255.0,
            g: f64::from((v >> 8) & 0xFF) / 255.0,
            b: f64::from(v & 0xFF) / 255.0,
            a,
        }
    }
}

/// Human-readable history wording for executed draw specs (`"Highlighted \"Save\""`).
pub struct DrawWords;

impl DrawWords {
    pub fn done(d: &DrawSpec) -> String {
        let what: Cow<'static, str> = match d.shape {
            DrawShape::Box | DrawShape::Highlight => Cow::Borrowed("Highlighted"),
            DrawShape::Circle | DrawShape::Ellipse => Cow::Borrowed("Circled"),
            DrawShape::Line => Cow::Borrowed("Drew a line"),
            DrawShape::Arrow => Cow::Borrowed("Drew an arrow"),
            DrawShape::Stroke | DrawShape::Pen => Cow::Borrowed("Drew"),
            DrawShape::Marker => Cow::Borrowed("Marked"),
            DrawShape::Step => Cow::Owned(format!("Showed step {}", d.step.unwrap_or(1))),
            DrawShape::Label | DrawShape::Text => Cow::Borrowed("Labelled"),
            DrawShape::Card => Cow::Borrowed("Showed a note"),
            DrawShape::Erase => return "Erased a drawing".to_string(),
            DrawShape::Answer => return "Answered".to_string(),
        };
        if let Some(t) = d.text.as_deref()
            && !t.is_empty()
            && d.shape != DrawShape::Card
        {
            let prefix = match t.char_indices().nth(40) {
                Some((idx, _)) => &t[..idx],
                None => t,
            };
            return format!("{what} \"{prefix}\"");
        }
        what.into_owned()
    }
}

// ---------------------------------------------------------------------------
// Drawing board state machine: lifecycle, opacity/progress curves, limits
// ---------------------------------------------------------------------------

/// A live drawing placed on the overlay board.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawItem {
    pub id: String,
    pub spec: DrawSpec,
    pub place: DrawPlacement,
    pub start: f64,
    /// Timestamp when fade-out begins, or `f64::INFINITY` when kept.
    pub until: f64,
    /// Stroke draw-on duration in seconds.
    pub draw_time: f64,
    /// Optional window handle/ID this drawing tracks.
    pub window: Option<u32>,
    /// True when tracking a live accessibility element's frame.
    pub on_element: bool,
}

impl DrawItem {
    pub const FADE_IN: f64 = 0.15;
    pub const FADE_OUT: f64 = 0.8;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: impl Into<String>,
        spec: DrawSpec,
        place: DrawPlacement,
        start: f64,
        life: f64,
        draw_time: f64,
        window: Option<u32>,
        on_element: bool,
    ) -> Self {
        let until = if spec.keep || spec.shape == DrawShape::Answer {
            f64::INFINITY
        } else {
            start + draw_time + life
        };
        Self {
            id: id.into(),
            spec,
            place,
            start,
            until,
            draw_time,
            window,
            on_element,
        }
    }

    #[inline]
    pub fn name(&self) -> Option<&str> {
        self.spec.id.as_deref()
    }

    #[inline]
    pub fn is_kept(&self) -> bool {
        self.until.is_infinite() && self.until.is_sign_positive()
    }

    /// Opacity in `0.0..=1.0`: fades in over `0.15` s, holds, fades out over `0.8` s after `until`.
    pub fn opacity(&self, t: f64) -> f64 {
        let in_k = ((t - self.start) / Self::FADE_IN).clamp(0.0, 1.0);
        let out_k = if self.is_kept() {
            1.0
        } else {
            ((self.until + Self::FADE_OUT - t) / Self::FADE_OUT).clamp(0.0, 1.0)
        };
        in_k * out_k
    }

    /// Stroke draw-on progress in `0.0..=1.0` (cubic ease-out for shapes, linear for ink/stroke).
    /// Immediately `1.0` when `reduce_motion` is true or `draw_time <= 0`.
    pub fn progress(&self, t: f64, reduce_motion: bool) -> f64 {
        if reduce_motion || self.draw_time <= 0.0 {
            return 1.0;
        }
        let u = ((t - self.start) / self.draw_time).clamp(0.0, 1.0);
        if self.spec.shape.is_ink() || self.spec.shape == DrawShape::Stroke {
            u
        } else {
            1.0 - (1.0 - u).powi(3)
        }
    }

    /// True once the drawing has finished fading out.
    #[inline]
    pub fn is_gone(&self, t: f64) -> bool {
        t > self.until + Self::FADE_OUT
    }
}

/// Errors returned by `DrawBoard` capacity checks.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DrawError {
    #[error("{0}")]
    Limit(String),
}

/// In-memory board of every active drawing on screen, enforcing Freefall's caps and eviction rules.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawBoard {
    items: Vec<DrawItem>,
    pub max_on_screen: usize,
    pub max_kept: usize,
}

impl Default for DrawBoard {
    fn default() -> Self {
        Self::new()
    }
}

impl DrawBoard {
    pub fn new() -> Self {
        Self {
            items: Vec::new(),
            max_on_screen: draw_limits::MAX_ON_SCREEN,
            max_kept: draw_limits::MAX_KEPT,
        }
    }

    #[inline]
    pub fn items(&self) -> &[DrawItem] {
        &self.items
    }

    #[inline]
    pub fn kept_count(&self) -> usize {
        self.items.iter().filter(|item| item.is_kept()).count()
    }

    /// Adds `item` (or replaces an existing item sharing the same `@id`).
    ///
    /// Returns the `id`s of non-kept drawings evicted to stay within `max_on_screen`.
    pub fn add(&mut self, item: DrawItem) -> Result<Vec<String>, DrawError> {
        let existing_idx = item
            .name()
            .and_then(|name| self.items.iter().position(|it| it.name() == Some(name)));
        if let Some(idx) = existing_idx {
            let was_kept = self.items[idx].is_kept();
            if item.is_kept() && !was_kept && self.kept_count() >= self.max_kept {
                return Err(DrawError::Limit(format!(
                    "draw_limit: at most {} kept drawings",
                    self.max_kept
                )));
            }
            self.items[idx] = item;
            return Ok(Vec::new());
        }
        if item.is_kept() && self.kept_count() >= self.max_kept {
            return Err(DrawError::Limit(format!(
                "draw_limit: at most {} kept drawings; erase some first",
                self.max_kept
            )));
        }
        if self.max_on_screen == 0 {
            return Err(DrawError::Limit(
                "draw_limit: 0 drawings on screen; clear first".to_string(),
            ));
        }
        let need_evict = (self.items.len() + 1).saturating_sub(self.max_on_screen);
        let non_kept_avail = self.items.iter().filter(|it| !it.is_kept()).count();
        if need_evict > non_kept_avail {
            return Err(DrawError::Limit(format!(
                "draw_limit: {} drawings on screen; clear first",
                self.max_on_screen
            )));
        }
        let mut evicted = Vec::with_capacity(need_evict);
        while self.items.len() >= self.max_on_screen {
            let idx = self
                .items
                .iter()
                .position(|it| !it.is_kept())
                .expect("checked non_kept_avail >= need_evict");
            evicted.push(self.items.remove(idx).id);
        }
        self.items.push(item);
        Ok(evicted)
    }

    /// Removes and returns the drawing matching `@name`, if present.
    pub fn erase_by_name(&mut self, name: &str) -> Option<DrawItem> {
        let idx = self.items.iter().position(|it| it.name() == Some(name))?;
        Some(self.items.remove(idx))
    }

    /// Erases every drawing whose bounds (padded by 2 pt) intersect `rect` or whose anchor lies in `rect`.
    pub fn erase_touching(&mut self, rect: Rect2D) -> Vec<DrawItem> {
        self.items
            .extract_if(.., |item| {
                item.place.rect.inset_by(-2.0, -2.0).intersects(rect)
                    || rect.contains_point(item.place.anchor)
            })
            .collect()
    }

    /// Removes and returns the drawing matching unique `id`, if present.
    pub fn dismiss_by_id(&mut self, id: &str) -> Option<DrawItem> {
        let idx = self.items.iter().position(|it| it.id == id)?;
        Some(self.items.remove(idx))
    }

    /// Removes and returns every drawing attached to `window`.
    pub fn dismiss_window(&mut self, window: u32) -> Vec<DrawItem> {
        self.items
            .extract_if(.., |item| item.window == Some(window))
            .collect()
    }

    /// Clears all drawings and returns how many were removed.
    pub fn clear(&mut self) -> usize {
        let count = self.items.len();
        self.items.clear();
        count
    }

    /// Drops drawings that have completed fading out by timestamp `t`.
    pub fn expire(&mut self, t: f64) {
        self.items.retain(|it| !it.is_gone(t));
    }

    /// Translates all non-element-bound drawings on `window` by `(dx, dy)` and returns their IDs.
    pub fn move_window(&mut self, window: u32, dx: f64, dy: f64) -> Vec<String> {
        let mut moved = Vec::new();
        for item in &mut self.items {
            if item.window == Some(window) && !item.on_element {
                item.place.rect = item.place.rect.offset_by(dx, dy);
                for p in &mut item.place.points {
                    *p = p.offset_by(dx, dy);
                }
                item.place.anchor = item.place.anchor.offset_by(dx, dy);
                moved.push(item.id.clone());
            }
        }
        moved
    }

    /// Replaces the placement of the drawing with `id`.
    pub fn set_place(&mut self, id: &str, place: DrawPlacement) {
        if let Some(item) = self.items.iter_mut().find(|it| it.id == id) {
            item.place = place;
        }
    }

    /// Drops every drawing belonging to a closed/minimized `window`.
    pub fn drop_window(&mut self, window: u32) -> Vec<DrawItem> {
        self.dismiss_window(window)
    }
}

// ---------------------------------------------------------------------------
// Multi-display overlay geometry & non-overlapping callout/card placement
// ---------------------------------------------------------------------------

/// Multi-display overlay coordinate transforms, pixel alignment, and callout/card placement.
pub struct OverlayGeometry;

impl OverlayGeometry {
    /// Bottom-left AppKit frame of display `d` given `main_height`.
    pub fn appkit_frame(d: &DisplayGeometry, main_height: f64) -> Rect2D {
        Rect2D::new(
            d.x,
            main_height - (d.y + d.height_pt),
            d.width_pt,
            d.height_pt,
        )
    }

    /// Converts a global point into display `d`'s top-left local coordinates.
    #[inline]
    pub fn local(p: Point2D, d: &DisplayGeometry) -> Point2D {
        Point2D::new(p.x - d.x, p.y - d.y)
    }

    /// Global bounds rectangle of display `d`.
    #[inline]
    pub fn frame(d: &DisplayGeometry) -> Rect2D {
        Rect2D::new(d.x, d.y, d.width_pt, d.height_pt)
    }

    /// Returns all displays touched by `r` (padded by 1 pt so seam-spanning drawings render on each).
    pub fn displays_touching(r: Rect2D, displays: &[DisplayGeometry]) -> Vec<DisplayGeometry> {
        let padded = r.inset_by(-1.0, -1.0);
        displays
            .iter()
            .copied()
            .filter(|d| Self::frame(d).intersects(padded))
            .collect()
    }

    /// Returns the display holding `p`, or the nearest display if `p` falls off all displays.
    pub fn display_for(p: Point2D, displays: &[DisplayGeometry]) -> Option<DisplayGeometry> {
        if let Some(&d) = displays.iter().find(|d| d.contains(p.x, p.y)) {
            return Some(d);
        }
        displays.iter().copied().min_by(|a, b| {
            let da = Self::distance_to_rect(p, Self::frame(a));
            let db = Self::distance_to_rect(p, Self::frame(b));
            da.total_cmp(&db)
        })
    }

    /// Euclidean distance from `p` to rectangle `r` (`0.0` when inside or on the boundary).
    pub fn distance_to_rect(p: Point2D, r: Rect2D) -> f64 {
        let dx = (r.min_x() - p.x).max(0.0).max(p.x - r.max_x());
        let dy = (r.min_y() - p.y).max(0.0).max(p.y - r.max_y());
        dx.hypot(dy)
    }

    /// Snaps coordinate `v` to the display's backing pixel grid (`1 / scale`).
    #[inline]
    pub fn pixel_aligned(v: f64, scale: f64) -> f64 {
        if scale <= 0.0 || !scale.is_finite() {
            return v;
        }
        (v * scale).round() / scale
    }

    /// Keeps a `size` card near `anchor` inside `bounds` (with `margin` and `top_inset`):
    /// tries right of `anchor`, else left, else below, then clamps to the safe area.
    /// When `anchor` is `None`, places the card in the top-right corner of the safe area.
    ///
    /// Exact mirror of Freefall `OverlayGeometry.placeCard(size:near:pointer:in:margin:topInset:)`.
    pub fn place_card(
        size: Size2D,
        anchor: Option<Rect2D>,
        _pointer: Point2D,
        bounds: Rect2D,
        margin: f64,
        top_inset: f64,
    ) -> Rect2D {
        let area = Rect2D::new(
            bounds.min_x() + margin,
            bounds.min_y() + top_inset,
            bounds.width - 2.0 * margin,
            bounds.height - top_inset - margin,
        );
        let gap = draw_limits::CARD_ANCHOR_GAP;
        let mut r = if let Some(a) = anchor {
            let right = Rect2D::new(a.max_x() + gap, a.min_y(), size.width, size.height);
            let left = Rect2D::new(
                a.min_x() - gap - size.width,
                a.min_y(),
                size.width,
                size.height,
            );
            let below = Rect2D::new(a.min_x(), a.max_y() + gap, size.width, size.height);
            [right, left, below]
                .into_iter()
                .find(|cand| {
                    area.contains_point(Point2D::new(cand.min_x(), cand.min_y()))
                        && area.contains_point(Point2D::new(cand.max_x(), cand.min_y()))
                })
                .unwrap_or(right)
        } else {
            // No target: the top-right corner of the display.
            Rect2D::new(
                area.max_x() - size.width,
                area.min_y(),
                size.width,
                size.height,
            )
        };
        r.x = r.min_x().max(area.min_x()).min(area.max_x() - size.width);
        r.y = r
            .min_y()
            .max(area.min_y())
            .min(area.min_y().max(area.max_y() - size.height));
        r
    }

    /// Places a callout/card near `anchor` inside `bounds` while avoiding overlap with `obstacles`
    /// (such as already-placed callouts, badges, or cards) and `anchor` itself.
    ///
    /// Candidate search order preserves Freefall's preferred reading flow:
    /// right -> left -> below -> above -> stacked nudges around `obstacles`.
    /// When `obstacles` is empty and the standard `[right, left, below]` fits, this matches
    /// [`Self::place_card`]. When all candidates overlap on a crowded display, picks the
    /// in-bounds clamped candidate with the smallest total overlap area.
    #[allow(clippy::too_many_arguments)]
    pub fn place_callout_non_overlapping(
        size: Size2D,
        anchor: Option<Rect2D>,
        pointer: Point2D,
        bounds: Rect2D,
        obstacles: &[Rect2D],
        margin: f64,
        top_inset: f64,
        obstacle_gap: f64,
    ) -> Rect2D {
        if obstacles.is_empty() {
            return Self::place_card(size, anchor, pointer, bounds, margin, top_inset);
        }

        let area = Rect2D::new(
            bounds.min_x() + margin,
            bounds.min_y() + top_inset,
            (bounds.width - 2.0 * margin).max(0.0),
            (bounds.height - top_inset - margin).max(0.0),
        );
        let gap = draw_limits::CARD_ANCHOR_GAP;
        let pad = obstacle_gap.max(0.0);

        let clamp_to_area = |mut r: Rect2D| -> Rect2D {
            r.x = r
                .min_x()
                .max(area.min_x())
                .min(area.min_x().max(area.max_x() - size.width));
            r.y = r
                .min_y()
                .max(area.min_y())
                .min(area.min_y().max(area.max_y() - size.height));
            r
        };

        let overlap_cost = |cand: Rect2D| -> f64 {
            let mut total = 0.0;
            for &obs in obstacles {
                total += cand.intersection_area(obs.inset_by(-pad, -pad));
            }
            if let Some(a) = anchor {
                total += cand.intersection_area(a);
            }
            total
        };

        let mut best = Self::place_card(size, anchor, pointer, bounds, margin, top_inset);
        let mut best_cost = overlap_cost(best);
        if best_cost == 0.0 && area.contains_rect(best) {
            return best;
        }

        let mut candidates: Vec<Rect2D> = Vec::with_capacity(12 + obstacles.len() * 2);

        if let Some(a) = anchor {
            let primary = [
                // Right, left, below, above
                Rect2D::new(a.max_x() + gap, a.min_y(), size.width, size.height),
                Rect2D::new(
                    a.min_x() - gap - size.width,
                    a.min_y(),
                    size.width,
                    size.height,
                ),
                Rect2D::new(a.min_x(), a.max_y() + gap, size.width, size.height),
                Rect2D::new(
                    a.min_x(),
                    a.min_y() - gap - size.height,
                    size.width,
                    size.height,
                ),
                // Right/left bottom-aligned with anchor
                Rect2D::new(
                    a.max_x() + gap,
                    a.max_y() - size.height,
                    size.width,
                    size.height,
                ),
                Rect2D::new(
                    a.min_x() - gap - size.width,
                    a.max_y() - size.height,
                    size.width,
                    size.height,
                ),
                // Below/above right-aligned with anchor
                Rect2D::new(
                    a.max_x() - size.width,
                    a.max_y() + gap,
                    size.width,
                    size.height,
                ),
                Rect2D::new(
                    a.max_x() - size.width,
                    a.min_y() - gap - size.height,
                    size.width,
                    size.height,
                ),
            ];
            for cand in primary {
                if area.contains_rect(cand) {
                    candidates.push(cand);
                }
            }
            // Also try clamped versions of the four primary slots and nudges past obstacles.
            for cand in primary.iter().take(4) {
                let clamped = clamp_to_area(*cand);
                candidates.push(clamped);
                for &obs in obstacles {
                    if clamped.intersects(obs.inset_by(-pad, -pad)) {
                        candidates.push(clamp_to_area(Rect2D::new(
                            clamped.x,
                            obs.max_y() + pad,
                            size.width,
                            size.height,
                        )));
                        candidates.push(clamp_to_area(Rect2D::new(
                            clamped.x,
                            obs.min_y() - pad - size.height,
                            size.width,
                            size.height,
                        )));
                    }
                }
            }
        } else {
            // Top-right corner first, then stack downward or shift leftward past obstacles.
            let base = clamp_to_area(Rect2D::new(
                area.max_x() - size.width,
                area.min_y(),
                size.width,
                size.height,
            ));
            candidates.push(base);
            for &obs in obstacles {
                candidates.push(clamp_to_area(Rect2D::new(
                    base.x,
                    obs.max_y() + pad,
                    size.width,
                    size.height,
                )));
                candidates.push(clamp_to_area(Rect2D::new(
                    obs.min_x() - pad - size.width,
                    area.min_y(),
                    size.width,
                    size.height,
                )));
            }
        }

        for cand in candidates {
            let cost = overlap_cost(cand);
            if cost == 0.0 {
                return cand;
            }
            if cost < best_cost {
                best_cost = cost;
                best = cand;
            }
        }
        best
    }
}

// ---------------------------------------------------------------------------
// Capture filter for own windows
// ---------------------------------------------------------------------------

/// Controls which of the application's own windows appear in captured frames.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum OwnWindowFilter {
    /// Exclude the app's own windows, except these IDs (e.g. the drawing overlay layer).
    ExcludeApp { except: Vec<u32> },
    /// Include the app's own windows, except these IDs.
    ExcludeWindows(Vec<u32>),
}

impl OwnWindowFilter {
    /// Selects the capture filter from user preferences (`include_own`, `draw_visible`).
    pub fn choose(include_own: bool, draw_visible: bool, draw_windows: &[u32]) -> Self {
        match (include_own, draw_visible) {
            (false, true) => Self::ExcludeApp {
                except: draw_windows.to_vec(),
            },
            (false, false) => Self::ExcludeApp { except: Vec::new() },
            (true, true) => Self::ExcludeWindows(Vec::new()),
            (true, false) => Self::ExcludeWindows(draw_windows.to_vec()),
        }
    }

    /// True when a window with `id` is visible in captured frames.
    pub fn shows(&self, id: u32, is_ours: bool) -> bool {
        match self {
            Self::ExcludeApp { except } => !is_ours || except.contains(&id),
            Self::ExcludeWindows(ids) => !ids.contains(&id),
        }
    }
}

// ---------------------------------------------------------------------------
// Answer card Markdown subset parser
// ---------------------------------------------------------------------------

/// Lightweight Markdown block subset used inside written answer cards.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AnswerBlock {
    Heading { level: usize, text: String },
    Paragraph(String),
    Bullet(String),
    Numbered { n: i32, text: String },
    Code(String),
    Rule,
}

impl AnswerBlock {
    /// Parses headings (`#`..`###`), rules (`---`/`***`), bullets (`-`/`*`/`•`),
    /// numbered steps (`1.`/`1)`), fenced code blocks (`` ``` ``), and paragraphs.
    pub fn parse(text: &str) -> Vec<Self> {
        let mut out = Vec::new();
        let mut para: Vec<&str> = Vec::new();
        let mut code: Option<Vec<&str>> = None;

        fn flush(para: &mut Vec<&str>, out: &mut Vec<AnswerBlock>) {
            if !para.is_empty() {
                out.push(AnswerBlock::Paragraph(para.join(" ")));
                para.clear();
            }
        }

        let normalized = if text.contains("\r\n") {
            Cow::Owned(text.replace("\r\n", "\n"))
        } else {
            Cow::Borrowed(text)
        };
        for raw in normalized.split('\n') {
            let line = raw.trim_matches(|c: char| c.is_whitespace());
            if line.starts_with("```") {
                if let Some(c) = code.take() {
                    out.push(Self::Code(c.join("\n")));
                } else {
                    flush(&mut para, &mut out);
                    code = Some(Vec::new());
                }
                continue;
            }
            if let Some(ref mut c) = code {
                c.push(raw);
                continue;
            }
            if line.is_empty() {
                flush(&mut para, &mut out);
                continue;
            }
            if let Some((level, rest)) = parse_heading(line) {
                flush(&mut para, &mut out);
                out.push(Self::Heading {
                    level,
                    text: rest.to_string(),
                });
            } else if line == "---" || line == "***" {
                flush(&mut para, &mut out);
                out.push(Self::Rule);
            } else if let Some(rest) = parse_bullet(line) {
                flush(&mut para, &mut out);
                out.push(Self::Bullet(rest.to_string()));
            } else if let Some((n, rest)) = parse_numbered(line) {
                flush(&mut para, &mut out);
                out.push(Self::Numbered {
                    n,
                    text: rest.to_string(),
                });
            } else {
                para.push(line);
            }
        }
        if let Some(c) = code {
            out.push(Self::Code(c.join("\n")));
        }
        flush(&mut para, &mut out);
        out
    }

    /// Plain text for the Copy button: trims surrounding whitespace/newlines.
    pub fn plain(text: &str) -> String {
        text.trim().to_string()
    }
}

/// Matches `^#{1,3}\s+(.*)$`.
fn parse_heading(line: &str) -> Option<(usize, &str)> {
    let hashes = line.bytes().take_while(|&b| b == b'#').count();
    if !(1..=3).contains(&hashes) {
        return None;
    }
    let after = &line[hashes..];
    let first = after.chars().next()?;
    if !first.is_whitespace() {
        return None;
    }
    Some((
        hashes,
        after.trim_start_matches(|c: char| c.is_whitespace()),
    ))
}

/// Matches `^[-*•]\s+(.*)$`.
fn parse_bullet(line: &str) -> Option<&str> {
    let mut chars = line.chars();
    let marker = chars.next()?;
    if !matches!(marker, '-' | '*' | '•') {
        return None;
    }
    let after = chars.as_str();
    let first = after.chars().next()?;
    if !first.is_whitespace() {
        return None;
    }
    Some(after.trim_start_matches(|c: char| c.is_whitespace()))
}

/// Matches `^\d{1,3}[.)]\s+(.*)$`.
fn parse_numbered(line: &str) -> Option<(i32, &str)> {
    let digits_len = line.bytes().take_while(|b| b.is_ascii_digit()).count();
    if !(1..=3).contains(&digits_len) {
        return None;
    }
    let after_digits = &line[digits_len..];
    let punct = after_digits.as_bytes().first().copied()?;
    if punct != b'.' && punct != b')' {
        return None;
    }
    let after_punct = &after_digits[1..];
    let first = after_punct.chars().next()?;
    if !first.is_whitespace() {
        return None;
    }
    let n = line[..digits_len].parse::<i32>().ok().unwrap_or(1);
    Some((
        n,
        after_punct.trim_start_matches(|c: char| c.is_whitespace()),
    ))
}

// ---------------------------------------------------------------------------
// Unit tests (mirroring Freefall's DrawTests.swift + edge cases)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn main_display() -> DisplayGeometry {
        DisplayGeometry::new(1, 0.0, 0.0, 1512.0, 982.0, 2.0)
    }

    fn left_display() -> DisplayGeometry {
        DisplayGeometry::new(2, -1920.0, 100.0, 1920.0, 1080.0, 1.0)
    }

    fn above_display() -> DisplayGeometry {
        DisplayGeometry::new(3, 200.0, -1440.0, 2560.0, 1440.0, 2.0)
    }

    fn test_item(
        shape: DrawShape,
        id: Option<&str>,
        keep: bool,
        start: f64,
        window: Option<u32>,
    ) -> DrawItem {
        let mut spec = DrawSpec::new(shape);
        spec.nums = vec![0, 0, 10, 10];
        if shape == DrawShape::Answer {
            spec.text = Some("a".to_string());
        }
        spec.id = id.map(ToOwned::to_owned);
        spec.keep = keep;
        let unique = format!(
            "{}-{}-{}-{}",
            id.unwrap_or("anon"),
            start.to_bits(),
            keep,
            window.unwrap_or(0)
        );
        DrawItem::new(
            unique,
            spec,
            DrawPlacement::new(Rect2D::new(0.0, 0.0, 10.0, 10.0)),
            start,
            draw_limits::LIFE_SECS,
            draw_limits::DEFAULT_DRAW_TIME_SECS,
            window,
            false,
        )
    }

    #[test]
    fn curved_arrow_control_point_and_head_wings_match_freefall() {
        // Horizontal left-to-right bends UP (smaller Y).
        let a = Point2D::new(0.0, 100.0);
        let b = Point2D::new(200.0, 100.0);
        let c = DrawGeometry::arrow_control(a, b, false).unwrap();
        assert!((c.x - 100.0).abs() < 1e-9);
        assert!((c.y - 60.0).abs() < 1e-9);

        // Horizontal right-to-left STILL bends UP (same control point).
        let c_rev = DrawGeometry::arrow_control(b, a, false).unwrap();
        assert!((c_rev.x - 100.0).abs() < 1e-9);
        assert!((c_rev.y - 60.0).abs() < 1e-9);

        // Vertical arrow bends LEFT (n.y == 0 && n.x > 0 flips to n.x < 0).
        let v_down = DrawGeometry::arrow_control(
            Point2D::new(100.0, 0.0),
            Point2D::new(100.0, 200.0),
            false,
        )
        .unwrap();
        let v_up = DrawGeometry::arrow_control(
            Point2D::new(100.0, 200.0),
            Point2D::new(100.0, 0.0),
            false,
        )
        .unwrap();
        assert!((v_down.x - 60.0).abs() < 1e-9 && (v_down.y - 100.0).abs() < 1e-9);
        assert!((v_up.x - 60.0).abs() < 1e-9 && (v_up.y - 100.0).abs() < 1e-9);

        // Long arrow caps bend at 80 pt.
        let long_c = DrawGeometry::arrow_control(
            Point2D::new(0.0, 500.0),
            Point2D::new(1000.0, 500.0),
            false,
        )
        .unwrap();
        assert!((long_c.x - 500.0).abs() < 1e-9 && (long_c.y - 420.0).abs() < 1e-9);

        // Straight or tiny (<= 1 pt) returns None.
        assert_eq!(
            DrawGeometry::arrow_control(Point2D::ZERO, Point2D::new(5.0, 5.0), true),
            None
        );
        assert_eq!(
            DrawGeometry::arrow_control(Point2D::ZERO, Point2D::new(1.0, 0.0), false),
            None
        );
        assert_eq!(
            DrawGeometry::arrow_control(Point2D::ZERO, Point2D::ZERO, false),
            None
        );

        // Head angle follows tangent from control to tip (or from start when straight).
        let angle = DrawGeometry::head_angle(a, b, Some(c));
        let expected_angle = (100.0_f64 - 60.0).atan2(200.0 - 100.0);
        assert!((angle - expected_angle).abs() < 1e-12);
        let straight_angle = DrawGeometry::head_angle(a, b, None);
        assert!(straight_angle.abs() < 1e-12);

        // Head wings have exact length `size` and symmetric spread `PI / 7`.
        let size = DrawGeometry::head_size_for_width(3.5);
        assert!((size - 16.6).abs() < 1e-9);
        let (wl, wr) = DrawGeometry::head_corners(b, angle, size);
        assert!((b.distance_to(wl) - size).abs() < 1e-9);
        assert!((b.distance_to(wr) - size).abs() < 1e-9);
        let spread = PI / 7.0;
        let expected_chord = 2.0 * size * spread.sin();
        assert!((wl.distance_to(wr) - expected_chord).abs() < 1e-9);

        // Quadratic Bezier sampling hits endpoints and midpoint at t=0.5.
        let sampled = DrawGeometry::sample_arrow(a, b, false, 16);
        assert_eq!(sampled.len(), 17);
        assert_eq!(sampled[0], a);
        assert_eq!(sampled[16], b);
        let mid = sampled[8];
        // At t=0.5: 0.25*a + 0.5*c + 0.25*b = (100, 80)
        assert!((mid.x - 100.0).abs() < 1e-9 && (mid.y - 80.0).abs() < 1e-9);
    }

    #[test]
    fn circle_and_ellipse_points_start_at_top_and_close_loop() {
        let circle = DrawGeometry::circle_points(Point2D::new(50.0, 60.0), 20.0, 72);
        assert_eq!(circle.len(), 73);
        // Starts at 12 o'clock (top: y = cy - r).
        assert!((circle[0].x - 50.0).abs() < 1e-9 && (circle[0].y - 40.0).abs() < 1e-9);
        // 3 o'clock at i = 18.
        assert!((circle[18].x - 70.0).abs() < 1e-9 && (circle[18].y - 60.0).abs() < 1e-9);
        // 6 o'clock at i = 36.
        assert!((circle[36].x - 50.0).abs() < 1e-9 && (circle[36].y - 80.0).abs() < 1e-9);
        // 9 o'clock at i = 54.
        assert!((circle[54].x - 30.0).abs() < 1e-9 && (circle[54].y - 60.0).abs() < 1e-9);
        // Closes back to start.
        assert!((circle[72].x - circle[0].x).abs() < 1e-9);
        assert!((circle[72].y - circle[0].y).abs() < 1e-9);

        let ellipse = DrawGeometry::ellipse_points(Rect2D::new(10.0, 20.0, 100.0, 40.0), 4);
        assert_eq!(ellipse.len(), 5);
        assert!((ellipse[0].x - 60.0).abs() < 1e-9 && (ellipse[0].y - 20.0).abs() < 1e-9);
        assert!((ellipse[1].x - 110.0).abs() < 1e-9 && (ellipse[1].y - 40.0).abs() < 1e-9);
        assert!((ellipse[2].x - 60.0).abs() < 1e-9 && (ellipse[2].y - 60.0).abs() < 1e-9);
        assert!((ellipse[3].x - 10.0).abs() < 1e-9 && (ellipse[3].y - 40.0).abs() < 1e-9);
    }

    #[test]
    fn smooth_catmull_rom_and_polyline_pacing() {
        let pts = [
            Point2D::new(0.0, 0.0),
            Point2D::new(50.0, 40.0),
            Point2D::new(100.0, 0.0),
        ];
        let segs = Smooth::segments(&pts);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].end, pts[1]);
        assert_eq!(segs[1].end, pts[2]);
        assert!(Smooth::segments(&[Point2D::ZERO]).is_empty());

        let right_tri = [Point2D::ZERO, Point2D::new(3.0, 4.0)];
        assert!((Polyline::length(&right_tri) - 5.0).abs() < 1e-9);

        let corner = [
            Point2D::ZERO,
            Point2D::new(10.0, 0.0),
            Point2D::new(10.0, 10.0),
        ];
        assert_eq!(
            Polyline::point_at(&corner, 0.75),
            Some(Point2D::new(10.0, 5.0))
        );
        assert_eq!(Polyline::point_at(&[], 0.5), None);
        assert_eq!(
            Polyline::duration(&[Point2D::ZERO, Point2D::new(700.0, 0.0)], 700.0),
            1.0
        );
        assert_eq!(
            Polyline::duration(&[Point2D::ZERO, Point2D::new(1.0, 0.0)], 700.0),
            0.2
        );
        assert_eq!(
            Polyline::duration(&[Point2D::ZERO, Point2D::new(10_000.0, 0.0)], 500.0),
            6.0
        );
    }

    #[test]
    fn panels_cover_each_display_and_seams() {
        let main = main_display();
        let left = left_display();
        let above = above_display();
        let h = main.height_pt;

        assert_eq!(
            OverlayGeometry::appkit_frame(&main, h),
            Rect2D::new(0.0, 0.0, 1512.0, 982.0)
        );
        assert_eq!(
            OverlayGeometry::appkit_frame(&left, h),
            Rect2D::new(-1920.0, -198.0, 1920.0, 1080.0)
        );
        assert_eq!(
            OverlayGeometry::appkit_frame(&above, h),
            Rect2D::new(200.0, 982.0, 2560.0, 1440.0)
        );
        assert_eq!(
            OverlayGeometry::local(Point2D::new(-1900.0, 120.0), &left),
            Point2D::new(20.0, 20.0)
        );
        assert_eq!(
            OverlayGeometry::local(Point2D::new(300.0, -1400.0), &above),
            Point2D::new(100.0, 40.0)
        );

        let ds = [main, left, above];
        let seam = Rect2D::new(-40.0, 200.0, 80.0, 30.0);
        let mut touching_ids: Vec<u32> = OverlayGeometry::displays_touching(seam, &ds)
            .into_iter()
            .map(|d| d.id)
            .collect();
        touching_ids.sort_unstable();
        assert_eq!(touching_ids, vec![1, 2]);

        let above_ids: Vec<u32> =
            OverlayGeometry::displays_touching(Rect2D::new(500.0, -50.0, 10.0, 10.0), &ds)
                .into_iter()
                .map(|d| d.id)
                .collect();
        assert_eq!(above_ids, vec![3]);
        assert_eq!(
            OverlayGeometry::display_for(Point2D::new(-10.0, 50.0), &ds).map(|d| d.id),
            Some(1)
        );
        assert_eq!(
            OverlayGeometry::display_for(Point2D::new(-500.0, 500.0), &ds).map(|d| d.id),
            Some(2)
        );
    }

    #[test]
    fn retina_secondary_display_mapping_and_placement() {
        let above = above_display();
        let (w, h) = FrameMapping::frame_size(above.width_pt, above.height_pt, above.scale, 1280);
        let m = FrameMapping::new(w, h, above);

        let mut box_spec = DrawSpec::new(DrawShape::Box);
        box_spec.nums = vec![0, 0, 640, 360];
        let p = DrawGeometry::place(&box_spec, Some(&m), None, None).unwrap();
        assert!((p.rect.min_x() - 200.0).abs() < 1.1 && (p.rect.min_y() + 1440.0).abs() < 1.1);
        assert!((p.rect.width - 1280.0).abs() < 0.01 && (p.rect.height - 720.0).abs() < 0.01);

        let mut circle_spec = DrawSpec::new(DrawShape::Circle);
        circle_spec.nums = vec![640, 360, 100];
        let c = DrawGeometry::place(&circle_spec, Some(&m), None, None).unwrap();
        assert!((c.rect.width - 400.0).abs() < 0.01);

        let mut pen_spec = DrawSpec::new(DrawShape::Pen);
        pen_spec.nums = vec![10, 10, 100, 0, 0, 50];
        let pen = DrawGeometry::place(&pen_spec, Some(&m), None, None).unwrap();
        assert_eq!(pen.points.len(), 3);
        assert!((pen.points[1].x - pen.points[0].x - 200.0).abs() < 0.2);
        assert!((pen.points[2].y - pen.points[1].y - 100.0).abs() < 0.2);

        assert_eq!(OverlayGeometry::pixel_aligned(10.3, 2.0), 10.5);
        assert_eq!(OverlayGeometry::pixel_aligned(10.3, 1.0), 10.0);
    }

    #[test]
    fn element_shapes_follow_element_and_stay_in_bounds() {
        let el = Rect2D::new(400.0, 300.0, 80.0, 24.0);
        let mut box_spec = DrawSpec::new(DrawShape::Box);
        box_spec.element = Some(1);
        let placed_box = DrawGeometry::place(&box_spec, None, Some(el), None).unwrap();
        assert_eq!(placed_box.rect, el.inset_by(-4.0, -4.0));

        let mut step_spec = DrawSpec::new(DrawShape::Step);
        step_spec.element = Some(1);
        step_spec.step = Some(2);
        let step = DrawGeometry::place(&step_spec, None, Some(el), None).unwrap();
        assert_eq!(step.anchor, Point2D::new(396.0, 312.0));

        let bounds = Rect2D::new(0.0, 0.0, 1512.0, 982.0);
        let mut arrow_spec = DrawSpec::new(DrawShape::Arrow);
        arrow_spec.element = Some(1);
        let arrow = DrawGeometry::place(&arrow_spec, None, Some(el), Some(bounds)).unwrap();
        let (a, b) = (arrow.points[0], arrow.points[1]);
        assert!(bounds.contains_point(a));
        assert!(!el.contains_point(b));
        assert!(el.inset_by(-7.0, -7.0).contains_point(b));

        // Near top-left corner, arrow picks an alternate corner inside bounds.
        let corner = Rect2D::new(10.0, 10.0, 40.0, 20.0);
        let (s, _) =
            DrawGeometry::arrow_to_element(corner, Some(bounds), draw_limits::DEFAULT_ARROW_REACH);
        assert!(bounds.inset_by(12.0, 12.0).contains_point(s));

        // Free answer returns None so the client chooses placement.
        let mut ans_spec = DrawSpec::new(DrawShape::Answer);
        ans_spec.text = Some("x".to_string());
        assert_eq!(DrawGeometry::place(&ans_spec, None, None, None), None);
    }

    #[test]
    fn cards_and_non_overlapping_callouts_stay_on_display() {
        let d = Rect2D::new(0.0, 0.0, 1512.0, 982.0);
        let size = Size2D::new(380.0, 300.0);

        let free = OverlayGeometry::place_card(size, None, Point2D::ZERO, d, 16.0, 40.0);
        assert_eq!(free, Rect2D::new(1512.0 - 16.0 - 380.0, 40.0, 380.0, 300.0));

        let right = OverlayGeometry::place_card(
            size,
            Some(Rect2D::new(100.0, 200.0, 50.0, 20.0)),
            Point2D::ZERO,
            d,
            16.0,
            40.0,
        );
        assert_eq!(right.min_x(), 164.0);
        assert_eq!(right.min_y(), 200.0);

        let left = OverlayGeometry::place_card(
            size,
            Some(Rect2D::new(1400.0, 200.0, 50.0, 20.0)),
            Point2D::ZERO,
            d,
            16.0,
            40.0,
        );
        assert!(left.max_x() <= 1386.0 && d.contains_rect(left));

        let low = OverlayGeometry::place_card(
            size,
            Some(Rect2D::new(100.0, 900.0, 50.0, 20.0)),
            Point2D::ZERO,
            d,
            16.0,
            40.0,
        );
        assert!(low.max_y() <= 982.0 - 16.0);

        // Non-overlapping callout placement avoids an existing callout occupying the right side.
        let anchor = Rect2D::new(500.0, 300.0, 80.0, 30.0);
        let callout_size = Size2D::new(220.0, 80.0);
        let first = OverlayGeometry::place_callout_non_overlapping(
            callout_size,
            Some(anchor),
            Point2D::ZERO,
            d,
            &[],
            16.0,
            40.0,
            6.0,
        );
        let second = OverlayGeometry::place_callout_non_overlapping(
            callout_size,
            Some(anchor),
            Point2D::ZERO,
            d,
            &[first],
            16.0,
            40.0,
            6.0,
        );
        assert!(!second.intersects(first));
        assert!(!second.intersects(anchor));
        assert!(d.contains_rect(second));

        // Third callout avoids both first (right) and second (left), landing below.
        let third = OverlayGeometry::place_callout_non_overlapping(
            callout_size,
            Some(anchor),
            Point2D::ZERO,
            d,
            &[first, second],
            16.0,
            40.0,
            6.0,
        );
        assert!(!third.intersects(first));
        assert!(!third.intersects(second));
        assert!(!third.intersects(anchor));
        assert!(d.contains_rect(third));
    }

    #[test]
    fn colors_and_min_alpha_floor() {
        assert_eq!(DrawColor::rgba(Some("red")).unwrap().r, 1.0);
        assert_eq!(
            DrawColor::rgba(Some("#00ff00")),
            Some(Rgba {
                r: 0.0,
                g: 1.0,
                b: 0.0,
                a: 1.0
            })
        );
        let half_blue = DrawColor::rgba(Some("#0000ff80")).unwrap();
        assert!((half_blue.a - 128.0 / 255.0).abs() < 1e-9 && half_blue.b == 1.0);
        // Floor at MIN_ALPHA (0x40).
        let faint = DrawColor::rgba(Some("#ff000001")).unwrap();
        assert!((faint.a - f64::from(draw_limits::MIN_ALPHA) / 255.0).abs() < 1e-12);
        assert_eq!(DrawColor::rgba(Some("chartreuse")), None);
        assert_eq!(DrawColor::rgba(None), None);
    }

    #[test]
    fn board_limits_eviction_replacement_and_lifecycle() {
        let mut board = DrawBoard::new();
        board
            .add(test_item(DrawShape::Box, Some("k"), true, 0.0, None))
            .unwrap();
        let mut first_id = None;
        for i in 0..(draw_limits::MAX_ON_SCREEN - 1) {
            let it = test_item(DrawShape::Box, None, false, i as f64, None);
            if first_id.is_none() {
                first_id = Some(it.id.clone());
            }
            board.add(it).unwrap();
        }
        assert_eq!(board.items().len(), draw_limits::MAX_ON_SCREEN);
        let evicted = board
            .add(test_item(DrawShape::Box, None, false, 99.0, None))
            .unwrap();
        assert_eq!(evicted, vec![first_id.unwrap()]);
        assert_eq!(board.items().len(), draw_limits::MAX_ON_SCREEN);
        assert!(board.items().iter().any(|it| it.name() == Some("k")));

        // Kept cap enforcement and in-place replacement by @id.
        let mut b2 = DrawBoard::new();
        for i in 0..draw_limits::MAX_KEPT {
            let name = format!("k{i}");
            b2.add(test_item(DrawShape::Box, Some(&name), true, i as f64, None))
                .unwrap();
        }
        assert!(
            b2.add(test_item(DrawShape::Box, None, true, 100.0, None))
                .is_err()
        );
        b2.add(test_item(DrawShape::Box, Some("k0"), true, 200.0, None))
            .unwrap();
        assert_eq!(b2.kept_count(), draw_limits::MAX_KEPT);
        assert!(b2.erase_by_name("k0").is_some());
        assert_eq!(b2.kept_count(), draw_limits::MAX_KEPT - 1);

        // Move, dismiss, erase touching, expire, clear.
        let mut b3 = DrawBoard::new();
        b3.add(test_item(DrawShape::Box, Some("a"), true, 0.0, Some(7)))
            .unwrap();
        b3.add(test_item(DrawShape::Box, Some("b"), false, 0.0, Some(8)))
            .unwrap();
        b3.add(test_item(DrawShape::Answer, Some("c"), false, 0.0, None))
            .unwrap();
        assert_eq!(b3.move_window(7, 50.0, -2.0).len(), 1);
        assert_eq!(
            b3.items()
                .iter()
                .find(|it| it.name() == Some("a"))
                .unwrap()
                .place
                .rect
                .origin(),
            Point2D::new(50.0, -2.0)
        );
        let dismissed = b3.dismiss_window(8);
        assert_eq!(
            dismissed.iter().map(DrawItem::name).collect::<Vec<_>>(),
            vec![Some("b")]
        );
        let erased = b3.erase_touching(Rect2D::new(0.0, 0.0, 3.0, 3.0));
        assert_eq!(erased.len(), 1);
        assert_eq!(erased[0].name(), Some("c"));

        b3.add(test_item(DrawShape::Box, Some("d"), false, 0.0, None))
            .unwrap();
        b3.expire(0.45 + draw_limits::LIFE_SECS + 0.9);
        assert_eq!(b3.items().len(), 1);
        assert_eq!(b3.items()[0].name(), Some("a"));
        assert!(b3.clear() > 0 && b3.items().is_empty());
    }

    #[test]
    fn fade_and_draw_on_progress() {
        let it = test_item(DrawShape::Box, None, false, 10.0, None);
        assert_eq!(it.opacity(10.0), 0.0);
        assert_eq!(it.opacity(10.2), 1.0);
        let mid_out = it.opacity(it.until + 0.4);
        assert!(mid_out > 0.0 && mid_out < 1.0);
        assert_eq!(it.opacity(it.until + 0.81), 0.0);
        assert_eq!(it.progress(10.0, false), 0.0);
        assert_eq!(it.progress(10.45, false), 1.0);
        assert!(it.progress(10.1, false) > 0.4);
        assert_eq!(it.progress(10.0, true), 1.0);

        let kept = test_item(DrawShape::Box, None, true, 0.0, None);
        assert!(kept.is_kept() && kept.opacity(1e6) == 1.0);
        assert!(test_item(DrawShape::Answer, None, false, 0.0, None).is_kept());
    }

    #[test]
    fn own_window_filter_and_answer_blocks_and_words() {
        let draw = [41_u32, 42];
        let f = OwnWindowFilter::choose(false, true, &draw);
        assert_eq!(
            f,
            OwnWindowFilter::ExcludeApp {
                except: vec![41, 42]
            }
        );
        assert!(f.shows(41, true) && f.shows(42, true));
        assert!(!f.shows(50, true) && f.shows(7, false));

        let f_hidden = OwnWindowFilter::choose(true, false, &draw);
        assert!(!f_hidden.shows(41, true) && f_hidden.shows(50, true));

        let md = "## Export a PDF\nOpen the file first.\nIt must be saved.\n\n1. Choose File > Export.\n2) Pick `PDF`.\n- Quality: Best\n* Pages: All\n```\ncmd+shift+e\n```\n---\nDone.";
        assert_eq!(
            AnswerBlock::parse(md),
            vec![
                AnswerBlock::Heading {
                    level: 2,
                    text: "Export a PDF".into()
                },
                AnswerBlock::Paragraph("Open the file first. It must be saved.".into()),
                AnswerBlock::Numbered {
                    n: 1,
                    text: "Choose File > Export.".into()
                },
                AnswerBlock::Numbered {
                    n: 2,
                    text: "Pick `PDF`.".into()
                },
                AnswerBlock::Bullet("Quality: Best".into()),
                AnswerBlock::Bullet("Pages: All".into()),
                AnswerBlock::Code("cmd+shift+e".into()),
                AnswerBlock::Rule,
                AnswerBlock::Paragraph("Done.".into()),
            ]
        );
        assert_eq!(AnswerBlock::plain("  x \n"), "x");

        let mut box_spec = DrawSpec::new(DrawShape::Box);
        box_spec.text = Some("Save".into());
        assert_eq!(DrawWords::done(&box_spec), "Highlighted \"Save\"");

        let mut step_spec = DrawSpec::new(DrawShape::Step);
        step_spec.step = Some(2);
        assert_eq!(DrawWords::done(&step_spec), "Showed step 2");

        let mut ans_spec = DrawSpec::new(DrawShape::Answer);
        ans_spec.text = Some("long".into());
        assert_eq!(DrawWords::done(&ans_spec), "Answered");
    }

    #[test]
    fn connector_endpoints_and_label_anchors_and_roundtrip_mapping() {
        let card = Rect2D::new(300.0, 200.0, 200.0, 100.0);
        let target = Rect2D::new(100.0, 220.0, 60.0, 40.0);
        let (from, to) = DrawGeometry::connector_endpoints(card, target).unwrap();
        assert!((from.x - 300.0).abs() < 1e-6);
        assert!((to.x - 164.0).abs() < 1e-6);

        // Adjacent card/target within 12 pt suppresses connector.
        let near_card = Rect2D::new(166.0, 220.0, 100.0, 40.0);
        assert_eq!(DrawGeometry::connector_endpoints(near_card, target), None);

        // Label anchors: beside when room, else below, else above.
        let bounds = Rect2D::new(0.0, 0.0, 500.0, 300.0);
        let label_sz = Size2D::new(100.0, 24.0);
        let mid_place = DrawPlacement::new(Rect2D::new(100.0, 100.0, 80.0, 30.0));
        let beside = DrawGeometry::label_anchor(DrawShape::Box, &mid_place, label_sz, Some(bounds));
        assert!((beside.x - 240.0).abs() < 1e-9);

        let right_edge_place = DrawPlacement::new(Rect2D::new(420.0, 100.0, 60.0, 30.0));
        let below =
            DrawGeometry::label_anchor(DrawShape::Box, &right_edge_place, label_sz, Some(bounds));
        assert!((below.y - 138.0).abs() < 1e-9);

        let bottom_right_place = DrawPlacement::new(Rect2D::new(420.0, 260.0, 60.0, 30.0));
        let above =
            DrawGeometry::label_anchor(DrawShape::Box, &bottom_right_place, label_sz, Some(bounds));
        assert!((above.y - (260.0 - 24.0 - 8.0)).abs() < 1e-9);

        // Mapping roundtrip to_global -> to_shot.
        let m = FrameMapping::new(
            1000,
            500,
            DisplayGeometry::new(1, 100.0, 50.0, 500.0, 250.0, 2.0),
        );
        let g = m.to_global(300.0, 100.0);
        assert_eq!(m.to_shot(g.x, g.y), Some((300, 100)));
        assert_eq!(m.to_shot(0.0, 0.0), None);

        // Bounding of empty slice is NULL.
        assert!(DrawGeometry::bounding(&[]).is_null());
        assert!(!Rect2D::NULL.intersects(bounds));
        assert!(!Rect2D::NULL.contains_point(Point2D::ZERO));
    }
}
