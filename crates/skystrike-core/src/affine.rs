//! Zero-dependency 2D affine geometry, integer center-of-pixel viewport projection,
//! half-open 9-point region anchors, 4-state protected semantic fields, isolated
//! semantic capacity slots, and generation-stamped look tables.
//!
//! Designed for deterministic desktop grounding across mixed-DPI multi-monitor
//! virtual desktops without intermediate floating-point rounding drift.

use std::collections::VecDeque;
use std::sync::{Mutex, MutexGuard};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Relative determinant tolerance guarding [`Affine2D::try_invert`] against
/// singular or near-singular transforms.
pub const SINGULARITY_EPSILON: f64 = 1e-12;

/// Maximum number of non-overlapping [`ViewRegion`] tiles allowed per viewport.
pub const MAX_VIEW_REGIONS: usize = 16;

/// Default maximum number of retained native semantic looks in a [`LookTable`].
pub const DEFAULT_LOOK_TABLE_CAPACITY: usize = 8;

/// Errors returned by affine transforms, viewport projections, and semantic metadata.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum AffineError {
    #[error("affine transform or coordinate contains non-finite value")]
    NonFinite,
    #[error("affine transform is singular or near-singular (determinant={determinant:.3e})")]
    Singular { determinant: f64 },
    #[error("rectangle or raster dimension must be non-zero ({width}x{height})")]
    InvalidExtent { width: u32, height: u32 },
    #[error("coordinate ({x}, {y}) lies outside region [{rx}, {ry}, {rw}x{rh})")]
    OutOfBounds {
        x: i32,
        y: i32,
        rx: i32,
        ry: i32,
        rw: u32,
        rh: u32,
    },
    #[error("rectangle lies outside its enclosing source bounds")]
    CropOutOfBounds,
    #[error("invalid view region layout: {0}")]
    InvalidRegion(String),
    #[error("arithmetic overflow while projecting coordinates")]
    Overflow,
    #[error("layout revision counter exhausted")]
    RevisionExhausted,
    #[error("invalid semantic truncation state: {0}")]
    InvalidTruncation(String),
}

/// Continuous 2D point in floating-point pixel or model coordinates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Point2D {
    pub x: f64,
    pub y: f64,
}

impl Point2D {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }
}

/// Discrete 2D integer pixel coordinate (may be negative on multi-monitor virtual desktops).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IntPoint2D {
    pub x: i32,
    pub y: i32,
}

impl IntPoint2D {
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

/// Signed half-open integer rectangle `[x, x + width) × [y, y + height)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IntRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl IntRect {
    pub const fn new(x: i32, y: i32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Constructs a half-open rectangle from `[left, top, right, bottom]` coordinates.
    pub fn from_ltrb(ltrb: [i32; 4]) -> Option<Self> {
        let [left, top, right, bottom] = ltrb;
        if right <= left || bottom <= top {
            return None;
        }
        let width = u32::try_from(i64::from(right) - i64::from(left)).ok()?;
        let height = u32::try_from(i64::from(bottom) - i64::from(top)).ok()?;
        Some(Self {
            x: left,
            y: top,
            width,
            height,
        })
    }

    /// Converts to `[left, top, right, bottom]` clamped to `i32`.
    pub fn to_ltrb(self) -> Option<[i32; 4]> {
        let right = i32::try_from(self.right_i64()).ok()?;
        let bottom = i32::try_from(self.bottom_i64()).ok()?;
        Some([self.x, self.y, right, bottom])
    }

    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    pub fn right_i64(self) -> i64 {
        i64::from(self.x) + i64::from(self.width)
    }

    pub fn bottom_i64(self) -> i64 {
        i64::from(self.y) + i64::from(self.height)
    }

    pub fn area(self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    /// Returns `true` iff `(px, py)` falls inside the half-open box `[x, x + width) × [y, y + height)`.
    pub fn contains(self, px: i32, py: i32) -> bool {
        if self.is_empty() {
            return false;
        }
        let px64 = i64::from(px);
        let py64 = i64::from(py);
        px64 >= i64::from(self.x)
            && px64 < self.right_i64()
            && py64 >= i64::from(self.y)
            && py64 < self.bottom_i64()
    }

    /// Returns `true` iff non-empty `inner` lies completely within `self`.
    pub fn contains_rect(self, inner: Self) -> bool {
        if self.is_empty() || inner.is_empty() {
            return false;
        }
        i64::from(inner.x) >= i64::from(self.x)
            && i64::from(inner.y) >= i64::from(self.y)
            && inner.right_i64() <= self.right_i64()
            && inner.bottom_i64() <= self.bottom_i64()
    }

    /// Returns the half-open intersection of two rectangles, or `None` if disjoint.
    pub fn intersection(self, other: Self) -> Option<Self> {
        if self.is_empty() || other.is_empty() {
            return None;
        }
        let left = i64::from(self.x).max(i64::from(other.x));
        let top = i64::from(self.y).max(i64::from(other.y));
        let right = self.right_i64().min(other.right_i64());
        let bottom = self.bottom_i64().min(other.bottom_i64());
        if right <= left || bottom <= top {
            return None;
        }
        Some(Self {
            x: i32::try_from(left).ok()?,
            y: i32::try_from(top).ok()?,
            width: u32::try_from(right - left).ok()?,
            height: u32::try_from(bottom - top).ok()?,
        })
    }

    /// Integer center pixel inside the half-open rectangle.
    pub fn center(self) -> Option<IntPoint2D> {
        if self.is_empty() {
            return None;
        }
        let cx = i64::from(self.x) + i64::from(self.width - 1) / 2;
        let cy = i64::from(self.y) + i64::from(self.height - 1) / 2;
        Some(IntPoint2D {
            x: i32::try_from(cx).ok()?,
            y: i32::try_from(cy).ok()?,
        })
    }
}

/// Floating-point half-open rectangle `[x, x + width) × [y, y + height)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct RectF {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl RectF {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub fn is_valid(self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
            && self.width > 0.0
            && self.height > 0.0
    }

    pub fn contains_point(self, point: Point2D) -> bool {
        self.is_valid()
            && point.is_finite()
            && point.x >= self.x
            && point.x < self.x + self.width
            && point.y >= self.y
            && point.y < self.y + self.height
    }
}

/// Deterministic rounding policy for mapping continuous points to integer desktop pixels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoundingRule {
    #[default]
    NearestHalfAwayFromZero,
    Floor,
    Ceil,
}

/// Rounds a single finite coordinate according to `rule`.
pub fn round_coordinate(value: f64, rule: RoundingRule) -> Result<i32, AffineError> {
    if !value.is_finite() {
        return Err(AffineError::NonFinite);
    }
    let rounded = match rule {
        RoundingRule::NearestHalfAwayFromZero => value.round(),
        RoundingRule::Floor => value.floor(),
        RoundingRule::Ceil => value.ceil(),
    };
    if rounded < f64::from(i32::MIN) || rounded > f64::from(i32::MAX) {
        return Err(AffineError::Overflow);
    }
    Ok(rounded as i32)
}

/// Rounds a [`Point2D`] into an [`IntPoint2D`] according to `rule`.
pub fn round_point(point: Point2D, rule: RoundingRule) -> Result<IntPoint2D, AffineError> {
    Ok(IntPoint2D {
        x: round_coordinate(point.x, rule)?,
        y: round_coordinate(point.y, rule)?,
    })
}

/// 2D affine transformation matrix:
///
/// ```text
/// [ x' ]   [ a  c  tx ] [ x ]
/// [ y' ] = [ b  d  ty ] [ y ]
/// [ 1  ]   [ 0  0   1 ] [ 1 ]
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Affine2D {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub tx: f64,
    pub ty: f64,
}

impl Default for Affine2D {
    fn default() -> Self {
        Self::identity()
    }
}

impl Affine2D {
    pub const fn new(a: f64, b: f64, c: f64, d: f64, tx: f64, ty: f64) -> Self {
        Self { a, b, c, d, tx, ty }
    }

    pub const fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx: 0.0,
            ty: 0.0,
        }
    }

    pub const fn translation(tx: f64, ty: f64) -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx,
            ty,
        }
    }

    pub const fn scale(sx: f64, sy: f64) -> Self {
        Self {
            a: sx,
            b: 0.0,
            c: 0.0,
            d: sy,
            tx: 0.0,
            ty: 0.0,
        }
    }

    pub const fn scale_and_translate(sx: f64, sy: f64, tx: f64, ty: f64) -> Self {
        Self {
            a: sx,
            b: 0.0,
            c: 0.0,
            d: sy,
            tx,
            ty,
        }
    }

    /// Returns `true` when all six affine coefficients are finite.
    pub fn is_finite(&self) -> bool {
        self.a.is_finite()
            && self.b.is_finite()
            && self.c.is_finite()
            && self.d.is_finite()
            && self.tx.is_finite()
            && self.ty.is_finite()
    }

    /// Linear-part determinant `a * d - b * c`.
    pub fn determinant(&self) -> f64 {
        self.a * self.d - self.b * self.c
    }

    /// Applies this transform to `point`.
    pub fn apply(&self, point: Point2D) -> Point2D {
        Point2D {
            x: self.a * point.x + self.c * point.y + self.tx,
            y: self.b * point.x + self.d * point.y + self.ty,
        }
    }

    /// Composes `self` (outer) after `inner`, producing a single transform
    /// equivalent to `self.apply(inner.apply(point))`.
    pub fn compose(&self, inner: &Self) -> Self {
        Self {
            a: self.a * inner.a + self.c * inner.b,
            b: self.b * inner.a + self.d * inner.b,
            c: self.a * inner.c + self.c * inner.d,
            d: self.b * inner.c + self.d * inner.d,
            tx: self.a * inner.tx + self.c * inner.ty + self.tx,
            ty: self.b * inner.tx + self.d * inner.ty + self.ty,
        }
    }

    /// Inverts this transform, failing closed if any coefficient is non-finite or if
    /// `|det| <= 1e-12 * max(|a*d|, |b*c|, 1.0)`.
    pub fn try_invert(&self) -> Result<Self, AffineError> {
        if !self.is_finite() {
            return Err(AffineError::NonFinite);
        }
        let det = self.determinant();
        let scale = (self.a * self.d)
            .abs()
            .max((self.b * self.c).abs())
            .max(1.0);
        if !det.is_finite() || det.abs() <= SINGULARITY_EPSILON * scale {
            return Err(AffineError::Singular { determinant: det });
        }
        let inv = Self {
            a: self.d / det,
            b: -self.b / det,
            c: -self.c / det,
            d: self.a / det,
            tx: (self.c * self.ty - self.d * self.tx) / det,
            ty: (self.b * self.tx - self.a * self.ty) / det,
        };
        if !inv.is_finite() {
            return Err(AffineError::NonFinite);
        }
        Ok(inv)
    }
}

/// Half-open 9-point anchor selector for targeting points inside a bounding region.
///
/// Right/bottom anchors (`factor == 1.0`) resolve to `origin + max(0, extent - 1)` so
/// they always stay strictly inside the half-open pixel interval `[origin, origin + extent)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegionAnchor {
    #[default]
    Center,
    TopLeft,
    Top,
    TopRight,
    Left,
    Right,
    BottomLeft,
    Bottom,
    BottomRight,
}

impl RegionAnchor {
    /// All nine anchor positions in canonical row-major order.
    pub const ALL: &'static [Self] = &[
        Self::TopLeft,
        Self::Top,
        Self::TopRight,
        Self::Left,
        Self::Center,
        Self::Right,
        Self::BottomLeft,
        Self::Bottom,
        Self::BottomRight,
    ];

    /// Horizontal and vertical anchor weights in `{0.0, 0.5, 1.0}`.
    pub const fn factors(self) -> (f64, f64) {
        match self {
            Self::TopLeft => (0.0, 0.0),
            Self::Top => (0.5, 0.0),
            Self::TopRight => (1.0, 0.0),
            Self::Left => (0.0, 0.5),
            Self::Center => (0.5, 0.5),
            Self::Right => (1.0, 0.5),
            Self::BottomLeft => (0.0, 1.0),
            Self::Bottom => (0.5, 1.0),
            Self::BottomRight => (1.0, 1.0),
        }
    }

    /// Resolves this anchor inside a floating-point half-open region.
    pub fn resolve_rect_f(self, rect: RectF) -> Result<Point2D, AffineError> {
        if !rect.is_valid() {
            return Err(AffineError::NonFinite);
        }
        let (hx, hy) = self.factors();
        Ok(Point2D {
            x: half_open_anchor_f64(rect.x, rect.width, hx),
            y: half_open_anchor_f64(rect.y, rect.height, hy),
        })
    }

    /// Resolves this anchor to an exact integer pixel strictly inside `[x, x + w) × [y, y + h)`.
    pub fn resolve_int_rect(self, rect: IntRect) -> Result<IntPoint2D, AffineError> {
        if rect.is_empty() {
            return Err(AffineError::InvalidExtent {
                width: rect.width,
                height: rect.height,
            });
        }
        let axis = |origin: i32, extent: u32, pos: u8| -> Result<i32, AffineError> {
            let max_off = i64::from(extent - 1);
            let off = match pos {
                0 => 0,
                1 => max_off / 2,
                _ => max_off,
            };
            i32::try_from(i64::from(origin) + off).map_err(|_| AffineError::Overflow)
        };
        let (hx, hy) = match self {
            Self::TopLeft => (0, 0),
            Self::Top => (1, 0),
            Self::TopRight => (2, 0),
            Self::Left => (0, 1),
            Self::Center => (1, 1),
            Self::Right => (2, 1),
            Self::BottomLeft => (0, 2),
            Self::Bottom => (1, 2),
            Self::BottomRight => (2, 2),
        };
        Ok(IntPoint2D {
            x: axis(rect.x, rect.width, hx)?,
            y: axis(rect.y, rect.height, hy)?,
        })
    }
}

fn half_open_anchor_f64(origin: f64, extent: f64, factor: f64) -> f64 {
    if extent <= 1.0 {
        origin
    } else if factor == 1.0 {
        origin + (extent - 1.0).max(0.0)
    } else {
        origin + extent * factor
    }
}

/// Maps an integer pixel coordinate from `from` to `to` using exact integer center-of-pixel
/// arithmetic (no floating-point precision loss near exact half-pixel ties).
pub fn project_pixel(
    point: IntPoint2D,
    from: IntRect,
    to: IntRect,
) -> Result<IntPoint2D, AffineError> {
    if from.is_empty() {
        return Err(AffineError::InvalidExtent {
            width: from.width,
            height: from.height,
        });
    }
    if to.is_empty() {
        return Err(AffineError::InvalidExtent {
            width: to.width,
            height: to.height,
        });
    }
    if !from.contains(point.x, point.y) {
        return Err(AffineError::OutOfBounds {
            x: point.x,
            y: point.y,
            rx: from.x,
            ry: from.y,
            rw: from.width,
            rh: from.height,
        });
    }
    let map_axis = |coord: i32,
                    from_origin: i32,
                    from_extent: u32,
                    to_origin: i32,
                    to_extent: u32|
     -> Result<i32, AffineError> {
        let offset = (i64::from(coord) - i64::from(from_origin)) as u64;
        let span = u64::from((from_extent - 1).max(1));
        let scaled = (offset * u64::from(to_extent - 1) + span / 2) / span;
        i32::try_from(i64::from(to_origin) + scaled as i64).map_err(|_| AffineError::Overflow)
    };
    Ok(IntPoint2D {
        x: map_axis(point.x, from.x, from.width, to.x, to.width)?,
        y: map_axis(point.y, from.y, from.height, to.y, to.height)?,
    })
}

/// Computes the outward half-open pixel coverage of `roi` (inside `from`) when resampled onto `to`.
pub fn half_open_coverage(
    roi: IntRect,
    from: IntRect,
    to: IntRect,
) -> Result<IntRect, AffineError> {
    if from.is_empty() {
        return Err(AffineError::InvalidExtent {
            width: from.width,
            height: from.height,
        });
    }
    if to.is_empty() {
        return Err(AffineError::InvalidExtent {
            width: to.width,
            height: to.height,
        });
    }
    if !from.contains_rect(roi) {
        return Err(AffineError::CropOutOfBounds);
    }
    let axis = |roi_origin: i32,
                roi_extent: u32,
                from_origin: i32,
                from_extent: u32,
                to_origin: i32,
                to_extent: u32|
     -> Result<(i32, u32), AffineError> {
        let offset = (i64::from(roi_origin) - i64::from(from_origin)) as u64;
        let from_size = u64::from(from_extent);
        let to_size = u64::from(to_extent);
        let first = (offset * to_size) / from_size;
        let end = ((offset + u64::from(roi_extent)) * to_size).div_ceil(from_size);
        let mapped_origin = i32::try_from(i64::from(to_origin) + first as i64)
            .map_err(|_| AffineError::Overflow)?;
        let mapped_extent =
            u32::try_from(end.saturating_sub(first).max(1)).map_err(|_| AffineError::Overflow)?;
        Ok((mapped_origin, mapped_extent))
    };
    let (x, width) = axis(roi.x, roi.width, from.x, from.width, to.x, to.width)?;
    let (y, height) = axis(roi.y, roi.height, from.y, from.height, to.y, to.height)?;
    Ok(IntRect {
        x,
        y,
        width,
        height,
    })
}

fn raster_rect((width, height): (u32, u32)) -> IntRect {
    IntRect {
        x: 0,
        y: 0,
        width,
        height,
    }
}

/// One half-open composite tile inside a captured source raster (e.g. multi-monitor or
/// private-window composite), mapping cleanly back to its original native pixel dimensions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewRegion {
    pub id: String,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub source_width: u32,
    pub source_height: u32,
}

impl ViewRegion {
    /// Returns this tile's half-open rectangle within the composite source raster.
    pub fn rect(&self) -> Result<IntRect, AffineError> {
        let x = i32::try_from(self.x).map_err(|_| AffineError::Overflow)?;
        let y = i32::try_from(self.y).map_err(|_| AffineError::Overflow)?;
        if self.width == 0 || self.height == 0 {
            return Err(AffineError::InvalidExtent {
                width: self.width,
                height: self.height,
            });
        }
        Ok(IntRect {
            x,
            y,
            width: self.width,
            height: self.height,
        })
    }

    /// Validates that a slice of view regions is bounded, uniquely named, non-overlapping,
    /// and strictly contained inside `source_raster`.
    pub fn validate_layout(regions: &[Self], source_raster: (u32, u32)) -> Result<(), AffineError> {
        if source_raster.0 == 0 || source_raster.1 == 0 {
            return Err(AffineError::InvalidExtent {
                width: source_raster.0,
                height: source_raster.1,
            });
        }
        if regions.len() > MAX_VIEW_REGIONS {
            return Err(AffineError::InvalidRegion(format!(
                "too many view regions ({} > {MAX_VIEW_REGIONS})",
                regions.len()
            )));
        }
        let bounds = raster_rect(source_raster);
        for (idx, region) in regions.iter().enumerate() {
            if region.id.trim().is_empty() {
                return Err(AffineError::InvalidRegion("empty region id".into()));
            }
            if region.source_width == 0 || region.source_height == 0 {
                return Err(AffineError::InvalidExtent {
                    width: region.source_width,
                    height: region.source_height,
                });
            }
            let rect = region.rect()?;
            if !bounds.contains_rect(rect) {
                return Err(AffineError::InvalidRegion(format!(
                    "region '{}' lies outside source raster {}x{}",
                    region.id, source_raster.0, source_raster.1
                )));
            }
            for prior in &regions[..idx] {
                if prior.id == region.id {
                    return Err(AffineError::InvalidRegion(format!(
                        "duplicate region id '{}'",
                        region.id
                    )));
                }
                let prior_rect = prior.rect()?;
                if rect.intersection(prior_rect).is_some() {
                    return Err(AffineError::InvalidRegion(format!(
                        "regions '{}' and '{}' overlap",
                        prior.id, region.id
                    )));
                }
            }
        }
        Ok(())
    }

    /// Returns `true` when raster coordinate `(x, y)` lies inside this tile.
    pub fn contains(&self, x: i32, y: i32) -> bool {
        self.rect().is_ok_and(|r| r.contains(x, y))
    }

    /// Projects a pixel in composite source-raster coordinates into this tile's original
    /// native `(source_width, source_height)` pixel coordinates using integer center-of-pixel math.
    pub fn project(&self, raster_pixel: IntPoint2D) -> Result<IntPoint2D, AffineError> {
        let from = self.rect()?;
        let to = raster_rect((self.source_width, self.source_height));
        project_pixel(raster_pixel, from, to)
    }
}

/// Self-describing viewport mapping between a delivered (possibly cropped/resized) model image,
/// the retained full-resolution source raster, and signed virtual-desktop pixel coordinates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservationViewport {
    pub view_id: u64,
    pub observation_id: u64,
    /// Virtual desktop rectangle covered by `source_raster` (may have negative origin).
    pub source_bounds: IntRect,
    /// Retained native capture raster dimensions `(width, height)`.
    pub source_raster: (u32, u32),
    /// Half-open crop within `source_raster` that produced `delivered_raster`.
    pub crop: IntRect,
    /// Dimensions `(width, height)` of the image delivered to the model/OCR/client.
    pub delivered_raster: (u32, u32),
    pub topology_revision: u64,
    pub layout_revision: u64,
    #[serde(default)]
    pub regions: Vec<ViewRegion>,
}

impl ObservationViewport {
    /// Creates a new viewport for desktop region `desktop_roi` delivered at `delivered_raster`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        view_id: u64,
        observation_id: u64,
        source_bounds: IntRect,
        source_raster: (u32, u32),
        desktop_roi: IntRect,
        delivered_raster: (u32, u32),
        topology_revision: u64,
        layout_revision: u64,
        regions: Vec<ViewRegion>,
    ) -> Result<Self, AffineError> {
        let crop = half_open_coverage(desktop_roi, source_bounds, raster_rect(source_raster))?;
        let viewport = Self {
            view_id,
            observation_id,
            source_bounds,
            source_raster,
            crop,
            delivered_raster,
            topology_revision,
            layout_revision,
            regions,
        };
        viewport.validate()?;
        Ok(viewport)
    }

    /// Creates a full-frame viewport covering the entirety of `source_bounds`.
    pub fn full_frame(
        view_id: u64,
        observation_id: u64,
        source_bounds: IntRect,
        source_raster: (u32, u32),
        delivered_raster: (u32, u32),
    ) -> Result<Self, AffineError> {
        Self::new(
            view_id,
            observation_id,
            source_bounds,
            source_raster,
            source_bounds,
            delivered_raster,
            0,
            0,
            Vec::new(),
        )
    }

    /// Validates all raster extents, crop containment, and region layout invariants.
    pub fn validate(&self) -> Result<(), AffineError> {
        if self.source_bounds.is_empty() {
            return Err(AffineError::InvalidExtent {
                width: self.source_bounds.width,
                height: self.source_bounds.height,
            });
        }
        if self.source_raster.0 == 0 || self.source_raster.1 == 0 {
            return Err(AffineError::InvalidExtent {
                width: self.source_raster.0,
                height: self.source_raster.1,
            });
        }
        if self.delivered_raster.0 == 0 || self.delivered_raster.1 == 0 {
            return Err(AffineError::InvalidExtent {
                width: self.delivered_raster.0,
                height: self.delivered_raster.1,
            });
        }
        ViewRegion::validate_layout(&self.regions, self.source_raster)?;
        if !raster_rect(self.source_raster).contains_rect(self.crop) {
            return Err(AffineError::CropOutOfBounds);
        }
        Ok(())
    }

    /// Projects a pixel in `delivered_raster` coordinates into signed virtual-desktop pixels
    /// via exact integer center-of-pixel mapping (`delivered -> crop -> desktop`).
    pub fn project(&self, delivered_pixel: IntPoint2D) -> Result<IntPoint2D, AffineError> {
        self.validate()?;
        let source_pixel = project_pixel(
            delivered_pixel,
            raster_rect(self.delivered_raster),
            self.crop,
        )?;
        project_pixel(
            source_pixel,
            raster_rect(self.source_raster),
            self.source_bounds,
        )
    }

    /// Projects a signed virtual-desktop pixel back into `delivered_raster` coordinates.
    pub fn to_delivered_pixel(&self, desktop_pixel: IntPoint2D) -> Result<IntPoint2D, AffineError> {
        self.validate()?;
        let source_pixel = project_pixel(
            desktop_pixel,
            self.source_bounds,
            raster_rect(self.source_raster),
        )?;
        project_pixel(source_pixel, self.crop, raster_rect(self.delivered_raster))
    }

    /// Derives a nested crop viewport directly against the retained `source_raster` from an ROI
    /// expressed in `self.delivered_raster` pixels, avoiding cumulative multi-pass resampling drift.
    pub fn nested_crop(
        &self,
        next_view_id: u64,
        delivered_roi: IntRect,
        next_delivered_raster: (u32, u32),
    ) -> Result<Self, AffineError> {
        self.validate()?;
        if next_delivered_raster.0 == 0 || next_delivered_raster.1 == 0 {
            return Err(AffineError::InvalidExtent {
                width: next_delivered_raster.0,
                height: next_delivered_raster.1,
            });
        }
        let next_crop =
            half_open_coverage(delivered_roi, raster_rect(self.delivered_raster), self.crop)?;
        let nested = Self {
            view_id: next_view_id,
            crop: next_crop,
            delivered_raster: next_delivered_raster,
            ..self.clone()
        };
        nested.validate()?;
        Ok(nested)
    }

    /// Returns `true` when `desktop_roi` maps to the exact same `source_raster` crop as `self`.
    pub fn matches_crop(&self, desktop_roi: IntRect) -> bool {
        self.validate().is_ok()
            && half_open_coverage(
                desktop_roi,
                self.source_bounds,
                raster_rect(self.source_raster),
            )
            .is_ok_and(|c| c == self.crop)
    }

    /// Computes the next layout revision when composite regions or raster geometry change.
    pub fn next_layout_revision(
        &self,
        next_source_raster: (u32, u32),
        next_regions: &[ViewRegion],
    ) -> Result<u64, AffineError> {
        ViewRegion::validate_layout(next_regions, next_source_raster)?;
        let unchanged = self.source_raster == next_source_raster
            && self.regions.len() == next_regions.len()
            && self.regions.iter().all(|r| next_regions.contains(r));
        if unchanged {
            return Ok(self.layout_revision);
        }
        self.layout_revision
            .checked_add(1)
            .ok_or(AffineError::RevisionExhausted)
    }

    /// Builds the continuous [`Affine2D`] mapping delivered pixels directly into virtual-desktop
    /// pixels (`delivered -> crop -> desktop`), composed without intermediate rounding.
    pub fn delivered_to_desktop_affine(&self) -> Result<Affine2D, AffineError> {
        self.validate()?;
        let del_to_src = Affine2D::scale_and_translate(
            f64::from(self.crop.width) / f64::from(self.delivered_raster.0),
            f64::from(self.crop.height) / f64::from(self.delivered_raster.1),
            f64::from(self.crop.x),
            f64::from(self.crop.y),
        );
        let src_to_desktop = Affine2D::scale_and_translate(
            f64::from(self.source_bounds.width) / f64::from(self.source_raster.0),
            f64::from(self.source_bounds.height) / f64::from(self.source_raster.1),
            f64::from(self.source_bounds.x),
            f64::from(self.source_bounds.y),
        );
        Ok(src_to_desktop.compose(&del_to_src))
    }
}

/// Explicit 4-state semantic field preserving the distinction between an observed value,
/// a redacted secret/password field, an uncollected field, and an unsupported UIA property.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", content = "value", rename_all = "snake_case")]
pub enum FieldState<T> {
    Present(T),
    Redacted,
    #[default]
    NotCollected,
    NotSupported,
}

impl<T> FieldState<T> {
    pub const fn is_present(&self) -> bool {
        matches!(self, Self::Present(_))
    }

    pub const fn is_redacted(&self) -> bool {
        matches!(self, Self::Redacted)
    }

    pub const fn is_not_collected(&self) -> bool {
        matches!(self, Self::NotCollected)
    }

    pub const fn is_not_supported(&self) -> bool {
        matches!(self, Self::NotSupported)
    }

    pub fn as_ref(&self) -> FieldState<&T> {
        match self {
            Self::Present(v) => FieldState::Present(v),
            Self::Redacted => FieldState::Redacted,
            Self::NotCollected => FieldState::NotCollected,
            Self::NotSupported => FieldState::NotSupported,
        }
    }

    pub fn into_option(self) -> Option<T> {
        match self {
            Self::Present(v) => Some(v),
            Self::Redacted | Self::NotCollected | Self::NotSupported => None,
        }
    }

    pub fn as_option(&self) -> Option<&T> {
        match self {
            Self::Present(v) => Some(v),
            Self::Redacted | Self::NotCollected | Self::NotSupported => None,
        }
    }

    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> FieldState<U> {
        match self {
            Self::Present(v) => FieldState::Present(f(v)),
            Self::Redacted => FieldState::Redacted,
            Self::NotCollected => FieldState::NotCollected,
            Self::NotSupported => FieldState::NotSupported,
        }
    }

    /// Fail-closed redaction helper: replaces any present value with [`Self::Redacted`]
    /// whenever `protected` is `true`.
    pub fn redact_if(self, protected: bool) -> Self {
        if protected && matches!(self, Self::Present(_)) {
            Self::Redacted
        } else {
            self
        }
    }

    /// Constructs a [`FieldState`] from raw collection flags, always redacting protected fields.
    pub fn from_collection(value: Option<T>, protected: bool, supported: bool) -> Self {
        if !supported {
            return Self::NotSupported;
        }
        if protected {
            return Self::Redacted;
        }
        match value {
            Some(v) => Self::Present(v),
            None => Self::NotCollected,
        }
    }
}

/// Reason a semantic UIA tree walk stopped before exhausting every descendant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TruncationReason {
    NodeLimit,
    DepthLimit,
    Deadline,
    FieldLimit,
}

/// Explicit truncation metadata accompanying a semantic tree snapshot.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticTruncation {
    pub truncated: bool,
    pub reason: Option<TruncationReason>,
    #[serde(default)]
    pub frontier_indices: Vec<usize>,
}

impl SemanticTruncation {
    pub fn complete() -> Self {
        Self::default()
    }

    pub fn truncated(reason: TruncationReason, frontier_indices: Vec<usize>) -> Self {
        Self {
            truncated: true,
            reason: Some(reason),
            frontier_indices,
        }
    }

    /// Validates that `truncated == reason.is_some()` and non-truncated trees carry no frontier.
    pub fn validate(&self, node_count: usize) -> Result<(), AffineError> {
        if self.truncated != self.reason.is_some() {
            return Err(AffineError::InvalidTruncation(
                "truncated flag and reason must be set together".into(),
            ));
        }
        if !self.truncated && !self.frontier_indices.is_empty() {
            return Err(AffineError::InvalidTruncation(
                "non-truncated tree cannot carry frontier indices".into(),
            ));
        }
        for (i, &idx) in self.frontier_indices.iter().enumerate() {
            if idx >= node_count {
                return Err(AffineError::InvalidTruncation(format!(
                    "frontier index {idx} out of range for {node_count} nodes"
                )));
            }
            if self.frontier_indices[..i].contains(&idx) {
                return Err(AffineError::InvalidTruncation(format!(
                    "duplicate frontier index {idx}"
                )));
            }
        }
        Ok(())
    }
}

/// Isolated execution lane inside [`SemanticCapacitySlots`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticSlotKind {
    /// Full or incremental UIA tree traversal.
    Traversal,
    /// Fast point/focus/password entry checks (must never be starved by slow traversals).
    Entry,
    /// Direct UIA pattern invocation (`Invoke`, `RangeValue`, `Scroll`, `ExpandCollapse`).
    Action,
}

/// Three isolated concurrency slots separating UIA tree traversal, password/entry inspection,
/// and semantic action dispatch so a slow tree walk never blocks safety checks or invokes.
#[derive(Debug, Default)]
pub struct SemanticCapacitySlots {
    traversal: Mutex<()>,
    entry: Mutex<()>,
    action: Mutex<()>,
}

/// RAII lease returned by [`SemanticCapacitySlots::acquire`] or [`SemanticCapacitySlots::try_acquire`].
pub struct SemanticSlotGuard<'a> {
    kind: SemanticSlotKind,
    _guard: MutexGuard<'a, ()>,
}

impl SemanticSlotGuard<'_> {
    pub const fn kind(&self) -> SemanticSlotKind {
        self.kind
    }
}

impl SemanticCapacitySlots {
    pub const fn new() -> Self {
        Self {
            traversal: Mutex::new(()),
            entry: Mutex::new(()),
            action: Mutex::new(()),
        }
    }

    fn slot(&self, kind: SemanticSlotKind) -> &Mutex<()> {
        match kind {
            SemanticSlotKind::Traversal => &self.traversal,
            SemanticSlotKind::Entry => &self.entry,
            SemanticSlotKind::Action => &self.action,
        }
    }

    /// Blocks until the requested isolated slot is available.
    pub fn acquire(&self, kind: SemanticSlotKind) -> SemanticSlotGuard<'_> {
        let guard = self
            .slot(kind)
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        SemanticSlotGuard {
            kind,
            _guard: guard,
        }
    }

    /// Attempts to acquire the isolated slot without blocking.
    pub fn try_acquire(&self, kind: SemanticSlotKind) -> Option<SemanticSlotGuard<'_>> {
        self.slot(kind)
            .try_lock()
            .ok()
            .map(|guard| SemanticSlotGuard {
                kind,
                _guard: guard,
            })
    }

    /// Returns `true` when the given slot is currently held by another caller.
    pub fn is_busy(&self, kind: SemanticSlotKind) -> bool {
        self.slot(kind).try_lock().is_err()
    }
}

/// Generation-bound handle identifying a retained semantic observation ("look") inside a
/// specific worker slot, worker generation, provider generation, and resource epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LookHandle {
    pub look_id: u64,
    pub slot_id: u8,
    pub worker_generation: u64,
    pub provider_generation: u64,
    pub resource_epoch: u64,
}

impl LookHandle {
    pub const fn new(
        look_id: u64,
        slot_id: u8,
        worker_generation: u64,
        provider_generation: u64,
        resource_epoch: u64,
    ) -> Self {
        Self {
            look_id,
            slot_id,
            worker_generation,
            provider_generation,
            resource_epoch,
        }
    }

    /// Returns `true` iff this handle belongs to the live worker slot and generations.
    pub const fn matches_owner(
        self,
        slot_id: u8,
        worker_generation: u64,
        provider_generation: u64,
    ) -> bool {
        self.slot_id == slot_id
            && self.worker_generation == worker_generation
            && self.provider_generation == provider_generation
    }
}

/// One retained look record stored in [`LookTable`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LookRecord<T> {
    pub handle: LookHandle,
    pub payload: T,
}

/// Bounded generation-checked table of retained native semantic looks.
///
/// Evicts the oldest entry when capacity is exceeded and automatically rejects stale
/// handles whose slot, worker generation, or provider generation no longer match.
#[derive(Debug, Clone)]
pub struct LookTable<T> {
    capacity: usize,
    slot_id: u8,
    worker_generation: u64,
    provider_generation: u64,
    next_look_id: u64,
    entries: VecDeque<LookRecord<T>>,
}

impl<T> LookTable<T> {
    /// Creates a new look table bound to `(slot_id, worker_generation, provider_generation)`.
    pub fn new(
        capacity: usize,
        slot_id: u8,
        worker_generation: u64,
        provider_generation: u64,
    ) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            slot_id,
            worker_generation,
            provider_generation,
            next_look_id: 1,
            entries: VecDeque::with_capacity(cap),
        }
    }

    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub const fn worker_generation(&self) -> u64 {
        self.worker_generation
    }

    pub const fn provider_generation(&self) -> u64 {
        self.provider_generation
    }

    /// Inserts a new retained look at `resource_epoch` and mints its [`LookHandle`].
    /// Evicts the oldest look if the table is at capacity.
    pub fn insert(&mut self, resource_epoch: u64, payload: T) -> LookHandle {
        let look_id = self.next_look_id;
        self.next_look_id = self.next_look_id.saturating_add(1);
        let handle = LookHandle::new(
            look_id,
            self.slot_id,
            self.worker_generation,
            self.provider_generation,
            resource_epoch,
        );
        if self.entries.len() == self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(LookRecord { handle, payload });
        handle
    }

    /// Resolves `handle` strictly when slot, worker generation, provider generation, and
    /// `look_id` all match. Returns `None` for any stale or evicted handle.
    pub fn get(&self, handle: LookHandle) -> Option<&T> {
        if !handle.matches_owner(
            self.slot_id,
            self.worker_generation,
            self.provider_generation,
        ) {
            return None;
        }
        self.entries
            .iter()
            .find(|entry| entry.handle == handle)
            .map(|entry| &entry.payload)
    }

    /// Mutably resolves `handle` under the same strict generation guard.
    pub fn get_mut(&mut self, handle: LookHandle) -> Option<&mut T> {
        if !handle.matches_owner(
            self.slot_id,
            self.worker_generation,
            self.provider_generation,
        ) {
            return None;
        }
        self.entries
            .iter_mut()
            .find(|entry| entry.handle == handle)
            .map(|entry| &mut entry.payload)
    }

    /// Explicitly releases a retained look by handle, returning `true` if removed.
    pub fn release(&mut self, handle: LookHandle) -> bool {
        if !handle.matches_owner(
            self.slot_id,
            self.worker_generation,
            self.provider_generation,
        ) {
            return false;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.handle == handle) {
            self.entries.remove(pos);
            true
        } else {
            false
        }
    }

    /// Advances the worker generation (e.g. after a worker restart) and drops all prior looks.
    pub fn advance_worker_generation(&mut self) -> u64 {
        self.worker_generation = self.worker_generation.saturating_add(1);
        self.entries.clear();
        self.worker_generation
    }

    /// Advances the provider generation and drops all prior looks.
    pub fn advance_provider_generation(&mut self) -> u64 {
        self.provider_generation = self.provider_generation.saturating_add(1);
        self.entries.clear();
        self.provider_generation
    }

    /// Drops all retained looks without changing generations.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_apply_compose_and_invert_round_trip() {
        let scale = Affine2D::scale_and_translate(1.5, 2.0, -1920.0, 120.0);
        let shear = Affine2D::new(1.0, 0.25, -0.5, 1.0, 14.0, -9.0);
        let combined = scale.compose(&shear);
        let p = Point2D::new(320.5, 180.25);

        let via_steps = scale.apply(shear.apply(p));
        let via_composed = combined.apply(p);
        assert!((via_steps.x - via_composed.x).abs() < 1e-9);
        assert!((via_steps.y - via_composed.y).abs() < 1e-9);

        let inv = combined.try_invert().expect("invertible");
        let back = inv.apply(via_composed);
        assert!((back.x - p.x).abs() < 1e-9);
        assert!((back.y - p.y).abs() < 1e-9);
    }

    #[test]
    fn affine_try_invert_rejects_singular_near_singular_and_non_finite() {
        let singular = Affine2D::new(2.0, 4.0, 1.0, 2.0, 0.0, 0.0);
        assert!(matches!(
            singular.try_invert(),
            Err(AffineError::Singular { .. })
        ));

        let near_singular = Affine2D::new(1.0, 0.0, 0.0, 5e-13, 10.0, 20.0);
        assert!(matches!(
            near_singular.try_invert(),
            Err(AffineError::Singular { .. })
        ));

        let scaled_near_singular = Affine2D::new(1e6, 0.0, 1e6, 1e-7, 0.0, 0.0);
        // det = 1e-1, scale = max(1e-1, 0, 1) = 1.0 -> invertible; now make det <= 1e-12 * scale
        assert!(scaled_near_singular.try_invert().is_ok());
        let scaled_bad = Affine2D::new(1e6, 1e6, 1e6, 1e6 + 1e-13, 0.0, 0.0);
        assert!(matches!(
            scaled_bad.try_invert(),
            Err(AffineError::Singular { .. })
        ));

        let nan_mat = Affine2D::new(f64::NAN, 0.0, 0.0, 1.0, 0.0, 0.0);
        assert_eq!(nan_mat.try_invert(), Err(AffineError::NonFinite));
    }

    #[test]
    fn exact_half_pixel_projection_and_mixed_dpi_nested_crop() {
        // Exact tie case: (15 / 22) * 11 in IEEE f64 can dip below 7.5; integer math rounds up cleanly.
        let from = IntRect::new(-40, 13, 23, 23);
        let to = IntRect::new(4, -12, 12, 12);
        assert_eq!(
            project_pixel(IntPoint2D::new(-25, 28), from, to).unwrap(),
            IntPoint2D::new(12, -4)
        );

        let desktop = IntRect::new(-1920, -240, 2880, 1600);
        let outer = ObservationViewport::new(
            1,
            42,
            desktop,
            (1440, 800),
            IntRect::new(-1809, -193, 1200, 824),
            (301, 207),
            7,
            3,
            vec![],
        )
        .unwrap();
        assert_eq!(outer.crop, IntRect::new(55, 23, 601, 413));

        let inner = outer
            .nested_crop(2, IntRect::new(13, 7, 197, 135), (158, 109))
            .unwrap();
        assert_eq!(inner.crop, IntRect::new(80, 36, 395, 271));
        assert_eq!(inner.observation_id, 42);
        assert_eq!(inner.topology_revision, 7);
        assert_eq!(inner.layout_revision, 3);

        for (view, expected_desktop) in [
            (IntPoint2D::new(0, 0), IntPoint2D::new(-1760, -168)),
            (IntPoint2D::new(157, 108), IntPoint2D::new(-972, 372)),
        ] {
            assert_eq!(inner.project(view).unwrap(), expected_desktop);
            assert_eq!(inner.to_delivered_pixel(expected_desktop).unwrap(), view);
        }
        assert!(inner.project(IntPoint2D::new(158, 0)).is_err());
        assert!(
            outer
                .nested_crop(3, IntRect::new(-1, 0, 1, 1), (1, 1))
                .is_err()
        );
    }

    #[test]
    fn view_region_validation_and_source_projection() {
        let left = ViewRegion {
            id: "mon0".into(),
            x: 0,
            y: 0,
            width: 640,
            height: 360,
            source_width: 1920,
            source_height: 1080,
        };
        let right = ViewRegion {
            id: "mon1".into(),
            x: 640,
            y: 0,
            width: 640,
            height: 360,
            source_width: 2560,
            source_height: 1440,
        };
        ViewRegion::validate_layout(&[left.clone(), right.clone()], (1280, 360)).unwrap();

        assert_eq!(
            right.project(IntPoint2D::new(640, 0)).unwrap(),
            IntPoint2D::new(0, 0)
        );
        assert_eq!(
            right.project(IntPoint2D::new(1279, 359)).unwrap(),
            IntPoint2D::new(2559, 1439)
        );

        let overlapping = ViewRegion {
            id: "overlap".into(),
            x: 600,
            y: 0,
            width: 100,
            height: 100,
            source_width: 100,
            source_height: 100,
        };
        assert!(ViewRegion::validate_layout(&[left, overlapping], (1280, 360)).is_err());
    }

    #[test]
    fn half_open_nine_point_region_anchor_stays_strictly_inside() {
        let rect = IntRect::new(100, 200, 10, 20);
        for &anchor in RegionAnchor::ALL {
            let p = anchor.resolve_int_rect(rect).unwrap();
            assert!(
                rect.contains(p.x, p.y),
                "anchor {anchor:?} resolved outside rect: {p:?}"
            );
        }
        assert_eq!(
            RegionAnchor::TopLeft.resolve_int_rect(rect).unwrap(),
            IntPoint2D::new(100, 200)
        );
        assert_eq!(
            RegionAnchor::BottomRight.resolve_int_rect(rect).unwrap(),
            IntPoint2D::new(109, 219)
        );

        let unit = RectF::new(10.0, 20.0, 1.0, 1.0);
        for &anchor in RegionAnchor::ALL {
            let p = anchor.resolve_rect_f(unit).unwrap();
            assert!(unit.contains_point(p), "unit rect anchor {anchor:?}: {p:?}");
        }
        let wide = RectF::new(10.0, 20.0, 100.0, 50.0);
        let br = RegionAnchor::BottomRight.resolve_rect_f(wide).unwrap();
        assert_eq!(br, Point2D::new(109.0, 69.0));
        assert!(wide.contains_point(br));
    }

    #[test]
    fn field_state_redaction_and_capacity_slots_isolation() {
        let secret = FieldState::from_collection(Some("hunter2".to_string()), true, true);
        assert_eq!(secret, FieldState::Redacted);
        assert!(secret.is_redacted());
        assert_eq!(secret.into_option(), None);

        let missing = FieldState::<String>::from_collection(None, false, true);
        assert_eq!(missing, FieldState::NotCollected);

        let unsupported = FieldState::<String>::from_collection(Some("x".into()), false, false);
        assert_eq!(unsupported, FieldState::NotSupported);

        let present = FieldState::Present("Submit".to_string()).redact_if(false);
        assert_eq!(present.as_option().map(String::as_str), Some("Submit"));
        assert_eq!(present.redact_if(true), FieldState::Redacted);

        // Holding Traversal slot MUST NOT block Entry or Action slots.
        let slots = SemanticCapacitySlots::new();
        let trav = slots.try_acquire(SemanticSlotKind::Traversal).unwrap();
        assert!(slots.is_busy(SemanticSlotKind::Traversal));
        assert!(slots.try_acquire(SemanticSlotKind::Traversal).is_none());

        let entry = slots
            .try_acquire(SemanticSlotKind::Entry)
            .expect("Entry must remain independent of Traversal");
        let action = slots
            .try_acquire(SemanticSlotKind::Action)
            .expect("Action must remain independent of Traversal and Entry");
        assert_eq!(trav.kind(), SemanticSlotKind::Traversal);
        assert_eq!(entry.kind(), SemanticSlotKind::Entry);
        assert_eq!(action.kind(), SemanticSlotKind::Action);
        drop(trav);
        assert!(!slots.is_busy(SemanticSlotKind::Traversal));
    }

    #[test]
    fn look_table_enforces_capacity_and_generation_fencing() {
        let mut table = LookTable::new(2, 0, 1, 10);
        let h1 = table.insert(100, "look-1");
        let h2 = table.insert(101, "look-2");
        assert_eq!(table.get(h1), Some(&"look-1"));
        assert_eq!(table.get(h2), Some(&"look-2"));

        // Inserting a 3rd look evicts h1.
        let h3 = table.insert(102, "look-3");
        assert_eq!(table.len(), 2);
        assert_eq!(table.get(h1), None);
        assert_eq!(table.get(h2), Some(&"look-2"));
        assert_eq!(table.get(h3), Some(&"look-3"));

        // Explicit release removes only the matching handle.
        assert!(table.release(h2));
        assert!(!table.release(h2));
        assert_eq!(table.get(h2), None);
        assert_eq!(table.get(h3), Some(&"look-3"));

        // Advancing worker generation invalidates all previously minted handles.
        let gen2 = table.advance_worker_generation();
        assert_eq!(gen2, 2);
        assert!(table.is_empty());
        assert_eq!(table.get(h3), None);
        let h4 = table.insert(103, "look-4");
        assert_eq!(h4.worker_generation, 2);
        assert_eq!(table.get(h4), Some(&"look-4"));
    }

    #[test]
    fn semantic_truncation_validation_catches_inconsistent_state() {
        assert!(SemanticTruncation::complete().validate(5).is_ok());
        assert!(
            SemanticTruncation::truncated(TruncationReason::NodeLimit, vec![2, 4])
                .validate(5)
                .is_ok()
        );
        let bad = SemanticTruncation {
            truncated: false,
            reason: None,
            frontier_indices: vec![0],
        };
        assert!(bad.validate(5).is_err());

        let dup = SemanticTruncation::truncated(TruncationReason::DepthLimit, vec![1, 1]);
        assert!(dup.validate(5).is_err());

        let oob = SemanticTruncation::truncated(TruncationReason::Deadline, vec![5]);
        assert!(oob.validate(5).is_err());
    }
}
