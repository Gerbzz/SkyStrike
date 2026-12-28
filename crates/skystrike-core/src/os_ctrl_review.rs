//! Visual target-drift verification, movement tracking, preview cropping, and
//! human-in-the-loop review approval state machine.
//!
//! Clean-room Rust port of OpenSky's `app/controls/review.js`:
//! - Patch geometry (`place_of`, `around`, `inside`, `region`) in normalized
//!   `0..=1000` screen-thousandth coordinates.
//! - Visual stability and delta predicates (`patch_matches`, `left_text`,
//!   `small_change`) with L1 RGB thresholds (`|dR| + |dG| + |dB| > 84`).
//! - Multi-frame liveliness detector (`MovementTracker` / `MovementModel`) that
//!   separates static surroundings from animated controls or video regions.
//! - Approval preview cropping (`picture_of`) for click targets and `copy_region`.
//! - Deterministic review-panel layout and approval state machine
//!   (`ReviewCoordinator`, `initial_panel_bounds`, `painted_panel_bounds`)
//!   enforcing scroll-to-end reading, 400 ms settle protection, 1000 ms shortcut
//!   repeat gating, 24 s timeout, and voice-approval restrictions.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Margin in pixels added around a text/control `area` so focus rings and
/// warning borders are captured in the comparison patch.
pub const EDGE: u32 = 4;

/// Default click comparison patch dimensions (`240×108`, matching OpenSky `clickPatch`).
pub const CLICK_PATCH: Size = Size {
    width: 240,
    height: 108,
};

/// Minimum changed-pixel tolerance for small text boxes and lively-frame checks.
pub const FEW_PIXELS: usize = 78;

/// Exclusion patch around a recent click (`360×108`) covering a button and its hover glow.
pub const BESIDE_PATCH: Size = Size {
    width: 360,
    height: 108,
};

/// Hard upper bound on changed pixels allowed by [`patch_matches`].
pub const MAX_PATCH_DIFF: usize = 320;

/// Fraction of patch pixels allowed to differ before [`patch_matches`] rejects.
pub const PATCH_DIFF_FRACTION: f64 = 0.003;

/// L1 RGB channel delta threshold (`|dC0| + |dC1| + |dC2| > 84`) for a pixel to count as changed.
pub const PIXEL_DIFF_THRESHOLD: u32 = 84;

/// Minimum L1 RGB delta (`> 8`) for a pixel to count as moving in [`MovementTracker`].
pub const MOVEMENT_GAP_THRESHOLD: u32 = 8;

/// Fallback spot size (`32×16`) around the pointer when no accessibility box is known.
pub const SMALL_SPOT: Size = Size {
    width: 32,
    height: 16,
};

/// Spatial block side length (`8×8` px) used to track moving regions in [`MovementTracker`].
pub const MOVEMENT_BLOCK: u32 = 8;

/// Number of lively rounds required before [`MovementTracker`] produces a [`MovementModel`].
pub const MOVEMENT_REQUIRED_LIVELY_ROUNDS: usize = 3;

/// Global accelerator registered while a review panel is visible.
pub const REVIEW_SHORTCUT: &str = "CommandOrControl+Shift+Enter";

/// Fixed review panel width in logical pixels.
pub const REVIEW_PANEL_WIDTH: u32 = 352;

/// Default initial review panel height in logical pixels.
pub const REVIEW_DEFAULT_HEIGHT: u32 = 200;

/// Minimum painted review panel height in logical pixels.
pub const REVIEW_MIN_HEIGHT: u32 = 120;

/// Vertical work-area margin reserved when clamping painted panel height.
pub const REVIEW_VERTICAL_MARGIN: u32 = 24;

/// Maximum time in milliseconds a review prompt remains open before timing out.
pub const REVIEW_TIMEOUT_MS: u64 = 24_000;

/// Minimum delay in milliseconds after paint before an Allow click is accepted.
pub const REVIEW_SETTLE_MS: u64 = 400;

/// Cooldown in milliseconds preventing held-down shortcut repeats from auto-allowing.
pub const SHORTCUT_REPEAT_MS: u64 = 1_000;

/// Maximum preview width for landscape `copy_region` thumbnails.
pub const COPY_REGION_MAX_WIDTH: u32 = 320;

/// Maximum preview height for portrait `copy_region` thumbnails.
pub const COPY_REGION_MAX_HEIGHT: u32 = 180;

/// Errors raised when inspecting screen frames for review verification.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ReviewError {
    /// The supplied frame has zero width or zero height.
    #[error("Cannot check the current screen.")]
    EmptyFrame,
    /// The raw 4-byte-per-pixel buffer does not match `width * height * 4`.
    #[error("invalid bitmap length: expected {expected} bytes, got {actual}")]
    InvalidBitmapLength { expected: usize, actual: usize },
}

/// Integer pixel dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Size {
    pub width: u32,
    pub height: u32,
}

impl Size {
    /// Creates a new [`Size`].
    #[must_use]
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    /// Returns `true` if either dimension is zero.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Returns the total pixel count (`width * height`).
    #[must_use]
    pub const fn pixel_count(self) -> usize {
        (self.width as usize).saturating_mul(self.height as usize)
    }
}

/// Integer pixel rectangle inside a captured frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PixelRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl PixelRect {
    /// Returns the dimensions of this rectangle.
    #[must_use]
    pub const fn size(self) -> Size {
        Size {
            width: self.width,
            height: self.height,
        }
    }

    /// Returns `true` if the rectangle has zero width or zero height.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Returns `true` if `(px, py)` lies within `[x, x + width) × [y, y + height)`.
    #[must_use]
    pub const fn contains(self, px: u32, py: u32) -> bool {
        px >= self.x
            && py >= self.y
            && px < self.x.saturating_add(self.width)
            && py < self.y.saturating_add(self.height)
    }
}

/// Floating-point pixel rectangle (used for trimmed inner control bounds).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FloatRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl FloatRect {
    /// Returns `true` if the integer pixel coordinate `(px, py)` falls inside `[x, x + width) × [y, y + height)`.
    #[must_use]
    pub fn contains_pixel(self, px: u32, py: u32) -> bool {
        let fx = px as f64;
        let fy = py as f64;
        fx >= self.x && fx < self.x + self.width && fy >= self.y && fy < self.y + self.height
    }
}

impl From<PixelRect> for FloatRect {
    fn from(rect: PixelRect) -> Self {
        Self {
            x: rect.x as f64,
            y: rect.y as f64,
            width: rect.width as f64,
            height: rect.height as f64,
        }
    }
}

/// Screen point in normalized thousandths (`0..=1000`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalizedPoint {
    pub x: f64,
    pub y: f64,
}

/// Screen rectangle in normalized thousandths (`0..=1000`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalizedArea {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

/// Normalized size (`w`, `h`) of an accessibility item in thousandths of the screen.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ItemSize {
    pub w: f64,
    pub h: f64,
}

/// Proposed action step inspected by visual verification and review preview logic.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReviewStep {
    pub action: String,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl ReviewStep {
    /// Constructs a click-family step (`"click"`, `"double_click"`, `"right_click"`, etc.).
    #[must_use]
    pub fn click(action: impl Into<String>, x: f64, y: f64) -> Self {
        Self {
            action: action.into(),
            x,
            y,
            w: 0.0,
            h: 0.0,
        }
    }

    /// Constructs a `"type"` step.
    #[must_use]
    pub fn type_step() -> Self {
        Self {
            action: "type".to_string(),
            x: 0.0,
            y: 0.0,
            w: 0.0,
            h: 0.0,
        }
    }

    /// Constructs a `"wait"` step.
    #[must_use]
    pub fn wait_step() -> Self {
        Self {
            action: "wait".to_string(),
            x: 0.0,
            y: 0.0,
            w: 0.0,
            h: 0.0,
        }
    }

    /// Constructs a `"copy_region"` step with normalized bounds.
    #[must_use]
    pub fn copy_region(x: f64, y: f64, w: f64, h: f64) -> Self {
        Self {
            action: "copy_region".to_string(),
            x,
            y,
            w,
            h,
        }
    }

    /// Returns `true` if the action name contains `"click"`.
    #[must_use]
    pub fn is_click(&self) -> bool {
        self.action.contains("click")
    }
}

/// Borrowed 4-byte-per-pixel bitmap view (BGRA or RGBA; L1 RGB comparison is channel-order invariant
/// across the first three bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameBitmap<'a> {
    pub width: u32,
    pub height: u32,
    pub pixels: &'a [u8],
}

impl<'a> FrameBitmap<'a> {
    /// Creates a borrowed bitmap view.
    #[must_use]
    pub const fn new(width: u32, height: u32, pixels: &'a [u8]) -> Self {
        Self {
            width,
            height,
            pixels,
        }
    }

    /// Returns the frame dimensions.
    #[must_use]
    pub const fn size(self) -> Size {
        Size {
            width: self.width,
            height: self.height,
        }
    }

    /// Returns `true` if width or height is zero or the pixel buffer is empty.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0 || self.pixels.is_empty()
    }

    /// Validates that dimensions are non-zero and `pixels.len() == width * height * 4`.
    pub fn validate(self) -> Result<(), ReviewError> {
        if self.width == 0 || self.height == 0 {
            return Err(ReviewError::EmptyFrame);
        }
        let expected = (self.width as usize)
            .saturating_mul(self.height as usize)
            .saturating_mul(4);
        if self.pixels.len() != expected {
            return Err(ReviewError::InvalidBitmapLength {
                expected,
                actual: self.pixels.len(),
            });
        }
        Ok(())
    }

    /// Extracts an owned cropped bitmap for `rect` (clamped to the frame bounds).
    #[must_use]
    pub fn crop(self, rect: PixelRect) -> OwnedFrameBitmap {
        if self.validate().is_err()
            || rect.is_empty()
            || rect.x >= self.width
            || rect.y >= self.height
        {
            return OwnedFrameBitmap {
                width: 0,
                height: 0,
                pixels: Vec::new(),
            };
        }
        let w = rect.width.min(self.width - rect.x);
        let h = rect.height.min(self.height - rect.y);
        let row_bytes = (w as usize) * 4;
        let stride = (self.width as usize) * 4;
        let mut out = Vec::with_capacity(row_bytes * (h as usize));
        for row in 0..h as usize {
            let start = (rect.y as usize + row) * stride + (rect.x as usize) * 4;
            out.extend_from_slice(&self.pixels[start..start + row_bytes]);
        }
        OwnedFrameBitmap {
            width: w,
            height: h,
            pixels: out,
        }
    }
}

/// Owned 4-byte-per-pixel bitmap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedFrameBitmap {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl OwnedFrameBitmap {
    /// Returns a borrowed [`FrameBitmap`] view of this owned bitmap.
    #[must_use]
    pub fn as_view(&self) -> FrameBitmap<'_> {
        FrameBitmap {
            width: self.width,
            height: self.height,
            pixels: &self.pixels,
        }
    }

    /// Returns the dimensions of this bitmap.
    #[must_use]
    pub const fn size(&self) -> Size {
        Size {
            width: self.width,
            height: self.height,
        }
    }
}

/// Marker coordinates overlaid on a click preview thumbnail.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReviewMarker {
    pub x: i32,
    pub y: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub w: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub h: Option<f64>,
}

/// Cropped preview payload returned by [`picture_of`].
#[derive(Debug, Clone, PartialEq)]
pub struct ReviewPicture {
    /// Cropped bitmap (resized for `copy_region` previews).
    pub bitmap: OwnedFrameBitmap,
    /// Click target marker relative to the cropped patch, when applicable.
    pub marker: Option<ReviewMarker>,
}

/// Rounds a floating-point number toward `+∞` on exact `.5` ties, matching JS `Math.round`.
#[inline]
fn js_round(value: f64) -> i64 {
    (value + 0.5).floor() as i64
}

/// Computes the L1 RGB distance (`|d0| + |d1| + |d2|`) between two pixels at byte offsets.
#[inline]
#[must_use]
pub fn pixel_apart(a: &[u8], a_offset: usize, b: &[u8], b_offset: usize) -> u32 {
    a[a_offset].abs_diff(b[b_offset]) as u32
        + a[a_offset + 1].abs_diff(b[b_offset + 1]) as u32
        + a[a_offset + 2].abs_diff(b[b_offset + 2]) as u32
}

/// Returns `true` if two pixels differ by more than [`PIXEL_DIFF_THRESHOLD`] (`84`).
#[inline]
#[must_use]
pub fn pixel_differs(a: &[u8], a_offset: usize, b: &[u8], b_offset: usize) -> bool {
    pixel_apart(a, a_offset, b, b_offset) > PIXEL_DIFF_THRESHOLD
}

/// Computes a patch of size `patch` centered on `point` (normalized `0..=1000`),
/// clamped to stay inside `size`.
#[must_use]
pub fn around(size: Size, point: NormalizedPoint, patch: Size) -> PixelRect {
    let w = patch.width.min(size.width);
    let h = patch.height.min(size.height);
    let at = |middle: f64, length: u32, most: u32| -> u32 {
        let max_origin = most.saturating_sub(length) as i64;
        js_round(middle - (length as f64) / 2.0).clamp(0, max_origin) as u32
    };
    PixelRect {
        x: at((point.x * size.width as f64) / 1000.0, w, size.width),
        y: at((point.y * size.height as f64) / 1000.0, h, size.height),
        width: w,
        height: h,
    }
}

/// Determines the pixel patch to compare for `step` and optional `area`.
///
/// When `area` is present, expands it by [`EDGE`] pixels on all sides (clamped to `size`).
/// Otherwise, for click actions, returns a [`CLICK_PATCH`] centered on `(step.x, step.y)`.
/// Returns `None` for non-click actions without an explicit `area`.
#[must_use]
pub fn place_of(size: Size, step: &ReviewStep, area: Option<NormalizedArea>) -> Option<PixelRect> {
    if let Some(area) = area {
        let left = (((area.x * size.width as f64) / 1000.0).floor() as i64 - EDGE as i64)
            .clamp(0, size.width as i64) as u32;
        let top = (((area.y * size.height as f64) / 1000.0).floor() as i64 - EDGE as i64)
            .clamp(0, size.height as i64) as u32;
        let right = ((((area.x + area.w) * size.width as f64) / 1000.0).ceil() as i64 + EDGE as i64)
            .clamp(left as i64, size.width as i64) as u32;
        let bottom = ((((area.y + area.h) * size.height as f64) / 1000.0).ceil() as i64
            + EDGE as i64)
            .clamp(top as i64, size.height as i64) as u32;
        return Some(PixelRect {
            x: left,
            y: top,
            width: right - left,
            height: bottom - top,
        });
    }
    if step.is_click() {
        Some(around(
            size,
            NormalizedPoint {
                x: step.x,
                y: step.y,
            },
            CLICK_PATCH,
        ))
    } else {
        None
    }
}

/// Trims 15% of the shorter side off a normalized control box so rounded corners
/// and edges (where the page behind may show through) are excluded.
#[must_use]
pub fn inside(size: Size, box_area: NormalizedArea) -> FloatRect {
    let width = (box_area.w * size.width as f64) / 1000.0;
    let height = (box_area.h * size.height as f64) / 1000.0;
    let trim = width.min(height) * 0.15;
    FloatRect {
        x: (box_area.x * size.width as f64) / 1000.0 + trim,
        y: (box_area.y * size.height as f64) / 1000.0 + trim,
        width: width - 2.0 * trim,
        height: height - 2.0 * trim,
    }
}

/// Crops `frame` to the comparison region for `step` and `area`, optionally
/// computing a relative [`ReviewMarker`] for the step pointer.
pub fn region(
    frame: FrameBitmap<'_>,
    step: &ReviewStep,
    area: Option<NormalizedArea>,
) -> Result<(OwnedFrameBitmap, Option<ReviewMarker>), ReviewError> {
    frame.validate()?;
    let size = frame.size();
    let Some(place) = place_of(size, step, area) else {
        return Ok((
            OwnedFrameBitmap {
                width: frame.width,
                height: frame.height,
                pixels: frame.pixels.to_vec(),
            },
            None,
        ));
    };
    let mx =
        js_round((step.x * size.width as f64) / 1000.0).min(size.width as i64 - 1) - place.x as i64;
    let my = js_round((step.y * size.height as f64) / 1000.0).min(size.height as i64 - 1)
        - place.y as i64;
    let marker = ReviewMarker {
        x: mx as i32,
        y: my as i32,
        w: None,
        h: None,
    };
    Ok((frame.crop(place), Some(marker)))
}

/// Checks whether the comparison patch between `old` and `current` still matches,
/// tolerating small JPEG fluctuations and a blinking caret.
///
/// When `except` is provided, pixels inside a [`BESIDE_PATCH`] around `except`
/// (in coordinates of the compared region) are ignored.
#[must_use]
pub fn patch_matches(
    old: Option<FrameBitmap<'_>>,
    current: Option<FrameBitmap<'_>>,
    step: &ReviewStep,
    area: Option<NormalizedArea>,
    except: Option<NormalizedPoint>,
) -> bool {
    let (Some(old), Some(current)) = (old, current) else {
        return false;
    };
    if old.validate().is_err() || current.validate().is_err() {
        return false;
    }
    if old.width == current.width && old.height == current.height && old.pixels == current.pixels {
        return true;
    }

    let rect_a = place_of(old.size(), step, area).unwrap_or(PixelRect {
        x: 0,
        y: 0,
        width: old.width,
        height: old.height,
    });
    let rect_b = place_of(current.size(), step, area).unwrap_or(PixelRect {
        x: 0,
        y: 0,
        width: current.width,
        height: current.height,
    });

    if rect_a.is_empty() || rect_a.width != rect_b.width || rect_a.height != rect_b.height {
        return false;
    }

    let cropped_size = rect_a.size();
    let pixel_count = cropped_size.pixel_count();
    let min_floor = if area.is_some() { FEW_PIXELS } else { 0 };
    let limit = (((pixel_count as f64) * PATCH_DIFF_FRACTION).ceil() as usize)
        .max(min_floor)
        .min(MAX_PATCH_DIFF);
    let own = except.map(|pt| around(cropped_size, pt, BESIDE_PATCH));

    let stride_a = (old.width as usize) * 4;
    let stride_b = (current.width as usize) * 4;
    let mut different = 0usize;

    for row in 0..cropped_size.height {
        let base_a = (rect_a.y + row) as usize * stride_a + rect_a.x as usize * 4;
        let base_b = (rect_b.y + row) as usize * stride_b + rect_b.x as usize * 4;
        for col in 0..cropped_size.width {
            let off_a = base_a + col as usize * 4;
            let off_b = base_b + col as usize * 4;
            if pixel_differs(old.pixels, off_a, current.pixels, off_b) {
                if own.is_some_and(|ex| ex.contains(col, row)) {
                    continue;
                }
                different += 1;
                if different > limit {
                    return false;
                }
            }
        }
    }
    true
}

/// Checks whether typing `text` left visible ink inside `area`.
///
/// Catches short typed strings inside large text boxes where total changed pixels
/// stay below [`patch_matches`]'s threshold, while rejecting a tall, thin blinking caret
/// or top/bottom focus-ring edges.
#[must_use]
pub fn left_text(
    old: Option<FrameBitmap<'_>>,
    current: Option<FrameBitmap<'_>>,
    area: NormalizedArea,
    text: &str,
) -> bool {
    let (Some(old), Some(current)) = (old, current) else {
        return false;
    };
    if old.validate().is_err() || current.validate().is_err() {
        return false;
    }
    if old.width == current.width && old.height == current.height && old.pixels == current.pixels {
        return false;
    }

    let step = ReviewStep::type_step();
    // Signs such as a dash or punctuation can be as thin as a line.
    let thin = !text.chars().any(char::is_alphanumeric);
    if thin && !patch_matches(Some(old), Some(current), &step, Some(area), None) {
        return true;
    }

    let Some(rect_a) = place_of(old.size(), &step, Some(area)) else {
        return false;
    };
    let Some(rect_b) = place_of(current.size(), &step, Some(area)) else {
        return false;
    };
    if rect_a.is_empty() || rect_a.width != rect_b.width || rect_a.height != rect_b.height {
        return false;
    }

    let width = rect_a.width;
    let height = rect_a.height;
    let y = (area.y * old.height as f64) / 1000.0 - rect_a.y as f64;
    let h = (area.h * old.height as f64) / 1000.0;
    let trim: i64 = if thin {
        -(EDGE as i64)
    } else {
        3.min((h * 0.15).floor() as i64)
    };
    let top = (y.floor() as i64 + trim).clamp(0, height as i64) as u32;
    let bottom = ((y + h).ceil() as i64 - trim).clamp(top as i64, height as i64) as u32;

    let letters = text.chars().filter(|c| !c.is_whitespace()).count();
    let wide = 4.0_f64.max(
        (40.0_f64)
            .min((letters as f64) * 1.5)
            .min(width as f64 / 2.0),
    );

    let stride_a = (old.width as usize) * 4;
    let stride_b = (current.width as usize) * 4;
    let mut seen_cols = vec![false; width as usize];
    let mut col_count = 0usize;
    let mut row_count = 0usize;

    for row in top..bottom {
        let base_a = (rect_a.y + row) as usize * stride_a + rect_a.x as usize * 4;
        let base_b = (rect_b.y + row) as usize * stride_b + rect_b.x as usize * 4;
        let mut row_diff = false;
        for col in 0..width {
            let off_a = base_a + col as usize * 4;
            let off_b = base_b + col as usize * 4;
            if pixel_differs(old.pixels, off_a, current.pixels, off_b) {
                let c = col as usize;
                if !seen_cols[c] {
                    seen_cols[c] = true;
                    col_count += 1;
                }
                if !row_diff {
                    row_diff = true;
                    row_count += 1;
                }
                if (col_count as f64) >= wide && (thin || row_count > 1) {
                    return true;
                }
            }
        }
    }
    false
}

/// Checks whether a small non-caret visual change occurred (such as a single digit
/// updating in a calculator display) that [`patch_matches`] would otherwise ignore.
///
/// Rejects tall, thin changes like a blinking cursor (`columns.len() * 4 >= rows.len()`).
/// When `except` is provided, pixels inside a [`BESIDE_PATCH`] around `except`
/// (in full-frame coordinates) are spared.
#[must_use]
pub fn small_change(
    old: Option<FrameBitmap<'_>>,
    current: Option<FrameBitmap<'_>>,
    area: Option<NormalizedArea>,
    except: Option<NormalizedPoint>,
) -> bool {
    let (Some(old), Some(current)) = (old, current) else {
        return false;
    };
    if old.validate().is_err() || current.validate().is_err() {
        return false;
    }
    if old.width == current.width && old.height == current.height && old.pixels == current.pixels {
        return false;
    }

    let step = ReviewStep::wait_step();
    let rect_a = place_of(old.size(), &step, area).unwrap_or(PixelRect {
        x: 0,
        y: 0,
        width: old.width,
        height: old.height,
    });
    let rect_b = place_of(current.size(), &step, area).unwrap_or(PixelRect {
        x: 0,
        y: 0,
        width: current.width,
        height: current.height,
    });
    if rect_a.is_empty() || rect_a.width != rect_b.width || rect_a.height != rect_b.height {
        return false;
    }

    let own = except.map(|pt| around(old.size(), pt, BESIDE_PATCH));
    let stride_a = (old.width as usize) * 4;
    let stride_b = (current.width as usize) * 4;
    let mut seen_cols = vec![false; rect_a.width as usize];
    let mut col_count = 0usize;
    let mut row_count = 0usize;

    for row in 0..rect_a.height {
        let base_a = (rect_a.y + row) as usize * stride_a + rect_a.x as usize * 4;
        let base_b = (rect_b.y + row) as usize * stride_b + rect_b.x as usize * 4;
        let mut row_diff = false;
        for col in 0..rect_a.width {
            let off_a = base_a + col as usize * 4;
            let off_b = base_b + col as usize * 4;
            if !pixel_differs(old.pixels, off_a, current.pixels, off_b) {
                continue;
            }
            if own.is_some_and(|ex| ex.contains(rect_a.x + col, rect_a.y + row)) {
                continue;
            }
            let c = col as usize;
            if !seen_cols[c] {
                seen_cols[c] = true;
                col_count += 1;
            }
            if !row_diff {
                row_diff = true;
                row_count += 1;
            }
        }
    }
    col_count > 3 && row_count > 1 && col_count * 4 >= row_count
}

/// Result of feeding a frame into [`MovementTracker::push_frame`].
#[derive(Debug, Clone, PartialEq)]
pub enum MovementStatus {
    /// More frames are needed before concluding whether the region is lively.
    NeedMoreFrames,
    /// The region came to rest (or the frame was invalid / incompatible).
    Settled,
    /// The region is continuously moving; contains a [`MovementModel`] describing
    /// what can still be compared reliably.
    Lively(MovementModel),
}

/// Comparison model emitted once [`MovementTracker`] confirms a continuously
/// lively view (e.g. a game, video, or animated page).
#[derive(Debug, Clone, PartialEq)]
pub struct MovementModel {
    size: Size,
    place: PixelRect,
    spot: FloatRect,
    limit: usize,
    itself: bool,
    moved_blocks: HashSet<usize>,
}

impl MovementModel {
    /// Returns `true` if the target spot itself is moving (e.g. a glowing button).
    #[must_use]
    pub const fn itself(&self) -> bool {
        self.itself
    }

    /// Returns `true` if the inside of the target control / pointer spot still matches
    /// between `old` and `now`.
    #[must_use]
    pub fn spot_matches(&self, old: Option<FrameBitmap<'_>>, now: Option<FrameBitmap<'_>>) -> bool {
        self.same_masked(old, now, self.limit, |row, col| {
            let x = self.place.x + col as u32;
            let y = self.place.y + row as u32;
            self.spot.contains_pixel(x, y)
        })
    }

    /// Returns `true` if everything that previously stood still (outside `moved_blocks`)
    /// still matches between `old` and `now`.
    #[must_use]
    pub fn rest_matches(&self, old: Option<FrameBitmap<'_>>, now: Option<FrameBitmap<'_>>) -> bool {
        let patch_width = self.place.width as usize;
        let block = MOVEMENT_BLOCK as usize;
        self.same_masked(old, now, FEW_PIXELS, |row, col| {
            !self
                .moved_blocks
                .contains(&(((row / block) * patch_width) + (col / block)))
        })
    }

    fn same_masked<F>(
        &self,
        old: Option<FrameBitmap<'_>>,
        now: Option<FrameBitmap<'_>>,
        most: usize,
        counts: F,
    ) -> bool
    where
        F: Fn(usize, usize) -> bool,
    {
        let (Some(old), Some(now)) = (old, now) else {
            return false;
        };
        if old.validate().is_err()
            || now.validate().is_err()
            || old.size() != self.size
            || now.size() != self.size
        {
            return false;
        }
        let stride = (self.size.width as usize) * 4;
        let pw = self.place.width as usize;
        let ph = self.place.height as usize;
        let mut different = 0usize;
        for row in 0..ph {
            let base = (self.place.y as usize + row) * stride + (self.place.x as usize) * 4;
            for col in 0..pw {
                if !counts(row, col) {
                    continue;
                }
                let off = base + col * 4;
                if pixel_differs(old.pixels, off, now.pixels, off) {
                    different += 1;
                    if different > most {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// Stateful multi-frame liveliness detector (port of OpenSky's `movement(step, area, box)`).
///
/// Feed successive frames via [`MovementTracker::push_frame`]. Three frames form a
/// round, with the last frame of one round seeding the next.
#[derive(Debug, Clone)]
pub struct MovementTracker {
    step: ReviewStep,
    area: Option<NormalizedArea>,
    box_area: Option<NormalizedArea>,
    size: Option<Size>,
    place: Option<PixelRect>,
    spot: Option<FloatRect>,
    limit: usize,
    first: Option<OwnedFrameBitmap>,
    second: Option<OwnedFrameBitmap>,
    rounds: usize,
    lively: usize,
    itself: bool,
    moved_blocks: HashSet<usize>,
}

impl MovementTracker {
    /// Creates a new tracker for `step`, optional `area`, and optional accessibility `box_area`.
    #[must_use]
    pub fn new(
        step: ReviewStep,
        area: Option<NormalizedArea>,
        box_area: Option<NormalizedArea>,
    ) -> Self {
        Self {
            step,
            area,
            box_area,
            size: None,
            place: None,
            spot: None,
            limit: 0,
            first: None,
            second: None,
            rounds: 0,
            lively: 0,
            itself: false,
            moved_blocks: HashSet::new(),
        }
    }

    fn extract_patch(&mut self, frame: Option<FrameBitmap<'_>>) -> Option<OwnedFrameBitmap> {
        let frame = frame?;
        if frame.validate().is_err() {
            return None;
        }
        let frame_size = frame.size();
        if self.size.is_none() {
            let place = place_of(frame_size, &self.step, self.area)?;
            if place.is_empty() {
                return None;
            }
            let spot = match self.box_area {
                Some(b) => inside(frame_size, b),
                None => FloatRect::from(around(
                    frame_size,
                    NormalizedPoint {
                        x: self.step.x,
                        y: self.step.y,
                    },
                    SMALL_SPOT,
                )),
            };
            let mut own = 0usize;
            for row in 0..place.height {
                for col in 0..place.width {
                    if spot.contains_pixel(place.x + col, place.y + row) {
                        own += 1;
                    }
                }
            }
            if own == 0 {
                return None;
            }
            // A cursor can blink in a text box, but not on a button.
            self.limit = if self.area.is_some() {
                FEW_PIXELS
            } else {
                FEW_PIXELS.min(((own as f64) * 0.05).ceil() as usize)
            };
            self.size = Some(frame_size);
            self.place = Some(place);
            self.spot = Some(spot);
        }

        let place = self.place?;
        if self.size != Some(frame_size) {
            return None;
        }
        Some(frame.crop(place))
    }

    /// Feeds the next captured frame into the tracker.
    pub fn push_frame(&mut self, frame: Option<FrameBitmap<'_>>) -> MovementStatus {
        let Some(now) = self.extract_patch(frame) else {
            return MovementStatus::Settled;
        };
        if self.first.is_none() {
            self.first = Some(now);
            return MovementStatus::NeedMoreFrames;
        }
        if self.second.is_none() {
            self.second = Some(now);
            return MovementStatus::NeedMoreFrames;
        }

        let first = self.first.as_ref().expect("checked is_some");
        let second = self.second.as_ref().expect("checked is_some");
        let place = self.place.expect("initialized with first frame");
        let spot = self.spot.expect("initialized with first frame");
        let patch_width = place.width as usize;
        let patch_height = (now.pixels.len() / 4) / patch_width;
        let block = MOVEMENT_BLOCK as usize;

        let mut any = 0usize;
        let mut all = 0usize;
        let mut own = 0usize;

        for row in 0..patch_height {
            let row_block_base = (row / block) * patch_width;
            let row_off = row * patch_width;
            let y = place.y + row as u32;
            for col in 0..patch_width {
                let off = (row_off + col) * 4;
                let gap = pixel_apart(&first.pixels, off, &second.pixels, off).max(pixel_apart(
                    &second.pixels,
                    off,
                    &now.pixels,
                    off,
                ));
                if gap > 0 {
                    any += 1;
                }
                if gap <= MOVEMENT_GAP_THRESHOLD {
                    continue;
                }
                self.moved_blocks.insert(row_block_base + (col / block));
                all += 1;
                let x = place.x + col as u32;
                if spot.contains_pixel(x, y) {
                    own += 1;
                }
            }
        }

        self.first = Some(now);
        self.second = None;
        self.rounds += 1;

        if any == 0 {
            return MovementStatus::Settled;
        }
        if all > FEW_PIXELS {
            self.lively += 1;
        }
        if own > self.limit {
            self.itself = true;
        }
        // Something that swings back looks almost the same for a moment, so one calm round is fine.
        if self.rounds.saturating_sub(self.lively) > 1 {
            return MovementStatus::Settled;
        }
        if self.lively < MOVEMENT_REQUIRED_LIVELY_ROUNDS {
            return MovementStatus::NeedMoreFrames;
        }

        MovementStatus::Lively(MovementModel {
            size: self.size.expect("initialized"),
            place,
            spot,
            limit: self.limit,
            itself: self.itself,
            moved_blocks: self.moved_blocks.clone(),
        })
    }
}

/// Computes the target thumbnail dimensions for a `copy_region` crop, matching
/// OpenSky's `width: 320` (landscape) vs `height: 180` (portrait) resize rule.
#[must_use]
pub fn copy_region_thumbnail_size(crop_size: Size) -> Size {
    if crop_size.is_empty() {
        return Size::new(0, 0);
    }
    if crop_size.width > crop_size.height {
        let target_w = COPY_REGION_MAX_WIDTH;
        let target_h = ((crop_size.height as f64 * target_w as f64) / crop_size.width as f64)
            .round()
            .max(1.0) as u32;
        Size::new(target_w, target_h)
    } else {
        let target_h = COPY_REGION_MAX_HEIGHT;
        let target_w = ((crop_size.width as f64 * target_h as f64) / crop_size.height as f64)
            .round()
            .max(1.0) as u32;
        Size::new(target_w, target_h)
    }
}

/// Nearest-neighbor bitmap resize used for pure-Rust `copy_region` thumbnails.
#[must_use]
pub fn resize_bitmap_nearest(src: FrameBitmap<'_>, target: Size) -> OwnedFrameBitmap {
    if src.validate().is_err() || target.is_empty() {
        return OwnedFrameBitmap {
            width: 0,
            height: 0,
            pixels: Vec::new(),
        };
    }
    let mut out = Vec::with_capacity(target.pixel_count() * 4);
    let src_w = src.width as usize;
    let src_h = src.height as usize;
    let dst_w = target.width as usize;
    let dst_h = target.height as usize;
    for dy in 0..dst_h {
        let sy_off = ((dy * src_h) / dst_h) * src_w;
        for dx in 0..dst_w {
            let sx = (dx * src_w) / dst_w;
            let s_off = (sy_off + sx) * 4;
            out.extend_from_slice(&src.pixels[s_off..s_off + 4]);
        }
    }
    OwnedFrameBitmap {
        width: target.width,
        height: target.height,
        pixels: out,
    }
}

/// Builds the cropped review preview bitmap and optional click marker for `step`.
///
/// - For click steps, crops the comparison patch and attaches a [`ReviewMarker`]
///   (with `w`/`h` populated when `item` is known).
/// - For `copy_region`, crops the requested normalized sub-rectangle and resizes
///   it to fit [`COPY_REGION_MAX_WIDTH`] / [`COPY_REGION_MAX_HEIGHT`].
/// - For all other actions, returns `Ok(None)`.
pub fn picture_of(
    step: &ReviewStep,
    frame: FrameBitmap<'_>,
    item: Option<ItemSize>,
) -> Result<Option<ReviewPicture>, ReviewError> {
    if step.is_click() {
        let (bitmap, mut marker) = region(frame, step, None)?;
        if let (Some(m), Some(item)) = (marker.as_mut(), item) {
            let w = (item.w * frame.width as f64) / 1000.0;
            let h = (item.h * frame.height as f64) / 1000.0;
            m.w = Some(if w.is_finite() { w } else { 0.0 });
            m.h = Some(if h.is_finite() { h } else { 0.0 });
        }
        return Ok(Some(ReviewPicture { bitmap, marker }));
    }
    if step.action != "copy_region" {
        return Ok(None);
    }
    frame.validate()?;
    let x = ((frame.width as f64 * step.x) / 1000.0)
        .floor()
        .clamp(0.0, frame.width.saturating_sub(1) as f64) as u32;
    let y = ((frame.height as f64 * step.y) / 1000.0)
        .floor()
        .clamp(0.0, frame.height.saturating_sub(1) as f64) as u32;
    let w = ((frame.width as f64 * step.w) / 1000.0).floor().max(1.0) as u32;
    let h = ((frame.height as f64 * step.h) / 1000.0).floor().max(1.0) as u32;
    let cropped = frame.crop(PixelRect {
        x,
        y,
        width: w,
        height: h,
    });
    let target = copy_region_thumbnail_size(cropped.size());
    let resized = resize_bitmap_nearest(cropped.as_view(), target);
    Ok(Some(ReviewPicture {
        bitmap: resized,
        marker: None,
    }))
}

// ---------------------------------------------------------------------------
// Review approval layout & state machine (pure-Rust port of `approve`)
// ---------------------------------------------------------------------------

/// Host OS family used for review shortcut label formatting and shadow hints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewPlatform {
    MacOs,
    Windows,
    Linux,
}

impl ReviewPlatform {
    /// Returns the human-readable shortcut hint displayed in the review UI.
    #[must_use]
    pub const fn shortcut_hint(self, global_keys: bool) -> &'static str {
        if !global_keys {
            return "";
        }
        match self {
            Self::MacOs => "⌘ ⇧ Return",
            Self::Windows | Self::Linux => "Ctrl + Shift + Enter",
        }
    }

    /// Returns whether the native review panel should render a drop shadow.
    #[must_use]
    pub const fn has_shadow(self) -> bool {
        matches!(self, Self::MacOs)
    }
}

/// Display work-area rectangle (excluding taskbar / menu bar / dock).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkArea {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Optional anchor point from the floating control bar where the review panel drops down.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PanelAnchor {
    pub center: f64,
    pub top: f64,
}

/// Screen bounds for the floating review panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PanelBounds {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Computes the initial hidden review panel bounds anchored under the bar.
#[must_use]
pub fn initial_panel_bounds(work_area: WorkArea, anchor: Option<PanelAnchor>) -> PanelBounds {
    let center = anchor.map_or(work_area.x as f64 + (work_area.width as f64) / 2.0, |a| {
        a.center
    });
    let top = anchor.map_or(work_area.y as f64 + 7.0, |a| a.top);
    let max_x = work_area.x as f64 + (work_area.width as f64 - REVIEW_PANEL_WIDTH as f64).max(0.0);
    let x = js_round(
        (center - (REVIEW_PANEL_WIDTH as f64) / 2.0)
            .min(max_x)
            .max(work_area.x as f64),
    ) as i32;
    PanelBounds {
        x,
        y: js_round(top) as i32,
        width: REVIEW_PANEL_WIDTH,
        height: REVIEW_DEFAULT_HEIGHT,
    }
}

/// Computes the clamped review panel bounds after the renderer reports its painted height.
#[must_use]
pub fn painted_panel_bounds(
    work_area: WorkArea,
    current: PanelBounds,
    anchor: Option<PanelAnchor>,
    measured_height: Option<f64>,
) -> PanelBounds {
    let top = anchor.map_or(work_area.y as f64 + 7.0, |a| a.top);
    let max_tall = work_area.height.saturating_sub(REVIEW_VERTICAL_MARGIN);
    let desired = match measured_height {
        Some(h) if h.is_finite() => h.ceil().max(REVIEW_MIN_HEIGHT as f64) as u32,
        _ => REVIEW_DEFAULT_HEIGHT,
    };
    let tall = desired.min(max_tall);
    let max_y = work_area.y as f64 + (work_area.height.saturating_sub(tall)) as f64;
    let y = js_round(top.min(max_y).max(work_area.y as f64)) as i32;
    PanelBounds {
        x: current.x,
        y,
        width: REVIEW_PANEL_WIDTH,
        height: tall,
    }
}

/// User response delivered from the review panel UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewResponse {
    Allow,
    Deny,
    Stop,
}

/// Reason a review session ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewDecisionReason {
    Allow,
    No,
    Stop,
    Timeout,
    Gone,
}

/// Final outcome emitted when a review session completes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ReviewOutcome {
    pub allowed: bool,
    pub reason: ReviewDecisionReason,
}

/// Side effects emitted by [`ReviewCoordinator`] for the host UI / OS shell to execute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReviewEffect {
    /// Resize and show the panel without stealing focus (`showInactive`).
    ResizeAndShow(PanelBounds),
    /// Notify listeners whether the review panel is visible.
    NotifyVisible(bool),
    /// Register the global approval shortcut.
    RegisterGlobalShortcut(&'static str),
    /// Unregister the global approval shortcut.
    UnregisterGlobalShortcut(&'static str),
    /// Start voice-command listening for Allow/Cancel.
    StartVoiceListener,
    /// Stop voice-command listening.
    StopVoiceListener,
    /// Tell the review panel to scroll down one page before allowing.
    PageDown,
    /// Invoke the host's stop-all-automation callback.
    NotifyStop,
    /// Destroy the review panel window.
    DestroyPanel,
    /// Final review outcome.
    Finished(ReviewOutcome),
}

/// Configuration for starting a review approval session.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReviewSessionConfig {
    pub work_area: WorkArea,
    pub anchor: Option<PanelAnchor>,
    pub global_keys: bool,
    pub voice_enabled: bool,
    /// Whether voice "Allow" is permitted for this proposal (false for paying, deleting, running commands).
    pub spoken_allowed: bool,
    /// Whether the caller's abort signal is already aborted.
    pub already_aborted: bool,
}

#[derive(Debug, Clone)]
struct ActiveSession {
    work_area: WorkArea,
    anchor: Option<PanelAnchor>,
    bounds: PanelBounds,
    global_keys: bool,
    voice_enabled: bool,
    spoken_allowed: bool,
    shortcut_registered: bool,
    voice_started: bool,
    ready_at_ms: Option<u64>,
    read: bool,
    turned_at_ms: Option<u64>,
    aborted: bool,
}

/// Coordinates at most one pending review approval session at a time, tracking
/// `reviewing()` and monotonic `review_count()` (matching OpenSky's `review.js`).
#[derive(Debug, Default)]
pub struct ReviewCoordinator {
    pending: Option<ActiveSession>,
    counter: u64,
}

impl ReviewCoordinator {
    /// Creates an idle [`ReviewCoordinator`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pending: None,
            counter: 0,
        }
    }

    /// Returns `true` while a review panel is currently pending (`reviewing()`).
    #[must_use]
    pub const fn reviewing(&self) -> bool {
        self.pending.is_some()
    }

    /// Returns the total number of review sessions started (`reviewCount()`).
    #[must_use]
    pub const fn review_count(&self) -> u64 {
        self.counter
    }

    /// Attempts to start a new review session. Returns `None` if a review is
    /// already pending or the proposal is already aborted.
    pub fn start(&mut self, config: ReviewSessionConfig) -> Option<PanelBounds> {
        if config.already_aborted || self.pending.is_some() {
            return None;
        }
        let bounds = initial_panel_bounds(config.work_area, config.anchor);
        self.counter = self.counter.saturating_add(1);
        self.pending = Some(ActiveSession {
            work_area: config.work_area,
            anchor: config.anchor,
            bounds,
            global_keys: config.global_keys,
            voice_enabled: config.voice_enabled,
            spoken_allowed: config.spoken_allowed,
            shortcut_registered: false,
            voice_started: false,
            ready_at_ms: None,
            read: false,
            turned_at_ms: None,
            aborted: false,
        });
        Some(bounds)
    }

    /// Handles the panel's first paint completion (`opensky:painted`).
    pub fn on_painted(&mut self, measured_height: Option<f64>, now_ms: u64) -> Vec<ReviewEffect> {
        let Some(session) = self.pending.as_mut() else {
            return Vec::new();
        };
        if session.ready_at_ms.is_some() {
            return Vec::new();
        }
        let new_bounds = painted_panel_bounds(
            session.work_area,
            session.bounds,
            session.anchor,
            measured_height,
        );
        session.bounds = new_bounds;
        session.ready_at_ms = Some(now_ms);

        let mut effects = vec![
            ReviewEffect::ResizeAndShow(new_bounds),
            ReviewEffect::NotifyVisible(true),
        ];
        if session.global_keys {
            session.shortcut_registered = true;
            effects.push(ReviewEffect::RegisterGlobalShortcut(REVIEW_SHORTCUT));
        }
        if session.voice_enabled {
            session.voice_started = true;
            effects.push(ReviewEffect::StartVoiceListener);
        }
        effects
    }

    /// Marks that the user has scrolled to the end of the review text (`opensky:read`).
    pub fn on_read(&mut self) {
        if let Some(session) = self.pending.as_mut() {
            session.read = true;
        }
    }

    /// Handles a button click response from the review panel (`opensky:review`).
    pub fn on_respond(&mut self, response: ReviewResponse, now_ms: u64) -> Vec<ReviewEffect> {
        let Some(session) = self.pending.as_ref() else {
            return Vec::new();
        };
        match response {
            ReviewResponse::Stop => {
                let mut effects = self.finish(false, ReviewDecisionReason::Stop);
                effects.push(ReviewEffect::NotifyStop);
                effects
            }
            ReviewResponse::Deny => self.finish(false, ReviewDecisionReason::No),
            ReviewResponse::Allow => {
                let settled = session
                    .ready_at_ms
                    .is_some_and(|ready| now_ms.saturating_sub(ready) >= REVIEW_SETTLE_MS);
                if session.read && settled {
                    self.finish(true, ReviewDecisionReason::Allow)
                } else {
                    Vec::new()
                }
            }
        }
    }

    /// Handles the global approval shortcut (`CommandOrControl+Shift+Enter`).
    ///
    /// While unread, emits [`ReviewEffect::PageDown`]. Key-repeat events within
    /// [`SHORTCUT_REPEAT_MS`] (`1000 ms`) never allow the proposal.
    pub fn on_shortcut(&mut self, now_ms: u64) -> Vec<ReviewEffect> {
        let Some(session) = self.pending.as_mut() else {
            return Vec::new();
        };
        if session.aborted || !session.shortcut_registered {
            return Vec::new();
        }
        let repeats = session
            .turned_at_ms
            .is_some_and(|turned| now_ms.saturating_sub(turned) < SHORTCUT_REPEAT_MS);
        if !session.read || repeats {
            session.turned_at_ms = Some(now_ms);
        }
        if !session.read {
            vec![ReviewEffect::PageDown]
        } else if !repeats {
            self.finish(true, ReviewDecisionReason::Allow)
        } else {
            Vec::new()
        }
    }

    /// Handles a recognized voice command (`yes = true` for Allow, `false` for Cancel).
    pub fn on_voice_answer(&mut self, yes: bool) -> Vec<ReviewEffect> {
        let Some(session) = self.pending.as_ref() else {
            return Vec::new();
        };
        if !yes {
            self.finish(false, ReviewDecisionReason::No)
        } else if session.spoken_allowed && session.read {
            self.finish(true, ReviewDecisionReason::Allow)
        } else {
            Vec::new()
        }
    }

    /// Handles the 24-second review timeout.
    pub fn on_timeout(&mut self) -> Vec<ReviewEffect> {
        self.finish(false, ReviewDecisionReason::Timeout)
    }

    /// Handles external abort signal cancellation.
    pub fn on_abort(&mut self) -> Vec<ReviewEffect> {
        if let Some(session) = self.pending.as_mut() {
            session.aborted = true;
        }
        self.finish(false, ReviewDecisionReason::Gone)
    }

    /// Handles unexpected panel closure, preload error, or renderer crash.
    pub fn on_panel_closed(&mut self) -> Vec<ReviewEffect> {
        self.finish(false, ReviewDecisionReason::Gone)
    }

    fn finish(&mut self, answer: bool, why: ReviewDecisionReason) -> Vec<ReviewEffect> {
        let Some(session) = self.pending.take() else {
            return Vec::new();
        };
        let mut effects = Vec::with_capacity(5);
        if session.shortcut_registered {
            effects.push(ReviewEffect::UnregisterGlobalShortcut(REVIEW_SHORTCUT));
        }
        if session.voice_started {
            effects.push(ReviewEffect::StopVoiceListener);
        }
        effects.push(ReviewEffect::DestroyPanel);
        if session.ready_at_ms.is_some() {
            effects.push(ReviewEffect::NotifyVisible(false));
        }
        let allowed = answer && session.ready_at_ms.is_some() && !session.aborted;
        let reason = if allowed {
            ReviewDecisionReason::Allow
        } else {
            why
        };
        effects.push(ReviewEffect::Finished(ReviewOutcome { allowed, reason }));
        effects
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_frame(width: u32, height: u32, bgr: [u8; 3]) -> OwnedFrameBitmap {
        let mut pixels = vec![0u8; (width as usize) * (height as usize) * 4];
        for px in pixels.as_chunks_mut::<4>().0 {
            px[0] = bgr[0];
            px[1] = bgr[1];
            px[2] = bgr[2];
            px[3] = 255;
        }
        OwnedFrameBitmap {
            width,
            height,
            pixels,
        }
    }

    fn set_pixel(frame: &mut OwnedFrameBitmap, x: u32, y: u32, bgr: [u8; 3]) {
        let off = ((y as usize) * (frame.width as usize) + (x as usize)) * 4;
        frame.pixels[off] = bgr[0];
        frame.pixels[off + 1] = bgr[1];
        frame.pixels[off + 2] = bgr[2];
        frame.pixels[off + 3] = 255;
    }

    #[test]
    fn around_and_place_of_clamp_to_screen_edges() {
        let size = Size::new(1000, 500);
        let top_left = around(size, NormalizedPoint { x: 0.0, y: 0.0 }, CLICK_PATCH);
        assert_eq!(
            top_left,
            PixelRect {
                x: 0,
                y: 0,
                width: 240,
                height: 108,
            }
        );

        let bottom_right = around(
            size,
            NormalizedPoint {
                x: 1000.0,
                y: 1000.0,
            },
            CLICK_PATCH,
        );
        assert_eq!(
            bottom_right,
            PixelRect {
                x: 760,
                y: 392,
                width: 240,
                height: 108,
            }
        );

        let step = ReviewStep::type_step();
        let area = NormalizedArea {
            x: 100.0,
            y: 200.0,
            w: 50.0,
            h: 40.0,
        };
        let place = place_of(size, &step, Some(area)).unwrap();
        assert_eq!(
            place,
            PixelRect {
                x: 96,
                y: 96,
                width: 58,
                height: 28,
            }
        );

        assert!(place_of(size, &ReviewStep::wait_step(), None).is_none());
    }

    #[test]
    fn patch_matches_respects_threshold_and_except_zone() {
        let base = solid_frame(640, 480, [40, 40, 40]);
        let mut moved = base.clone();
        let step = ReviewStep::click("click", 500.0, 500.0);

        // Identical frames pass.
        assert!(patch_matches(
            Some(base.as_view()),
            Some(moved.as_view()),
            &step,
            None,
            None
        ));

        // 10 changed pixels (<= 78) still pass.
        for x in 310..320 {
            set_pixel(&mut moved, x, 240, [250, 250, 250]);
        }
        assert!(patch_matches(
            Some(base.as_view()),
            Some(moved.as_view()),
            &step,
            None,
            None
        ));

        // 150 changed pixels inside 240x108 (> ceil(25920 * 0.003) = 78) fails.
        for y in 230..240 {
            for x in 310..325 {
                set_pixel(&mut moved, x, y, [250, 250, 250]);
            }
        }
        assert!(!patch_matches(
            Some(base.as_view()),
            Some(moved.as_view()),
            &step,
            None,
            None
        ));

        // Excluding the center of the cropped patch spares those pixels.
        assert!(patch_matches(
            Some(base.as_view()),
            Some(moved.as_view()),
            &step,
            None,
            Some(NormalizedPoint { x: 500.0, y: 500.0 }),
        ));
    }

    #[test]
    fn left_text_detects_typed_glyphs_and_ignores_thin_caret() {
        let base = solid_frame(1000, 1000, [255, 255, 255]);
        let area = NormalizedArea {
            x: 100.0,
            y: 100.0,
            w: 300.0,
            h: 60.0,
        };

        // 1-px wide blinking caret (1 column, 20 rows) should NOT count as typed text.
        let mut caret = base.clone();
        for y in 120..140 {
            set_pixel(&mut caret, 120, y, [0, 0, 0]);
        }
        assert!(!left_text(
            Some(base.as_view()),
            Some(caret.as_view()),
            area,
            "hello"
        ));

        // 10 columns × 4 rows inside the trimmed area counts as typed "hello".
        let mut typed = base.clone();
        for y in 125..129 {
            for x in 120..130 {
                set_pixel(&mut typed, x, y, [0, 0, 0]);
            }
        }
        assert!(left_text(
            Some(base.as_view()),
            Some(typed.as_view()),
            area,
            "hello"
        ));
    }

    #[test]
    fn small_change_distinguishes_digit_from_cursor_and_spares_except() {
        let base = solid_frame(500, 500, [20, 20, 20]);

        // Tall thin cursor (2 cols × 20 rows): rejected.
        let mut cursor = base.clone();
        for y in 100..120 {
            for x in 100..102 {
                set_pixel(&mut cursor, x, y, [240, 240, 240]);
            }
        }
        assert!(!small_change(
            Some(base.as_view()),
            Some(cursor.as_view()),
            None,
            None
        ));

        // Small digit (6 cols × 8 rows): 6 > 3, 8 > 1, 6*4 >= 8 -> detected.
        let mut digit = base.clone();
        for y in 100..108 {
            for x in 100..106 {
                set_pixel(&mut digit, x, y, [240, 240, 240]);
            }
        }
        assert!(small_change(
            Some(base.as_view()),
            Some(digit.as_view()),
            None,
            None
        ));

        // Excluding around (200, 200) normalized (100px, 100px) spares the digit.
        assert!(!small_change(
            Some(base.as_view()),
            Some(digit.as_view()),
            None,
            Some(NormalizedPoint { x: 200.0, y: 200.0 })
        ));
    }

    #[test]
    fn movement_tracker_identifies_lively_background_and_static_spot() {
        let step = ReviewStep::click("click", 500.0, 500.0);
        let mut tracker = MovementTracker::new(step, None, None);

        // Animate a 20×10 block (200 pixels > 78) in the corner of the 240×108 click patch,
        // away from the central 32×16 spot around (320, 240).
        let make_anim_frame = |bright: bool| {
            let mut f = solid_frame(640, 480, [30, 30, 30]);
            let color = if bright {
                [200, 200, 200]
            } else {
                [30, 30, 30]
            };
            for y in 190..200 {
                for x in 205..225 {
                    set_pixel(&mut f, x, y, color);
                }
            }
            f
        };

        // 3 lively rounds require 1 + 2*3 = 7 frames.
        let mut model = None;
        for i in 0..7 {
            let frame = make_anim_frame(i % 2 == 1);
            match tracker.push_frame(Some(frame.as_view())) {
                MovementStatus::NeedMoreFrames => {}
                MovementStatus::Lively(m) => {
                    model = Some(m);
                    break;
                }
                MovementStatus::Settled => panic!("unexpectedly settled on frame {i}"),
            }
        }

        let model = model.expect("expected lively MovementModel after 3 lively rounds");
        assert!(!model.itself());

        let f_dark = make_anim_frame(false);
        let f_bright = make_anim_frame(true);
        // Spot didn't move, and rest (non-animated blocks) didn't move.
        assert!(model.spot_matches(Some(f_dark.as_view()), Some(f_bright.as_view())));
        assert!(model.rest_matches(Some(f_dark.as_view()), Some(f_bright.as_view())));

        // Changing the center spot breaks spot_matches.
        let mut spot_changed = f_dark.clone();
        for y in 236..244 {
            for x in 314..326 {
                set_pixel(&mut spot_changed, x, y, [255, 255, 255]);
            }
        }
        assert!(!model.spot_matches(Some(f_dark.as_view()), Some(spot_changed.as_view())));
    }

    #[test]
    fn picture_of_crops_click_with_marker_and_copy_region_with_resize() {
        let frame = solid_frame(1000, 500, [10, 20, 30]);
        let click = ReviewStep::click("click", 500.0, 500.0);
        let pic = picture_of(
            &click,
            frame.as_view(),
            Some(ItemSize { w: 100.0, h: 40.0 }),
        )
        .unwrap()
        .unwrap();
        assert_eq!(pic.bitmap.size(), CLICK_PATCH);
        let marker = pic.marker.unwrap();
        assert_eq!(marker.x, 120);
        assert_eq!(marker.y, 54);
        assert_eq!(marker.w, Some(100.0));
        assert_eq!(marker.h, Some(20.0));

        let copy = ReviewStep::copy_region(100.0, 100.0, 600.0, 400.0);
        let copy_pic = picture_of(&copy, frame.as_view(), None).unwrap().unwrap();
        // Cropped 600×200 (landscape) -> resized to width 320, height ~107.
        assert_eq!(copy_pic.bitmap.width, COPY_REGION_MAX_WIDTH);
        assert_eq!(copy_pic.bitmap.height, 107);
        assert!(copy_pic.marker.is_none());
    }

    #[test]
    fn review_coordinator_enforces_read_settle_repeat_and_voice_rules() {
        let mut coord = ReviewCoordinator::new();
        assert!(!coord.reviewing());
        assert_eq!(coord.review_count(), 0);

        let cfg = ReviewSessionConfig {
            work_area: WorkArea {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            },
            anchor: Some(PanelAnchor {
                center: 960.0,
                top: 48.0,
            }),
            global_keys: true,
            voice_enabled: true,
            spoken_allowed: false,
            already_aborted: false,
        };
        let bounds = coord.start(cfg).expect("should start");
        assert_eq!(bounds.width, REVIEW_PANEL_WIDTH);
        assert_eq!(bounds.height, REVIEW_DEFAULT_HEIGHT);
        assert!(coord.reviewing());
        assert_eq!(coord.review_count(), 1);

        // Second concurrent review is rejected.
        assert!(coord.start(cfg).is_none());

        // Paint shows panel, registers shortcut and starts voice.
        let effects = coord.on_painted(Some(260.4), 1_000);
        assert!(effects.iter().any(|e| matches!(
            e,
            ReviewEffect::ResizeAndShow(b) if b.height == 261
        )));
        assert!(effects.contains(&ReviewEffect::RegisterGlobalShortcut(REVIEW_SHORTCUT)));
        assert!(effects.contains(&ReviewEffect::StartVoiceListener));

        // Shortcut while unread emits PageDown and does not finish.
        assert_eq!(coord.on_shortcut(1_200), vec![ReviewEffect::PageDown]);
        assert!(coord.reviewing());

        // Mark read, but click before 400 ms settle window -> ignored.
        coord.on_read();
        assert!(coord.on_respond(ReviewResponse::Allow, 1_350).is_empty());

        // Voice "yes" when spoken_allowed == false -> ignored.
        assert!(coord.on_voice_answer(true).is_empty());

        // Shortcut within 1000 ms of PageDown -> treated as held-key repeat, ignored.
        assert!(coord.on_shortcut(1_800).is_empty());

        // Click after 400 ms settle -> allowed!
        let end = coord.on_respond(ReviewResponse::Allow, 1_450);
        assert!(!coord.reviewing());
        assert!(end.contains(&ReviewEffect::UnregisterGlobalShortcut(REVIEW_SHORTCUT)));
        assert!(end.contains(&ReviewEffect::StopVoiceListener));
        assert!(end.contains(&ReviewEffect::NotifyVisible(false)));
        assert!(end.contains(&ReviewEffect::Finished(ReviewOutcome {
            allowed: true,
            reason: ReviewDecisionReason::Allow,
        })));
    }
}
